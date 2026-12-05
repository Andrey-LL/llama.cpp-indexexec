#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ternary-operation.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct test_state {
    ggml_backend_meta_split_axis axis;
    int cloned = 0;
    int decoded = 0;
    bool valid = true;
    std::vector<ggml_tensor *> tensors;
    ggml_tensor * moe_outputs[4][16]{};
    size_t moe_output_counts[4]{};
    ggml_tensor * kshard_outputs[16]{};
    size_t kshard_output_count = 0;
    ggml_tensor * kshard_next_outputs[16]{};
    size_t kshard_next_output_count = 0;
};

static ggml_backend_meta_split_state test_get_split_state(const ggml_tensor * tensor, void * userdata) {
    const auto * state = static_cast<const test_state *>(userdata);
    if (std::strcmp(tensor->name, "test.ternary") == 0 ||
            std::strcmp(tensor->name, "fixture_exps.weight") == 0) {
        if (state->axis == GGML_BACKEND_SPLIT_AXIS_0) {
            return { GGML_BACKEND_SPLIT_AXIS_0, {64, 64}, {1}, 1 };
        }
        if (state->axis == GGML_BACKEND_SPLIT_AXIS_1) {
            return { GGML_BACKEND_SPLIT_AXIS_1, {2, 2}, {1}, 1 };
        }
        const int64_t first_experts = tensor->ne[2] / 2;
        return { GGML_BACKEND_SPLIT_AXIS_2,
                {first_experts, tensor->ne[2] - first_experts}, {1}, 1 };
    }
    if (std::strcmp(tensor->name, "test.kshard.activations") == 0 &&
            state->axis == GGML_BACKEND_SPLIT_AXIS_0) {
        return { GGML_BACKEND_SPLIT_AXIS_0, {64, 64}, {1}, 1 };
    }
    if (std::strcmp(tensor->name, "test.unsupported") == 0 ||
            std::strcmp(tensor->name, "fixture_moe.activations") == 0 ||
            std::strcmp(tensor->name, "fixture_moe.expert_ids") == 0 ||
            std::strcmp(tensor->name, "fixture_moe.gates") == 0 ||
            std::strcmp(tensor->name, "fixture_moe.next_weights") == 0) {
        return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
    }
    return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
}

static int test_clone_tensor_state(const ggml_tensor * source, ggml_tensor * destination,
        ggml_backend_buffer_type_t destination_buft, void * userdata) {
    auto * state = static_cast<test_state *>(userdata);
    if (std::strcmp(source->name, "test.kshard.result") == 0 &&
            state->kshard_output_count < 16) {
        state->kshard_outputs[state->kshard_output_count++] = destination;
        return 0;
    }
    if (std::strcmp(source->name, "test.kshard.next") == 0 &&
            state->kshard_next_output_count < 16) {
        state->kshard_next_outputs[state->kshard_next_output_count++] = destination;
        return 0;
    }
    static const char * const moe_output_names[4] = {
        "fixture_moe.expert_outputs",
        "fixture_moe.weighted_expert_outputs",
        "fixture_moe.reduce_routes",
        "fixture_moe.next_layer",
    };
    for (size_t i = 0; i < 4; ++i) {
        if (std::strcmp(source->name, moe_output_names[i]) == 0 &&
                state->moe_output_counts[i] < 16) {
            state->moe_outputs[i][state->moe_output_counts[i]++] = destination;
            return 0;
        }
    }
    const bool test_tensor = std::strcmp(source->name, "test.ternary") == 0;
    const bool moe_tensor = std::strcmp(source->name, "fixture_exps.weight") == 0;
    if (!test_tensor && !moe_tensor) {
        return 0;
    }

    ++state->cloned;
    state->tensors.push_back(destination);
    const int clone_status = ggml_indexed_ternary_clone_tensor_contract(
            source, destination, destination_buft);

    int8_t code_map[4]{};
    uint32_t block_items = 0;
    uint32_t block_stride_bytes = 0;
    uint32_t scale_offset_bytes = 0;
    uint32_t code_offset_bytes = 0;
    const bool format_matches = clone_status == 1 &&
            ggml_indexed_ternary_tensor_enabled(destination) &&
            ggml_indexed_ternary_get_format(destination, code_map, &block_items,
                    &block_stride_bytes, &scale_offset_bytes, &code_offset_bytes) &&
            code_map[0] == -1 && code_map[1] == 0 && code_map[2] == 1 && code_map[3] == 1 &&
            block_items == 64 && block_stride_bytes == 18 &&
            scale_offset_bytes == 0 && code_offset_bytes == 2;
    const bool shape_matches = state->axis == GGML_BACKEND_SPLIT_AXIS_0
            ? destination->ne[0] == 64
            : (state->axis == GGML_BACKEND_SPLIT_AXIS_1
                    ? destination->ne[1] == 2
                    : destination->ne[2] == source->ne[2] / 2);
    state->valid = state->valid && format_matches && shape_matches;
    return clone_status;
}

static ggml_backend_buffer_t test_alloc_meta_ctx_tensors_by_usage(
        ggml_context * ctx, ggml_backend_t backend, ggml_backend_buffer_usage usage,
        bool leaves, size_t buffer_bytes = 1u << 20) {
    const ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, buffer_bytes);
    if (buffer == nullptr) return nullptr;
    ggml_backend_buffer_set_usage(buffer, usage);
    char * const base = static_cast<char *>(ggml_backend_buffer_get_base(buffer));
    const size_t alignment = ggml_backend_buffer_get_alignment(buffer);
    size_t offset = 0;
    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor != nullptr;
            tensor = ggml_get_next_tensor(ctx, tensor)) {
        if ((tensor->op == GGML_OP_NONE) != leaves) continue;
        offset = (offset + alignment - 1) / alignment * alignment;
        const size_t alloc_size = tensor->view_src == nullptr
                ? ggml_backend_buffer_get_alloc_size(buffer, tensor) : 0;
        if (offset + alloc_size > buffer_bytes) {
            std::fprintf(stderr, "Meta test buffer too small for tensor %s: offset=%zu size=%zu capacity=%zu\n",
                    tensor->name, offset, alloc_size, buffer_bytes);
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        tensor->buffer = buffer;
        tensor->data = base + offset;
        if (ggml_backend_buffer_init_tensor(buffer, tensor) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "Meta test tensor init failed: %s\n", tensor->name);
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        offset += alloc_size;
    }
    return buffer;
}

static bool test_split(ggml_backend_meta_split_axis axis,
        ggml_backend_dev_t first_device, ggml_backend_dev_t second_device) {
    test_state state{};
    state.axis = axis;
    ggml_backend_dev_t devices[2] = { first_device, second_device };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(
            devices, 2, test_get_split_state, &state);
    ggml_backend_t meta_backend = ggml_backend_dev_init(meta_dev, nullptr);
    if (meta_backend == nullptr) {
        return false;
    }

    ggml_init_params params{ 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * weights = axis == GGML_BACKEND_SPLIT_AXIS_0
            ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, 128, 4)
            : (axis == GGML_BACKEND_SPLIT_AXIS_1
                    ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, 64, 4)
                    : ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0, 64, 2, 2));
    ggml_set_name(weights, "test.ternary");
    if (ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1) {
        ggml_backend_free(meta_backend);
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * unsupported = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
    ggml_set_name(unsupported, "test.unsupported");
    if (ggml_indexed_ternary_clone_tensor_contract(
                weights, unsupported, ggml_backend_dev_buffer_type(first_device)) >= 0 ||
        ggml_indexed_ternary_tensor_enabled(unsupported)) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_backend_free(meta_backend);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_meta_set_tensor_state_callbacks(
            test_clone_tensor_state,
            [](ggml_tensor * tensor, void *) {
                ggml_indexed_ternary_release_tensor(tensor);
            },
            &state);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, meta_backend);
    const bool allocated = buffer != nullptr;
    bool decoded = allocated && state.cloned == 2 && state.valid;
    for (ggml_tensor * tensor : state.tensors) {
        if (tensor->data == nullptr || tensor->ne[0] != 64) {
            decoded = false;
            continue;
        }
        constexpr size_t row_bytes = 18;
        std::vector<uint8_t> row(row_bytes, 0);
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f);
        std::memcpy(row.data(), &scale, sizeof(scale));
        std::memset(row.data() + 2, 0xe4, 16); // n, 0, p, p => n0pp
        ggml_backend_tensor_set(tensor, row.data(), 0, row.size());
        ggml_backend_tensor_get(tensor, row.data(), 0, row.size());
        float values[64]{};
        const bool row_decoded = ggml_indexed_ternary_decode_row(
                tensor, row.data(), row_bytes, values, 64);
        const float expected[4] = {-1.0f, 0.0f, 1.0f, 1.0f};
        for (size_t lane = 0; lane < 64 && row_decoded; ++lane) {
            decoded = decoded && values[lane] == expected[lane & 3u];
        }
        decoded = decoded && row_decoded;
        state.decoded += row_decoded ? 1 : 0;
    }
    const bool copied = decoded && state.decoded == 2;
    if (buffer != nullptr) {
        ggml_backend_buffer_free(buffer);
    }
    bool released = true;
    for (ggml_tensor * tensor : state.tensors) {
        released = released && !ggml_indexed_ternary_tensor_enabled(tensor);
    }
    ggml_backend_meta_set_tensor_state_callbacks(nullptr, nullptr, nullptr);
    ggml_backend_free(meta_backend);
    ggml_free(ctx);
    return allocated && copied && released;
}

static bool test_moe_graph(ggml_backend_dev_t first_device, ggml_backend_dev_t second_device) {
    struct env_guard {
        bool had_value;
        std::string value;
        env_guard() : had_value(std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT") != nullptr),
                value(had_value ? std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT") : "") {
            setenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT", "1", 1);
        }
        ~env_guard() {
            if (had_value) setenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT", value.c_str(), 1);
            else unsetenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
        }
    } restore_expert_split;

    constexpr int64_t K = 64;
    constexpr int64_t N = 32;
    constexpr int64_t EXPERTS = 4;
    constexpr int64_t TOP_K = 2;
    constexpr int64_t TOKENS = 2;
    constexpr int64_t NEXT_N = 2;

    test_state state{};
    state.axis = GGML_BACKEND_SPLIT_AXIS_2;
    ggml_backend_dev_t devices[2] = { first_device, second_device };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devices, 2,
            test_get_split_state, &state);
    ggml_backend_t meta_backend = ggml_backend_dev_init(meta_dev, nullptr);
    if (meta_backend == nullptr) return false;

    ggml_init_params params{ 1u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_0, K, N, EXPERTS);
    ggml_tensor * activations = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, TOP_K, TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOP_K, TOKENS);
    ggml_tensor * gates = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, TOP_K, TOKENS);
    ggml_tensor * next_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, NEXT_N);
    if (!experts || !activations || !ids || !gates || !next_weights) {
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_set_name(experts, "fixture_exps.weight");
    ggml_set_name(activations, "fixture_moe.activations");
    ggml_set_name(ids, "fixture_moe.expert_ids");
    ggml_set_name(gates, "fixture_moe.gates");
    ggml_set_name(next_weights, "fixture_moe.next_weights");
    const int attach_status = ggml_indexed_ternary_attach_tensor(experts, "n0pp");
    if (attach_status != 1) {
        std::fprintf(stderr, "Meta MoE fixture could not attach the n0pp contract status=%d block=%lld/%zu ne0=%lld nb1=%zu row=%zu\n",
                attach_status, (long long) ggml_blck_size(GGML_TYPE_Q2_0), ggml_type_size(GGML_TYPE_Q2_0),
                (long long) experts->ne[0], experts->nb[1], ggml_row_size(GGML_TYPE_Q2_0, experts->ne[0]));
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }

    ggml_tensor * routed = ggml_mul_mat_id(ctx, experts, activations, ids);
    ggml_set_name(routed, "fixture_moe.expert_outputs");
    ggml_tensor * expanded_gates = ggml_repeat(ctx, gates, routed);
    ggml_set_name(expanded_gates, "fixture_moe.expanded_gates");
    ggml_tensor * weighted = ggml_mul(ctx, routed, expanded_gates);
    ggml_tensor * routes_first = ggml_permute(ctx, weighted, 1, 0, 2, 3);
    ggml_set_name(routes_first, "fixture_moe.routes_permuted");
    ggml_tensor * routes_contiguous = ggml_cont(ctx, routes_first);
    ggml_set_name(routes_contiguous, "fixture_moe.routes_contiguous");
    ggml_tensor * pooled_3d = ggml_sum_rows(ctx, routes_contiguous);
    ggml_set_name(pooled_3d, "fixture_moe.routes_reduced");
    ggml_tensor * pooled = ggml_reshape_2d(ctx, ggml_cont(ctx, pooled_3d), N, TOKENS);
    ggml_tensor * next = ggml_mul_mat(ctx, next_weights, pooled);
    if (!routed || !expanded_gates || !weighted || !routes_first ||
            !pooled_3d || !pooled || !next) {
        std::fprintf(stderr, "Meta MoE fixture graph construction failed\n");
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_set_name(weighted, "fixture_moe.weighted_expert_outputs");
    ggml_set_name(pooled, "fixture_moe.reduce_routes");
    ggml_set_name(next, "fixture_moe.next_layer");
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, next);

    ggml_backend_meta_set_tensor_state_callbacks(test_clone_tensor_state,
            [](ggml_tensor * tensor, void *) {
                ggml_indexed_ternary_release_tensor(tensor);
            }, &state);
    ggml_backend_buffer_t weights_buffer = test_alloc_meta_ctx_tensors_by_usage(
            ctx, meta_backend, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, /*leaves=*/ true);
    ggml_backend_buffer_t compute_buffer = weights_buffer == nullptr ? nullptr :
            test_alloc_meta_ctx_tensors_by_usage(
                    ctx, meta_backend, GGML_BACKEND_BUFFER_USAGE_COMPUTE, /*leaves=*/ false);
    if (weights_buffer == nullptr || compute_buffer == nullptr) {
        std::fprintf(stderr, "Meta MoE fixture buffer allocation failed\n");
        ggml_backend_meta_set_tensor_state_callbacks(nullptr, nullptr, nullptr);
        if (compute_buffer != nullptr) ggml_backend_buffer_free(compute_buffer);
        if (weights_buffer != nullptr) ggml_backend_buffer_free(weights_buffer);
        ggml_indexed_ternary_release_tensor(experts);
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    if (state.cloned != 2 || !state.valid) {
        std::fprintf(stderr, "Meta MoE fixture contract clone invalid cloned=%d valid=%d\n",
                state.cloned, int(state.valid));
    }

    const size_t weight_row_bytes = ggml_row_size(GGML_TYPE_Q2_0, K);
    std::vector<uint8_t> host_experts(size_t(EXPERTS * N) * weight_row_bytes, 0);
    std::vector<float> host_activations(size_t(TOKENS * TOP_K * K));
    std::vector<float> host_gates(size_t(TOKENS * TOP_K));
    std::vector<float> host_next_weights(size_t(NEXT_N * N));
    const int32_t host_ids[TOKENS * TOP_K] = {0, 3, 2, 1};
    for (int64_t expert = 0; expert < EXPERTS; ++expert) {
        for (int64_t n = 0; n < N; ++n) {
            uint8_t * row = host_experts.data() + size_t(expert * N + n) * weight_row_bytes;
            const ggml_fp16_t weight_scale = ggml_fp32_to_fp16(0.5f);
            std::memcpy(row, &weight_scale, sizeof(weight_scale));
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t code = uint8_t((expert + n + k) & 3);
                row[sizeof(weight_scale) + size_t(k / 4)] |=
                        uint8_t(code << (2 * (k & 3)));
            }
        }
    }
    for (int64_t token = 0; token < TOKENS; ++token) {
        for (int64_t route = 0; route < TOP_K; ++route) {
            host_gates[size_t(token * TOP_K + route)] =
                    token == 0 ? (route == 0 ? 0.25f : 0.75f) : 0.5f;
            for (int64_t block = 0; block < K / 32; ++block) {
                for (int64_t lane = 0; lane < 32; ++lane) {
                    const int8_t value = lane == 0 ? 127 :
                            int8_t((token * 31 + route * 17 + block * 11 + lane * 37) % 255 - 127);
                    const size_t index = size_t((token * TOP_K + route) * K + block * 32 + lane);
                    host_activations[index] = float(value) / 64.0f;
                }
            }
        }
    }
    for (int64_t out = 0; out < NEXT_N; ++out) {
        for (int64_t n = 0; n < N; ++n) {
            host_next_weights[size_t(out * N + n)] = float(out + n + 1) * 0.25f;
        }
    }
    ggml_backend_tensor_set(experts, host_experts.data(), 0,
            host_experts.size());
    ggml_backend_tensor_set(activations, host_activations.data(), 0,
            host_activations.size() * sizeof(float));
    ggml_backend_tensor_set(ids, host_ids, 0, sizeof(host_ids));
    ggml_backend_tensor_set(gates, host_gates.data(), 0, host_gates.size() * sizeof(float));
    ggml_backend_tensor_set(next_weights, host_next_weights.data(), 0,
            host_next_weights.size() * sizeof(float));

    const ggml_status graph_status = ggml_backend_graph_compute(meta_backend, graph);
    bool ok = graph_status == GGML_STATUS_SUCCESS;
    if (!ok) {
        std::fprintf(stderr, "Meta MoE fixture graph compute status=%d\n", int(graph_status));
    }
    std::vector<float> got_routed(size_t(N * TOP_K * TOKENS));
    std::vector<float> got_weighted(got_routed.size());
    std::vector<float> got_pooled(size_t(N * TOKENS));
    std::vector<float> got_next(size_t(NEXT_N * TOKENS));
    std::vector<float> got_cuda_routed(got_routed.size());
    std::vector<float> got_cuda_weighted(got_weighted.size());
    std::vector<float> got_cuda_pooled(got_pooled.size());
    std::vector<float> got_cuda_next(got_next.size());
    auto read_moe_outputs = [&](std::vector<float> & cpu_routed, std::vector<float> & cpu_weighted,
            std::vector<float> & cpu_pooled, std::vector<float> & cpu_next,
            std::vector<float> & cuda_routed, std::vector<float> & cuda_weighted,
            std::vector<float> & cuda_pooled, std::vector<float> & cuda_next) {
        std::vector<float> * outputs[4][2] = {
            { &cpu_routed, &cuda_routed },
            { &cpu_weighted, &cuda_weighted },
            { &cpu_pooled, &cuda_pooled },
            { &cpu_next, &cuda_next },
        };
        for (size_t stage = 0; stage < 4; ++stage) {
            if (state.moe_output_counts[stage] != 2) {
                std::fprintf(stderr, "Meta MoE fixture captured %zu physical tensors for stage %zu, expected 2\n",
                        state.moe_output_counts[stage], stage);
                return false;
            }
            for (size_t device = 0; device < 2; ++device) {
                const ggml_tensor * physical = state.moe_outputs[stage][device];
                if (physical == nullptr || physical->type != GGML_TYPE_F32 || !ggml_is_contiguous(physical) ||
                        ggml_nbytes(physical) != outputs[stage][device]->size() * sizeof(float)) {
                    std::fprintf(stderr, "Meta MoE fixture physical output shape/layout invalid stage=%zu device=%zu\n",
                            stage, device);
                    return false;
                }
                ggml_backend_tensor_get(physical, outputs[stage][device]->data(), 0,
                        outputs[stage][device]->size() * sizeof(float));
            }
        }
        return true;
    };
    ok = ok && read_moe_outputs(got_routed, got_weighted, got_pooled, got_next,
            got_cuda_routed, got_cuda_weighted, got_cuda_pooled, got_cuda_next);
    std::vector<float> got_expanded_gates(size_t(N * TOP_K * TOKENS));
    if (ok) {
        ggml_backend_tensor_get(expanded_gates, got_expanded_gates.data(), 0,
                got_expanded_gates.size() * sizeof(float));
    }

    std::vector<float> ref_routed(got_routed.size(), 0.0f);
    std::vector<float> ref_weighted(got_weighted.size(), 0.0f);
    std::vector<float> ref_pooled(got_pooled.size(), 0.0f);
    std::vector<float> ref_next(got_next.size(), 0.0f);
    for (int64_t token = 0; token < TOKENS; ++token) {
        for (int64_t route = 0; route < TOP_K; ++route) {
            const int64_t expert = host_ids[token * TOP_K + route];
            for (int64_t n = 0; n < N; ++n) {
                int32_t dot = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const uint8_t * weight_row = host_experts.data() +
                            size_t(expert * N + n) * weight_row_bytes;
                    const uint8_t packed = weight_row[sizeof(ggml_fp16_t) + size_t(k / 4)];
                    const int code = (packed >> (2 * (k & 3))) & 3;
                    const int weight = code == 0 ? -1 : code == 1 ? 0 : 1;
                    const float activation = host_activations[
                            size_t((token * TOP_K + route) * K + k)];
                    dot += weight * int(activation * 64.0f);
                }
                const float weight_scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(0.5f));
                const float activation_scale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(1.0f / 64.0f));
                const float sum = float(dot) * activation_scale * weight_scale;
                const size_t index = size_t((token * TOP_K + route) * N + n);
                ref_routed[index] = sum;
                ref_weighted[index] = sum * host_gates[size_t(token * TOP_K + route)];
                ref_pooled[size_t(token * N + n)] += ref_weighted[index];
            }
        }
        for (int64_t out = 0; out < NEXT_N; ++out) {
            float sum = 0.0f;
            for (int64_t n = 0; n < N; ++n) {
                sum += host_next_weights[size_t(out * N + n)] *
                        ref_pooled[size_t(token * N + n)];
            }
            ref_next[size_t(token * NEXT_N + out)] = sum;
        }
    }
    auto exact = [](const std::vector<float> & a, const std::vector<float> & b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    bool routed_partitioned = true;
    std::vector<float> routed_joined(got_routed.size());
    std::vector<float> ref_cpu_routed(got_routed.size(), 0.0f);
    std::vector<float> ref_cuda_routed(got_routed.size(), 0.0f);
    for (int64_t token = 0; token < TOKENS; ++token) {
        for (int64_t route = 0; route < TOP_K; ++route) {
            const bool cpu_owns_expert = host_ids[token * TOP_K + route] < EXPERTS / 2;
            for (int64_t n = 0; n < N; ++n) {
                const size_t index = size_t((token * TOP_K + route) * N + n);
                const float cpu_expected = cpu_owns_expert ? ref_routed[index] : 0.0f;
                const float cuda_expected = cpu_owns_expert ? 0.0f : ref_routed[index];
                ref_cpu_routed[index] = cpu_expected;
                ref_cuda_routed[index] = cuda_expected;
                routed_partitioned = routed_partitioned &&
                        std::memcmp(&got_routed[index], &cpu_expected, sizeof(float)) == 0 &&
                        std::memcmp(&got_cuda_routed[index], &cuda_expected, sizeof(float)) == 0;
                routed_joined[index] = got_routed[index] + got_cuda_routed[index];
            }
        }
    }
    ok = ok && routed_partitioned && exact(routed_joined, ref_routed) &&
            exact(got_weighted, ref_weighted) && exact(got_cuda_weighted, ref_weighted) &&
            exact(got_pooled, ref_pooled) && exact(got_cuda_pooled, ref_pooled) &&
            exact(got_next, ref_next) && exact(got_cuda_next, ref_next) &&
            exact(got_weighted, got_cuda_weighted) && exact(got_pooled, got_cuda_pooled) &&
            exact(got_next, got_cuda_next);

    if (ok) {
        const std::vector<float> first_routed = got_routed;
        const std::vector<float> first_cuda_routed = got_cuda_routed;
        const std::vector<float> first_weighted = got_weighted;
        const std::vector<float> first_cuda_weighted = got_cuda_weighted;
        const std::vector<float> first_pooled = got_pooled;
        const std::vector<float> first_cuda_pooled = got_cuda_pooled;
        const std::vector<float> first_next = got_next;
        const std::vector<float> first_cuda_next = got_cuda_next;
        const ggml_status repeat_status = ggml_backend_graph_compute(meta_backend, graph);
        const bool repeat_read = repeat_status == GGML_STATUS_SUCCESS &&
                read_moe_outputs(got_routed, got_weighted, got_pooled, got_next,
                        got_cuda_routed, got_cuda_weighted, got_cuda_pooled, got_cuda_next);
        ok = repeat_read && exact(got_routed, first_routed) &&
                exact(got_cuda_routed, first_cuda_routed) &&
                exact(got_weighted, first_weighted) &&
                exact(got_cuda_weighted, first_cuda_weighted) &&
                exact(got_pooled, first_pooled) &&
                exact(got_cuda_pooled, first_cuda_pooled) &&
                exact(got_next, first_next) && exact(got_cuda_next, first_cuda_next);
        if (!ok) {
            std::fprintf(stderr, "Meta MoE repeated graph execution differed or failed: status=%d\n",
                    int(repeat_status));
        }
    }
    if (!ok) {
        for (size_t i = 0; i < std::min<size_t>(8, got_expanded_gates.size()); ++i) {
            std::fprintf(stderr, "  expanded_gate[%zu]=%.9g\n", i, got_expanded_gates[i]);
        }
        for (int64_t token = 0; token < TOKENS; ++token) {
            for (int64_t route = 0; route < TOP_K; ++route) {
                const size_t begin = size_t((token * TOP_K + route) * N);
                std::fprintf(stderr, "  route token=%lld slot=%lld expert=%d first_cpu=%.9g first_cuda=%.9g first_reference=%.9g\n",
                        (long long) token, (long long) route,
                        host_ids[token * TOP_K + route], got_routed[begin],
                        got_cuda_routed[begin], ref_routed[begin]);
            }
        }
        auto report_first_difference = [](const char * stage,
                const std::vector<float> & got, const std::vector<float> & expected) {
            for (size_t i = 0; i < got.size(); ++i) {
                if (std::memcmp(&got[i], &expected[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "  %s first difference[%zu]: got=%.9g expected=%.9g\n",
                            stage, i, got[i], expected[i]);
                    return;
                }
            }
        };
        report_first_difference("routed joined", routed_joined, ref_routed);
        report_first_difference("routed CPU partition", got_routed, ref_cpu_routed);
        report_first_difference("routed CUDA partition", got_cuda_routed, ref_cuda_routed);
        report_first_difference("weighted", got_weighted, ref_weighted);
        report_first_difference("weighted CPU/CUDA", got_weighted, got_cuda_weighted);
        report_first_difference("pooled", got_pooled, ref_pooled);
        report_first_difference("pooled CPU/CUDA", got_pooled, got_cuda_pooled);
        report_first_difference("next", got_next, ref_next);
        report_first_difference("next CPU/CUDA", got_next, got_cuda_next);
        std::fprintf(stderr, "Meta MoE graph mismatch/execution failure: routed=%d weighted=%d pooled=%d next=%d cuda=%d/%d/%d/%d\n",
                exact(got_routed, ref_routed), exact(got_weighted, ref_weighted),
                exact(got_pooled, ref_pooled), exact(got_next, ref_next),
                exact(got_cuda_routed, ref_routed), exact(got_cuda_weighted, ref_weighted),
                exact(got_cuda_pooled, ref_pooled), exact(got_cuda_next, ref_next));
    }
    ggml_backend_buffer_free(compute_buffer);
    ggml_backend_buffer_free(weights_buffer);
    ggml_backend_meta_set_tensor_state_callbacks(nullptr, nullptr, nullptr);
    ggml_indexed_ternary_release_tensor(experts);
    ggml_backend_free(meta_backend);
    ggml_free(ctx);
    return ok;
}

static bool test_kshard_matmul(ggml_backend_dev_t first_device,
        ggml_backend_dev_t second_device) {
    constexpr int64_t K = 128;
    test_state state{};
    state.axis = GGML_BACKEND_SPLIT_AXIS_0;
    ggml_backend_dev_t devices[2] = { first_device, second_device };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(
            devices, 2, test_get_split_state, &state);
    ggml_backend_t meta_backend = ggml_backend_dev_init(meta_dev, nullptr);
    if (meta_backend == nullptr) return false;

    ggml_init_params params{ 1u << 20, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_tensor * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, K, 1);
    ggml_tensor * activations = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * next_weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    if (weights == nullptr || activations == nullptr || next_weights == nullptr) {
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_set_name(weights, "test.ternary");
    ggml_set_name(activations, "test.kshard.activations");
    ggml_set_name(next_weights, "test.kshard.next_weights");
    if (ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1) {
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_tensor * result = ggml_mul_mat(ctx, weights, activations);
    if (result == nullptr) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_set_name(result, "test.kshard.result");
    ggml_tensor * next = ggml_mul_mat(ctx, next_weights, result);
    if (next == nullptr) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }
    ggml_set_name(next, "test.kshard.next");
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, next);

    ggml_backend_meta_set_tensor_state_callbacks(test_clone_tensor_state,
            [](ggml_tensor * tensor, void *) {
                ggml_indexed_ternary_release_tensor(tensor);
            }, &state);
    ggml_backend_buffer_t weights_buffer = test_alloc_meta_ctx_tensors_by_usage(
            ctx, meta_backend, GGML_BACKEND_BUFFER_USAGE_WEIGHTS, /*leaves=*/ true);
    ggml_backend_buffer_t compute_buffer = weights_buffer == nullptr ? nullptr :
            test_alloc_meta_ctx_tensors_by_usage(ctx, meta_backend,
                    GGML_BACKEND_BUFFER_USAGE_COMPUTE, /*leaves=*/ false);
    if (weights_buffer == nullptr || compute_buffer == nullptr) {
        if (compute_buffer != nullptr) ggml_backend_buffer_free(compute_buffer);
        if (weights_buffer != nullptr) ggml_backend_buffer_free(weights_buffer);
        ggml_backend_meta_set_tensor_state_callbacks(nullptr, nullptr, nullptr);
        ggml_indexed_ternary_release_tensor(weights);
        ggml_free(ctx);
        ggml_backend_free(meta_backend);
        return false;
    }

    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q2_0, K);
    std::vector<uint8_t> host_weights(row_bytes, 0);
    for (int64_t block = 0; block < K / 64; ++block) {
        uint8_t * packed = host_weights.data() + size_t(block) * 18;
        const ggml_fp16_t scale = ggml_fp32_to_fp16(1.0f);
        std::memcpy(packed, &scale, sizeof(scale));
        std::memset(packed + sizeof(scale), 0xe4, 16); // n, 0, p, p
    }
    std::vector<float> host_activations(size_t(K), 1.0f);
    const float host_next_weight = 2.0f;
    ggml_backend_tensor_set(weights, host_weights.data(), 0, host_weights.size());
    ggml_backend_tensor_set(activations, host_activations.data(), 0,
            host_activations.size() * sizeof(float));
    ggml_backend_tensor_set(next_weights, &host_next_weight, 0, sizeof(host_next_weight));

    const ggml_status status = ggml_backend_graph_compute(meta_backend, graph);
    float got_partial[2] = {};
    float got_next[2] = {};
    if (status == GGML_STATUS_SUCCESS && state.kshard_output_count == 2 &&
            state.kshard_next_output_count == 2) {
        for (size_t i = 0; i < 2; ++i) {
            ggml_backend_tensor_get(state.kshard_outputs[i], &got_partial[i], 0, sizeof(got_partial[i]));
            ggml_backend_tensor_get(state.kshard_next_outputs[i], &got_next[i], 0, sizeof(got_next[i]));
        }
    }
    const float expected_partial = 32.0f * 127.0f *
            ggml_fp16_to_fp32(ggml_fp32_to_fp16(1.0f / 127.0f));
    const float expected_next = expected_partial * host_next_weight;
    const bool ok = status == GGML_STATUS_SUCCESS && state.kshard_output_count == 2 &&
            state.kshard_next_output_count == 2 && got_partial[0] == expected_partial &&
            got_partial[1] == expected_partial && got_next[0] == expected_next &&
            got_next[1] == expected_next &&
            state.cloned == 2 && state.valid;
    if (!ok) {
        std::fprintf(stderr,
                "Meta K-shard matmul/reduction failed: status=%d partial=[%.9g,%.9g] next=[%.9g,%.9g] outputs=%zu/%zu cloned=%d valid=%d\n",
                int(status), got_partial[0], got_partial[1], got_next[0], got_next[1],
                state.kshard_output_count, state.kshard_next_output_count,
                state.cloned, int(state.valid));
    }

    ggml_backend_buffer_free(compute_buffer);
    ggml_backend_buffer_free(weights_buffer);
    ggml_backend_meta_set_tensor_state_callbacks(nullptr, nullptr, nullptr);
    ggml_indexed_ternary_release_tensor(weights);
    ggml_free(ctx);
    ggml_backend_free(meta_backend);
    return ok;
}

int main() {
    const ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
    const ggml_backend_dev_t cpu_dev = ggml_backend_reg_dev_get(cpu_reg, 0);
    if (!test_split(GGML_BACKEND_SPLIT_AXIS_0, cpu_dev, cpu_dev)) {
        std::fprintf(stderr, "Meta K-shard ternary contract propagation failed\n");
        return 6;
    }
    if (!test_split(GGML_BACKEND_SPLIT_AXIS_1, cpu_dev, cpu_dev)) {
        std::fprintf(stderr, "Meta N-split ternary contract propagation failed\n");
        return 1;
    }
    if (!test_split(GGML_BACKEND_SPLIT_AXIS_2, cpu_dev, cpu_dev)) {
        std::fprintf(stderr, "Meta expert-split ternary contract propagation failed\n");
        return 2;
    }
    std::puts("Meta CPU K/N/expert shard n0pp contract, decode, and release: PASS");

    ggml_backend_load_all();
    const ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
    if (cuda_reg != nullptr && ggml_backend_reg_dev_count(cuda_reg) > 0) {
        const ggml_backend_dev_t cuda_dev = ggml_backend_reg_dev_get(cuda_reg, 0);
        ggml_backend_t probe = ggml_backend_dev_init(cuda_dev, nullptr);
        if (probe != nullptr) {
            ggml_backend_free(probe);
            if (!test_split(GGML_BACKEND_SPLIT_AXIS_0, cpu_dev, cuda_dev)) {
                std::fprintf(stderr, "Meta mixed CPU/CUDA K-shard ternary contract propagation failed\n");
                return 7;
            }
            if (!test_kshard_matmul(cpu_dev, cuda_dev)) {
                std::fprintf(stderr, "Meta mixed CPU/CUDA K-shard MUL_MAT partial reduction failed\n");
                return 9;
            }
            std::puts("Meta mixed CPU/CUDA K-shard MUL_MAT partial reduction: PASS");
            if (!test_split(GGML_BACKEND_SPLIT_AXIS_1, cpu_dev, cuda_dev)) {
                std::fprintf(stderr, "Meta mixed CPU/CUDA N-split ternary contract propagation failed\n");
                return 3;
            }
            if (!test_split(GGML_BACKEND_SPLIT_AXIS_2, cpu_dev, cuda_dev)) {
                std::fprintf(stderr, "Meta mixed CPU/CUDA expert-split ternary contract propagation failed\n");
                return 4;
            }
            std::puts("Meta mixed CPU/CUDA K/N/expert shard contract, transfer, decode, and release: PASS");
            if (!test_moe_graph(cpu_dev, cuda_dev)) {
                std::fprintf(stderr, "Meta mixed CPU/CUDA end-to-end MoE graph failed\n");
                return 5;
            }
            std::puts("Meta mixed CPU/CUDA route, expert MMID, weighted reduction, and next-layer graph: PASS");
        } else {
            std::puts("SKIP: CUDA backend is built but no CUDA device is available for mixed Meta split");
        }
    } else {
        std::puts("SKIP: CUDA backend is unavailable; mixed Meta split not tested");
    }
    return 0;
}
