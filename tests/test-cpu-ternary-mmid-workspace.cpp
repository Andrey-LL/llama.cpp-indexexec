#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ternary-operation.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int64_t K = 64;
constexpr int64_t N = 320;
constexpr int64_t ROUTES = 2;
// Exercise a complete routed prefill batch larger than the old 64-row cap and
// compare it with an explicitly split full batch plus tail.
constexpr int64_t TOKENS = 35;

void fill_weights(ggml_tensor * tensor) {
    auto * base = static_cast<uint8_t *>(tensor->data);
    for (int expert = 0; expert < 2; ++expert) {
        for (int row = 0; row < N; ++row) {
            uint8_t * block = base + size_t(expert) * tensor->nb[2] +
                    size_t(row) * tensor->nb[1];
            const ggml_fp16_t scale = ggml_fp32_to_fp16(0.125f);
            std::memcpy(block, &scale, sizeof(scale));
            for (int packed = 0; packed < 16; ++packed) {
                uint8_t value = 0;
                for (int lane = 0; lane < 4; ++lane) {
                    const uint8_t code = uint8_t((expert + row + packed + lane) & 3);
                    value |= uint8_t(code << (lane * 2));
                }
                block[sizeof(scale) + packed] = value;
            }
        }
    }
}

void fill_get_rows_weights(ggml_tensor * tensor) {
    auto * base = static_cast<uint8_t *>(tensor->data);
    for (int row_index = 0; row_index < 2; ++row_index) {
        uint8_t * row = base + size_t(row_index) * tensor->nb[1];
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.5f);
        std::memcpy(row, &scale, sizeof(scale));
        std::memset(row + sizeof(scale), 0xe4, 16); // n, 0, p, p => n0pp
    }
}

void fill_dense_activations(ggml_tensor * tensor) {
    auto * row = static_cast<uint8_t *>(tensor->data);
    const size_t block_stride = ggml_type_size(GGML_TYPE_Q8_0);
    for (int block = 0; block < 2; ++block) {
        uint8_t * q8 = row + size_t(block) * block_stride;
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.03125f);
        std::memcpy(q8, &scale, sizeof(scale));
        for (int lane = 0; lane < 32; ++lane) {
            const int8_t value = int8_t(((block * 32 + lane) % 9) - 4);
            q8[sizeof(scale) + lane] = uint8_t(value);
        }
    }
}

void fill_activations(ggml_tensor * tensor, int generation) {
    auto * base = static_cast<uint8_t *>(tensor->data);
    const size_t block_stride = ggml_type_size(GGML_TYPE_Q8_0);
    for (int token = 0; token < TOKENS; ++token) {
        for (int route = 0; route < ROUTES; ++route) {
            uint8_t * row = base + size_t(token) * tensor->nb[2] +
                    size_t(route) * tensor->nb[1];
            for (int block = 0; block < 2; ++block) {
                uint8_t * q8 = row + size_t(block) * block_stride;
                const ggml_fp16_t scale = ggml_fp32_to_fp16(0.03125f);
                std::memcpy(q8, &scale, sizeof(scale));
                for (int lane = 0; lane < 32; ++lane) {
                    const int8_t value = int8_t(
                            ((token + route + block + lane + generation) % 7) - 3);
                    q8[sizeof(scale) + lane] = uint8_t(value);
                }
            }
        }
    }
}

void * aligned_workspace(std::vector<uint8_t> & storage, size_t alignment) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(storage.data());
    const uintptr_t aligned = (address + alignment - 1) & ~(uintptr_t(alignment) - 1);
    return reinterpret_cast<void *>(aligned);
}

bool test_state_and_route_cache_lifecycle(ggml_tensor * weights,
        ggml_tensor * activations, ggml_tensor * ids, size_t expected_workspace,
        size_t expected_alignment, size_t expected_tokens) {
    constexpr unsigned worker_count = 4;
    constexpr unsigned lifecycle_rounds = 3;
    constexpr unsigned iterations = 32;
    std::atomic<unsigned> phase{0};
    std::atomic<unsigned> completed{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (unsigned worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([&] {
            unsigned observed_phase = 0;
            for (;;) {
                unsigned current;
                while ((current = phase.load(std::memory_order_acquire)) == observed_phase) {
                    std::this_thread::yield();
                }
                if (current > lifecycle_rounds) break;
                for (unsigned i = 0; i < iterations; ++i) {
                    const bool supported = ggml_indexed_ternary_mmid_supported(
                            weights, activations, ids, 0, false);
                    const size_t tokens = ggml_indexed_ternary_mmid_batch_tokens(
                            weights, activations, ids, 0, false);
                    const size_t workspace = ggml_indexed_ternary_mmid_workspace_size(
                            weights, activations, ids, 0, false);
                    const size_t alignment = ggml_indexed_ternary_mmid_workspace_alignment(
                            weights, activations, ids, 0, false);
                    if (!supported || tokens != expected_tokens ||
                        workspace != expected_workspace || alignment != expected_alignment) {
                        failed.store(true, std::memory_order_relaxed);
                    }
                }
                observed_phase = current;
                completed.fetch_add(1, std::memory_order_release);
            }
        });
    }

    for (unsigned round = 1; round <= lifecycle_rounds; ++round) {
        completed.store(0, std::memory_order_relaxed);
        phase.store(round, std::memory_order_release);
        while (completed.load(std::memory_order_acquire) != worker_count) {
            std::this_thread::yield();
        }
        if (round == lifecycle_rounds) break;

        ggml_indexed_ternary_release_tensor(weights);
        if (ggml_indexed_ternary_workspace_size(weights) != 0 ||
            ggml_indexed_ternary_mmid_supported(weights, activations, ids, 0, false) ||
            ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1) {
            failed.store(true, std::memory_order_relaxed);
            break;
        }
    }
    phase.store(lifecycle_rounds + 1, std::memory_order_release);
    for (auto & worker : workers) worker.join();
    return !failed.load(std::memory_order_relaxed);
}

bool test_i2s_view_contract() {
    ggml_init_params params{1u << 16, nullptr, true};
    ggml_context * context = ggml_init(params);
    if (context == nullptr) return false;

    ggml_tensor * weights = ggml_new_tensor_2d(context, GGML_TYPE_I2_S, 256, 1);
    ggml_tensor * view = weights != nullptr
            ? ggml_view_1d(context, weights, 128, 32) : nullptr;
    const bool byte_extents_match = weights != nullptr && view != nullptr &&
            ggml_nbytes(weights) == 96 && ggml_nbytes(view) == 32;
    const bool full_tensor_supported = byte_extents_match &&
            ggml_indexed_ternary_attach_tensor(weights, nullptr) == 1;
    const bool view_rejected = view != nullptr && view->view_src == weights &&
            ggml_indexed_ternary_attach_tensor(view, nullptr) == 0 &&
            !ggml_indexed_ternary_tensor_enabled(view);

    const ggml_backend_reg_t cpu_reg = ggml_backend_cpu_reg();
    const ggml_backend_dev_t cpu_dev = cpu_reg != nullptr
            ? ggml_backend_reg_dev_get(cpu_reg, 0) : nullptr;
    ggml_tensor * shard = ggml_new_tensor_2d(context, GGML_TYPE_I2_S, 128, 1);
    const int shard_status = full_tensor_supported && shard != nullptr && cpu_dev != nullptr
            ? ggml_indexed_ternary_clone_tensor_contract(
                    weights, shard, ggml_backend_dev_buffer_type(cpu_dev))
            : -1;
    const bool shard_refused = shard_status == -5 &&
            !ggml_indexed_ternary_tensor_enabled(shard);

    if (full_tensor_supported) ggml_indexed_ternary_release_tensor(weights);
    ggml_free(context);
    return byte_extents_match && full_tensor_supported && view_rejected && shard_refused;
}

bool run_cached(ggml_tensor * weights, ggml_tensor * activations,
        ggml_tensor * ids, ggml_tensor * output, void * workspace,
        size_t workspace_bytes) {
    std::memset(output->data, 0, ggml_nbytes(output));
    if (!ggml_indexed_ternary_mmid_workspace_begin(workspace, workspace_bytes)) return false;
    bool ok = true;
    const size_t batch_limit = ggml_indexed_ternary_mmid_batch_tokens(
            weights, activations, ids, 0, false);
    if (batch_limit == 0) {
        ggml_indexed_ternary_mmid_workspace_end(workspace, workspace_bytes);
        return false;
    }
    for (size_t token_begin = 0; token_begin < size_t(TOKENS) && ok;
         token_begin += batch_limit) {
        const size_t token_count = std::min(batch_limit, size_t(TOKENS) - token_begin);
        ok = ggml_indexed_ternary_mmid_workspace_bind(weights, activations, ids,
                uint32_t(token_count), 0, false, workspace, workspace_bytes) &&
             ggml_indexed_ternary_execute_mmid_batch(weights, activations,
                activations->data, ggml_nbytes(activations), activations->nb[1],
                activations->nb[2], ids, output, token_begin, token_count,
                0, false, 0, size_t(N), workspace, workspace_bytes);
    }
    ggml_indexed_ternary_mmid_workspace_end(workspace, workspace_bytes);
    return ok;
}

bool run_fresh(ggml_tensor * weights, ggml_tensor * activations,
        ggml_tensor * ids, ggml_tensor * output, void * workspace,
        size_t workspace_bytes) {
    std::memset(output->data, 0, ggml_nbytes(output));
    constexpr size_t batch_limit = 32;
    for (size_t token_begin = 0; token_begin < size_t(TOKENS); token_begin += batch_limit) {
        const size_t token_count = std::min(batch_limit, size_t(TOKENS) - token_begin);
        if (!ggml_indexed_ternary_mmid_workspace_begin(workspace, workspace_bytes)) return false;
        const bool ok = ggml_indexed_ternary_mmid_workspace_bind(weights, activations, ids,
                    uint32_t(token_count), 0, false, workspace, workspace_bytes) &&
                ggml_indexed_ternary_execute_mmid_batch(weights, activations,
                    activations->data, ggml_nbytes(activations), activations->nb[1],
                    activations->nb[2], ids, output, token_begin, token_count,
                    0, false, 0, size_t(N), workspace, workspace_bytes);
        ggml_indexed_ternary_mmid_workspace_end(workspace, workspace_bytes);
        if (!ok) return false;
    }
    return true;
}

bool run_padded_token_stride(ggml_tensor * weights, ggml_tensor * activations,
        ggml_tensor * ids, ggml_tensor * output, const void * expected,
        size_t workspace_bytes, size_t workspace_alignment) {
    const size_t row_stride = activations->nb[1];
    const size_t tight_token_stride = row_stride * size_t(activations->ne[1]);
    const size_t padded_token_stride = tight_token_stride + 32;
    std::vector<uint8_t> padded(padded_token_stride * TOKENS, 0xa5);
    for (size_t token = 0; token < size_t(TOKENS); ++token) {
        std::memcpy(padded.data() + token * padded_token_stride,
                static_cast<const uint8_t *>(activations->data) + token * activations->nb[2],
                tight_token_stride);
    }
    std::vector<uint8_t> workspace_storage(workspace_bytes + workspace_alignment - 1);
    void * workspace = aligned_workspace(workspace_storage, workspace_alignment);

    // A flat multi-token activation view cannot represent the padding between
    // tokens. The API must reject it; the Runtime then executes one token at a
    // time, where token_stride remains explicit and correct.
    if (!ggml_indexed_ternary_mmid_workspace_begin(workspace, workspace_bytes)) return false;
    const bool bound_full = ggml_indexed_ternary_mmid_workspace_bind(weights,
            activations, ids, TOKENS, 0, false, workspace, workspace_bytes);
    const bool rejected_flat_batch = bound_full &&
            !ggml_indexed_ternary_execute_mmid_batch(weights, activations,
                padded.data(), padded.size(), row_stride, padded_token_stride,
                ids, output, 0, TOKENS, 0, false, 0, size_t(N),
                workspace, workspace_bytes);
    ggml_indexed_ternary_mmid_workspace_end(workspace, workspace_bytes);
    if (!rejected_flat_batch) return false;

    std::memset(output->data, 0, ggml_nbytes(output));
    if (!ggml_indexed_ternary_mmid_workspace_begin(workspace, workspace_bytes)) return false;
    bool ok = true;
    for (size_t token = 0; token < size_t(TOKENS) && ok; ++token) {
        ok = ggml_indexed_ternary_mmid_workspace_bind(weights, activations, ids,
                    1, 0, false, workspace, workspace_bytes) &&
             ggml_indexed_ternary_execute_mmid_batch(weights, activations,
                    padded.data(), padded.size(), row_stride, padded_token_stride,
                    ids, output, token, 1, 0, false, 0, size_t(N),
                    workspace, workspace_bytes);
    }
    ggml_indexed_ternary_mmid_workspace_end(workspace, workspace_bytes);
    return ok && std::memcmp(output->data, expected, ggml_nbytes(output)) == 0;
}

bool run_stq1_dense_integration(ggml_backend_t backend) {
    constexpr int64_t stq_k = 256;
    constexpr int64_t stq_n = 385; // 13 tiles: uneven four-worker ranges and a tail.
    constexpr int64_t activation_rows = 2; // Fewer rows than the four CPU workers.
    ggml_init_params params{1u << 20, nullptr, true};
    ggml_context * context = ggml_init(params);
    if (context == nullptr) return false;

    ggml_tensor * weights = ggml_new_tensor_2d(context, GGML_TYPE_STQ1_0, stq_k, stq_n);
    ggml_tensor * activations = ggml_new_tensor_2d(context, GGML_TYPE_Q8_K, stq_k,
            activation_rows);
    ggml_tensor * output = ggml_mul_mat(context, weights, activations);
    ggml_backend_buffer_t buffer = nullptr;
    bool attached = false;
    const auto cleanup = [&]() {
        if (attached) ggml_indexed_ternary_release_tensor(weights);
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        ggml_free(context);
    };
    if (weights == nullptr || activations == nullptr || output == nullptr) {
        cleanup();
        return false;
    }
    buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (buffer == nullptr) {
        cleanup();
        return false;
    }

    for (int64_t row = 0; row < stq_n; ++row) {
        uint8_t * block = static_cast<uint8_t *>(weights->data) + size_t(row) * weights->nb[1];
        const ggml_fp16_t scale = ggml_fp32_to_fp16(0.5f);
        std::memcpy(block + 40, &scale, sizeof(scale));
        for (unsigned group = 0; group < 64; ++group) {
            const unsigned code = unsigned((row * 7 + group * 13) & 31);
            block[group / 2] |= uint8_t((code & 15u) << (4u * (group & 1u)));
            if ((code & 16u) != 0) block[32 + group / 8] |= uint8_t(1u << (group & 7u));
        }
    }
    auto * q8 = static_cast<uint8_t *>(activations->data);
    for (int64_t row = 0; row < activation_rows; ++row) {
        uint8_t * q8_block = q8 + size_t(row) * activations->nb[1];
        const float scale = row == 0 ? 0.03125f : 0.046875f;
        std::memcpy(q8_block, &scale, sizeof(scale));
        for (int lane = 0; lane < 256; ++lane) {
            q8_block[4 + lane] = uint8_t(int8_t(((row * 11 + lane) % 17) - 8));
        }
        std::memset(q8_block + 260, 0, 32); // Q8_K bsums are unused by this leaf.
    }

    if (ggml_indexed_ternary_attach_tensor(weights, nullptr) != 1 ||
        !ggml_indexed_ternary_tensor_enabled(weights)) {
        cleanup();
        return false;
    }
    attached = true;

    const size_t workspace_bytes = ggml_indexed_ternary_workspace_size(weights);
    const size_t alignment = std::max(size_t(64),
            ggml_indexed_ternary_workspace_alignment(weights));
    if ((alignment & (alignment - 1)) != 0) {
        cleanup();
        return false;
    }
    std::vector<uint8_t> workspace_storage(workspace_bytes + alignment - 1);
    void * workspace = aligned_workspace(workspace_storage, alignment);
    float direct[stq_n * activation_rows]{};
    for (int64_t row = 0; row < activation_rows; ++row) {
        const auto * q8_row = static_cast<const uint8_t *>(activations->data) +
                size_t(row) * activations->nb[1];
        if (!ggml_indexed_ternary_execute_row(weights, q8_row,
                    activations->nb[1], direct + row * stq_n,
                    size_t(stq_n) * sizeof(float), 0, stq_n,
                    workspace, workspace_bytes)) {
            cleanup();
            return false;
        }
    }

    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
        std::memcmp(output->data, direct, sizeof(direct)) != 0) {
        std::fprintf(stderr, "GGML STQ1_0 MUL_MAT did not use the indexed-exec AVX2 contract\n");
        cleanup();
        return false;
    }
    cleanup();
    return true;
}

bool run_mask32_dense_static_range(ggml_backend_t backend,
        int64_t n, int64_t activation_rows) {
    constexpr int64_t k = 256;
    const size_t tile_count = size_t((n + 31) / 32);
    constexpr size_t code_tile_bytes = size_t(k / 4) * 32;
    constexpr size_t scale_tile_bytes = size_t(k / 256) * 64;
    const size_t codes_bytes = tile_count * code_tile_bytes;

    ggml_init_params params{1u << 20, nullptr, true};
    ggml_context * context = ggml_init(params);
    if (context == nullptr) return false;

    ggml_tensor * weights = ggml_new_tensor_2d(context, GGML_TYPE_IDXEXEC_MASK32, k, n);
    ggml_tensor * activations = ggml_new_tensor_2d(context, GGML_TYPE_Q8_K, k,
            activation_rows);
    ggml_tensor * output = ggml_mul_mat(context, weights, activations);
    ggml_backend_buffer_t buffer = nullptr;
    bool attached = false;
    const auto cleanup = [&]() {
        if (attached) ggml_indexed_ternary_release_tensor(weights);
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        ggml_free(context);
    };
    if (weights == nullptr || activations == nullptr || output == nullptr) {
        cleanup();
        return false;
    }
    buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (buffer == nullptr || ggml_nbytes(weights) !=
            tile_count * (code_tile_bytes + scale_tile_bytes)) {
        cleanup();
        return false;
    }

    auto * weight_data = static_cast<uint8_t *>(weights->data);
    std::memset(weight_data, 0, ggml_nbytes(weights));
    for (size_t tile = 0; tile < tile_count; ++tile) {
        for (size_t quartet = 0; quartet < size_t(k / 4); ++quartet) {
            for (size_t lane = 0; lane < 32; ++lane) {
                const size_t column = tile * 32 + lane;
                uint8_t positive = 0;
                uint8_t negative = 0;
                if (column < size_t(n)) {
                    for (unsigned item = 0; item < 4; ++item) {
                        const unsigned state = unsigned((column * 17 + quartet * 7 + item * 11) % 3);
                        if (state == 0) positive |= uint8_t(1u << item);
                        if (state == 1) negative |= uint8_t(1u << item);
                    }
                }
                weight_data[tile * code_tile_bytes + quartet * 32 + lane] =
                        uint8_t(positive | (negative << 4));
            }
        }
        for (size_t lane = 0; lane < 32; ++lane) {
            const ggml_fp16_t scale = tile * 32 + lane < size_t(n)
                    ? ggml_fp32_to_fp16(0.125f) : ggml_fp32_to_fp16(0.0f);
            std::memcpy(weight_data + codes_bytes + tile * scale_tile_bytes + lane * 2,
                    &scale, sizeof(scale));
        }
    }

    auto * q8 = static_cast<uint8_t *>(activations->data);
    for (int64_t row = 0; row < activation_rows; ++row) {
        uint8_t * block = q8 + size_t(row) * activations->nb[1];
        const float scale = row == 0 ? 0.03125f : 0.046875f;
        std::memcpy(block, &scale, sizeof(scale));
        int16_t sums[16]{};
        for (int lane = 0; lane < 256; ++lane) {
            const int8_t value = int8_t(((row * 11 + lane) % 17) - 8);
            block[4 + lane] = uint8_t(value);
            sums[lane / 16] += value;
        }
        std::memcpy(block + 260, sums, sizeof(sums));
    }

    if (ggml_indexed_ternary_attach_tensor(weights, nullptr) != 1 ||
        !ggml_indexed_ternary_tensor_enabled(weights)) {
        cleanup();
        return false;
    }
    attached = true;
    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);

    ggml_backend_cpu_set_n_threads(backend, 1);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        cleanup();
        return false;
    }
    std::vector<uint8_t> one_thread_output(ggml_nbytes(output));
    std::memcpy(one_thread_output.data(), output->data, one_thread_output.size());

    for (int threads = 2; threads <= 4; ++threads) {
        ggml_backend_cpu_set_n_threads(backend, threads);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
            std::memcmp(one_thread_output.data(), output->data, one_thread_output.size()) != 0) {
            std::fprintf(stderr, "Mask32 dense parity failed: N=%lld M=%lld threads=%d\n",
                    (long long) n, (long long) activation_rows, threads);
            cleanup();
            return false;
        }
    }
    std::printf("PASS Mask32 dense N=%lld M=%lld exact 1/2/3/4-worker parity\n",
            (long long) n, (long long) activation_rows);
    cleanup();
    return true;
}

// Native GGML graph; both packed planes are constructed independently of the
// converter. Distinct expert weights and route/channel-dependent activations.
// Dyadic scales keep the independent scalar integer-dot reference exact.
bool run_mask32_mmid_parallel(ggml_backend_t backend, int64_t n,
        int64_t tokens, int64_t routes, int64_t channels) {
    constexpr int64_t k = 512;
    constexpr int64_t experts = 11;
    constexpr size_t groups = size_t(k / 256);
    const size_t tiles = size_t((n + 31) / 32);
    const size_t code_tile = size_t(k / 4) * 32;
    const size_t scale_tile = groups * 64;
    const size_t total_codes = size_t(experts) * tiles * code_tile;
    ggml_init_params params{1u << 20, nullptr, true};
    ggml_context * context = ggml_init(params);
    if (!context) return false;
    ggml_backend_buffer_t buffer = nullptr;
    bool attached = false;
    auto * weights = ggml_new_tensor_3d(context, GGML_TYPE_IDXEXEC_MASK32, k, n, experts);
    auto * activations = ggml_new_tensor_3d(context, GGML_TYPE_Q8_K, k, channels, tokens);
    auto * ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, routes, tokens);
    auto * output = ggml_mul_mat_id(context, weights, activations, ids);
    const auto cleanup = [&]() {
        if (attached) ggml_indexed_ternary_release_tensor(weights);
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(context);
    };
    buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer || ggml_nbytes(weights) != total_codes +
            size_t(experts) * tiles * scale_tile) {
        cleanup();
        return false;
    }
    const auto weight = [](int64_t e, int64_t col, int64_t i) -> int {
        return int((e * 17 + col * 11 + i * 7 + (i / 4) * e) % 3) - 1;
    };
    const auto act = [](int64_t t, int64_t ch, int64_t i) -> int8_t {
        return int8_t(((t * 13 + ch * 31 + i * 73) % 256) - 128);
    };
    const auto ws = [](int64_t e, int64_t g) -> float {
        return float(1 + (e + g) % 3) * 0.0625f;
    };
    const auto as = [](int64_t t, int64_t ch, int64_t g) -> float {
        return float(1 + (t + ch + g) % 3) * 0.03125f;
    };
    auto * w = static_cast<uint8_t *>(weights->data);
    std::memset(w, 0, ggml_nbytes(weights));
    for (int64_t e = 0; e < experts; ++e) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            const size_t tile_index = size_t(e) * tiles + tile;
            for (size_t lane = 0; lane < 32; ++lane) {
                const int64_t col = int64_t(tile * 32 + lane);
                if (col >= n) continue;
                for (int64_t quartet = 0; quartet < k / 4; ++quartet) {
                    uint8_t code = 0;
                    for (int j = 0; j < 4; ++j) {
                        const int v = weight(e, col, quartet * 4 + j);
                        if (v == 1) code |= uint8_t(1u << j);
                        if (v == -1) code |= uint8_t(1u << (j + 4));
                    }
                    w[tile_index * code_tile + size_t(quartet) * 32 + lane] = code;
                }
                for (size_t g = 0; g < groups; ++g) {
                    const ggml_fp16_t scale = ggml_fp32_to_fp16(ws(e, int64_t(g)));
                    std::memcpy(w + total_codes + tile_index * scale_tile + g * 64 + lane * 2,
                            &scale, sizeof(scale));
                }
            }
        }
    }
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t ch = 0; ch < channels; ++ch) {
            for (size_t g = 0; g < groups; ++g) {
                auto * block = static_cast<uint8_t *>(activations->data) +
                        t * activations->nb[2] + ch * activations->nb[1] + g * activations->nb[0];
                const float scale = as(t, ch, int64_t(g));
                std::memcpy(block, &scale, sizeof(scale));
                int16_t sums[16]{};
                for (int i = 0; i < 256; ++i) {
                    const int8_t value = act(t, ch, int64_t(g) * 256 + i);
                    block[4 + i] = uint8_t(value);
                    sums[i / 16] += value;
                }
                std::memcpy(block + 260, sums, sizeof(sums));
            }
        }
        for (int64_t r = 0; r < routes; ++r) {
            const int32_t expert = int32_t((t * 3 + r * 2) % experts);
            std::memcpy(static_cast<uint8_t *>(ids->data) + t * ids->nb[1] + r * ids->nb[0],
                    &expert, sizeof(expert));
        }
    }
    if (ggml_indexed_ternary_attach_tensor(weights, nullptr) != 1) {
        cleanup();
        return false;
    }
    attached = true;
    if (!ggml_indexed_ternary_mmid_supported(weights, activations, ids, 0, false)) {
        cleanup();
        return false;
    }
    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, output);
    std::vector<uint8_t> baseline(ggml_nbytes(output));
    for (int threads = 1; threads <= 4; ++threads) {
        ggml_backend_cpu_set_n_threads(backend, threads);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            cleanup();
            return false;
        }
        if (threads == 1) {
            std::memcpy(baseline.data(), output->data, baseline.size());
            for (int64_t t = 0; t < tokens; ++t) {
                for (int64_t r = 0; r < routes; ++r) {
                    const int64_t e = (t * 3 + r * 2) % experts;
                    const int64_t ch = r % channels;
                    for (int64_t col = 0; col < n; ++col) {
                        float expected = 0.0f;
                        for (size_t g = 0; g < groups; ++g) {
                            int dot = 0;
                            for (int64_t i = 0; i < 256; ++i) {
                                const int64_t ki = int64_t(g) * 256 + i;
                                dot += weight(e, col, ki) * int(act(t, ch, ki));
                            }
                            expected += float(dot) * ws(e, int64_t(g)) * as(t, ch, int64_t(g));
                        }
                        float actual;
                        std::memcpy(&actual, static_cast<const uint8_t *>(output->data) +
                                t * output->nb[2] + r * output->nb[1] + col * output->nb[0],
                                sizeof(actual));
                        if (actual != expected) {
                            std::fprintf(stderr, "Mask32 MMID scalar mismatch t=%lld r=%lld n=%lld\n",
                                    (long long)t, (long long)r, (long long)col);
                            cleanup();
                            return false;
                        }
                    }
                }
            }
        } else if (std::memcmp(baseline.data(), output->data, baseline.size()) != 0) {
            std::fprintf(stderr, "Mask32 MMID parity failed N=%lld T=%lld R=%lld C=%lld threads=%d\n",
                    (long long)n, (long long)tokens, (long long)routes, (long long)channels, threads);
            cleanup();
            return false;
        }
    }
    std::printf("PASS Mask32 MMID N=%lld T=%lld R=%lld C=%lld exact scalar and 1/2/3/4 parity\n",
            (long long)n, (long long)tokens, (long long)routes, (long long)channels);
    cleanup();
    return true;
}
} // namespace

int main() {
    if (!test_i2s_view_contract()) {
        std::fprintf(stderr, "I2_S tensor-wide scale footer view contract failed\n");
        return 11;
    }

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == nullptr) return 1;
    ggml_init_params params{1u << 20, nullptr, true};
    ggml_context * context = ggml_init(params);
    if (context == nullptr) {
        ggml_backend_free(backend);
        return 2;
    }
    ggml_tensor * weights = ggml_new_tensor_3d(context, GGML_TYPE_Q2_0, K, N, 2);
    ggml_tensor * activations = ggml_new_tensor_3d(context, GGML_TYPE_Q8_0, K, ROUTES, TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, ROUTES, TOKENS);
    ggml_tensor * output_cached = ggml_new_tensor_3d(context, GGML_TYPE_F32, N, ROUTES, TOKENS);
    ggml_tensor * output_fresh = ggml_new_tensor_3d(context, GGML_TYPE_F32, N, ROUTES, TOKENS);
    ggml_tensor * graph_output = ggml_mul_mat_id(context, weights, activations, ids);
    ggml_tensor * rows_weights = ggml_new_tensor_2d(context, GGML_TYPE_Q2_0, K, 2);
    ggml_tensor * row_ids = ggml_new_tensor_1d(context, GGML_TYPE_I32, 2);
    ggml_tensor * rows_output = ggml_get_rows(context, rows_weights, row_ids);
    ggml_tensor * dense_weights = ggml_new_tensor_2d(context, GGML_TYPE_Q2_0, K, 2);
    ggml_tensor * dense_activations = ggml_new_tensor_2d(context, GGML_TYPE_Q8_0, K, 1);
    ggml_tensor * dense_output = ggml_mul_mat(context, dense_weights, dense_activations);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (weights == nullptr || activations == nullptr || ids == nullptr ||
        output_cached == nullptr || output_fresh == nullptr || graph_output == nullptr ||
        rows_weights == nullptr || row_ids == nullptr || rows_output == nullptr ||
        dense_weights == nullptr || dense_activations == nullptr || dense_output == nullptr ||
        buffer == nullptr) {
        ggml_free(context);
        ggml_backend_free(backend);
        return 3;
    }
    ggml_backend_cpu_set_n_threads(backend, 4);
    ggml_cgraph * graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, graph_output);
    ggml_build_forward_expand(graph, rows_output);
    ggml_build_forward_expand(graph, dense_output);
    fill_weights(weights);
    fill_get_rows_weights(rows_weights);
    fill_get_rows_weights(dense_weights);
    fill_dense_activations(dense_activations);
    fill_activations(activations, 0);
    auto * route_ids = static_cast<int32_t *>(ids->data);
    for (int token = 0; token < TOKENS; ++token) {
        route_ids[token * ROUTES + 0] = token & 1;
        route_ids[token * ROUTES + 1] = (token + 1) & 1;
    }
    const int32_t row_indices[2] = {0, 1};
    std::memcpy(row_ids->data, row_indices, sizeof(row_indices));
    if (ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1 ||
        ggml_indexed_ternary_attach_tensor(rows_weights, "n0pp") != 1 ||
        ggml_indexed_ternary_attach_tensor(dense_weights, "n0pp") != 1 ||
        !ggml_indexed_ternary_mmid_supported(weights, activations, ids, 0, false)) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 4;
    }
    const size_t workspace_bytes = ggml_indexed_ternary_mmid_workspace_size(
            weights, activations, ids, 0, false);
    const size_t batch_tokens = ggml_indexed_ternary_mmid_batch_tokens(
            weights, activations, ids, 0, false);
    const size_t alignment = std::max(size_t(64),
            ggml_indexed_ternary_mmid_workspace_alignment(weights, activations, ids, 0, false));
    if (workspace_bytes == 0 || batch_tokens != TOKENS ||
        (alignment & (alignment - 1)) != 0) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 5;
    }
    const size_t reported_alignment = ggml_indexed_ternary_mmid_workspace_alignment(
            weights, activations, ids, 0, false);
    if (!test_state_and_route_cache_lifecycle(weights, activations, ids,
            workspace_bytes, reported_alignment, batch_tokens)) {
        std::fprintf(stderr, "CPU ternary state/route cache lifecycle stress failed\n");
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 12;
    }
    if (std::getenv("GGML_TERNARY_CACHE_STRESS_ONLY") != nullptr) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        std::puts("CPU ternary state/route cache lifecycle stress: PASS");
        return 0;
    }
    std::vector<uint8_t> cached_storage(workspace_bytes + alignment - 1);
    std::vector<uint8_t> fresh_storage(workspace_bytes + alignment - 1);
    void * cached_workspace = aligned_workspace(cached_storage, alignment);
    void * fresh_workspace = aligned_workspace(fresh_storage, alignment);

    for (int generation = 0; generation < 2; ++generation) {
        fill_activations(activations, generation);
        if (!run_cached(weights, activations, ids, output_cached,
                        cached_workspace, workspace_bytes) ||
            !run_fresh(weights, activations, ids, output_fresh,
                       fresh_workspace, workspace_bytes) ||
            std::memcmp(output_cached->data, output_fresh->data,
                    ggml_nbytes(output_cached)) != 0 ||
            ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
            std::memcmp(graph_output->data, output_fresh->data,
                    ggml_nbytes(output_fresh)) != 0) {
            std::fprintf(stderr, "CPU ternary MMID workspace mismatch at generation %d\n", generation);
            ggml_indexed_ternary_release_tensor(weights);
            ggml_indexed_ternary_release_tensor(rows_weights);
            ggml_indexed_ternary_release_tensor(dense_weights);
            ggml_backend_buffer_free(buffer);
            ggml_free(context);
            ggml_backend_free(backend);
            return 6;
        }
    }

    if (!run_padded_token_stride(weights, activations, ids, output_cached,
            output_fresh->data, workspace_bytes, alignment)) {
        std::fprintf(stderr, "CPU ternary MMID padded token stride handling failed\n");
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 13;
    }

    const auto * decoded_rows = static_cast<const float *>(rows_output->data);
    const float expected[4] = {-0.5f, 0.0f, 0.5f, 0.5f};
    for (size_t i = 0; i < size_t(K * 2); ++i) {
        if (decoded_rows[i] != expected[i & 3u]) {
            std::fprintf(stderr, "CPU ternary GET_ROWS mismatch at element %zu\n", i);
            ggml_indexed_ternary_release_tensor(weights);
            ggml_indexed_ternary_release_tensor(rows_weights);
            ggml_backend_buffer_free(buffer);
            ggml_free(context);
            ggml_backend_free(backend);
            return 7;
        }
    }

    if (!run_stq1_dense_integration(backend)) {
        std::fprintf(stderr, "GGML STQ1_0 dense OperationDesc integration failed\n");
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 10;
    }

    if (!run_mask32_dense_static_range(backend, 385, 1) ||
        !run_mask32_dense_static_range(backend, 385, 2) ||
        !run_mask32_dense_static_range(backend, 385, 3) ||
        !run_mask32_dense_static_range(backend, 17, 1) ||
        !run_mask32_dense_static_range(backend, 385, 7) ||
        !run_mask32_mmid_parallel(backend, 385, 1, 8, 1) ||
        !run_mask32_mmid_parallel(backend, 385, 1, 8, 8) ||
        !run_mask32_mmid_parallel(backend, 17, 1, 2, 1) ||
        !run_mask32_mmid_parallel(backend, 129, 2, 1, 1) ||
        !run_mask32_mmid_parallel(backend, 385, 17, 8, 1) ||
        !run_mask32_mmid_parallel(backend, 385, 33, 8, 8)) {
        std::fprintf(stderr, "GGML Mask32 parallel integration failed\n");
        ggml_backend_free(backend);
        return 14;
    }

    const size_t dense_workspace_bytes = ggml_indexed_ternary_workspace_size(dense_weights);
    const size_t dense_alignment = std::max(size_t(64),
            ggml_indexed_ternary_workspace_alignment(dense_weights));
    if ((dense_alignment & (dense_alignment - 1)) != 0) {
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 8;
    }
    std::vector<uint8_t> dense_storage(dense_workspace_bytes + dense_alignment - 1);
    float dense_reference[2]{};
    if (!ggml_indexed_ternary_execute_row(dense_weights, dense_activations->data,
                ggml_nbytes(dense_activations), dense_reference, sizeof(dense_reference),
                0, 2, aligned_workspace(dense_storage, dense_alignment), dense_workspace_bytes) ||
        std::memcmp(dense_output->data, dense_reference, sizeof(dense_reference)) != 0) {
        std::fprintf(stderr, "CPU ternary MUL_MAT differs from the indexed-exec row reference\n");
        ggml_indexed_ternary_release_tensor(weights);
        ggml_indexed_ternary_release_tensor(rows_weights);
        ggml_indexed_ternary_release_tensor(dense_weights);
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return 9;
    }

    std::puts("CPU ternary GET_ROWS, MUL_MAT, MMID workspace reuse, and STQ1_0 assembly dispatch: PASS");
    ggml_indexed_ternary_release_tensor(weights);
    ggml_indexed_ternary_release_tensor(rows_weights);
    ggml_indexed_ternary_release_tensor(dense_weights);
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return 0;
}
