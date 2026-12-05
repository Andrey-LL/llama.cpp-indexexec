#include "q2lut.cuh"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-common.h"
#include "ggml-cpu/ternary-operation.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

class TestPool final : public ggml_cuda_pool {
public:
    ~TestPool() override {
        for (void * pointer : allocations_) cudaFree(pointer);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * pointer = nullptr;
        if (cudaMalloc(&pointer, size) != cudaSuccess) return nullptr;
        if (actual_size) *actual_size = size;
        allocations_.push_back(pointer);
        return pointer;
    }

    void free(void *, size_t) override {}

private:
    std::vector<void *> allocations_;
};

uint16_t half_bits(float value) {
    const __half converted = __float2half_rn(value);
    uint16_t bits = 0;
    std::memcpy(&bits, &converted, sizeof(bits));
    return bits;
}

float half_float(uint16_t value) {
    __half converted;
    std::memcpy(&converted, &value, sizeof(value));
    return __half2float(converted);
}

void set_q8_scale(block_q8_1 & block, float value) {
    const uint16_t bits = half_bits(value);
    std::memcpy(&block, &bits, sizeof(bits));
}

float get_q8_scale(const block_q8_1 & block) {
    uint16_t bits = 0;
    std::memcpy(&bits, &block, sizeof(bits));
    return half_float(bits);
}

bool check_cuda(cudaError_t status, const char * where) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
    return false;
}

void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

bool run_runtime_upload_cabi_operation() {
    constexpr int K = 128;
    constexpr int N = 32;
    constexpr int B = 3;
    constexpr int q2_blocks = K / QK2_0;
    constexpr int q8_blocks = K / QK8_1;
    constexpr int activation_stride_blocks = q8_blocks + 1;
    constexpr int output_stride = N + 3;
    constexpr float sentinel = -31.75f;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "cannot initialize CUDA backend for C ABI upload test\n");
        return false;
    }

    ggml_init_params params{};
    params.mem_size = 1u << 20;
    params.no_alloc = true;
    ggml_context * context = ggml_init(params);
    if (!context) {
        ggml_backend_free(backend);
        return false;
    }
    ggml_tensor * weight_tensor = ggml_new_tensor_2d(context, GGML_TYPE_Q2_0, K, N);
    if (!weight_tensor) {
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    ggml_set_name(weight_tensor, "synthetic_opdesc_upload_weight");
    if (ggml_indexed_ternary_attach_tensor(weight_tensor, "n0pp") != 1) {
        std::fprintf(stderr, "could not attach the synthetic n0pp contract to upload weights\n");
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_buffer_t weight_buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!weight_buffer) {
        ggml_indexed_ternary_release_tensor(weight_tensor);
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<block_q2_0> q2_host(size_t(N) * q2_blocks);
    for (int output = 0; output < N; ++output) {
        for (int qb = 0; qb < q2_blocks; ++qb) {
            block_q2_0 & block = q2_host[size_t(output) * q2_blocks + qb];
            const uint16_t scale = half_bits(0.125f + 0.0625f * float(output % 5 + qb));
            std::memcpy(&block.d, &scale, sizeof(scale));
            std::memset(block.qs, 0, sizeof(block.qs));
            for (int lane = 0; lane < QK2_0; ++lane) {
                const int k = qb * QK2_0 + lane;
                const uint8_t code = uint8_t((output * 5 + k * 7) % 4);
                block.qs[lane / 4] |= uint8_t(code << (2 * (lane % 4)));
            }
        }
    }

    cudaStream_t stream = nullptr;
    block_q8_1 * device_activations = nullptr;
    float * device_output = nullptr;
    std::vector<block_q8_1> activation_host(
            size_t(B - 1) * activation_stride_blocks + q8_blocks);
    std::vector<float> output_host(size_t(B) * output_stride, sentinel);
    std::vector<uint8_t> uploaded_bytes;
    TestPool pool;
    bool ok = false;
    if (!check_cuda(cudaStreamCreate(&stream), "create upload/repack stream") ||
        !check_cuda(cudaMalloc(&device_activations,
                activation_host.size() * sizeof(block_q8_1)), "allocate upload/repack Q8") ||
        !check_cuda(cudaMalloc(&device_output,
                output_host.size() * sizeof(float)), "allocate upload/repack output")) {
        goto cleanup_upload_repack;
    }
    for (int row = 0; row < B; ++row) {
        for (int qb = 0; qb < q8_blocks; ++qb) {
            block_q8_1 & block = activation_host[size_t(row) * activation_stride_blocks + qb];
            set_q8_scale(block, 0.0625f * float(1 + row + qb));
            for (int lane = 0; lane < QK8_1; ++lane) {
                block.qs[lane] = int8_t((row * 47 + qb * 29 + lane * 13) % 256 - 128);
            }
        }
    }
    if (ggml_backend_buffer_get_alloc_size(weight_buffer, weight_tensor) < ggml_nbytes(weight_tensor) ||
        !check_cuda(cudaMemcpy(device_activations, activation_host.data(),
                activation_host.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice),
                "upload upload/repack Q8") ||
        !check_cuda(cudaMemcpy(device_output, output_host.data(),
                output_host.size() * sizeof(float), cudaMemcpyHostToDevice),
                "initialize upload/repack output")) {
        goto cleanup_upload_repack;
    }

    // Exercise the Runtime's ordinary CUDA upload hook with an explicit
    // contract. Upload preserves the exact source bytes and allocates no
    // shadow selector/bit-plane storage.
    ggml_backend_tensor_set(weight_tensor, q2_host.data(), 0,
            q2_host.size() * sizeof(block_q2_0));
    uploaded_bytes.resize(ggml_nbytes(weight_tensor));
    if (!check_cuda(cudaMemcpy(uploaded_bytes.data(), weight_tensor->data,
            uploaded_bytes.size(), cudaMemcpyDeviceToHost), "read back raw uploaded weights") ||
        std::memcmp(uploaded_bytes.data(), q2_host.data(), uploaded_bytes.size()) != 0) {
        std::fprintf(stderr, "Runtime CUDA upload changed the source weight bytes\n");
        goto cleanup_upload_repack;
    }

    ggml_cuda_mul_mat_vec_q2lut(weight_tensor, weight_tensor->data,
            device_activations, device_output,
            K, N, B, activation_stride_blocks, output_stride, false, QK2_0,
            pool, stream);
    if (!check_cuda(cudaStreamSynchronize(stream), "execute uploaded C ABI weights")) {
        goto cleanup_upload_repack;
    }
    if (!check_cuda(cudaMemcpy(output_host.data(), device_output,
            output_host.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "download uploaded OperationDesc output")) {
        goto cleanup_upload_repack;
    }

    for (int row = 0; row < B; ++row) {
        for (int output = 0; output < N; ++output) {
            float expected = 0.0f;
            for (int group = 0; group < q2_blocks; ++group) {
                float partial = 0.0f;
                for (int block_in_group = 0; block_in_group < QK2_0 / QK8_1; ++block_in_group) {
                    const int qb = group * (QK2_0 / QK8_1) + block_in_group;
                    const block_q8_1 & activation = activation_host[
                            size_t(row) * activation_stride_blocks + qb];
                    int dot = 0;
                    for (int lane = 0; lane < QK8_1; ++lane) {
                        const int k = qb * QK8_1 + lane;
                        const block_q2_0 & weight_block =
                                q2_host[size_t(output) * q2_blocks + k / QK2_0];
                        const int local = k % QK2_0;
                        const int code = (weight_block.qs[local / 4] >>
                                (2 * (local % 4))) & 3;
                        const int trit = code == 0 ? -1 : code == 1 ? 0 : 1;
                        dot += trit * int(activation.qs[lane]);
                    }
                    partial = std::fma(float(dot), get_q8_scale(activation), partial);
                }
                const block_q2_0 & scale_block = q2_host[size_t(output) * q2_blocks + group];
                uint16_t scale_bits = 0;
                std::memcpy(&scale_bits, &scale_block.d, sizeof(scale_bits));
                expected = std::fma(partial, half_float(scale_bits), expected);
            }
            const size_t index = size_t(row) * output_stride + output;
            if (std::memcmp(&output_host[index], &expected, sizeof(expected)) != 0) {
                std::fprintf(stderr,
                        "Runtime upload C ABI mismatch row=%d output=%d got=%.9g expected=%.9g\n",
                        row, output, output_host[index], expected);
                goto cleanup_upload_repack;
            }
        }
        for (int output = N; output < output_stride; ++output) {
            if (output_host[size_t(row) * output_stride + output] != sentinel) {
                std::fprintf(stderr, "Runtime upload/repack modified output padding\n");
                goto cleanup_upload_repack;
            }
        }
    }
    ok = true;

cleanup_upload_repack:
    if (stream) cudaStreamSynchronize(stream);
    ggml_indexed_ternary_release_tensor(weight_tensor);
    if (device_output) cudaFree(device_output);
    if (device_activations) cudaFree(device_activations);
    if (stream) cudaStreamDestroy(stream);
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return ok;
}

bool run_runtime_graph_operation_v2() {
    constexpr int K = 128;
    constexpr int N = 32;
    constexpr int B = 3;
    constexpr int q2_blocks = K / QK2_0;

    ggml_backend_t backend = nullptr;
    ggml_context * weight_context = nullptr;
    ggml_context * activation_context = nullptr;
    ggml_context * first_output_context = nullptr;
    ggml_context * operation_output_context = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    ggml_backend_buffer_t activation_buffer = nullptr;
    ggml_backend_buffer_t first_output_buffer = nullptr;
    ggml_backend_buffer_t operation_output_buffer = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * activations = nullptr;
    ggml_tensor * first_output = nullptr;
    ggml_tensor * operation_output = nullptr;
    bool ok = false;

    const auto run = [&]() {
        backend = ggml_backend_cuda_init(0);
        if (!backend) return false;

        ggml_init_params params{};
        params.mem_size = 1u << 20;
        params.no_alloc = true;
        weight_context = ggml_init(params);
        activation_context = ggml_init(params);
        first_output_context = ggml_init(params);
        operation_output_context = ggml_init(params);
        if (!weight_context || !activation_context || !first_output_context ||
                !operation_output_context) return false;

        weights = ggml_new_tensor_2d(weight_context, GGML_TYPE_Q2_0, K, N);
        activations = ggml_new_tensor_2d(activation_context, GGML_TYPE_F32, K, B);
        if (!weights || !activations) return false;
        ggml_set_name(weights, "synthetic_opdesc_graph_weight");
        ggml_set_name(activations, "synthetic_opdesc_graph_activation");
        if (ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1) {
            std::fprintf(stderr, "could not attach the synthetic n0pp contract to dense graph weights\n");
            return false;
        }

        first_output = ggml_mul_mat(first_output_context, weights, activations);
        operation_output = ggml_mul_mat(operation_output_context, weights, activations);
        if (!first_output || !operation_output) return false;
        ggml_cgraph * first_graph = ggml_new_graph_custom(
                first_output_context, GGML_DEFAULT_GRAPH_SIZE, false);
        ggml_cgraph * operation_graph = ggml_new_graph_custom(
                operation_output_context, GGML_DEFAULT_GRAPH_SIZE, false);
        if (!first_graph || !operation_graph) return false;
        ggml_build_forward_expand(first_graph, first_output);
        ggml_build_forward_expand(operation_graph, operation_output);

        weight_buffer = ggml_backend_alloc_ctx_tensors(weight_context, backend);
        activation_buffer = ggml_backend_alloc_ctx_tensors(activation_context, backend);
        first_output_buffer = ggml_backend_alloc_ctx_tensors(first_output_context, backend);
        operation_output_buffer = ggml_backend_alloc_ctx_tensors(operation_output_context, backend);
        if (!weight_buffer || !activation_buffer || !first_output_buffer ||
                !operation_output_buffer) return false;
        ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<block_q2_0> host_weights(size_t(N) * q2_blocks);
        for (int row = 0; row < N; ++row) {
            for (int block = 0; block < q2_blocks; ++block) {
                block_q2_0 & q2 = host_weights[size_t(row) * q2_blocks + block];
                const uint16_t scale = half_bits(0.125f + 0.0625f * float(row % 5 + block));
                std::memcpy(&q2.d, &scale, sizeof(scale));
                std::memset(q2.qs, 0, sizeof(q2.qs));
                for (int lane = 0; lane < QK2_0; ++lane) {
                    const int k = block * QK2_0 + lane;
                    const uint8_t code = uint8_t((row * 5 + k * 7) % 4);
                    q2.qs[lane / 4] |= uint8_t(code << (2 * (lane % 4)));
                }
            }
        }
        std::vector<float> host_activations(size_t(K) * B);
        for (int row = 0; row < B; ++row) {
            for (int k = 0; k < K; ++k) {
                host_activations[size_t(row) * K + k] =
                        0.03125f * float((row * 29 + k * 11) % 127 - 63);
            }
        }
        ggml_backend_tensor_set(activations, host_activations.data(), 0,
                host_activations.size() * sizeof(float));

        std::vector<float> first_values(size_t(N) * B);
        std::vector<float> operation_values(size_t(N) * B);
        // An explicit contract stays on the library path with the native
        // Runtime Q2 lookup disabled.
        set_env("GGML_CUDA_Q2LUT", "0");
        ggml_backend_tensor_set(weights, host_weights.data(), 0,
                host_weights.size() * sizeof(block_q2_0));
        if (ggml_backend_graph_compute(backend, first_graph) != GGML_STATUS_SUCCESS ||
                !check_cuda(cudaDeviceSynchronize(), "run mapped ternary graph")) return false;
        if (!check_cuda(cudaMemcpy(first_values.data(), first_output->data,
                first_values.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "download first mapped ternary graph output")) return false;

        set_env("GGML_CUDA_Q2LUT", "1");
        ggml_backend_tensor_set(weights, host_weights.data(), 0,
                host_weights.size() * sizeof(block_q2_0));
        if (ggml_backend_graph_compute(backend, operation_graph) != GGML_STATUS_SUCCESS ||
                !check_cuda(cudaDeviceSynchronize(), "run OperationDesc Q2 graph")) return false;
        if (!check_cuda(cudaMemcpy(operation_values.data(), operation_output->data,
                operation_values.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "download OperationDesc Q2 graph output")) return false;

        bool saw_nonzero = false;
        for (size_t i = 0; i < first_values.size(); ++i) {
            if (std::memcmp(&first_values[i], &operation_values[i], sizeof(float)) != 0) {
                std::fprintf(stderr,
                        "Runtime graph repeated OperationDesc mismatch index=%zu first=%.9g second=%.9g\n",
                        i, first_values[i], operation_values[i]);
                return false;
            }
            saw_nonzero = saw_nonzero || operation_values[i] != 0.0f;
        }
        if (!saw_nonzero) {
            std::fprintf(stderr, "Runtime dense graph produced only zero outputs\n");
            return false;
        }
        return true;
    };

    ok = run();
    if (weights) ggml_indexed_ternary_release_tensor(weights);
    if (operation_output_buffer) ggml_backend_buffer_free(operation_output_buffer);
    if (first_output_buffer) ggml_backend_buffer_free(first_output_buffer);
    if (activation_buffer) ggml_backend_buffer_free(activation_buffer);
    if (weight_buffer) ggml_backend_buffer_free(weight_buffer);
    if (operation_output_context) ggml_free(operation_output_context);
    if (first_output_context) ggml_free(first_output_context);
    if (activation_context) ggml_free(activation_context);
    if (weight_context) ggml_free(weight_context);
    if (backend) ggml_backend_free(backend);
    return ok;
}

bool run_runtime_stq1_cuda_operation() {
    constexpr int K = 512;
    constexpr int N = 35;
    constexpr int B = 3;
    constexpr int blocks_k = K / 256;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "cannot initialize CUDA backend for STQ1_0 C ABI test\n");
        return false;
    }

    ggml_init_params params{};
    params.mem_size = 1u << 20;
    params.no_alloc = true;
    ggml_context * context = ggml_init(params);
    if (!context) {
        ggml_backend_free(backend);
        return false;
    }
    ggml_tensor * weights = ggml_new_tensor_2d(context, GGML_TYPE_STQ1_0, K, N);
    ggml_tensor * activations = ggml_new_tensor_2d(context, GGML_TYPE_F32, K, B);
    ggml_tensor * output = weights && activations
            ? ggml_mul_mat(context, weights, activations) : nullptr;
    ggml_cgraph * graph = output
            ? ggml_new_graph_custom(context, GGML_DEFAULT_GRAPH_SIZE, false) : nullptr;
    if (!weights || !activations || !output || !graph) {
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    ggml_build_forward_expand(graph, output);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    if (!buffer) {
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<block_stq1_0> host_weights(size_t(N) * blocks_k);
    for (int n = 0; n < N; ++n) {
        for (int block_index = 0; block_index < blocks_k; ++block_index) {
            block_stq1_0 & block = host_weights[size_t(n) * blocks_k + block_index];
            std::memset(&block, 0, sizeof(block));
            const uint16_t scale = half_bits(0.125f + 0.03125f * float(n % 7 + block_index));
            std::memcpy(&block.d, &scale, sizeof(scale));
            for (int group = 0; group < 64; ++group) {
                const uint8_t slot = uint8_t((n * 3 + block_index * 5 + group * 7) & 15);
                const uint8_t flip = uint8_t((n + block_index + group) & 1);
                block.qs[group / 2] |= uint8_t(slot << ((group & 1) * 4));
                block.sign[group / 8] |= uint8_t(flip << (group & 7));
            }
        }
    }
    std::vector<float> host_activations(size_t(B) * K);
    for (int row = 0; row < B; ++row) {
        for (int k = 0; k < K; ++k) {
            host_activations[size_t(row) * K + k] =
                    0.0078125f * float((row * 43 + k * 17) % 255 - 127);
        }
    }
    std::vector<int8_t> q8_codes(size_t(B) * K);
    std::vector<float> q8_scales(size_t(B) * blocks_k);
    for (int row = 0; row < B; ++row) {
        for (int block_index = 0; block_index < blocks_k; ++block_index) {
            const float * input = host_activations.data() + size_t(row) * K + block_index * 256;
            int max_index = 0;
            float max_abs = 0.0f;
            for (int i = 0; i < 256; ++i) {
                const float abs_value = std::fabs(input[i]);
                if (abs_value > max_abs) {
                    max_abs = abs_value;
                    max_index = i;
                }
            }
            const size_t scale_index = size_t(row) * blocks_k + block_index;
            if (max_abs == 0.0f) {
                q8_scales[scale_index] = 0.0f;
                std::fill_n(q8_codes.data() + size_t(row) * K + block_index * 256,
                        256, int8_t(0));
                continue;
            }
            const float inverse_scale = -127.0f / input[max_index];
            q8_scales[scale_index] = 1.0f / inverse_scale;
            for (int i = 0; i < 256; ++i) {
                const int quant = int(std::nearbyint(inverse_scale * input[i]));
                q8_codes[size_t(row) * K + block_index * 256 + i] =
                        int8_t(std::clamp(quant, -127, 127));
            }
        }
    }

    ggml_backend_tensor_set(weights, host_weights.data(), 0,
            host_weights.size() * sizeof(block_stq1_0));
    ggml_backend_tensor_set(activations, host_activations.data(), 0,
            host_activations.size() * sizeof(float));
    const ggml_status graph_status = ggml_backend_graph_compute(backend, graph);
    if (graph_status != GGML_STATUS_SUCCESS ||
        !check_cuda(cudaDeviceSynchronize(), "execute STQ1_0 OperationDesc graph")) {
        std::fprintf(stderr, "Runtime STQ1_0 OperationDesc graph failed: %s\n",
                ggml_status_to_string(graph_status));
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }

    std::vector<float> output_host(size_t(B) * N);
    if (!check_cuda(cudaMemcpy(output_host.data(), output->data,
            output_host.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "download STQ1_0 OperationDesc output")) {
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
        ggml_backend_free(backend);
        return false;
    }
    for (int row = 0; row < B; ++row) {
        for (int n = 0; n < N; ++n) {
            float expected = 0.0f;
            for (int block_index = 0; block_index < blocks_k; ++block_index) {
                const block_stq1_0 & block = host_weights[size_t(n) * blocks_k + block_index];
                int integer_sum = 0;
                for (int group = 0; group < 64; ++group) {
                    const uint8_t slot = uint8_t((block.qs[group / 2] >> ((group & 1) * 4)) & 15);
                    const int zero = (slot >> 2) & 3;
                    const int tail = slot & 3;
                    const int base = block_index * 256 + (group >> 4) * 64 + (group & 15);
                    const int x[4] = {
                        int(q8_codes[size_t(row) * K + base]),
                        int(q8_codes[size_t(row) * K + base + 16]),
                        int(q8_codes[size_t(row) * K + base + 32]),
                        int(q8_codes[size_t(row) * K + base + 48]),
                    };
                    int dot = x[0] + x[1] + x[2] + x[3] - x[zero];
                    const int second = zero < 2 ? x[2] : x[1];
                    const int third = zero == 3 ? x[2] : x[3];
                    dot -= (tail & 1) * 2 * second;
                    dot -= ((tail >> 1) & 1) * 2 * third;
                    const int flip = (block.sign[group / 8] >> (group & 7)) & 1;
                    integer_sum += dot * (1 - 2 * flip);
                }
                const float activation_partial = std::fma(float(integer_sum),
                        q8_scales[size_t(row) * blocks_k + block_index], 0.0f);
                uint16_t weight_scale_bits = 0;
                std::memcpy(&weight_scale_bits, &block.d, sizeof(weight_scale_bits));
                expected = std::fma(activation_partial,
                        half_float(weight_scale_bits), expected);
            }
            const size_t index = size_t(row) * N + n;
            if (std::memcmp(&output_host[index], &expected, sizeof(expected)) != 0) {
                std::fprintf(stderr,
                        "STQ1_0 OperationDesc mismatch row=%d output=%d got=%.9g expected=%.9g\n",
                        row, n, output_host[index], expected);
                ggml_backend_buffer_free(buffer);
                ggml_free(context);
                ggml_backend_free(backend);
                return false;
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
    ggml_backend_free(backend);
    return true;
}

bool run_runtime_graph_mmid_operation_v2() {
    constexpr int K = 128;
    constexpr int N = 32;
    constexpr int experts = 2;
    constexpr int channels = 2;
    constexpr int tokens = 2;
    constexpr int top_k = 4;
    constexpr int q2_blocks = K / QK2_0;

    ggml_backend_t backend = nullptr;
    ggml_context * weight_context = nullptr;
    ggml_context * activation_context = nullptr;
    ggml_context * ids_context = nullptr;
    ggml_context * first_output_context = nullptr;
    ggml_context * operation_output_context = nullptr;
    ggml_backend_buffer_t weight_buffer = nullptr;
    ggml_backend_buffer_t activation_buffer = nullptr;
    ggml_backend_buffer_t ids_buffer = nullptr;
    ggml_backend_buffer_t first_output_buffer = nullptr;
    ggml_backend_buffer_t operation_output_buffer = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * activations = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * first_output = nullptr;
    ggml_tensor * operation_output = nullptr;
    bool ok = false;

    const auto run = [&]() {
        backend = ggml_backend_cuda_init(0);
        if (!backend) return false;

        ggml_init_params params{};
        params.mem_size = 1u << 20;
        params.no_alloc = true;
        weight_context = ggml_init(params);
        activation_context = ggml_init(params);
        ids_context = ggml_init(params);
        first_output_context = ggml_init(params);
        operation_output_context = ggml_init(params);
        if (!weight_context || !activation_context || !ids_context ||
                !first_output_context || !operation_output_context) return false;

        weights = ggml_new_tensor_3d(weight_context, GGML_TYPE_Q2_0, K, N, experts);
        activations = ggml_new_tensor_3d(activation_context, GGML_TYPE_F32,
                K, channels, tokens);
        ids = ggml_new_tensor_2d(ids_context, GGML_TYPE_I32, top_k, tokens);
        if (!weights || !activations || !ids) return false;
        ggml_set_name(weights, "synthetic_opdesc_mmid_graph_weight");
        ggml_set_name(activations, "synthetic_opdesc_mmid_graph_activation");
        ggml_set_name(ids, "synthetic_opdesc_mmid_graph_ids");
        if (ggml_indexed_ternary_attach_tensor(weights, "n0pp") != 1) {
            std::fprintf(stderr, "could not attach the synthetic n0pp contract to MMID graph weights\n");
            return false;
        }

        first_output = ggml_mul_mat_id(first_output_context, weights, activations, ids);
        operation_output = ggml_mul_mat_id(
                operation_output_context, weights, activations, ids);
        if (!first_output || !operation_output) return false;
        ggml_cgraph * first_graph = ggml_new_graph_custom(
                first_output_context, GGML_DEFAULT_GRAPH_SIZE, false);
        ggml_cgraph * operation_graph = ggml_new_graph_custom(
                operation_output_context, GGML_DEFAULT_GRAPH_SIZE, false);
        if (!first_graph || !operation_graph) return false;
        ggml_build_forward_expand(first_graph, first_output);
        ggml_build_forward_expand(operation_graph, operation_output);

        weight_buffer = ggml_backend_alloc_ctx_tensors(weight_context, backend);
        activation_buffer = ggml_backend_alloc_ctx_tensors(activation_context, backend);
        ids_buffer = ggml_backend_alloc_ctx_tensors(ids_context, backend);
        first_output_buffer = ggml_backend_alloc_ctx_tensors(first_output_context, backend);
        operation_output_buffer = ggml_backend_alloc_ctx_tensors(operation_output_context, backend);
        if (!weight_buffer || !activation_buffer || !ids_buffer ||
                !first_output_buffer || !operation_output_buffer) return false;
        ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::vector<block_q2_0> host_weights(size_t(experts) * N * q2_blocks);
        for (int expert = 0; expert < experts; ++expert) {
            for (int row = 0; row < N; ++row) {
                for (int block = 0; block < q2_blocks; ++block) {
                    block_q2_0 & q2 = host_weights[
                            (size_t(expert) * N + row) * q2_blocks + block];
                    const uint16_t scale = half_bits(
                            0.125f + 0.0625f * float(expert + row % 5 + block));
                    std::memcpy(&q2.d, &scale, sizeof(scale));
                    std::memset(q2.qs, 0, sizeof(q2.qs));
                    for (int lane = 0; lane < QK2_0; ++lane) {
                        const int k = block * QK2_0 + lane;
                        const uint8_t code = uint8_t((expert * 11 + row * 5 + k * 7) % 4);
                        q2.qs[lane / 4] |= uint8_t(code << (2 * (lane % 4)));
                    }
                }
            }
        }
        std::vector<float> host_activations(size_t(tokens) * channels * K);
        for (int token = 0; token < tokens; ++token) {
            for (int channel = 0; channel < channels; ++channel) {
                for (int k = 0; k < K; ++k) {
                    const size_t row = size_t(token) * channels + channel;
                    host_activations[row * K + k] =
                            0.03125f * float((int(row) * 29 + k * 11) % 127 - 63);
                }
            }
        }
        const int32_t host_ids[tokens][top_k] = {
            {0, 1, 99, 0}, {1, 0, 1, 99}
        };
        int32_t valid_ids[tokens][top_k];
        for (int token = 0; token < tokens; ++token) {
            for (int slot = 0; slot < top_k; ++slot) {
                valid_ids[token][slot] = host_ids[token][slot] < experts
                        ? host_ids[token][slot] : 0;
            }
        }
        ggml_backend_tensor_set(activations, host_activations.data(), 0,
                host_activations.size() * sizeof(float));
        ggml_backend_tensor_set(ids, valid_ids, 0, sizeof(valid_ids));

        std::vector<float> first_values(size_t(tokens) * top_k * N);
        std::vector<float> operation_values(size_t(tokens) * top_k * N);
        set_env("GGML_CUDA_Q2LUT", "0");
        ggml_backend_tensor_set(weights, host_weights.data(), 0,
                host_weights.size() * sizeof(block_q2_0));
        if (ggml_backend_graph_compute(backend, first_graph) != GGML_STATUS_SUCCESS ||
                !check_cuda(cudaDeviceSynchronize(), "run mapped ternary MMID graph")) return false;
        if (!check_cuda(cudaMemcpy(first_values.data(), first_output->data,
                first_values.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "download first mapped ternary MMID graph output")) return false;

        // The first pass substitutes expert zero for invalid routes. The
        // second pass sends the original invalid IDs and verifies OperationDesc
        // writes zero for those slots while preserving the local routes.
        ggml_backend_tensor_set(ids, host_ids, 0, sizeof(host_ids));
        set_env("GGML_CUDA_Q2LUT", "1");
        // Exercise partial flattened uploads without changing the source
        // format used by the library's weight preparation.
        const size_t row_bytes = size_t(q2_blocks) * sizeof(block_q2_0);
        const auto upload_flat_rows = [&](size_t first, size_t count) {
            ggml_backend_tensor_set(weights,
                    host_weights.data() + first * size_t(q2_blocks),
                    first * row_bytes, count * row_bytes);
        };
        upload_flat_rows(17, 20); // expert 0 rows 17..31, then expert 1 rows 0..4
        upload_flat_rows(0, 17);
        upload_flat_rows(37, 27);
        if (ggml_backend_graph_compute(backend, operation_graph) != GGML_STATUS_SUCCESS ||
                !check_cuda(cudaDeviceSynchronize(), "run OperationDesc Q2 MMID graph")) return false;
        if (!check_cuda(cudaMemcpy(operation_values.data(), operation_output->data,
                operation_values.size() * sizeof(float), cudaMemcpyDeviceToHost),
                "download OperationDesc Q2 MMID graph output")) return false;

        bool saw_nonzero_local_route = false;
        for (size_t i = 0; i < first_values.size(); ++i) {
            const int token = int(i / (size_t(top_k) * N));
            const int slot = int((i / N) % top_k);
            if (host_ids[token][slot] >= experts) continue;
            if (std::memcmp(&first_values[i], &operation_values[i], sizeof(float)) != 0) {
                std::fprintf(stderr,
                            "Runtime MMID repeated OperationDesc mismatch index=%zu first=%.9g second=%.9g\n",
                            i, first_values[i], operation_values[i]);
                return false;
            }
            if (host_ids[i / (size_t(top_k) * N)][slot] < experts) {
                saw_nonzero_local_route = saw_nonzero_local_route || operation_values[i] != 0.0f;
            }
        }
        if (!saw_nonzero_local_route) {
            std::fprintf(stderr, "Runtime MMID graph produced only zero outputs for local experts\n");
            return false;
        }
        for (int token = 0; token < tokens; ++token) {
            for (int slot = 0; slot < top_k; ++slot) {
                if (host_ids[token][slot] >= experts) {
                    for (int output = 0; output < N; ++output) {
                        const size_t index =
                                (size_t(token) * top_k + slot) * N + output;
                        if (operation_values[index] != 0.0f) {
                            std::fprintf(stderr,
                                    "Runtime MMID graph non-local expert output is nonzero token=%d slot=%d output=%d\n",
                                    token, slot, output);
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    };

    ok = run();
    if (weights) ggml_indexed_ternary_release_tensor(weights);
    if (operation_output_buffer) ggml_backend_buffer_free(operation_output_buffer);
    if (first_output_buffer) ggml_backend_buffer_free(first_output_buffer);
    if (ids_buffer) ggml_backend_buffer_free(ids_buffer);
    if (activation_buffer) ggml_backend_buffer_free(activation_buffer);
    if (weight_buffer) ggml_backend_buffer_free(weight_buffer);
    if (operation_output_context) ggml_free(operation_output_context);
    if (first_output_context) ggml_free(first_output_context);
    if (ids_context) ggml_free(ids_context);
    if (activation_context) ggml_free(activation_context);
    if (weight_context) ggml_free(weight_context);
    if (backend) ggml_backend_free(backend);
    return ok;
}

} // namespace

int main() {
    if (!check_cuda(cudaSetDevice(0), "cudaSetDevice")) return 1;
    set_env("GGML_CUDA_Q2LUT", nullptr);
    if (!run_runtime_upload_cabi_operation()) return 1;
    if (!run_runtime_graph_operation_v2()) return 1;
    if (!run_runtime_stq1_cuda_operation()) return 1;
    if (!run_runtime_graph_mmid_operation_v2()) return 1;
    set_env("GGML_CUDA_Q2LUT", nullptr);
    std::puts("indexed-exec C ABI CUDA upload, dense and routed GGML graph checks passed.");
    return 0;
}
