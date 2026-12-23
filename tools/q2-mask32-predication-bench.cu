// GTX 960M standalone probe for Q2 mask32 predication.
// One warp owns 32 output rows. For each K position one uint32 per bitplane
// contains the 32 row codes, so the activation is reused by the whole warp.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t e, const char * where) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct DeviceData {
    int rows;
    int k;
    uint32_t * mask0;
    uint32_t * mask1;
    uint64_t * packed_masks;
    int8_t * expanded;
    int8_t * activations;
    int32_t * output;
};

static __device__ __forceinline__ int q2_value(uint32_t m0, uint32_t m1, int lane) {
    const int b0 = (m0 >> lane) & 1;
    const int b1 = (m1 >> lane) & 1;
    return b0 + (b1 << 1) - 1;
}

__global__ void q2_expanded_gemv(const int8_t * __restrict__ weights,
                                 const int8_t * __restrict__ activations,
                                 int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    const int8_t * w = weights + static_cast<size_t>(row) * k;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int a0 = lane == 0 ? static_cast<int>(__ldg(activations + i)) : 0;
            const int a = __shfl(a0, 0);
            acc += static_cast<int32_t>(__ldg(w + i)) * a;
        }
        result += acc;
    }
    output[row] = result;
}

// The conditional additions are deliberately written as predicates. Maxwell
// can execute these short operations without a divergent branch.
__global__ void q2_mask32_predicated_gemv(const uint32_t * __restrict__ mask0,
                                          const uint32_t * __restrict__ mask1,
                                          const int8_t * __restrict__ activations,
                                          int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int a0 = lane == 0 ? static_cast<int>(__ldg(activations + i)) : 0;
            const int8_t a = static_cast<int8_t>(__shfl(a0, 0));
            const uint32_t m0 = __shfl(lane == 0 ? __ldg(mask0 + i) : 0u, 0);
            const uint32_t m1 = __shfl(lane == 0 ? __ldg(mask1 + i) : 0u, 0);
            if (m0 & (1u << lane)) acc += a;
            if (m1 & (1u << lane)) acc += static_cast<int32_t>(a) + a;
            acc -= a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_branchless_gemv(const uint32_t * __restrict__ mask0,
                                          const uint32_t * __restrict__ mask1,
                                          const int8_t * __restrict__ activations,
                                          int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int a0 = lane == 0 ? static_cast<int>(__ldg(activations + i)) : 0;
            const int32_t a = __shfl(a0, 0);
            const uint32_t m0 = __shfl(lane == 0 ? __ldg(mask0 + i) : 0u, 0);
            const uint32_t m1 = __shfl(lane == 0 ? __ldg(mask1 + i) : 0u, 0);
            acc += (((m0 >> lane) & 1u) + 2 * ((m1 >> lane) & 1u) - 1) * a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_predicated_4acc_gemv(const uint32_t * __restrict__ mask0,
                                               const uint32_t * __restrict__ mask1,
                                               const int8_t * __restrict__ activations,
                                               int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (int i = 0; i < k; i += 4) {
#define Q2_MASK32_STEP(OFF, ACC) do { \
            const int a0 = lane == 0 ? static_cast<int>(__ldg(activations + i + (OFF))) : 0; \
            const int8_t a = static_cast<int8_t>(__shfl(a0, 0)); \
            const uint32_t m0 = __shfl(lane == 0 ? __ldg(mask0 + i + (OFF)) : 0u, 0); \
            const uint32_t m1 = __shfl(lane == 0 ? __ldg(mask1 + i + (OFF)) : 0u, 0); \
            if (m0 & (1u << lane)) (ACC) += a; \
            if (m1 & (1u << lane)) (ACC) += static_cast<int32_t>(a) + a; \
            (ACC) -= a; \
        } while (0)
            Q2_MASK32_STEP(0, acc0);
            Q2_MASK32_STEP(1, acc1);
            Q2_MASK32_STEP(2, acc2);
            Q2_MASK32_STEP(3, acc3);
#undef Q2_MASK32_STEP
        }
        result += acc0 + acc1 + acc2 + acc3;
    }
    output[row] = result;
}

template <int WARPS_PER_BLOCK>
__global__ void q2_mask32_branchless_warps_gemv(const uint32_t * __restrict__ mask0,
                                                const uint32_t * __restrict__ mask1,
                                                const int8_t * __restrict__ activations,
                                                int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = (static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a0 = lane == 0 ? static_cast<int>(__ldg(activations + i)) : 0;
            const int32_t a = __shfl(a0, 0);
            const uint32_t m0 = __shfl(lane == 0 ? __ldg(mask0 + i) : 0u, 0);
            const uint32_t m1 = __shfl(lane == 0 ? __ldg(mask1 + i) : 0u, 0);
            acc += (((m0 >> lane) & 1u) + 2 * ((m1 >> lane) & 1u) - 1) * a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_direct_activation_gemv(const uint32_t * __restrict__ mask0,
                                                const uint32_t * __restrict__ mask1,
                                                const int8_t * __restrict__ activations,
                                                int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            const uint32_t m0 = __shfl(lane == 0 ? __ldg(mask0 + i) : 0u, 0);
            const uint32_t m1 = __shfl(lane == 0 ? __ldg(mask1 + i) : 0u, 0);
            acc += (((m0 >> lane) & 1u) + 2 * ((m1 >> lane) & 1u) - 1) * a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_direct_loads_gemv(const uint32_t * __restrict__ mask0,
                                           const uint32_t * __restrict__ mask1,
                                           const int8_t * __restrict__ activations,
                                           int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            const uint32_t m0 = __ldg(mask0 + i);
            const uint32_t m1 = __ldg(mask1 + i);
            acc += (((m0 >> lane) & 1u) + 2 * ((m1 >> lane) & 1u) - 1) * a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_packed64_gemv(const uint64_t * __restrict__ packed_masks,
                                        const int8_t * __restrict__ activations,
                                        int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            const uint64_t packed = __ldg(packed_masks + i);
            const uint32_t m0 = static_cast<uint32_t>(packed);
            const uint32_t m1 = static_cast<uint32_t>(packed >> 32);
            acc += (((m0 >> lane) & 1u) + 2 * ((m1 >> lane) & 1u) - 1) * a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_direct_predicated_gemv(const uint32_t * __restrict__ mask0,
                                                 const uint32_t * __restrict__ mask1,
                                                 const int8_t * __restrict__ activations,
                                                 int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            const uint32_t m0 = __ldg(mask0 + i);
            const uint32_t m1 = __ldg(mask1 + i);
            if ((m0 >> lane) & 1u) acc += a;
            if ((m1 >> lane) & 1u) acc += a + a;
            acc -= a;
        }
        result += acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_direct_base_gemv(const uint32_t * __restrict__ mask0,
                                           const uint32_t * __restrict__ mask1,
                                           const int8_t * __restrict__ activations,
                                           int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t base = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            if (lane == 0) base -= a;
        }
        base = __shfl(base, 0);
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            const uint32_t m0 = __ldg(mask0 + i);
            const uint32_t m1 = __ldg(mask1 + i);
            if ((m0 >> lane) & 1u) acc += a;
            if ((m1 >> lane) & 1u) acc += a + a;
        }
        result += base + acc;
    }
    output[row] = result;
}

__global__ void q2_mask32_direct_base_fused_gemv(const uint32_t * __restrict__ mask0,
                                                 const uint32_t * __restrict__ mask1,
                                                 const int8_t * __restrict__ activations,
                                                 int32_t * __restrict__ output, int rows, int k, int repeats) {
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 32 + lane;
    if (row >= rows) return;
    int32_t result = 0;
    for (int r = 0; r < repeats; ++r) {
        int32_t base = 0;
        int32_t acc = 0;
        for (int i = 0; i < k; ++i) {
            const int32_t a = static_cast<int32_t>(__ldg(activations + i));
            if (lane == 0) base -= a;
            const uint32_t m0 = __ldg(mask0 + i);
            const uint32_t m1 = __ldg(mask1 + i);
            if ((m0 >> lane) & 1u) acc += a;
            if ((m1 >> lane) & 1u) acc += a + a;
        }
        result += __shfl(base, 0) + acc;
    }
    output[row] = result;
}

template <typename Kernel, typename... Args>
static double measure(Kernel kernel, dim3 grid, dim3 block, int repeats, Args... args) {
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin), "cudaEventCreate(begin)");
    check(cudaEventCreate(&end), "cudaEventCreate(end)");
    check(cudaEventRecord(begin), "cudaEventRecord(begin)");
    kernel<<<grid, block>>>(args..., repeats);
    check(cudaGetLastError(), "kernel launch");
    check(cudaEventRecord(end), "cudaEventRecord(end)");
    check(cudaEventSynchronize(end), "cudaEventSynchronize");
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
    check(cudaEventDestroy(begin), "cudaEventDestroy(begin)");
    check(cudaEventDestroy(end), "cudaEventDestroy(end)");
    return ms / 1000.0;
}

int main(int argc, char ** argv) {
    const int rows = argc > 1 ? std::max(32, std::atoi(argv[1])) : 65536;
    const int k = argc > 2 ? std::max(128, (std::atoi(argv[2]) / 128) * 128) : 4096;
    const int repeats = argc > 3 ? std::max(1, std::atoi(argv[3])) : 8;
    const size_t weights = static_cast<size_t>(rows) * k;
    const size_t mask_words = static_cast<size_t>((rows + 31) / 32) * k;
    std::vector<int8_t> h_expanded(weights), h_activations(k);
    std::vector<uint32_t> h_mask0(mask_words, 0), h_mask1(mask_words, 0);
    std::vector<uint64_t> h_packed_masks(mask_words, 0);
    for (int i = 0; i < k; ++i) h_activations[i] = static_cast<int8_t>((i * 13 + 7) % 31 - 15);
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < k; ++i) {
            const uint32_t code = static_cast<uint32_t>((row * 17 + i * 13 + (i >> 5)) & 3);
            h_expanded[static_cast<size_t>(row) * k + i] = static_cast<int8_t>(code) - 1;
            const size_t word = static_cast<size_t>(row / 32) * k + i;
            const uint32_t bit = 1u << (row & 31);
            if (code & 1) h_mask0[word] |= bit;
            if (code & 2) h_mask1[word] |= bit;
        }
    }
    for (size_t i = 0; i < mask_words; ++i) {
        h_packed_masks[i] = static_cast<uint64_t>(h_mask0[i]) |
                            (static_cast<uint64_t>(h_mask1[i]) << 32);
    }

    DeviceData d{};
    d.rows = rows; d.k = k;
    check(cudaMalloc(&d.mask0, h_mask0.size() * sizeof(uint32_t)), "cudaMalloc(mask0)");
    check(cudaMalloc(&d.mask1, h_mask1.size() * sizeof(uint32_t)), "cudaMalloc(mask1)");
    check(cudaMalloc(&d.packed_masks, h_packed_masks.size() * sizeof(uint64_t)), "cudaMalloc(packed_masks)");
    check(cudaMalloc(&d.expanded, h_expanded.size()), "cudaMalloc(expanded)");
    check(cudaMalloc(&d.activations, h_activations.size()), "cudaMalloc(activations)");
    check(cudaMalloc(&d.output, static_cast<size_t>(rows) * sizeof(int32_t)), "cudaMalloc(output)");
    check(cudaMemcpy(d.mask0, h_mask0.data(), h_mask0.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy mask0");
    check(cudaMemcpy(d.mask1, h_mask1.data(), h_mask1.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy mask1");
    check(cudaMemcpy(d.packed_masks, h_packed_masks.data(), h_packed_masks.size() * sizeof(uint64_t), cudaMemcpyHostToDevice), "copy packed masks");
    check(cudaMemcpy(d.expanded, h_expanded.data(), h_expanded.size(), cudaMemcpyHostToDevice), "copy expanded");
    check(cudaMemcpy(d.activations, h_activations.data(), h_activations.size(), cudaMemcpyHostToDevice), "copy activations");

    const dim3 block(32);
    const dim3 grid((rows + 31) / 32);
    q2_expanded_gemv<<<grid, block>>>(d.expanded, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup expanded");
    check(cudaDeviceSynchronize(), "sync expanded");
    std::vector<int32_t> h_output(rows);
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "expanded correctness FAIL row=%d\n", row); return 3; }
    }
    q2_mask32_predicated_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup mask32");
    check(cudaDeviceSynchronize(), "sync mask32");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy mask output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "mask32 correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_predicated_4acc_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup mask32 4acc");
    check(cudaDeviceSynchronize(), "sync mask32 4acc");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy mask 4acc output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "mask32 4acc correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_direct_activation_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup direct activation");
    check(cudaDeviceSynchronize(), "sync direct activation");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy direct activation output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "direct activation correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_direct_loads_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup direct loads");
    check(cudaDeviceSynchronize(), "sync direct loads");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy direct loads output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "direct loads correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_packed64_gemv<<<grid, block>>>(d.packed_masks, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup packed64");
    check(cudaDeviceSynchronize(), "sync packed64");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy packed64 output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "packed64 correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_direct_predicated_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup direct predicated");
    check(cudaDeviceSynchronize(), "sync direct predicated");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy direct predicated output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "direct predicated correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_direct_base_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup direct base");
    check(cudaDeviceSynchronize(), "sync direct base");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy direct base output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "direct base correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }
    q2_mask32_direct_base_fused_gemv<<<grid, block>>>(d.mask0, d.mask1, d.activations, d.output, rows, k, 1);
    check(cudaGetLastError(), "warmup direct base fused");
    check(cudaDeviceSynchronize(), "sync direct base fused");
    check(cudaMemcpy(h_output.data(), d.output, h_output.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy direct base fused output");
    for (int row = 0; row < std::min(rows, 32); ++row) {
        int32_t ref = 0;
        for (int i = 0; i < k; ++i) ref += static_cast<int32_t>(h_expanded[static_cast<size_t>(row) * k + i]) * h_activations[i];
        if (h_output[row] != ref) { std::fprintf(stderr, "direct base fused correctness FAIL row=%d got=%d ref=%d\n", row, h_output[row], ref); return 3; }
    }

    const double expanded_s = measure(q2_expanded_gemv, grid, block, repeats, d.expanded, d.activations, d.output, rows, k);
    const double predicated_s = measure(q2_mask32_predicated_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double branchless_s = measure(q2_mask32_branchless_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double predicated_4acc_s = measure(q2_mask32_predicated_4acc_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double direct_activation_s = measure(q2_mask32_direct_activation_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double direct_loads_s = measure(q2_mask32_direct_loads_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double packed64_s = measure(q2_mask32_packed64_gemv, grid, block, repeats, d.packed_masks, d.activations, d.output, rows, k);
    const double direct_predicated_s = measure(q2_mask32_direct_predicated_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double direct_base_s = measure(q2_mask32_direct_base_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double direct_base_fused_s = measure(q2_mask32_direct_base_fused_gemv, grid, block, repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
    const double logical_weights = static_cast<double>(weights) * repeats;
    std::printf("Q2 mask32 predication GEMV, sm_50-compatible\n");
    std::printf("rows=%d K=%d repeats=%d expanded=%.2f MiB mask32=%.2f MiB\n", rows, k, repeats,
                weights / 1048576.0, (mask_words * sizeof(uint32_t) * 2) / 1048576.0);
    std::printf("correctness: expanded/mask32 OK\n");
    std::printf("expanded:   %.2f Gweight/s\n", logical_weights / expanded_s / 1e9);
    std::printf("mask32 pred:%.2f Gweight/s\n", logical_weights / predicated_s / 1e9);
    std::printf("mask32 raw: %.2f Gweight/s\n", logical_weights / branchless_s / 1e9);
    std::printf("mask32 4acc:%.2f Gweight/s\n", logical_weights / predicated_4acc_s / 1e9);
    std::printf("mask32 direct activation: %.2f Gweight/s\n", logical_weights / direct_activation_s / 1e9);
    std::printf("mask32 direct loads:      %.2f Gweight/s\n", logical_weights / direct_loads_s / 1e9);
    std::printf("mask32 packed64 loads:    %.2f Gweight/s\n", logical_weights / packed64_s / 1e9);
    std::printf("mask32 direct predicated: %.2f Gweight/s\n", logical_weights / direct_predicated_s / 1e9);
    std::printf("mask32 direct base:       %.2f Gweight/s\n", logical_weights / direct_base_s / 1e9);
    std::printf("mask32 direct base fused: %.2f Gweight/s\n", logical_weights / direct_base_fused_s / 1e9);
    const dim3 blocks[] = { dim3(32), dim3(64), dim3(128) };
    const int warps[] = { 1, 2, 4 };
    for (int j = 0; j < 3; ++j) {
        const dim3 tuned_grid((rows + warps[j] * 32 - 1) / (warps[j] * 32));
        double seconds = 0.0;
        if (warps[j] == 1) seconds = measure(q2_mask32_branchless_warps_gemv<1>, tuned_grid, blocks[j], repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
        if (warps[j] == 2) seconds = measure(q2_mask32_branchless_warps_gemv<2>, tuned_grid, blocks[j], repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
        if (warps[j] == 4) seconds = measure(q2_mask32_branchless_warps_gemv<4>, tuned_grid, blocks[j], repeats, d.mask0, d.mask1, d.activations, d.output, rows, k);
        std::printf("mask32 block %d threads: %.2f Gweight/s\n", blocks[j].x, logical_weights / seconds / 1e9);
    }
    check(cudaFree(d.mask0), "cudaFree(mask0)"); check(cudaFree(d.mask1), "cudaFree(mask1)");
    check(cudaFree(d.packed_masks), "cudaFree(packed_masks)");
    check(cudaFree(d.expanded), "cudaFree(expanded)"); check(cudaFree(d.activations), "cudaFree(activations)");
    check(cudaFree(d.output), "cudaFree(output)");
    return 0;
}
