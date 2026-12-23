#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <vector>

#define CUDA_OK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static __device__ __forceinline__ int warp_lookup(int value, int index) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, index, 32);
#else
    return __shfl_sync(0xffffffffu, value, index, 32);
#endif
}

static __device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static __device__ __forceinline__ int unpack7(const uint8_t * p, int lane) {
    const int bit = 7*lane;
    return (load_u32_unaligned(p + (bit >> 3)) >> (bit & 7)) & 127;
}

static __device__ __forceinline__ int lut_lane(int lane, int x0, int x1, int x2) {
    const uint32_t bit = 1u << lane;
    int value = 0;
    if (bit & 0x01249249u) value -= x0;
    if (bit & 0x04924924u) value += x0;
    if (bit & 0x001c0e07u) value -= x1;
    if (bit & 0x070381c0u) value += x1;
    if (bit & 0x000001ffu) value -= x2;
    if (bit & 0x07fc0000u) value += x2;
    return value;
}

extern "C" __global__ __launch_bounds__(128, 8) void t3p7_shfl_kernel(
        const uint8_t * __restrict__ codes,
        const int8_t * __restrict__ activations,
        int32_t * __restrict__ output,
        int groups,
        int repetitions) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (int r = 0; r < repetitions; ++r) {
        for (int g = 0; g < groups; ++g) {
            const int x0 = activations[4*g + 0];
            const int x1 = activations[4*g + 1];
            const int x2 = activations[4*g + 2];
            const int x3 = activations[4*g + 3];
            const int lut = lut_lane(lane, x0, x1, x2);
            const uint8_t * group = codes + size_t(g)*112;
            const int q0 = unpack7(group +  0, lane);
            const int q1 = unpack7(group + 28, lane);
            const int q2 = unpack7(group + 56, lane);
            const int q3 = unpack7(group + 84, lane);
            int v0 = warp_lookup(lut, q0 % 27);
            int v1 = warp_lookup(lut, q1 % 27);
            int v2 = warp_lookup(lut, q2 % 27);
            int v3 = warp_lookup(lut, q3 % 27);
            const int c0 = q0 / 27, c1 = q1 / 27, c2 = q2 / 27, c3 = q3 / 27;
            v0 += c0 == 0 ? -x3 : c0 == 2 ? x3 : 0;
            v1 += c1 == 0 ? -x3 : c1 == 2 ? x3 : 0;
            v2 += c2 == 0 ? -x3 : c2 == 2 ? x3 : 0;
            v3 += c3 == 0 ? -x3 : c3 == 2 ? x3 : 0;
            acc0 += v0; acc1 += v1; acc2 += v2; acc3 += v3;
        }
    }
    output[warp*128 + lane +  0] = acc0;
    output[warp*128 + lane + 32] = acc1;
    output[warp*128 + lane + 64] = acc2;
    output[warp*128 + lane + 96] = acc3;
}

static void put7(uint8_t * p, int lane, uint8_t value) {
    const int bit = 7*lane;
    const uint16_t bits = uint16_t(value) << (bit & 7);
    p[bit >> 3] |= uint8_t(bits);
    if ((bit & 7) > 1) p[(bit >> 3) + 1] |= uint8_t(bits >> 8);
}

int main() {
    constexpr int groups = 3072;
    constexpr int warps = 128;
    constexpr int repetitions = 64;
    std::vector<uint8_t> h_codes(size_t(groups)*112, 0);
    std::vector<int8_t> h_x(size_t(groups)*4);
    for (int g = 0; g < groups; ++g) {
        for (int k = 0; k < 4; ++k) h_x[4*g+k] = int8_t((g*(17 + 12*k))%255 - 127);
        for (int a = 0; a < 4; ++a) for (int lane = 0; lane < 32; ++lane) {
            put7(h_codes.data() + size_t(g)*112 + a*28, lane, uint8_t((g + 7*a + lane) % 81));
        }
    }
    uint8_t * d_codes; int8_t * d_x; int32_t * d_out;
    CUDA_OK(cudaMalloc(&d_codes, h_codes.size()));
    CUDA_OK(cudaMalloc(&d_x, h_x.size()));
    CUDA_OK(cudaMalloc(&d_out, size_t(warps)*128*sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    cudaEvent_t begin, end; CUDA_OK(cudaEventCreate(&begin)); CUDA_OK(cudaEventCreate(&end));
    t3p7_shfl_kernel<<<warps/4, 128>>>(d_codes, d_x, d_out, groups, 1);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaEventRecord(begin));
    t3p7_shfl_kernel<<<warps/4, 128>>>(d_codes, d_x, d_out, groups, repetitions);
    CUDA_OK(cudaEventRecord(end)); CUDA_OK(cudaEventSynchronize(end));
    float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    const double outputs = double(warps)*groups*repetitions*128.0;
    std::vector<int32_t> sample(128);
    CUDA_OK(cudaMemcpy(sample.data(), d_out, sample.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::printf("T3P7 SHFL: %.3f ms, %.3f Glookup/s, %.3f Gweight/s, checksum=%lld\n",
                ms, outputs/(ms*1e6), 4.0*outputs/(ms*1e6),
                (long long) sample[0] + sample[31] + sample[64] + sample[127]);
    return 0;
}
