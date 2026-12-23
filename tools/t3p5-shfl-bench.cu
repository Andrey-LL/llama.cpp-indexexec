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

static __device__ __forceinline__ int unpack5(const uint8_t * p, int row) {
    const int low = (p[row >> 1] >> (4*(row & 1))) & 15;
    const int high = (p[8 + (row >> 3)] >> (row & 7)) & 1;
    return low | (high << 4);
}

extern "C" __global__ __launch_bounds__(128, 8) void t3p5_shfl_kernel(
        const uint8_t * __restrict__ codes,
        const int8_t * __restrict__ activations,
        int32_t * __restrict__ output,
        int triples,
        int repetitions) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (int r = 0; r < repetitions; ++r) {
        for (int t = 0; t < triples; ++t) {
            const int x0 = activations[3*t + 0];
            const int x1 = activations[3*t + 1];
            const int x2 = activations[3*t + 2];
            const uint32_t bit = 1u << lane;
            int lut = 0;
            if (bit & 0x01249249u) lut -= x0;
            if (bit & 0x04924924u) lut += x0;
            if (bit & 0x001c0e07u) lut -= x1;
            if (bit & 0x070381c0u) lut += x1;
            if (bit & 0x000001ffu) lut -= x2;
            if (bit & 0x07fc0000u) lut += x2;
            const uint8_t * group = codes + (size_t(t)*4)*20;
            const int half = (lane >> 4)*10;
            const int row = lane & 15;
            acc0 += warp_lookup(lut, unpack5(group +  0 + half, row));
            acc1 += warp_lookup(lut, unpack5(group + 20 + half, row));
            acc2 += warp_lookup(lut, unpack5(group + 40 + half, row));
            acc3 += warp_lookup(lut, unpack5(group + 60 + half, row));
        }
    }
    output[warp*128 + lane +  0] = acc0;
    output[warp*128 + lane + 32] = acc1;
    output[warp*128 + lane + 64] = acc2;
    output[warp*128 + lane + 96] = acc3;
}

static void put5(uint8_t * p, int lane, uint8_t value) {
    const int row = lane & 15;
    p += (lane >> 4)*10;
    p[row >> 1] |= uint8_t((value & 15) << (4*(row & 1)));
    p[8 + (row >> 3)] |= uint8_t(((value >> 4) & 1) << (row & 7));
}

int main() {
    constexpr int triples = 4096;
    constexpr int warps = 128;
    constexpr int repetitions = 64;
    std::vector<uint8_t> h_codes(size_t(triples)*80, 0);
    std::vector<int8_t> h_x(size_t(triples)*3);
    for (int t = 0; t < triples; ++t) {
        h_x[3*t+0] = int8_t((t*17)%255 - 127);
        h_x[3*t+1] = int8_t((t*29)%255 - 127);
        h_x[3*t+2] = int8_t((t*43)%255 - 127);
        for (int a = 0; a < 4; ++a) for (int lane = 0; lane < 32; ++lane) {
            put5(h_codes.data() + size_t(t)*80 + a*20, lane, uint8_t((t + 7*a + lane) % 27));
        }
    }
    uint8_t * d_codes; int8_t * d_x; int32_t * d_out;
    CUDA_OK(cudaMalloc(&d_codes, h_codes.size()));
    CUDA_OK(cudaMalloc(&d_x, h_x.size()));
    CUDA_OK(cudaMalloc(&d_out, size_t(warps)*128*sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    cudaEvent_t begin, end; CUDA_OK(cudaEventCreate(&begin)); CUDA_OK(cudaEventCreate(&end));
    t3p5_shfl_kernel<<<warps/4, 128>>>(d_codes, d_x, d_out, triples, 1);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaEventRecord(begin));
    t3p5_shfl_kernel<<<warps/4, 128>>>(d_codes, d_x, d_out, triples, repetitions);
    CUDA_OK(cudaEventRecord(end)); CUDA_OK(cudaEventSynchronize(end));
    float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    const double lookups = double(warps)*triples*repetitions*128.0;
    std::vector<int32_t> sample(128);
    CUDA_OK(cudaMemcpy(sample.data(), d_out, sample.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::printf("T3P5 SHFL: %.3f ms, %.3f Glookup/s, %.3f Gweight/s, checksum=%lld\n",
                ms, lookups/(ms*1e6), 3.0*lookups/(ms*1e6),
                (long long) sample[0] + sample[31] + sample[64] + sample[127]);
    cudaFree(d_codes); cudaFree(d_x); cudaFree(d_out);
    return 0;
}
