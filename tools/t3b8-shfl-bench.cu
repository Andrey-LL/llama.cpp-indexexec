#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <vector>

#define CUDA_OK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static __device__ __forceinline__ int warp_lookup(int value, int index) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, index, 32);
#else
    return __shfl_sync(0xffffffffu, value, index, 32);
#endif
}

// Matches T3B8's hot representation: one uint32 per lane contains four
// independent g=3 lookup indices. reuse=false walks distinct data each pass.
template <bool reuse>
__global__ void t3b8_shfl_kernel(
        const uint32_t * __restrict__ codes,
        const int8_t * __restrict__ activations,
        int32_t * __restrict__ output, int triples, int repetitions) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

    for (int r = 0; r < repetitions; ++r) {
        // The streaming case gives every resident warp and every pass a
        // disjoint region.  This prevents L2 reuse from disguising memory
        // latency as compute throughput.
        const uint32_t * pass = codes + size_t(reuse ? 0 : warp*repetitions + r)*triples*32;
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
            const uint32_t packed = __ldg(pass + size_t(t)*32 + lane);
            acc0 += warp_lookup(lut, (packed >>  0) & 31);
            acc1 += warp_lookup(lut, (packed >>  8) & 31);
            acc2 += warp_lookup(lut, (packed >> 16) & 31);
            acc3 += warp_lookup(lut, (packed >> 24) & 31);
        }
    }
    output[warp*128 + lane +  0] = acc0;
    output[warp*128 + lane + 32] = acc1;
    output[warp*128 + lane + 64] = acc2;
    output[warp*128 + lane + 96] = acc3;
}

int main() {
    constexpr int triples = 1024;
    constexpr int warps = 64;
    constexpr int repetitions = 32;
    const size_t pass_words = size_t(triples)*32;
    std::vector<uint32_t> h_codes(pass_words*warps*repetitions);
    std::vector<int8_t> h_x(size_t(triples)*3);
    for (int t = 0; t < triples; ++t) {
        h_x[3*t + 0] = int8_t((t*17)%255 - 127);
        h_x[3*t + 1] = int8_t((t*29)%255 - 127);
        h_x[3*t + 2] = int8_t((t*43)%255 - 127);
    }
    for (size_t i = 0; i < h_codes.size(); ++i) {
        const uint32_t a = uint32_t((i +  1) % 27);
        const uint32_t b = uint32_t((i +  7) % 27);
        const uint32_t c = uint32_t((i + 13) % 27);
        const uint32_t d = uint32_t((i + 19) % 27);
        h_codes[i] = a | (b << 8) | (c << 16) | (d << 24);
    }

    uint32_t * d_codes; int8_t * d_x; int32_t * d_out;
    CUDA_OK(cudaMalloc(&d_codes, h_codes.size()*sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_x, h_x.size()));
    CUDA_OK(cudaMalloc(&d_out, size_t(warps)*128*sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    cudaEvent_t begin, end; CUDA_OK(cudaEventCreate(&begin)); CUDA_OK(cudaEventCreate(&end));

    t3b8_shfl_kernel<true><<<warps/4, 128>>>(d_codes, d_x, d_out, triples, 1);
    CUDA_OK(cudaDeviceSynchronize());
    for (int mode = 0; mode < 2; ++mode) {
        CUDA_OK(cudaEventRecord(begin));
        if (mode == 0) t3b8_shfl_kernel<true><<<warps/4, 128>>>(d_codes, d_x, d_out, triples, repetitions);
        else           t3b8_shfl_kernel<false><<<warps/4, 128>>>(d_codes, d_x, d_out, triples, repetitions);
        CUDA_OK(cudaEventRecord(end)); CUDA_OK(cudaEventSynchronize(end));
        float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
        const double weights = double(warps)*triples*repetitions*128.0;
        const double unique_bytes = mode == 0 ? double(pass_words*4) : double(h_codes.size()*4);
        std::printf("T3B8 %s: %.3f ms, %.3f Gweight/s, %.3f GB/s unique-weight-read\n",
                    mode == 0 ? "cache" : "stream", ms, weights/(ms*1e6), unique_bytes/(ms*1e6));
    }
    cudaFree(d_codes); cudaFree(d_x); cudaFree(d_out);
    return 0;
}
