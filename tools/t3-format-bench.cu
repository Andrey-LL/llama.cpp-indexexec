#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CUDA_OK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

static __device__ __forceinline__ int lookup(int value, int index) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, index, 32);
#else
    return __shfl_sync(0xffffffffu, value, index, 32);
#endif
}

static __device__ __forceinline__ int lut_value(int lane, int x0, int x1, int x2) {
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

static __device__ __forceinline__ int unpack5(const uint8_t * p, int row) {
    const int low = (p[row >> 1] >> (4*(row & 1))) & 15;
    const int high = (p[8 + (row >> 3)] >> (row & 7)) & 1;
    return low | (high << 4);
}

template <int Format>
__global__ void format_kernel(const uint8_t * packed, const uint8_t * bytes,
        const uint32_t * words, const uint8_t * packed20, const int8_t * x,
        int32_t * out,
        int triples, int repetitions) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int rep = 0; rep < repetitions; ++rep) {
        for (int t = 0; t < triples; ++t) {
            const int lut = lut_value(lane, __ldg(x + 3*t + 0),
                __ldg(x + 3*t + 1), __ldg(x + 3*t + 2));
            int i0, i1, i2, i3;
            if constexpr (Format == 0) {
                const uint8_t * p = packed + size_t(t)*80 + (lane >> 4)*10;
                i0 = unpack5(p +  0, lane & 15);
                i1 = unpack5(p + 20, lane & 15);
                i2 = unpack5(p + 40, lane & 15);
                i3 = unpack5(p + 60, lane & 15);
            } else if constexpr (Format == 1) {
                const uint8_t * p = bytes + size_t(t)*128 + 4*lane;
                i0 = __ldg(p + 0); i1 = __ldg(p + 1);
                i2 = __ldg(p + 2); i3 = __ldg(p + 3);
            } else if constexpr (Format == 2) {
                const uint32_t p = __ldg(words + size_t(t)*32 + lane);
                i0 = (p >>  0) & 31; i1 = (p >>  8) & 31;
                i2 = (p >> 16) & 31; i3 = (p >> 24) & 31;
            } else {
                const uint8_t * p8 = packed20 + size_t(t)*96 + 3*lane;
                const uint32_t p = uint32_t(__ldg(p8 + 0)) |
                    (uint32_t(__ldg(p8 + 1)) << 8) |
                    (uint32_t(__ldg(p8 + 2)) << 16);
                i0 = (p >>  0) & 31; i1 = (p >>  5) & 31;
                i2 = (p >> 10) & 31; i3 = (p >> 15) & 31;
            }
            a0 += lookup(lut, i0); a1 += lookup(lut, i1);
            a2 += lookup(lut, i2); a3 += lookup(lut, i3);
        }
    }
    out[warp*128 + lane +  0] = a0;
    out[warp*128 + lane + 32] = a1;
    out[warp*128 + lane + 64] = a2;
    out[warp*128 + lane + 96] = a3;
}

static void put5(uint8_t * p, int lane, uint8_t value) {
    const int row = lane & 15;
    p += (lane >> 4)*10;
    p[row >> 1] |= uint8_t((value & 15) << (4*(row & 1)));
    p[8 + (row >> 3)] |= uint8_t(((value >> 4) & 1) << (row & 7));
}

template <int Format>
static double run(const uint8_t * d_packed, const uint8_t * d_bytes,
        const uint32_t * d_words, const uint8_t * d_packed20,
        const int8_t * d_x, int32_t * d_out, int triples, int repetitions,
        int warps, std::vector<int32_t> & sample) {
    cudaEvent_t begin, end;
    CUDA_OK(cudaEventCreate(&begin)); CUDA_OK(cudaEventCreate(&end));
    format_kernel<Format><<<warps/4, 128>>>(d_packed, d_bytes, d_words,
        d_packed20, d_x, d_out, triples, repetitions);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaEventRecord(begin));
    format_kernel<Format><<<warps/4, 128>>>(d_packed, d_bytes, d_words,
        d_packed20, d_x, d_out, triples, repetitions);
    CUDA_OK(cudaEventRecord(end)); CUDA_OK(cudaEventSynchronize(end));
    float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    CUDA_OK(cudaMemcpy(sample.data(), d_out, sample.size()*sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaEventDestroy(begin)); CUDA_OK(cudaEventDestroy(end));
    const double weights = double(warps)*triples*repetitions*128.0;
    return weights/(ms*1e6);
}

int main() {
    constexpr int triples = 4096;
    constexpr int repetitions = 64;
    constexpr int warps = 128;
    std::vector<uint8_t> h_packed(size_t(triples)*80, 0);
    std::vector<uint8_t> h_packed20(size_t(triples)*96, 0);
    std::vector<uint8_t> h_bytes(size_t(triples)*128, 0);
    std::vector<uint32_t> h_words(size_t(triples)*32, 0);
    std::vector<int8_t> h_x(size_t(triples)*3);
    for (int t = 0; t < triples; ++t) {
        h_x[3*t+0] = int8_t((t*17)%255 - 127);
        h_x[3*t+1] = int8_t((t*29)%255 - 127);
        h_x[3*t+2] = int8_t((t*43)%255 - 127);
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t word5 = 0;
            uint32_t word8 = 0;
            for (int r = 0; r < 4; ++r) {
                const uint8_t code = uint8_t((t + 7*r + lane) % 27);
                word5 |= uint32_t(code) << (5*r);
                word8 |= uint32_t(code) << (8*r);
                put5(h_packed.data() + size_t(t)*80 + r*20, lane, code);
                h_bytes[size_t(t)*128 + 4*lane + r] = code;
            }
            h_packed20[size_t(t)*96 + 3*lane + 0] = uint8_t(word5);
            h_packed20[size_t(t)*96 + 3*lane + 1] = uint8_t(word5 >> 8);
            h_packed20[size_t(t)*96 + 3*lane + 2] = uint8_t(word5 >> 16);
            h_words[size_t(t)*32 + lane] = word8;
        }
    }
    uint8_t * d_packed, * d_bytes, * d_packed20; uint32_t * d_words;
    int8_t * d_x; int32_t * d_out;
    CUDA_OK(cudaMalloc(&d_packed, h_packed.size()));
    CUDA_OK(cudaMalloc(&d_bytes, h_bytes.size()));
    CUDA_OK(cudaMalloc(&d_packed20, h_packed20.size() + 1));
    CUDA_OK(cudaMalloc(&d_words, h_words.size()*sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_x, h_x.size()));
    CUDA_OK(cudaMalloc(&d_out, size_t(warps)*128*sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bytes, h_bytes.data(), h_bytes.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_packed20, h_packed20.data(), h_packed20.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_words, h_words.data(), h_words.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    std::vector<int32_t> sample(size_t(warps)*128), reference(sample.size());
    const double packed = run<0>(d_packed, d_bytes, d_words, d_packed20, d_x, d_out, triples, repetitions, warps, reference);
    const double packed20 = run<3>(d_packed, d_bytes, d_words, d_packed20, d_x, d_out, triples, repetitions, warps, sample);
    const bool packed20_ok = sample == reference;
    const double bytes = run<1>(d_packed, d_bytes, d_words, d_packed20, d_x, d_out, triples, repetitions, warps, sample);
    const bool bytes_ok = sample == reference;
    const double words = run<2>(d_packed, d_bytes, d_words, d_packed20, d_x, d_out, triples, repetitions, warps, sample);
    const bool words_ok = sample == reference;
    std::printf("T3 format microbench: packed5=%.3f, packed20=%.3f, predecoded_u8=%.3f, packed_u32=%.3f Gweight/s\n",
        packed, packed20, bytes, words);
    std::printf("relative: packed20/packed5=%.3fx, u8/packed5=%.3fx, u32/packed5=%.3fx\n",
        packed20/packed, bytes/packed, words/packed);
    std::printf("correctness: packed20=%s, u8=%s, u32=%s\n",
        packed20_ok ? "yes" : "NO", bytes_ok ? "yes" : "NO", words_ok ? "yes" : "NO");
    cudaFree(d_packed); cudaFree(d_bytes); cudaFree(d_packed20); cudaFree(d_words); cudaFree(d_x); cudaFree(d_out);
    return 0;
}
