#include "t3p5.cuh"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>

struct t3p20_profile_aggregate {
    int calls = 0;
    double total_ms = 0.0;
};

static std::map<std::tuple<int, int, int>, t3p20_profile_aggregate> t3p20_profile_totals;

static void t3p20_profile_dump() {
    if (t3p20_profile_totals.empty()) return;
    std::fprintf(stderr, "t3p20 profile: ncols nrows nvec calls total_ms avg_us Gweight/s\n");
    for (const auto & entry : t3p20_profile_totals) {
        const auto [ncols, nrows, nvec] = entry.first;
        const t3p20_profile_aggregate & total = entry.second;
        const double weights = double(ncols) * double(nrows) * double(nvec) * double(total.calls);
        const double gweight_s = total.total_ms > 0.0 ? weights / (total.total_ms * 1.0e6) : 0.0;
        const double avg_us = total.calls > 0 ? total.total_ms * 1000.0 / total.calls : 0.0;
        std::fprintf(stderr, "t3p20 profile: %d %d %d %d %.3f %.2f %.2f\n",
            ncols, nrows, nvec, total.calls, total.total_ms, avg_us, gweight_s);
    }
    t3p20_profile_totals.clear();
}

static bool t3p20_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_T3P20_PROFILE");
        if (!value || value[0] == '0') return false;
        std::atexit(t3p20_profile_dump);
        return true;
    }();
    return enabled;
}

static __device__ __forceinline__ int t3p5_shfl(int value, int source) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, source, 32);
#else
    return __shfl_sync(0xffffffffu, value, source, 32);
#endif
}

static __device__ __forceinline__ int t3p5_index(const uint8_t * p, int row) {
    const int low = (p[row >> 1] >> (4*(row & 1))) & 15;
    const int high = (p[8 + (row >> 3)] >> (row & 7)) & 1;
    return low | (high << 4);
}

static __device__ __forceinline__ int t3p5_lut_lane(int lane, int x0, int x1, int x2) {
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

template <bool batched>
__global__ void mul_mat_vec_t3p5(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int rows_per_warp = 128;
    constexpr int nacc = rows_per_warp/32;
    const int warps_per_block = blockDim.x >> 5;
    const int row_base = batched ? blockIdx.x*rows_per_warp
                                 : (blockIdx.x*warps_per_block + warp)*rows_per_warp;
    const int vec = batched ? blockIdx.y*warps_per_block + warp : blockIdx.y;
    if constexpr (!batched) {
        if (row_base >= nrows) return;
    }
    if constexpr (batched) {
        if (vec >= nvec) return;
    }
    const int nb128 = ncols / 128;
    const size_t group16_stride = size_t(nb128)*472;
    const block_q8_1 * y = vy + size_t(vec)*stride_vec_y;
    float out[nacc] = {0, 0, 0, 0};

    for (int ib = 0; ib < nb128; ++ib) {
        const uint8_t * tiles[nacc];
        float dw[nacc];
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) {
            const int row = row_base + 32*r4 + lane;
            const int group16 = row >> 4;
            const int row16 = row & 15;
            tiles[r4] = vx + size_t(group16)*group16_stride + size_t(ib)*472;
            dw[r4] = row < nrows ? __half2float(*reinterpret_cast<const half *>(tiles[r4] + 2*row16)) : 0.0f;
        }
        float block_sum[nacc] = {0, 0, 0, 0};
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc[nacc] = {0, 0, 0, 0};
#pragma unroll
            for (int t = 0; t < 11; ++t) {
                const int k = 3*t;
                const int lut = t3p5_lut_lane(lane, yb.qs[k],
                    k + 1 < 32 ? yb.qs[k + 1] : 0, k + 2 < 32 ? yb.qs[k + 2] : 0);
#pragma unroll
                for (int r4 = 0; r4 < nacc; ++r4) {
                    const uint8_t * packed = tiles[r4] + 32 + (sb*11 + t)*10;
                    acc[r4] += t3p5_shfl(lut, t3p5_index(packed, lane & 15));
                }
            }
            const float dy = __low2float(yb.ds);
#pragma unroll
            for (int r4 = 0; r4 < nacc; ++r4) block_sum[r4] += float(acc[r4])*dy;
        }
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) out[r4] += block_sum[r4]*dw[r4];
    }
#pragma unroll
    for (int r4 = 0; r4 < nacc; ++r4) {
        const int row = row_base + 32*r4 + lane;
        if (row < nrows) dst[size_t(vec)*stride_vec_dst + row] = out[r4];
    }
}

void ggml_cuda_mul_mat_vec_t3p5(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    constexpr int rows_per_warp = 128;
    const bool batched = nvec >= 4;
    const int warps_per_block = batched ? 8 : 4;
    const dim3 blocks(
        batched ? (nrows + rows_per_warp - 1)/rows_per_warp
                : (nrows + rows_per_warp*warps_per_block - 1)/(rows_per_warp*warps_per_block),
        batched ? (nvec + warps_per_block - 1)/warps_per_block : nvec, 1);
    if (batched) {
        mul_mat_vec_t3p5<true><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
    } else {
        mul_mat_vec_t3p5<false><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
    }
}

template <bool batched>
__global__ void mul_mat_vec_t3b8(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int rows_per_warp = 128;
    constexpr int nacc = 4;
    const int warps_per_block = blockDim.x >> 5;
    const int row_base = batched ? blockIdx.x*rows_per_warp
                                 : (blockIdx.x*warps_per_block + warp)*rows_per_warp;
    const int vec = batched ? blockIdx.y*warps_per_block + warp : blockIdx.y;
    if constexpr (batched) {
        if (vec >= nvec) return;
    }

    const int nb128 = ncols/128;
    const size_t group128_stride = size_t(nb128)*5888;
    const uint8_t * group = vx + size_t(row_base/128)*group128_stride;
    const block_q8_1 * y = vy + size_t(vec)*stride_vec_y;
    float out[nacc] = {0, 0, 0, 0};

    for (int ib = 0; ib < nb128; ++ib) {
        const uint8_t * tile = group + size_t(ib)*5888;
        float dw[nacc];
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) {
            dw[r4] = __half2float(*reinterpret_cast<const half *>(tile + 2*(32*r4 + lane)));
        }
        float block_sum[nacc] = {0, 0, 0, 0};
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc[nacc] = {0, 0, 0, 0};
#pragma unroll
            for (int t = 0; t < 11; ++t) {
                const int k = 3*t;
                const int lut = t3p5_lut_lane(lane, yb.qs[k],
                    k + 1 < 32 ? yb.qs[k + 1] : 0, k + 2 < 32 ? yb.qs[k + 2] : 0);
                const uint32_t packed = __ldg(reinterpret_cast<const uint32_t *>(
                    tile + 256 + (sb*11 + t)*128 + 4*lane));
#pragma unroll
                for (int r4 = 0; r4 < nacc; ++r4) {
                    acc[r4] += t3p5_shfl(lut, (packed >> (8*r4)) & 31);
                }
            }
            const float dy = __low2float(yb.ds);
#pragma unroll
            for (int r4 = 0; r4 < nacc; ++r4) block_sum[r4] += float(acc[r4])*dy;
        }
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) out[r4] += block_sum[r4]*dw[r4];
    }
#pragma unroll
    for (int r4 = 0; r4 < nacc; ++r4) {
        const int row = row_base + 32*r4 + lane;
        if (row < nrows) dst[size_t(vec)*stride_vec_dst + row] = out[r4];
    }
}

// Decode-only alternative: one warp owns two adjacent T3B8 128-row groups.
// It keeps the format and the SHFL lookup path unchanged, only amortising each
// activation LUT over eight output accumulators.
__global__ void mul_mat_vec_t3b8_256(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int rows_per_warp = 256;
    const int row_base = (blockIdx.x*(blockDim.x >> 5) + warp)*rows_per_warp;
    const int nb128 = ncols/128;
    const size_t group128_stride = size_t(nb128)*5888;
    const uint8_t * group0 = vx + size_t(row_base/128)*group128_stride;
    const uint8_t * group1 = group0 + group128_stride;
    const block_q8_1 * y = vy + size_t(blockIdx.y)*stride_vec_y;
    float * out = dst + size_t(blockIdx.y)*stride_vec_dst;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;

    for (int ib = 0; ib < nb128; ++ib) {
        const uint8_t * t0 = group0 + size_t(ib)*5888;
        const uint8_t * t1 = group1 + size_t(ib)*5888;
        const float d0 = __half2float(*reinterpret_cast<const half *>(t0 + 2*(lane +   0)));
        const float d1 = __half2float(*reinterpret_cast<const half *>(t0 + 2*(lane +  32)));
        const float d2 = __half2float(*reinterpret_cast<const half *>(t0 + 2*(lane +  64)));
        const float d3 = __half2float(*reinterpret_cast<const half *>(t0 + 2*(lane +  96)));
        const float d4 = __half2float(*reinterpret_cast<const half *>(t1 + 2*(lane +   0)));
        const float d5 = __half2float(*reinterpret_cast<const half *>(t1 + 2*(lane +  32)));
        const float d6 = __half2float(*reinterpret_cast<const half *>(t1 + 2*(lane +  64)));
        const float d7 = __half2float(*reinterpret_cast<const half *>(t1 + 2*(lane +  96)));
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
#pragma unroll
            for (int t = 0; t < 11; ++t) {
                const int k = 3*t;
                const int lut = t3p5_lut_lane(lane, yb.qs[k],
                    k + 1 < 32 ? yb.qs[k + 1] : 0, k + 2 < 32 ? yb.qs[k + 2] : 0);
                const uint32_t p0 = __ldg(reinterpret_cast<const uint32_t *>(t0 + 256 + (sb*11 + t)*128 + 4*lane));
                const uint32_t p1 = __ldg(reinterpret_cast<const uint32_t *>(t1 + 256 + (sb*11 + t)*128 + 4*lane));
                a0 += t3p5_shfl(lut, (p0 >>  0) & 31); a1 += t3p5_shfl(lut, (p0 >>  8) & 31);
                a2 += t3p5_shfl(lut, (p0 >> 16) & 31); a3 += t3p5_shfl(lut, (p0 >> 24) & 31);
                a4 += t3p5_shfl(lut, (p1 >>  0) & 31); a5 += t3p5_shfl(lut, (p1 >>  8) & 31);
                a6 += t3p5_shfl(lut, (p1 >> 16) & 31); a7 += t3p5_shfl(lut, (p1 >> 24) & 31);
            }
            const float dy = __low2float(yb.ds);
            b0 += float(a0)*dy; b1 += float(a1)*dy; b2 += float(a2)*dy; b3 += float(a3)*dy;
            b4 += float(a4)*dy; b5 += float(a5)*dy; b6 += float(a6)*dy; b7 += float(a7)*dy;
        }
        o0 += b0*d0; o1 += b1*d1; o2 += b2*d2; o3 += b3*d3;
        o4 += b4*d4; o5 += b5*d5; o6 += b6*d6; o7 += b7*d7;
    }
    out[row_base + lane +   0] = o0; out[row_base + lane +  32] = o1;
    out[row_base + lane +  64] = o2; out[row_base + lane +  96] = o3;
    out[row_base + lane + 128] = o4; out[row_base + lane + 160] = o5;
    out[row_base + lane + 192] = o6; out[row_base + lane + 224] = o7;
}

void ggml_cuda_mul_mat_vec_t3b8(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    GGML_ASSERT(nrows % 128 == 0);
    constexpr int rows_per_warp = 128;
    const bool batched = nvec >= 4;
    const int warps_per_block = batched ? 8 : 4;
    const dim3 blocks(
        batched ? nrows/rows_per_warp
                : (nrows + rows_per_warp*warps_per_block - 1)/(rows_per_warp*warps_per_block),
        batched ? (nvec + warps_per_block - 1)/warps_per_block : nvec, 1);
    constexpr bool use_t3b8_256 = false;
    if (use_t3b8_256 && !batched && nrows % 256 == 0) {
        constexpr int warps_per_block_256 = 2;
        const dim3 blocks256(nrows/(256*warps_per_block_256), nvec, 1);
        mul_mat_vec_t3b8_256<<<blocks256, 32*warps_per_block_256, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, stride_vec_y, stride_vec_dst);
    } else if (batched) {
        mul_mat_vec_t3b8<true><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
    } else {
        mul_mat_vec_t3b8<false><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
    }
}

template <bool batched>
__global__ void mul_mat_vec_t3p20(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int rows_per_warp = 128;
    constexpr int nacc = 4;
    const int warps_per_block = blockDim.x >> 5;
    const int row_base = batched ? blockIdx.x*rows_per_warp
                                 : (blockIdx.x*warps_per_block + warp)*rows_per_warp;
    const int vec = batched ? blockIdx.y*warps_per_block + warp : blockIdx.y;
    if constexpr (batched) {
        if (vec >= nvec) return;
    }

    const int nb128 = ncols/128;
    const size_t group128_stride = size_t(nb128)*4480;
    const uint8_t * group = vx + size_t(row_base/128)*group128_stride;
    const block_q8_1 * y = vy + size_t(vec)*stride_vec_y;
    float out[nacc] = {0, 0, 0, 0};

    for (int ib = 0; ib < nb128; ++ib) {
        const uint8_t * tile = group + size_t(ib)*4480;
        float dw[nacc];
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) {
            dw[r4] = __half2float(*reinterpret_cast<const half *>(tile + 2*(32*r4 + lane)));
        }
        float block_sum[nacc] = {0, 0, 0, 0};
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc[nacc] = {0, 0, 0, 0};
#pragma unroll
            for (int t = 0; t < 11; ++t) {
                const int k = 3*t;
                const int lut = t3p5_lut_lane(lane, yb.qs[k],
                    k + 1 < 32 ? yb.qs[k + 1] : 0, k + 2 < 32 ? yb.qs[k + 2] : 0);
                const uint8_t * p = tile + 256 + (sb*11 + t)*96 + 3*lane;
                const uint32_t packed = uint32_t(__ldg(p + 0)) |
                    (uint32_t(__ldg(p + 1)) << 8) | (uint32_t(__ldg(p + 2)) << 16);
#pragma unroll
                for (int r4 = 0; r4 < nacc; ++r4) {
                    acc[r4] += t3p5_shfl(lut, (packed >> (5*r4)) & 31);
                }
            }
            const float dy = __low2float(yb.ds);
#pragma unroll
            for (int r4 = 0; r4 < nacc; ++r4) block_sum[r4] += float(acc[r4])*dy;
        }
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) out[r4] += block_sum[r4]*dw[r4];
    }
#pragma unroll
    for (int r4 = 0; r4 < nacc; ++r4) {
        const int row = row_base + 32*r4 + lane;
        if (row < nrows) dst[size_t(vec)*stride_vec_dst + row] = out[r4];
    }
}

void ggml_cuda_mul_mat_vec_t3p20(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    GGML_ASSERT(nrows % 128 == 0);
    constexpr int rows_per_warp = 128;
    const bool batched = nvec >= 4;
    const int warps_per_block = batched ? 8 : 4;
    const dim3 blocks(
        batched ? nrows/rows_per_warp
                : (nrows + rows_per_warp*warps_per_block - 1)/(rows_per_warp*warps_per_block),
        batched ? (nvec + warps_per_block - 1)/warps_per_block : nvec, 1);
    const bool profile = t3p20_profile_enabled();
    cudaEvent_t profile_start = nullptr;
    cudaEvent_t profile_stop = nullptr;
    if (profile) {
        CUDA_CHECK(cudaEventCreate(&profile_start));
        CUDA_CHECK(cudaEventCreate(&profile_stop));
        CUDA_CHECK(cudaEventRecord(profile_start, stream));
    }
    if (batched) {
        mul_mat_vec_t3p20<true><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst);
    } else {
        mul_mat_vec_t3p20<false><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst);
    }
    if (profile) {
        CUDA_CHECK(cudaEventRecord(profile_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(profile_stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, profile_start, profile_stop));
        auto & total = t3p20_profile_totals[std::make_tuple(ncols, nrows, nvec)];
        total.calls++;
        total.total_ms += elapsed_ms;
        CUDA_CHECK(cudaEventDestroy(profile_start));
        CUDA_CHECK(cudaEventDestroy(profile_stop));
    }
}
