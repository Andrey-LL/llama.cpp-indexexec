#include "q2lane4.cuh"

#include <cstdint>

// 32 output rows, one 128-value Q2 group.  Each row stores four Q2 codes per
// byte, so the payload stays exactly 2 bpw while the K loop advances by four.
struct q2_lane4_group {
    uint16_t scales[32];
    uint8_t codes[32][32];
};
static_assert(sizeof(q2_lane4_group) == 1088, "wrong q2_lane4 group size");

// One warp distributes all 16 combinations of two Q2 values across lanes
// 0..15.  The source lane is selected by SHFL, so four weights need only two
// grouped lookups rather than four independent per-weight decodes.
static __device__ __forceinline__ int q2_lane4_lut_lane(int lane, int a0, int a1) {
    if (lane >= 16) return 0;
    int value = -(a0 + a1);
    const int q0 = lane & 3;
    const int q1 = (lane >> 2) & 3;
    if (q0 & 1) value += a0;
    if (q0 & 2) value += a0 + a0;
    if (q1 & 1) value += a1;
    if (q1 & 2) value += a1 + a1;
    return value;
}

static __device__ __forceinline__ int q2_lane4_shfl(int value, int source) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, source, 32);
#else
    return __shfl_sync(0xffffffffu, value, source, 32);
#endif
}

template <int warps_per_block>
__global__ static void q2_lane4_gemv_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    constexpr int nacc = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * 128;
    const int vec = static_cast<int>(blockIdx.y);
    if (row_base >= nrows || vec >= nvec) return;

    const int nblocks = ncols / QK_Q2_MASK32_0;
    const size_t group_stride = static_cast<size_t>(nblocks) * sizeof(q2_lane4_group);
    const q2_lane4_group * groups = reinterpret_cast<const q2_lane4_group *>(vx);
    const block_q8_1 * y = vy + static_cast<size_t>(vec) * stride_vec_y;
    float out[nacc] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int ib = 0; ib < nblocks; ++ib) {
        const q2_lane4_group * group[nacc];
        float weight_scale[nacc];
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) {
            const int group_index = row_base / 32 + r4;
            group[r4] = reinterpret_cast<const q2_lane4_group *>(
                reinterpret_cast<const uint8_t *>(groups) +
                static_cast<size_t>(group_index) * group_stride +
                static_cast<size_t>(ib) * sizeof(q2_lane4_group));
            weight_scale[r4] = __half2float(*reinterpret_cast<const half *>(&group[r4]->scales[lane]));
        }
        float block_sum[nacc] = { 0.0f, 0.0f, 0.0f, 0.0f };

#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc[nacc] = { 0, 0, 0, 0 };
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t aw = __ldg(reinterpret_cast<const uint32_t *>(yb.qs + t*4));
                const int a0 = static_cast<int>(static_cast<int8_t>((aw >>  0) & 0xff));
                const int a1 = static_cast<int>(static_cast<int8_t>((aw >>  8) & 0xff));
                const int a2 = static_cast<int>(static_cast<int8_t>((aw >> 16) & 0xff));
                const int a3 = static_cast<int>(static_cast<int8_t>((aw >> 24) & 0xff));
                const int lut01 = q2_lane4_lut_lane(lane, a0, a1);
                const int lut23 = q2_lane4_lut_lane(lane, a2, a3);
#pragma unroll
                for (int r4 = 0; r4 < nacc; ++r4) {
                    const uint8_t code = __ldg(&group[r4]->codes[lane][sb*8 + t]);
                    acc[r4] += q2_lane4_shfl(lut01, code & 0x0f);
                    acc[r4] += q2_lane4_shfl(lut23, code >> 4);
                }
            }
            const float dy = __low2float(yb.ds);
#pragma unroll
            for (int r4 = 0; r4 < nacc; ++r4) block_sum[r4] += static_cast<float>(acc[r4]) * dy;
        }
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) out[r4] += block_sum[r4] * weight_scale[r4];
    }

#pragma unroll
    for (int r4 = 0; r4 < nacc; ++r4) {
        const int row = row_base + r4*32 + lane;
        if (row < nrows) dst[static_cast<size_t>(vec) * stride_vec_dst + row] = out[r4];
    }
}

void ggml_cuda_mul_mat_vec_q2_lane4(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("q2lane4: active ncols=%d nrows=%d nvec=%d\n", ncols, nrows, nvec);
        logged = true;
    }
    GGML_ASSERT(ncols % QK_Q2_MASK32_0 == 0);
    GGML_ASSERT(nrows % 128 == 0);
    constexpr int warps_per_block = 4;
    const dim3 blocks((nrows + 128*warps_per_block - 1)/(128*warps_per_block), nvec, 1);
    q2_lane4_gemv_kernel<warps_per_block><<<blocks, 32*warps_per_block, 0, stream>>>(
        static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
        stride_vec_y, stride_vec_dst);
}
