#include "q2mask32.cuh"

#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <tuple>

struct q2_mask32_profile_event {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    int ncols = 0;
    int nrows = 0;
    int nvec = 0;
    int rows = 32;
};

struct q2_mask32_profile_aggregate {
    int calls = 0;
    double total_ms = 0.0;
};

static std::map<std::tuple<int, int, int, int>, q2_mask32_profile_aggregate> q2_mask32_profile_totals;

static void q2_mask32_profile_dump() {
    if (q2_mask32_profile_totals.empty()) {
        return;
    }
    std::fprintf(stderr, "q2mask32 profile: ncols nrows nvec rows calls total_ms avg_us Gweight/s\n");
    for (const auto & entry : q2_mask32_profile_totals) {
        const auto [ncols, nrows, nvec, rows] = entry.first;
        const q2_mask32_profile_aggregate & total = entry.second;
        const double weights = double(ncols) * double(nrows) * double(nvec) * double(total.calls);
        const double gweight_s = total.total_ms > 0.0 ? weights / (total.total_ms * 1.0e6) : 0.0;
        const double avg_us = total.calls > 0 ? total.total_ms * 1000.0 / total.calls : 0.0;
        std::fprintf(stderr, "q2mask32 profile: %d %d %d %d %d %.3f %.2f %.2f\n",
            ncols, nrows, nvec, rows, total.calls, total.total_ms, avg_us, gweight_s);
    }
    q2_mask32_profile_totals.clear();
}

static bool q2_mask32_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_Q2MASK32_PROFILE");
        if (!value || value[0] == '0') {
            return false;
        }
        std::atexit(q2_mask32_profile_dump);
        return true;
    }();
    return enabled;
}

// One tile contains 32 output rows and one 128-value Q2 group per row.
// The first 64 bytes are the 32 FP16 weight scales.  The remaining 1024 bytes
// are 128 pairs of row bitplanes: mask0[k], mask1[k].
struct q2_mask32_group {
    uint16_t scales[32];
    uint32_t masks[128][2];
};
static_assert(sizeof(q2_mask32_group) == 1088, "wrong q2_mask32 group size");

static __device__ __forceinline__ int q2_mask32_direct_value(
        uint32_t mask0, uint32_t mask1, int lane, int activation) {
    int value = 0;
    if ((mask0 >> lane) & 1u) value += activation;
    if ((mask1 >> lane) & 1u) value += activation + activation;
    value -= activation;
    return value;
}

__global__ static void q2_mask32_gemv_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int group = static_cast<int>(blockIdx.x);
    const int vec = static_cast<int>(blockIdx.y);
    const int row = group*32 + lane;
    if (row >= nrows || vec >= nvec) return;

    const int nblocks = ncols / QK_Q2_MASK32_0;
    const size_t group_stride = static_cast<size_t>(nblocks) * sizeof(q2_mask32_group);
    const q2_mask32_group * groups = reinterpret_cast<const q2_mask32_group *>(vx);
    const block_q8_1 * y = vy + static_cast<size_t>(vec) * stride_vec_y;
    float out = 0.0f;

    for (int ib = 0; ib < nblocks; ++ib) {
        const q2_mask32_group * block = reinterpret_cast<const q2_mask32_group *>(
            reinterpret_cast<const uint8_t *>(groups) + static_cast<size_t>(group) * group_stride +
            static_cast<size_t>(ib) * sizeof(q2_mask32_group));
        const float weight_scale = __half2float(*reinterpret_cast<const half *>(&block->scales[lane]));
        float block_sum = 0.0f;

#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc = 0;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int activation = static_cast<int>(__ldg(yb.qs + k));
                const uint32_t mask0 = __ldg(&block->masks[sb*32 + k][0]);
                const uint32_t mask1 = __ldg(&block->masks[sb*32 + k][1]);
                acc += q2_mask32_direct_value(mask0, mask1, lane, activation);
            }
            block_sum += static_cast<float>(acc) * __low2float(yb.ds);
        }
        out += block_sum * weight_scale;
    }

    dst[static_cast<size_t>(vec) * stride_vec_dst + row] = out;
}

// The 128-row variant reuses the same mask layout but lets one warp keep four
// output accumulators, reducing the number of tiny blocks for model-shaped GEMV.
template <int warps_per_block>
__global__ static void q2_mask32_gemv_128_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int nacc = 4;
    const int row_base = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * 128;
    const int vec = static_cast<int>(blockIdx.y);
    if (row_base >= nrows || vec >= nvec) return;

    const int nblocks = ncols / QK_Q2_MASK32_0;
    const size_t group_stride = static_cast<size_t>(nblocks) * sizeof(q2_mask32_group);
    const q2_mask32_group * groups = reinterpret_cast<const q2_mask32_group *>(vx);
    const block_q8_1 * y = vy + static_cast<size_t>(vec) * stride_vec_y;
    float out[nacc] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int ib = 0; ib < nblocks; ++ib) {
        const q2_mask32_group * group[ nacc ];
        float weight_scale[ nacc ];
#pragma unroll
        for (int r4 = 0; r4 < nacc; ++r4) {
            const int group_index = row_base / 32 + r4;
            group[r4] = reinterpret_cast<const q2_mask32_group *>(
                reinterpret_cast<const uint8_t *>(groups) +
                static_cast<size_t>(group_index) * group_stride +
                static_cast<size_t>(ib) * sizeof(q2_mask32_group));
            weight_scale[r4] = __half2float(*reinterpret_cast<const half *>(&group[r4]->scales[lane]));
        }
        float block_sum[nacc] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const block_q8_1 & yb = y[ib*4 + sb];
            int acc[nacc] = { 0, 0, 0, 0 };
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int activation = static_cast<int>(__ldg(yb.qs + k));
#pragma unroll
                for (int r4 = 0; r4 < nacc; ++r4) {
                    const uint32_t mask0 = __ldg(&group[r4]->masks[sb*32 + k][0]);
                    const uint32_t mask1 = __ldg(&group[r4]->masks[sb*32 + k][1]);
                    acc[r4] += q2_mask32_direct_value(mask0, mask1, lane, activation);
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

void ggml_cuda_mul_mat_vec_q2_mask32(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    static bool logged = false;
    if (!logged) {
        GGML_LOG_INFO("q2mask32: active ncols=%d nrows=%d nvec=%d\n", ncols, nrows, nvec);
        logged = true;
    }
    GGML_ASSERT(ncols % QK_Q2_MASK32_0 == 0);
    GGML_ASSERT(nrows % 32 == 0);
    const char * rows_env = std::getenv("GGML_CUDA_Q2MASK32_ROWS");
    const bool use_128 = rows_env &&
        (std::atoi(rows_env) == 128 || (std::strcmp(rows_env, "auto") == 0 &&
            (nrows >= 8192 || ncols >= 8192))) && nrows % 128 == 0;
    const bool profile = q2_mask32_profile_enabled();
    q2_mask32_profile_event profile_event;
    if (profile) {
        CUDA_CHECK(cudaEventCreate(&profile_event.start));
        CUDA_CHECK(cudaEventCreate(&profile_event.stop));
        profile_event.ncols = ncols;
        profile_event.nrows = nrows;
        profile_event.nvec = nvec;
        profile_event.rows = use_128 ? 128 : 32;
        CUDA_CHECK(cudaEventRecord(profile_event.start, stream));
    }
    if (use_128) {
        constexpr int warps_per_block = 4;
        const dim3 blocks((nrows + 128*warps_per_block - 1)/(128*warps_per_block), nvec, 1);
        q2_mask32_gemv_128_kernel<warps_per_block><<<blocks, 32*warps_per_block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst);
    } else {
        const dim3 blocks((nrows + 31)/32, nvec, 1);
        q2_mask32_gemv_kernel<<<blocks, 32, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst);
    }
    if (profile) {
        CUDA_CHECK(cudaEventRecord(profile_event.stop, stream));
        // Profiling is explicitly diagnostic: synchronize only when requested
        // so each kernel's elapsed time is available before the DLL unloads.
        CUDA_CHECK(cudaEventSynchronize(profile_event.stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, profile_event.start, profile_event.stop));
        auto & total = q2_mask32_profile_totals[std::make_tuple(
            profile_event.ncols, profile_event.nrows, profile_event.nvec, profile_event.rows)];
        total.calls++;
        total.total_ms += elapsed_ms;
        CUDA_CHECK(cudaEventDestroy(profile_event.start));
        CUDA_CHECK(cudaEventDestroy(profile_event.stop));
    }
}
