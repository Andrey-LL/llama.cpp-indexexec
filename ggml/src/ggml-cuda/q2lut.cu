#include "q2lut.cuh"

#include <array>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
#include "ggml-cpu/ternary-operation.h"
#endif


struct q2lut_profile_aggregate {
    int calls = 0;
    double total_ms = 0.0;
};

static std::map<std::tuple<int, int, int, int>, q2lut_profile_aggregate> q2lut_profile_totals;

static void q2lut_profile_dump() {
    if (q2lut_profile_totals.empty()) {
        return;
    }
    std::fprintf(stderr, "q2lut profile: ncols nrows nvec pq2 calls total_ms avg_us Gweight/s\n");
    for (const auto & entry : q2lut_profile_totals) {
        const auto [ncols, nrows, nvec, pq2] = entry.first;
        const q2lut_profile_aggregate & total = entry.second;
        const double weights = double(ncols) * double(nrows) * double(nvec) * double(total.calls);
        const double gweight_s = total.total_ms > 0.0 ? weights / (total.total_ms * 1.0e6) : 0.0;
        const double avg_us = total.calls > 0 ? total.total_ms * 1000.0 / total.calls : 0.0;
        std::fprintf(stderr, "q2lut profile: %d %d %d %d %d %.3f %.2f %.2f\n",
            ncols, nrows, nvec, pq2, total.calls, total.total_ms, avg_us, gweight_s);
    }
    q2lut_profile_totals.clear();
}

static bool q2lut_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_Q2LUT_PROFILE");
        if (!value || value[0] == '0') {
            return false;
        }
        std::atexit(q2lut_profile_dump);
        return true;
    }();
    return enabled;
}

// This is the generic packed-code lookup path. The Runtime Foundry pair-v6
// route uses the model's ternary contract and a nine-state selector LUT.
static __device__ __forceinline__ int q2lut_lane(int lane, int x0, int x1) {
    if (lane >= 16) {
        return 0;
    }
    const uint32_t bit = 1u << lane;
    int value = 0;
    // q=0..3 means -1,0,+1,+2.  Keep the LUT construction multiply-free.
    if (bit & 0x1111u) value -= x0;
    if (bit & 0x4444u) value += x0;
    if (bit & 0x8888u) value += x0 + x0;
    if (bit & 0x000fu) value -= x1;
    if (bit & 0x0f00u) value += x1;
    if (bit & 0xf000u) value += x1 + x1;
    return value;
}

static __device__ __forceinline__ int q2lut_shfl(int value, int source) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, source, 32);
#else
    return __shfl_sync(0xffffffffu, value, source, 32);
#endif
}

static __device__ __forceinline__ int q2lut_shfl_down8(int value, int delta) {
#if __CUDA_ARCH__ < 700
    return __shfl_down(value, delta, 8);
#else
    return __shfl_down_sync(0xffffffffu, value, delta, 8);
#endif
}

static __device__ __forceinline__ int q2lut_shfl_width(int value, int source, int width) {
#if __CUDA_ARCH__ < 700
    return __shfl(value, source, width);
#else
    return __shfl_sync(0xffffffffu, value, source, width);
#endif
}

// Q2 blocks start their byte stream at offset 2, and successive rows have
// 18/34-byte strides.  Do not rely on alignment of a uint32_t load here.
static __device__ __forceinline__ uint32_t q2lut_load_u32(const uint8_t * p) {
    return uint32_t(__ldg(p + 0)) |
        (uint32_t(__ldg(p + 1)) << 8) |
        (uint32_t(__ldg(p + 2)) << 16) |
        (uint32_t(__ldg(p + 3)) << 24);
}

// Q2_0's CPU reference quantizes activations through the CPU Q8_0 path:
// d = amax/127, id = 127/amax, q = round-to-nearest-even(x*id).  The generic
// CUDA Q8_1 quantizer uses x/d instead, which can change a few integer codes.
// Keep this conversion local to Q2LUT MUL_MAT_ID so its inputs match CPU Q8_0.
static __global__ void q2lut_quantize_q8_1_match_q8_0_kernel(
        const float * __restrict__ src, block_q8_1 * __restrict__ dst,
        int ncols, int ncols_padded, int nchannels, int ntokens,
        size_t stride_channel, size_t stride_token) {
    const int block = blockIdx.x;
    const int channel = blockIdx.y;
    const int token = blockIdx.z;
    const int lane = threadIdx.x;
    const int col = block * QK8_1 + lane;
    if (channel >= nchannels || token >= ntokens || col >= ncols_padded) return;

    const float * row = src + size_t(token) * stride_token + size_t(channel) * stride_channel;
    const float x = col < ncols ? row[col] : 0.0f;
    const float amax = warp_reduce_max<QK8_1>(fabsf(x));
    // Match the CPU AVX2 Q8_0 path's separately rounded scalar divide and
    // vector multiply.  With fast CUDA division, a value on a Q8 rounding
    // boundary can land on the adjacent integer even though the weights and
    // raw activation are identical.
    const float d = __fdiv_rn(amax, 127.0f);
    const float id = amax != 0.0f ? __fdiv_rn(127.0f, amax) : 0.0f;
    const int q = __float2int_rn(__fmul_rn(x, id));
    dst[(size_t(token) * nchannels + size_t(channel)) * size_t(ncols_padded / QK8_1) + size_t(block)].qs[lane] = int8_t(q);

    const int sum_q = warp_reduce_sum<QK8_1>(q);
    if (lane == 0) {
        const float s = __fmul_rn(d, float(sum_q));
        dst[(size_t(token) * nchannels + size_t(channel)) * size_t(ncols_padded / QK8_1) + size_t(block)].ds = make_half2(d, s);
    }
}

void ggml_cuda_quantize_q8_1_match_q8_0(
        const float * src, block_q8_1 * dst, int ncols, int ncols_padded,
        int nchannels, int ntokens, size_t stride_channel, size_t stride_token,
        cudaStream_t stream) {
    if (!src || !dst || ncols <= 0 || ncols_padded < ncols || ncols_padded % QK8_1 != 0 ||
        nchannels <= 0 || ntokens <= 0 || stride_channel < size_t(ncols) ||
        stride_token < stride_channel * size_t(nchannels)) {
        GGML_ABORT("invalid Runtime Q2LUT Q8_0-compatible quantization geometry");
    }
    const dim3 grid(ncols_padded / QK8_1, nchannels, ntokens);
    q2lut_quantize_q8_1_match_q8_0_kernel<<<grid, QK8_1, 0, stream>>>(
        src, dst, ncols, ncols_padded, nchannels, ntokens, stride_channel, stride_token);
    CUDA_CHECK(cudaGetLastError());
}

template <bool pq2, int warps_per_block, bool batched>
__global__ void mul_mat_vec_q2lut_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    constexpr int qk = pq2 ? QK_PQ2_0 : QK2_0;
    constexpr int chunks = qk / QK8_1;
    constexpr int block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_base = batched
        ? blockIdx.x*32
        : (blockIdx.x*warps_per_block + warp)*32;
    const int vec = batched
        ? blockIdx.y*warps_per_block + warp
        : blockIdx.y;

    if (row_base >= nrows || vec >= nvec) {
        return;
    }

    // Every lane in this warp must participate in q2lut_shfl(), because a
    // packed Q2 code may select any LUT lane 0..15. Tail lanes still build
    // their activation LUT, but must not read a nonexistent weight row or
    // write an output.
    const bool row_valid = row_base + lane < nrows;
    const int nb = ncols / qk;
    const size_t row_stride = size_t(nb)*block_size;
    const uint8_t * row = row_valid ? vx + size_t(row_base + lane)*row_stride : nullptr;
    const block_q8_1 * y = vy + size_t(vec)*stride_vec_y;
    float out = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * block = row_valid ? row + size_t(ib)*block_size : nullptr;
        const float dw = row_valid ? __half2float(*reinterpret_cast<const half *>(block)) : 0.0f;
        float block_sum = 0.0f;

#pragma unroll
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const block_q8_1 & yb = y[ib*chunks + chunk];
            // Read the eight Q2 bytes of this 32-value chunk as two words.
            // The old version reloaded one byte for every pair, multiplying
            // the already-strided row-major traffic by sixteen.
            uint32_t qword0 = 0;
            uint32_t qword1 = 0;
            if (row_valid) {
                const uint8_t * qchunk = block + 2 + chunk*8;
                qword0 = q2lut_load_u32(qchunk + 0);
                qword1 = q2lut_load_u32(qchunk + 4);
            }
            int acc = 0;

#pragma unroll
            for (int pair = 0; pair < 16; ++pair) {
                const int lut = q2lut_lane(lane, yb.qs[2*pair], yb.qs[2*pair + 1]);
                const uint32_t packed = pair < 8 ? qword0 : qword1;
                const int code = row_valid ? int((packed >> (4*(pair & 7))) & 0xf) : 0;
                const int selected = q2lut_shfl(lut, code);
                if (row_valid) {
                    acc += selected;
                }
            }
            block_sum += float(acc)*__low2float(yb.ds);
        }
        out += block_sum*dw;
    }

    if (row_valid) {
        dst[size_t(vec)*stride_vec_dst + row_base + lane] = out;
    }
}

// Row-major mapping for the native PQ2_0 GGUF layout: one warp owns one
// output row and adjacent lanes read adjacent packed weight bytes. Each byte
// represents four ternary weights. Eight-lane subwarps reduce one Q8_0
// chunk; the four integer sums then follow the original FP32 FMA sequence.
template <bool pq2, int warps_per_block>
__global__ void mul_mat_vec_q2lut_rowmajor_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, int ncols, int nrows, int nvec,
        int stride_vec_y, int stride_vec_dst) {
    constexpr int qk = pq2 ? QK_PQ2_0 : QK2_0;
    constexpr int chunks = qk / QK8_1;
    constexpr int block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    const int vec = blockIdx.y;
    if (row >= nrows || vec >= nvec) return;

    const int nb = ncols / qk;
    const uint8_t * row_data = vx + size_t(row) * size_t(nb) * block_size;
    const block_q8_1 * y = vy + size_t(vec) * size_t(stride_vec_y);
    float out = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * block = row_data + size_t(ib) * block_size;
        float block_sum = 0.0f;
        for (int chunk_base = 0; chunk_base < chunks; chunk_base += 4) {
            const int group = lane >> 3;
            const int chunk = chunk_base + group;
            int sum = 0;
            if (chunk < chunks) {
                const uint8_t packed = block[2 + chunk * 8 + (lane & 7)];
                const int q0 = (packed      ) & 3;
                const int q1 = (packed >>  2) & 3;
                const int q2 = (packed >>  4) & 3;
                const int q3 = (packed >>  6) & 3;
                const block_q8_1 * yb = y + ib * chunks + chunk;
                const int x0 = int(yb->qs[(lane & 7) * 4 + 0]);
                const int x1 = int(yb->qs[(lane & 7) * 4 + 1]);
                const int x2 = int(yb->qs[(lane & 7) * 4 + 2]);
                const int x3 = int(yb->qs[(lane & 7) * 4 + 3]);
                sum = (q0 - 1) * x0 + (q1 - 1) * x1 + (q2 - 1) * x2 + (q3 - 1) * x3;
            }
            sum += q2lut_shfl_down8(sum, 4);
            sum += q2lut_shfl_down8(sum, 2);
            sum += q2lut_shfl_down8(sum, 1);
            const int group_sum = q2lut_shfl_width(sum, 0, 8);
            const int sums[4] = {
                q2lut_shfl(group_sum, 0),
                q2lut_shfl(group_sum, 8),
                q2lut_shfl(group_sum, 16),
                q2lut_shfl(group_sum, 24),
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int current_chunk = chunk_base + i;
                if (current_chunk < chunks) {
                    const float scale = __low2float(y[ib * chunks + current_chunk].ds);
                    block_sum = __fmaf_rn(float(sums[i]), scale, block_sum);
                }
            }
        }
        const float dw = __half2float(*reinterpret_cast<const half *>(block));
        out = __fmaf_rn(block_sum, dw, out);
    }
    if (lane == 0) dst[size_t(vec) * size_t(stride_vec_dst) + size_t(row)] = out;
}

template <bool pq2, int warps_per_block>
__global__ void mul_mat_id_q2lut_rowmajor_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst,
        int ncols, int nrows, int nexperts, int top_k, int nchannels_y, int ntokens,
        size_t row_stride_x, size_t expert_stride_x, int stride_vec_y,
        int ids_stride, size_t stride_slot_dst, size_t stride_token_dst) {
    constexpr int qk = pq2 ? QK_PQ2_0 : QK2_0;
    constexpr int chunks = qk / QK8_1;
    constexpr int block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    const int route = blockIdx.y;
    const int token = route / top_k;
    const int slot = route - token * top_k;
    if (row >= nrows || token >= ntokens) return;

    const int expert = ids[token * ids_stride + slot];
    if (expert < 0 || expert >= nexperts) return;

    const int nb = ncols / qk;
    const uint8_t * row_data = vx + size_t(expert) * expert_stride_x + size_t(row) * row_stride_x;
    const int y_route = token * nchannels_y + slot % nchannels_y;
    const block_q8_1 * y = vy + size_t(y_route) * size_t(stride_vec_y);
    float out = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * block = row_data + size_t(ib) * block_size;
        float block_sum = 0.0f;
        for (int chunk_base = 0; chunk_base < chunks; chunk_base += 4) {
            const int group = lane >> 3;
            const int chunk = chunk_base + group;
            int sum = 0;
            if (chunk < chunks) {
                const uint8_t packed = block[2 + chunk * 8 + (lane & 7)];
                const int q0 = packed & 3;
                const int q1 = (packed >> 2) & 3;
                const int q2 = (packed >> 4) & 3;
                const int q3 = (packed >> 6) & 3;
                const block_q8_1 * yb = y + ib * chunks + chunk;
                const int x0 = int(yb->qs[(lane & 7) * 4 + 0]);
                const int x1 = int(yb->qs[(lane & 7) * 4 + 1]);
                const int x2 = int(yb->qs[(lane & 7) * 4 + 2]);
                const int x3 = int(yb->qs[(lane & 7) * 4 + 3]);
                sum = (q0 - 1) * x0 + (q1 - 1) * x1 + (q2 - 1) * x2 + (q3 - 1) * x3;
            }
            sum += q2lut_shfl_down8(sum, 4);
            sum += q2lut_shfl_down8(sum, 2);
            sum += q2lut_shfl_down8(sum, 1);
            const int group_sum = q2lut_shfl_width(sum, 0, 8);
            const float sums[4] = {
                float(q2lut_shfl(group_sum, 0)),
                float(q2lut_shfl(group_sum, 8)),
                float(q2lut_shfl(group_sum, 16)),
                float(q2lut_shfl(group_sum, 24)),
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int current_chunk = chunk_base + i;
                if (current_chunk < chunks) {
                    const float scale = __low2float(y[ib * chunks + current_chunk].ds);
                    block_sum = __fmaf_rn(sums[i], scale, block_sum);
                }
            }
        }
        const float dw = __half2float(*reinterpret_cast<const half *>(block));
        out = __fmaf_rn(block_sum, dw, out);
    }

    if (lane == 0) {
        dst[size_t(token) * stride_token_dst + size_t(slot) * stride_slot_dst + size_t(row)] = out;
    }
}

static __global__ void q2lut_remap_expert_ids_kernel(
        const int32_t * __restrict__ ids, int32_t * __restrict__ local_ids,
        int top_k, int ntokens, int ids_stride, int local_experts, int expert_base) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = top_k * ntokens;
    if (index >= total) return;
    const int token = index / top_k;
    const int slot = index - token * top_k;
    const int global_expert = ids[token * ids_stride + slot];
    local_ids[token * ids_stride + slot] =
            global_expert >= expert_base && global_expert - expert_base < local_experts
                    ? global_expert - expert_base : -1;
}

template <bool pq2>
static void q2lut_launch_rowmajor(const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int warps, cudaStream_t stream) {
    switch (warps) {
        case 2:
            mul_mat_vec_q2lut_rowmajor_kernel<pq2, 2><<<dim3((nrows + 1) / 2, nvec), 64, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
            break;
        case 8:
            mul_mat_vec_q2lut_rowmajor_kernel<pq2, 8><<<dim3((nrows + 7) / 8, nvec), 256, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
            break;
        default:
            mul_mat_vec_q2lut_rowmajor_kernel<pq2, 4><<<dim3((nrows + 3) / 4, nvec), 128, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst);
            break;
    }
}

bool ggml_cuda_q2lut_mmid_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!src0 || !src1 || !ids || !dst) return false;
    const char * trace = std::getenv("GGML_CUDA_MUL_MAT_ID_TRACE_LAYOUT");
    auto reject_layout = [&](const char * reason) {
        if (trace && trace[0] != '0') {
            std::fprintf(stderr,
                "[runtime-cuda] Q2LUT-MMID rejected tensor=%s reason=%s type=%s X=%d/%lld,%lld,%lld,%lld "
                "W=%lld,%lld,%lld,%lld nb=%zu,%zu,%zu ID=%d/%lld,%lld,%lld,%lld nb=%zu,%zu "
                "Y=%d/%lld,%lld,%lld,%lld nb=%zu,%zu,%zu Q2LUT=%s\n",
                src0->name, reason, ggml_type_name(src0->type), int(src1->type),
                (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2], (long long) src1->ne[3],
                (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], int(ids->type),
                (long long) ids->ne[0], (long long) ids->ne[1], (long long) ids->ne[2], (long long) ids->ne[3],
                ids->nb[0], ids->nb[1], int(dst->type),
                (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3],
                dst->nb[0], dst->nb[1], dst->nb[2],
                std::getenv("GGML_CUDA_Q2LUT") ? std::getenv("GGML_CUDA_Q2LUT") : "unset");
        }
        return false;
    };
    if (trace && trace[0] != '0') {
        static std::mutex trace_mutex;
        static std::unordered_set<std::string> reported;
        const std::string key = std::string(src0->name) + ":" + std::to_string(src0->ne[0]) + ":" +
            std::to_string(src0->ne[1]) + ":" + std::to_string(src0->ne[2]);
        std::lock_guard<std::mutex> lock(trace_mutex);
        if (reported.insert(key).second) {
            std::fprintf(stderr,
                "[runtime-cuda] Q2LUT-MMID layout tensor=%s W=(%lld,%lld,%lld) nb=(%zu,%zu,%zu) "
                "X=(%lld,%lld,%lld) ID=(%lld,%lld) Y=(%lld,%lld,%lld)\n",
                src0->name, (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2],
                (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                (long long) ids->ne[0], (long long) ids->ne[1],
                (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2]);
        }
    }
    const char * enabled = std::getenv("GGML_CUDA_Q2LUT");
    bool indexed_weight = false;
    int weight_scale_inputs = 0;
#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
    uint32_t block_k = 0;
    uint32_t block_bytes = 0;
    uint32_t scale_offset = 0;
    uint32_t code_offset = 0;
    int8_t code_map[4]{};
    indexed_weight = ggml_indexed_ternary_tensor_enabled(src0) &&
            ggml_indexed_ternary_get_format(src0, code_map, &block_k, &block_bytes,
                    &scale_offset, &code_offset);
    if (indexed_weight) weight_scale_inputs = int(block_k);
    GGML_UNUSED(block_k);
    GGML_UNUSED(block_bytes);
    GGML_UNUSED(scale_offset);
    GGML_UNUSED(code_offset);
    GGML_UNUSED(code_map);
    if (enabled && enabled[0] == '0' && !indexed_weight) return false;
#else
    if (enabled && enabled[0] == '0') return false;
#endif
    const bool native_q2_type = src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_PQ2_0;
    if ((!native_q2_type && !indexed_weight) || src0->ne[2] <= 1 ||
        src0->ne[3] != 1 || src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        dst->type != GGML_TYPE_F32 || src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        dst->ne[3] != 1 || src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 ||
        src1->ne[0] != src0->ne[0] || src1->ne[1] <= 0 || ids->ne[0] % src1->ne[1] != 0 ||
        src1->ne[2] != ids->ne[1] ||
        dst->ne[0] != src0->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1] ||
        ids->nb[0] != sizeof(int32_t) || dst->nb[0] != sizeof(float)) {
        return reject_layout("shape-or-type");
    }

    const int qk = indexed_weight ? weight_scale_inputs :
            int(ggml_blck_size(src0->type));
    const size_t block_size = ggml_type_size(src0->type);
    if (src0->ne[0] % qk != 0 || src0->nb[0] != block_size) return reject_layout("block-layout");
    const size_t row_bytes = size_t(src0->ne[0] / qk) * block_size;
    if (src0->nb[1] < row_bytes || src0->nb[2] < src0->nb[1] * size_t(src0->ne[1])) return reject_layout("weight-stride");
    if (ids->nb[1] % sizeof(int32_t) != 0 || dst->nb[1] % sizeof(float) != 0 ||
        dst->nb[2] % sizeof(float) != 0) return reject_layout("output-stride");

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
    if (indexed_weight && src0->ne[0] % weight_scale_inputs != 0) {
        GGML_ABORT("indexed-exec CUDA OperationDesc MUL_MAT_ID has unsupported K shape %s K=%lld",
                src0->name, (long long) src0->ne[0]);
    }
#endif
    return true;
}

void ggml_cuda_mul_mat_id_q2lut(
        const ggml_tensor * weights, const void * vx,
        const block_q8_1 * vy, const int32_t * ids, float * dst,
        int ncols, int nrows, int nexperts, int top_k, int nchannels_y, int ntokens,
        size_t row_stride_x, size_t expert_stride_x, int stride_vec_y,
        int ids_stride, size_t stride_slot_dst, size_t stride_token_dst,
        int weight_scale_inputs, bool pq2, bool expert_sharded, int expert_base,
        ggml_cuda_pool & pool, cudaStream_t stream) {
    if (!weights || !vx || !vy || !ids || !dst || ncols <= 0 || nrows <= 0 || nexperts <= 1 ||
        top_k <= 0 || nchannels_y <= 0 || top_k % nchannels_y != 0 || ntokens <= 0 ||
        int64_t(top_k) * ntokens > INT_MAX ||
        int64_t(nchannels_y) * ntokens > INT_MAX ||
        stride_vec_y <= 0 || ids_stride < top_k || row_stride_x == 0 || expert_stride_x == 0 ||
        stride_slot_dst < size_t(nrows) ||
        size_t(top_k) > SIZE_MAX / stride_slot_dst ||
        stride_token_dst < size_t(top_k) * stride_slot_dst) {
        GGML_ABORT("invalid Runtime Q2LUT MUL_MAT_ID geometry");
    }

    if (expert_sharded) {
        if (expert_base < 0 || int64_t(expert_base) + nexperts > int64_t(INT_MAX) + 1 ||
                size_t(ids_stride) > SIZE_MAX / size_t(ntokens)) {
            GGML_ABORT("invalid Runtime MoE expert shard origin/count");
        }
    }

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
    if (ggml_indexed_ternary_tensor_enabled(weights)) {
        const int scale_group = weight_scale_inputs > 0
                ? weight_scale_inputs : (pq2 ? 128 : 64);
        const uint32_t status = ggml_cuda_idxexec_operation_execute_mmid(
                weights, vx, ggml_nbytes(weights), row_stride_x, expert_stride_x,
                vy, ids, dst, ncols, nrows, nexperts, top_k,
                nchannels_y, ntokens, stride_vec_y, ids_stride, stride_slot_dst,
                stride_token_dst, scale_group, ggml_cuda_get_device(),
                expert_sharded, expert_base, stream, nullptr);
        if (status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("OperationDesc CUDA MUL_MAT_ID failed: status=%u K=%d N=%d experts=%d top_k=%d channels=%d tokens=%d group=%d",
                    unsigned(status), ncols, nrows, nexperts, top_k,
                    nchannels_y, ntokens, scale_group);
        }
        return;
    }
#endif


    const int32_t * route_ids = ids;
    ggml_cuda_pool_alloc<int32_t> remapped_ids(pool);
    if (expert_sharded) {
        CUDA_CHECK(cudaMemsetAsync(dst, 0,
                stride_token_dst * size_t(ntokens) * sizeof(float), stream));
        remapped_ids.alloc(size_t(ids_stride) * size_t(ntokens));
        constexpr int remap_threads = 256;
        const int remap_items = top_k * ntokens;
        q2lut_remap_expert_ids_kernel<<<(remap_items + remap_threads - 1) / remap_threads,
                remap_threads, 0, stream>>>(ids, remapped_ids.get(), top_k, ntokens,
                        ids_stride, nexperts, expert_base);
        CUDA_CHECK(cudaGetLastError());
        route_ids = remapped_ids.get();
    }

    constexpr int warps = 4;
    const dim3 grid((nrows + warps - 1) / warps, top_k * ntokens);
    const dim3 block(32 * warps);
    if (pq2) {
        mul_mat_id_q2lut_rowmajor_kernel<true, warps><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, route_ids, dst, ncols, nrows, nexperts, top_k, nchannels_y, ntokens,
            row_stride_x, expert_stride_x, stride_vec_y, ids_stride, stride_slot_dst, stride_token_dst);
    } else {
        mul_mat_id_q2lut_rowmajor_kernel<false, warps><<<grid, block, 0, stream>>>(
            static_cast<const uint8_t *>(vx), vy, route_ids, dst, ncols, nrows, nexperts, top_k, nchannels_y, ntokens,
            row_stride_x, expert_stride_x, stride_vec_y, ids_stride, stride_slot_dst, stride_token_dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Diagnostic-only operation-level reference. It checks the actual CUDA
// MUL_MAT_ID input, weights, ids and output against the scalar Q2_0 x Q8_0
// accumulation contract, without writing activations or model data to disk.
void ggml_cuda_validate_q2lut_mmid(
        const char * tensor_name, const void * vx, const float * src1,
        const block_q8_1 * vy, const int32_t * ids, const float * dst,
        int ncols, int nrows, int nexperts, int top_k, int nchannels_y, int ntokens,
        size_t row_stride_x, size_t expert_stride_x, int stride_vec_y,
        int ids_stride, size_t stride_slot_dst, size_t stride_token_dst,
        size_t stride_channel_src1, size_t stride_token_src1, int weight_scale_inputs,
        bool pq2, bool expert_sharded, int expert_base, cudaStream_t stream) {
    const char * enabled = std::getenv("GGML_CUDA_Q2LUT_MMID_VALIDATE");
    const char * input_hash_enabled = std::getenv("GGML_CUDA_Q2LUT_MMID_INPUT_HASH");
    const bool validate_enabled = enabled && enabled[0] != '\0' && enabled[0] != '0';
    const bool input_hash_requested = input_hash_enabled && input_hash_enabled[0] != '\0' && input_hash_enabled[0] != '0';
    if (!validate_enabled && !input_hash_requested) return;
    bool run_full_validation = validate_enabled;

    const bool indexed_bitplane = false;
    const bool indexed_weight = false;
    const void * indexed_data = vx;

    static std::mutex validate_mutex;
    static std::unordered_set<std::string> validated;
    if (validate_enabled) {
        std::lock_guard<std::mutex> lock(validate_mutex);
        run_full_validation = validated.insert(tensor_name ? tensor_name : "<unnamed>").second;
    }
    if (!run_full_validation && !input_hash_requested) return;
    if (ncols <= 0 || nrows <= 0 || nexperts <= 0 || top_k <= 0 || nchannels_y <= 0 ||
            expert_base < 0 || (!expert_sharded && expert_base != 0) ||
            ntokens <= 0 || ids_stride < top_k || stride_vec_y < (ncols + QK8_1 - 1) / QK8_1 ||
            stride_channel_src1 < size_t(ncols) || stride_token_src1 < stride_channel_src1 * size_t(nchannels_y)) {
        GGML_ABORT("invalid Q2LUT MUL_MAT_ID validation geometry for %s", tensor_name ? tensor_name : "<unnamed>");
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (input_hash_requested) {
        const size_t n_ids = size_t(ntokens) * size_t(top_k);
        const size_t n_x = size_t(ntokens) * size_t(nchannels_y) * size_t(ncols);
        std::vector<int32_t> host_ids(n_ids);
        std::vector<float> host_x(n_x);
        for (int token = 0; token < ntokens; ++token) {
            CUDA_CHECK(cudaMemcpy(host_ids.data() + size_t(token) * size_t(top_k),
                    ids + size_t(token) * size_t(ids_stride),
                    size_t(top_k) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        for (int token = 0; token < ntokens; ++token) {
            for (int channel = 0; channel < nchannels_y; ++channel) {
                CUDA_CHECK(cudaMemcpy(host_x.data() +
                        (size_t(token) * size_t(nchannels_y) + size_t(channel)) * size_t(ncols),
                        src1 + size_t(token) * stride_token_src1 + size_t(channel) * stride_channel_src1,
                        size_t(ncols) * sizeof(float), cudaMemcpyDeviceToHost));
            }
        }
        uint64_t input_hash = UINT64_C(1469598103934665603);
        uint64_t ids_hash = UINT64_C(1469598103934665603);
        const auto hash_bytes = [](uint64_t & hash, const void * data, size_t bytes) {
            const uint8_t * p = static_cast<const uint8_t *>(data);
            for (size_t i = 0; i < bytes; ++i) {
                hash ^= p[i];
                hash *= UINT64_C(1099511628211);
            }
        };
        hash_bytes(input_hash, host_x.data(), host_x.size() * sizeof(float));
        hash_bytes(ids_hash, host_ids.data(), host_ids.size() * sizeof(int32_t));
        std::fprintf(stderr,
                "[runtime-cuda-q2lut-input-hash] tensor=%s K=%d N=%d top_k=%d channels=%d tokens=%d input=%016llx ids=%016llx\n",
                tensor_name ? tensor_name : "<unnamed>", ncols, nrows, top_k, nchannels_y, ntokens,
                (unsigned long long) input_hash, (unsigned long long) ids_hash);
        if (!run_full_validation) return;
    }

    const int qk = indexed_weight && weight_scale_inputs > 0
            ? weight_scale_inputs : (pq2 ? QK_PQ2_0 : QK2_0);
    const size_t block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);
    const int chunks = qk / QK8_1;
    const size_t packed_groups4 = size_t(ncols / 4);
    const size_t packed_code_bytes = size_t(nrows) * packed_groups4;
    const size_t packed_weight_blocks = size_t(ncols / qk);
    const size_t packed_expert_stride = packed_code_bytes +
            packed_weight_blocks * size_t(nrows) * sizeof(ggml_fp16_t);
    if (indexed_weight && (ncols % qk != 0 || nrows % 32 != 0 ||
            expert_stride_x < packed_expert_stride)) {
        GGML_ABORT("invalid indexed-exec pair-v6 packed MUL_MAT_ID validation geometry for %s",
                   tensor_name ? tensor_name : "<unnamed>");
    }
    const size_t n_q8_blocks = size_t(ntokens) * size_t(nchannels_y) * size_t(stride_vec_y);
    const size_t n_ids = size_t(ntokens) * size_t(top_k);
    const size_t n_outputs = size_t(ntokens) * size_t(top_k) * size_t(nrows);
    std::vector<uint8_t> weights((indexed_weight ? packed_expert_stride : expert_stride_x) * size_t(nexperts));
    std::vector<block_q8_1> q8(n_q8_blocks);
    std::vector<int32_t> host_ids(n_ids);
    std::vector<float> host_dst(n_outputs);
    std::vector<float> host_x(size_t(ntokens) * size_t(nchannels_y) * size_t(ncols));

    CUDA_CHECK(cudaMemcpy(weights.data(), indexed_data, weights.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q8.data(), vy, q8.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    uint64_t nonfinite_q8_scales = 0;
    for (const block_q8_1 & block : q8) {
        ggml_fp16_t raw_d;
        std::memcpy(&raw_d, &block.ds, sizeof(raw_d));
        nonfinite_q8_scales += !std::isfinite(ggml_fp16_to_fp32(raw_d));
    }
    uint64_t nonfinite_weight_scales = 0;
    uint64_t first_nonfinite_weight_scale = UINT64_MAX;
    if (indexed_weight) {
        for (size_t expert = 0; expert < size_t(nexperts); ++expert) {
            const uint8_t * expert_scales = weights.data() + expert * packed_expert_stride + packed_code_bytes;
            for (size_t i = 0; i < packed_weight_blocks * size_t(nrows); ++i) {
                ggml_fp16_t raw_scale;
                std::memcpy(&raw_scale, expert_scales + i * sizeof(raw_scale), sizeof(raw_scale));
                if (!std::isfinite(ggml_fp16_to_fp32(raw_scale))) {
                    if (first_nonfinite_weight_scale == UINT64_MAX) {
                        first_nonfinite_weight_scale = expert * packed_weight_blocks * size_t(nrows) + i;
                    }
                    nonfinite_weight_scales++;
                }
            }
        }
    }
    uint64_t q8_hash = UINT64_C(1469598103934665603);
    for (const block_q8_1 & block : q8) {
        const uint8_t * d_bytes = reinterpret_cast<const uint8_t *>(&block.ds);
        for (size_t i = 0; i < sizeof(ggml_fp16_t); ++i) {
            q8_hash ^= d_bytes[i];
            q8_hash *= UINT64_C(1099511628211);
        }
        for (size_t i = 0; i < sizeof(block.qs); ++i) {
            q8_hash ^= uint8_t(block.qs[i]);
            q8_hash *= UINT64_C(1099511628211);
        }
    }
    // ids is a matrix whose token rows may be padded (ids_stride can exceed
    // top_k). Pack each logical row for the scalar reference; copying/indexing
    // it as a dense ntokens*top_k array reads padding as expert IDs and can
    // report false MMID mismatches for multi-token prefill.
    for (int token = 0; token < ntokens; ++token) {
        CUDA_CHECK(cudaMemcpy(host_ids.data() + size_t(token) * size_t(top_k),
                ids + size_t(token) * size_t(ids_stride),
                size_t(top_k) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    uint64_t nonfinite_selected_weight_scales = 0;
    int first_bad_scale_token = -1, first_bad_scale_slot = -1;
    int first_bad_scale_expert = -1, first_bad_scale_row = -1, first_bad_scale_block = -1;
    if (indexed_bitplane) {
        for (int token = 0; token < ntokens; ++token) {
            for (int slot = 0; slot < top_k; ++slot) {
                const int selected_expert = host_ids[size_t(token) * size_t(top_k) + size_t(slot)];
                if (expert_sharded && (selected_expert < expert_base ||
                        selected_expert - expert_base >= nexperts)) continue;
                const size_t local_expert = size_t(expert_sharded ? selected_expert - expert_base : selected_expert);
                const uint8_t * scales = weights.data() + local_expert * packed_expert_stride + packed_code_bytes;
                for (int wb = 0; wb < ncols / qk; ++wb) {
                    for (int row = 0; row < nrows; ++row) {
                        ggml_fp16_t raw_scale;
                        const size_t scale_index = size_t(wb) * size_t(nrows) + size_t(row);
                        std::memcpy(&raw_scale, scales + scale_index * sizeof(raw_scale), sizeof(raw_scale));
                        if (!std::isfinite(ggml_fp16_to_fp32(raw_scale))) {
                            if (first_bad_scale_token < 0) {
                                first_bad_scale_token = token;
                                first_bad_scale_slot = slot;
                                first_bad_scale_expert = selected_expert;
                                first_bad_scale_row = row;
                                first_bad_scale_block = wb;
                            }
                            nonfinite_selected_weight_scales++;
                        }
                    }
                }
            }
        }
    }
    for (int token = 0; token < ntokens; ++token) {
        for (int channel = 0; channel < nchannels_y; ++channel) {
            CUDA_CHECK(cudaMemcpy(host_x.data() +
                    (size_t(token) * size_t(nchannels_y) + size_t(channel)) * size_t(ncols),
                    src1 + size_t(token) * stride_token_src1 + size_t(channel) * stride_channel_src1,
                    size_t(ncols) * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    for (int token = 0; token < ntokens; ++token) {
        for (int slot = 0; slot < top_k; ++slot) {
            CUDA_CHECK(cudaMemcpy(host_dst.data() +
                    (size_t(token) * size_t(top_k) + size_t(slot)) * size_t(nrows),
                    dst + size_t(token) * stride_token_dst + size_t(slot) * stride_slot_dst,
                    size_t(nrows) * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    uint64_t q8_mismatches = 0;
    uint64_t output_mismatches = 0;
    uint64_t owned_slots = 0;
    uint64_t owned_zero_outputs = 0;
    int q8_first_token = -1, q8_first_channel = -1, q8_first_block = -1, q8_first_lane = -2;
    float q8_first_expected = 0.0f, q8_first_actual = 0.0f;
    float max_abs_diff = 0.0f;
    float first_expected_value = 0.0f;
    float first_actual_value = 0.0f;
    int first_global_expert = -1;
    int first_local_expert = -1;
    int first_token = -1, first_slot = -1, first_row = -1;
    std::vector<uint8_t> used_q8_rows(size_t(ntokens) * size_t(nchannels_y), 0);
    for (int token = 0; token < ntokens; ++token) {
        for (int slot = 0; slot < top_k; ++slot) {
            const int global_expert = host_ids[size_t(token) * size_t(top_k) + size_t(slot)];
            if (global_expert < 0 || (!expert_sharded && global_expert >= nexperts)) {
                GGML_ABORT("invalid selected expert %d during Q2LUT validation of %s", global_expert,
                           tensor_name ? tensor_name : "<unnamed>");
            }
            const bool owns_expert = !expert_sharded ||
                    (global_expert >= expert_base && global_expert - expert_base < nexperts);
            if (owns_expert) {
                const int channel = slot % nchannels_y;
                used_q8_rows[size_t(token) * size_t(nchannels_y) + size_t(channel)] = 1;
            }
        }
    }
    for (int token = 0; token < ntokens; ++token) {
        for (int channel = 0; channel < nchannels_y; ++channel) {
            const size_t input_row = size_t(token) * size_t(nchannels_y) + size_t(channel);
            if (!used_q8_rows[input_row]) continue;
            const float * x = host_x.data() + input_row * size_t(ncols);
            const size_t q8_row = input_row * size_t(stride_vec_y);
            for (int ib = 0; ib < stride_vec_y; ++ib) {
                float amax = 0.0f;
                for (int lane = 0; lane < QK8_1; ++lane) {
                    const int col = ib * QK8_1 + lane;
                    if (col < ncols) amax = std::max(amax, std::fabs(x[col]));
                }
                const float d = amax / 127.0f;
                const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
                const ggml_fp16_t expected_d = ggml_fp32_to_fp16(d);
                ggml_fp16_t actual_d;
                std::memcpy(&actual_d, &q8[q8_row + size_t(ib)].ds, sizeof(actual_d));
                if (expected_d != actual_d) {
                    q8_mismatches++;
                    if (q8_first_token < 0) {
                        q8_first_token = token;
                        q8_first_channel = channel;
                        q8_first_block = ib;
                        q8_first_lane = -1;
                        q8_first_expected = ggml_fp16_to_fp32(expected_d);
                        q8_first_actual = ggml_fp16_to_fp32(actual_d);
                    }
                }
                for (int lane = 0; lane < QK8_1; ++lane) {
                    const int col = ib * QK8_1 + lane;
                    const float value = col < ncols ? x[col] : 0.0f;
                    const int expected_q = int(std::nearbyint(value * id));
                    const int actual_q = int(q8[q8_row + size_t(ib)].qs[lane]);
                    if (actual_q != expected_q) {
                        q8_mismatches++;
                        if (q8_first_token < 0) {
                            q8_first_token = token;
                            q8_first_channel = channel;
                            q8_first_block = ib;
                            q8_first_lane = lane;
                            q8_first_expected = float(expected_q);
                            q8_first_actual = float(actual_q);
                        }
                    }
                }
            }
        }

        for (int slot = 0; slot < top_k; ++slot) {
            const int global_expert = host_ids[size_t(token) * size_t(top_k) + size_t(slot)];
            const bool owns_expert = !expert_sharded ||
                    (global_expert >= expert_base && global_expert - expert_base < nexperts);
            const int expert = owns_expert ? global_expert - expert_base : -1;
            if (owns_expert) owned_slots++;
            const int channel = slot % nchannels_y;
            const size_t input_row = size_t(token) * size_t(nchannels_y) + size_t(channel);
            const size_t q8_row = input_row * size_t(stride_vec_y);
            for (int row = 0; row < nrows; ++row) {
                float expected = 0.0f;
                if (!owns_expert) {
                    // This expert belongs to another backend. Its partial
                    // output slot must remain exactly zero until AllReduce.
                } else if (indexed_weight) {
                    const uint8_t * expert_codes = weights.data() + size_t(expert) * packed_expert_stride;
                    const uint8_t * expert_scales = expert_codes + packed_code_bytes;
                    const size_t tile = size_t(row / 32);
                    const size_t lane = size_t(row % 32);
                    // `qk` is the scale boundary passed by the storage adapter,
                    // independent of the source type or physical code layout.
                    const int weight_blocks = ncols / qk;
                    float acc = 0.0f;
                    for (int wb = 0; wb < weight_blocks; ++wb) {
                        float partial = 0.0f;
                        for (int b = 0; b < chunks; ++b) {
                            const int qb = wb * chunks + b;
                            int sum32 = 0;
                            const block_q8_1 & yb = q8[q8_row + size_t(qb)];
                            if (indexed_bitplane) {
                                const size_t bitplane_offset =
                                        (tile * size_t(ncols / 32) + size_t(qb)) * 256u + lane * 8u;
                                uint32_t positive, negative;
                                std::memcpy(&positive, expert_codes + bitplane_offset, sizeof(positive));
                                std::memcpy(&negative, expert_codes + bitplane_offset + sizeof(positive), sizeof(negative));
                                for (int k = 0; k < 32; ++k) {
                                    const int weight = int((positive >> k) & 1u) - int((negative >> k) & 1u);
                                    sum32 += weight * int(yb.qs[k]);
                                }
                            } else {
                                for (int g = 0; g < 8; ++g) {
                                    const int group = qb * 8 + g;
                                    const uint8_t selectors = expert_codes[
                                        (tile * packed_groups4 + size_t(group)) * 32 + lane];
                                    const int first = int(selectors & 0x0f);
                                    const int second = int(selectors >> 4);
                                    if (first >= 9 || second >= 9) {
                                        q8_mismatches++;
                                        continue;
                                    }
                                    // Selector groups are global to K, but the
                                    // corresponding 32-value Q8 record is local.
                                    const int xoff = g * 4;
                                    const int q0 = first % 3;
                                    const int q1 = first / 3;
                                    const int q2 = second % 3;
                                    const int q3 = second / 3;
                                    sum32 += (q0 - 1) * int(yb.qs[xoff + 0]) +
                                             (q1 - 1) * int(yb.qs[xoff + 1]) +
                                             (q2 - 1) * int(yb.qs[xoff + 2]) +
                                             (q3 - 1) * int(yb.qs[xoff + 3]);
                                }
                            }
                            ggml_fp16_t raw_d;
                            std::memcpy(&raw_d, &q8[q8_row + size_t(qb)].ds, sizeof(raw_d));
                            partial = std::fma(float(sum32), ggml_fp16_to_fp32(raw_d), partial);
                        }
                        ggml_fp16_t raw_dw;
                        std::memcpy(&raw_dw, expert_scales +
                            (size_t(wb) * size_t(nrows) + size_t(row)) * sizeof(raw_dw), sizeof(raw_dw));
                        acc = std::fma(partial, ggml_fp16_to_fp32(raw_dw), acc);
                    }
                    expected = acc;
                } else {
                    const uint8_t * row_data = weights.data() + size_t(expert) * expert_stride_x + size_t(row) * row_stride_x;
                    for (int ib = 0; ib < ncols / qk; ++ib) {
                        const uint8_t * block = row_data + size_t(ib) * block_size;
                        ggml_fp16_t raw_dw;
                        std::memcpy(&raw_dw, block, sizeof(raw_dw));
                        const float dw = ggml_fp16_to_fp32(raw_dw);
                        float block_sum = 0.0f;
                        for (int chunk = 0; chunk < chunks; ++chunk) {
                            const block_q8_1 & yb = q8[q8_row + size_t(ib * chunks + chunk)];
                            const uint8_t * q = block + sizeof(ggml_fp16_t) + size_t(chunk) * (QK8_1 / 4);
                            int isum = 0;
                            for (int byte_index = 0; byte_index < QK8_1 / 4; ++byte_index) {
                                const uint8_t packed = q[byte_index];
                                for (int sub = 0; sub < 4; ++sub) {
                                    const int code = (packed >> (2 * sub)) & 3;
                                    const int8_t activation = yb.qs[byte_index * 4 + sub];
                                    isum += (code - 1) * int(activation);
                                }
                            }
                            ggml_fp16_t raw_d;
                            std::memcpy(&raw_d, &yb.ds, sizeof(raw_d));
                            block_sum = std::fma(ggml_fp16_to_fp32(raw_d), float(isum), block_sum);
                        }
                        expected = std::fma(block_sum, dw, expected);
                    }
                }
                // host_dst is packed token/slot/row storage, populated one
                // contiguous row at a time above. Device strides only apply
                // to dst and must not be used to index this host vector.
                const size_t out_index = (size_t(token) * size_t(top_k) + size_t(slot)) *
                        size_t(nrows) + size_t(row);
                const float actual = host_dst[out_index];
                if (owns_expert && actual == 0.0f) owned_zero_outputs++;
                uint32_t expected_bits = 0, actual_bits = 0;
                std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
                std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
                if (expected_bits != actual_bits) {
                    output_mismatches++;
                    max_abs_diff = std::max(max_abs_diff, std::fabs(actual - expected));
                    if (first_token < 0) {
                        first_token = token;
                        first_slot = slot;
                        first_row = row;
                        first_expected_value = expected;
                        first_actual_value = actual;
                        first_global_expert = global_expert;
                        first_local_expert = expert;
                    }
                }
            }
        }
    }
    uint64_t input_hash = UINT64_C(1469598103934665603);
    uint64_t ids_hash = UINT64_C(1469598103934665603);
    const auto hash_bytes = [](uint64_t & hash, const void * data, size_t bytes) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < bytes; ++i) {
            hash ^= p[i];
            hash *= UINT64_C(1099511628211);
        }
    };
    hash_bytes(input_hash, host_x.data(), host_x.size() * sizeof(float));
    hash_bytes(ids_hash, host_ids.data(), host_ids.size() * sizeof(int32_t));
    std::fprintf(stderr,
        "[runtime-cuda-q2lut-validate] tensor=%s K=%d N=%d experts=%d expert_base=%d expert_split=%d top_k=%d tokens=%d input=%016llx ids=%016llx q8_hash=%016llx q8_mismatch=%llu q8_nonfinite_scale=%llu weight_nonfinite_scale=%llu weight_nonfinite_first=%llu routed_weight_nonfinite=%llu routed_weight_first=%d,%d,%d,%d,%d q8_first=%d,%d,%d,%d:%.9g/%.9g output_bit_mismatch=%llu max_abs=%.9g first=%d,%d,%d expert=%d local_expert=%d expected=%.9g actual=%.9g owned_slots=%llu owned_zero=%llu\n",
        tensor_name ? tensor_name : "<unnamed>", ncols, nrows, nexperts, expert_base, int(expert_sharded), top_k, ntokens,
        (unsigned long long) input_hash, (unsigned long long) ids_hash,
        (unsigned long long) q8_hash,
        (unsigned long long) q8_mismatches,
        (unsigned long long) nonfinite_q8_scales,
        (unsigned long long) nonfinite_weight_scales,
        (unsigned long long) first_nonfinite_weight_scale,
        (unsigned long long) nonfinite_selected_weight_scales,
        first_bad_scale_token, first_bad_scale_slot, first_bad_scale_expert,
        first_bad_scale_row, first_bad_scale_block,
        q8_first_token, q8_first_channel, q8_first_block, q8_first_lane,
        q8_first_expected, q8_first_actual, (unsigned long long) output_mismatches,
        max_abs_diff, first_token, first_slot, first_row, first_global_expert, first_local_expert,
        first_expected_value, first_actual_value,
        (unsigned long long) owned_slots, (unsigned long long) owned_zero_outputs);
}

// Split the independent 128-weight blocks across CTAs, then restore the
// original per-row accumulation order in a small reducer.  Each partial uses
// the same Q8 chunk order and arithmetic as the serial kernel; the reducer
// adds block contributions in ascending input-block order.
template <bool pq2, int warps_per_block>
__global__ void mul_mat_vec_q2lut_kparallel_kernel(
        const uint8_t * __restrict__ vx, const block_q8_1 * __restrict__ vy,
        float * __restrict__ partials, int ncols, int nrows, int nvec,
        int stride_vec_y) {
    constexpr int qk = pq2 ? QK_PQ2_0 : QK2_0;
    constexpr int chunks = qk / QK8_1;
    constexpr int block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_base = (blockIdx.x * warps_per_block + warp) * 32;
    const int vec = blockIdx.y;
    const int ib = blockIdx.z;
    if (row_base >= nrows || vec >= nvec) return;

    const int nb = ncols / qk;
    const size_t row_stride = size_t(nb) * block_size;
    const uint8_t * block = vx + size_t(row_base + lane) * row_stride + size_t(ib) * block_size;
    const block_q8_1 * y = vy + size_t(vec) * stride_vec_y + size_t(ib) * chunks;
    float block_sum = 0.0f;
#pragma unroll
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const block_q8_1 & yb = y[chunk];
        const uint8_t * qchunk = block + 2 + chunk * 8;
        const uint32_t qword0 = q2lut_load_u32(qchunk + 0);
        const uint32_t qword1 = q2lut_load_u32(qchunk + 4);
        int acc = 0;
#pragma unroll
        for (int pair = 0; pair < 16; ++pair) {
            const int lut = q2lut_lane(lane, yb.qs[2 * pair], yb.qs[2 * pair + 1]);
            const uint32_t packed = pair < 8 ? qword0 : qword1;
            const int code = (packed >> (4 * (pair & 7))) & 0xf;
            acc += q2lut_shfl(lut, code);
        }
        block_sum += float(acc) * __low2float(yb.ds);
    }
    partials[(size_t(vec) * size_t(nb) + size_t(ib)) * size_t(nrows) +
             size_t(row_base + lane)] = block_sum;
}

template <bool pq2>
__global__ void mul_mat_vec_q2lut_kparallel_reduce_kernel(
        const uint8_t * __restrict__ vx, const float * __restrict__ partials,
        float * __restrict__ dst, int nrows, int nvec, int nb,
        int stride_vec_dst) {
    constexpr int block_size = pq2 ? sizeof(block_pq2_0) : sizeof(block_q2_0);
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(nrows) * size_t(nvec);
    if (i >= total) return;
    const int row = int(i % size_t(nrows));
    const int vec = int(i / size_t(nrows));
    float out = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float block_sum = partials[(size_t(vec) * size_t(nb) + size_t(ib)) * size_t(nrows) + size_t(row)];
        const uint8_t * block = vx + (size_t(row) * size_t(nb) + size_t(ib)) * block_size;
        const float dw = __half2float(*reinterpret_cast<const half *>(block));
        // Match the serial kernel's contracted multiply-add and its original
        // ascending weight-block accumulation order.
        out = __fmaf_rn(block_sum, dw, out);
    }
    dst[size_t(vec) * stride_vec_dst + size_t(row)] = out;
}

template <bool pq2>
static void q2lut_launch_kparallel(const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int warps, float * partials, cudaStream_t stream) {
    constexpr int qk = pq2 ? QK_PQ2_0 : QK2_0;
    const int nb = ncols / qk;
    const int rows_per_cta = 32 * warps;
    const dim3 grid((nrows + rows_per_cta - 1) / rows_per_cta, nvec, nb);
    const dim3 threads(32 * warps);
    switch (warps) {
        case 2:
            mul_mat_vec_q2lut_kparallel_kernel<pq2, 2><<<grid, 64, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, partials, ncols, nrows, nvec, stride_vec_y);
            break;
        case 8:
            mul_mat_vec_q2lut_kparallel_kernel<pq2, 8><<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, partials, ncols, nrows, nvec, stride_vec_y);
            break;
        default:
            mul_mat_vec_q2lut_kparallel_kernel<pq2, 4><<<grid, threads, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, partials, ncols, nrows, nvec, stride_vec_y);
            break;
    }
    constexpr int reduce_threads = 256;
    const size_t outputs = size_t(nrows) * size_t(nvec);
    if (pq2) {
        mul_mat_vec_q2lut_kparallel_reduce_kernel<true><<<(outputs + reduce_threads - 1) / reduce_threads,
                reduce_threads, 0, stream>>>(static_cast<const uint8_t *>(vx), partials, dst,
                    nrows, nvec, nb, stride_vec_dst);
    } else {
        mul_mat_vec_q2lut_kparallel_reduce_kernel<false><<<(outputs + reduce_threads - 1) / reduce_threads,
                reduce_threads, 0, stream>>>(static_cast<const uint8_t *>(vx), partials, dst,
                    nrows, nvec, nb, stride_vec_dst);
    }
}

template <bool pq2, bool batched>
static void q2lut_launch_warps(const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int warps, cudaStream_t stream) {
    switch (warps) {
        case 2:
            mul_mat_vec_q2lut_kernel<pq2, 2, batched><<<
                dim3(batched ? (nrows + 31)/32 : (nrows + 63)/64,
                     batched ? (nvec + 1)/2 : nvec), 64, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst);
            break;
        case 8:
            mul_mat_vec_q2lut_kernel<pq2, 8, batched><<<
                dim3(batched ? (nrows + 31)/32 : (nrows + 255)/256,
                     batched ? (nvec + 7)/8 : nvec), 256, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst);
            break;
        default:
            mul_mat_vec_q2lut_kernel<pq2, 4, batched><<<
                dim3(batched ? (nrows + 31)/32 : (nrows + 127)/128,
                     batched ? (nvec + 3)/4 : nvec), 128, 0, stream>>>(
                static_cast<const uint8_t *>(vx), vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst);
            break;
    }
}

struct q2lut_cache_entry {
    int device = -1;
    int ncols = 0;
    int nrows = 0;
    int pq2 = 0;
    int batched = 0;
    int warps = 0;
};

static std::array<q2lut_cache_entry, 16> q2lut_cache{};

static int q2lut_find_cached(int device, int ncols, int nrows, bool pq2, bool batched) {
    for (const auto & entry : q2lut_cache) {
        if (entry.device == device && entry.ncols == ncols && entry.nrows == nrows && entry.pq2 == int(pq2) &&
                entry.batched == int(batched)) {
            return entry.warps;
        }
    }
    return 0;
}

static void q2lut_store_cached(int device, int ncols, int nrows, bool pq2, bool batched, int warps) {
    for (auto & entry : q2lut_cache) {
        if (entry.device < 0 || (entry.device == device && entry.ncols == ncols && entry.nrows == nrows &&
                entry.pq2 == int(pq2) && entry.batched == int(batched))) {
            entry = { device, ncols, nrows, int(pq2), int(batched), warps };
            return;
        }
    }
    q2lut_cache[0] = { device, ncols, nrows, int(pq2), int(batched), warps };
}

template <bool pq2>
static void q2lut_launch(const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int warps, cudaStream_t stream) {
    if (nvec >= 4) {
        q2lut_launch_warps<pq2, true>(vx, vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst, warps, stream);
    } else {
        q2lut_launch_warps<pq2, false>(vx, vy, dst, ncols, nrows, nvec,
            stride_vec_y, stride_vec_dst, warps, stream);
    }
}

template <bool pq2>
static int q2lut_autotune(const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));

    const bool batched = nvec >= 4;
    const int cached = q2lut_find_cached(device, ncols, nrows, pq2, batched);
    if (cached != 0) {
        return cached;
    }

    const char * forced = std::getenv("GGML_CUDA_Q2LUT_WARPS");
    if (forced) {
        const int warps = std::atoi(forced);
        if (warps == 2 || warps == 4 || warps == 8) {
            q2lut_store_cached(device, ncols, nrows, pq2, batched, warps);
            return warps;
        }
    }

    const char * disable = std::getenv("GGML_CUDA_Q2LUT_AUTOTUNE");
    if (disable && disable[0] == '0') {
        q2lut_store_cached(device, ncols, nrows, pq2, batched, 4);
        return 4;
    }

    // Benchmark a small real slice of the current model.  This measures the
    // same memory layout and activation path without delaying startup with a
    // full-model sweep.
    // 256 rows is too small for decode: it overweights launch overhead and
    // can select a wider block that loses on the full output matrix.
    const int tune_rows = std::min(nrows, 1024);
    const int tune_vecs = batched ? std::min(nvec, 8) : nvec;
    const int candidates[] = { 2, 4, 8 };
    float best_ms = 1e30f;
    int best = 4;

    for (const int warps : candidates) {
        cudaEvent_t begin = nullptr;
        cudaEvent_t end = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&begin, cudaEventDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&end, cudaEventDefault));
        q2lut_launch<pq2>(vx, vy, dst, ncols, tune_rows, tune_vecs,
            stride_vec_y, stride_vec_dst, warps, stream);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(begin, stream));
        q2lut_launch<pq2>(vx, vy, dst, ncols, tune_rows, tune_vecs,
            stride_vec_y, stride_vec_dst, warps, stream);
        CUDA_CHECK(cudaEventRecord(end, stream));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
        CUDA_CHECK(cudaEventDestroy(begin));
        CUDA_CHECK(cudaEventDestroy(end));
        if (ms > 0.0f && ms < best_ms) {
            best_ms = ms;
            best = warps;
        }
    }

    q2lut_store_cached(device, ncols, nrows, pq2, batched, best);
    GGML_LOG_INFO("q2lut: autotune type=%s mode=%s ncols=%d warps=%d (%.3f ms)\n",
        pq2 ? "PQ2_0" : "Q2_0", batched ? "batch" : "decode", ncols, best, best_ms);
    return best;
}

void ggml_cuda_mul_mat_vec_q2lut(
        const ggml_tensor * weights, const void * vx,
        const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        bool pq2, int weight_scale_inputs,
        ggml_cuda_pool & pool, cudaStream_t stream) {
#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
    if (weights && ggml_indexed_ternary_tensor_enabled(weights)) {
        const int scale_group = weight_scale_inputs > 0
                ? weight_scale_inputs : (pq2 ? 128 : 64);
        int device = -1;
        CUDA_CHECK(cudaGetDevice(&device));
        const size_t row_stride = size_t(weights->nb[1]);
        const size_t block_items = size_t(ggml_blck_size(weights->type));
        const size_t block_bytes = ggml_type_size(weights->type);
        if (block_items == 0) GGML_ABORT("invalid indexed-exec CUDA weight block shape");
        const size_t row_bytes = size_t(ncols) / block_items * block_bytes;
        if (nrows <= 0 || row_bytes == 0 ||
                row_stride < row_bytes ||
                size_t(nrows - 1) > (SIZE_MAX - row_bytes) / row_stride) {
            GGML_ABORT("invalid indexed-exec CUDA dense weight view");
        }
        const size_t source_bytes = size_t(nrows - 1) * row_stride + row_bytes;
        const uint32_t status = ggml_cuda_idxexec_operation_execute_dense(
                weights, vx, source_bytes, row_stride, vy, dst, ncols, nrows, nvec, stride_vec_y,
                stride_vec_dst, scale_group, device, stream);
        if (status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("OperationDesc CUDA MUL_MAT failed: status=%u K=%d N=%d batch=%d group=%d",
                    unsigned(status), ncols, nrows, nvec, scale_group);
        }
        static std::once_flag logged_operation_v2;
        std::call_once(logged_operation_v2, [=]() {
            GGML_LOG_INFO("indexed-exec CUDA OperationDesc active K=%d N=%d batch=%d group=%d\n",
                ncols, nrows, nvec, scale_group);
        });
        return;
    }
#endif
    const int warps = pq2 ?
        q2lut_autotune<true>(vx, vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst, stream) :
        q2lut_autotune<false>(vx, vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst, stream);
    const bool profile = q2lut_profile_enabled();
    cudaEvent_t profile_start = nullptr;
    cudaEvent_t profile_stop = nullptr;
    if (profile) {
        CUDA_CHECK(cudaEventCreate(&profile_start));
        CUDA_CHECK(cudaEventCreate(&profile_stop));
        CUDA_CHECK(cudaEventRecord(profile_start, stream));
    }
    const char * rowmajor_env = std::getenv("GGML_CUDA_Q2LUT_ROW_MAJOR");
    const bool rowmajor = rowmajor_env && rowmajor_env[0] != '0';
    const char * kparallel_env = std::getenv("GGML_CUDA_Q2LUT_KPARALLEL");
    const bool kparallel_enabled = kparallel_env && kparallel_env[0] != '0';
    const char * kparallel_min_env = std::getenv("GGML_CUDA_Q2LUT_KPARALLEL_MIN_NCOLS");
    const int kparallel_min_ncols = kparallel_min_env ? std::atoi(kparallel_min_env) : 0;
    const bool kparallel = kparallel_enabled && ncols >= kparallel_min_ncols;
    const int qk = pq2 ? QK_PQ2_0 : QK2_0;
    if (rowmajor && ncols % qk == 0) {
        static bool logged_rowmajor = false;
        if (!logged_rowmajor) {
            std::fprintf(stderr, "q2lut: row-major K-lanes enabled (coalesced input-row loads)\n");
            logged_rowmajor = true;
        }
        if (pq2) {
            q2lut_launch_rowmajor<true>(vx, vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst, warps, stream);
        } else {
            q2lut_launch_rowmajor<false>(vx, vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst, warps, stream);
        }
    } else if (kparallel && nvec == 1 && ncols % qk == 0 && nrows % 32 == 0) {
        static bool logged = false;
        if (!logged) {
            std::fprintf(stderr, "q2lut: K-parallel enabled (weight blocks split across CTAs), min_ncols=%d\n",
                kparallel_min_ncols);
            logged = true;
        }
        const size_t nb = size_t(ncols / qk);
        ggml_cuda_pool_alloc<float> partials(pool, size_t(nrows) * nb * size_t(nvec));
        if (pq2) {
            q2lut_launch_kparallel<true>(vx, vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst, warps, partials.get(), stream);
        } else {
            q2lut_launch_kparallel<false>(vx, vy, dst, ncols, nrows, nvec,
                stride_vec_y, stride_vec_dst, warps, partials.get(), stream);
        }
    } else {
        if (pq2) {
            q2lut_launch<true>(vx, vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst, warps, stream);
        } else {
            q2lut_launch<false>(vx, vy, dst, ncols, nrows, nvec, stride_vec_y, stride_vec_dst, warps, stream);
        }
    }
    if (profile) {
        CUDA_CHECK(cudaEventRecord(profile_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(profile_stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, profile_start, profile_stop));
        auto & total = q2lut_profile_totals[std::make_tuple(ncols, nrows, nvec, int(pq2))];
        total.calls++;
        total.total_ms += elapsed_ms;
        CUDA_CHECK(cudaEventDestroy(profile_start));
        CUDA_CHECK(cudaEventDestroy(profile_stop));
    }
}
