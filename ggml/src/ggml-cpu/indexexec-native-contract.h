#pragma once

// Source-format activation and FP32 accumulation contracts for the native
// Mask32 consumer. The packed weight bytes remain the ordinary Mask32 layout.
#include "indexexec-native-core.h"

namespace ixsource {

inline float mul_separate(float a, float b) {
    volatile float result = a * b;
    return result;
}

inline float add_separate(float a, float b) {
    volatile float result = a + b;
    return result;
}

inline float hsum8(const float v[8]) {
    const float r0 = add_separate(v[4], v[0]);
    const float r1 = add_separate(v[5], v[1]);
    const float r2 = add_separate(v[6], v[2]);
    const float r3 = add_separate(v[7], v[3]);
    return add_separate(add_separate(r0, r2), add_separate(r1, r3));
}

inline int dot_q8k_group(
        const uint8_t * weights, const uint8_t * lut, size_t lut_stride,
        const uint8_t * flags, size_t q_begin, size_t q_end,
        size_t out) {
    int sum = 0;
    for (size_t q = q_begin; q < q_end; ++q) {
        const size_t block = q / 64;
        const size_t q_in_block = q % 64;
        const uint8_t flag = flags[block];
        const size_t entry = flag == 2 ? 16 : flag == 4 ? 64 : 32;
        const uint8_t * table = lut + block * lut_stride + q_in_block * entry;
        const uint8_t code = weights[q * 32 + out];
        sum += ixnative::table_dot(ixnative::Format::mask, code, table, flag);
    }
    return sum;
}

inline int dot_q8_0_group(
        const uint8_t * weights, const uint8_t * lut, size_t lut_stride,
        const uint8_t * flags, size_t k, size_t act_group, size_t out) {
    const size_t block256 = act_group / 8;
    const size_t group32  = act_group % 8;
    const uint8_t flag = flags[act_group];
    const size_t entry = flag == 2 ? 16 : flag == 4 ? 64 : 32;
    const size_t group_stride = 8 * 64;
    const uint8_t * table_base = lut + block256 * lut_stride + group32 * group_stride;
    int sum = 0;
    const size_t q0 = act_group * 8;
    const size_t q1 = std::min(q0 + 8, (k + 3) / 4);
    for (size_t q = q0; q < q1; ++q) {
        const size_t local_q = q - q0;
        const uint8_t code = weights[q * 32 + out];
        sum += ixnative::table_dot(ixnative::Format::mask, code,
                table_base + local_q * entry, flag);
    }
    return sum;
}

inline void tq12_q8k(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, const uint8_t * flags, float * out,
        size_t k, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float lanes[8] = {};
        for (size_t b = 0; b < (k + 255) / 256; ++b) {
            int code_sums[8] = {};
            int base_sums[8] = {};
            const size_t q0 = b * 64;
            const size_t q1 = std::min(q0 + 64, (k + 3) / 4);
            for (size_t q = q0; q < q1; ++q) {
                const size_t q_in_block = q - q0;
                const uint8_t flag = flags[b];
                const size_t entry = flag == 2 ? 16 : flag == 4 ? 64 : 32;
                const uint8_t * table = lut + b * lut_stride + q_in_block * entry;
                const uint8_t code = weights[q * 32 + n];
                // The stock AVX2 kernel accumulates the unsigned 0/1/2 codes
                // into lanes selected by q % 8, then subtracts Q8_K::bsums
                // in lanes selected by q / 8. Combining (code - 1) before
                // lane accumulation is integer-equivalent but changes FP32
                // rounding after each lane is scaled.
                const int signed_dot = ixnative::table_dot(ixnative::Format::mask, code, table, flag);
                const int quartet_sum = ixnative::table_dot(ixnative::Format::mask, 0x0f, table, flag);
                code_sums[q_in_block & 7] += signed_dot + quartet_sum;
                base_sums[q_in_block >> 3] += quartet_sum;
            }
            const float scale = act_scales[b] * ixnative::half(weight_scales[b * 32 + n]);
            for (size_t lane = 0; lane < 8; ++lane) {
                // Keep the expression shape used by the stock vector kernel:
                // the backend compiler's FP-contraction setting decides
                // whether this is separate MUL+ADD or FMA.
                lanes[lane] = float(code_sums[lane] - base_sums[lane]) * scale + lanes[lane];
            }
        }
        out[n] = hsum8(lanes);
    }
}

inline unsigned pq2_lane(unsigned k_in_32) {
    return 2 * (k_in_32 & 3) + (k_in_32 >> 4);
}

inline void add_q8k_quartet_to_pq2_lanes(
        const uint8_t * weights, const uint8_t * lut, size_t lut_stride,
        const uint8_t * flags, size_t q, size_t out, int sums[8]) {
    const size_t b = q / 64;
    const size_t q_in_block = q % 64;
    const uint8_t flag = flags[b];
    const size_t entry = flag == 2 ? 16 : flag == 4 ? 64 : 32;
    const uint8_t * table = lut + b * lut_stride + q_in_block * entry;
    const uint8_t code = weights[q * 32 + out];
    for (size_t j = 0; j < 4; ++j) {
        const int weight = int((code >> j) & 1) - int((code >> (j + 4)) & 1);
        const int activation = ixnative::table_dot(ixnative::Format::mask,
                uint8_t(1u << j), table, flag);
        sums[pq2_lane(unsigned((q % 8) * 4 + j))] += weight * activation;
    }
}

inline void add_q8_0_quartet_to_pq2_lanes(
        const uint8_t * weights, const uint8_t * lut, size_t lut_stride,
        const uint8_t * flags, size_t act_group, size_t q_local,
        size_t out, int sums[8]) {
    const size_t block256 = act_group / 8;
    const size_t group32  = act_group % 8;
    const uint8_t flag = flags[act_group];
    const size_t entry = flag == 2 ? 16 : flag == 4 ? 64 : 32;
    const uint8_t * table = lut + block256 * lut_stride + group32 * (8 * 64) + q_local * entry;
    const size_t q = act_group * 8 + q_local;
    const uint8_t code = weights[q * 32 + out];
    for (size_t j = 0; j < 4; ++j) {
        const int weight = int((code >> j) & 1) - int((code >> (j + 4)) & 1);
        const int activation = ixnative::table_dot(ixnative::Format::mask,
                uint8_t(1u << j), table, flag);
        sums[pq2_lane(unsigned(q_local * 4 + j))] += weight * activation;
    }
}

inline void pq2_q8k(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, const uint8_t * flags, float * out,
        size_t k, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float lanes[8] = {};
        for (size_t wg = 0; wg < k / 128; ++wg) {
            int sums[8] = {};
            const size_t q0 = wg * 32;
            for (size_t q = q0; q < q0 + 32; ++q)
                add_q8k_quartet_to_pq2_lanes(weights,lut,lut_stride,flags,q,n,sums);
            const float scale = ixnative::half(weight_scales[wg * 32 + n]) * act_scales[(wg * 128) / 256];
            for (size_t lane = 0; lane < 8; ++lane) lanes[lane] = std::fma(float(sums[lane]), scale, lanes[lane]);
        }
        out[n] = hsum8(lanes);
    }
}

inline void pq2_q8_0(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, const uint8_t * flags, float * out,
        size_t k, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float lanes[8] = {};
        for (size_t wg = 0; wg < k / 128; ++wg) {
            float block_lanes[8] = {};
            for (size_t g = 0; g < 4; ++g) {
                const size_t ag = wg * 4 + g;
                int sums[8] = {};
                for (size_t qlocal = 0; qlocal < 8; ++qlocal)
                    add_q8_0_quartet_to_pq2_lanes(weights,lut,lut_stride,flags,ag,qlocal,n,sums);
                for (size_t lane = 0; lane < 8; ++lane)
                    block_lanes[lane] = std::fma(act_scales[ag],float(sums[lane]),block_lanes[lane]);
            }
            const float ws = ixnative::half(weight_scales[wg * 32 + n]);
            for (size_t lane = 0; lane < 8; ++lane)
                lanes[lane] = std::fma(ws,block_lanes[lane],lanes[lane]);
        }
        out[n] = hsum8(lanes);
    }
}

inline void q8_0_grouped(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, const uint8_t * flags, float * out,
        size_t k, size_t weight_group, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float result = 0.0f;
        for (size_t wg = 0; wg < k; wg += weight_group) {
            float subtotal = 0.0f;
            const size_t end = std::min(wg + weight_group, k);
            for (size_t begin = wg; begin < end; begin += 32) {
                const size_t ag = begin / 32;
                const int dot = dot_q8_0_group(weights, lut, lut_stride, flags, k, ag, n);
                subtotal = add_separate(subtotal,
                        mul_separate(act_scales[ag], float(dot)));
            }
            const float ws = ixnative::half(weight_scales[(wg / weight_group) * 32 + n]);
            result = add_separate(result, mul_separate(ws, subtotal));
        }
        out[n] = result;
    }
}

inline void q8_0_fma_grouped(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, const uint8_t * flags, float * out,
        size_t k, size_t weight_group, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float result = 0.0f;
        const size_t groups = (k + weight_group - 1) / weight_group;
        for (size_t wg = 0; wg < groups; ++wg) {
            float partial = 0.0f;
            const size_t begin = wg * weight_group;
            const size_t end = std::min(begin + weight_group, k);
            for (size_t ag = begin / 32; ag < (end + 31) / 32; ++ag) {
                const int dot = dot_q8_0_group(weights, lut, lut_stride, flags, k, ag, n);
                partial = std::fma(float(dot), act_scales[ag], partial);
            }
            result = std::fma(partial,
                    ixnative::half(weight_scales[wg * 32 + n]), result);
        }
        out[n] = result;
    }
}

inline void token_q8(
        const uint8_t * weights, const uint8_t * lut, const float * act_scales,
        const uint16_t * weight_scales, float tensor_scale, const uint8_t * flags,
        float * out, size_t k, size_t weight_group, size_t lut_stride) {
    for (size_t n = 0; n < 32; ++n) {
        float result = 0.0f;
        const size_t groups = weight_group ? (k + weight_group - 1) / weight_group : 1;
        for (size_t wg = 0; wg < groups; ++wg) {
            const size_t begin = weight_group ? wg * weight_group : 0;
            const size_t end = weight_group ? std::min(begin + weight_group, k) : k;
            float subtotal = 0.0f;
            for (size_t ag = begin / 32; ag < (end + 31) / 32; ++ag) {
                const size_t q0 = ag * 8;
                const int dot = dot_q8k_group(weights, lut, lut_stride, flags,
                        q0, std::min(q0 + 8, (k + 3) / 4), n);
                // I2_S/I2_V_4's dense_f32_token_q8 contract applies the
                // token scale after each exact 32-item integer chunk.
                subtotal = std::fma(float(dot), act_scales[0], subtotal);
            }
            const float ws = weight_group ? ixnative::half(weight_scales[wg * 32 + n]) : tensor_scale;
            result = std::fma(subtotal, ws, result);
        }
        out[n] = result;
    }
}

} // namespace ixsource
