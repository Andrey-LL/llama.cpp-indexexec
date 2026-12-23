#include "ggml-common.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "repack.h"
#include "simd-mappings.h"

#include <tmmintrin.h>

#include <cstdint>

extern "C" void ggml_gemv_q1_0_lut16_q8_0_ssse3(
        int                        n,
        float * GGML_RESTRICT      s,
        size_t                     bs,
        const void * GGML_RESTRICT vx,
        const void * GGML_RESTRICT vy,
        int                        nr,
        int                        nc) {
    GGML_ASSERT(n % QK1_0 == 0);
    GGML_ASSERT(nc % 16 == 0);
    GGML_ASSERT(nr == 1);
    GGML_UNUSED(bs);

    const int nblocks = n / QK1_0;
    const block_q1_0x16 * weights = (const block_q1_0x16 *) vx;
    const block_q1_lut16_q8_block * input_lut = (const block_q1_lut16_q8_block *) vy;
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);

    for (int col = 0; col < nc; col += 16) {
        const block_q1_0x16 * w = weights + (col / 16) * nblocks;
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps();
        __m128 acc3 = _mm_setzero_ps();

        for (int ib = 0; ib < nblocks; ++ib) {
            float dweight[16];
            for (int r = 0; r < 16; ++r) {
                dweight[r] = GGML_CPU_FP16_TO_FP32(w[ib].d[r]);
            }
            const __m128 dw0 = _mm_loadu_ps(dweight + 0);
            const __m128 dw1 = _mm_loadu_ps(dweight + 4);
            const __m128 dw2 = _mm_loadu_ps(dweight + 8);
            const __m128 dw3 = _mm_loadu_ps(dweight + 12);

            for (int kb = 0; kb < QK1_0 / QK8_0; ++kb) {
                const block_q1_lut16_q8_block * lut =
                    input_lut + ib * (QK1_0 / QK8_0) + kb;
                __m128i isum0 = _mm_setzero_si128();
                __m128i isum1 = _mm_setzero_si128();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < QK8_0 / 4; ++g) {
                    const uint8_t * packed_ptr =
                        w[ib].qs + (kb * (QK8_0 / 4) + g) * 8;
                    const __m128i packed =
                        _mm_loadl_epi64((const __m128i *) packed_ptr);
                    const __m128i low_indices = _mm_and_si128(packed, nibble_mask);
                    const __m128i high_indices = _mm_and_si128(
                        _mm_srli_epi16(packed, 4), nibble_mask);
                    const __m128i indices = _mm_unpacklo_epi64(low_indices, high_indices);

                    const __m128i lut_lo = _mm_loadu_si128((const __m128i *) lut->lut_lo[g]);
                    const __m128i lut_hi = _mm_loadu_si128((const __m128i *) lut->lut_hi[g]);
                    const __m128i selected_lo = _mm_shuffle_epi8(lut_lo, indices);
                    const __m128i selected_hi = _mm_shuffle_epi8(lut_hi, indices);

                    isum0 = _mm_add_epi16(isum0, _mm_unpacklo_epi8(selected_lo, selected_hi));
                    isum1 = _mm_add_epi16(isum1, _mm_unpackhi_epi8(selected_lo, selected_hi));
                }

                const __m128i sign0 = _mm_srai_epi16(isum0, 15);
                const __m128i sign1 = _mm_srai_epi16(isum1, 15);
                const __m128 p0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(isum0, sign0));
                const __m128 p1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(isum0, sign0));
                const __m128 p2 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(isum1, sign1));
                const __m128 p3 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(isum1, sign1));
                const __m128 scale = _mm_set1_ps(GGML_CPU_FP16_TO_FP32(lut->d));

                acc0 = _mm_add_ps(acc0, _mm_mul_ps(p0, _mm_mul_ps(dw0, scale)));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(p1, _mm_mul_ps(dw1, scale)));
                acc2 = _mm_add_ps(acc2, _mm_mul_ps(p2, _mm_mul_ps(dw2, scale)));
                acc3 = _mm_add_ps(acc3, _mm_mul_ps(p3, _mm_mul_ps(dw3, scale)));
            }
        }

        _mm_storeu_ps(s + col + 0, acc0);
        _mm_storeu_ps(s + col + 4, acc1);
        _mm_storeu_ps(s + col + 8, acc2);
        _mm_storeu_ps(s + col + 12, acc3);
    }
}
