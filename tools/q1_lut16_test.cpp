#include "ggml-common.h"
#include "repack.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
extern "C" void ggml_gemv_q1_0_lut16_q8_0_pair_asm(
    int nblocks, float * output, const void * weights0, const void * weights1, const void * input_lut);
extern "C" void ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_asm(
    int nblocks, float * output, const void * weights0, const void * weights1, const void * input_lut);
extern "C" void ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_g2_asm(
    int nblocks, float * output, const void * weights0, const void * weights1, const void * input_lut);
extern "C" void ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_interleaved_asm(
    int nblocks, float * output, const void * weights0, const void * weights1, const void * input_lut);
#endif

float ggml_table_f32_f16[1 << 16];

extern "C" void ggml_abort(const char *, int, const char *, ...) {
    std::abort();
}

static float half_to_float(uint16_t h) {
    const int sign = h >> 15;
    const int exp = (h >> 10) & 0x1f;
    const int mant = h & 0x3ff;
    float value;
    if (exp == 0) {
        value = std::ldexp((float) mant, -24);
    } else if (exp == 31) {
        value = mant ? NAN : INFINITY;
    } else {
        value = std::ldexp((float) (1024 + mant), exp - 25);
    }
    return sign ? -value : value;
}

static ggml_half random_scale(std::mt19937 & rng) {
    static constexpr uint16_t values[] = { 0x3c00, 0x3800, 0x3400, 0x3000, 0x2c00 };
    return values[rng() % (sizeof(values) / sizeof(values[0]))];
}

static float direct_dot(const block_q1_0 * w, const block_q8_0 * x, int n) {
    float sum = 0.0f;
    for (int ib = 0; ib < n / QK1_0; ++ib) {
        const float dw = GGML_FP16_TO_FP32(w[ib].d);
        for (int kb = 0; kb < QK1_0 / QK8_0; ++kb) {
            const block_q8_0 * a = x + ib * (QK1_0 / QK8_0) + kb;
            const float da = GGML_FP16_TO_FP32(a->d);
            int32_t partial = 0;
            for (int j = 0; j < QK8_0; ++j) {
                const int wi = kb * QK8_0 + j;
                const bool positive = (w[ib].qs[wi / 8] >> (wi & 7)) & 1;
                partial += positive ? a->qs[j] : -a->qs[j];
            }
            sum += (float) partial * dw * da;
        }
    }
    return sum;
}

int main() {
    const bool test_h4_prep = std::getenv("GGML_CPU_Q1LUT16_TEST_H4") != nullptr;
    constexpr int n = 512;
    constexpr int nrows = 32;
    constexpr int nblocks = n / QK1_0;
    std::mt19937 rng(0x51b1u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    for (int h = 0; h < (1 << 16); ++h) {
        ggml_table_f32_f16[h] = half_to_float((uint16_t) h);
    }

    std::vector<block_q1_0> source(nrows * nblocks);
    for (auto & b : source) {
        b.d = random_scale(rng);
        for (uint8_t & q : b.qs) q = (uint8_t) byte_dist(rng);
    }

    std::vector<block_q1_0x16> packed(nrows / 16 * nblocks);
    ggml_repack_q1_0_lut16(source.data(), packed.data(), nrows, nblocks);
    for (int row = 0; row < nrows; ++row) {
        const int local_row = row % 16;
        for (int ib = 0; ib < nblocks; ++ib) {
            const block_q1_0x16 & tile = packed[(row / 16) * nblocks + ib];
            if (tile.d[local_row] != source[row * nblocks + ib].d) {
                std::fprintf(stderr, "scale repack mismatch row=%d ib=%d\n", row, ib);
                return 1;
            }
            for (int g = 0; g < QK1_0 / 4; ++g) {
                const uint8_t byte = tile.qs[g * 8 + local_row % 8];
                const int code = (byte >> ((local_row / 8) * 4)) & 15;
                for (int j = 0; j < 4; ++j) {
                    const int wi = g * 4 + j;
                    const int expected = (source[row * nblocks + ib].qs[wi / 8] >> (wi % 8)) & 1;
                    if (((code >> j) & 1) != expected) {
                        std::fprintf(stderr, "repack mismatch row=%d ib=%d g=%d j=%d code=%x byte=%02x expected=%d src=%02x\n",
                                     row, ib, g, j, code, byte, expected,
                                     source[row * nblocks + ib].qs[wi / 8]);
                        return 1;
                    }
                }
            }
        }
    }

    std::vector<block_q8_0> input(n / QK8_0);
    for (auto & b : input) {
        b.d = random_scale(rng);
        for (int8_t & q : b.qs) q = (int8_t) q_dist(rng);
    }
    std::vector<block_q1_lut16_q8_block> prepared(n / QK8_0);
    ggml_prepare_q1_0_lut16_q8_0(input.data(), prepared.data(), n);
    std::vector<block_q1_lut16_q8_block> prepared_h4(n / QK8_0);
    if (test_h4_prep) {
        ggml_prepare_q1_0_lut16_q8_0_h4_experiment(input.data(), prepared_h4.data(), n);
    } else {
        prepared_h4 = prepared;
    }
    std::vector<block_q1_lut16_q8_interleaved_block> prepared_interleaved(n / QK8_0);
    ggml_prepare_q1_0_lut16_q8_0_interleaved(input.data(), prepared_interleaved.data(), n);
    for (int ib = 0; ib < n / QK8_0; ++ib) {
        for (int g = 0; g < QK8_0 / 4; ++g) {
            for (int code = 0; code < 16; ++code) {
                int expected = 0;
                for (int j = 0; j < 4; ++j) {
                    expected += (code & (1 << j)) ? input[ib].qs[g * 4 + j] : -input[ib].qs[g * 4 + j];
                }
                const int bits = prepared[ib].lut_lo[g][code] | (prepared[ib].lut_hi[g][code] << 8);
                const int interleaved_bits = prepared_interleaved[ib].lut[g][code] |
                    (prepared_interleaved[ib].lut[g][16 + code] << 8);
                const int h4_bits = prepared_h4[ib].lut_lo[g][code] |
                                    (prepared_h4[ib].lut_hi[g][code] << 8);
                if ((int16_t) bits != expected || (int16_t) interleaved_bits != expected ||
                    (int16_t) h4_bits != expected) {
                    std::fprintf(stderr,
                                 "input LUT mismatch ib=%d g=%d code=%d base=%d h4=%d expected=%d\n",
                                 ib, g, code, (int16_t) bits, (int16_t) h4_bits, expected);
                    return 1;
                }
            }
        }
    }
    for (int row = 0; row < nrows; ++row) {
        const int local_row = row % 16;
        const block_q1_0x16 * tile = packed.data() + (row / 16) * nblocks;
        for (int ib = 0; ib < nblocks; ++ib) {
            for (int kb = 0; kb < QK1_0 / QK8_0; ++kb) {
                int direct = 0;
                int from_lut = 0;
                int from_h4_lut = 0;
                const block_q1_0 & sw = source[row * nblocks + ib];
                const block_q8_0 & q8 = input[ib * (QK1_0 / QK8_0) + kb];
                const block_q1_0x16 & pw = tile[ib];
                for (int i = 0; i < QK8_0; ++i) {
                    const int wi = kb * QK8_0 + i;
                    const int positive = (sw.qs[wi / 8] >> (wi & 7)) & 1;
                    direct += positive ? q8.qs[i] : -q8.qs[i];
                }
                for (int g = 0; g < QK8_0 / 4; ++g) {
                    const uint8_t packed_code = pw.qs[(kb * (QK8_0 / 4) + g) * 8 + local_row % 8];
                    const int code = (packed_code >> ((local_row / 8) * 4)) & 15;
                    const int value = prepared[ib * (QK1_0 / QK8_0) + kb].lut_lo[g][code] |
                                      (prepared[ib * (QK1_0 / QK8_0) + kb].lut_hi[g][code] << 8);
                    from_lut += (int16_t) value;
                    const int h4_value = prepared_h4[ib * (QK1_0 / QK8_0) + kb].lut_lo[g][code] |
                                         (prepared_h4[ib * (QK1_0 / QK8_0) + kb].lut_hi[g][code] << 8);
                    from_h4_lut += (int16_t) h4_value;
                }
                if (direct != from_lut || direct != from_h4_lut) {
                    std::fprintf(stderr,
                                 "partial mismatch row=%d ib=%d kb=%d direct=%d lut=%d h4=%d\n",
                                 row, ib, kb, direct, from_lut, from_h4_lut);
                    return 1;
                }
            }
        }
    }

    std::vector<float> out_prepared(nrows), out_h4(nrows), out_generic(nrows);
    ggml_gemv_q1_0_lut16_q8_0(n, out_prepared.data(), nrows, packed.data(), prepared.data(), 1, nrows);
    ggml_gemv_q1_0_lut16_q8_0_generic(
        n, out_h4.data(), nrows, packed.data(), prepared_h4.data(), 1, nrows);
    ggml_gemv_q1_0_lut16_q8_0_generic(n, out_generic.data(), nrows, packed.data(), input.data(), 1, nrows);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    std::vector<float> out_ssse3(nrows);
    ggml_gemv_q1_0_lut16_q8_0_ssse3(
        n, out_ssse3.data(), nrows, packed.data(), prepared.data(), 1, nrows);
#endif

    float max_abs = 0.0f;
    float max_h4_abs = 0.0f;
    int max_row = -1;
    float max_ref = 0.0f;
    float max_prepared = 0.0f;
    float max_generic = 0.0f;
    for (int r = 0; r < nrows; ++r) {
        const float ref = direct_dot(source.data() + r * nblocks, input.data(), n);
        const float err_prepared = fabsf(out_prepared[r] - ref);
        const float err_h4 = fabsf(out_h4[r] - ref);
        const float err_generic = fabsf(out_generic[r] - ref);
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        const float err_ssse3 = fabsf(out_ssse3[r] - ref);
#endif
        max_h4_abs = fmaxf(max_h4_abs, err_h4);
        if (err_prepared > max_abs || err_h4 > max_abs || err_generic > max_abs) {
            max_abs = fmaxf(fmaxf(err_prepared, err_h4), err_generic);
            max_row = r;
            max_ref = ref;
            max_prepared = err_h4 >= err_prepared ? out_h4[r] : out_prepared[r];
            max_generic = out_generic[r];
        }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        if (err_ssse3 > max_abs) {
            max_abs = err_ssse3;
            max_row = r;
            max_ref = ref;
            max_prepared = out_ssse3[r];
            max_generic = out_generic[r];
        }
#endif
    }
    if (max_abs > 2e-4f) {
        std::fprintf(stderr,
                     "single-vector correctness failed: row=%d ref=%g prepared=%g h4=%g generic=%g max_abs=%g\n",
                     max_row, max_ref, max_prepared, out_h4[max_row], max_generic, max_abs);
        for (int r = 0; r < nrows; ++r) {
            std::fprintf(stderr, "  row %d: ref=%g prepared=%g generic=%g\n", r,
                         direct_dot(source.data() + r * nblocks, input.data(), n),
                         out_prepared[r], out_generic[r]);
        }
        return 1;
    }

#if defined(__aarch64__) && defined(__ARM_NEON)
    std::vector<float> out_pair_per_kb(nrows);
    std::vector<float> out_pair_h4(nrows);
    std::vector<float> out_pair_factored(nrows);
    std::vector<float> out_pair_factored_g2(nrows);
    std::vector<float> out_pair_interleaved(nrows);
    ggml_gemv_q1_0_lut16_q8_0_pair_asm(
        nblocks, out_pair_per_kb.data(), packed.data(), packed.data() + nblocks, prepared.data());
    ggml_gemv_q1_0_lut16_q8_0_pair_asm(
        nblocks, out_pair_h4.data(), packed.data(), packed.data() + nblocks, prepared_h4.data());
    ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_asm(
        nblocks, out_pair_factored.data(), packed.data(), packed.data() + nblocks, prepared.data());
    ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_g2_asm(
        nblocks, out_pair_factored_g2.data(), packed.data(), packed.data() + nblocks, prepared.data());
    ggml_gemv_q1_0_lut16_q8_0_pair_scale_factored_interleaved_asm(
        nblocks, out_pair_interleaved.data(), packed.data(), packed.data() + nblocks,
        prepared_interleaved.data());

    float max_pair_per_kb_abs = 0.0f;
    float max_pair_h4_abs = 0.0f;
    float max_pair_factored_abs = 0.0f;
    float max_pair_factored_g2_abs = 0.0f;
    float max_pair_interleaved_abs = 0.0f;
    float max_pair_variant_delta = 0.0f;
    for (int r = 0; r < nrows; ++r) {
        const float ref = direct_dot(source.data() + r * nblocks, input.data(), n);
        max_pair_per_kb_abs = fmaxf(max_pair_per_kb_abs, fabsf(out_pair_per_kb[r] - ref));
        max_pair_h4_abs = fmaxf(max_pair_h4_abs, fabsf(out_pair_h4[r] - ref));
        max_pair_factored_abs = fmaxf(max_pair_factored_abs, fabsf(out_pair_factored[r] - ref));
        max_pair_factored_g2_abs = fmaxf(max_pair_factored_g2_abs,
                                          fabsf(out_pair_factored_g2[r] - ref));
        max_pair_interleaved_abs = fmaxf(max_pair_interleaved_abs,
                                          fabsf(out_pair_interleaved[r] - ref));
        max_pair_variant_delta = fmaxf(max_pair_variant_delta,
                                       fabsf(out_pair_factored[r] - out_pair_per_kb[r]));
    }
    if (max_pair_per_kb_abs > 2e-4f || max_pair_h4_abs > 2e-4f || max_pair_factored_abs > 2e-4f ||
        max_pair_factored_g2_abs > 2e-4f || max_pair_interleaved_abs > 2e-4f) {
        std::fprintf(stderr,
                     "pair assembly correctness failed: per_kb=%g h4=%g factored=%g factored_g2=%g interleaved=%g variant_delta=%g\n",
                     max_pair_per_kb_abs, max_pair_h4_abs, max_pair_factored_abs, max_pair_factored_g2_abs,
                     max_pair_interleaved_abs, max_pair_variant_delta);
        return 1;
    }
#endif

    constexpr int batch = 4;
    std::vector<block_q8_0> batch_src(batch * (n / QK8_0));
    for (auto & b : batch_src) {
        b.d = random_scale(rng);
        for (int8_t & q : b.qs) q = (int8_t) q_dist(rng);
    }
    std::vector<block_q8_0x4> batch_q8(n / QK8_0);
    for (int qb = 0; qb < n / QK8_0; ++qb) {
        for (int m = 0; m < batch; ++m) {
            batch_q8[qb].d[m] = batch_src[m * (n / QK8_0) + qb].d;
        }
        for (int g = 0; g < QK8_0 / 4; ++g) {
            for (int m = 0; m < batch; ++m) {
                for (int j = 0; j < 4; ++j) {
                    batch_q8[qb].qs[g * 16 + m * 4 + j] =
                        batch_src[m * (n / QK8_0) + qb].qs[g * 4 + j];
                }
            }
        }
    }
    std::vector<float> out_batch(batch * nrows);
    ggml_gemm_q1_0_lut16_q8_0_generic(n, out_batch.data(), nrows, packed.data(), batch_q8.data(), batch, nrows);
    for (int m = 0; m < batch; ++m) {
        for (int r = 0; r < nrows; ++r) {
            const float ref = direct_dot(source.data() + r * nblocks,
                                         batch_src.data() + m * (n / QK8_0), n);
            max_abs = fmaxf(max_abs, fabsf(out_batch[m * nrows + r] - ref));
        }
    }
    if (max_abs > 2e-4f) {
        std::fprintf(stderr, "batch correctness failed: max_abs=%g\n", max_abs);
        return 1;
    }

    constexpr int prep_bench_n = 4096;
    constexpr int prep_bench_reps = 128;
    std::vector<block_q8_0> prep_bench_input(prep_bench_n / QK8_0);
    for (auto & b : prep_bench_input) {
        b.d = random_scale(rng);
        for (int8_t & q : b.qs) q = (int8_t) q_dist(rng);
    }
    std::vector<block_q1_lut16_q8_block> prep_bench_output(prep_bench_n / QK8_0);
    const auto measure_prep_us = [&](auto prepare) {
        const auto start = std::chrono::steady_clock::now();
        for (int rep = 0; rep < prep_bench_reps; ++rep) {
            prepare(prep_bench_input.data(), prep_bench_output.data(), prep_bench_n);
        }
        const auto stop = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(stop - start).count() / prep_bench_reps;
    };
    for (int warmup = 0; warmup < 4; ++warmup) {
        ggml_prepare_q1_0_lut16_q8_0(prep_bench_input.data(), prep_bench_output.data(), prep_bench_n);
        if (test_h4_prep) {
            ggml_prepare_q1_0_lut16_q8_0_h4_experiment(
                prep_bench_input.data(), prep_bench_output.data(), prep_bench_n);
        }
    }
    double base_prep_us = 0.0;
    double h4_prep_us = 0.0;
    for (int sample = 0; sample < 3; ++sample) {
        if ((sample & 1) == 0) {
            base_prep_us += measure_prep_us(ggml_prepare_q1_0_lut16_q8_0);
            if (test_h4_prep) h4_prep_us += measure_prep_us(ggml_prepare_q1_0_lut16_q8_0_h4_experiment);
        } else {
            if (test_h4_prep) h4_prep_us += measure_prep_us(ggml_prepare_q1_0_lut16_q8_0_h4_experiment);
            base_prep_us += measure_prep_us(ggml_prepare_q1_0_lut16_q8_0);
        }
    }
    base_prep_us /= 3.0;
    if (test_h4_prep) h4_prep_us /= 3.0;

    std::printf("Q1 LUT16 correctness PASS: max_abs=%g, h4_max_abs=%g, repacked_weight_bytes=%zu",
                max_abs, max_h4_abs, packed.size() * sizeof(block_q1_0x16));
    if (test_h4_prep) {
        std::printf(", h4_prep_test=enabled h4_prep_K=%d base_us=%.3f h4_us=%.3f ratio=%.3f",
                    prep_bench_n, base_prep_us, h4_prep_us,
                    base_prep_us > 0.0 ? h4_prep_us / base_prep_us : 0.0);
    } else {
        std::printf(", h4_prep_test=skipped");
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    std::printf(", direct_ssse3=PASS");
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    std::printf(", pair_per_kb_abs=%g, pair_h4_abs=%g, pair_factored_abs=%g, pair_factored_g2_abs=%g, pair_interleaved_abs=%g, pair_variant_delta=%g",
                max_pair_per_kb_abs, max_pair_h4_abs, max_pair_factored_abs, max_pair_factored_g2_abs,
                max_pair_interleaved_abs, max_pair_variant_delta);
#endif
    std::printf("\n");
    return 0;
}
