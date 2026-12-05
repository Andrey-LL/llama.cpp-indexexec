#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace turboquant_kv {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TURBOQUANT_TQ4_TARGET_AVX2 __attribute__((target("avx2")))
inline bool x86_avx2_available() {
    static const bool available = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return available;
}
#else
#define TURBOQUANT_TQ4_TARGET_AVX2
inline bool x86_avx2_available() { return false; }
#endif

constexpr size_t kDim = 128;
constexpr uint64_t kRotationSeed = 0x7a6f4d2b19c3e581ULL;
constexpr float kInvSqrtDim = 0.08838834764831845f;

struct Codebook16 {
    std::array<float, 16> centroids{};
    std::array<float, 15> boundaries{};
};

struct Int8Codebook16 {
    std::array<int8_t, 16> centroids{};
    float scale = 1.0f;
};

inline uint16_t float_to_half(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000u);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    uint32_t mantissa = bits & 0x7fffffu;

    if (exponent == 0xffu) {
        return uint16_t(sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
    }

    int half_exponent = int(exponent) - 112;
    if (half_exponent >= 31) return uint16_t(sign | 0x7c00u);
    if (half_exponent <= 0) {
        if (half_exponent < -10) return sign;
        mantissa |= 0x800000u;
        const unsigned shift = unsigned(14 - half_exponent);
        uint32_t rounded = mantissa >> shift;
        const uint32_t remainder = mantissa & ((uint32_t(1) << shift) - 1u);
        const uint32_t halfway = uint32_t(1) << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
        return uint16_t(sign | rounded);
    }

    uint32_t rounded_mantissa = mantissa >> 13;
    const uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded_mantissa & 1u))) {
        ++rounded_mantissa;
        if (rounded_mantissa == 0x400u) {
            rounded_mantissa = 0;
            ++half_exponent;
            if (half_exponent >= 31) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | (uint16_t(half_exponent) << 10) | uint16_t(rounded_mantissa));
}

inline float half_to_float(uint16_t value) {
    const uint32_t sign = uint32_t(value & 0x8000u) << 16;
    uint32_t exponent = (value >> 10) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --e;
            }
            mantissa &= 0x03ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

constexpr inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr std::array<uint32_t, kDim> make_rotation_flip_mask() {
    std::array<uint32_t, kDim> result{};
    for (size_t i = 0; i < kDim; ++i) {
        if ((mix64(kRotationSeed + i * 0x9e3779b97f4a7c15ULL) >> 63) == 0) {
            result[i] = 0x80000000u;
        }
    }
    return result;
}

alignas(16) inline constexpr auto kRotationFlipMask = make_rotation_flip_mask();

inline void apply_rotation_signs(std::array<float, kDim> & values, uint64_t seed) {
    if (seed == kRotationSeed) {
#if defined(__aarch64__)
        float * value_ptr = values.data();
        const uint32_t * mask_ptr = kRotationFlipMask.data();
        uint32_t count;
        asm volatile(
            "mov %w[count], #32\n"
            "1:\n"
            "ldr q0, [%[values]]\n"
            "ldr q1, [%[mask]], #16\n"
            "eor v0.16b, v0.16b, v1.16b\n"
            "str q0, [%[values]], #16\n"
            "subs %w[count], %w[count], #1\n"
            "b.ne 1b\n"
            : [values] "+r" (value_ptr), [mask] "+r" (mask_ptr), [count] "=&r" (count)
            :
            : "v0", "v1", "cc", "memory");
        return;
#elif defined(__SSE2__)
        const auto * mask_ptr = reinterpret_cast<const __m128i *>(kRotationFlipMask.data());
        for (size_t i = 0; i < kDim; i += 4) {
            const __m128 value = _mm_loadu_ps(values.data() + i);
            const __m128i mask = _mm_load_si128(mask_ptr + i / 4);
            _mm_storeu_ps(values.data() + i, _mm_xor_ps(value, _mm_castsi128_ps(mask)));
        }
        return;
#else
        for (size_t i = 0; i < kDim; ++i) {
            if (kRotationFlipMask[i]) values[i] = -values[i];
        }
        return;
#endif
    }
    for (size_t i = 0; i < kDim; ++i) {
        if ((mix64(seed + i * 0x9e3779b97f4a7c15ULL) >> 63) == 0) {
            values[i] = -values[i];
        }
    }
}

inline void hadamard_normalized(std::array<float, kDim> & values) {
#if defined(__aarch64__)
    for (size_t width = 1; width < kDim; width *= 2) {
        if (width == 1) {
            for (size_t base = 0; base < kDim; base += 4) {
                float * p = values.data() + base;
                asm volatile(
                    "ldr q0, [%[p]]\n"
                    "uzp1 v1.4s, v0.4s, v0.4s\n"
                    "uzp2 v2.4s, v0.4s, v0.4s\n"
                    "fadd v3.4s, v1.4s, v2.4s\n"
                    "fsub v4.4s, v1.4s, v2.4s\n"
                    "zip1 v0.4s, v3.4s, v4.4s\n"
                    "str q0, [%[p]]\n"
                    :
                    : [p] "r" (p)
                    : "v0", "v1", "v2", "v3", "v4", "memory");
            }
        } else if (width == 2) {
            for (size_t base = 0; base < kDim; base += 4) {
                float * p = values.data() + base;
                asm volatile(
                    "ldr q0, [%[p]]\n"
                    "ext v1.16b, v0.16b, v0.16b, #8\n"
                    "fadd v2.4s, v0.4s, v1.4s\n"
                    "fsub v3.4s, v0.4s, v1.4s\n"
                    "mov v2.d[1], v3.d[0]\n"
                    "str q2, [%[p]]\n"
                    :
                    : [p] "r" (p)
                    : "v0", "v1", "v2", "v3", "memory");
            }
        } else {
            for (size_t base = 0; base < kDim; base += 2 * width) {
                for (size_t j = 0; j < width; j += 4) {
                    float * a = values.data() + base + j;
                    float * b = a + width;
                    asm volatile(
                        "ldr q0, [%[a]]\n"
                        "ldr q1, [%[b]]\n"
                        "fadd v2.4s, v0.4s, v1.4s\n"
                        "fsub v3.4s, v0.4s, v1.4s\n"
                        "str q2, [%[a]]\n"
                        "str q3, [%[b]]\n"
                        :
                        : [a] "r" (a), [b] "r" (b)
                        : "v0", "v1", "v2", "v3", "memory");
                }
            }
        }
    }
    float * p = values.data();
    const float scale = kInvSqrtDim;
    for (size_t i = 0; i < kDim; i += 4, p += 4) {
        asm volatile(
            "ldr q0, [%[p]]\n"
            "fmov s1, %s[scale]\n"
            "dup v1.4s, v1.s[0]\n"
            "fmul v0.4s, v0.4s, v1.4s\n"
            "str q0, [%[p]]\n"
            :
            : [p] "r" (p), [scale] "w" (scale)
            : "v0", "v1", "memory");
    }
#else
    for (size_t width = 1; width < kDim; width *= 2) {
        for (size_t base = 0; base < kDim; base += 2 * width) {
            for (size_t j = 0; j < width; ++j) {
                const float a = values[base + j];
                const float b = values[base + j + width];
                values[base + j] = a + b;
                values[base + j + width] = a - b;
            }
        }
    }
    for (float & value : values) value *= kInvSqrtDim;
#endif
}

inline void rotate(std::array<float, kDim> & values, uint64_t seed = kRotationSeed) {
    apply_rotation_signs(values, seed);
    hadamard_normalized(values);
}

inline void inverse_rotate(std::array<float, kDim> & values, uint64_t seed = kRotationSeed) {
    hadamard_normalized(values);
    apply_rotation_signs(values, seed);
}

inline double normal_pdf(double x) {
    if (!std::isfinite(x)) return 0.0;
    constexpr double kInvSqrt2Pi = 0.39894228040143267794;
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

inline double normal_cdf(double x) {
    if (x == -INFINITY) return 0.0;
    if (x == INFINITY) return 1.0;
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

inline Codebook16 make_gaussian_lloyd_max() {
    Codebook16 result;
    for (size_t i = 0; i < result.centroids.size(); ++i) {
        result.centroids[i] = float(-3.75 + 0.5 * double(i));
    }
    for (int iteration = 0; iteration < 128; ++iteration) {
        std::array<float, 15> cuts{};
        for (size_t i = 0; i < cuts.size(); ++i) {
            cuts[i] = 0.5f * (result.centroids[i] + result.centroids[i + 1]);
        }
        std::array<float, 16> next{};
        for (size_t i = 0; i < next.size(); ++i) {
            const double lo = i == 0 ? -INFINITY : cuts[i - 1];
            const double hi = i + 1 == next.size() ? INFINITY : cuts[i];
            const double probability = normal_cdf(hi) - normal_cdf(lo);
            next[i] = float((normal_pdf(lo) - normal_pdf(hi)) / probability);
        }
        double max_delta = 0.0;
        for (size_t i = 0; i < next.size(); ++i) {
            max_delta = std::max(max_delta, std::abs(double(next[i]) - result.centroids[i]));
        }
        result.centroids = next;
        if (max_delta < 1e-7) break;
    }
    for (size_t i = 0; i < result.boundaries.size(); ++i) {
        result.boundaries[i] = 0.5f * (result.centroids[i] + result.centroids[i + 1]);
    }
    return result;
}

inline Int8Codebook16 make_int8_codebook(const Codebook16 & source) {
    Int8Codebook16 result;
    float max_abs = 0.0f;
    for (float c : source.centroids) max_abs = std::max(max_abs, std::fabs(c));
    result.scale = max_abs / 127.0f;
    for (size_t i = 0; i < source.centroids.size(); ++i) {
        const long q = std::lround(source.centroids[i] / result.scale);
        result.centroids[i] = int8_t(std::max(-127L, std::min(127L, q)));
    }
    return result;
}

inline uint8_t quantize(float standardized, const Codebook16 & codebook) {
#if defined(__aarch64__)
    uint32_t lo, hi, mid, code;
    const float * boundaries = codebook.boundaries.data();
    asm volatile(
        "mov %w[lo], wzr\n"
        "mov %w[hi], #15\n"
        "1:\n"
        "cmp %w[lo], %w[hi]\n"
        "b.hs 2f\n"
        "add %w[mid], %w[lo], %w[hi]\n"
        "lsr %w[mid], %w[mid], #1\n"
        "ldr s0, [%[boundaries], %w[mid], uxtw #2]\n"
        "fcmp %s[value], s0\n"
        "b.gt 4f\n"
        "mov %w[hi], %w[mid]\n"
        "b 1b\n"
        "4:\n"
        "add %w[lo], %w[mid], #1\n"
        "b 1b\n"
        "2:\n"
        "mov %w[code], %w[lo]\n"
        : [code] "=r" (code), [lo] "=&r" (lo), [hi] "=&r" (hi), [mid] "=&r" (mid)
        : [boundaries] "r" (boundaries), [value] "w" (standardized)
        : "v0", "cc", "memory");
    return uint8_t(code);
#else
    uint8_t code = 0;
    while (code < 15 && standardized > codebook.boundaries[code]) ++code;
    return code;
#endif
}

inline void quantize_pack_128(const float * values, uint8_t * packed,
                              const Codebook16 & codebook, float sqrt_dim, float norm) {
#if defined(__aarch64__)
    const float * value_ptr = values;
    const float * boundary_ptr = codebook.boundaries.data();
    uint8_t * packed_ptr = packed;

#define TQ4_COUNT_BOUNDARY(boundary_reg, code_reg) \
    "fcmgt v5.4s, v0.4s, " boundary_reg ".4s\n" \
    "sub " code_reg ".4s, " code_reg ".4s, v5.4s\n"

    asm volatile(
        "fmov s14, %s[sqrt_dim]\n"
        "dup v14.4s, v14.s[0]\n"
        "fmov s15, %s[norm]\n"
        "dup v15.4s, v15.s[0]\n"
        "ld1r {v16.4s}, [%[boundaries]], #4\n"
        "ld1r {v17.4s}, [%[boundaries]], #4\n"
        "ld1r {v18.4s}, [%[boundaries]], #4\n"
        "ld1r {v19.4s}, [%[boundaries]], #4\n"
        "ld1r {v20.4s}, [%[boundaries]], #4\n"
        "ld1r {v21.4s}, [%[boundaries]], #4\n"
        "ld1r {v22.4s}, [%[boundaries]], #4\n"
        "ld1r {v23.4s}, [%[boundaries]], #4\n"
        "ld1r {v24.4s}, [%[boundaries]], #4\n"
        "ld1r {v25.4s}, [%[boundaries]], #4\n"
        "ld1r {v26.4s}, [%[boundaries]], #4\n"
        "ld1r {v27.4s}, [%[boundaries]], #4\n"
        "ld1r {v28.4s}, [%[boundaries]], #4\n"
        "ld1r {v29.4s}, [%[boundaries]], #4\n"
        "ld1r {v30.4s}, [%[boundaries]], #4\n"
        "mov w10, #16\n"
        "1:\n"
        "ldr q0, [%[values]], #16\n"
        "fmul v0.4s, v0.4s, v14.4s\n"
        "fdiv v0.4s, v0.4s, v15.4s\n"
        "movi v2.4s, #0\n"
        "movi v3.4s, #0\n"
        "movi v4.4s, #0\n"
        TQ4_COUNT_BOUNDARY("v16", "v2")
        TQ4_COUNT_BOUNDARY("v17", "v3")
        TQ4_COUNT_BOUNDARY("v18", "v4")
        TQ4_COUNT_BOUNDARY("v19", "v2")
        TQ4_COUNT_BOUNDARY("v20", "v3")
        TQ4_COUNT_BOUNDARY("v21", "v4")
        TQ4_COUNT_BOUNDARY("v22", "v2")
        TQ4_COUNT_BOUNDARY("v23", "v3")
        TQ4_COUNT_BOUNDARY("v24", "v4")
        TQ4_COUNT_BOUNDARY("v25", "v2")
        TQ4_COUNT_BOUNDARY("v26", "v3")
        TQ4_COUNT_BOUNDARY("v27", "v4")
        TQ4_COUNT_BOUNDARY("v28", "v2")
        TQ4_COUNT_BOUNDARY("v29", "v3")
        TQ4_COUNT_BOUNDARY("v30", "v4")
        "add v2.4s, v2.4s, v3.4s\n"
        "add v2.4s, v2.4s, v4.4s\n"
        "sqxtn v6.4h, v2.4s\n"
        "ldr q0, [%[values]], #16\n"
        "fmul v0.4s, v0.4s, v14.4s\n"
        "fdiv v0.4s, v0.4s, v15.4s\n"
        "movi v2.4s, #0\n"
        "movi v3.4s, #0\n"
        "movi v4.4s, #0\n"
        TQ4_COUNT_BOUNDARY("v16", "v2")
        TQ4_COUNT_BOUNDARY("v17", "v3")
        TQ4_COUNT_BOUNDARY("v18", "v4")
        TQ4_COUNT_BOUNDARY("v19", "v2")
        TQ4_COUNT_BOUNDARY("v20", "v3")
        TQ4_COUNT_BOUNDARY("v21", "v4")
        TQ4_COUNT_BOUNDARY("v22", "v2")
        TQ4_COUNT_BOUNDARY("v23", "v3")
        TQ4_COUNT_BOUNDARY("v24", "v4")
        TQ4_COUNT_BOUNDARY("v25", "v2")
        TQ4_COUNT_BOUNDARY("v26", "v3")
        TQ4_COUNT_BOUNDARY("v27", "v4")
        TQ4_COUNT_BOUNDARY("v28", "v2")
        TQ4_COUNT_BOUNDARY("v29", "v3")
        TQ4_COUNT_BOUNDARY("v30", "v4")
        "add v2.4s, v2.4s, v3.4s\n"
        "add v2.4s, v2.4s, v4.4s\n"
        "sqxtn2 v6.8h, v2.4s\n"
        "sqxtn v7.8b, v6.8h\n"
        "uzp1 v2.8b, v7.8b, v7.8b\n"
        "uzp2 v4.8b, v7.8b, v7.8b\n"
        "shl v4.8b, v4.8b, #4\n"
        "orr v2.8b, v2.8b, v4.8b\n"
        "str s2, [%[packed]], #4\n"
        "subs w10, w10, #1\n"
        "b.ne 1b\n"
        : [values] "+r" (value_ptr), [boundaries] "+r" (boundary_ptr),
          [packed] "+r" (packed_ptr)
        : [sqrt_dim] "w" (sqrt_dim), [norm] "w" (norm)
        : "v0", "v2", "v3", "v4", "v5", "v6", "v7",
          "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
          "x10", "cc", "memory");

#undef TQ4_COUNT_BOUNDARY
#else
    std::fill(packed, packed + kDim / 2, uint8_t(0));
    for (size_t i = 0; i < kDim; ++i) {
        const float standardized = values[i] * sqrt_dim / norm;
        const uint8_t code = quantize(standardized, codebook);
        packed[i / 2] |= uint8_t(code << ((i & 1u) * 4u));
    }
#endif
}

inline void encode_vector(const float * input, uint8_t * packed, uint16_t & norm_half,
                          const Codebook16 & codebook, uint64_t seed = kRotationSeed) {
    std::array<float, kDim> rotated;
    std::copy(input, input + kDim, rotated.begin());
    rotate(rotated, seed);
    double norm_sq = 0.0;
    for (float value : rotated) norm_sq += double(value) * value;
    const float norm = float(std::sqrt(norm_sq));
    norm_half = float_to_half(norm);
    if (norm == 0.0f) {
        std::fill(packed, packed + kDim / 2, uint8_t(0));
        return;
    }
    quantize_pack_128(rotated.data(), packed, codebook, std::sqrt(float(kDim)), norm);
}

inline void hadamard_unnormalized(std::array<float, kDim> & values) {
#if defined(__aarch64__)
    for (size_t width = 1; width < kDim; width *= 2) {
        if (width == 1) {
            for (size_t base = 0; base < kDim; base += 4) {
                float * p = values.data() + base;
                asm volatile(
                    "ldr q0, [%[p]]\n"
                    "uzp1 v1.4s, v0.4s, v0.4s\n"
                    "uzp2 v2.4s, v0.4s, v0.4s\n"
                    "fadd v3.4s, v1.4s, v2.4s\n"
                    "fsub v4.4s, v1.4s, v2.4s\n"
                    "zip1 v0.4s, v3.4s, v4.4s\n"
                    "str q0, [%[p]]\n"
                    : : [p] "r" (p)
                    : "v0", "v1", "v2", "v3", "v4", "memory");
            }
        } else if (width == 2) {
            for (size_t base = 0; base < kDim; base += 4) {
                float * p = values.data() + base;
                asm volatile(
                    "ldr q0, [%[p]]\n"
                    "ext v1.16b, v0.16b, v0.16b, #8\n"
                    "fadd v2.4s, v0.4s, v1.4s\n"
                    "fsub v3.4s, v0.4s, v1.4s\n"
                    "mov v2.d[1], v3.d[0]\n"
                    "str q2, [%[p]]\n"
                    : : [p] "r" (p)
                    : "v0", "v1", "v2", "v3", "memory");
            }
        } else {
            for (size_t base = 0; base < kDim; base += 2 * width) {
                for (size_t j = 0; j < width; j += 4) {
                    float * a = values.data() + base + j;
                    float * b = a + width;
                    asm volatile(
                        "ldr q0, [%[a]]\n"
                        "ldr q1, [%[b]]\n"
                        "fadd v2.4s, v0.4s, v1.4s\n"
                        "fsub v3.4s, v0.4s, v1.4s\n"
                        "str q2, [%[a]]\n"
                        "str q3, [%[b]]\n"
                        : : [a] "r" (a), [b] "r" (b)
                        : "v0", "v1", "v2", "v3", "memory");
                }
            }
        }
    }
#else
    for (size_t width = 1; width < kDim; width *= 2) {
        for (size_t base = 0; base < kDim; base += 2 * width) {
            for (size_t j = 0; j < width; ++j) {
                const float a = values[base + j];
                const float b = values[base + j + width];
                values[base + j] = a + b;
                values[base + j + width] = a - b;
            }
        }
    }
#endif
}

inline double copy_sign_and_norm(const float * input, std::array<float, kDim> & values,
                                 uint64_t seed) {
#if defined(__aarch64__)
    if (seed == kRotationSeed) {
        const float * src = input;
        const uint32_t * mask = kRotationFlipMask.data();
        float * dst = values.data();
        double norm_sq = 0.0;
        double * norm_ptr = &norm_sq;
        uint32_t count;
        asm volatile(
            "movi v4.2d, #0\n"
            "movi v5.2d, #0\n"
            "mov %w[count], #32\n"
            "1:\n"
            "ldr q0, [%[src]], #16\n"
            "fcvtl v2.2d, v0.2s\n"
            "fcvtl2 v3.2d, v0.4s\n"
            "fmul v2.2d, v2.2d, v2.2d\n"
            "fmul v3.2d, v3.2d, v3.2d\n"
            "fadd v4.2d, v4.2d, v2.2d\n"
            "fadd v5.2d, v5.2d, v3.2d\n"
            "ldr q1, [%[mask]], #16\n"
            "eor v0.16b, v0.16b, v1.16b\n"
            "str q0, [%[dst]], #16\n"
            "subs %w[count], %w[count], #1\n"
            "b.ne 1b\n"
            "fadd v4.2d, v4.2d, v5.2d\n"
            "faddp d4, v4.2d\n"
            "str d4, [%[norm]]\n"
            : [src] "+r" (src), [mask] "+r" (mask), [dst] "+r" (dst),
              [norm] "+r" (norm_ptr), [count] "=&r" (count)
            :
            : "v0", "v1", "v2", "v3", "v4", "v5", "cc", "memory");
        return norm_sq;
    }
#endif
    double norm_sq = 0.0;
    for (size_t i = 0; i < kDim; ++i) {
        const float value = input[i];
        norm_sq += double(value) * value;
        values[i] = value;
    }
    apply_rotation_signs(values, seed);
    return norm_sq;
}

inline uint8_t quantize_scaled(float value, const float * boundaries) {
#if defined(__aarch64__)
    uint32_t lo, hi, mid, code;
    asm volatile(
        "mov %w[lo], wzr\n"
        "mov %w[hi], #15\n"
        "1:\n"
        "cmp %w[lo], %w[hi]\n"
        "b.hs 2f\n"
        "add %w[mid], %w[lo], %w[hi]\n"
        "lsr %w[mid], %w[mid], #1\n"
        "ldr s0, [%[boundaries], %w[mid], uxtw #2]\n"
        "fcmp %s[value], s0\n"
        "b.gt 4f\n"
        "mov %w[hi], %w[mid]\n"
        "b 1b\n"
        "4:\n"
        "add %w[lo], %w[mid], #1\n"
        "b 1b\n"
        "2:\n"
        "mov %w[code], %w[lo]\n"
        : [code] "=r" (code), [lo] "=&r" (lo), [hi] "=&r" (hi), [mid] "=&r" (mid)
        : [boundaries] "r" (boundaries), [value] "w" (value)
        : "v0", "cc", "memory");
    return uint8_t(code);
#else
    uint8_t code = 0;
    while (code < 15 && value > boundaries[code]) ++code;
    return code;
#endif
}

inline void quantize_pack_128_scaled(const float * values, uint8_t * packed,
                                     const float * scaled_boundaries) {
#if defined(__aarch64__)
    const float * value_ptr = values;
    const float * boundary_ptr = scaled_boundaries;
    uint8_t * packed_ptr = packed;
#define TQ4_COUNT_SCALED_BOUNDARY(boundary_reg, code_reg) \
    "fcmgt v5.4s, v0.4s, " boundary_reg ".4s\n" \
    "sub " code_reg ".4s, " code_reg ".4s, v5.4s\n"
    asm volatile(
        "ld1r {v16.4s}, [%[boundaries]], #4\n"
        "ld1r {v17.4s}, [%[boundaries]], #4\n"
        "ld1r {v18.4s}, [%[boundaries]], #4\n"
        "ld1r {v19.4s}, [%[boundaries]], #4\n"
        "ld1r {v20.4s}, [%[boundaries]], #4\n"
        "ld1r {v21.4s}, [%[boundaries]], #4\n"
        "ld1r {v22.4s}, [%[boundaries]], #4\n"
        "ld1r {v23.4s}, [%[boundaries]], #4\n"
        "ld1r {v24.4s}, [%[boundaries]], #4\n"
        "ld1r {v25.4s}, [%[boundaries]], #4\n"
        "ld1r {v26.4s}, [%[boundaries]], #4\n"
        "ld1r {v27.4s}, [%[boundaries]], #4\n"
        "ld1r {v28.4s}, [%[boundaries]], #4\n"
        "ld1r {v29.4s}, [%[boundaries]], #4\n"
        "ld1r {v30.4s}, [%[boundaries]], #4\n"
        "mov w10, #16\n"
        "1:\n"
        "ldr q0, [%[values]], #16\n"
        "movi v2.4s, #0\n"
        "movi v3.4s, #0\n"
        "movi v4.4s, #0\n"
        TQ4_COUNT_SCALED_BOUNDARY("v16", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v17", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v18", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v19", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v20", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v21", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v22", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v23", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v24", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v25", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v26", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v27", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v28", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v29", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v30", "v4")
        "add v2.4s, v2.4s, v3.4s\n"
        "add v2.4s, v2.4s, v4.4s\n"
        "sqxtn v6.4h, v2.4s\n"
        "ldr q0, [%[values]], #16\n"
        "movi v2.4s, #0\n"
        "movi v3.4s, #0\n"
        "movi v4.4s, #0\n"
        TQ4_COUNT_SCALED_BOUNDARY("v16", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v17", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v18", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v19", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v20", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v21", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v22", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v23", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v24", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v25", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v26", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v27", "v4")
        TQ4_COUNT_SCALED_BOUNDARY("v28", "v2")
        TQ4_COUNT_SCALED_BOUNDARY("v29", "v3")
        TQ4_COUNT_SCALED_BOUNDARY("v30", "v4")
        "add v2.4s, v2.4s, v3.4s\n"
        "add v2.4s, v2.4s, v4.4s\n"
        "sqxtn2 v6.8h, v2.4s\n"
        "sqxtn v7.8b, v6.8h\n"
        "uzp1 v2.8b, v7.8b, v7.8b\n"
        "uzp2 v4.8b, v7.8b, v7.8b\n"
        "shl v4.8b, v4.8b, #4\n"
        "orr v2.8b, v2.8b, v4.8b\n"
        "str s2, [%[packed]], #4\n"
        "subs w10, w10, #1\n"
        "b.ne 1b\n"
        : [values] "+r" (value_ptr), [boundaries] "+r" (boundary_ptr),
          [packed] "+r" (packed_ptr)
        :
        : "v0", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "x10", "cc", "memory");
#undef TQ4_COUNT_SCALED_BOUNDARY
#else
    for (size_t i = 0; i < kDim; i += 2) {
        const uint8_t lo = quantize_scaled(values[i], scaled_boundaries);
        const uint8_t hi = quantize_scaled(values[i + 1], scaled_boundaries);
        packed[i / 2] = uint8_t(lo | (hi << 4));
    }
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Four-level SIMD binary search. The two permute tables hold the four and
// eight possible thresholds at the last two levels, so each value uses four
// ordered comparisons and two AVX2 lane permutes. Strict greater-than matches
// quantize_scaled(), including ties at a boundary.
TURBOQUANT_TQ4_TARGET_AVX2 inline void quantize_pack_128_scaled_avx2_impl(
        const float * values, uint8_t * packed, const float * boundaries) {
    alignas(32) const float level2_values[8] = {
        boundaries[1], boundaries[5], boundaries[9], boundaries[13],
        boundaries[1], boundaries[5], boundaries[9], boundaries[13],
    };
    alignas(32) const float level3_values[8] = {
        boundaries[0], boundaries[2], boundaries[4], boundaries[6],
        boundaries[8], boundaries[10], boundaries[12], boundaries[14],
    };
    const __m256 level2 = _mm256_load_ps(level2_values);
    const __m256 level3 = _mm256_load_ps(level3_values);
    const __m256 b3 = _mm256_set1_ps(boundaries[3]);
    const __m256 b7 = _mm256_set1_ps(boundaries[7]);
    const __m256 b11 = _mm256_set1_ps(boundaries[11]);
    const __m256i one = _mm256_set1_epi32(1);
    const __m128i even_mask = _mm_setr_epi8(0, 2, 4, 6, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i odd_mask = _mm_setr_epi8(1, 3, 5, 7, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i zero = _mm_setzero_si128();

    for (size_t i = 0; i < kDim; i += 8) {
        const __m256 value = _mm256_loadu_ps(values + i);
        const __m256 m0 = _mm256_cmp_ps(value, b7, _CMP_GT_OQ);
        const __m256 threshold1 = _mm256_blendv_ps(b3, b11, m0);
        const __m256 m1 = _mm256_cmp_ps(value, threshold1, _CMP_GT_OQ);

        const __m256i bit0 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_castps_si256(m0), 31), one);
        const __m256i bit1 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_castps_si256(m1), 31), one);
        const __m256i index2 = _mm256_or_si256(_mm256_slli_epi32(bit0, 1), bit1);
        const __m256 threshold2 = _mm256_permutevar8x32_ps(level2, index2);
        const __m256 m2 = _mm256_cmp_ps(value, threshold2, _CMP_GT_OQ);
        const __m256i bit2 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_castps_si256(m2), 31), one);

        const __m256i index3 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(bit0, 2), _mm256_slli_epi32(bit1, 1)), bit2);
        const __m256 threshold3 = _mm256_permutevar8x32_ps(level3, index3);
        const __m256 m3 = _mm256_cmp_ps(value, threshold3, _CMP_GT_OQ);
        const __m256i bit3 = _mm256_and_si256(
                _mm256_srli_epi32(_mm256_castps_si256(m3), 31), one);

        __m256i code = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(bit0, 3), _mm256_slli_epi32(bit1, 2)),
                _mm256_or_si256(_mm256_slli_epi32(bit2, 1), bit3));
        code = _mm256_min_epi32(code, _mm256_set1_epi32(15));
        const __m128i codes16 = _mm_packs_epi32(_mm256_castsi256_si128(code),
                _mm256_extracti128_si256(code, 1));
        const __m128i codes8 = _mm_packus_epi16(codes16, zero);
        const __m128i even = _mm_shuffle_epi8(codes8, even_mask);
        const __m128i odd = _mm_slli_epi16(_mm_shuffle_epi8(codes8, odd_mask), 4);
        const uint32_t word = uint32_t(_mm_cvtsi128_si32(_mm_or_si128(even, odd)));
        std::memcpy(packed + i / 2, &word, sizeof(word));
    }
}
#endif

inline bool quantize_pack_128_scaled_avx2(const float * values, uint8_t * packed,
                                          const float * scaled_boundaries) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!x86_avx2_available()) return false;
    quantize_pack_128_scaled_avx2_impl(values, packed, scaled_boundaries);
    return true;
#else
    (void) values;
    (void) packed;
    (void) scaled_boundaries;
    return false;
#endif
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
TURBOQUANT_TQ4_TARGET_AVX2 inline void quantize_query_128_avx2_impl(
        const float * values, float scale, int8_t * q_even_odd) {
    const __m256 scale8 = _mm256_set1_ps(scale);
    const __m256 zero_ps = _mm256_setzero_ps();
    const __m256 half_ps = _mm256_set1_ps(0.5f);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i neg_one = _mm256_set1_epi32(-1);
    const __m256i qmin = _mm256_set1_epi32(-127);
    const __m256i qmax = _mm256_set1_epi32(127);
    const __m128i even_mask = _mm_setr_epi8(0, 2, 4, 6, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i odd_mask = _mm_setr_epi8(1, 3, 5, 7, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i zero = _mm_setzero_si128();

    for (size_t group = 0; group < 4; ++group) {
        for (size_t base = 0; base < 32; base += 8) {
            const size_t offset = group * 32 + base;
            const __m256 quotient = _mm256_div_ps(_mm256_loadu_ps(values + offset), scale8);
            const __m256i truncated = _mm256_cvttps_epi32(quotient);
            const __m256 fraction = _mm256_sub_ps(quotient, _mm256_cvtepi32_ps(truncated));
            const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), fraction);
            const __m256 needs_round = _mm256_cmp_ps(magnitude, half_ps, _CMP_GE_OQ);
            const __m256 positive = _mm256_cmp_ps(quotient, zero_ps, _CMP_GT_OQ);
            const __m256 negative = _mm256_cmp_ps(zero_ps, quotient, _CMP_GT_OQ);
            const __m256i adjustment = _mm256_or_si256(
                    _mm256_and_si256(_mm256_castps_si256(needs_round),
                            _mm256_and_si256(_mm256_castps_si256(positive), one)),
                    _mm256_and_si256(_mm256_castps_si256(needs_round),
                            _mm256_and_si256(_mm256_castps_si256(negative), neg_one)));
            __m256i rounded = _mm256_add_epi32(truncated, adjustment);
            rounded = _mm256_max_epi32(qmin, _mm256_min_epi32(qmax, rounded));
            const __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(rounded),
                    _mm256_extracti128_si256(rounded, 1));
            const __m128i q8 = _mm_packus_epi16(_mm_add_epi16(q16, _mm_set1_epi16(128)), zero);
            // Convert unsigned [1,255] bytes back to the signed Q8 bit pattern.
            const __m128i signed_q8 = _mm_sub_epi8(q8, _mm_set1_epi8(-128));
            const __m128i even = _mm_shuffle_epi8(signed_q8, even_mask);
            const __m128i odd = _mm_shuffle_epi8(signed_q8, odd_mask);
            const size_t pair_offset = base / 2;
            const uint32_t even_word = uint32_t(_mm_cvtsi128_si32(even));
            const uint32_t odd_word = uint32_t(_mm_cvtsi128_si32(odd));
            std::memcpy(q_even_odd + group * 32 + pair_offset, &even_word, sizeof(even_word));
            std::memcpy(q_even_odd + group * 32 + 16 + pair_offset, &odd_word, sizeof(odd_word));
        }
    }
}
#endif

inline bool quantize_query_128_avx2(const float * values, float scale, int8_t * q_even_odd) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!x86_avx2_available() || !(scale > 0.0f) || !std::isfinite(scale)) return false;
    quantize_query_128_avx2_impl(values, scale, q_even_odd);
    return true;
#else
    (void) values;
    (void) scale;
    (void) q_even_odd;
    return false;
#endif
}

#if defined(__aarch64__)
inline uint32x4_t quantize4_scaled_tree(float32x4_t value, const float * b) {
    const uint32x4_t c0 = vcgtq_f32(value, vdupq_n_f32(b[7]));
    const float32x4_t t1 = vbslq_f32(c0, vdupq_n_f32(b[11]), vdupq_n_f32(b[3]));
    const uint32x4_t c1 = vcgtq_f32(value, t1);
    const float32x4_t t2lo = vbslq_f32(c1, vdupq_n_f32(b[5]), vdupq_n_f32(b[1]));
    const float32x4_t t2hi = vbslq_f32(c1, vdupq_n_f32(b[13]), vdupq_n_f32(b[9]));
    const uint32x4_t c2 = vcgtq_f32(value, vbslq_f32(c0, t2hi, t2lo));
    const float32x4_t t3a = vbslq_f32(c2, vdupq_n_f32(b[2]), vdupq_n_f32(b[0]));
    const float32x4_t t3b = vbslq_f32(c2, vdupq_n_f32(b[6]), vdupq_n_f32(b[4]));
    const float32x4_t t3c = vbslq_f32(c2, vdupq_n_f32(b[10]), vdupq_n_f32(b[8]));
    const float32x4_t t3d = vbslq_f32(c2, vdupq_n_f32(b[14]), vdupq_n_f32(b[12]));
    const float32x4_t t3lo = vbslq_f32(c1, t3b, t3a);
    const float32x4_t t3hi = vbslq_f32(c1, t3d, t3c);
    const uint32x4_t c3 = vcgtq_f32(value, vbslq_f32(c0, t3hi, t3lo));
    uint32x4_t code = vandq_u32(c0, vdupq_n_u32(8));
    code = vorrq_u32(code, vandq_u32(c1, vdupq_n_u32(4)));
    code = vorrq_u32(code, vandq_u32(c2, vdupq_n_u32(2)));
    return vorrq_u32(code, vandq_u32(c3, vdupq_n_u32(1)));
}

inline uint32x4_t quantize4_scaled_symmetric_tree(float32x4_t value,
                                                   const float * positive,
                                                   const float * negative) {
    const float32x4_t magnitude = vabsq_f32(value);
    const uint32x4_t is_negative = vcltq_f32(value, vdupq_n_f32(0.0f));
    const uint32x4_t is_positive = vcgtq_f32(value, vdupq_n_f32(0.0f));

    const float32x4_t t0 = vbslq_f32(is_negative,
        vdupq_n_f32(negative[3]), vdupq_n_f32(positive[3]));
    const uint32x4_t c0 = vcgtq_f32(magnitude, t0);

    const float32x4_t p1 = vbslq_f32(c0, vdupq_n_f32(positive[5]), vdupq_n_f32(positive[1]));
    const float32x4_t n1 = vbslq_f32(c0, vdupq_n_f32(negative[5]), vdupq_n_f32(negative[1]));
    const uint32x4_t c1 = vcgtq_f32(magnitude, vbslq_f32(is_negative, n1, p1));

    const float32x4_t p2lo = vbslq_f32(c1, vdupq_n_f32(positive[2]), vdupq_n_f32(positive[0]));
    const float32x4_t p2hi = vbslq_f32(c1, vdupq_n_f32(positive[6]), vdupq_n_f32(positive[4]));
    const float32x4_t n2lo = vbslq_f32(c1, vdupq_n_f32(negative[2]), vdupq_n_f32(negative[0]));
    const float32x4_t n2hi = vbslq_f32(c1, vdupq_n_f32(negative[6]), vdupq_n_f32(negative[4]));
    const float32x4_t p2 = vbslq_f32(c0, p2hi, p2lo);
    const float32x4_t n2 = vbslq_f32(c0, n2hi, n2lo);
    const uint32x4_t c2 = vcgtq_f32(magnitude, vbslq_f32(is_negative, n2, p2));

    uint32x4_t magnitude_code = vandq_u32(c0, vdupq_n_u32(4));
    magnitude_code = vorrq_u32(magnitude_code, vandq_u32(c1, vdupq_n_u32(2)));
    magnitude_code = vorrq_u32(magnitude_code, vandq_u32(c2, vdupq_n_u32(1)));
    const uint32x4_t negative_code = vsubq_u32(vdupq_n_u32(7), magnitude_code);
    const uint32x4_t positive_code = vaddq_u32(vdupq_n_u32(8), magnitude_code);
    uint32x4_t code = vbslq_u32(is_negative, negative_code, positive_code);
    const uint32x4_t is_zero = vmvnq_u32(vorrq_u32(is_negative, is_positive));
    code = vbslq_u32(is_zero, vdupq_n_u32(7), code);
    const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(value, value));
    return vbslq_u32(is_nan, vdupq_n_u32(0), code);
}
#endif

inline void quantize_pack_128_scaled_tree(const float * values, uint8_t * packed,
                                          const float * scaled_boundaries) {
#if defined(__aarch64__)
    for (size_t i = 0; i < kDim; i += 8) {
        const uint32x4_t c0 = quantize4_scaled_tree(vld1q_f32(values + i), scaled_boundaries);
        const uint32x4_t c1 = quantize4_scaled_tree(vld1q_f32(values + i + 4), scaled_boundaries);
        const uint16x4_t c0_16 = vmovn_u32(c0);
        const uint16x4_t c1_16 = vmovn_u32(c1);
        const uint8x8_t codes = vmovn_u16(vcombine_u16(c0_16, c1_16));
        const uint8x8_t even = vuzp1_u8(codes, codes);
        const uint8x8_t odd = vuzp2_u8(codes, codes);
        const uint8x8_t result = vorr_u8(even, vshl_n_u8(odd, 4));
        const uint32_t word = vget_lane_u32(vreinterpret_u32_u8(result), 0);
        std::memcpy(packed + i / 2, &word, sizeof(word));
    }
#else
    for (size_t i = 0; i < kDim; i += 2) {
        const uint8_t lo = quantize_scaled(values[i], scaled_boundaries);
        const uint8_t hi = quantize_scaled(values[i + 1], scaled_boundaries);
        packed[i / 2] = uint8_t(lo | (hi << 4));
    }
#endif
}

inline void quantize_pack_128_scaled_symmetric_tree(const float * values, uint8_t * packed,
                                                    const float * positive_boundaries,
                                                    const float * negative_boundaries) {
#if defined(__aarch64__)
    for (size_t i = 0; i < kDim; i += 8) {
        const uint32x4_t c0 = quantize4_scaled_symmetric_tree(
            vld1q_f32(values + i), positive_boundaries, negative_boundaries);
        const uint32x4_t c1 = quantize4_scaled_symmetric_tree(
            vld1q_f32(values + i + 4), positive_boundaries, negative_boundaries);
        const uint16x4_t c0_16 = vmovn_u32(c0);
        const uint16x4_t c1_16 = vmovn_u32(c1);
        const uint8x8_t codes = vmovn_u16(vcombine_u16(c0_16, c1_16));
        const uint8x8_t even = vuzp1_u8(codes, codes);
        const uint8x8_t odd = vuzp2_u8(codes, codes);
        const uint8x8_t result = vorr_u8(even, vshl_n_u8(odd, 4));
        const uint32_t word = vget_lane_u32(vreinterpret_u32_u8(result), 0);
        std::memcpy(packed + i / 2, &word, sizeof(word));
    }
#else
    for (size_t i = 0; i < kDim; i += 2) {
        auto quantize_one = [&](float value) {
            if (std::isnan(value)) return uint8_t(0);
            const bool negative = value < 0.0f;
            const float magnitude = std::fabs(value);
            const float * boundaries = negative ? negative_boundaries : positive_boundaries;
            uint8_t crossed = 0;
            while (crossed < 7 && magnitude > boundaries[crossed]) ++crossed;
            if (negative) return uint8_t(7 - crossed);
            return value > 0.0f ? uint8_t(8 + crossed) : uint8_t(7);
        };
        const uint8_t lo = quantize_one(values[i]);
        const uint8_t hi = quantize_one(values[i + 1]);
        packed[i / 2] = uint8_t(lo | (hi << 4));
    }
#endif
}

inline bool has_symmetric_boundaries(const Codebook16 & codebook) {
    if (codebook.boundaries[7] != 0.0f) return false;
    for (size_t i = 0; i < 7; ++i) {
        if (codebook.boundaries[i] != -codebook.boundaries[14 - i]) return false;
    }
    return true;
}

inline void encode_vector_unscaled_impl(const float * input, uint8_t * packed,
                                        uint16_t & norm_half, const Codebook16 & codebook,
                                        uint64_t seed, unsigned bucketizer) {
    std::array<float, kDim> transformed;
    const double norm_sq = copy_sign_and_norm(input, transformed, seed);
    const float norm = float(std::sqrt(norm_sq));
    norm_half = float_to_half(norm);
    if (norm == 0.0f) {
        std::fill(packed, packed + kDim / 2, uint8_t(0));
        return;
    }
    hadamard_unnormalized(transformed);
    std::array<float, 15> scaled_boundaries;
    for (size_t i = 0; i < scaled_boundaries.size(); ++i) {
        scaled_boundaries[i] = codebook.boundaries[i] * norm;
    }
    if (bucketizer == 1) {
        quantize_pack_128_scaled_tree(transformed.data(), packed, scaled_boundaries.data());
    } else if (bucketizer == 2 && has_symmetric_boundaries(codebook)) {
        std::array<float, 7> positive_boundaries{}, negative_boundaries{};
        for (size_t i = 0; i < 7; ++i) {
            positive_boundaries[i] = scaled_boundaries[8 + i];
            const float negative_magnitude = -scaled_boundaries[6 - i];
            negative_boundaries[i] = std::nextafter(negative_magnitude, -INFINITY);
        }
        quantize_pack_128_scaled_symmetric_tree(transformed.data(), packed,
            positive_boundaries.data(), negative_boundaries.data());
    } else if (bucketizer == 3 && quantize_pack_128_scaled_avx2(
            transformed.data(), packed, scaled_boundaries.data())) {
        // The AVX2 bucketizer is exact and only handles the final code search.
    } else {
        quantize_pack_128_scaled(transformed.data(), packed, scaled_boundaries.data());
    }
}

inline void encode_vector_unscaled(const float * input, uint8_t * packed, uint16_t & norm_half,
                                   const Codebook16 & codebook, uint64_t seed = kRotationSeed) {
    encode_vector_unscaled_impl(input, packed, norm_half, codebook, seed, 0);
}

inline void encode_vector_unscaled_tree(const float * input, uint8_t * packed, uint16_t & norm_half,
                                        const Codebook16 & codebook, uint64_t seed = kRotationSeed) {
    encode_vector_unscaled_impl(input, packed, norm_half, codebook, seed, 1);
}

inline void encode_vector_unscaled_symmetric_tree(const float * input, uint8_t * packed,
                                                  uint16_t & norm_half,
                                                  const Codebook16 & codebook,
                                                  uint64_t seed = kRotationSeed) {
    encode_vector_unscaled_impl(input, packed, norm_half, codebook, seed, 2);
}

inline void encode_vector_unscaled_avx2(const float * input, uint8_t * packed,
                                        uint16_t & norm_half, const Codebook16 & codebook,
                                        uint64_t seed = kRotationSeed) {
    encode_vector_unscaled_impl(input, packed, norm_half, codebook, seed, 3);
}

} // namespace turboquant_kv

#undef TURBOQUANT_TQ4_TARGET_AVX2
