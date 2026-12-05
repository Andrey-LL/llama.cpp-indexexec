#include "../src/llama-tq4-v-encoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>

namespace {

using namespace turboquant_kv;

bool same_bytes(const uint8_t * a, const uint8_t * b, size_t size) {
    return std::memcmp(a, b, size) == 0;
}

void query_reference(const float * values, float scale, int8_t * output) {
    for (size_t group = 0; group < 4; ++group) {
        for (size_t pair = 0; pair < 16; ++pair) {
            const long qe = std::lround(values[group * 32 + pair * 2] / scale);
            const long qo = std::lround(values[group * 32 + pair * 2 + 1] / scale);
            output[group * 32 + pair] = int8_t(std::max(-127L, std::min(127L, qe)));
            output[group * 32 + 16 + pair] = int8_t(std::max(-127L, std::min(127L, qo)));
        }
    }
}

bool test_bucketizer(std::mt19937 & rng) {
    std::uniform_real_distribution<float> value_dist(-100.0f, 100.0f);
    std::uniform_real_distribution<float> boundary_dist(-32.0f, 32.0f);
    std::array<float, kDim> values{};
    std::array<uint8_t, kDim / 2> scalar{}, avx2{};

    for (int trial = 0; trial < 10000; ++trial) {
        std::array<float, 15> boundaries{};
        for (float & boundary : boundaries) boundary = boundary_dist(rng);
        std::sort(boundaries.begin(), boundaries.end());
        for (float & value : values) value = value_dist(rng);
        if (!quantize_pack_128_scaled_avx2(values.data(), avx2.data(), boundaries.data())) {
            std::fprintf(stderr, "AVX2 unavailable\n");
            return false;
        }
        quantize_pack_128_scaled(values.data(), scalar.data(), boundaries.data());
        if (!same_bytes(scalar.data(), avx2.data(), scalar.size())) {
            std::fprintf(stderr, "bucketizer random mismatch at trial %d\n", trial);
            return false;
        }

        for (size_t boundary = 0; boundary < boundaries.size(); ++boundary) {
            values.fill(0.0f);
            values[boundary * 3 % kDim] = boundaries[boundary];
            values[(boundary * 3 + 1) % kDim] = std::nextafter(boundaries[boundary], -INFINITY);
            values[(boundary * 3 + 2) % kDim] = std::nextafter(boundaries[boundary], INFINITY);
            quantize_pack_128_scaled(values.data(), scalar.data(), boundaries.data());
            quantize_pack_128_scaled_avx2(values.data(), avx2.data(), boundaries.data());
            if (!same_bytes(scalar.data(), avx2.data(), scalar.size())) {
                std::fprintf(stderr, "bucketizer boundary mismatch at trial %d boundary %zu\n",
                        trial, boundary);
                return false;
            }
        }
    }

    values.fill(0.0f);
    values[0] = std::numeric_limits<float>::quiet_NaN();
    values[1] = INFINITY;
    values[2] = -INFINITY;
    quantize_pack_128_scaled(values.data(), scalar.data(), std::array<float, 15>{}.data());
    quantize_pack_128_scaled_avx2(values.data(), avx2.data(), std::array<float, 15>{}.data());
    if (!same_bytes(scalar.data(), avx2.data(), scalar.size())) {
        std::fprintf(stderr, "bucketizer special-value mismatch\n");
        return false;
    }

    return true;
}

bool test_full_encoder(std::mt19937 & rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const Codebook16 codebook = make_gaussian_lloyd_max();
    std::array<float, kDim> input{};
    std::array<uint8_t, kDim / 2> scalar{}, avx2{};
    for (int trial = 0; trial < 20000; ++trial) {
        for (float & value : input) value = normal(rng);
        uint16_t scalar_norm = 0, avx2_norm = 0;
        encode_vector_unscaled(input.data(), scalar.data(), scalar_norm, codebook);
        encode_vector_unscaled_avx2(input.data(), avx2.data(), avx2_norm, codebook);
        if (scalar_norm != avx2_norm || !same_bytes(scalar.data(), avx2.data(), scalar.size())) {
            std::fprintf(stderr, "full encoder mismatch at trial %d\n", trial);
            return false;
        }
    }
    return true;
}

bool test_query_quantizer(std::mt19937 & rng) {
    std::uniform_real_distribution<float> scale_dist(0.0001f, 10.0f);
    std::uniform_real_distribution<float> value_dist(-127.0f, 127.0f);
    std::array<float, kDim> values{};
    std::array<int8_t, kDim> scalar{}, avx2{};
    for (int trial = 0; trial < 50000; ++trial) {
        const float scale = scale_dist(rng);
        for (float & value : values) value = value_dist(rng) * scale;
        if (!quantize_query_128_avx2(values.data(), scale, avx2.data())) {
            std::fprintf(stderr, "AVX2 query quantizer unavailable\n");
            return false;
        }
        query_reference(values.data(), scale, scalar.data());
        if (!same_bytes(reinterpret_cast<const uint8_t *>(scalar.data()),
                        reinterpret_cast<const uint8_t *>(avx2.data()), scalar.size())) {
            std::fprintf(stderr, "query quantizer random mismatch at trial %d\n", trial);
            return false;
        }

        // Exercise positive and negative half-way values plus their adjacent FP32 values.
        for (int q = -126; q <= 126; ++q) {
            const float half = (float(q) + (q < 0 ? -0.5f : 0.5f)) * scale;
            values[size_t(q + 126) % kDim] = half;
            values[size_t(q + 127) % kDim] = std::nextafter(half, -INFINITY);
            values[size_t(q + 128) % kDim] = std::nextafter(half, INFINITY);
        }
        query_reference(values.data(), scale, scalar.data());
        quantize_query_128_avx2(values.data(), scale, avx2.data());
        if (!same_bytes(reinterpret_cast<const uint8_t *>(scalar.data()),
                        reinterpret_cast<const uint8_t *>(avx2.data()), scalar.size())) {
            std::fprintf(stderr, "query quantizer half-way mismatch at trial %d\n", trial);
            return false;
        }
    }
    return true;
}

void benchmark() {
    using clock = std::chrono::steady_clock;
    std::mt19937 rng(0x8173);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const Codebook16 codebook = make_gaussian_lloyd_max();
    std::array<float, kDim> input{}, values{};
    std::array<float, 15> boundaries{};
    std::array<uint8_t, kDim / 2> scalar_codes{}, avx_codes{};
    std::array<int8_t, kDim> scalar_q{}, avx_q{};
    for (float & x : input) x = normal(rng);
    for (float & x : values) x = normal(rng);
    for (size_t i = 0; i < boundaries.size(); ++i) boundaries[i] = float(i) - 7.0f;
    constexpr int iterations = 20000;
    constexpr size_t samples = 9;
    volatile uint64_t checksum = 0;

    auto measure = [&](auto && fn) {
        const auto start = clock::now();
        for (int i = 0; i < iterations; ++i) fn(i);
        const auto end = clock::now();
        return std::chrono::duration<double, std::nano>(end - start).count() / iterations;
    };

    struct timing_summary { double median, minimum, maximum; };
    auto summarize = [](std::array<double, samples> values) {
        std::sort(values.begin(), values.end());
        return timing_summary{values[values.size() / 2], values.front(), values.back()};
    };
    auto measure_pair = [&](auto && scalar_fn, auto && avx2_fn) {
        for (int i = 0; i < 1024; ++i) {
            scalar_fn(i);
            avx2_fn(i);
        }
        std::array<double, samples> scalar_times{}, avx2_times{};
        for (size_t sample = 0; sample < samples; ++sample) {
            if (sample & 1) {
                avx2_times[sample] = measure(avx2_fn);
                scalar_times[sample] = measure(scalar_fn);
            } else {
                scalar_times[sample] = measure(scalar_fn);
                avx2_times[sample] = measure(avx2_fn);
            }
        }
        return std::pair{summarize(scalar_times), summarize(avx2_times)};
    };

    const auto [scalar_bucket, avx2_bucket] = measure_pair([&](int) {
        quantize_pack_128_scaled(values.data(), scalar_codes.data(), boundaries.data());
        checksum += scalar_codes[0];
    }, [&](int) {
        quantize_pack_128_scaled_avx2(values.data(), avx_codes.data(), boundaries.data());
        checksum += avx_codes[0];
    });
    const auto [scalar_encode, avx2_encode] = measure_pair([&](int) {
        uint16_t norm = 0;
        encode_vector_unscaled(input.data(), scalar_codes.data(), norm, codebook);
        checksum += norm + scalar_codes[0];
    }, [&](int) {
        uint16_t norm = 0;
        encode_vector_unscaled_avx2(input.data(), avx_codes.data(), norm, codebook);
        checksum += norm + avx_codes[0];
    });
    const float scale = 0.25f;
    const auto [scalar_query, avx2_query] = measure_pair([&](int) {
        query_reference(values.data(), scale, scalar_q.data());
        checksum += uint8_t(scalar_q[0]);
    }, [&](int) {
        quantize_query_128_avx2(values.data(), scale, avx_q.data());
        checksum += uint8_t(avx_q[0]);
    });

    auto print_pair = [](const char * name, timing_summary scalar, timing_summary avx2) {
        std::printf("%s: scalar median %.1f ns [%.1f, %.1f], AVX2 median %.1f ns [%.1f, %.1f], speedup %.2fx\n",
                name, scalar.median, scalar.minimum, scalar.maximum,
                avx2.median, avx2.minimum, avx2.maximum, scalar.median / avx2.median);
    };
    print_pair("bucketizer", scalar_bucket, avx2_bucket);
    print_pair("full TQ4 encode", scalar_encode, avx2_encode);
    print_pair("Query quantize+layout", scalar_query, avx2_query);
    std::printf("checksum=%llu\n", static_cast<unsigned long long>(checksum));
}

} // namespace

int main(int argc, char ** argv) {
    if (!x86_avx2_available()) {
        std::puts("SKIP: AVX2 unavailable");
        return 0;
    }
    std::mt19937 rng(0x5a17c4d3u);
    if (!test_bucketizer(rng) || !test_full_encoder(rng) || !test_query_quantizer(rng)) return 1;
    std::puts("TQ4 AVX2 bucketizer and Query quantizer match scalar reference");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) benchmark();
    return 0;
}
