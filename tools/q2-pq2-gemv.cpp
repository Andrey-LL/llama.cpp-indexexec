// Standalone PQ2-like GEMV probe.
// This models the existing PQ2_0 block shape: 128 weights, 2 bpw and one
// per-block scale. It intentionally does not modify the llama.cpp runtime.
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

struct Dataset {
    size_t rows;
    size_t k;
    size_t blocks;
    std::vector<uint16_t> mask0;
    std::vector<uint16_t> mask1;
    std::vector<int8_t> expanded;
    std::vector<float> scales;
    std::vector<int8_t> activations;
    std::vector<float> output;
};

static Dataset make_dataset(size_t rows, size_t k) {
    k = (k / 128) * 128;
    Dataset d{ rows, k, k / 128 };
    const size_t groups16 = k / 16;
    d.mask0.resize(rows * groups16);
    d.mask1.resize(rows * groups16);
    d.expanded.resize(rows * k);
    d.scales.resize(rows * d.blocks);
    d.activations.resize(k);
    d.output.resize(rows);

    for (size_t i = 0; i < k; ++i) {
        d.activations[i] = static_cast<int8_t>((static_cast<int>(i * 13 + 7) % 31) - 15);
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t b = 0; b < d.blocks; ++b) {
            d.scales[row * d.blocks + b] = 0.5f + 0.03125f * static_cast<float>((row + 3 * b) % 9);
        }
        for (size_t i = 0; i < k; ++i) {
            const uint8_t code = static_cast<uint8_t>((row * 17 + i * 13 + (i >> 5)) & 3);
            d.expanded[row * k + i] = static_cast<int8_t>(static_cast<int>(code) - 1);
            const size_t g = i / 16;
            const uint16_t bit = static_cast<uint16_t>(1u << (i & 15));
            if (code & 1) d.mask0[row * groups16 + g] |= bit;
            if (code & 2) d.mask1[row * groups16 + g] |= bit;
        }
    }
    return d;
}

static float scalar(const Dataset & d, size_t row) {
    int32_t block_sum = 0;
    float total = 0.0f;
    for (size_t b = 0; b < d.blocks; ++b) {
        block_sum = 0;
        for (size_t i = 0; i < 128; ++i) {
            const size_t pos = b * 128 + i;
            block_sum += static_cast<int32_t>(d.expanded[row * d.k + pos]) * d.activations[pos];
        }
        total += static_cast<float>(block_sum) * d.scales[row * d.blocks + b];
    }
    return total;
}

static inline int32_t reduce_mul_add(__m512i q16, __m512i a16) {
    return _mm512_reduce_add_epi32(_mm512_madd_epi16(q16, a16));
}

static float expanded_avx512(const Dataset & d, size_t row) {
    float total = 0.0f;
    const int8_t * q = d.expanded.data() + row * d.k;
    const __m256i ones = _mm256_set1_epi16(1);
    for (size_t b = 0; b < d.blocks; ++b) {
        int32_t sum = 0;
        const size_t base = b * 128;
        for (size_t i = 0; i < 128; i += 32) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + base + i));
            const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d.activations.data() + base + i));
            sum += reduce_mul_add(_mm512_cvtepi8_epi16(q8), _mm512_cvtepi8_epi16(a8));
            (void) ones;
        }
        total += static_cast<float>(sum) * d.scales[row * d.blocks + b];
    }
    return total;
}

static float mask32_avx512(const Dataset & d, size_t row) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    const size_t groups16 = d.k / 16;
    const uint16_t * m0 = d.mask0.data() + row * groups16;
    const uint16_t * m1 = d.mask1.data() + row * groups16;
    float total = 0.0f;
    for (size_t b = 0; b < d.blocks; ++b) {
        int32_t sum = 0;
        const size_t group_base = b * 8;
        const size_t act_base = b * 128;
        for (size_t group = 0; group < 8; group += 2) {
            const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d.activations.data() + act_base + group * 16));
            const __m512i a16 = _mm512_cvtepi8_epi16(a8);
            const __mmask32 km0 = static_cast<__mmask32>(m0[group_base + group])
                | (static_cast<__mmask32>(m0[group_base + group + 1]) << 16);
            const __mmask32 km1 = static_cast<__mmask32>(m1[group_base + group])
                | (static_cast<__mmask32>(m1[group_base + group + 1]) << 16);
            const __m512i selected = _mm512_add_epi16(
                _mm512_maskz_mov_epi16(km0, a16),
                _mm512_maskz_mov_epi16(km1, _mm512_add_epi16(a16, a16)));
            sum += _mm512_reduce_add_epi32(_mm512_sub_epi32(
                _mm512_madd_epi16(selected, ones16),
                _mm512_madd_epi16(a16, ones16)));
        }
        total += static_cast<float>(sum) * d.scales[row * d.blocks + b];
    }
    return total;
}

using Kernel = float (*)(const Dataset &, size_t);

struct Result {
    double seconds;
    int64_t rows;
    double checksum;
};

static Result run(const Dataset & d, Kernel kernel, int threads, double seconds) {
    std::atomic<bool> stop{ false };
    std::atomic<int64_t> rows{ 0 };
    std::atomic<double> checksum{ 0.0 };
    std::vector<std::thread> workers;
    const auto started = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t begin = d.rows * static_cast<size_t>(t) / threads;
            const size_t end = d.rows * static_cast<size_t>(t + 1) / threads;
            int64_t count = 0;
            double sum = 0.0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (size_t row = begin; row < end; ++row) {
                    const float value = kernel(d, row);
                    d.output[row] = value;
                    sum += value;
                }
                count += static_cast<int64_t>(end - begin);
            }
            rows.fetch_add(count, std::memory_order_relaxed);
            double old = checksum.load(std::memory_order_relaxed);
            while (!checksum.compare_exchange_weak(old, old + sum, std::memory_order_relaxed)) {}
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto & worker : workers) worker.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return { elapsed, rows.load(), checksum.load() };
}

int main(int argc, char ** argv) {
    const size_t rows = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 4096;
    const size_t k = argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 4096;
    const int threads = argc > 3 ? std::max(1, std::atoi(argv[3])) : 4;
    const double seconds = argc > 4 ? std::max(0.2, std::atof(argv[4])) : 0.5;
    const Dataset d = make_dataset(rows, k);
    const float ref = scalar(d, 0);
    const float got = mask32_avx512(d, 0);
    std::printf("PQ2-like realistic GEMV: 128 weights + per-block scale + float output\n");
    std::printf("shape=%zu x %zu blocks=%zu threads=%d seconds=%.1f mask=%.2f MiB expanded=%.2f MiB scales=%.2f MiB\n",
                d.rows, d.k, d.blocks, threads, seconds,
                d.mask0.size() * sizeof(uint16_t) * 2 / 1048576.0,
                d.expanded.size() / 1048576.0,
                d.scales.size() * sizeof(float) / 1048576.0);
    std::printf("correctness: scalar=%.6f mask32=%.6f %s\n", ref, got, std::fabs(ref - got) < 1e-4f ? "OK" : "FAIL");
    if (std::fabs(ref - got) >= 1e-4f) return 3;
    const struct { const char * name; Kernel fn; } kernels[] = {
        { "expanded-avx512", expanded_avx512 },
        { "mask32-avx512", mask32_avx512 },
    };
    for (const auto & item : kernels) {
        const Result r = run(d, item.fn, threads, seconds);
        const double gwps = static_cast<double>(r.rows) * d.k / r.seconds / 1e9;
        std::printf("  %-18s %.2f Gweight/s rows=%lld checksum=%.3f\n", item.name, gwps,
                    static_cast<long long>(r.rows), r.checksum);
    }
    return 0;
}
