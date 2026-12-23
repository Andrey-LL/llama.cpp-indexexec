// Standalone Ice Lake AVX-512 Q2 benchmark. It does not modify ggml/runtime.
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static constexpr size_t BLOCK_WEIGHTS = 64;

struct Dataset {
    size_t blocks;
    std::vector<uint8_t> packed;
    std::vector<uint8_t> b0;
    std::vector<uint8_t> b1x2;
    std::vector<uint16_t> mask0;
    std::vector<uint16_t> mask1;
    std::vector<int8_t> expanded;
    std::vector<int8_t> activations;
};

struct GemvDataset {
    size_t rows;
    size_t k;
    std::vector<uint16_t> mask0;
    std::vector<uint16_t> mask1;
    std::vector<int8_t> expanded;
    std::vector<int8_t> activations;
};

static Dataset make_dataset(size_t mib) {
    Dataset d;
    d.blocks = std::max<size_t>(1, (mib << 20) / (16 + 64 + 64 + 64));
    d.packed.resize(d.blocks * 16);
    d.b0.resize(d.blocks * 64);
    d.b1x2.resize(d.blocks * 64);
    d.mask0.resize(d.blocks * 4);
    d.mask1.resize(d.blocks * 4);
    d.expanded.resize(d.blocks * 64);
    d.activations.resize(d.blocks * 64);
    std::mt19937 rng(0x5126700u);
    for (size_t block = 0; block < d.blocks; ++block) {
        for (size_t i = 0; i < 64; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng() & 3u);
            d.packed[block * 16 + i / 4] |= static_cast<uint8_t>(code << ((i % 4) * 2));
            d.b0[block * 64 + i] = code & 1u;
            d.b1x2[block * 64 + i] = static_cast<uint8_t>(((code >> 1) & 1u) * 2u);
            d.mask0[block * 4 + i / 16] |= static_cast<uint16_t>((code & 1u) << (i % 16));
            d.mask1[block * 4 + i / 16] |= static_cast<uint16_t>(((code >> 1) & 1u) << (i % 16));
            d.expanded[block * 64 + i] = static_cast<int8_t>(code) - 1;
            d.activations[block * 64 + i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    return d;
}

static GemvDataset make_gemv_dataset(size_t rows, size_t k) {
    GemvDataset d{ rows, k, {}, {}, {}, {} };
    const size_t groups16 = k / 16;
    d.mask0.resize(rows * groups16);
    d.mask1.resize(rows * groups16);
    d.expanded.resize(rows * k);
    d.activations.resize(k);
    std::mt19937 rng(0x47454d56u);
    for (size_t i = 0; i < k; ++i) {
        d.activations[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < k; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng() & 3u);
            d.mask0[row * groups16 + i / 16] |= static_cast<uint16_t>((code & 1u) << (i % 16));
            d.mask1[row * groups16 + i / 16] |= static_cast<uint16_t>(((code >> 1) & 1u) << (i % 16));
            d.expanded[row * k + i] = static_cast<int8_t>(code) - 1;
        }
    }
    return d;
}

static int32_t gemv_mask32_scalar(const GemvDataset & d, size_t begin, size_t end) {
    const size_t groups16 = d.k / 16;
    int32_t total = 0;
    for (size_t row = begin; row < end; ++row) {
        int32_t sum = 0;
        for (size_t i = 0; i < d.k; ++i) {
            const uint16_t bit = static_cast<uint16_t>(1u << (i % 16));
            const uint8_t b0 = (d.mask0[row * groups16 + i / 16] & bit) != 0;
            const uint8_t b1 = (d.mask1[row * groups16 + i / 16] & bit) != 0;
            sum += (static_cast<int32_t>(b0) + 2 * static_cast<int32_t>(b1) - 1) * d.activations[i];
        }
        total += sum;
    }
    return total;
}

static int32_t gemv_expanded_avx512(const GemvDataset & d, size_t begin, size_t end) {
    int32_t total = 0;
    for (size_t row = begin; row < end; ++row) {
        int32_t sum = 0;
        const int8_t * q = d.expanded.data() + row * d.k;
        for (size_t i = 0; i < d.k; i += 32) {
            const __m256i q8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + i));
            const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d.activations.data() + i));
            sum += _mm512_reduce_add_epi32(_mm512_madd_epi16(_mm512_cvtepi8_epi16(q8), _mm512_cvtepi8_epi16(a8)));
        }
        total += sum;
    }
    return total;
}

static int32_t gemv_mask32_avx512(const GemvDataset & d, size_t begin, size_t end) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    const size_t groups16 = d.k / 16;
    int32_t total = 0;
    for (size_t row = begin; row < end; ++row) {
        int32_t sum = 0;
        const uint16_t * m0 = d.mask0.data() + row * groups16;
        const uint16_t * m1 = d.mask1.data() + row * groups16;
        for (size_t group = 0; group < groups16; group += 2) {
            const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d.activations.data() + group * 16));
            const __m512i a16 = _mm512_cvtepi8_epi16(a8);
            const __mmask32 km0 = static_cast<__mmask32>(m0[group]) | (static_cast<__mmask32>(m0[group + 1]) << 16);
            const __mmask32 km1 = static_cast<__mmask32>(m1[group]) | (static_cast<__mmask32>(m1[group + 1]) << 16);
            const __m512i selected = _mm512_add_epi16(_mm512_maskz_mov_epi16(km0, a16),
                                                       _mm512_maskz_mov_epi16(km1, _mm512_add_epi16(a16, a16)));
            sum += _mm512_reduce_add_epi32(_mm512_sub_epi32(_mm512_madd_epi16(selected, ones16),
                                                             _mm512_madd_epi16(a16, ones16)));
        }
        total += sum;
    }
    return total;
}

using GemvKernel = int32_t (*)(const GemvDataset &, size_t, size_t);

struct GemvResult {
    double seconds;
    int64_t rows_processed;
    int64_t checksum;
};

static GemvResult run_gemv(const GemvDataset & d, GemvKernel kernel, int threads, double seconds) {
    std::atomic<bool> stop{false};
    std::atomic<int64_t> rows_processed{0};
    std::atomic<int64_t> sums{0};
    std::vector<std::thread> workers;
    const auto started = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t begin = d.rows * static_cast<size_t>(t) / threads;
            const size_t end = d.rows * static_cast<size_t>(t + 1) / threads;
            int64_t p = 0;
            int64_t sum = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                sum += kernel(d, begin, end);
                ++p;
            }
            rows_processed.fetch_add(p * static_cast<int64_t>(end - begin), std::memory_order_relaxed);
            sums.fetch_add(sum, std::memory_order_relaxed);
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto & worker : workers) worker.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return { elapsed, rows_processed.load(), sums.load() };
}

static int32_t scalar(const Dataset & d, size_t begin, size_t end) {
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const uint8_t * q = d.packed.data() + block * 16;
        const int8_t * a = d.activations.data() + block * 64;
        for (size_t i = 0; i < 64; ++i) total += (static_cast<int32_t>((q[i / 4] >> ((i % 4) * 2)) & 3) - 1) * a[i];
    }
    return total;
}

static int32_t expanded_avx512(const Dataset & d, size_t begin, size_t end) {
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const int8_t * q = d.expanded.data() + block * 64;
        const int8_t * a = d.activations.data() + block * 64;
        const __m256i ql = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
        const __m256i qh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q + 32));
        const __m256i al = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a));
        const __m256i ah = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + 32));
        const __m512i pl = _mm512_madd_epi16(_mm512_cvtepi8_epi16(ql), _mm512_cvtepi8_epi16(al));
        const __m512i ph = _mm512_madd_epi16(_mm512_cvtepi8_epi16(qh), _mm512_cvtepi8_epi16(ah));
        total += _mm512_reduce_add_epi32(pl);
        total += _mm512_reduce_add_epi32(ph);
    }
    return total;
}

static int32_t bitplane_avx512(const Dataset & d, size_t begin, size_t end) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const __m512i b0 = _mm512_loadu_si512(d.b0.data() + block * 64);
        const __m512i b1x2 = _mm512_loadu_si512(d.b1x2.data() + block * 64);
        const __m512i a = _mm512_loadu_si512(d.activations.data() + block * 64);
        const __m512i bits16 = _mm512_add_epi16(_mm512_maddubs_epi16(b0, a), _mm512_maddubs_epi16(b1x2, a));
        const __m512i bits32 = _mm512_madd_epi16(bits16, ones16);

        // Turn adjacent activation pairs into four-value sums without leaving
        // the vector path. The high half is selected into lanes 8..15.
        const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14);
        const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15);
        const __m512i one = _mm512_set1_epi16(1);
        const __m512i al16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(a));
        const __m512i ah16 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(a, 1));
        const __m512i al_pair = _mm512_madd_epi16(al16, one);
        const __m512i ah_pair = _mm512_madd_epi16(ah16, one);
        const __m512i al4 = _mm512_add_epi32(_mm512_permutexvar_epi32(idx_even, al_pair), _mm512_permutexvar_epi32(idx_odd, al_pair));
        const __m512i ah4 = _mm512_add_epi32(_mm512_permutexvar_epi32(idx_even, ah_pair), _mm512_permutexvar_epi32(idx_odd, ah_pair));
        const __m512i base32 = _mm512_mask_blend_epi32(0xff00, al4, ah4);
        total += _mm512_reduce_add_epi32(_mm512_sub_epi32(bits32, base32));
    }
    return total;
}

static int32_t bitplane_vnni_avx512(const Dataset & d, size_t begin, size_t end) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const __m512i b0 = _mm512_loadu_si512(d.b0.data() + block * 64);
        const __m512i b1x2 = _mm512_loadu_si512(d.b1x2.data() + block * 64);
        const __m512i a = _mm512_loadu_si512(d.activations.data() + block * 64);
        // Ice Lake VNNI: unsigned byte * signed byte, four products per int32.
        const __m512i bits32 = _mm512_add_epi32(
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), b0, a),
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), b1x2, a));
        const __m512i al16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(a));
        const __m512i ah16 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(a, 1));
        const __m512i al_pair = _mm512_madd_epi16(al16, ones16);
        const __m512i ah_pair = _mm512_madd_epi16(ah16, ones16);
        const __m512i al4 = _mm512_add_epi32(_mm512_permutexvar_epi32(idx_even, al_pair), _mm512_permutexvar_epi32(idx_odd, al_pair));
        const __m512i ah4 = _mm512_add_epi32(_mm512_permutexvar_epi32(idx_even, ah_pair), _mm512_permutexvar_epi32(idx_odd, ah_pair));
        const __m512i base32 = _mm512_mask_blend_epi32(0xff00, al4, ah4);
        total += _mm512_reduce_add_epi32(_mm512_sub_epi32(bits32, base32));
    }
    return total;
}

static int32_t bitplane_mask16_avx512(const Dataset & d, size_t begin, size_t end) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        for (int group = 0; group < 4; ++group) {
            const __m128i a8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(d.activations.data() + block * 64 + group * 16));
            const __m256i a16 = _mm256_cvtepi8_epi16(a8);
            const __m256i twice = _mm256_add_epi16(a16, a16);
            const __m256i selected = _mm256_add_epi16(
                _mm256_maskz_mov_epi16(static_cast<__mmask16>(d.mask0[block * 4 + group]), a16),
                _mm256_maskz_mov_epi16(static_cast<__mmask16>(d.mask1[block * 4 + group]), twice));
            const __m256i result = _mm256_sub_epi32(_mm256_madd_epi16(selected, ones16),
                                                     _mm256_madd_epi16(a16, ones16));
            total += _mm256_extract_epi32(result, 0) + _mm256_extract_epi32(result, 1)
                  +  _mm256_extract_epi32(result, 2) + _mm256_extract_epi32(result, 3)
                  +  _mm256_extract_epi32(result, 4) + _mm256_extract_epi32(result, 5)
                  +  _mm256_extract_epi32(result, 6) + _mm256_extract_epi32(result, 7);
        }
    }
    return total;
}

static int32_t bitplane_mask32_avx512(const Dataset & d, size_t begin, size_t end) {
    const __m512i ones16 = _mm512_set1_epi16(1);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        for (int group = 0; group < 4; group += 2) {
            const __m256i a8 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(d.activations.data() + block * 64 + group * 16));
            const __m512i a16 = _mm512_cvtepi8_epi16(a8);
            const __mmask32 m0 = static_cast<__mmask32>(d.mask0[block * 4 + group])
                               | (static_cast<__mmask32>(d.mask0[block * 4 + group + 1]) << 16);
            const __mmask32 m1 = static_cast<__mmask32>(d.mask1[block * 4 + group])
                               | (static_cast<__mmask32>(d.mask1[block * 4 + group + 1]) << 16);
            const __m512i twice = _mm512_add_epi16(a16, a16);
            const __m512i selected = _mm512_add_epi16(_mm512_maskz_mov_epi16(m0, a16), _mm512_maskz_mov_epi16(m1, twice));
            total += _mm512_reduce_add_epi32(_mm512_sub_epi32(_mm512_madd_epi16(selected, ones16),
                                                               _mm512_madd_epi16(a16, ones16)));
        }
    }
    return total;
}

using Kernel = int32_t (*)(const Dataset &, size_t, size_t);

struct Result { double seconds; int64_t blocks_processed; int64_t checksum; };

static Result run(const Dataset & d, Kernel kernel, int threads, double seconds) {
    std::atomic<bool> stop{false};
    std::atomic<int64_t> blocks_processed{0};
    std::atomic<int64_t> sums{0};
    std::vector<std::thread> workers;
    const auto started = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t begin = d.blocks * static_cast<size_t>(t) / threads;
            const size_t end = d.blocks * static_cast<size_t>(t + 1) / threads;
            int64_t p = 0;
            int64_t sum = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                sum += kernel(d, begin, end);
                ++p;
            }
            blocks_processed.fetch_add(p * static_cast<int64_t>(end - begin), std::memory_order_relaxed);
            sums.fetch_add(sum, std::memory_order_relaxed);
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto & worker : workers) worker.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return { elapsed, blocks_processed.load(), sums.load() };
}

int main(int argc, char ** argv) {
    if (argc > 4 && std::strcmp(argv[4], "gemv") == 0) {
        const size_t rows = argc > 1 ? std::max<size_t>(256, std::strtoull(argv[1], nullptr, 0)) : 16384;
        const size_t k = argc > 2 ? std::max<size_t>(64, std::strtoull(argv[2], nullptr, 0)) : 4096;
        const int threads = argc > 3 ? std::max(1, std::atoi(argv[3])) : 4;
        const double seconds = argc > 5 ? std::max(0.2, std::atof(argv[5])) : 0.5;
        const GemvDataset d = make_gemv_dataset(rows, k);
        const int32_t ref = gemv_mask32_scalar(d, 0, std::min<size_t>(rows, 2));
        const int32_t got = gemv_mask32_avx512(d, 0, std::min<size_t>(rows, 2));
        std::printf("Q2 realistic GEMV, common activation vector\n");
        std::printf("rows=%zu k=%zu weights=%zu mask-bytes=%zu expanded-bytes=%zu threads=%d seconds=%.1f\n",
                    rows, k, rows * k, d.mask0.size() * sizeof(uint16_t) + d.mask1.size() * sizeof(uint16_t),
                    d.expanded.size(), threads, seconds);
        std::printf("correctness: scalar=%d mask32=%d %s\n", ref, got, ref == got ? "OK" : "FAIL");
        if (ref != got) return 3;
        const struct { const char * name; GemvKernel fn; } kernels[] = {
            { "expanded-avx512", gemv_expanded_avx512 },
            { "mask32-avx512", gemv_mask32_avx512 },
        };
        for (const auto & item : kernels) {
            const GemvResult r = run_gemv(d, item.fn, threads, seconds);
            const double gwps = static_cast<double>(r.rows_processed) * k / r.seconds / 1e9;
            std::printf("  %-18s %.2f Gweight/s rows=%lld checksum=%lld\n", item.name, gwps,
                        (long long) r.rows_processed, (long long) r.checksum);
        }
        return 0;
    }
    const size_t mib = argc > 1 ? std::max<size_t>(1, std::strtoull(argv[1], nullptr, 0)) : 128;
    const int threads = argc > 2 ? std::max(1, std::atoi(argv[2])) : 2;
    const double seconds = argc > 3 ? std::max(0.2, std::atof(argv[3])) : 1.0;
    const Dataset d = make_dataset(mib);
    const int32_t ref = scalar(d, 0, d.blocks);
    const int32_t bp = bitplane_avx512(d, 0, d.blocks);
    const int32_t ex = expanded_avx512(d, 0, d.blocks);
    std::printf("Q2 x86 AVX-512 standalone benchmark\n");
    std::printf("dataset=%zu MiB blocks=%zu weights=%zu threads=%d seconds=%.1f\n", mib, d.blocks, d.blocks * BLOCK_WEIGHTS, threads, seconds);
    std::printf("correctness: scalar=%d bitplane=%d expanded=%d %s\n", ref, bp, ex, (ref == bp && ref == ex) ? "OK" : "FAIL");
    if (ref != bp || ref != ex) return 3;
    const struct { const char * name; Kernel fn; } kernels[] = {
        { "packed-scalar", scalar },
        { "expanded-avx512", expanded_avx512 },
        { "bitplane-avx512", bitplane_avx512 },
        { "bitplane-vnni", bitplane_vnni_avx512 },
        { "bitplane-mask16", bitplane_mask16_avx512 },
        { "bitplane-mask32", bitplane_mask32_avx512 },
    };
    for (const auto & k : kernels) {
        const Result r = run(d, k.fn, threads, seconds);
        const double gwps = static_cast<double>(r.blocks_processed) * BLOCK_WEIGHTS / r.seconds / 1e9;
        std::printf("  %-18s %.2f Gweight/s blocks=%lld checksum=%lld\n", k.name, gwps, (long long) r.blocks_processed, (long long) r.checksum);
    }
    return 0;
}
