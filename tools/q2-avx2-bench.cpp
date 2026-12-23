// Standalone Q2/AVX2 experiment. This intentionally does not modify ggml.
// It compares packed Q2 decoding with a bitplane layout on AVX2.

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  define NOMINMAX
#  include <windows.h>
#else
#  include <pthread.h>
#  include <sched.h>
#endif

static constexpr size_t BLOCK_WEIGHTS = 32;
static constexpr size_t DEFAULT_BYTES = 128ull << 20;

struct Dataset {
    size_t blocks = 0;
    std::vector<uint8_t> packed;
    std::vector<uint8_t> b0;
    std::vector<uint8_t> b1x2;
    std::vector<int8_t> expanded;
    std::vector<int8_t> activations;
};

static void pin_thread(uint64_t mask) {
    if (mask == 0) {
        return;
    }
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(mask));
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int cpu = 0; cpu < 64; ++cpu) {
        if (mask & (1ull << cpu)) {
            CPU_SET(cpu, &set);
        }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

static uint64_t parse_u64(const char * s, uint64_t fallback) {
    if (!s) return fallback;
    char * end = nullptr;
    const uint64_t v = std::strtoull(s, &end, 0);
    return end == s ? fallback : v;
}

static Dataset make_dataset(size_t bytes) {
    Dataset d;
    d.blocks = std::max<size_t>(1, bytes / (8 + 32 + 32 + 32));
    d.packed.resize(d.blocks * 8);
    d.b0.resize(d.blocks * 32);
    d.b1x2.resize(d.blocks * 32);
    d.expanded.resize(d.blocks * 32);
    d.activations.resize(d.blocks * 32);

    std::mt19937 rng(0x6700u);
    for (size_t block = 0; block < d.blocks; ++block) {
        for (size_t i = 0; i < 32; ++i) {
            const uint8_t code = static_cast<uint8_t>(rng() & 3u);
            d.packed[block * 8 + i / 4] |= static_cast<uint8_t>(code << ((i % 4) * 2));
            d.b0[block * 32 + i] = code & 1u;
            d.b1x2[block * 32 + i] = static_cast<uint8_t>(((code >> 1) & 1u) * 2u);
            d.expanded[block * 32 + i] = static_cast<int8_t>(code) - 1;
            d.activations[block * 32 + i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    return d;
}

static int32_t dot_packed_scalar(const Dataset & d, size_t begin, size_t end) {
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const uint8_t * q = d.packed.data() + block * 8;
        const int8_t * a = d.activations.data() + block * 32;
        int32_t sum = 0;
        for (size_t i = 0; i < 32; ++i) {
            const uint8_t code = (q[i / 4] >> ((i % 4) * 2)) & 3u;
            sum += (static_cast<int32_t>(code) - 1) * a[i];
        }
        total += sum;
    }
    return total;
}

static int32_t dot_expanded_avx2(const Dataset & d, size_t begin, size_t end) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const int8_t * q = d.expanded.data() + block * 32;
        const int8_t * a = d.activations.data() + block * 32;
        const __m128i q8l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q));
        const __m128i q8h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 16));
        const __m128i a8l = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a));
        const __m128i a8h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + 16));
        const __m256i prod_l = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q8l), _mm256_cvtepi8_epi16(a8l));
        const __m256i prod_h = _mm256_madd_epi16(_mm256_cvtepi8_epi16(q8h), _mm256_cvtepi8_epi16(a8h));
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), prod_l);
        for (int i = 0; i < 8; ++i) total += lanes[i];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), prod_h);
        for (int i = 0; i < 8; ++i) total += lanes[i];
    }
    return total;
}

static int32_t dot_bitplane_avx2(const Dataset & d, size_t begin, size_t end) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    int32_t total = 0;
    for (size_t block = begin; block < end; ++block) {
        const uint8_t * b0 = d.b0.data() + block * 32;
        const uint8_t * b1x2 = d.b1x2.data() + block * 32;
        const int8_t * a = d.activations.data() + block * 32;
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0));
        const __m256i vb1x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b1x2));
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a));

        // b0 and b1x2 are unsigned 0/1 and 0/2; a is signed int8.
        // maddubs performs the bitplane contribution without weight multiply.
        const __m256i p0 = _mm256_maddubs_epi16(vb0, va);
        const __m256i p1 = _mm256_maddubs_epi16(vb1x2, va);
        const __m256i bits16 = _mm256_add_epi16(p0, p1);
        const __m256i bits32 = _mm256_madd_epi16(bits16, ones16);

        const __m128i al = _mm256_castsi256_si128(va);
        const __m128i ah = _mm256_extracti128_si256(va, 1);
        const __m256i base_l_pair = _mm256_madd_epi16(_mm256_cvtepi8_epi16(al), ones16);
        const __m256i base_h_pair = _mm256_madd_epi16(_mm256_cvtepi8_epi16(ah), ones16);
        alignas(32) int32_t b[8];
        alignas(32) int32_t bh[8];
        alignas(32) int32_t bits[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(b), base_l_pair);
        _mm256_store_si256(reinterpret_cast<__m256i *>(bh), base_h_pair);
        _mm256_store_si256(reinterpret_cast<__m256i *>(bits), bits32);
        // Each bits32 lane covers four activation bytes; reduce the matching
        // two base pairs explicitly while validating the kernel math.
        total += bits[0] - (b[0] + b[1]);
        total += bits[1] - (b[2] + b[3]);
        total += bits[2] - (b[4] + b[5]);
        total += bits[3] - (b[6] + b[7]);
        total += bits[4] - (bh[0] + bh[1]);
        total += bits[5] - (bh[2] + bh[3]);
        total += bits[6] - (bh[4] + bh[5]);
        total += bits[7] - (bh[6] + bh[7]);
    }
    return total;
}

using Kernel = int32_t (*)(const Dataset &, size_t, size_t);

struct RunResult { double seconds; int64_t passes; int32_t checksum; };

static RunResult run_kernel(const Dataset & d, Kernel kernel, int threads, uint64_t affinity, double seconds) {
    std::atomic<bool> stop{false};
    std::atomic<int64_t> passes{0};
    std::atomic<int64_t> checksum{0};
    std::vector<std::thread> workers;
    const auto start = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            pin_thread(affinity ? (affinity << t) : 0);
            const size_t begin = d.blocks * static_cast<size_t>(t) / threads;
            const size_t end = d.blocks * static_cast<size_t>(t + 1) / threads;
            int64_t local_passes = 0;
            int64_t local_sum = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                local_sum += kernel(d, begin, end);
                ++local_passes;
            }
            passes.fetch_add(local_passes, std::memory_order_relaxed);
            checksum.fetch_add(local_sum, std::memory_order_relaxed);
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto & worker : workers) worker.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return { elapsed, passes.load(), static_cast<int32_t>(checksum.load()) };
}

static void print_result(const char * name, const RunResult & r, size_t blocks, int threads) {
    const double weight_rate = static_cast<double>(r.passes) * blocks * BLOCK_WEIGHTS / r.seconds / 1e9;
    std::printf("  %-16s %.2f Gweight/s passes=%lld checksum=%d threads=%d\n",
                name, weight_rate, static_cast<long long>(r.passes), r.checksum, threads);
}

int main(int argc, char ** argv) {
    size_t bytes = DEFAULT_BYTES;
    int threads = 1;
    double seconds = 2.0;
    uint64_t affinity = 0;
    if (argc > 1) bytes = static_cast<size_t>(parse_u64(argv[1], DEFAULT_BYTES));
    if (argc > 2) threads = std::max(1, std::atoi(argv[2]));
    if (argc > 3) seconds = std::max(0.2, std::atof(argv[3]));
    if (argc > 4) affinity = parse_u64(argv[4], 0);

#if defined(__GNUC__) && !defined(_MSC_VER)
    if (!__builtin_cpu_supports("avx2")) {
        std::fprintf(stderr, "AVX2 is not available on this CPU\n");
        return 2;
    }
#endif

    Dataset d = make_dataset(bytes);
    const int32_t ref = dot_packed_scalar(d, 0, d.blocks);
    const int32_t bp = dot_bitplane_avx2(d, 0, d.blocks);
    const int32_t ex = dot_expanded_avx2(d, 0, d.blocks);
    std::printf("Q2 AVX2 standalone benchmark\n");
    std::printf("dataset=%.1f MiB blocks=%zu weights=%zu threads=%d seconds=%.1f\n",
                static_cast<double>(bytes) / (1 << 20), d.blocks, d.blocks * BLOCK_WEIGHTS, threads, seconds);
    std::printf("correctness: scalar=%d bitplane=%d expanded=%d %s\n", ref, bp, ex, (ref == bp && ref == ex) ? "OK" : "FAIL");
    if (ref != bp || ref != ex) return 3;

    // Warm up and report one mode at a time. The dataset is much larger than LLC by default.
    const struct { const char * name; Kernel fn; } kernels[] = {
        { "packed-scalar", dot_packed_scalar },
        { "expanded-avx2", dot_expanded_avx2 },
        { "bitplane-avx2", dot_bitplane_avx2 },
    };
    for (const auto & k : kernels) {
        const RunResult r = run_kernel(d, k.fn, threads, affinity, seconds);
        print_result(k.name, r, d.blocks, threads);
    }
    std::printf("Note: this is a kernel/layout test, not an end-to-end llama benchmark.\n");
    return 0;
}
