#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

struct Result { double seconds; uint64_t bytes; uint64_t checksum; };

static Result run(uint8_t * data, size_t bytes, int threads, double seconds) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_bytes{0};
    std::atomic<uint64_t> total_sum{0};
    std::vector<std::thread> workers;
    const auto started = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t begin = bytes * static_cast<size_t>(t) / threads;
            const size_t end = bytes * static_cast<size_t>(t + 1) / threads;
            uint64_t sum = 0;
            uint64_t nbytes = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                __m512i acc = _mm512_setzero_si512();
                for (size_t p = begin; p + 64 <= end; p += 64) {
                    acc = _mm512_add_epi64(acc, _mm512_loadu_si512(data + p));
                }
                alignas(64) uint64_t lanes[8];
                _mm512_store_si512(lanes, acc);
                for (int i = 0; i < 8; ++i) sum += lanes[i];
                nbytes += end - begin;
            }
            total_bytes.fetch_add(nbytes, std::memory_order_relaxed);
            total_sum.fetch_add(sum, std::memory_order_relaxed);
        });
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop.store(true, std::memory_order_relaxed);
    for (auto & worker : workers) worker.join();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return { elapsed, total_bytes.load(), total_sum.load() };
}

int main(int argc, char ** argv) {
    const size_t mib = argc > 1 ? std::max<size_t>(64, std::strtoull(argv[1], nullptr, 0)) : 512;
    const int threads = argc > 2 ? std::max(1, std::atoi(argv[2])) : 2;
    const double seconds = argc > 3 ? std::max(0.2, std::atof(argv[3])) : 0.5;
    const size_t bytes = mib << 20;
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i) data[i] = static_cast<uint8_t>((i * 1315423911u + 17u) >> 24);
    const Result r = run(data.data(), bytes, threads, seconds);
    std::printf("memory-read dataset=%zu MiB threads=%d: %.2f GB/s bytes=%llu checksum=%llu\n",
                mib, threads, static_cast<double>(r.bytes) / r.seconds / 1e9,
                (unsigned long long) r.bytes, (unsigned long long) r.checksum);
    return 0;
}
