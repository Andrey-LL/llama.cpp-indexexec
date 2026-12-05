#include "q4k-runtime.h"

#include "ggml-cpu-impl.h"
#include "ggml-quants.h"
#include "idxexec/c_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct q4k_profile_counters {
    std::atomic<uint64_t> packed_ns{0}, packed_calls{0};
    std::atomic<uint64_t> prepare_ns{0}, prepare_calls{0};
    std::atomic<uint64_t> clear_ns{0}, leaf_ns{0}, leaf_calls{0};
    std::atomic<uint64_t> stage_prepare_ns{0}, stage_prepare_calls{0};
    std::atomic<uint64_t> stage_leaf_ns{0}, stage_leaf_calls{0};
    std::atomic<uint64_t> subgroup_work{0}, signed8_work{0}, biased8_work{0};
    std::atomic<uint64_t> middle_work{0}, word16_work{0};
};

struct q4k_interval_profile_counters {
    std::atomic<uint64_t> prepare_calls{0}, activation_blocks{0}, activation_values{0};
    std::atomic<uint64_t> signed8_values{0}, biased8_values{0}, quartets{0};
    std::atomic<uint64_t> byte_quartets{0};
    std::array<std::atomic<uint64_t>, 6> classes{};
    std::array<std::atomic<uint64_t>, 5> nonzero_interval_groups{};
};

struct q4k_layer_interval_counts {
    uint64_t calls = 0;
    uint64_t output_rows = 0;
    uint64_t quartets = 0;
    std::array<uint64_t, 6> classes{};
    std::array<uint64_t, 5> nonzero_interval_groups{};
};

q4k_profile_counters & profile_counters() {
    static q4k_profile_counters value;
    return value;
}

q4k_interval_profile_counters & interval_profile_counters() {
    static q4k_interval_profile_counters value;
    return value;
}

bool profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_Q4K_PROFILE");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool stage_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_Q4K_STAGE_PROFILE");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool interval_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_Q4K_INTERVAL_PROFILE");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool byte_bias_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_Q4K_BYTE_BIAS");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool interval_asm_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_Q4K_INTERVAL_ASM");
        return value && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

const char * runtime_q4k_consumer_name() {
    const uint32_t mode = interval_asm_enabled() ? IDXEXEC_V1_Q4K_ACTIVATION_INTERVAL :
            byte_bias_enabled() ? IDXEXEC_V1_Q4K_ACTIVATION_BYTE_BIAS :
                                  IDXEXEC_V1_Q4K_ACTIVATION_DIRECT;
    return idxexec_v1_q4k_kernel_name_v1(mode);
}

bool read_activation_profile(const void * workspace, size_t blocks,
        std::vector<int8_t> & codes, std::vector<uint8_t> & byte_group_masks) {
    if (blocks > SIZE_MAX / IDXEXEC_V1_Q4K_BLOCK_ITEMS ||
        blocks > SIZE_MAX / (IDXEXEC_V1_Q4K_BLOCK_ITEMS / 4)) return false;
    try {
        codes.resize(blocks * IDXEXEC_V1_Q4K_BLOCK_ITEMS);
        byte_group_masks.resize(blocks * (IDXEXEC_V1_Q4K_BLOCK_ITEMS / 4));
    } catch (...) {
        return false;
    }
    uint64_t workspace_bytes = 0, alignment_bytes = 0;
    if (idxexec_v1_q4k_query_activation_workspace_v1(blocks,
            &workspace_bytes, &alignment_bytes) != IDXEXEC_V1_SUCCESS) return false;
    (void)alignment_bytes;
    return idxexec_v1_q4k_read_activation_profile_v1(workspace, workspace_bytes, blocks,
            codes.data(), codes.size(), byte_group_masks.data(), byte_group_masks.size()) ==
            IDXEXEC_V1_SUCCESS;
}

void report_profile();

void ensure_profile_reporter() {
    static std::once_flag once;
    std::call_once(once, [] { std::atexit(report_profile); });
}

struct packed_matrix {
    const void * source = nullptr;
    std::string name;
    size_t rows = 0;
    size_t blocks = 0;
    size_t row_stride = 0;
    uint64_t sample = 0;
    std::vector<uint8_t> bytes;
};

std::mutex & cache_mutex() {
    static std::mutex value;
    return value;
}

std::unordered_map<const ggml_tensor *, std::shared_ptr<packed_matrix>> & cache() {
    static std::unordered_map<const ggml_tensor *, std::shared_ptr<packed_matrix>> value;
    return value;
}

std::mutex & interval_layers_mutex() {
    static auto * value = new std::mutex;
    return *value;
}

std::map<std::string, q4k_layer_interval_counts> & interval_layers() {
    // The atexit reporter runs after normal static destruction. Keep this
    // small profile-only map alive until process exit.
    static auto * value = new std::map<std::string, q4k_layer_interval_counts>;
    return *value;
}

void report_profile() {
    if (profile_enabled()) {
        const auto & p = profile_counters();
        std::fprintf(stderr,
            "[q4k-profile] pack=%llu calls/%llu ms; activation-LUT=%llu calls/%llu ms; "
            "output-clear=%llu ms; AVX2-consumer=%llu calls/%llu thread-summed-ms; "
            "activation-group-work=%llu signed8<=8=%llu biased8<=17=%llu range9..17=%llu word16>17=%llu\n",
            (unsigned long long) p.packed_calls.load(),
            (unsigned long long) p.packed_ns.load() / 1000000,
            (unsigned long long) p.prepare_calls.load(),
            (unsigned long long) p.prepare_ns.load() / 1000000,
            (unsigned long long) p.clear_ns.load() / 1000000,
            (unsigned long long) p.leaf_calls.load(),
            (unsigned long long) p.leaf_ns.load() / 1000000,
            (unsigned long long) p.subgroup_work.load(),
            (unsigned long long) p.signed8_work.load(),
            (unsigned long long) p.biased8_work.load(),
            (unsigned long long) p.middle_work.load(),
            (unsigned long long) p.word16_work.load());
    }

    if (stage_profile_enabled()) {
        const auto & p = profile_counters();
        std::fprintf(stderr, "[q4k-stage] activation-prepare=%llu calls/%llu ms; consumer-leaf=%llu calls/%llu thread-summed-ms\n",
                (unsigned long long) p.stage_prepare_calls.load(std::memory_order_relaxed),
                (unsigned long long) p.stage_prepare_ns.load(std::memory_order_relaxed) / 1000000,
                (unsigned long long) p.stage_leaf_calls.load(std::memory_order_relaxed),
                (unsigned long long) p.stage_leaf_ns.load(std::memory_order_relaxed) / 1000000);
    }

    if (interval_profile_enabled()) {
        static const char * labels[] = {"all_h_zero", "same_h_nonzero", "3+1", "2+2", "2+1+1", "all_distinct"};
        const auto & p = interval_profile_counters();
        const uint64_t total = p.quartets.load(std::memory_order_relaxed);
        const uint64_t byte_quartets = p.byte_quartets.load(std::memory_order_relaxed);
        std::fprintf(stderr, "[q4k-interval] activation-prepares=%llu q8-blocks=%llu values=%llu signed8-fit=%llu(%.4f%%) biased-u8-fit=%llu(%.4f%%) quartets=%llu all-four-byte-quartets=%llu(%.4f%%)",
                (unsigned long long) p.prepare_calls.load(std::memory_order_relaxed),
                (unsigned long long) p.activation_blocks.load(std::memory_order_relaxed),
                (unsigned long long) p.activation_values.load(std::memory_order_relaxed),
                (unsigned long long) p.signed8_values.load(std::memory_order_relaxed),
                p.activation_values.load(std::memory_order_relaxed) ?
                    100.0 * double(p.signed8_values.load(std::memory_order_relaxed)) /
                        double(p.activation_values.load(std::memory_order_relaxed)) : 0.0,
                (unsigned long long) p.biased8_values.load(std::memory_order_relaxed),
                p.activation_values.load(std::memory_order_relaxed) ?
                    100.0 * double(p.biased8_values.load(std::memory_order_relaxed)) /
                        double(p.activation_values.load(std::memory_order_relaxed)) : 0.0,
                (unsigned long long) total,
                (unsigned long long) byte_quartets,
                total ? 100.0 * double(byte_quartets) / double(total) : 0.0);
        for (size_t i = 0; i < p.classes.size(); ++i) {
            const uint64_t count = p.classes[i].load(std::memory_order_relaxed);
            std::fprintf(stderr, " %s=%llu(%.4f%%)", labels[i],
                    (unsigned long long) count, total ? 100.0 * double(count) / double(total) : 0.0);
        }
        std::fputs(" nonzero-h-groups=", stderr);
        for (size_t i = 0; i < p.nonzero_interval_groups.size(); ++i) {
            const uint64_t count = p.nonzero_interval_groups[i].load(std::memory_order_relaxed);
            std::fprintf(stderr, "%s%zu:%llu(%.4f%%)", i ? "," : "",
                    i, (unsigned long long) count,
                    total ? 100.0 * double(count) / double(total) : 0.0);
        }
        std::fputc('\n', stderr);

        const char * path = std::getenv("GGML_CPU_Q4K_INTERVAL_PROFILE_PATH");
        if (path && path[0]) {
            std::ofstream out(path, std::ios::out | std::ios::trunc);
            if (out) {
                out << "tensor,calls,output_rows,quartets,all_h_zero,same_h_nonzero,3+1,2+2,2+1+1,all_distinct,"
                       "nonzero_h_groups_0,nonzero_h_groups_1,nonzero_h_groups_2,nonzero_h_groups_3,nonzero_h_groups_4\n";
                std::lock_guard<std::mutex> lock(interval_layers_mutex());
                for (const auto & entry : interval_layers()) {
                    out << '"';
                    for (char c : entry.first) {
                        if (c == '"') out << '"';
                        out << c;
                    }
                    const auto & counts = entry.second;
                    out << "\"," << counts.calls << ',' << counts.output_rows << ',' << counts.quartets;
                    for (const uint64_t count : counts.classes) out << ',' << count;
                    for (const uint64_t count : counts.nonzero_interval_groups) out << ',' << count;
                    out << '\n';
                }
            } else {
                std::fprintf(stderr, "[q4k-interval] cannot write per-tensor profile file\n");
            }
        }
    }
}

uint64_t source_sample(const uint8_t * data, size_t bytes) {
    uint64_t value = 1469598103934665603ull;
    const size_t points[] = {0, bytes / 3, (bytes * 2) / 3, bytes > 64 ? bytes - 64 : 0};
    for (size_t point : points) {
        const size_t count = std::min<size_t>(64, bytes - point);
        for (size_t i = 0; i < count; ++i) {
            value = (value ^ data[point + i]) * 1099511628211ull;
        }
    }
    return value;
}

bool matrix_layout(const ggml_tensor * tensor, size_t & rows, size_t & blocks,
                   size_t & row_stride, size_t & packed_bytes) {
    if (!tensor || tensor->type != GGML_TYPE_Q4_K || tensor->ne[0] <= 0 ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
        tensor->ne[1] <= 0 || tensor->ne[0] % QK_K != 0) return false;

    rows = size_t(tensor->ne[1]);
    blocks = size_t(tensor->ne[0]) / IDXEXEC_V1_Q4K_BLOCK_ITEMS;
    row_stride = ggml_row_size(GGML_TYPE_Q4_K, tensor->ne[0]);
    if (blocks > SIZE_MAX / IDXEXEC_V1_Q4K_SOURCE_BLOCK_BYTES ||
        row_stride != blocks * IDXEXEC_V1_Q4K_SOURCE_BLOCK_BYTES ||
        !row_stride || rows > SIZE_MAX / row_stride) return false;
    uint64_t matrix_bytes = 0;
    if (idxexec_v1_q4k_query_matrix_bytes_v1(rows, blocks, &matrix_bytes) != IDXEXEC_V1_SUCCESS ||
        matrix_bytes > SIZE_MAX) return false;
    packed_bytes = size_t(matrix_bytes);
    return true;
}

std::shared_ptr<packed_matrix> cache_source(const ggml_tensor * tensor,
                                            const void * source_data,
                                            size_t source_bytes) {
    size_t rows, blocks, row_stride, packed_bytes;
    if (!source_data || !matrix_layout(tensor, rows, blocks, row_stride, packed_bytes) ||
        rows > SIZE_MAX / row_stride || source_bytes < rows * row_stride) return {};
    const auto * source = static_cast<const uint8_t *>(source_data);
    const uint64_t sample = source_sample(source, rows * row_stride);

    std::lock_guard<std::mutex> lock(cache_mutex());
    auto & matrices = cache();
    const auto found = matrices.find(tensor);
    if (found != matrices.end()) {
        const auto & existing = found->second;
        if (existing->source == source_data && existing->rows == rows &&
            existing->blocks == blocks && existing->row_stride == row_stride &&
            existing->sample == sample) return existing;
    }

    auto result = std::make_shared<packed_matrix>();
    result->source = source_data;
    const char * name_end = std::find(tensor->name, tensor->name + GGML_MAX_NAME, '\0');
    result->name = name_end == tensor->name ? "<unnamed-Q4_K>" :
            std::string(tensor->name, name_end);
    result->rows = rows;
    result->blocks = blocks;
    result->row_stride = row_stride;
    result->sample = sample;
    result->bytes.resize(packed_bytes);
    const bool profile = profile_enabled();
    const auto pack_start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t pack_status = idxexec_v1_q4k_pack_matrix_tile16_v1(source, source_bytes,
            rows, row_stride, blocks, result->bytes.data(), result->bytes.size());
    if (pack_status != IDXEXEC_V1_SUCCESS) return {};
    if (profile || interval_profile_enabled()) {
        ensure_profile_reporter();
    }
    if (profile) {
        profile_counters().packed_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - pack_start).count(), std::memory_order_relaxed);
        profile_counters().packed_calls.fetch_add(1, std::memory_order_relaxed);
    }
    matrices[tensor] = result;
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "[q4k-lut-runtime] prepacked direct Q4 nibble indices in resident RAM; first_bytes=%zu consumer=%s\n",
                packed_bytes,
                runtime_q4k_consumer_name());
    }
    return result;
}

std::shared_ptr<packed_matrix> get_packed_matrix(const ggml_tensor * tensor) {
    size_t rows, blocks, row_stride, packed_bytes;
    if (!matrix_layout(tensor, rows, blocks, row_stride, packed_bytes)) return {};
    {
        std::lock_guard<std::mutex> lock(cache_mutex());
        const auto found = cache().find(tensor);
        if (found != cache().end() && found->second->rows == rows &&
            found->second->blocks == blocks && found->second->row_stride == row_stride) {
            return found->second;
        }
    }
    const size_t source_bytes = rows * row_stride;
    return cache_source(tensor, tensor->data, source_bytes);
}

} // namespace

extern "C" bool ggml_q4k_lut_enabled(void) {
    const char * enabled = std::getenv("GGML_CPU_Q4K_LUT");
    return enabled && std::strcmp(enabled, "0") != 0;
}

extern "C" size_t ggml_q4k_lut_workspace_size(size_t k) {
    if (k == 0 || k % IDXEXEC_V1_Q4K_BLOCK_ITEMS != 0) return 0;
    const size_t blocks = k / IDXEXEC_V1_Q4K_BLOCK_ITEMS;
    uint64_t bytes = 0, alignment = 0;
    if (idxexec_v1_q4k_query_activation_workspace_v1(blocks, &bytes, &alignment) !=
            IDXEXEC_V1_SUCCESS || bytes > SIZE_MAX) return 0;
    return size_t(bytes);
}

extern "C" bool ggml_q4k_lut_prepare_activations(const void * q8_input, size_t k,
                                                   void * workspace, size_t workspace_bytes) {
    const size_t required = ggml_q4k_lut_workspace_size(k);
    if (!q8_input || !workspace || required == 0 || workspace_bytes < required) return false;
    const size_t blocks = k / IDXEXEC_V1_Q4K_BLOCK_ITEMS;
    static_assert(sizeof(block_q8_K) == 292, "Q8_K block layout changed");
    const bool profile = profile_enabled();
    const bool stage_profile = stage_profile_enabled();
    const auto prepare_start = (profile || stage_profile) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool prepare_byte_bias = !interval_asm_enabled() && (byte_bias_enabled() || interval_profile_enabled());
    idxexec_v1_q4k_prepare_activations_args prepare;
    idxexec_v1_q4k_prepare_activations_args_init(&prepare);
    prepare.mode = interval_asm_enabled() ? IDXEXEC_V1_Q4K_ACTIVATION_INTERVAL :
            prepare_byte_bias ? IDXEXEC_V1_Q4K_ACTIVATION_BYTE_BIAS :
                                IDXEXEC_V1_Q4K_ACTIVATION_DIRECT;
    prepare.source_blocks = static_cast<const uint8_t *>(q8_input);
    prepare.source_bytes = blocks * sizeof(block_q8_K);
    prepare.block_stride_bytes = sizeof(block_q8_K);
    prepare.activation_offset_bytes = offsetof(block_q8_K, qs);
    prepare.scale_offset_bytes = offsetof(block_q8_K, d);
    prepare.block_count = blocks;
    prepare.workspace = workspace;
    prepare.workspace_bytes = required;
    const bool ok = idxexec_v1_q4k_prepare_activations_v1(&prepare) == IDXEXEC_V1_SUCCESS;
    if (profile || interval_profile_enabled() || stage_profile) {
        ensure_profile_reporter();
    }
    if (profile) {
        profile_counters().prepare_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - prepare_start).count(), std::memory_order_relaxed);
        profile_counters().prepare_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (stage_profile) {
        profile_counters().stage_prepare_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - prepare_start).count(), std::memory_order_relaxed);
        profile_counters().stage_prepare_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (ok && interval_profile_enabled()) {
        // Count activation quartets once here, before any matrix/output-tile
        // consumer. q=1 in the exact prepared LUT is the original Q8_K x.
        std::vector<int8_t> profile_codes;
        std::vector<uint8_t> profile_masks;
        if (!read_activation_profile(workspace, blocks, profile_codes, profile_masks)) return false;
        uint64_t local_classes[6] = {};
        uint64_t local_nonzero_groups[5] = {};
        uint64_t local_signed8 = 0;
        uint64_t local_biased8 = 0;
        uint64_t local_byte_quartets = 0;
        auto interval = [](int x) {
            const int shifted = x + 8;
            return shifted >= 0 ? shifted / 16 : -((-shifted + 15) / 16);
        };
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t input = 0; input < 256; ++input) {
                const int x = int(profile_codes[block * IDXEXEC_V1_Q4K_BLOCK_ITEMS + input]);
                if (x >= -8 && x <= 8) ++local_signed8;
                if (x >= -17 && x <= 17) ++local_biased8;
            }
            for (size_t quartet = 0; quartet < 64; ++quartet) {
                int h[4];
                int unique_h[4];
                for (size_t coord = 0; coord < 4; ++coord) {
                    const size_t input = quartet * 4 + coord;
                    const int x = int(profile_codes[block * IDXEXEC_V1_Q4K_BLOCK_ITEMS + input]);
                    h[coord] = interval(x);
                }
                local_byte_quartets += profile_masks[block * (IDXEXEC_V1_Q4K_BLOCK_ITEMS / 4) + quartet] == 0x0f;
                int counts[4] = {1, 0, 0, 0};
                int distinct = 1;
                unique_h[0] = h[0];
                for (size_t i = 1; i < 4; ++i) {
                    bool found = false;
                    for (int j = 0; j < distinct; ++j) {
                        if (h[i] == unique_h[j]) { ++counts[j]; found = true; break; }
                    }
                    if (!found) { unique_h[distinct] = h[i]; counts[distinct] = 1; ++distinct; }
                }
                size_t category;
                if (distinct == 1) category = h[0] == 0 ? 0 : 1;
                else if (distinct == 2) category = (counts[0] == 2 && counts[1] == 2) ? 3 : 2;
                else if (distinct == 3) category = 4;
                else category = 5;
                ++local_classes[category];
                int nonzero_distinct = 0;
                for (int i = 0; i < distinct; ++i) nonzero_distinct += unique_h[i] != 0;
                ++local_nonzero_groups[nonzero_distinct];
            }
        }
        auto & counters = interval_profile_counters();
        counters.prepare_calls.fetch_add(1, std::memory_order_relaxed);
        counters.activation_blocks.fetch_add(blocks, std::memory_order_relaxed);
        counters.activation_values.fetch_add(uint64_t(blocks) * 256, std::memory_order_relaxed);
        counters.signed8_values.fetch_add(local_signed8, std::memory_order_relaxed);
        counters.biased8_values.fetch_add(local_biased8, std::memory_order_relaxed);
        counters.quartets.fetch_add(uint64_t(blocks) * 64, std::memory_order_relaxed);
        counters.byte_quartets.fetch_add(local_byte_quartets, std::memory_order_relaxed);
        for (size_t i = 0; i < 6; ++i) counters.classes[i].fetch_add(local_classes[i], std::memory_order_relaxed);
        for (size_t i = 0; i < 5; ++i) counters.nonzero_interval_groups[i].fetch_add(local_nonzero_groups[i], std::memory_order_relaxed);
    }
    return ok;
}

extern "C" bool ggml_q4k_lut_cache_source(const ggml_tensor * weight,
                                            const void * source, size_t source_bytes) {
    return bool(cache_source(weight, source, source_bytes));
}

extern "C" void * ggml_q4k_lut_matrix_handle(const ggml_tensor * weight) {
    return get_packed_matrix(weight).get();
}

extern "C" bool ggml_q4k_lut_matrix_ready(const ggml_tensor * weight) {
    return ggml_q4k_lut_matrix_handle(weight) != nullptr;
}

extern "C" bool ggml_q4k_lut_compute_handle(const void * matrix_handle,
                                             const void * activation_workspace,
                                             float * output,
                                             size_t output_begin,
                                             size_t output_count) {
    if (!matrix_handle || !activation_workspace || !output || output_count == 0) return false;
    const auto * matrix = static_cast<const packed_matrix *>(matrix_handle);
    if (output_begin > matrix->rows || output_count > matrix->rows - output_begin) return false;

    if (interval_profile_enabled() && output_begin == 0) {
        // The repack callback partitions output rows across workers. Count an
        // activation quartet once per matrix invocation; output_rows records
        // the matrix work served by those activation codes.
        std::vector<int8_t> profile_codes;
        std::vector<uint8_t> profile_masks;
        if (!read_activation_profile(activation_workspace, matrix->blocks,
                profile_codes, profile_masks)) return false;
        q4k_layer_interval_counts local{};
        local.calls = 1;
        local.output_rows = matrix->rows;
        local.quartets = matrix->blocks * 64;
        auto interval = [](int x) {
            const int shifted = x + 8;
            return shifted >= 0 ? shifted / 16 : -((-shifted + 15) / 16);
        };
        for (size_t block = 0; block < matrix->blocks; ++block) {
            for (size_t quartet = 0; quartet < 64; ++quartet) {
                int h[4];
                int unique_h[4];
                int counts[4] = {1, 0, 0, 0};
                int distinct = 1;
                for (size_t coord = 0; coord < 4; ++coord) {
                    const size_t input = quartet * 4 + coord;
                    const int x = int(profile_codes[block * IDXEXEC_V1_Q4K_BLOCK_ITEMS + input]);
                    h[coord] = interval(x);
                }
                unique_h[0] = h[0];
                for (size_t i = 1; i < 4; ++i) {
                    bool found = false;
                    for (int j = 0; j < distinct; ++j) {
                        if (h[i] == unique_h[j]) { ++counts[j]; found = true; break; }
                    }
                    if (!found) { unique_h[distinct] = h[i]; counts[distinct] = 1; ++distinct; }
                }
                size_t category;
                if (distinct == 1) category = h[0] == 0 ? 0 : 1;
                else if (distinct == 2) category = (counts[0] == 2 && counts[1] == 2) ? 3 : 2;
                else if (distinct == 3) category = 4;
                else category = 5;
                ++local.classes[category];
                int nonzero_distinct = 0;
                for (int i = 0; i < distinct; ++i) nonzero_distinct += unique_h[i] != 0;
                ++local.nonzero_interval_groups[nonzero_distinct];
            }
        }
        std::lock_guard<std::mutex> lock(interval_layers_mutex());
        auto & counts = interval_layers()[matrix->name];
        counts.calls += local.calls;
        counts.output_rows += local.output_rows;
        counts.quartets += local.quartets;
        for (size_t i = 0; i < local.classes.size(); ++i) counts.classes[i] += local.classes[i];
        for (size_t i = 0; i < local.nonzero_interval_groups.size(); ++i)
            counts.nonzero_interval_groups[i] += local.nonzero_interval_groups[i];
    }

    static std::atomic_flag route_reported = ATOMIC_FLAG_INIT;
    if (!route_reported.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "[q4k-lut-runtime] active full-runtime consumer=%s byte-bias=%s interval=%s\n",
                runtime_q4k_consumer_name(), byte_bias_enabled() ? "on" : "off",
                interval_asm_enabled() ? "on" : "off");
    }

    const bool profile = profile_enabled();
    const bool stage_profile = stage_profile_enabled();
    const auto clear_start = (profile || stage_profile) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::fill(output + output_begin, output + output_begin + output_count, 0.0f);
    const auto leaf_start = (profile || stage_profile) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint64_t activation_bytes = 0, activation_alignment = 0;
    if (idxexec_v1_q4k_query_activation_workspace_v1(matrix->blocks,
            &activation_bytes, &activation_alignment) != IDXEXEC_V1_SUCCESS) return false;
    (void)activation_alignment;
    idxexec_v1_q4k_execute_args execute;
    idxexec_v1_q4k_execute_args_init(&execute);
    execute.mode = interval_asm_enabled() ? IDXEXEC_V1_Q4K_ACTIVATION_INTERVAL :
            byte_bias_enabled() ? IDXEXEC_V1_Q4K_ACTIVATION_BYTE_BIAS :
                                  IDXEXEC_V1_Q4K_ACTIVATION_DIRECT;
    execute.matrix = matrix->bytes.data();
    execute.matrix_bytes = matrix->bytes.size();
    execute.matrix_rows = matrix->rows;
    execute.reduction_blocks = matrix->blocks;
    execute.activations = activation_workspace;
    execute.activation_bytes = activation_bytes;
    execute.output = output;
    execute.output_elements = matrix->rows;
    execute.output_begin = output_begin;
    execute.output_count = output_count;
    const bool ok = idxexec_v1_q4k_execute_v1(&execute) == IDXEXEC_V1_SUCCESS;
    if (stage_profile) {
        profile_counters().stage_leaf_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - leaf_start).count(), std::memory_order_relaxed);
        profile_counters().stage_leaf_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (profile) {
        ensure_profile_reporter();
        auto & p = profile_counters();
        p.clear_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(leaf_start - clear_start).count(), std::memory_order_relaxed);
        p.leaf_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - leaf_start).count(), std::memory_order_relaxed);
        p.leaf_calls.fetch_add(1, std::memory_order_relaxed);

        // Profile the exact Q8_K activation codes consumed by each output
        // row. q=1 in the already-built exact LUT stores the original INT8 x.
        std::vector<int8_t> profile_codes;
        std::vector<uint8_t> profile_masks;
        if (!read_activation_profile(activation_workspace, matrix->blocks,
                profile_codes, profile_masks)) return false;
        uint64_t total = 0, signed8 = 0, biased8 = 0, middle = 0, word16 = 0;
        for (size_t block = 0; block < matrix->blocks; ++block) {
            for (size_t group = 0; group < 8; ++group) {
                int max_abs = 0;
                for (size_t i = group * 32; i < group * 32 + 32; ++i) {
                    const int x = int(profile_codes[block * IDXEXEC_V1_Q4K_BLOCK_ITEMS + i]);
                    max_abs = std::max(max_abs, x < 0 ? -x : x);
                }
                total += output_count;
                if (max_abs <= 8) signed8 += output_count;
                if (max_abs <= 17) biased8 += output_count;
                if (max_abs > 8 && max_abs <= 17) middle += output_count;
                if (max_abs > 17) word16 += output_count;
            }
        }
        p.subgroup_work.fetch_add(total, std::memory_order_relaxed);
        p.signed8_work.fetch_add(signed8, std::memory_order_relaxed);
        p.biased8_work.fetch_add(biased8, std::memory_order_relaxed);
        p.middle_work.fetch_add(middle, std::memory_order_relaxed);
        p.word16_work.fetch_add(word16, std::memory_order_relaxed);
    }
    return ok;
}

extern "C" bool ggml_q4k_lut_compute(const ggml_tensor * weight,
                                      const void * activation_workspace,
                                      float * output,
                                      size_t output_begin,
                                      size_t output_count) {
    return ggml_q4k_lut_compute_handle(ggml_q4k_lut_matrix_handle(weight),
                                       activation_workspace, output,
                                       output_begin, output_count);
}

extern "C" bool ggml_q4k_lut_compute_q8(const ggml_tensor * weight,
                                         const void * q8_input,
                                         float * output,
                                         size_t output_begin,
                                         size_t output_count) {
    if (!weight || !q8_input) return false;
    const size_t workspace_bytes = ggml_q4k_lut_workspace_size(size_t(weight->ne[0]));
    if (workspace_bytes == 0) return false;
    std::vector<uint8_t> workspace(workspace_bytes);
    if (!ggml_q4k_lut_prepare_activations(q8_input, size_t(weight->ne[0]),
                                          workspace.data(), workspace.size())) return false;
    return ggml_q4k_lut_compute(weight, workspace.data(), output, output_begin, output_count);
}
