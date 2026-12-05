#include "ternary4-runtime.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml.h"
#include <idxexec/c_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static float q8_to_q4_step();
static bool pair_qn_requested();
static bool direct_q4_requested();
static bool q8_to_q6_enabled();
static bool q8_to_q7_enabled();


namespace {

bool scale_fusion_requested();

constexpr uint64_t kWorkspaceMagic = UINT64_C(0x5452345054513257);
constexpr size_t kHeaderBytes = 64;
constexpr size_t kTileOutputs = 32;
constexpr int kExecutionPhasePrefill = 1;
constexpr int kExecutionPhaseDecode = 2;
constexpr uint32_t kWorkspaceDirectQ4Flag = 0x80000000u;
constexpr uint32_t kWorkspaceQ8ToQ4Flag = 0x40000000u;
constexpr uint32_t kWorkspaceQ8ToQ6Flag = 0x20000000u;
constexpr uint32_t kWorkspaceQ8ToQ7Flag = 0x04000000u;
constexpr size_t kQ8Block = 32;
constexpr size_t kQ1Block = 128;
constexpr size_t kQ2Block = 64;
constexpr size_t kInputsPerCode = 4;
constexpr size_t kRows = 12082785;
constexpr size_t kRowBytes = 128;

struct mapped_file {
    const uint8_t * data = nullptr;
    size_t size = 0;

    mapped_file() = default;
    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    mapped_file(mapped_file && other) noexcept
        : data(std::exchange(other.data, nullptr)), size(std::exchange(other.size, 0)) {}

    mapped_file & operator=(mapped_file && other) noexcept {
        if (this == &other) return *this;
#if defined(__linux__) || defined(__ANDROID__)
        if (data) munmap(const_cast<uint8_t *>(data), size);
#endif
        data = std::exchange(other.data, nullptr);
        size = std::exchange(other.size, 0);
        return *this;
    }

    ~mapped_file() {
#if defined(__linux__) || defined(__ANDROID__)
        if (data) munmap(const_cast<uint8_t *>(data), size);
#endif
    }

    bool open_readonly(const char * path) {
#if defined(__linux__) || defined(__ANDROID__)
        if (!path || !path[0]) return false;
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat info {};
        if (fstat(fd, &info) != 0 || info.st_size <= 0 ||
            uint64_t(info.st_size) > std::numeric_limits<size_t>::max()) {
            close(fd);
            return false;
        }
        const size_t bytes = size_t(info.st_size);
        void * mapping = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED) return false;
        data = static_cast<const uint8_t *>(mapping);
        size = bytes;
        return true;
#else
        (void) path;
        return false;
#endif
    }
};

struct tile_offsets {
    size_t codes = 0;
    size_t scales = 0;
    size_t dictionaries = 0;
};

struct tensor_entry {
    size_t input_columns = 0;
    size_t output_rows = 0;
    size_t weight_scale_inputs = 0;
    uint32_t format_version = 0;
    std::vector<tile_offsets> tiles;
};

struct sidecar_state {
    bool valid = false;
    std::string error;
    uint32_t version = 0;
    mapped_file file;
    std::unordered_map<std::string, tensor_entry> tensors;
};

struct table_state {
    bool valid = false;
    std::string error;
    mapped_file file;
    const uint8_t * rows = nullptr;
    size_t row_bytes = 0;
};

struct q4_direct_profile_state {
    std::atomic<uint64_t> q4_direct_quantize_calls{0};
    std::atomic<uint64_t> q4_direct_quantize_blocks{0};
    std::atomic<uint64_t> q4_direct_quantize_ns{0};
    std::atomic<uint64_t> q4_direct_lut_build_calls{0};
    std::atomic<uint64_t> q4_direct_lut_build_ns{0};
    std::atomic<uint64_t> q4_direct_leaf_calls{0};
    std::atomic<uint64_t> q4_direct_leaf_blocks{0};
    std::atomic<uint64_t> q4_direct_leaf_ns{0};
    ~q4_direct_profile_state() {
        std::fprintf(stderr,
                "[ternary4-profile] direct_q4 quantize_calls=%llu q8_blocks=%llu summed_ms=%.3f "
                "lut_calls=%llu lut_ms=%.3f leaf_calls=%llu leaf_q8_blocks=%llu leaf_ms=%.3f\n",
                static_cast<unsigned long long>(q4_direct_quantize_calls.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(q4_direct_quantize_blocks.load(std::memory_order_relaxed)),
                double(q4_direct_quantize_ns.load(std::memory_order_relaxed)) / 1.0e6,
                static_cast<unsigned long long>(q4_direct_lut_build_calls.load(std::memory_order_relaxed)),
                double(q4_direct_lut_build_ns.load(std::memory_order_relaxed)) / 1.0e6,
                static_cast<unsigned long long>(q4_direct_leaf_calls.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(q4_direct_leaf_blocks.load(std::memory_order_relaxed)),
                double(q4_direct_leaf_ns.load(std::memory_order_relaxed)) / 1.0e6);
    }
};

bool segment_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

q4_direct_profile_state & q4_direct_profile() {
    static q4_direct_profile_state state;
    return state;
}

struct workspace_header {
    uint64_t magic = 0;
    uint32_t input_columns = 0;
    uint32_t q8_blocks = 0;
    uint32_t q4_groups = 0;
    uint32_t reserved = 0;
    uintptr_t operation_desc_context = 0;
};

uint16_t get_u16(const uint8_t * p) {
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
}

uint32_t get_u32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

uint64_t get_u64(const uint8_t * p) {
    return uint64_t(get_u32(p)) | (uint64_t(get_u32(p + 4)) << 32);
}

bool add_size(size_t a, size_t b, size_t * result) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    *result = a + b;
    return true;
}

size_t align_up(size_t value, size_t alignment) {
    if (value > std::numeric_limits<size_t>::max() - (alignment - 1)) return 0;
    return (value + alignment - 1) & ~(alignment - 1);
}

sidecar_state load_sidecar() {
    sidecar_state state;
    const char * path = std::getenv("GGML_CPU_TERNARY4_SIDECAR");
    if (!path || !path[0]) {
        state.error = "sidecar environment variable is unset";
        return state;
    }
    if (!state.file.open_readonly(path) || state.file.size < kHeaderBytes) {
        state.error = "sidecar cannot be opened";
        return state;
    }
    const uint8_t * cursor = state.file.data;
    const uint8_t * const end = cursor + state.file.size;
    const uint32_t version = get_u32(cursor + 8);
    const bool v2 = std::memcmp(cursor, "TR4PTQ02", 8) == 0 && version == 2;
    const bool v8 = std::memcmp(cursor, "TR4PTQ08", 8) == 0 && version == 8;
    const bool v9 = std::memcmp(cursor, "TR4PTQ09", 8) == 0 && version == 9;
    const uint32_t expected_scale_block = v9 ? kQ2Block : kQ1Block;
    if ((!v2 && !v8 && !v9) || get_u32(cursor + 16) != 1 ||
        get_u32(cursor + 20) != kTileOutputs ||
        get_u32(cursor + 56) != kInputsPerCode ||
        get_u32(cursor + 60) != expected_scale_block) {
        state.error = "unsupported sidecar format";
        return state;
    }
    state.version = version;
    const uint32_t tensor_count = get_u32(cursor + 12);
    cursor += kHeaderBytes;

    for (uint32_t ti = 0; ti < tensor_count; ++ti) {
        if (size_t(end - cursor) < 36) {
            state.error = "truncated tensor metadata";
            return state;
        }
        const uint16_t name_length = get_u16(cursor);
        const uint8_t ndim = cursor[2];
        const uint8_t encoding = cursor[3];
        const uint64_t k64 = get_u64(cursor + 4);
        const uint64_t n64 = get_u64(cursor + 12);
        const uint64_t codes64 = get_u64(cursor + 20);
        const uint64_t scales64 = get_u64(cursor + 28);
        cursor += 36;
        const uint8_t expected_encoding = v2 ? 2 : (v8 ? 8 : 9);
        const size_t scale_block = v9 ? kQ2Block : kQ1Block;
        if (ndim != 2 || encoding != expected_encoding || k64 == 0 || n64 == 0 ||
            k64 % scale_block != 0 || k64 > std::numeric_limits<size_t>::max() ||
            n64 > std::numeric_limits<size_t>::max() ||
            codes64 > std::numeric_limits<size_t>::max() ||
            scales64 > std::numeric_limits<size_t>::max() ||
            size_t(end - cursor) < name_length) {
            state.error = "invalid tensor metadata";
            return state;
        }
        std::string name(reinterpret_cast<const char *>(cursor), name_length);
        cursor += name_length;
        const size_t k = size_t(k64);
        const size_t n = size_t(n64);
        const size_t tiles = n / kTileOutputs + (n % kTileOutputs != 0);
        const size_t groups = k / kInputsPerCode;
        const size_t q1_blocks = k / scale_block;
        tensor_entry entry;
        entry.input_columns = k;
        entry.output_rows = n;
        entry.weight_scale_inputs = scale_block;
        entry.format_version = version;

        if (v9) {
            if (groups > std::numeric_limits<size_t>::max() / kTileOutputs ||
                q1_blocks > std::numeric_limits<size_t>::max() / (kTileOutputs * sizeof(uint16_t))) {
                state.error = "pair-v6 payload size overflow";
                return state;
            }
            const size_t codes_per_tile = groups * kTileOutputs;
            const size_t scales_per_tile = q1_blocks * kTileOutputs * sizeof(uint16_t);
            if (tiles > std::numeric_limits<size_t>::max() / codes_per_tile ||
                tiles > std::numeric_limits<size_t>::max() / scales_per_tile ||
                size_t(codes64) != tiles * codes_per_tile ||
                size_t(scales64) != tiles * scales_per_tile) {
                state.error = "pair-v6 payload lengths do not match tensor shape";
                return state;
            }
            entry.tiles.reserve(tiles);
            for (size_t tile = 0; tile < tiles; ++tile) {
                size_t payload_bytes;
                if (!add_size(codes_per_tile, scales_per_tile, &payload_bytes) ||
                    size_t(end - cursor) < payload_bytes) {
                    state.error = "truncated pair-v6 tile payload";
                    return state;
                }
                entry.tiles.push_back({size_t(cursor - state.file.data),
                                       size_t(cursor - state.file.data) + codes_per_tile});
                cursor += payload_bytes;
            }
        } else {
            if (groups > std::numeric_limits<size_t>::max() / kTileOutputs ||
                q1_blocks > std::numeric_limits<size_t>::max() / (kTileOutputs * sizeof(uint16_t))) {
                state.error = "tensor payload size overflow";
                return state;
            }
            const size_t codes_per_tile = groups * kTileOutputs;
            const size_t scales_per_tile = q1_blocks * kTileOutputs * sizeof(uint16_t);
            if (tiles > std::numeric_limits<size_t>::max() / codes_per_tile ||
                tiles > std::numeric_limits<size_t>::max() / scales_per_tile ||
                size_t(codes64) != tiles * codes_per_tile ||
                size_t(scales64) != tiles * scales_per_tile) {
                state.error = "sidecar tensor lengths do not match shape";
                return state;
            }
            entry.tiles.reserve(tiles);
            for (size_t tile = 0; tile < tiles; ++tile) {
                size_t payload_bytes;
                if (!add_size(codes_per_tile, scales_per_tile, &payload_bytes) ||
                    size_t(end - cursor) < payload_bytes) {
                    state.error = "truncated tensor payload";
                    return state;
                }
                entry.tiles.push_back({size_t(cursor - state.file.data),
                                       size_t(cursor - state.file.data) + codes_per_tile});
                cursor += payload_bytes;
            }
        }
        if (!state.tensors.emplace(std::move(name), std::move(entry)).second) {
            state.error = "duplicate tensor name";
            return state;
        }
    }
    if (cursor != end) {
        state.error = "unexpected trailing sidecar data";
        return state;
    }
    state.valid = true;
    return state;
}

table_state load_table() {
    table_state state;
    const char * path = std::getenv("GGML_CPU_TERNARY4_TABLE");
    if (!path || !path[0]) {
        state.error = "table environment variable is unset";
        return state;
    }
    if (!state.file.open_readonly(path) || state.file.size < kHeaderBytes) {
        state.error = "universal table cannot be opened";
        return state;
    }
    const uint8_t * header = state.file.data;
    if (std::memcmp(header, "TRN4TAB1", 8) != 0 || get_u32(header + 8) != 1 ||
        get_u32(header + 12) != 4 || get_u32(header + 16) != kRowBytes ||
        get_u32(header + 20) != 41 || get_u64(header + 24) != kRows ||
        get_u32(header + 32) != 128 || get_u32(header + 36) != 3 ||
        state.file.size != kHeaderBytes + kRows * kRowBytes) {
        state.error = "universal table header or file size is invalid";
        return state;
    }
    state.rows = header + kHeaderBytes;
    state.row_bytes = kRowBytes;
#if defined(__linux__) || defined(__ANDROID__)
    double warmed_ms = 0.0;
    const char * warm_setting = std::getenv("GGML_CPU_TERNARY4_WARM_TABLE");
    if (!warm_setting || std::strcmp(warm_setting, "0") != 0) {
        const auto begin = std::chrono::steady_clock::now();
        madvise(const_cast<uint8_t *>(state.file.data), state.file.size, MADV_SEQUENTIAL);
        madvise(const_cast<uint8_t *>(state.file.data), state.file.size, MADV_WILLNEED);
        const volatile uint8_t * bytes = state.file.data;
        uint64_t checksum = 0;
        for (size_t offset = 0; offset < state.file.size; offset += 4096) checksum += bytes[offset];
        (void) checksum;
        warmed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - begin).count();
    }
    madvise(const_cast<uint8_t *>(state.file.data), state.file.size, MADV_RANDOM);
#else
    const double warmed_ms = 0.0;
#endif
    std::fprintf(stderr, "[ternary4-runtime] universal table ready bytes=%zu warmed_ms=%.1f\n",
                 state.file.size, warmed_ms);
    state.valid = true;
    return state;
}

const sidecar_state & sidecar() {
    static const sidecar_state state = load_sidecar();
    static const bool reported = [] {
        const sidecar_state & current = state;
        if (current.valid) {
            std::fprintf(stderr, "[ternary4-runtime] sidecar ready tensors=%zu bytes=%zu\n",
                         current.tensors.size(), current.file.size);
        } else {
            std::fprintf(stderr, "[ternary4-runtime] sidecar unavailable: %s\n", current.error.c_str());
        }
        return true;
    }();
    (void) reported;
    return state;
}

const table_state & universal_table() {
    static const table_state state = load_table();
    static const bool reported = [] {
        const table_state & current = state;
        if (!current.valid) {
            std::fprintf(stderr, "[ternary4-runtime] universal table unavailable: %s\n", current.error.c_str());
        }
        return true;
    }();
    (void) reported;
    return state;
}

bool find_tensor(const char * name, size_t k, size_t n, const tensor_entry ** result) {
    if (!name) return false;
    const sidecar_state & data = sidecar();
    if (!data.valid) return false;

    // compute_tile is the per-output-tile hot path. MoE invokes it millions
    // of times with the same model tensor and dimensions, so avoid hashing
    // that same name in the sidecar map for every tile. The sidecar and its
    // entries live for the process lifetime; each worker keeps its own last
    // exact and prefix lookup. Cache the name contents so graph allocator
    // address reuse cannot return a different tensor.
    struct lookup_cache_entry {
        std::string name;
        size_t input_columns = 0;
        size_t output_rows = 0;
        const tensor_entry * tensor = nullptr;
        bool valid = false;
    };
    static thread_local std::array<lookup_cache_entry, 2> cache;
    lookup_cache_entry & cached = cache[0];
    if (cached.valid && cached.input_columns == k && cached.output_rows == n && cached.name == name) {
        if (cached.tensor) *result = cached.tensor;
        return cached.tensor != nullptr;
    }

    const auto found = data.tensors.find(name);
    const tensor_entry * tensor = found == data.tensors.end() ? nullptr : &found->second;
    if (tensor && (tensor->input_columns != k || tensor->output_rows != n)) tensor = nullptr;
    cached.name = name;
    cached.input_columns = k;
    cached.output_rows = n;
    cached.tensor = tensor;
    cached.valid = true;
    if (!tensor) return false;
    *result = tensor;
    return true;
}

bool find_tensor_prefix(const char * name, size_t k, size_t n, const tensor_entry ** result);

uint8_t * workspace_pair_luts(void * workspace, size_t k);

bool hybrid_tensor_split_requested() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_CPU_GPU_TENSOR_SPLIT");
        return value != nullptr && value[0] != '\0';
    }();
    return enabled;
}

struct OperationDescWeightPlan {
    idxexec_v1_operation_desc operation{};
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;

    ~OperationDescWeightPlan() {
        idxexec_v1_prepared_weights_destroy(weights);
        idxexec_v1_plan_destroy(plan);
    }
};

struct OperationDescActivationSegment {
    std::shared_ptr<OperationDescWeightPlan> weight_plan;
    idxexec_v1_prepared_activations * activations = nullptr;
    size_t output_begin = 0;
    size_t output_rows = 0;
    size_t first_tile = 0;
    size_t tile_count = 0;

    ~OperationDescActivationSegment() {
        idxexec_v1_prepared_activations_destroy(activations);
    }
};

struct OperationDescActivationContext {
    std::vector<std::unique_ptr<OperationDescActivationSegment>> segments;
    size_t output_rows = 0;
    std::atomic<size_t> calls_remaining{0};
};

void set_view(idxexec_v1_const_tensor_view * view, const void * data,
        uint64_t bytes, uint32_t type, uint32_t memory, uint32_t rank,
        const uint64_t * extent, const uint64_t * stride_bytes) {
    *view = {};
    view->data = data;
    view->bytes = bytes;
    view->type = type;
    view->memory = memory;
    view->rank = rank;
    for (uint32_t i = 0; i < rank; ++i) {
        view->extent[i] = extent[i];
        view->stride_bytes[i] = stride_bytes[i];
    }
}

void set_view(idxexec_v1_mutable_tensor_view * view, void * data,
        uint64_t bytes, uint32_t type, uint32_t memory, uint32_t rank,
        const uint64_t * extent, const uint64_t * stride_bytes) {
    *view = {};
    view->data = data;
    view->bytes = bytes;
    view->type = type;
    view->memory = memory;
    view->rank = rank;
    for (uint32_t i = 0; i < rank; ++i) {
        view->extent[i] = extent[i];
        view->stride_bytes[i] = stride_bytes[i];
    }
}

std::shared_ptr<OperationDescWeightPlan> operation_desc_weight_plan(
        const char * name, size_t k, size_t n, const tensor_entry * tensor,
        uint32_t activation_bits, size_t source_tile_begin = 0) {
    const uint32_t version = sidecar().version;
    const bool supported_version = version == 2 || version == 8 || version == 9;
    const bool supported_qn = (version == 2 && activation_bits >= 4 && activation_bits <= 7) ||
            (version == 9 && (activation_bits == 6 || activation_bits == 7));
    if (activation_bits != 8 && !supported_qn) return {};
    const bool supported_scale_group = version == 2
            ? (tensor && (tensor->weight_scale_inputs == 64 || tensor->weight_scale_inputs == 128))
            : (version == 8
                    ? (tensor && tensor->weight_scale_inputs == kQ1Block)
                    : (version == 9 && tensor && tensor->weight_scale_inputs == kQ2Block));
    const bool supported_output_prefix = tensor && tensor->output_rows >= n;
    if (!name || !tensor || !supported_version || tensor->format_version != version ||
        !supported_scale_group || tensor->tiles.empty() ||
        !supported_output_prefix || k % tensor->weight_scale_inputs != 0 || k % 4 != 0 ||
        tensor->input_columns < k) return {};

    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<OperationDescWeightPlan>> cache;
    const std::string key = std::string(name) + "|" + std::to_string(k) + "|" +
            std::to_string(n) + "|" + std::to_string(tensor->weight_scale_inputs) + "|" +
            std::to_string(activation_bits) + "|" + std::to_string(source_tile_begin) + "|" +
            std::to_string(reinterpret_cast<uintptr_t>(tensor));
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;

    const size_t tiles = (n + kTileOutputs - 1) / kTileOutputs;
    const size_t quartets = k / 4;
    const size_t scale_groups = k / tensor->weight_scale_inputs;
    if (source_tile_begin > tensor->tiles.size() ||
        tiles > tensor->tiles.size() - source_tile_begin ||
        quartets > SIZE_MAX / kTileOutputs ||
        scale_groups > SIZE_MAX / (kTileOutputs * sizeof(uint16_t))) return {};
    const size_t code_tile_bytes = quartets * kTileOutputs;
    const size_t scale_tile_bytes = scale_groups * kTileOutputs * sizeof(uint16_t);
    const auto & file = sidecar().file;
    const tile_offsets & first = tensor->tiles[source_tile_begin];
    if (first.codes > file.size || first.scales > file.size ||
        code_tile_bytes > file.size - first.codes ||
        scale_tile_bytes > file.size - first.scales) return {};
    size_t code_tile_stride = code_tile_bytes;
    size_t scale_tile_stride = scale_tile_bytes;
    if (tensor->tiles.size() > 1) {
        if (tensor->tiles[1].codes <= tensor->tiles[0].codes ||
            tensor->tiles[1].scales <= tensor->tiles[0].scales) return {};
        code_tile_stride = tensor->tiles[1].codes - tensor->tiles[0].codes;
        scale_tile_stride = tensor->tiles[1].scales - tensor->tiles[0].scales;
    }
    for (size_t tile = 0; tile < tiles; ++tile) {
        const tile_offsets & offsets = tensor->tiles[source_tile_begin + tile];
        if (tile > (SIZE_MAX - first.codes) / code_tile_stride ||
            tile > (SIZE_MAX - first.scales) / scale_tile_stride ||
            offsets.codes != first.codes + tile * code_tile_stride ||
            offsets.scales != first.scales + tile * scale_tile_stride ||
            offsets.codes > file.size || offsets.scales > file.size ||
            code_tile_bytes > file.size - offsets.codes ||
            scale_tile_bytes > file.size - offsets.scales) return {};
    }

    auto candidate = std::make_shared<OperationDescWeightPlan>();
    auto & op = candidate->operation;
    idxexec_v1_operation_desc_init(&op);
    op.shape = {1, n, k};
    op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
    op.weight_encoding = version == 8
            ? IDXEXEC_V1_ENCODING_TERNARY_2BIT_TILE_V1
            : IDXEXEC_V1_ENCODING_TERNARY_PAIR_NIBBLES;
    if (version == 8) {
        op.weight_block_items = 4;
        op.weight_block_stride_bytes = 1;
    }
    op.activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
    op.activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_I8;
    op.activation_code_type = IDXEXEC_V1_SCALAR_I8;
    op.activation_scale.type = IDXEXEC_V1_SCALAR_F32;
    op.activation_scale.block_items = uint32_t(kQ8Block);
    if (activation_bits != 8) {
        op.activation_quantization.scheme = IDXEXEC_V1_QUANT_SYMMETRIC_QN_BLOCK_V1;
        op.activation_quantization.version = 1;
        op.activation_quantization.vector_items = uint32_t(kQ8Block);
        op.activation_quantization.index_bits = activation_bits;
        op.activation_quantization.rounding = IDXEXEC_V1_ROUNDING_RNE;
    }
    op.weight_scale.type = IDXEXEC_V1_SCALAR_F16;
    op.weight_scale.block_items = uint32_t(tensor->weight_scale_inputs);
    op.integer_dot_items = uint32_t(kQ8Block);
    op.routing_kind = IDXEXEC_V1_ROUTING_DENSE;

    idxexec_v1_target target;
    idxexec_v1_target_init(&target);
    target.backend = IDXEXEC_V1_BACKEND_CPU;
    idxexec_v1_optimization_policy policy;
    idxexec_v1_optimization_policy_init(&policy);
    policy.allow_exact_scale_folding = scale_fusion_requested();
    if (idxexec_v1_compile(&op, &target, &policy, &candidate->plan) != IDXEXEC_V1_SUCCESS) return {};

    const uint64_t code_extent[4] = {1, tiles, quartets, kTileOutputs};
    const uint64_t code_stride[4] = {0, code_tile_stride, kTileOutputs, 1};
    const uint64_t scale_extent[4] = {1, tiles, scale_groups, kTileOutputs};
    const uint64_t scale_stride[4] = {0, scale_tile_stride,
            kTileOutputs * sizeof(uint16_t), sizeof(uint16_t)};
    idxexec_v1_weight_inputs weights;
    idxexec_v1_weight_inputs_init(&weights);
    set_view(&weights.codes, file.data + first.codes, file.size - first.codes,
            IDXEXEC_V1_SCALAR_U8, IDXEXEC_V1_MEMORY_HOST, 4, code_extent, code_stride);
    weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_KQUARTET;
    set_view(&weights.scales, file.data + first.scales, file.size - first.scales,
            IDXEXEC_V1_SCALAR_F16, IDXEXEC_V1_MEMORY_HOST, 4, scale_extent, scale_stride);
    weights.scales_layout = IDXEXEC_V1_SCALE_LAYOUT_EXPERT_TILE32_GROUP_LANE;
    if (idxexec_v1_prepare_weights(candidate->plan, &weights, nullptr,
            &candidate->weights) != IDXEXEC_V1_SUCCESS) return {};
    cache.emplace(key, candidate);
    return candidate;
}

OperationDescActivationContext * prepare_operation_desc_activations_impl(
        const char * name, size_t k, size_t n, void * runtime_workspace,
        const int8_t * q8_codes, const float * activation_scales,
        uint32_t activation_bits) {
    const tensor_entry * tensor = nullptr;
    if (!find_tensor(name, k, n, &tensor) &&
        !find_tensor_prefix(name, k, n, &tensor)) {
        return nullptr;
    }

    const size_t scale_blocks = k / kQ8Block;
    const uint64_t code_extent[2] = {1, k};
    const uint64_t code_stride[2] = {k, 1};
    const uint64_t scale_extent[2] = {1, scale_blocks};
    const uint64_t scale_stride[2] = {scale_blocks * sizeof(float), sizeof(float)};
    idxexec_v1_activation_inputs inputs;
    idxexec_v1_activation_inputs_init(&inputs);
    set_view(&inputs.codes, q8_codes, k, IDXEXEC_V1_SCALAR_I8,
            IDXEXEC_V1_MEMORY_HOST, 2, code_extent, code_stride);
    set_view(&inputs.scales, activation_scales, scale_blocks * sizeof(float),
            IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_HOST, 2, scale_extent, scale_stride);

    auto context = std::unique_ptr<OperationDescActivationContext>(
            new (std::nothrow) OperationDescActivationContext());
    if (!context) return nullptr;
    context->output_rows = n;
    const size_t output_tiles = n / kTileOutputs + (n % kTileOutputs != 0);
    const bool qkv_output_split = hybrid_tensor_split_requested() && name &&
            std::strstr(name, ".attn_qkv.weight") != nullptr && tensor->output_rows > n;
    size_t segment_rows = n;
    size_t segment_tiles = output_tiles;
    size_t source_tiles_per_segment = tensor->tiles.size();
    const size_t segment_count = qkv_output_split ? 3 : 1;
    if (qkv_output_split) {
        if (n % 3 != 0 || tensor->output_rows % 3 != 0 ||
            output_tiles % 3 != 0 || tensor->tiles.size() % 3 != 0) return nullptr;
        segment_rows = n / 3;
        segment_tiles = segment_rows / kTileOutputs +
                (segment_rows % kTileOutputs != 0);
        source_tiles_per_segment = tensor->tiles.size() / 3;
        const size_t source_rows_per_segment = tensor->output_rows / 3;
        const size_t source_rows_tiles = source_rows_per_segment / kTileOutputs +
                (source_rows_per_segment % kTileOutputs != 0);
        if (segment_tiles == 0 || segment_tiles * 3 != output_tiles ||
            source_tiles_per_segment != source_rows_tiles ||
            segment_tiles > source_tiles_per_segment) return nullptr;
    }

    for (size_t segment_index = 0; segment_index < segment_count; ++segment_index) {
        const size_t output_begin = segment_index * segment_rows;
        const size_t source_tile_begin = segment_index * source_tiles_per_segment;
        auto weight_plan = operation_desc_weight_plan(name, k, segment_rows, tensor,
                activation_bits, source_tile_begin);
        if (!weight_plan) return nullptr;

        idxexec_v1_workspace_requirement required;
        idxexec_v1_workspace_requirement_init(&required);
        if (idxexec_v1_plan_query_workspace(weight_plan->plan, 1, &required) !=
                IDXEXEC_V1_SUCCESS) return nullptr;
        idxexec_v1_workspace scratch;
        idxexec_v1_workspace_init(&scratch);
        scratch.data = workspace_pair_luts(runtime_workspace, k);
        scratch.bytes = required.bytes;

        auto prepared = std::unique_ptr<OperationDescActivationSegment>(
                new (std::nothrow) OperationDescActivationSegment());
        if (!prepared) return nullptr;
        prepared->weight_plan = std::move(weight_plan);
        prepared->output_begin = output_begin;
        prepared->output_rows = segment_rows;
        prepared->first_tile = segment_index * segment_tiles;
        prepared->tile_count = segment_tiles;
        const uint32_t prepare_status = idxexec_v1_prepare_activations(prepared->weight_plan->plan,
                prepared->weight_plan->weights, &inputs, &scratch, nullptr,
                &prepared->activations);
        if (prepare_status != IDXEXEC_V1_SUCCESS) return nullptr;
        context->segments.push_back(std::move(prepared));
    }
    context->calls_remaining.store(output_tiles, std::memory_order_relaxed);
    return context.release();
}

OperationDescActivationContext * prepare_operation_desc_activations(
        const char * name, size_t k, size_t n, void * runtime_workspace,
        const int8_t * q8_codes, const float * activation_scales,
        uint32_t activation_bits) {
    try {
        return prepare_operation_desc_activations_impl(name, k, n, runtime_workspace,
                q8_codes, activation_scales, activation_bits);
    } catch (const std::bad_alloc &) {
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

bool find_tensor_prefix(const char * name, size_t k, size_t n, const tensor_entry ** result) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_PREFIX_ROWS");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled || !name) return false;
    const sidecar_state & data = sidecar();
    if (!data.valid) return false;

    struct lookup_cache_entry {
        std::string name;
        size_t input_columns = 0;
        size_t output_rows = 0;
        const tensor_entry * tensor = nullptr;
        bool valid = false;
    };
    static thread_local std::array<lookup_cache_entry, 2> cache;
    lookup_cache_entry & cached = cache[1];
    if (cached.valid && cached.input_columns == k && cached.output_rows == n && cached.name == name) {
        if (cached.tensor) *result = cached.tensor;
        return cached.tensor != nullptr;
    }

    const auto found = data.tensors.find(name);
    const tensor_entry * tensor = found == data.tensors.end() ? nullptr : &found->second;
    const size_t k_prefix_block = data.version == 9 ? kQ2Block : kQ1Block;
    const bool input_prefix = tensor && k != 0 && k <= tensor->input_columns &&
            (k == tensor->input_columns || k % k_prefix_block == 0);
    const bool output_prefix = tensor && n != 0 && n <= tensor->output_rows;
    if (!input_prefix || !output_prefix) tensor = nullptr;
    cached.name = name;
    cached.input_columns = k;
    cached.output_rows = n;
    cached.tensor = tensor;
    cached.valid = true;
    if (!tensor) return false;
    *result = tensor;
    return true;
}

std::shared_ptr<OperationDescWeightPlan> operation_desc_mmid_weight_plan(
        const char * name, size_t k, size_t n, size_t experts, size_t expert_base,
        size_t tokens, size_t routes_per_token, size_t activation_channels,
        const tensor_entry * tensor) {
    if (sidecar().version != 2 || !name || !tensor ||
        tensor->format_version != 2 || tensor->input_columns != k || n == 0 ||
        experts == 0 || experts > UINT32_MAX || expert_base > UINT32_MAX ||
        tokens == 0 || routes_per_token == 0 || routes_per_token > UINT32_MAX ||
        activation_channels == 0 || activation_channels > UINT32_MAX ||
        routes_per_token % activation_channels != 0 ||
        (tensor->weight_scale_inputs != 64 && tensor->weight_scale_inputs != 128) ||
        k % tensor->weight_scale_inputs != 0 || k % 128 != 0 || k % 4 != 0) return {};

    const size_t tiles_per_expert = n / kTileOutputs + (n % kTileOutputs != 0);
    if (tiles_per_expert == 0 || tiles_per_expert > SIZE_MAX / kTileOutputs) return {};
    const size_t padded_rows_per_expert = tiles_per_expert * kTileOutputs;
    if (experts > SIZE_MAX / padded_rows_per_expert) return {};
    const size_t local_padded_rows = experts * padded_rows_per_expert;
    if (local_padded_rows > tensor->output_rows ||
        tensor->output_rows % padded_rows_per_expert != 0) return {};
    const size_t full_experts = tensor->output_rows / padded_rows_per_expert;
    if (full_experts > size_t(std::numeric_limits<int32_t>::max()) + 1u ||
        expert_base > full_experts || experts > full_experts - expert_base ||
        tensor->tiles.size() != full_experts * tiles_per_expert) return {};

    const size_t quartets = k / 4;
    const size_t scale_groups = k / tensor->weight_scale_inputs;
    if (quartets > SIZE_MAX / kTileOutputs ||
        scale_groups > SIZE_MAX / (kTileOutputs * sizeof(uint16_t))) return {};
    const size_t code_tile_bytes = quartets * kTileOutputs;
    const size_t scale_tile_bytes = scale_groups * kTileOutputs * sizeof(uint16_t);
    if (code_tile_bytes > SIZE_MAX - scale_tile_bytes) return {};
    const size_t tile_stride = code_tile_bytes + scale_tile_bytes;
    if (tile_stride == 0 || tiles_per_expert > SIZE_MAX / tile_stride ||
        expert_base > SIZE_MAX / tiles_per_expert) return {};
    const size_t expert_stride = tiles_per_expert * tile_stride;
    const size_t first_tile = expert_base * tiles_per_expert;
    if (first_tile > tensor->tiles.size() ||
        experts * tiles_per_expert > tensor->tiles.size() - first_tile) return {};

    const auto & file = sidecar().file;
    const tile_offsets & first = tensor->tiles[first_tile];
    if (first.codes > file.size || first.scales > file.size ||
        code_tile_bytes > file.size - first.codes ||
        scale_tile_bytes > file.size - first.scales ||
        first.scales != first.codes + code_tile_bytes) return {};
    const size_t first_full_tile = first_tile;
    for (size_t tile = 0; tile < experts * tiles_per_expert; ++tile) {
        const size_t global_tile = first_full_tile + tile;
        if (global_tile > (SIZE_MAX - tensor->tiles.front().codes) / tile_stride) return {};
        const size_t expected_codes = tensor->tiles.front().codes + global_tile * tile_stride;
        if (tensor->tiles[global_tile].codes != expected_codes ||
            tensor->tiles[global_tile].scales != expected_codes + code_tile_bytes ||
            expected_codes > file.size || code_tile_bytes > file.size - expected_codes ||
            tensor->tiles[global_tile].scales > file.size ||
            scale_tile_bytes > file.size - tensor->tiles[global_tile].scales) return {};
    }

    if (uint64_t(tokens) > std::numeric_limits<uint64_t>::max() /
            uint64_t(routes_per_token)) return {};
    const uint64_t route_rows = uint64_t(tokens) * uint64_t(routes_per_token);
    if (route_rows > SIZE_MAX) return {};
    const std::string key = std::string("topk|") + name + "|" + std::to_string(k) + "|" +
            std::to_string(n) + "|" + std::to_string(experts) + "|" +
            std::to_string(expert_base) + "|" + std::to_string(tokens) + "|" +
            std::to_string(routes_per_token) + "|" +
            std::to_string(activation_channels) + "|" +
            std::to_string(tensor->weight_scale_inputs) + "|" +
            std::to_string(reinterpret_cast<uintptr_t>(tensor));
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<OperationDescWeightPlan>> cache;
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;

    auto candidate = std::make_shared<OperationDescWeightPlan>();
    auto & op = candidate->operation;
    idxexec_v1_operation_desc_init(&op);
    op.shape = {route_rows, n, k};
    op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
    op.weight_encoding = IDXEXEC_V1_ENCODING_TERNARY_PAIR_NIBBLES;
    op.activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
    op.activation_encoding = IDXEXEC_V1_ACTIVATION_BLOCKED_I8_EMBEDDED_SCALE;
    op.activation_code_type = IDXEXEC_V1_SCALAR_U8;
    op.activation_scale.type = IDXEXEC_V1_SCALAR_F16;
    op.activation_scale.block_items = uint32_t(kQ8Block);
    op.activation_block_stride_bytes = sizeof(block_q8_0);
    op.activation_code_offset_bytes = offsetof(block_q8_0, qs);
    op.activation_code_stride_bytes = 1;
    op.activation_scale_offset_bytes = offsetof(block_q8_0, d);
    op.weight_scale.type = IDXEXEC_V1_SCALAR_F16;
    op.weight_scale.block_items = uint32_t(tensor->weight_scale_inputs);
    op.routing_kind = IDXEXEC_V1_ROUTING_TOPK_PER_TOKEN;
    op.global_expert_count = uint32_t(full_experts);
    op.routes_per_token = uint32_t(routes_per_token);
    op.activation_mapping = IDXEXEC_V1_ACTIVATION_MAP_CYCLIC_CHANNELS;
    op.activation_channels_per_token = uint32_t(activation_channels);

    idxexec_v1_target target;
    idxexec_v1_target_init(&target);
    target.backend = IDXEXEC_V1_BACKEND_CPU;
    idxexec_v1_optimization_policy policy;
    idxexec_v1_optimization_policy_init(&policy);
    if (idxexec_v1_compile(&op, &target, &policy, &candidate->plan) !=
            IDXEXEC_V1_SUCCESS) return {};

    const uint64_t code_extent[4] = {experts, tiles_per_expert, quartets, kTileOutputs};
    const uint64_t code_stride[4] = {expert_stride, tile_stride, kTileOutputs, 1};
    const uint64_t scale_extent[4] = {experts, tiles_per_expert,
            scale_groups, kTileOutputs};
    const uint64_t scale_stride[4] = {expert_stride, tile_stride,
            kTileOutputs * sizeof(uint16_t), sizeof(uint16_t)};
    idxexec_v1_weight_inputs weights;
    idxexec_v1_weight_inputs_init(&weights);
    set_view(&weights.codes, file.data + first.codes, file.size - first.codes,
            IDXEXEC_V1_SCALAR_U8, IDXEXEC_V1_MEMORY_HOST, 4, code_extent, code_stride);
    weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_KQUARTET;
    set_view(&weights.scales, file.data + first.scales, file.size - first.scales,
            IDXEXEC_V1_SCALAR_F16, IDXEXEC_V1_MEMORY_HOST, 4, scale_extent, scale_stride);
    weights.scales_layout = IDXEXEC_V1_SCALE_LAYOUT_EXPERT_TILE32_GROUP_LANE;
    weights.expert_placement = IDXEXEC_V1_EXPERT_PLACEMENT_CONTIGUOUS_RANGE;
    weights.global_expert_base = uint32_t(expert_base);
    if (idxexec_v1_prepare_weights(candidate->plan, &weights, nullptr,
            &candidate->weights) != IDXEXEC_V1_SUCCESS) return {};
    const char * profile = std::getenv("GGML_CPU_TERNARY4_PROFILE");
    if (profile && profile[0] == '1') {
        static std::atomic_flag kernel_reported = ATOMIC_FLAG_INIT;
        if (!kernel_reported.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "[ternary4-runtime] OperationDesc MMID selected kernel=%s\n",
                    [&] {
                        idxexec_v1_plan_info info;
                        idxexec_v1_plan_info_init(&info);
                        return idxexec_v1_plan_get_info(candidate->plan, &info) == IDXEXEC_V1_SUCCESS
                                && info.kernel_id ? info.kernel_id : "<unknown>";
                    }());
        }
    }
    cache.emplace(key, candidate);
    return candidate;
}

struct OperationDescMmidContext {
    std::shared_ptr<OperationDescWeightPlan> weight_plan;
    idxexec_v1_prepared_activations * activations = nullptr;
    std::atomic<size_t> workers_remaining{0};

    ~OperationDescMmidContext() {
        idxexec_v1_prepared_activations_destroy(activations);
    }
};

std::shared_ptr<OperationDescWeightPlan> operation_desc_mmid_plan(
        const char * name, size_t k, size_t n, size_t experts, size_t expert_base,
        size_t tokens, size_t routes_per_token, size_t activation_channels) {
    if (!name || sidecar().version != 2 || pair_qn_requested() ||
        direct_q4_requested() || q8_to_q4_step() != 0.0f ||
        q8_to_q6_enabled() || q8_to_q7_enabled() ||
        scale_fusion_requested() || hybrid_tensor_split_requested() ||
        k % 128 != 0) return {};
    const size_t tiles = n / kTileOutputs + (n % kTileOutputs != 0);
    if (tiles == 0 || tiles > SIZE_MAX / kTileOutputs ||
        experts > SIZE_MAX / (tiles * kTileOutputs)) return {};
    const size_t local_padded_rows = experts * tiles * kTileOutputs;
    const tensor_entry * tensor = nullptr;
    if (!find_tensor_prefix(name, k, local_padded_rows, &tensor)) return {};
    return operation_desc_mmid_weight_plan(name, k, n, experts, expert_base,
            tokens, routes_per_token, activation_channels, tensor);
}

size_t activation_offset() {
    return align_up(sizeof(workspace_header), 64);
}

size_t route_data_offset(size_t k) {
    size_t end;
    if (!add_size(activation_offset(), k, &end)) return 0;
    return align_up(end, 64);
}

size_t pair_lut_offset(size_t k) {
    return route_data_offset(k);
}

bool scale_fusion_requested() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_SCALE_FUSION");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

bool pair_v6_default_kernel_requested() {
    static const bool use_generic = [] {
        const char * requested = std::getenv("GGML_CPU_TERNARY4_KERNEL");
        return !requested || requested[0] == '\0' || std::strcmp(requested, "auto") == 0;
    }();
    return use_generic;
}

bool pair_v6_mask_hoist_requested() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_PAIR_V6_MASK_HOIST");
        if (!value) value = std::getenv("GGML_CPU_TERNARY4_G64_MASK_HOIST");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

size_t routed_rows_offset(size_t k) {
    return route_data_offset(k);
}

size_t scale_offset(size_t k, uint32_t version) {
    const size_t rows = k / kInputsPerCode;
    size_t row_bytes = 128;
    // Sidecar v9 OperationDesc QN preparation uses compact pair LUTs.
    if (version == 9) {
        row_bytes = 64;
        // OperationDesc QN preparation writes its pair LUTs and adjusted
        // activation scales into the scratch region beginning at route_data.
        // Keep Runtime's source scale array beyond that queried scratch.
        if (q8_to_q7_enabled() || q8_to_q6_enabled()) row_bytes = 128;
    }
    // OperationDesc stores QN pair LUTs and adjusted activation scales in its
    // queried scratch region. Keep the Runtime scale array beyond that region.
    if (version == 2 && pair_qn_requested()) row_bytes = 128;
    if (version == 8) row_bytes = 64; // OperationDesc pair-v6 activation LUT per quartet.
    if (row_bytes != 0 && rows > std::numeric_limits<size_t>::max() / row_bytes) return 0;
    const size_t groups = k / kInputsPerCode;
    size_t base = route_data_offset(k);
    size_t end;
    if (!add_size(base, groups * row_bytes, &end)) return 0;
    return align_up(end, 64);
}

bool q8_to_q4_lowrank_requested() {
    const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_FACTORS_PATH");
    return value && value[0];
}

size_t q8_to_q4_latent_offset(size_t k, uint32_t version) {
    size_t end;
    if (!add_size(scale_offset(k, version), (k / kQ8Block) * sizeof(float), &end)) return 0;
    return align_up(end, 64);
}

uint8_t * workspace_pair_luts(void * workspace, size_t k) {
    return static_cast<uint8_t *>(workspace) + pair_lut_offset(k);
}

const uint8_t * workspace_pair_luts(const void * workspace, size_t k) {
    return static_cast<const uint8_t *>(workspace) + pair_lut_offset(k);
}

const uint8_t ** workspace_pair_rows(void * workspace, size_t k) {
    return reinterpret_cast<const uint8_t **>(
            static_cast<uint8_t *>(workspace) + pair_lut_offset(k));
}

const uint8_t * const * workspace_pair_rows(const void * workspace, size_t k) {
    return reinterpret_cast<const uint8_t * const *>(
            static_cast<const uint8_t *>(workspace) + pair_lut_offset(k));
}

int32_t * workspace_routed_rows(void * workspace, size_t k) {
    return reinterpret_cast<int32_t *>(static_cast<uint8_t *>(workspace) + routed_rows_offset(k));
}

const int32_t * workspace_routed_rows(const void * workspace, size_t k) {
    return reinterpret_cast<const int32_t *>(static_cast<const uint8_t *>(workspace) + routed_rows_offset(k));
}

float * workspace_scales(void * workspace, size_t k, uint32_t version) {
    return reinterpret_cast<float *>(static_cast<uint8_t *>(workspace) + scale_offset(k, version));
}

const float * workspace_scales(const void * workspace, size_t k, uint32_t version) {
    return reinterpret_cast<const float *>(static_cast<const uint8_t *>(workspace) + scale_offset(k, version));
}

size_t workspace_bytes(size_t k, uint32_t version, size_t workers) {
    (void) workers;
    const size_t scales = scale_offset(k, version);
    if (scales == 0) return 0;
    size_t end;
    if (!add_size(scales, (k / kQ8Block) * sizeof(float), &end)) return 0;
    if (version == 9 && q8_to_q4_step() > 0.0f && q8_to_q4_lowrank_requested()) {
        const size_t latent = align_up(end, 64);
        if (latent == 0 || latent > std::numeric_limits<size_t>::max() - 64) return 0;
        end = latent + 64; // room for up to 16 FP32 residual projections
    }
    return end;
}

} // namespace


static uint8_t pair_qn_activation_bits() {
    static const uint8_t bits = [] {
        const char * requested = std::getenv("GGML_CPU_TERNARY4_KERNEL");
        if (!requested) return uint8_t(0);
        if (std::strcmp(requested, "indexed-matvec-ternary4-pair-v6-q7-bytepair-avx2") == 0) return uint8_t(7);
        if (std::strcmp(requested, "indexed-matvec-ternary4-pair-v6-q6-bytepair-avx2") == 0) return uint8_t(6);
        if (std::strcmp(requested, "indexed-matvec-ternary4-pair-v6-q5-bytepair-avx2") == 0) return uint8_t(5);
        if (std::strcmp(requested, "indexed-matvec-ternary4-pair-v6-q4-bytepair-avx2") == 0) return uint8_t(4);
        return uint8_t(0);
    }();
    return bits;
}

static bool pair_qn_requested() {
    return pair_qn_activation_bits() != 0;
}

static bool direct_q4_requested() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_DIRECT");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Experimental Q8_0 -> signed-Q4 preparation. The source quantized weights,
// sidecar v9 selectors, and the pair-QN consumer remain unchanged. `step` is
// measured in Q8 code units; the activation scale is multiplied by the same
// step so the integer dot retains the original real-valued units.
static float q8_to_q4_step() {
    static const float step = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_STEP");
        if (!value || !value[0]) return 0.0f;
        char * end = nullptr;
        const float parsed = std::strtof(value, &end);
        return end != value && *end == '\0' && std::isfinite(parsed) &&
                parsed > 0.0f && parsed < 256.0f ? parsed : 0.0f;
    }();
    return step;
}

static bool q8_to_q6_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q6_FROM_Q8");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool q8_to_q6_phase_matches(int execution_phase) {
    static const int policy = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q6_FROM_Q8_PHASE");
        if (!value || !value[0] || std::strcmp(value, "prefill") == 0) return kExecutionPhasePrefill;
        if (std::strcmp(value, "all") == 0) return 0;
        if (std::strcmp(value, "decode") == 0) return kExecutionPhaseDecode;
        return -1;
    }();
    return policy == 0 || (policy > 0 && execution_phase == policy);
}

static bool q8_to_q7_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q7_FROM_Q8");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool q8_to_q7_phase_matches(int execution_phase) {
    static const int policy = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q7_FROM_Q8_PHASE");
        if (!value || !value[0] || std::strcmp(value, "prefill") == 0) return kExecutionPhasePrefill;
        if (std::strcmp(value, "all") == 0) return 0;
        if (std::strcmp(value, "decode") == 0) return kExecutionPhaseDecode;
        return -1;
    }();
    return policy == 0 || (policy > 0 && execution_phase == policy);
}

static int q8_to_q4_phase_policy() {
    static const int policy = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_PHASE");
        if (!value || !value[0] || std::strcmp(value, "all") == 0) return 0;
        if (std::strcmp(value, "prefill") == 0) return kExecutionPhasePrefill;
        if (std::strcmp(value, "decode") == 0) return kExecutionPhaseDecode;
        return -1;
    }();
    return policy;
}

static bool q8_to_q4_phase_matches(int execution_phase) {
    const int policy = q8_to_q4_phase_policy();
    return policy == 0 || (policy > 0 &&
            execution_phase == policy);
}

static int round_q8_to_q4_even(int code, float step) {
    const float magnitude = std::fabs(float(code)) / step;
    const float integral_f = std::floor(magnitude);
    const int integral = int(integral_f);
    const float remainder = magnitude - integral_f;
    const int rounded = integral + int(remainder > 0.5f ||
            (remainder == 0.5f && (integral & 1) != 0));
    const int clipped = std::min(7, rounded);
    return code < 0 ? -clipped : clipped;
}

static bool q8_to_q4_scope_matches(const char * tensor_name) {
    const char * only_tensor = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_TENSOR");
    if (only_tensor && only_tensor[0] &&
        (!tensor_name || std::strcmp(only_tensor, tensor_name) != 0)) return false;
    // Optional comma-separated substring allowlist; exact TENSOR and this
    // list are conjunctive, entries in the list are alternatives.
    static const std::vector<std::string> tensor_filters = [] {
        std::vector<std::string> result;
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_TENSORS");
        if (!value || !value[0]) return result;
        const char * begin = value;
        for (const char * cur = value;; ++cur) {
            if (*cur == ',' || *cur == '\0') {
                if (cur != begin) result.emplace_back(begin, size_t(cur - begin));
                if (*cur == '\0') break;
                begin = cur + 1;
            }
        }
        return result;
    }();
    if (!tensor_filters.empty()) {
        if (!tensor_name) return false;
        const bool selected = std::any_of(tensor_filters.begin(), tensor_filters.end(),
                [tensor_name](const std::string & filter) {
                    return std::strstr(tensor_name, filter.c_str()) != nullptr;
                });
        if (!selected) return false;
    }
    static const int scope = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_SCOPE");
        if (!value || !value[0] || std::strcmp(value, "all") == 0) return 0;
        if (std::strcmp(value, "dense") == 0) return 1;
        if (std::strcmp(value, "expert") == 0) return 2;
        return -1;
    }();
    if (scope == 0) return true;
    if (scope < 0 || !tensor_name) return false;
    const bool expert = std::strstr(tensor_name, "_exps.") != nullptr ||
                        std::strstr(tensor_name, "_shexp.") != nullptr;
    return scope == 1 ? !expert : expert;
}

static bool q8_to_q6_scope_matches(const char * tensor_name) {
    // Optional comma-separated substring allowlist. Empty means all eligible
    // sidecar-v9 tensors, preserving the original experiment's behavior.
    static const std::vector<std::string> tensor_filters = [] {
        std::vector<std::string> result;
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q6_FROM_Q8_TENSORS");
        if (!value || !value[0]) return result;
        const char * begin = value;
        for (const char * cur = value;; ++cur) {
            if (*cur == ',' || *cur == '\0') {
                if (cur != begin) result.emplace_back(begin, size_t(cur - begin));
                if (*cur == '\0') break;
                begin = cur + 1;
            }
        }
        return result;
    }();
    if (tensor_filters.empty()) return true;
    if (!tensor_name) return false;
    return std::any_of(tensor_filters.begin(), tensor_filters.end(),
            [tensor_name](const std::string & filter) {
                return std::strstr(tensor_name, filter.c_str()) != nullptr;
            });
}

struct q8_to_q4_lowrank_state {
    bool enabled = false;
    bool valid = false;
    std::string tensor;
    size_t k = 0;
    size_t n = 0;
    size_t rank = 0;
    std::vector<float> left;
    std::vector<float> right;
};

static const q8_to_q4_lowrank_state & q8_to_q4_lowrank() {
    static const q8_to_q4_lowrank_state state = [] {
        q8_to_q4_lowrank_state result;
        const char * path = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_FACTORS_PATH");
        const char * tensor = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_FACTORS_TENSOR");
        if (!path || !path[0] || !tensor || !tensor[0]) return result;
        result.enabled = true;
        result.tensor = tensor;
        std::FILE * file = std::fopen(path, "rb");
        if (!file) return result;
        uint8_t header[20]{};
        const size_t header_read = std::fread(header, 1, sizeof(header), file);
        const uint32_t k = header_read == sizeof(header) ? get_u32(header + 8) : 0;
        const uint32_t n = header_read == sizeof(header) ? get_u32(header + 12) : 0;
        const uint32_t rank = header_read == sizeof(header) ? get_u32(header + 16) : 0;
        if (header_read != sizeof(header) || std::memcmp(header, "TQ4LR001", 8) != 0 ||
            k == 0 || n == 0 || rank == 0 || rank > 16 ||
            size_t(k) > std::numeric_limits<size_t>::max() / rank ||
            size_t(rank) > std::numeric_limits<size_t>::max() / n) {
            std::fclose(file);
            return result;
        }
        result.k = k;
        result.n = n;
        result.rank = rank;
        result.left.resize(size_t(k) * rank);
        result.right.resize(size_t(rank) * n);
        const size_t left_read = std::fread(result.left.data(), sizeof(float), result.left.size(), file);
        const size_t right_read = std::fread(result.right.data(), sizeof(float), result.right.size(), file);
        const int trailing = std::fgetc(file);
        const int close_result = std::fclose(file);
        result.valid = left_read == result.left.size() && right_read == result.right.size() &&
                trailing == EOF && close_result == 0;
        if (!result.valid) {
            result.left.clear();
            result.right.clear();
        }
        return result;
    }();
    return state;
}

static float * workspace_q8_to_q4_latent(void * workspace, size_t k, uint32_t version) {
    const size_t offset = q8_to_q4_latent_offset(k, version);
    return offset == 0 ? nullptr : reinterpret_cast<float *>(
            static_cast<uint8_t *>(workspace) + offset);
}

static bool prepare_q8_to_q4_lowrank(const char * tensor_name,
                                     const block_q8_0 * q8,
                                     size_t k,
                                     float step,
                                     void * workspace,
                                     uint32_t version) {
    const q8_to_q4_lowrank_state & factors = q8_to_q4_lowrank();
    if (!factors.enabled || !tensor_name || factors.tensor != tensor_name) return true;
    if (!factors.valid || factors.k != k || !q8 || !workspace || step <= 0.0f) return false;
    float * latent = workspace_q8_to_q4_latent(workspace, k, version);
    if (!latent) return false;
    const size_t blocks = k / kQ8Block;
    for (size_t r = 0; r < factors.rank; ++r) {
        float acc = 0.0f;
        for (size_t i = 0; i < k; ++i) {
            const size_t block = i / kQ8Block;
            const float scale8 = ggml_fp16_to_fp32(q8[block].d);
            const int q8_code = int(q8[block].qs[i % kQ8Block]);
            const int q4_code = round_q8_to_q4_even(q8_code, step);
            const float value8 = float(q8_code) * scale8;
            const float value4 = float(q4_code) * (scale8 * step);
            const float residual = value8 - value4;
            acc = std::fma(residual, factors.left[i * factors.rank + r], acc);
        }
        latent[r] = acc;
    }
    for (size_t r = factors.rank; r < 16; ++r) latent[r] = 0.0f;
    GGML_UNUSED(blocks);
    return true;
}

static bool apply_q8_to_q4_lowrank(const char * tensor_name,
                                   size_t output_rows,
                                   size_t tile_index,
                                   const void * workspace,
                                   size_t k,
                                   uint32_t version,
                                   float output[32]) {
    const q8_to_q4_lowrank_state & factors = q8_to_q4_lowrank();
    if (!factors.enabled || !tensor_name || factors.tensor != tensor_name) return true;
    if (!factors.valid || factors.k != k || factors.n != output_rows || !workspace ||
        tile_index > output_rows / 32) return false;
    const size_t offset = q8_to_q4_latent_offset(k, version);
    if (offset == 0) return false;
    const float * latent = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(workspace) + offset);
    const size_t row = tile_index * 32;
    const size_t count = std::min(size_t(32), output_rows - row);
    for (size_t i = 0; i < count; ++i) {
        float correction = 0.0f;
        for (size_t r = 0; r < factors.rank; ++r) {
            correction = std::fma(latent[r], factors.right[r * factors.n + row + i], correction);
        }
        output[i] += correction;
    }
    return true;
}

static bool capture_q8_activation_row(const char * tensor_name,
                                      const block_q8_0 * q8,
                                      size_t k) {
    if (!tensor_name) return true;

    std::string output_path;
    const char * requested_names = std::getenv("GGML_CPU_TERNARY4_CAPTURE_Q8_TENSORS");
    if (requested_names && requested_names[0]) {
        bool requested = false;
        const size_t name_length = std::strlen(tensor_name);
        for (const char * token = requested_names; *token;) {
            const char * comma = std::strchr(token, ',');
            const size_t token_length = comma ? size_t(comma - token) : std::strlen(token);
            if (token_length == name_length && std::memcmp(token, tensor_name, name_length) == 0) {
                requested = true;
                break;
            }
            if (!comma) break;
            token = comma + 1;
        }
        if (!requested) return true;

        const char * directory = std::getenv("GGML_CPU_TERNARY4_CAPTURE_Q8_DIR");
        if (!directory || !directory[0]) return false;
        for (const char * c = tensor_name; *c; ++c) {
            const bool safe = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') ||
                    (*c >= '0' && *c <= '9') || *c == '_' || *c == '-' || *c == '.';
            if (!safe) return false;
        }
        output_path = directory;
        if (output_path.back() != '/') output_path.push_back('/');
        output_path += tensor_name;
        output_path += ".raw";
    } else {
        const char * requested_name = std::getenv("GGML_CPU_TERNARY4_CAPTURE_Q8_TENSOR");
        if (!requested_name || !requested_name[0] ||
            std::strcmp(requested_name, tensor_name) != 0) return true;
        const char * path = std::getenv("GGML_CPU_TERNARY4_CAPTURE_Q8_PATH");
        if (!path || !path[0]) return false;
        output_path = path;
    }
    if (!q8 || k == 0 || k % kQ8Block != 0) return false;

    static std::mutex capture_mutex;
    std::lock_guard<std::mutex> lock(capture_mutex);
    std::vector<uint8_t> row(k + (k / kQ8Block) * sizeof(uint16_t));
    uint8_t * codes = row.data();
    uint16_t * scales = reinterpret_cast<uint16_t *>(codes + k);
    for (size_t block = 0; block < k / kQ8Block; ++block) {
        std::memcpy(codes + block * kQ8Block, q8[block].qs, kQ8Block);
        scales[block] = q8[block].d;
    }
    std::FILE * file = std::fopen(output_path.c_str(), "ab");
    if (!file) return false;
    const size_t written = std::fwrite(row.data(), 1, row.size(), file);
    const int close_result = std::fclose(file);
    if (written != row.size() || close_result != 0) return false;
    static std::unordered_map<std::string, bool> reported;
    if (!reported[tensor_name]) {
        std::fprintf(stderr, "[ternary4-runtime] Q8 activation capture active for tensor=%s\n",
                     tensor_name);
        reported[tensor_name] = true;
    }
    return true;
}

static bool apply_q8_to_q4_output_bias(const char * tensor_name,
                                       size_t output_rows,
                                       size_t tile_index,
                                       float output[32]) {
    static std::once_flag once;
    static bool enabled = false;
    static bool valid = false;
    static std::string target;
    static std::vector<float> bias;
    std::call_once(once, [] {
        const char * path = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_BIAS_PATH");
        const char * name = std::getenv("GGML_CPU_TERNARY4_Q4_FROM_Q8_BIAS_TENSOR");
        if (!path || !path[0] || !name || !name[0]) return;
        enabled = true;
        target = name;
        std::FILE * file = std::fopen(path, "rb");
        if (!file) return;
        if (std::fseek(file, 0, SEEK_END) != 0) { std::fclose(file); return; }
        const long bytes = std::ftell(file);
        if (bytes <= 0 || bytes % long(sizeof(float)) != 0 ||
            std::fseek(file, 0, SEEK_SET) != 0) { std::fclose(file); return; }
        bias.resize(size_t(bytes) / sizeof(float));
        const size_t count = std::fread(bias.data(), sizeof(float), bias.size(), file);
        const int close_result = std::fclose(file);
        valid = count == bias.size() && close_result == 0;
        if (!valid) bias.clear();
    });
    if (!enabled || !tensor_name || target != tensor_name) return true;
    if (!valid || bias.size() != output_rows || tile_index > output_rows / 32) return false;
    const size_t row = tile_index * 32;
    const size_t count = std::min(size_t(32), output_rows - row);
    for (size_t i = 0; i < count; ++i) output[i] += bias[row + i];
    return true;
}

static float direct_q4_clip_factor() {
    static const float factor = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_CLIP");
        if (!value || !value[0]) return 1.0f;
        char * end = nullptr;
        const float parsed = std::strtof(value, &end);
        return end != value && *end == '\0' && std::isfinite(parsed) && parsed > 0.0f
                ? parsed : 1.0f;
    }();
    return factor;
}

static bool direct_q4_scope_matches(bool is_mmid) {
    static const int scope = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_DIRECT_SCOPE");
        if (!value || !value[0] || std::strcmp(value, "all") == 0) return 0;
        if (std::strcmp(value, "dense") == 0) return 1;
        if (std::strcmp(value, "expert") == 0) return 2;
        return -1;
    }();
    return scope == 0 || (scope == 1 && !is_mmid) || (scope == 2 && is_mmid);
}

static bool direct_q4_scalar_prep_requested() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_TERNARY4_Q4_SCALAR_PREP");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

#if defined(__AVX2__)
static void build_direct_q4_pair_lut(const int32_t * q, uint8_t * lut) {
    std::memset(lut, 0, 64);
    const int8_t first[9] = {
        int8_t(-q[0] - q[1]), int8_t(-q[1]), int8_t(q[0] - q[1]),
        int8_t(-q[0]), 0, int8_t(q[0]), int8_t(-q[0] + q[1]),
        int8_t(q[1]), int8_t(q[0] + q[1]),
    };
    const int8_t second[9] = {
        int8_t(-q[2] - q[3]), int8_t(-q[3]), int8_t(q[2] - q[3]),
        int8_t(-q[2]), 0, int8_t(q[2]), int8_t(-q[2] + q[3]),
        int8_t(q[3]), int8_t(q[2] + q[3]),
    };
    std::memcpy(lut, first, sizeof(first));
    std::memcpy(lut + 32, second, sizeof(second));
}

static bool prepare_direct_q4_avx2(const float * input, size_t blocks, float clip,
                                   int8_t * activations, float * scales,
                                   uint8_t * pair_luts) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 infinity = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 lower = _mm256_set1_ps(-7.0f);
    const __m256 upper = _mm256_set1_ps(7.0f);
    alignas(32) int32_t quantized[kQ8Block];
    for (size_t block = 0; block < blocks; ++block) {
        const float * src = input + block * kQ8Block;
        __m256 max_abs = _mm256_setzero_ps();
        for (size_t i = 0; i < kQ8Block; i += 8) {
            const __m256 values = _mm256_loadu_ps(src + i);
            const __m256 absolute = _mm256_and_ps(values, abs_mask);
            if (_mm256_movemask_ps(_mm256_cmp_ps(absolute, infinity, _CMP_LT_OQ)) != 0xff) {
                return false;
            }
            max_abs = _mm256_max_ps(max_abs, absolute);
        }
        alignas(32) float max_lanes[8];
        _mm256_store_ps(max_lanes, max_abs);
        float absmax = 0.0f;
        for (float value : max_lanes) absmax = std::max(absmax, value);
        const float scale = absmax > 0.0f ? (absmax * clip) / 7.0f : 1.0f;
        if (!std::isfinite(scale) || scale <= 0.0f) return false;
        scales[block] = scale;
        const __m256 scale_v = _mm256_set1_ps(scale);
        for (size_t i = 0; i < kQ8Block; i += 8) {
            __m256 values = _mm256_div_ps(_mm256_loadu_ps(src + i), scale_v);
            values = _mm256_min_ps(upper, _mm256_max_ps(lower, values));
            values = _mm256_round_ps(values,
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256i q = _mm256_cvttps_epi32(values);
            _mm256_store_si256(reinterpret_cast<__m256i *>(quantized + i), q);
        }
        for (size_t i = 0; i < kQ8Block; ++i) {
            activations[block * kQ8Block + i] = int8_t(quantized[i] * 16);
        }
        const size_t first_group = block * (kQ8Block / 4);
        for (size_t group = 0; group < kQ8Block / 4; ++group) {
            build_direct_q4_pair_lut(quantized + group * 4,
                    pair_luts + (first_group + group) * 64);
        }
    }
    return true;
}
#endif


extern "C" bool ggml_ternary4_sidecar_is_enabled(void) {
    const char * sidecar_path = std::getenv("GGML_CPU_TERNARY4_SIDECAR");
    if (!sidecar_path || !sidecar_path[0]) return false;
    const sidecar_state & data = sidecar();
    if (!data.valid) return false;
    if (data.version != 2 && data.version != 8 && data.version != 9) return false;
    if (q8_to_q4_step() > 0.0f || direct_q4_requested()) return false;
    if (data.version == 8 && (q8_to_q6_enabled() || q8_to_q7_enabled() ||
                              pair_qn_requested())) return false;
    return true;
}

extern "C" bool ggml_ternary4_bytepair_mode_enabled_for(const char * tensor_name, bool is_mmid,
                                                          int execution_phase) {
    if (!ggml_ternary4_sidecar_is_enabled()) return false;
    const uint32_t version = sidecar().version;
    if (version == 2 && pair_qn_requested()) return true;
    if (direct_q4_requested() && direct_q4_scope_matches(is_mmid)) return true;
    return version == 9 &&
            ((q8_to_q4_step() > 0.0f && q8_to_q4_phase_matches(execution_phase) &&
              q8_to_q4_scope_matches(tensor_name)) ||
             (q8_to_q6_enabled() && q8_to_q6_phase_matches(execution_phase) &&
              q8_to_q6_scope_matches(tensor_name)) ||
             (q8_to_q7_enabled() && q8_to_q7_phase_matches(execution_phase)));
}

extern "C" bool ggml_ternary4_direct_q4_enabled(bool is_mmid) {
    return direct_q4_requested() && direct_q4_scope_matches(is_mmid) &&
            ggml_ternary4_sidecar_is_enabled();
}

extern "C" bool ggml_ternary4_tensor_supported(const char * name,
                                               int64_t input_columns,
                                               int64_t output_rows) {
    if (!ggml_ternary4_sidecar_is_enabled()) return false;
    const size_t scale_block = sidecar().version == 9 ? kQ2Block : kQ1Block;
    if (input_columns <= 0 || output_rows <= 0 || input_columns % int64_t(scale_block) != 0 ||
        input_columns % int64_t(kQ8Block) != 0) return false;
    const tensor_entry * tensor = nullptr;
    if (!find_tensor(name, size_t(input_columns), size_t(output_rows), &tensor) &&
        !find_tensor_prefix(name, size_t(input_columns), size_t(output_rows), &tensor)) return false;
    uint32_t activation_bits = 8;
    if (sidecar().version == 2 && pair_qn_requested()) {
        activation_bits = pair_qn_activation_bits();
    } else if (sidecar().version == 9 && q8_to_q7_enabled()) {
        activation_bits = 7;
    } else if (sidecar().version == 9 && q8_to_q6_enabled() &&
               q8_to_q6_scope_matches(name)) {
        activation_bits = 6;
    }
    try {
        return operation_desc_weight_plan(name, size_t(input_columns),
                size_t(output_rows), tensor, activation_bits) != nullptr;
    } catch (...) {
        return false;
    }
}

extern "C" bool ggml_ternary4_weight_contract_supported(const char * name,
                                                         int64_t input_columns,
                                                         int64_t output_rows_per_expert,
                                                         int64_t expert_count,
                                                         int64_t scale_group) {
    // This is deliberately a format-metadata query rather than the CPU
    // execution predicate above: CUDA may use the explicit ternary contract
    // even when the host has no AVX2/FMA implementation.
    const sidecar_state & data = sidecar();
    if (!data.valid || !name || input_columns <= 0 || output_rows_per_expert <= 0 ||
            expert_count <= 0 || (scale_group != 64 && scale_group != 128) ||
            input_columns % scale_group != 0 || input_columns % kQ8Block != 0 ||
            output_rows_per_expert % int64_t(kTileOutputs) != 0 ||
            uint64_t(output_rows_per_expert) > SIZE_MAX || uint64_t(expert_count) > SIZE_MAX) {
        return false;
    }

    size_t contract_rows = size_t(output_rows_per_expert);
    if (size_t(expert_count) > 1) {
        if (contract_rows > SIZE_MAX / size_t(expert_count)) return false;
        contract_rows *= size_t(expert_count);
    }

    const tensor_entry * tensor = nullptr;
    if (!find_tensor(name, size_t(input_columns), contract_rows, &tensor) &&
            !find_tensor_prefix(name, size_t(input_columns), contract_rows, &tensor)) {
        return false;
    }
    return tensor && tensor->weight_scale_inputs == size_t(scale_group);
}

extern "C" bool ggml_ternary4_mmid_tensor_supported(const char * name,
                                                     int64_t input_columns,
                                                     int64_t local_output_rows,
                                                     int64_t expert_base,
                                                     int64_t expert_count,
                                                     int64_t * sidecar_output_rows) {
    if (!ggml_ternary4_sidecar_is_enabled()) return false;
    const size_t scale_block = sidecar().version == 9 ? kQ2Block : kQ1Block;
    if (input_columns <= 0 || local_output_rows <= 0 || expert_base < 0 || expert_count <= 0 || !sidecar_output_rows ||
        input_columns % int64_t(scale_block) != 0 ||
        input_columns % int64_t(kQ8Block) != 0) return false;
    const tensor_entry * tensor = nullptr;
    if (!find_tensor_prefix(name, size_t(input_columns), size_t(local_output_rows), &tensor)) return false;
    // The sidecar stores all experts, each with independent 32-row padding.
    // A runtime shard may own only a contiguous expert interval; validate its
    // per-expert row stride against the full sidecar and retain the local
    // flattened row count for the worker's tile-stride calculation.
    if (local_output_rows % expert_count != 0 || size_t(local_output_rows) > tensor->output_rows) return false;
    const size_t rows_per_expert = size_t(local_output_rows / expert_count);
    if (rows_per_expert == 0 || rows_per_expert % kTileOutputs != 0 ||
        tensor->output_rows % rows_per_expert != 0) return false;
    const size_t full_expert_count = tensor->output_rows / rows_per_expert;
    if (size_t(expert_base) > full_expert_count || size_t(expert_count) > full_expert_count - size_t(expert_base)) {
        return false;
    }
    *sidecar_output_rows = int64_t(tensor->output_rows);
    return true;
}

extern "C" void ggml_ternary4_report_nonindexed_fallback(const char * name,
                                                          int64_t input_columns,
                                                          int64_t output_rows) {
    const char * require_indexed = std::getenv("GGML_CPU_TERNARY4_REQUIRE_INDEXED");
    if (require_indexed && std::strcmp(require_indexed, "1") == 0) {
        std::fprintf(stderr,
                     "[ternary4-runtime] refusing diagnostic fallback: indexed kernel required, "
                     "but tensor '%s' (%lldx%lld) has no usable indexed sidecar/dispatch\n",
                     name ? name : "<unnamed>",
                     static_cast<long long>(input_columns),
                     static_cast<long long>(output_rows));
        std::abort();
    }

    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[ternary4-runtime] DIAGNOSTIC ONLY: PTQ1_0/PQ2_0 is using the stock "
                     "non-indexed MUL_MAT path; this run is not an indexed-kernel speed measurement. "
                     "Set GGML_CPU_TERNARY4_REQUIRE_INDEXED=1 to refuse this fallback. "
                     "First tensor: '%s' (%lldx%lld)\n",
                     name ? name : "<unnamed>",
                     static_cast<long long>(input_columns),
                     static_cast<long long>(output_rows));
    }
}

extern "C" size_t ggml_ternary4_workspace_size(int64_t input_columns, int64_t worker_count) {
    if (!ggml_ternary4_sidecar_is_enabled()) return 0;
    const size_t scale_block = sidecar().version == 9 ? kQ2Block : kQ1Block;
    if (input_columns <= 0 || input_columns % int64_t(scale_block) != 0 || worker_count <= 0) return 0;
    const size_t k = size_t(input_columns);
    return workspace_bytes(k, sidecar().version, size_t(worker_count));
}

extern "C" bool ggml_ternary4_operation_desc_enabled(void) {
    const uint32_t version = sidecar().version;
    return version == 2 || version == 8 || version == 9;
}

extern "C" size_t ggml_ternary4_operation_desc_mmid_workspace_size(
        const char * name, int64_t input_columns, int64_t output_rows,
        int64_t expert_base, int64_t expert_count, int64_t tokens,
        int64_t routes_per_token, int64_t activation_channels) {
    if (input_columns <= 0 || output_rows <= 0 ||
        expert_base < 0 || expert_count <= 0 || tokens <= 0 || routes_per_token <= 0 ||
        activation_channels <= 0) return 0;
    try {
        auto weight_plan = operation_desc_mmid_plan(name, size_t(input_columns),
                size_t(output_rows), size_t(expert_count), size_t(expert_base),
                size_t(tokens), size_t(routes_per_token), size_t(activation_channels));
        if (!weight_plan) return 0;
        if (uint64_t(tokens) > std::numeric_limits<uint64_t>::max() /
                uint64_t(activation_channels)) return 0;
        const uint64_t rows = uint64_t(tokens) * uint64_t(activation_channels);
        if (rows > SIZE_MAX) return 0;
        idxexec_v1_workspace_requirement required;
        idxexec_v1_workspace_requirement_init(&required);
        if (idxexec_v1_plan_query_workspace(weight_plan->plan, rows, &required) !=
                IDXEXEC_V1_SUCCESS || required.bytes == SIZE_MAX) return 0;
        return size_t(required.bytes);
    } catch (...) {
        return 0;
    }
}

extern "C" bool ggml_ternary4_prepare_operation_desc_mmid(
        const char * name, int64_t input_columns, int64_t output_rows,
        int64_t expert_base, int64_t expert_count, int64_t tokens,
        int64_t routes_per_token, int64_t activation_channels, int worker_count,
        const void * q8_blocks, size_t q8_bytes, size_t q8_row_stride,
        void * workspace, size_t workspace_bytes, void ** context_out) {
    if (!context_out) return false;
    *context_out = nullptr;
    if (input_columns <= 0 || output_rows <= 0 || expert_base < 0 || expert_count <= 0 ||
        tokens <= 0 || routes_per_token <= 0 || activation_channels <= 0 || worker_count <= 0 ||
        !q8_blocks || !workspace) return false;
    try {
        auto weight_plan = operation_desc_mmid_plan(name, size_t(input_columns),
                size_t(output_rows), size_t(expert_count), size_t(expert_base),
                size_t(tokens), size_t(routes_per_token), size_t(activation_channels));
        if (!weight_plan) return false;
        if (uint64_t(tokens) > uint64_t(SIZE_MAX) / uint64_t(activation_channels)) return false;
        const size_t rows = size_t(tokens) * size_t(activation_channels);
        const size_t blocks = size_t(input_columns) / kQ8Block;
        if (q8_row_stride == 0 || blocks == 0 || blocks > SIZE_MAX / sizeof(block_q8_0) ||
            q8_row_stride < blocks * sizeof(block_q8_0) ||
            rows - 1 > (SIZE_MAX - blocks * sizeof(block_q8_0)) / q8_row_stride) return false;
        const size_t q8_span = (rows - 1) * q8_row_stride + blocks * sizeof(block_q8_0);
        if (q8_span > q8_bytes) return false;
        idxexec_v1_workspace_requirement required;
        idxexec_v1_workspace_requirement_init(&required);
        if (idxexec_v1_plan_query_workspace(weight_plan->plan, rows, &required) !=
                IDXEXEC_V1_SUCCESS || required.bytes == SIZE_MAX ||
            workspace_bytes < required.bytes ||
            (required.bytes != 0 && reinterpret_cast<uintptr_t>(workspace) % required.alignment != 0)) {
            return false;
        }

        const uint64_t activation_extent[2] = {rows, blocks};
        const uint64_t activation_stride[2] = {q8_row_stride, sizeof(block_q8_0)};
        idxexec_v1_activation_inputs inputs;
        idxexec_v1_activation_inputs_init(&inputs);
        set_view(&inputs.codes, q8_blocks, q8_bytes, IDXEXEC_V1_SCALAR_U8,
                IDXEXEC_V1_MEMORY_HOST, 2, activation_extent, activation_stride);

        auto prepared = std::unique_ptr<OperationDescMmidContext>(
                new (std::nothrow) OperationDescMmidContext());
        if (!prepared) return false;
        prepared->weight_plan = std::move(weight_plan);
        prepared->workers_remaining.store(size_t(worker_count), std::memory_order_relaxed);
        idxexec_v1_workspace scratch;
        idxexec_v1_workspace_init(&scratch);
        scratch.data = workspace;
        scratch.bytes = required.bytes;
        scratch.memory = required.memory;
        if (idxexec_v1_prepare_activations(prepared->weight_plan->plan,
                prepared->weight_plan->weights, &inputs, &scratch, nullptr,
                &prepared->activations) != IDXEXEC_V1_SUCCESS) return false;
        *context_out = prepared.release();
        return true;
    } catch (...) {
        return false;
    }
}

extern "C" bool ggml_ternary4_execute_operation_desc_mmid(
        void * context_ptr, int64_t row_begin, int64_t row_count,
        int64_t column_begin, int64_t column_count,
        const void * route_ids, size_t route_id_bytes,
        size_t route_token_stride, size_t route_stride,
        void * output, size_t output_bytes,
        size_t output_token_stride, size_t output_route_stride,
        size_t output_column_stride) {
    auto * context = static_cast<OperationDescMmidContext *>(context_ptr);
    if (!context || !context->weight_plan || !route_ids || !output ||
        row_begin < 0 || row_count <= 0 || column_begin < 0 || column_count <= 0) return false;
    const auto & op = context->weight_plan->operation;
    const uint64_t token_count = op.shape.m / op.routes_per_token;
    const uint64_t ids_extent[2] = {token_count, op.routes_per_token};
    const uint64_t ids_stride[2] = {route_token_stride, route_stride};
    const uint64_t output_extent[3] = {token_count, op.routes_per_token, op.shape.n};
    const uint64_t output_stride[3] = {
        output_token_stride, output_route_stride, output_column_stride};
    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    set_view(&args.expert_ids, route_ids, route_id_bytes, IDXEXEC_V1_SCALAR_I32,
            IDXEXEC_V1_MEMORY_HOST, 2, ids_extent, ids_stride);
    set_view(&args.output, output, output_bytes, IDXEXEC_V1_SCALAR_F32,
            IDXEXEC_V1_MEMORY_HOST, 3, output_extent, output_stride);
    args.row_begin = uint64_t(row_begin);
    args.row_count = uint64_t(row_count);
    args.column_begin = uint64_t(column_begin);
    args.column_count = uint64_t(column_count);
    const uint32_t status = idxexec_v1_execute(context->weight_plan->plan,
            context->weight_plan->weights, context->activations, &args);
    if (status != IDXEXEC_V1_SUCCESS) {
        std::fprintf(stderr,
                "[ternary4-runtime] OperationDesc MMID plan.execute failed status=%u rows=[%lld,%lld)\n",
                status, (long long) row_begin,
                (long long) (row_begin + row_count));
    }
    return status == IDXEXEC_V1_SUCCESS;
}

extern "C" void ggml_ternary4_release_operation_desc_mmid(void * context) {
    auto * prepared = static_cast<OperationDescMmidContext *>(context);
    if (prepared && prepared->workers_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete prepared;
    }
}

extern "C" bool ggml_ternary4_prepare_activation_workspace(int64_t input_columns,
                                                            const char * tensor_name,
                                                            int64_t output_rows,
                                                            bool is_mmid,
                                                            const void * q8_input,
                                                            const float * f32_input,
                                                            void * workspace,
                                                            int execution_phase) {
    if (!ggml_ternary4_sidecar_is_enabled()) return false;
    const size_t scale_block = sidecar().version == 9 ? kQ2Block : kQ1Block;
    const bool direct_q4 = direct_q4_requested() && f32_input != nullptr && sidecar().version == 9;
    if (input_columns <= 0 || input_columns % int64_t(scale_block) != 0 ||
        (!direct_q4 && !q8_input) || (direct_q4 && !f32_input) || !workspace) return false;
    const size_t k = size_t(input_columns);
    const size_t q8_blocks = k / kQ8Block;
    const auto * q8 = static_cast<const block_q8_0 *>(q8_input);
    if (!capture_q8_activation_row(tensor_name, q8, k)) return false;
    int8_t * activations = reinterpret_cast<int8_t *>(
        static_cast<uint8_t *>(workspace) + activation_offset());
    const uint32_t version = sidecar().version;
    const float q8_q4_step = q8_to_q4_step();
    const bool q8_to_q4 = q8_q4_step > 0.0f && q8_to_q4_phase_matches(execution_phase) && q8_input != nullptr &&
            f32_input == nullptr && version == 9 && q8_to_q4_scope_matches(tensor_name);
    const bool q8_to_q6 = q8_to_q6_enabled() && q8_to_q6_phase_matches(execution_phase) &&
            q8_to_q6_scope_matches(tensor_name) && q8_input != nullptr &&
            f32_input == nullptr && version == 9;
    const bool q8_to_q7 = q8_to_q7_enabled() && q8_to_q7_phase_matches(execution_phase) &&
            q8_input != nullptr && f32_input == nullptr && version == 9;
    if ((q8_to_q4 && q8_to_q6) || (q8_to_q7 && (q8_to_q4 || q8_to_q6))) return false;
    const tensor_entry * operation_tensor = nullptr;
    const bool operation_desc_sidecar = version == 2 || version == 8 || version == 9;
    const bool operation_desc_tensor_found = find_tensor(
            tensor_name, k, size_t(output_rows), &operation_tensor) ||
            find_tensor_prefix(tensor_name, k, size_t(output_rows), &operation_tensor);
    const bool operation_desc_candidate = !is_mmid &&
            operation_desc_sidecar && output_rows > 0 &&
            q8_input != nullptr && f32_input == nullptr && !direct_q4 &&
            !q8_to_q4 &&
            operation_desc_tensor_found &&
            ((version == 2 && (operation_tensor->weight_scale_inputs == kQ2Block ||
                               operation_tensor->weight_scale_inputs == kQ1Block)) ||
             (version == 8 && operation_tensor->weight_scale_inputs == kQ1Block) ||
             (version == 9 && operation_tensor->weight_scale_inputs == kQ2Block));
    const bool qn_operation_requested = version == 9 && (q8_to_q6 || q8_to_q7);
    if (qn_operation_requested && !operation_desc_candidate) return false;
    if (version == 8 && !operation_desc_candidate) return false;
    float * scales = workspace_scales(workspace, k, version);
    if (q8_to_q4) {
        for (size_t block = 0; block < q8_blocks; ++block) {
            const float q8_scale = ggml_fp16_to_fp32(q8[block].d);
            const float q4_scale = q8_scale * q8_q4_step;
            if (!std::isfinite(q4_scale) || q4_scale < 0.0f) return false;
            scales[block] = q4_scale;
            for (size_t i = 0; i < kQ8Block; ++i) {
                const int code = int(q8[block].qs[i]);
                if (code == -128) return false;
                activations[block * kQ8Block + i] = int8_t(
                        round_q8_to_q4_even(code, q8_q4_step) * 16);
            }
        }
        if (!prepare_q8_to_q4_lowrank(tensor_name, q8, k, q8_q4_step, workspace, version)) return false;
    } else if (direct_q4) {
        const bool profile_enabled = segment_profile_enabled();
        const auto quantize_start = profile_enabled ? std::chrono::steady_clock::now()
                : std::chrono::steady_clock::time_point{};
        const float clip = direct_q4_clip_factor();
        bool quantized = false;
#if defined(__AVX2__)
        if (!direct_q4_scalar_prep_requested()) {
            quantized = prepare_direct_q4_avx2(f32_input, q8_blocks, clip, activations, scales,
                    workspace_pair_luts(workspace, k));
        }
#endif
        if (!quantized) {
            for (size_t block = 0; block < q8_blocks; ++block) {
                const float * input = f32_input + block * kQ8Block;
                float absmax = 0.0f;
                for (size_t i = 0; i < kQ8Block; ++i) {
                    const float value = input[i];
                    if (!std::isfinite(value)) return false;
                    absmax = std::max(absmax, std::fabs(value));
                }
                const float scale = absmax > 0.0f ? (absmax * clip) / 7.0f : 1.0f;
                if (!std::isfinite(scale) || scale <= 0.0f) return false;
                scales[block] = scale;
                for (size_t i = 0; i < kQ8Block; ++i) {
                    const float normalized = std::max(-7.0f, std::min(7.0f, input[i] / scale));
                    const float magnitude = std::fabs(normalized);
                    const int integral = int(std::floor(magnitude));
                    const float remainder = magnitude - float(integral);
                    const int rounded = integral + int(remainder > 0.5f ||
                            (remainder == 0.5f && (integral & 1) != 0));
                    const int q = normalized < 0.0f ? -rounded : rounded;
                    activations[block * kQ8Block + i] = int8_t(q * 16);
                }
            }
        }
        if (profile_enabled) {
            const uint64_t elapsed_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - quantize_start).count());
            q4_direct_profile_state & profile = q4_direct_profile();
            profile.q4_direct_quantize_calls.fetch_add(1, std::memory_order_relaxed);
            profile.q4_direct_quantize_blocks.fetch_add(uint64_t(q8_blocks), std::memory_order_relaxed);
            profile.q4_direct_quantize_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
        }
    } else {
        for (size_t block = 0; block < q8_blocks; ++block) {
            std::memcpy(activations + block * kQ8Block, q8[block].qs, kQ8Block);
            scales[block] = ggml_fp16_to_fp32(q8[block].d);
        }
    }
    OperationDescActivationContext * operation_context = nullptr;
    bool operation_desc_ready = false;
    if (operation_desc_candidate) {
        const uint32_t activation_bits = version == 2 && pair_qn_requested()
                ? pair_qn_activation_bits()
                : (q8_to_q6 ? 6u : (q8_to_q7 ? 7u : 8u));
        operation_context = prepare_operation_desc_activations(tensor_name, k,
                size_t(output_rows), workspace, activations, scales,
                activation_bits);
        operation_desc_ready = operation_context != nullptr;
        if (!operation_desc_ready) return false;
    }
    if (!operation_desc_ready) return false;
    workspace_header header{};
    header.magic = kWorkspaceMagic;
    header.input_columns = uint32_t(k);
    header.q8_blocks = uint32_t(q8_blocks);
    header.q4_groups = uint32_t(k / kInputsPerCode);
    header.reserved = version | (direct_q4 ? kWorkspaceDirectQ4Flag : 0u) |
            (q8_to_q4 ? kWorkspaceQ8ToQ4Flag : 0u) |
            (q8_to_q6 ? kWorkspaceQ8ToQ6Flag : 0u) |
            (q8_to_q7 ? kWorkspaceQ8ToQ7Flag : 0u)
            ;
    header.operation_desc_context = reinterpret_cast<uintptr_t>(operation_context);
    std::memcpy(workspace, &header, sizeof(header));
    return true;
}

extern "C" bool ggml_ternary4_compute_tile(const char * name,
                                           int64_t input_columns,
                                           int64_t sidecar_output_rows,
                                           size_t output_columns,
                                           size_t tile_index,
                                           size_t worker_index,
                                           size_t worker_count,
                                           const void * workspace,
                                           void * output_row,
                                           size_t output_bytes,
                                           size_t output_column_stride) {
    return ggml_ternary4_compute_tiles(name, input_columns, sidecar_output_rows,
            output_columns, tile_index, 1, worker_index, worker_count, workspace,
            output_row, output_bytes, output_column_stride);
}

extern "C" bool ggml_ternary4_compute_tiles(const char * name,
                                            int64_t input_columns,
                                            int64_t sidecar_output_rows,
                                            size_t output_columns,
                                            size_t first_tile,
                                            size_t tile_count,
                                            size_t worker_index,
                                            size_t worker_count,
                                            const void * workspace,
                                            void * output_row,
                                            size_t output_bytes,
                                            size_t output_column_stride) {
    (void) name;
    if (!workspace || !output_row || input_columns <= 0 || sidecar_output_rows <= 0 ||
        output_columns == 0 || tile_count == 0 ||
        worker_count == 0 || worker_index >= worker_count ||
        output_column_stride < sizeof(float) ||
        output_columns > SIZE_MAX / output_column_stride) return false;
    const size_t n = output_columns;
    const size_t required_output_span = (n - 1) * output_column_stride + sizeof(float);
    if (output_bytes < required_output_span) return false;
    const size_t output_tiles = n / kTileOutputs + (n % kTileOutputs != 0);
    const size_t sidecar_tiles = size_t(sidecar_output_rows) / kTileOutputs +
            (size_t(sidecar_output_rows) % kTileOutputs != 0);
    if (first_tile >= output_tiles || tile_count > output_tiles - first_tile ||
        first_tile >= sidecar_tiles || tile_count > sidecar_tiles - first_tile) return false;

    workspace_header header{};
    std::memcpy(&header, workspace, sizeof(header));
    const size_t k = size_t(input_columns);
    const uint32_t version = sidecar().version;
    const bool v9_qn_operation_desc_flags = version == 9 &&
            (header.reserved == (version | kWorkspaceQ8ToQ6Flag) ||
             header.reserved == (version | kWorkspaceQ8ToQ7Flag));
    if ((version != 2 && version != 8 && version != 9) || size_t(sidecar_output_rows) != n ||
        header.magic != kWorkspaceMagic ||
        (header.reserved != version && !v9_qn_operation_desc_flags) ||
        header.input_columns != k || header.q8_blocks != k / kQ8Block ||
        header.q4_groups != k / kInputsPerCode ||
        n > SIZE_MAX / output_column_stride) return false;
    auto * context = reinterpret_cast<OperationDescActivationContext *>(
            header.operation_desc_context);
    if (!context || context->segments.empty() || context->output_rows != n) return false;

    static std::atomic_flag operation_desc_reported = ATOMIC_FLAG_INIT;
    const size_t output_tile_end = first_tile + tile_count;
    size_t tile = first_tile;
    while (tile < output_tile_end) {
        OperationDescActivationSegment * segment = nullptr;
        for (const auto & candidate : context->segments) {
            if (tile >= candidate->first_tile &&
                tile - candidate->first_tile < candidate->tile_count) {
                segment = candidate.get();
                break;
            }
        }
        if (!segment || !segment->weight_plan || !segment->activations ||
            segment->weight_plan->operation.shape.k != k ||
            segment->weight_plan->operation.shape.n != segment->output_rows) return false;

        const size_t local_tile = tile - segment->first_tile;
        const size_t segment_tile_end = segment->first_tile + segment->tile_count;
        const size_t segment_end = std::min(output_tile_end, segment_tile_end);
        const size_t segment_tile_count = segment_end - tile;
        const size_t column_begin = local_tile * kTileOutputs;
        const size_t column_end = std::min(segment->output_rows,
                (local_tile + segment_tile_count) * kTileOutputs);
        const size_t output_offset = segment->output_begin * output_column_stride;
        if (segment->output_rows > SIZE_MAX / output_column_stride ||
            output_offset > output_bytes) return false;
        const uint64_t output_extent[2] = {1, segment->output_rows};
        const uint64_t output_stride[2] = {
            segment->output_rows * output_column_stride, output_column_stride};
        idxexec_v1_execution_args args;
        idxexec_v1_execution_args_init(&args);
        args.column_begin = column_begin;
        args.column_count = column_end - column_begin;
        args.row_count = 1;
        set_view(&args.output, static_cast<uint8_t *>(output_row) + output_offset,
                output_bytes - output_offset, IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_MEMORY_HOST, 2, output_extent, output_stride);
        const uint32_t status = idxexec_v1_execute(segment->weight_plan->plan,
                segment->weight_plan->weights, segment->activations, &args);
        if (status != IDXEXEC_V1_SUCCESS) return false;
        if (!operation_desc_reported.test_and_set(std::memory_order_relaxed)) {
            idxexec_v1_plan_info info;
            idxexec_v1_plan_info_init(&info);
            (void) idxexec_v1_plan_get_info(segment->weight_plan->plan, &info);
            std::fprintf(stderr,
                    "[ternary4-runtime] active API=operation-desc kernel=%s backend=%u scale_group=%u qn_bits=%u\n",
                    info.kernel_id ? info.kernel_id : "<unknown>",
                    info.backend, segment->weight_plan->operation.weight_scale.block_items,
                    segment->weight_plan->operation.activation_quantization.index_bits);
        }
        tile = segment_end;
    }
    size_t remaining = context->calls_remaining.load(std::memory_order_acquire);
    do {
        if (remaining < tile_count) return false;
    } while (!context->calls_remaining.compare_exchange_weak(remaining,
            remaining - tile_count, std::memory_order_acq_rel,
            std::memory_order_acquire));
    if (remaining == tile_count) {
        delete context;
    }
    return true;
}

extern "C" bool ggml_ternary4_compute_tile_pair2(const char * name,
                                                  int64_t input_columns,
                                                  int64_t output_rows,
                                                  size_t tile_index,
                                                  size_t worker_index,
                                                  size_t worker_count,
                                                  const void * workspace0,
                                                  const void * workspace1,
                                                  float output0[32],
                                                  float output1[32]) {
    if (pair_qn_requested() || !workspace0 || !workspace1 || !output0 || !output1 || input_columns <= 0 ||
        output_rows <= 0 || worker_count == 0 || worker_index >= worker_count) return false;
    const sidecar_state & data = sidecar();
    if (data.version != 9) return false;

    // The Runtime may still group two prefill rows into one scheduling task,
    // but all arithmetic goes through the same OperationDesc C ABI path used
    // by single-row execution. Keep full-row output views because the public
    // execution contract describes the complete tensor even for a column tile.
    try {
        thread_local std::vector<float> row0;
        thread_local std::vector<float> row1;
        const size_t n = size_t(output_rows);
        if (n == 0 || n > SIZE_MAX / sizeof(float) ||
            tile_index >= n / kTileOutputs + size_t(n % kTileOutputs != 0)) return false;
        workspace_header header0{}, header1{};
        std::memcpy(&header0, workspace0, sizeof(header0));
        std::memcpy(&header1, workspace1, sizeof(header1));
        row0.resize(n);
        row1.resize(n);
        const size_t bytes = n * sizeof(float);
        if (!ggml_ternary4_compute_tile(name, input_columns, output_rows, n,
                tile_index, worker_index, worker_count, workspace0,
                row0.data(), bytes, sizeof(float)) ||
            !ggml_ternary4_compute_tile(name, input_columns, output_rows, n,
                tile_index, worker_index, worker_count, workspace1,
                row1.data(), bytes, sizeof(float))) return false;
        const size_t column_begin = tile_index * kTileOutputs;
        const size_t valid = std::min(kTileOutputs, n - column_begin);
        std::memcpy(output0, row0.data() + column_begin, valid * sizeof(float));
        std::memcpy(output1, row1.data() + column_begin, valid * sizeof(float));
    } catch (const std::bad_alloc &) {
        return false;
    } catch (const std::length_error &) {
        return false;
    }

    static std::atomic_flag dispatch_reported = ATOMIC_FLAG_INIT;
    if (!dispatch_reported.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "[ternary4-runtime] active API=operation-desc row-pair tile task\n");
    }
    return true;
}

extern "C" bool ggml_ternary4_pair_batch2_available(void) {
    static const bool available = [] {
        if (!ggml_ternary4_sidecar_is_enabled() || pair_qn_requested() ||
            q8_to_q4_step() > 0.0f || direct_q4_requested() || q8_to_q6_enabled() ||
            q8_to_q7_enabled() || hybrid_tensor_split_requested() ||
            sidecar().version != 9) return false;
        for (const auto & entry : sidecar().tensors) {
            if (entry.second.format_version == 9 &&
                entry.second.weight_scale_inputs != kQ2Block) return false;
        }
        return true;
    }();
    return available;
}
