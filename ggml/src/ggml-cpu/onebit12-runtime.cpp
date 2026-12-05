#include "onebit12-runtime.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml.h"
#include "idxexec/indexed_matvec.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__i386__) || defined(__x86_64__)
#include <x86intrin.h>
#endif

namespace {

extern "C" void idxexec_x86_avx2_onebit12_lut16_tile16_table_fused_asm(
        const uint8_t * codes, const uint8_t * dictionaries,
        const void * group_tables, const void * q8_blocks,
        const uint8_t * q1_scales, float * output, size_t q8_block_count);

// The consumer owns the whole K reduction for one 16-column table.  Its code
// stream is [two 16-input groups] per Q8 block; LUTs have the same order.
// Keeping that loop in the leaf is the point of this entry point: the runtime
// only selects the six precomputed LUT16s for each output table.
extern "C" void idxexec_x86_avx2_onebit12_lut16_tile16_fused_asm(
        const uint8_t * codes, const int8_t * luts,
        const float * factors, float * output, size_t q8_block_count);

constexpr uint32_t kLegacyVersion = 1;
constexpr uint32_t kPlane32Version = 2;
constexpr uint32_t kFormatQ1_0 = 1;
constexpr size_t kTileRows = 16;
constexpr size_t kTile32Rows = 32;
constexpr size_t kQ1Block = 128;
constexpr size_t kQ8Block = 32;
constexpr size_t kQ1Bytes = 18;
constexpr size_t kUniversalRows = 490314;
constexpr size_t kUniversalBytes = kUniversalRows * 256;

struct tile_offsets {
    size_t codes;
    size_t dictionaries;
    size_t scales;
};

struct tensor_entry {
    size_t input_columns = 0;
    size_t output_rows = 0;
    bool plane32 = false;
    std::vector<tile_offsets> tiles;
};

struct sidecar_state {
    bool valid = false;
    uint32_t version = 0;
    std::string error;
    std::vector<uint8_t> bytes;
    std::unordered_map<std::string, tensor_entry> tensors;
};

struct universal_table_state {
    bool valid = false;
    std::string error;
    // One process-lifetime allocation; the table is read directly into it.
    char * bytes = nullptr;
    size_t size = 0;
};


template<typename T>
bool read_scalar(std::ifstream & in, T * value) {
    in.read(reinterpret_cast<char *>(value), sizeof(T));
    return bool(in);
}

sidecar_state load_sidecar() {
    sidecar_state state;
    const char * path = std::getenv("GGML_CPU_ONEBIT12_SIDECAR");
    if (!path || !path[0]) {
        state.error = "GGML_CPU_ONEBIT12_SIDECAR is not set";
        return state;
    }

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        state.error = "cannot open onebit12 sidecar";
        return state;
    }
    const std::streamoff file_size = in.tellg();
    if (file_size < 60 || uint64_t(file_size) > std::numeric_limits<size_t>::max()) {
        state.error = "invalid onebit12 sidecar size";
        return state;
    }
    state.bytes.resize(size_t(file_size));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(state.bytes.data()), file_size);
    if (!in) {
        state.error = "failed reading onebit12 sidecar";
        state.bytes.clear();
        return state;
    }

    const uint8_t * cursor = state.bytes.data();
    const uint8_t * const end = cursor + state.bytes.size();
    auto take = [&](size_t count, const uint8_t ** result) -> bool {
        if (count > size_t(end - cursor)) return false;
        *result = cursor;
        cursor += count;
        return true;
    };

    const uint8_t * header = nullptr;
    if (!take(60, &header) ||
        (std::memcmp(header, "OB12W001", 8) != 0 && std::memcmp(header, "OB12W002", 8) != 0)) {
        state.error = "invalid onebit12 sidecar header";
        return state;
    }
    uint32_t version = 0, tensor_count = 0, format = 0;
    std::memcpy(&version, header + 8, 4);
    std::memcpy(&tensor_count, header + 12, 4);
    std::memcpy(&format, header + 16, 4);
    if ((version != kLegacyVersion && version != kPlane32Version) || format != kFormatQ1_0 ||
        (version == kLegacyVersion && std::memcmp(header, "OB12W001", 8) != 0) ||
        (version == kPlane32Version && std::memcmp(header, "OB12W002", 8) != 0)) {
        state.error = "unsupported onebit12 sidecar version or format";
        return state;
    }
    state.version = version;

    for (uint32_t ti = 0; ti < tensor_count; ++ti) {
        const uint8_t * th = nullptr;
        if (!take(32, &th)) { state.error = "truncated tensor header"; return state; }
        uint16_t name_len = 0;
        uint8_t ndim = 0, encoding = 0;
        uint64_t code_len = 0, dict_len = 0, scale_len = 0;
        std::memcpy(&name_len, th, 2);
        ndim = th[2];
        encoding = th[3];
        std::memcpy(&code_len, th + 8, 8);
        std::memcpy(&dict_len, th + 16, 8);
        std::memcpy(&scale_len, th + 24, 8);
        if (ndim == 0 || ndim > 4) { state.error = "invalid tensor rank"; return state; }
        const uint8_t * dims_data = nullptr;
        const uint8_t * name_data = nullptr;
        if (!take(size_t(ndim) * 8, &dims_data) || !take(name_len, &name_data)) {
            state.error = "truncated tensor metadata";
            return state;
        }
        std::string name(reinterpret_cast<const char *>(name_data), name_len);
        std::vector<uint64_t> dims(ndim);
        std::memcpy(dims.data(), dims_data, size_t(ndim) * 8);

        if ((version == kLegacyVersion && encoding == 1) ||
            (version == kPlane32Version && encoding == 2)) {
            if (ndim != 2 || dims[0] % kQ1Block != 0 || dims[1] == 0) {
                state.error = "invalid onebit12 Q1_0 shape";
                return state;
            }
            const size_t k = size_t(dims[0]);
            const size_t n = size_t(dims[1]);
            const size_t groups = k / 16;
            const bool plane32 = version == kPlane32Version;
            const size_t tile_rows = plane32 ? kTile32Rows : kTileRows;
            const size_t tiles = (n + tile_rows - 1) / tile_rows;
            const size_t q1_blocks = k / kQ1Block;
            const size_t codes_per_tile = groups * (plane32 ? 80 : 24);
            const size_t dicts_per_tile = plane32 ? 0 : groups * kTileRows;
            const size_t scales_per_tile = q1_blocks * tile_rows * 2;
            if (code_len != tiles * codes_per_tile || dict_len != tiles * dicts_per_tile ||
                scale_len != tiles * scales_per_tile) {
                state.error = "onebit12 tensor section lengths do not match its shape";
                return state;
            }
            tensor_entry entry;
            entry.input_columns = k;
            entry.output_rows = n;
            entry.plane32 = plane32;
            entry.tiles.reserve(tiles);
            for (size_t tile = 0; tile < tiles; ++tile) {
                const uint8_t * unused = nullptr;
                if (size_t(end - cursor) < codes_per_tile + dicts_per_tile + scales_per_tile) {
                    state.error = "truncated onebit12 tensor payload";
                    return state;
                }
                entry.tiles.push_back({size_t(cursor - state.bytes.data()),
                                       size_t(cursor - state.bytes.data()) + codes_per_tile,
                                       size_t(cursor - state.bytes.data()) + codes_per_tile + dicts_per_tile});
                if (!take(codes_per_tile + dicts_per_tile + scales_per_tile, &unused)) {
                    state.error = "truncated onebit12 tensor payload";
                    return state;
                }
            }
            state.tensors.emplace(std::move(name), std::move(entry));
        } else {
            if (code_len > std::numeric_limits<size_t>::max() - dict_len ||
                code_len + dict_len > std::numeric_limits<size_t>::max() - scale_len) {
                state.error = "tensor payload length overflow";
                return state;
            }
            const size_t payload = size_t(code_len + dict_len + scale_len);
            const uint8_t * unused = nullptr;
            if (!take(payload, &unused)) { state.error = "truncated tensor payload"; return state; }
        }
    }
    if (cursor != end) {
        state.error = "unexpected trailing bytes in sidecar";
        return state;
    }
    state.valid = true;
    return state;
}

universal_table_state load_universal_table() {
    universal_table_state state;
    const char * path = std::getenv("GGML_CPU_ONEBIT12_TABLE");
    if (!path || !path[0]) {
        state.error = "GGML_CPU_ONEBIT12_TABLE is unset";
        return state;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        state.error = "cannot open compact universal table";
        return state;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size != std::streamoff(kUniversalBytes)) {
        state.error = "compact universal table has an unexpected size";
        return state;
    }
    in.seekg(0, std::ios::beg);
    state.bytes = static_cast<char *>(std::malloc(kUniversalBytes));
    if (!state.bytes) {
        state.error = "cannot allocate compact universal table";
        return state;
    }
    state.size = kUniversalBytes;
    in.read(state.bytes, std::streamsize(kUniversalBytes));
    if (!in) {
        state.error = "failed reading compact universal table";
        std::free(state.bytes);
        state.bytes = nullptr;
        state.size = 0;
        return state;
    }
    state.valid = true;
    return state;
}

const sidecar_state & sidecar() {
    static const sidecar_state state = load_sidecar();
    static const bool reported = [&] {
        if (state.valid) {
            std::fprintf(stderr, "[onebit12-runtime] sidecar loaded: %zu tensors, %zu bytes, format=%s\n",
                         state.tensors.size(), state.bytes.size(),
                         state.version == kPlane32Version ? "plane32-v2" : "legacy16-v1");
        } else {
            std::fprintf(stderr, "[onebit12-runtime] sidecar load failed: %s\n", state.error.c_str());
        }
        return true;
    }();
    (void) reported;
    return state;
}

const universal_table_state & universal_table() {
    static const universal_table_state state = load_universal_table();
    static const bool reported = [&] {
        if (state.valid) {
            std::fprintf(stderr, "[onebit12-runtime] compact table loaded: %zu bytes\n", state.size);
        } else {
            std::fprintf(stderr, "[onebit12-runtime] compact table load failed: %s\n", state.error.c_str());
        }
        return true;
    }();
    (void) reported;
    return state;
}

bool enabled() {
    const char * path = std::getenv("GGML_CPU_ONEBIT12_SIDECAR");
    if (!path || !path[0]) return false;
#if defined(IDXEXEC_X86_ONEBIT12_ASM)
    const sidecar_state & state = sidecar();
    if (!state.valid) return false;
    const uint64_t isa = idxexec::runtime_isa_flags();
    const uint64_t required = idxexec::isa_avx2 |
            (state.version == kPlane32Version ? idxexec::isa_f16c : idxexec::isa_none);
    return (isa & required) == required;
#else
    return false;
#endif
}

int high_nibble(int8_t value) {
    const int v = int(value);
    return v >= 0 ? v / 16 : -((-v + 15) / 16);
}

int weight_sign(uint8_t pattern, size_t bit) {
    return ((pattern >> bit) & 1u) ? 1 : -1;
}

struct routed_group_lut {
    size_t low_row = 0;
    size_t high_row = 0;
    size_t active = 0;
    size_t low_order[8]{};
    size_t high_order[8]{};
};

constexpr uint64_t kActivationWorkspaceMagic = UINT64_C(0x4f4231324c555432);

struct activation_workspace_header {
    uint64_t magic;
    uint32_t input_columns;
    uint32_t output_rows;
    uint32_t q8_blocks;
    uint32_t tiles;
    uint32_t tile_width;
};

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

size_t activation_lut_offset() {
    return align_up(sizeof(activation_workspace_header), 32);
}

size_t activation_lut_bytes_per_tile(size_t tile_width) {
    return tile_width == kTile32Rows ? 2 * 2 * 96 : 2 * 96;
}

size_t activation_factor_offset(size_t q8_blocks, size_t tiles, size_t tile_width) {
    return align_up(activation_lut_offset() +
                    tiles * q8_blocks * activation_lut_bytes_per_tile(tile_width), alignof(float));
}

size_t plane32_activation_scale_offset(size_t q8_blocks) {
    return align_up(activation_lut_offset() + q8_blocks * 256, alignof(float));
}

size_t activation_workspace_size_for(size_t input_columns, size_t output_rows, size_t tile_width) {
    if (!input_columns || !output_rows || input_columns % kQ8Block) return 0;
    if (tile_width != kTileRows && tile_width != kTile32Rows) return 0;
    const size_t q8_blocks = input_columns / kQ8Block;
    const size_t tiles = (output_rows + tile_width - 1) / tile_width;
    if (tile_width == kTile32Rows) {
        const size_t maximum = std::numeric_limits<size_t>::max();
        if (q8_blocks % 4 != 0 || q8_blocks > maximum / 256 ||
            q8_blocks * 256 > maximum - activation_lut_offset()) return 0;
        const size_t lut_end = activation_lut_offset() + q8_blocks * 256;
        if (lut_end > maximum - (alignof(float) - 1)) return 0;
        const size_t scale_offset = align_up(lut_end, alignof(float));
        if (q8_blocks > (maximum - scale_offset) / sizeof(float)) return 0;
        if (scale_offset + q8_blocks * sizeof(float) > maximum - (alignof(float) - 1)) return 0;
        return scale_offset + q8_blocks * sizeof(float);
    }
    const size_t lut_stride = activation_lut_bytes_per_tile(tile_width);
    if (q8_blocks > std::numeric_limits<size_t>::max() / lut_stride ||
        tiles > (std::numeric_limits<size_t>::max() - activation_lut_offset()) /
                    (q8_blocks * lut_stride)) return 0;
    const size_t factor_items = tile_width;
    const size_t factors = activation_factor_offset(q8_blocks, tiles, tile_width);
    if (q8_blocks > std::numeric_limits<size_t>::max() / (factor_items * sizeof(float)) ||
        tiles > (std::numeric_limits<size_t>::max() - factors) /
                    (q8_blocks * factor_items * sizeof(float))) return 0;
    return factors + tiles * q8_blocks * factor_items * sizeof(float);
}

// Enabled only for diagnosis. Timings are summed worker CPU cycles, so stages
// remain comparable while ggml processes output ranges in parallel.
struct onebit12_profile {
    std::atomic<uint64_t> gemv_calls{0}, q8_blocks{0}, tiles{0}, leaf_calls{0}, output_lanes{0};
    std::atomic<uint64_t> prepare_calls{0}, prepare_cycles{0};
    std::atomic<uint64_t> total{0}, clear_output{0}, table_routes{0}, table_fixed_values{0};
    std::atomic<uint64_t> direct_fixed{0}, direct_group0{0}, tile_luts{0}, kernel{0};
    std::atomic<uint64_t> scales_and_accumulate{0};
};

onebit12_profile & profile() {
    static onebit12_profile value;
    return value;
}

bool profile_enabled() {
    static const bool value = [] {
        const char * env = std::getenv("GGML_CPU_ONEBIT12_PROFILE");
        return env && env[0] && std::strcmp(env, "0") != 0;
    }();
    return value;
}

uint64_t profile_clock() {
#if defined(__i386__) || defined(__x86_64__)
    _mm_lfence();
    const uint64_t now = __rdtsc();
    _mm_lfence();
    return now;
#else
    return uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

void profile_print() {
    const onebit12_profile & p = profile();
    const auto get = [](const std::atomic<uint64_t> & value) { return value.load(); };
    const uint64_t total = get(p.total);
    const uint64_t known = get(p.clear_output) + get(p.table_routes) + get(p.table_fixed_values) +
        get(p.direct_fixed) + get(p.direct_group0) + get(p.tile_luts) + get(p.kernel) +
        get(p.scales_and_accumulate);
    std::fprintf(stderr,
        "[onebit12-profile] calls=%llu q8_blocks=%llu tiles=%llu leaf_calls=%llu output_lanes=%llu prepare_calls=%llu\n"
        "[onebit12-profile] cycles total=%llu clear=%llu table_routes=%llu table_fixed=%llu direct_fixed=%llu direct_group0=%llu tile_luts=%llu kernel=%llu scales_accumulate=%llu loop_and_dispatch=%llu prepare=%llu\n",
        (unsigned long long) get(p.gemv_calls), (unsigned long long) get(p.q8_blocks),
        (unsigned long long) get(p.tiles), (unsigned long long) get(p.leaf_calls),
        (unsigned long long) get(p.output_lanes), (unsigned long long) get(p.prepare_calls),
        (unsigned long long) total,
        (unsigned long long) get(p.clear_output), (unsigned long long) get(p.table_routes),
        (unsigned long long) get(p.table_fixed_values), (unsigned long long) get(p.direct_fixed),
        (unsigned long long) get(p.direct_group0), (unsigned long long) get(p.tile_luts),
        (unsigned long long) get(p.kernel), (unsigned long long) get(p.scales_and_accumulate),
        (unsigned long long) (total > known ? total - known : 0),
        (unsigned long long) get(p.prepare_cycles));
}

void install_profile_printer() {
    static const bool installed = [] { if (profile_enabled()) std::atexit(profile_print); return true; }();
    (void) installed;
}

struct local_onebit12_profile {
    uint64_t gemv_calls = 0, q8_blocks = 0, tiles = 0, leaf_calls = 0, output_lanes = 0;
    uint64_t total = 0, clear_output = 0, table_routes = 0, table_fixed_values = 0;
    uint64_t direct_fixed = 0, direct_group0 = 0, tile_luts = 0, kernel = 0;
    uint64_t scales_and_accumulate = 0;

    void commit() const {
        onebit12_profile & p = profile();
#define ONEBIT12_PROFILE_ADD(field) p.field.fetch_add(field, std::memory_order_relaxed)
        ONEBIT12_PROFILE_ADD(gemv_calls); ONEBIT12_PROFILE_ADD(q8_blocks); ONEBIT12_PROFILE_ADD(tiles);
        ONEBIT12_PROFILE_ADD(leaf_calls); ONEBIT12_PROFILE_ADD(output_lanes); ONEBIT12_PROFILE_ADD(total);
        ONEBIT12_PROFILE_ADD(clear_output); ONEBIT12_PROFILE_ADD(table_routes); ONEBIT12_PROFILE_ADD(table_fixed_values);
        ONEBIT12_PROFILE_ADD(direct_fixed); ONEBIT12_PROFILE_ADD(direct_group0); ONEBIT12_PROFILE_ADD(tile_luts);
        ONEBIT12_PROFILE_ADD(kernel); ONEBIT12_PROFILE_ADD(scales_and_accumulate);
#undef ONEBIT12_PROFILE_ADD
    }
};

size_t universal_row(const int values[8]) {
    size_t rank = 0;
    for (size_t i = 0; i < 8; ++i) {
        const size_t value = size_t(values[i]);
        size_t choose = 1;
        for (size_t k = 1; k <= i + 1; ++k) {
            choose = choose * (value + k - 1) / k;
        }
        rank += choose;
    }
    return rank;
}

uint8_t route_pattern(uint8_t raw, const size_t order[8], size_t active) {
    uint8_t canonical = 0;
    for (size_t pos = 0; pos < 8; ++pos) {
        const size_t old = order[pos];
        if (old < active && ((raw >> old) & 1u)) canonical |= uint8_t(1u << pos);
    }
    return canonical;
}

void stable_sort_order(size_t order[8], const int values[8]) {
    for (size_t i = 1; i < 8; ++i) {
        const size_t key = order[i];
        size_t j = i;
        while (j > 0 && values[order[j - 1]] > values[key]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }
}

bool make_routed_group_lut(const int8_t * x, size_t active, routed_group_lut * result) {
    int low[8], high[8];
    size_t low_order[8], high_order[8];
    for (size_t i = 0; i < 8; ++i) {
        low[i] = i < active ? (int(x[i]) & 15) : 0;
        high[i] = i < active ? high_nibble(x[i]) + 8 : 8;
        low_order[i] = high_order[i] = i;
    }
    stable_sort_order(low_order, low);
    stable_sort_order(high_order, high);
    int sorted_low[8], sorted_high[8];
    for (size_t i = 0; i < 8; ++i) {
        sorted_low[i] = low[low_order[i]];
        sorted_high[i] = high[high_order[i]];
    }
    result->low_row = universal_row(sorted_low);
    result->high_row = universal_row(sorted_high);
    if (result->low_row >= kUniversalRows || result->high_row >= kUniversalRows) return false;
    result->active = active;
    std::memcpy(result->low_order, low_order, sizeof(result->low_order));
    std::memcpy(result->high_order, high_order, sizeof(result->high_order));
    return true;
}

void table_values(const int8_t * table, const routed_group_lut * route,
                  uint8_t raw, int8_t * low, int8_t * high) {
    const uint8_t lp = route_pattern(raw, route->low_order, route->active);
    const uint8_t hp = route_pattern(raw, route->high_order, route->active);
    *low = table[route->low_row * 256 + lp];
    const int balance = 2 * __builtin_popcount(unsigned(hp)) - 8;
    *high = int8_t(int(table[route->high_row * 256 + hp]) - 8 * balance);
}

void make_group_lut(const uint8_t * dictionary, const int8_t * table,
                    const routed_group_lut * g0, const int8_t universal[64], int8_t * lut) {
    for (size_t local = 0; local < 16; ++local) {
        const uint8_t pattern = dictionary[local];
        table_values(table, g0, pattern, lut + local, lut + 48 + local);
    }
    std::memcpy(lut + 16, universal, 32);
    std::memcpy(lut + 64, universal + 32, 32);
}

void make_group_lut_from_cached_patterns(const uint8_t * dictionary,
                                         const int8_t g0_values[512],
                                         const int8_t universal[64], int8_t * lut) {
    for (size_t local = 0; local < 16; ++local) {
        const uint8_t pattern = dictionary[local];
        lut[local] = g0_values[pattern];
        lut[48 + local] = g0_values[256 + pattern];
    }
    std::memcpy(lut + 16, universal, 32);
    std::memcpy(lut + 64, universal + 32, 32);
}

void make_fixed_group_luts_direct(const int8_t * x, int8_t * fixed) {
    for (size_t pattern = 0; pattern < 16; ++pattern) {
        int low1 = 0, high1 = 0, low2 = 0, high2 = 0;
        for (size_t i = 0; i < 4; ++i) {
            const int sign = weight_sign(uint8_t(pattern), i);
            low1 += sign * (int(x[8 + i]) & 15);
            high1 += sign * high_nibble(x[8 + i]);
            low2 += sign * (int(x[12 + i]) & 15);
            high2 += sign * high_nibble(x[12 + i]);
        }
        fixed[pattern] = int8_t(low1);
        fixed[16 + pattern] = int8_t(low2);
        fixed[32 + pattern] = int8_t(high1);
        fixed[48 + pattern] = int8_t(high2);
    }
}

void make_plane32_group_luts_direct(const int8_t * x, int8_t * luts) {
    // Four adjacent 4-sign subsets cover the 16-input group: G0-low, G0-high,
    // G1 and G2. The eight 16-entry byte tables are shared by every output
    // tile for this activation group.
    static constexpr uint8_t pattern_order[16] = {
        0, 1, 3, 2, 6, 7, 5, 4, 12, 13, 15, 14, 10, 11, 9, 8,
    };
    static constexpr uint8_t flip_bit[16] = {
        0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0,
    };
    static constexpr int8_t flip_direction[16] = {
        0, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1,
    };
    for (size_t component = 0; component < 4; ++component) {
        int low_values[4], high_values[4];
        int low_sum = 0, high_sum = 0;
        for (size_t bit = 0; bit < 4; ++bit) {
            const int value = int(x[component * 4 + bit]);
            low_values[bit] = value & 15;
            high_values[bit] = high_nibble(x[component * 4 + bit]);
            low_sum -= low_values[bit];
            high_sum -= high_values[bit];
        }
        luts[component * 16 + pattern_order[0]] = int8_t(low_sum);
        luts[64 + component * 16 + pattern_order[0]] = int8_t(high_sum);
        for (size_t order = 1; order < 16; ++order) {
            const size_t bit = flip_bit[order];
            const int delta = int(flip_direction[order]) * 2;
            low_sum += delta * low_values[bit];
            high_sum += delta * high_values[bit];
            const uint8_t pattern = pattern_order[order];
            luts[component * 16 + pattern] = int8_t(low_sum);
            luts[64 + component * 16 + pattern] = int8_t(high_sum);
        }
    }
}

// For group 0, split the eight signs into two independent nibbles.  The
// scheduler commonly hands a worker only two output tiles, so a complete 256
// pattern table costs more than it saves.  These four 16-entry sums are the
// exact same dot product, with the two partial sums joined per dictionary.
void make_group0_parts_direct(const int8_t * x, int8_t parts[64]) {
    for (size_t half = 0; half < 2; ++half) {
        for (size_t pattern = 0; pattern < 16; ++pattern) {
            int low = 0, high = 0;
            for (size_t i = 0; i < 4; ++i) {
                const int sign = weight_sign(uint8_t(pattern), i);
                low += sign * (int(x[half * 4 + i]) & 15);
                high += sign * high_nibble(x[half * 4 + i]);
            }
            parts[half * 16 + pattern] = int8_t(low);
            parts[32 + half * 16 + pattern] = int8_t(high);
        }
    }
}

void make_group_lut_direct(const uint8_t * dictionary, const int8_t parts[64],
                           const int8_t fixed[64], int8_t * lut) {
    for (size_t local = 0; local < 16; ++local) {
        const uint8_t pattern = dictionary[local];
        lut[local] = int8_t(int(parts[pattern & 15]) + int(parts[16 + (pattern >> 4)]));
        lut[48 + local] = int8_t(int(parts[32 + (pattern & 15)]) + int(parts[48 + (pattern >> 4)]));
    }
    std::memcpy(lut + 16, fixed, 32);
    std::memcpy(lut + 64, fixed + 32, 32);
}

float half_to_float(uint16_t half) {
    return ggml_fp16_to_fp32(half);
}

} // namespace

bool ggml_onebit12_sidecar_is_enabled() {
    return enabled();
}

size_t ggml_onebit12_activation_workspace_size(int input_columns, int output_rows) {
    if (input_columns <= 0 || output_rows <= 0) return 0;
    const size_t tile_width = sidecar().version == kPlane32Version ? kTile32Rows : kTileRows;
    return activation_workspace_size_for(size_t(input_columns), size_t(output_rows), tile_width);
}

bool ggml_onebit12_prepare_activation_workspace(const char * tensor_name,
                                                int input_columns,
                                                int output_rows,
                                                const void * q8_input,
                                                void * workspace) {
    struct prepare_profile_scope {
        bool enabled;
        uint64_t start;
        ~prepare_profile_scope() {
            if (!enabled) return;
            onebit12_profile & p = profile();
            p.prepare_calls.fetch_add(1, std::memory_order_relaxed);
            p.prepare_cycles.fetch_add(profile_clock() - start, std::memory_order_relaxed);
        }
    } prepare_timing{profile_enabled(), 0};
    if (prepare_timing.enabled) prepare_timing.start = profile_clock();
    if (!tensor_name || !q8_input || !workspace || input_columns <= 0 || output_rows <= 0) return false;
    const sidecar_state & state = sidecar();
    if (!state.valid) return false;
    const auto it = state.tensors.find(tensor_name);
    if (it == state.tensors.end()) return false;
    const tensor_entry & tensor = it->second;
    if (tensor.input_columns != size_t(input_columns) || tensor.output_rows != size_t(output_rows)) return false;
    const universal_table_state * table = nullptr;
    if (!tensor.plane32) {
        table = &universal_table();
        if (!table->valid) return false;
    }

    const size_t q8_blocks = tensor.input_columns / kQ8Block;
    const size_t tile_width = tensor.plane32 ? kTile32Rows : kTileRows;
    const size_t tiles = tensor.tiles.size();
    if (activation_workspace_size_for(tensor.input_columns, tensor.output_rows, tile_width) == 0) return false;
    auto * header = static_cast<activation_workspace_header *>(workspace);
    auto * const workspace_bytes = static_cast<uint8_t *>(workspace);
    auto * luts = reinterpret_cast<int8_t *>(workspace_bytes + activation_lut_offset());
    float * factors = nullptr;
    float * activation_scales = nullptr;
    if (tensor.plane32) {
        activation_scales = reinterpret_cast<float *>(workspace_bytes +
                plane32_activation_scale_offset(q8_blocks));
    } else {
        factors = reinterpret_cast<float *>(workspace_bytes +
                activation_factor_offset(q8_blocks, tiles, tile_width));
    }
    const auto * q8 = static_cast<const block_q8_0 *>(q8_input);
    const auto * table_bytes = table ? reinterpret_cast<const int8_t *>(table->bytes) : nullptr;
    const uint8_t * const bytes = state.bytes.data();

    if (tensor.plane32) {
        for (size_t q8_block = 0; q8_block < q8_blocks; ++q8_block) {
            const int8_t * activation = q8[q8_block].qs;
            for (size_t g = 0; g < 2; ++g) {
                make_plane32_group_luts_direct(activation + g * 16,
                        luts + q8_block * 256 + g * 128);
            }
            const float dx = half_to_float(q8[q8_block].d);
            activation_scales[q8_block] = dx;
        }
        header->magic = kActivationWorkspaceMagic;
        header->input_columns = uint32_t(tensor.input_columns);
        header->output_rows = uint32_t(tensor.output_rows);
        header->q8_blocks = uint32_t(q8_blocks);
        header->tiles = uint32_t(tiles);
        header->tile_width = uint32_t(tile_width);
        return true;
    }

    // This is the only table-selection pass for the operation.  It visits
    // every output table once; workers below only consume its contiguous LUTs.
    for (size_t q8_block = 0; q8_block < q8_blocks; ++q8_block) {
        const size_t first_group = q8_block * 2;
        const int8_t * activation = q8[q8_block].qs;
        routed_group_lut routes[2][3];
        int8_t shared[2][64];
        for (size_t g = 0; g < 2; ++g) {
            const int8_t * x = activation + g * 16;
            if (!make_routed_group_lut(x, 8, &routes[g][0]) ||
                !make_routed_group_lut(x + 8, 4, &routes[g][1]) ||
                !make_routed_group_lut(x + 12, 4, &routes[g][2])) return false;
            for (uint8_t p = 0; p < 16; ++p) {
                table_values(table_bytes, &routes[g][1], p, shared[g] + p, shared[g] + 32 + p);
                table_values(table_bytes, &routes[g][2], p, shared[g] + 16 + p, shared[g] + 48 + p);
            }
        }
        const float dx = half_to_float(q8[q8_block].d);
        for (size_t tile = 0; tile < tiles; ++tile) {
            const tile_offsets & offsets = tensor.tiles[tile];
            int8_t * const tile_luts = luts + (tile * q8_blocks + q8_block) * 2 * 96;
            const uint8_t * const dictionaries = bytes + offsets.dictionaries;
            make_group_lut(dictionaries + first_group * kTileRows,
                    table_bytes, &routes[0][0], shared[0], tile_luts);
            make_group_lut(dictionaries + (first_group + 1) * kTileRows,
                    table_bytes, &routes[1][0], shared[1], tile_luts + 96);

            float * const tile_factors = factors + (tile * q8_blocks + q8_block) * kTileRows;
            const uint8_t * const scales = bytes + offsets.scales +
                (q8_block / 4) * kTileRows * sizeof(uint16_t);
            for (size_t row = 0; row < kTileRows; ++row) {
                uint16_t raw_scale = 0;
                std::memcpy(&raw_scale, scales + row * sizeof(uint16_t), sizeof(raw_scale));
                tile_factors[row] = dx * half_to_float(raw_scale);
            }
        }
    }
    header->magic = kActivationWorkspaceMagic;
    header->input_columns = uint32_t(tensor.input_columns);
    header->output_rows = uint32_t(tensor.output_rows);
    header->q8_blocks = uint32_t(q8_blocks);
    header->tiles = uint32_t(tiles);
    header->tile_width = uint32_t(tile_width);
    return true;
}

bool ggml_onebit12_sidecar_gemv(const char * tensor_name, int input_columns,
                                int output_rows, int output_begin, int output_count,
                                const void * q8_input, const void * table_workspace,
                                float * output) {
    const sidecar_state & state = sidecar();
    if (!state.valid || !tensor_name || !q8_input || !output || input_columns <= 0 ||
        output_rows <= 0 || output_begin < 0 || output_count <= 0 ||
        input_columns % int(kQ1Block) != 0) {
        return false;
    }
    const auto it = state.tensors.find(tensor_name);
    if (it == state.tensors.end()) return false;
    const tensor_entry & tensor = it->second;
    const size_t tile_width = tensor.plane32 ? kTile32Rows : kTileRows;
    if (size_t(output_begin) % tile_width != 0 ||
        (!tensor.plane32 && size_t(output_count) % tile_width != 0)) return false;
    if (tensor.input_columns != size_t(input_columns) || tensor.output_rows != size_t(output_rows) ||
        size_t(output_begin + output_count) > tensor.output_rows) return false;

    if (!table_workspace) return false;
    const auto * header = static_cast<const activation_workspace_header *>(table_workspace);
    if (header->magic != kActivationWorkspaceMagic ||
        header->input_columns != tensor.input_columns || header->output_rows != tensor.output_rows ||
        header->q8_blocks != tensor.input_columns / kQ8Block || header->tiles != tensor.tiles.size() ||
        header->tile_width != tile_width) return false;
    const size_t first_tile = size_t(output_begin) / tile_width;
    const size_t tile_count = (size_t(output_count) + tile_width - 1) / tile_width;
    const uint8_t * const bytes = state.bytes.data();
    const size_t q8_blocks = tensor.input_columns / kQ8Block;
    const auto * prepared_luts = reinterpret_cast<const int8_t *>(
        static_cast<const uint8_t *>(table_workspace) + activation_lut_offset());
    const auto * prepared_factors = tensor.plane32 ? nullptr : reinterpret_cast<const float *>(
        static_cast<const uint8_t *>(table_workspace) +
        activation_factor_offset(q8_blocks, tensor.tiles.size(), tile_width));
    const auto * prepared_activation_scales = tensor.plane32 ? reinterpret_cast<const float *>(
        static_cast<const uint8_t *>(table_workspace) +
        plane32_activation_scale_offset(q8_blocks)) : nullptr;
    const bool trace = profile_enabled();
    local_onebit12_profile timings;
    if (trace) {
        install_profile_printer();
        timings.gemv_calls = 1;
        timings.q8_blocks = q8_blocks;
        timings.total = profile_clock();
    }
    uint64_t phase_start = trace ? profile_clock() : 0;
    std::fill(output, output + output_count, 0.0f);
    if (trace) timings.clear_output += profile_clock() - phase_start;
    if (tensor.plane32) {
        for (size_t ti = 0; ti < tile_count; ++ti) {
            const size_t tile_id = first_tile + ti;
            const tile_offsets & offsets = tensor.tiles[tile_id];
            idxexec::indexed_onebit12_plane32_call call{};
            call.weights = bytes + offsets.codes;
            call.luts = prepared_luts;
            call.activation_scales = prepared_activation_scales;
            call.weight_scales = reinterpret_cast<const uint16_t *>(bytes + offsets.scales);
            float tail[32]{};
            const size_t output_offset = ti * 32;
            const size_t valid_rows = std::min(size_t(32), size_t(output_count) - output_offset);
            call.output = valid_rows == 32 ? output + output_offset : tail;
            call.q8_blocks = q8_blocks;
            phase_start = trace ? profile_clock() : 0;
            static const bool dispatch_reported = [] {
                std::fprintf(stderr, "[onebit12-runtime] decode kernel: indexed-matvec-x86-avx2-onebit12-plane32-asm-v2\n");
                return true;
            }();
            (void) dispatch_reported;
            if (!idxexec::indexed_onebit12_plane32_fused(&call)) return false;
            if (valid_rows != 32) std::copy_n(tail, valid_rows, output + output_offset);
            if (trace) {
                timings.kernel += profile_clock() - phase_start;
                ++timings.leaf_calls;
                ++timings.tiles;
                timings.output_lanes += 32;
            }
        }
        if (trace) {
            timings.total = profile_clock() - timings.total;
            timings.commit();
        }
        return true;
    }
    for (size_t ti = 0; ti < tile_count; ++ti) {
        const size_t tile_id = first_tile + ti;
        const tile_offsets & offsets = tensor.tiles[tile_id];
        phase_start = trace ? profile_clock() : 0;
        idxexec_x86_avx2_onebit12_lut16_tile16_fused_asm(
                bytes + offsets.codes,
                prepared_luts + tile_id * q8_blocks * 2 * 96,
                prepared_factors + tile_id * q8_blocks * kTileRows,
                output + ti * kTileRows, q8_blocks);
        if (trace) {
            timings.kernel += profile_clock() - phase_start;
            ++timings.leaf_calls;
            ++timings.tiles;
            timings.output_lanes += kTileRows;
        }
    }
    if (trace) {
        timings.total = profile_clock() - timings.total;
        timings.commit();
    }
    return true;
}
