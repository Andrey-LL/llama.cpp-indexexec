#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

struct TensorSpec {
    int64_t id = -1;
    ggml_type source_type = GGML_TYPE_COUNT;
    ggml_type target_type = GGML_TYPE_COUNT;
    uint64_t n = 0;
    uint64_t k = 0;
    uint64_t experts = 0;
    uint64_t source_bytes = 0;
    uint64_t source_offset = 0;
    uint64_t source_codes_bytes = 0;
    uint64_t target_codes_bytes = 0;
    uint64_t target_scales_bytes = 0;
    std::array<int8_t, 4> tq2_map{};
    bool has_tq2_map = false;
    uint64_t scale_group = 256; // 0 = tensor-wide FP32
};

struct gguf_deleter {
    void operator()(gguf_context * ctx) const { gguf_free(ctx); }
};

struct temporary_directory_cleanup {
    std::filesystem::path directory;
    std::filesystem::path file;

    ~temporary_directory_cleanup() {
        std::error_code ec;
        if (!file.empty()) std::filesystem::remove(file, ec);
        ec.clear();
        if (!directory.empty()) std::filesystem::remove(directory, ec);
    }
};

bool create_temporary_directory(const std::filesystem::path & output_path,
        temporary_directory_cleanup * cleanup) {
    if (!cleanup) return false;
    std::filesystem::path parent = output_path.parent_path();
    if (parent.empty()) parent = ".";

    static std::atomic<uint64_t> sequence{0};
    uint64_t random_bits = 0;
    try {
        std::random_device random;
        random_bits = (uint64_t(random()) << 32) ^ uint64_t(random());
    } catch (...) {
        // The atomic directory creation below still guarantees uniqueness.
    }
    const uint64_t timestamp = uint64_t(
            std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string output_name = output_path.filename().string();

    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        const uint64_t nonce = random_bits ^ timestamp ^ sequence.fetch_add(1);
        const auto candidate = parent / ("." + output_name + ".idxexec-tmp-" +
                std::to_string(nonce) + "-" + std::to_string(attempt));
        std::error_code ec;
        if (!std::filesystem::create_directory(candidate, ec)) {
            if (!ec || ec == std::errc::file_exists) continue;
            return false;
        }
#ifndef _WIN32
        std::filesystem::permissions(candidate, std::filesystem::perms::owner_all,
                std::filesystem::perm_options::replace, ec);
        if (ec) {
            std::filesystem::remove(candidate, ec);
            return false;
        }
#endif
        cleanup->directory = candidate;
        cleanup->file = candidate / "converted.gguf";
        return true;
    }
    return false;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (!result || (b != 0 && a > UINT64_MAX / b)) return false;
    *result = a * b;
    return true;
}

constexpr uint64_t kBlockItems = 256;
constexpr uint64_t kTileOutputs = 32;

uint16_t read_u16(const uint8_t * p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

bool finite_fp16_scale(uint16_t bits) {
    return (bits & 0x7c00u) != 0x7c00u;
}

bool float_to_half_exact(float value, uint16_t * result) {
    if (!result) return false;
    const ggml_fp16_t half = ggml_fp32_to_fp16(value);
    const float round_trip = ggml_fp16_to_fp32(half);
    if (std::memcmp(&value, &round_trip, sizeof(value)) != 0) return false;
    *result = uint16_t(half);
    return true;
}

bool decode_source_trit(const TensorSpec & spec, const uint8_t * source,
        size_t expert, size_t output, size_t input, const int8_t tq2_map[4],
        int8_t * trit) {
    if (!source || !trit || input >= spec.k || expert >= spec.experts || output >= spec.n) return false;
    const size_t row_bytes = ggml_row_size(spec.source_type, int64_t(spec.k));
    const uint8_t * row = source + (expert * size_t(spec.n) + output) * row_bytes;
    switch (spec.source_type) {
        case GGML_TYPE_PTQ1_0: {
            const size_t j=input%128;
            const uint8_t *block=row+(input/128)*28;
            size_t byte,digit;
            if(j<80){byte=j%16;digit=j/16;}
            else if(j<120){byte=16+(j-80)%8;digit=(j-80)/8;}
            else{byte=24+(j-120)%2;digit=(j-120)/2;}
            static constexpr uint8_t powers[5]={1,3,9,27,81};
            *trit=int8_t(int((uint16_t(uint8_t(block[byte]*powers[digit]))*3)>>8)-1);return true;
        }
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0: {
            const size_t g=spec.scale_group, j=input%g;
            const uint8_t *block=row+(input/g)*(2+g/4);
            const unsigned q=(block[2+j/4]>>(2*(j%4)))&3u;
            if(q==3){if((read_u16(block)&0x7fff)!=0)return false;*trit=0;return true;}
            *trit=int8_t(int(q)-1);return true;
        }
        case GGML_TYPE_TQ1_0: {
            const size_t within = input % 256;
            const uint8_t * block = row + (input / 256) * 54;
            size_t digit, byte_index;
            if (within < 160) {
                digit = within / 32;
                byte_index = within % 32;
            } else if (within < 240) {
                digit = (within - 160) / 16;
                byte_index = 32 + (within - 160) % 16;
            } else {
                digit = (within - 240) / 4;
                byte_index = 48 + (within - 240) % 4;
            }
            static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
            const uint8_t code = block[byte_index];
            const uint8_t q = uint8_t(code * pow3[digit]);
            *trit = int8_t((uint16_t(q) * 3u >> 8) - 1);
            return true;
        }
        case GGML_TYPE_TQ2_0: {
            if (!tq2_map) return false;
            const size_t within = input % 256;
            const uint8_t * block = row + (input / 256) * 66;
            const uint8_t code = uint8_t((block[(within / 128) * 32 + (within % 32)] >>
                    ((within / 32 % 4) * 2)) & 3u);
            *trit = tq2_map[code];
            return true;
        }
        case GGML_TYPE_STQ1_0: {
            static constexpr uint8_t codebook[32] = {
                0xA9,0x89,0x29,0x09,0xA6,0x86,0x26,0x06,
                0x9A,0x92,0x1A,0x12,0x6A,0x62,0x4A,0x42,
                0x01,0x21,0x81,0xA1,0x04,0x24,0x84,0xA4,
                0x10,0x18,0x90,0x98,0x40,0x48,0x60,0x68,
            };
            const uint8_t * block = row + (input / 256) * 42;
            const size_t within = input % 256;
            const size_t group = (within / 64) * 16 + within % 16;
            const size_t lane = (within % 64) / 16;
            const size_t nibble = (block[group / 2] >> (4 * (group & 1))) & 15u;
            const size_t state = nibble | (((block[32 + group / 8] >> (group & 7)) & 1u) << 4);
            *trit = int8_t(int((codebook[state] >> (2 * lane)) & 3u) - 1);
            return true;
        }
        case GGML_TYPE_I2_S: {
            const size_t block = input / 128;
            const size_t lane = input % 32;
            const size_t interleave = input / 32 % 4;
            const size_t offset = block * 32 + lane;
            const uint8_t code = uint8_t((row[offset] >> (6 - 2 * interleave)) & 3u);
            static constexpr int8_t map[4] = {-1, 0, 1, 0};
            *trit = map[code];
            return true;
        }
        case GGML_TYPE_I2_V_4: {
            const size_t quartet = input / 4;
            const size_t offset = (quartet / 4) * size_t(spec.n) * 4 + output * 4 + quartet % 4;
            uint32_t code = source[expert * (size_t(spec.k / 16) * size_t(spec.n) * 4) + offset];
            if (code >= 81) return false;
            for (size_t i = 0; i < (input & 3u); ++i) code /= 3;
            *trit = int8_t(int(code % 3) - 1);
            return true;
        }
        case GGML_TYPE_IDXEXEC_RESERVED_152: {
            const size_t tiles = size_t(spec.n / 32);
            const size_t quartet = input / 4;
            const size_t lane = output % 32;
            const size_t offset = expert * tiles * size_t(spec.k / 4) * 32 +
                    (output / 32) * size_t(spec.k / 4) * 32 + quartet * 32 + lane;
            const uint8_t packed = source[offset];
            const uint8_t pair = uint8_t((packed >> ((input / 2 % 2) * 4)) & 15u);
            const int digit = (input & 1u) ? int(pair / 3u) : int(pair % 3u);
            *trit = int8_t(digit - 1);
            return digit <= 2;
        }
        default:
            return false;
    }
}

bool read_source_scale_bits(const TensorSpec & spec, const uint8_t * source,
        size_t expert, size_t output, size_t group, uint16_t * bits) {
    if (!source || !bits || !spec.scale_group || group >= spec.k / spec.scale_group) return false;
    const size_t row_bytes = ggml_row_size(spec.source_type, int64_t(spec.k));
    const uint8_t * row = source + (expert * size_t(spec.n) + output) * row_bytes;
    switch (spec.source_type) {
        case GGML_TYPE_PTQ1_0:
            *bits=read_u16(row+group*28+26);return finite_fp16_scale(*bits);
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
            *bits=read_u16(row+group*(2+spec.scale_group/4));return finite_fp16_scale(*bits);
        case GGML_TYPE_TQ1_0:
            *bits = read_u16(row + group * 54 + 52); return finite_fp16_scale(*bits);
        case GGML_TYPE_TQ2_0:
            *bits = read_u16(row + group * 66 + 64); return finite_fp16_scale(*bits);
        case GGML_TYPE_STQ1_0:
            *bits = read_u16(row + group * 42 + 40); return finite_fp16_scale(*bits);
        case GGML_TYPE_I2_S: {
            float scale = 0.0f;
            std::memcpy(&scale, source + size_t(spec.source_bytes) - 32, sizeof(scale));
            if (!std::isfinite(scale) || scale < 0.0f) return false;
            return float_to_half_exact(scale, bits) && finite_fp16_scale(*bits);
        }
        case GGML_TYPE_I2_V_4:
            *bits = 0x3c00; return true;
        case GGML_TYPE_IDXEXEC_RESERVED_152: {
            const size_t tiles = size_t(spec.n / 32);
            const size_t code_bytes = size_t(spec.experts) * tiles * size_t(spec.k / 4) * 32;
            const size_t offset = code_bytes + expert * tiles * size_t(spec.k / 256) * 64 +
                    (output / 32) * size_t(spec.k / 256) * 64 + group * 64 + (output % 32) * 2;
            if (offset + 2 > spec.source_bytes) return false;
            *bits = read_u16(source + offset);
            return finite_fp16_scale(*bits);
        }
        default:
            return false;
    }
}

bool is_row_lookup_tensor(const char * raw_name) {
    if (!raw_name) return false;
    std::string name(raw_name);
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
        return char(std::tolower(c));
    });
    // Token/position embedding matrices are consumed by GET_ROWS, not matmul.
    // Keep their source GGML type so the ordinary row decoder remains valid.
    static constexpr const char * patterns[] = {
        "token_embd.weight", "tok_embd.weight", "tok_embeddings.weight",
        "embed_tokens.weight", "word_embeddings.weight", "token_embedding.weight",
        "token_embeddings.weight", "position_embd.weight", "position_embeddings.weight",
        "wte.weight", ".wpe.weight",
    };
    return std::any_of(std::begin(patterns), std::end(patterns), [&](const char * pattern) {
        return name.find(pattern) != std::string::npos;
    });
}

bool make_tensor_spec(const gguf_context * gguf, int64_t tensor_id,
        size_t data_offset, const int8_t tq2_map[4], TensorSpec * spec) {
    if (!gguf || !spec) return false;
    const ggml_type source_type = gguf_get_tensor_type(gguf, tensor_id);
    const bool structural = source_type == GGML_TYPE_STQ1_0;
    const bool tq1 = source_type == GGML_TYPE_TQ1_0;
    const bool tq2 = source_type == GGML_TYPE_TQ2_0 && tq2_map != nullptr;
    const bool pair_v6 = source_type == GGML_TYPE_IDXEXEC_RESERVED_152;
    const bool i2_s = source_type == GGML_TYPE_I2_S;
    const bool i2_v4 = source_type == GGML_TYPE_I2_V_4;
    const bool q2=source_type==GGML_TYPE_Q2_0;
    const bool pq2=source_type==GGML_TYPE_PQ2_0;
    const bool ptq1=source_type==GGML_TYPE_PTQ1_0;
    const uint64_t group=q2?64:pq2||ptq1||i2_s?128:256;
    if (!structural && !tq1 && !tq2 && !pair_v6 && !i2_s && !i2_v4 && !q2 && !pq2 && !ptq1) return false;

    const int64_t * ne = gguf_get_tensor_ne(gguf, tensor_id);
    if (!ne || ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] != 1 ||
        uint64_t(ne[0]) % group != 0) return false;

    const uint64_t n = uint64_t(ne[1]);
    const uint64_t k = uint64_t(ne[0]);
    const uint64_t experts = uint64_t(ne[2]);
    if (pair_v6 && n % 32 != 0) return false;
    const size_t source_bytes = gguf_get_tensor_size(gguf, tensor_id);
    const size_t row_bytes = ggml_row_size(source_type, ne[0]);
    uint64_t expected_bytes = 0;
    if (row_bytes == 0 || !mul_u64(n, row_bytes, &expected_bytes) ||
        !mul_u64(expected_bytes, experts, &expected_bytes) ||
        (i2_s ? (expected_bytes > UINT64_MAX - 32 || expected_bytes + 32 != source_bytes)
              : expected_bytes != source_bytes)) return false;
    const uint64_t tensor_offset = gguf_get_tensor_offset(gguf, tensor_id);
    if (tensor_offset > UINT64_MAX - data_offset) return false;

    TensorSpec value{};
    value.id = tensor_id;
    value.source_type = source_type;
    const uint64_t target_group=i2_s?0:group;
    value.target_type = structural ? GGML_TYPE_IDXEXEC_STRUCT32 : target_group==0 ? GGML_TYPE_IDXEXEC_MASK32_F32T :
        target_group==16 ? GGML_TYPE_IDXEXEC_MASK32_S16 : target_group==32 ? GGML_TYPE_IDXEXEC_MASK32_S32 :
        target_group==64 ? GGML_TYPE_IDXEXEC_MASK32_S64 : target_group==128 ? GGML_TYPE_IDXEXEC_MASK32_S128 :
        GGML_TYPE_IDXEXEC_MASK32;
    value.scale_group=target_group;
    value.n = n;
    value.k = k;
    value.experts = experts;
    value.source_bytes = source_bytes;
    value.source_offset = uint64_t(data_offset) + tensor_offset;
    if (tq2) {
        std::copy(tq2_map, tq2_map + 4, value.tq2_map.begin());
        value.has_tq2_map = true;
    }

    uint64_t tiles = n / kTileOutputs + (n % kTileOutputs != 0);
    uint64_t tile_count = 0;
    uint64_t source_codes_bytes = 0;
    uint64_t source_scales_bytes = 0;
    if (pair_v6) {
        uint64_t x = 0;
        if (n % 32 != 0 || !mul_u64(experts, tiles, &tile_count) ||
            !mul_u64(tile_count, k / 4, &x) || !mul_u64(x, 32, &source_codes_bytes) ||
            !mul_u64(tile_count, k / 256, &source_scales_bytes) ||
            !mul_u64(source_scales_bytes, 64, &source_scales_bytes) ||
            source_codes_bytes > source_bytes ||
            source_scales_bytes != source_bytes - source_codes_bytes) return false;
    }
    uint64_t target_codes_bytes = 0, target_scales_bytes = 0;
        if (!mul_u64(experts, tiles, &tile_count) ||
        !mul_u64(tile_count, k / 4, &target_codes_bytes) ||
        !mul_u64(target_codes_bytes, 32, &target_codes_bytes) ||
        (!i2_s && (!mul_u64(tile_count, k / group, &target_scales_bytes) ||
        !mul_u64(target_scales_bytes, 64, &target_scales_bytes))) ||
        target_codes_bytes > SIZE_MAX || target_scales_bytes > SIZE_MAX - target_codes_bytes) return false;
    if(i2_s){if(target_codes_bytes>SIZE_MAX-4)return false;target_scales_bytes=4;}
    value.source_codes_bytes = source_codes_bytes;
    value.target_codes_bytes = target_codes_bytes;
    value.target_scales_bytes = target_scales_bytes;

    *spec = value;
    return true;
}

bool seek_read(std::ifstream & input, uint64_t offset, void * data, size_t bytes) {
    if (offset > uint64_t(std::numeric_limits<std::streamoff>::max()) ||
        bytes > size_t(std::numeric_limits<std::streamsize>::max())) return false;
    input.clear();
    input.seekg(std::streamoff(offset));
    input.read(static_cast<char *>(data), std::streamsize(bytes));
    return input.good();
}

bool write_zeros(std::fstream & output, uint64_t count) {
    static constexpr std::array<char, 4096> zeros{};
    while (count != 0) {
        const size_t chunk = size_t(std::min<uint64_t>(count, zeros.size()));
        output.write(zeros.data(), std::streamsize(chunk));
        if (!output.good()) return false;
        count -= chunk;
    }
    return true;
}

bool files_equal(const std::filesystem::path & lhs, const std::filesystem::path & rhs) {
    std::error_code ec;
    const uint64_t lhs_size = std::filesystem::file_size(lhs, ec);
    if (ec) return false;
    const uint64_t rhs_size = std::filesystem::file_size(rhs, ec);
    if (ec || lhs_size != rhs_size) return false;
    std::ifstream a(lhs, std::ios::binary), b(rhs, std::ios::binary);
    if (!a || !b) return false;
    std::array<char, 1 << 16> a_buffer{}, b_buffer{};
    uint64_t remaining = lhs_size;
    while (remaining != 0) {
        const size_t count = size_t(std::min<uint64_t>(remaining, a_buffer.size()));
        a.read(a_buffer.data(), std::streamsize(count));
        b.read(b_buffer.data(), std::streamsize(count));
        if (!a.good() || !b.good() ||
            std::memcmp(a_buffer.data(), b_buffer.data(), count) != 0) return false;
        remaining -= count;
    }
    return true;
}

bool finite_scale_blocks(std::ifstream & input, const TensorSpec & spec,
        size_t block_bytes, size_t scale_offset) {
    if (block_bytes < scale_offset + 2 || spec.source_bytes % block_bytes != 0 ||
        spec.source_offset > UINT64_MAX - spec.source_bytes) return false;
    std::array<uint8_t, 66 * 2048> buffer{};
    const size_t chunk = (buffer.size() / block_bytes) * block_bytes;
    for (uint64_t offset = 0; offset < spec.source_bytes;) {
        const size_t bytes = size_t(std::min<uint64_t>(chunk, spec.source_bytes - offset));
        if (!seek_read(input, spec.source_offset + offset, buffer.data(), bytes)) return false;
        for (size_t block = 0; block < bytes; block += block_bytes) {
            if (!finite_fp16_scale(read_u16(buffer.data() + block + scale_offset))) return false;
        }
        offset += bytes;
    }
    return true;
}

bool finite_pair_v6_scales(std::ifstream & input, const TensorSpec & spec) {
    if (spec.source_codes_bytes > spec.source_bytes ||
        ((spec.source_bytes - spec.source_codes_bytes) & 1u) != 0 ||
        spec.source_offset > UINT64_MAX - spec.source_bytes) return false;
    std::array<uint8_t, 8192> buffer{};
    uint64_t relative = spec.source_codes_bytes;
    while (relative < spec.source_bytes) {
        const size_t bytes = size_t(std::min<uint64_t>(buffer.size(), spec.source_bytes - relative)) & ~size_t(1);
        if (bytes == 0 || !seek_read(input, spec.source_offset + relative, buffer.data(), bytes)) return false;
        for (size_t offset = 0; offset < bytes; offset += 2) {
            if (!finite_fp16_scale(read_u16(buffer.data() + offset))) return false;
        }
        relative += bytes;
    }
    return true;
}

bool append_source_tensor(std::ifstream & input, std::fstream & output,
        const TensorSpec & spec) {
    if (spec.source_bytes > uint64_t(std::numeric_limits<std::streamsize>::max())) return false;
    std::vector<uint8_t> data;
    try {
        data.resize(size_t(spec.source_bytes));
    } catch (...) {
        return false;
    }
    if (!seek_read(input, spec.source_offset, data.data(), data.size())) return false;
    output.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()));
    return output.good();
}

bool append_converted_tensor(std::ifstream & input, std::fstream & output,
        const TensorSpec & spec, size_t expected_bytes) {
    if (spec.source_bytes > SIZE_MAX ||
        spec.source_bytes > uint64_t(std::numeric_limits<std::streamsize>::max()) ||
        spec.target_codes_bytes > uint64_t(std::numeric_limits<std::streamsize>::max()) ||
        spec.target_scales_bytes > uint64_t(std::numeric_limits<std::streamsize>::max()) ||
        spec.target_codes_bytes + spec.target_scales_bytes != expected_bytes) return false;
    std::vector<uint8_t> source;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    try {
        source.resize(size_t(spec.source_bytes));
        codes.resize(size_t(spec.target_codes_bytes));
        scales.resize(size_t(spec.target_scales_bytes));
    } catch (...) {
        return false;
    }
    if (!seek_read(input, spec.source_offset, source.data(), source.size())) return false;
    const size_t tiles = size_t(spec.n / 32 + (spec.n % 32 != 0));
    const size_t quartets = size_t(spec.k / 4);
    const size_t groups = spec.scale_group?size_t(spec.k/spec.scale_group):0;
    if(!spec.scale_group)std::memcpy(scales.data(),source.data()+source.size()-32,4);
    const bool structural = spec.target_type == GGML_TYPE_IDXEXEC_STRUCT32;
    for (size_t expert = 0; expert < size_t(spec.experts); ++expert) {
        for (size_t tile = 0; tile < tiles; ++tile) {
            for (size_t lane = 0; lane < 32; ++lane) {
                const size_t output_index = tile * 32 + lane;
                if (output_index >= size_t(spec.n)) continue;
                for (size_t quartet = 0; quartet < quartets; ++quartet) {
                    int8_t values[4]{};
                    uint8_t packed = 0;
                    for (size_t item = 0; item < 4; ++item) {
                        const size_t source_input = structural
                                ? (quartet / 16) * 64 + quartet % 16 + item * 16
                                : quartet * 4 + item;
                        if (!decode_source_trit(spec, source.data(), expert, output_index,
                                    source_input,
                                    spec.has_tq2_map ? spec.tq2_map.data() : nullptr,
                                    &values[item])) return false;
                    }
                    if (structural) {
                        size_t zero = 4;
                        uint32_t signs[3]{};
                        size_t count = 0;
                        for (size_t i = 0; i < 4; ++i) {
                            if (values[i] == 0) {
                                if (zero != 4) return false;
                                zero = i;
                            } else if (values[i] == -1 || values[i] == 1) {
                                if (count >= 3) return false;
                                signs[count++] = uint32_t(values[i] > 0);
                            } else {
                                return false;
                            }
                        }
                        if (zero == 4 || count != 3) return false;
                        const uint32_t canonical = uint32_t(zero) * 4u +
                                ((signs[1] ^ signs[0]) << 1) + (signs[2] ^ signs[0]);
                        packed = uint8_t(canonical | (signs[0] ? 0u : 16u));
                    } else {
                        uint8_t positive = 0, negative = 0;
                        for (size_t i = 0; i < 4; ++i) {
                            if (values[i] == 1) positive |= uint8_t(1u << i);
                            else if (values[i] == -1) negative |= uint8_t(1u << i);
                            else if (values[i] != 0) return false;
                        }
                        packed = uint8_t(positive | (negative << 4));
                    }
                    const size_t code_offset =
                            ((expert * tiles + tile) * quartets + quartet) * 32 + lane;
                    codes[code_offset] = packed;
                }
                for (size_t group = 0; group < groups; ++group) {
                    uint16_t scale_bits = 0;
                    if (!read_source_scale_bits(spec, source.data(), expert,
                                output_index, group, &scale_bits)) return false;
                    const size_t scale_offset =
                            ((expert * tiles + tile) * groups + group) * 64 + lane * 2;
                    std::memcpy(scales.data() + scale_offset, &scale_bits, sizeof(scale_bits));
                }
            }
        }
    }
    output.write(reinterpret_cast<const char *>(codes.data()), std::streamsize(codes.size()));
    output.write(reinterpret_cast<const char *>(scales.data()), std::streamsize(scales.size()));
    return output.good();
}

// Preflight only the new source variants. Keep original input bytes intact.
bool new_source_exact(std::ifstream & input, const TensorSpec & spec) {
    if (spec.source_type == GGML_TYPE_I2_S) {
        uint32_t bits=0;
        return spec.source_bytes>=32 && spec.source_offset<=UINT64_MAX-spec.source_bytes &&
            seek_read(input,spec.source_offset+spec.source_bytes-32,&bits,4) && (bits&0x7f800000u)!=0x7f800000u;
    }
    if (spec.source_type == GGML_TYPE_IDXEXEC_RESERVED_152) {
        if (!finite_pair_v6_scales(input, spec)) return false;
    } else {
        size_t block_bytes = 0;
        size_t scale_offset = 0;
        switch (spec.source_type) {
            case GGML_TYPE_TQ1_0: block_bytes = 54; scale_offset = 52; break;
            case GGML_TYPE_TQ2_0: block_bytes = 66; scale_offset = 64; break;
            case GGML_TYPE_STQ1_0: block_bytes = 42; scale_offset = 40; break;
            case GGML_TYPE_Q2_0: block_bytes = 18; scale_offset = 0; break;
            case GGML_TYPE_PQ2_0: block_bytes = 34; scale_offset = 0; break;
            case GGML_TYPE_PTQ1_0: block_bytes = 28; scale_offset = 26; break;
            default: break;
        }
        if (block_bytes != 0 && !finite_scale_blocks(input, spec, block_bytes, scale_offset)) {
            return false;
        }
    }
    const bool ptq1=spec.source_type==GGML_TYPE_PTQ1_0;
    if(spec.source_type!=GGML_TYPE_Q2_0 && spec.source_type!=GGML_TYPE_PQ2_0 && !ptq1)return true;
    if(spec.source_offset>UINT64_MAX-spec.source_bytes)return false;
    const size_t step=ptq1?28:2+spec.scale_group/4;
    if(spec.source_bytes%step)return false;
    // Buffered streaming, no full-tensor extra copy during preflight.
    std::array<uint8_t,34*4096> buf{};
    const size_t chunk=(buf.size()/step)*step;
    for(uint64_t off=0;off<spec.source_bytes;){
        const size_t n=size_t(std::min<uint64_t>(chunk,spec.source_bytes-off));
        if(!seek_read(input,spec.source_offset+off,buf.data(),n))return false;
        for(size_t p=0;p<n;p+=step){const uint16_t d=read_u16(buf.data()+p+(ptq1?26:0));
            if((d&0x7c00u)==0x7c00u)return false;
            if(!ptq1&&(d&0x7fffu))for(size_t j=2;j<step;++j){const unsigned v=buf[p+j];if(v&(v>>1)&0x55u)return false;}
        }off+=n;
    }return true;
}

} // namespace

int main(int argc, char ** argv) {
    bool verify_only = false, strict_native = false;
    int arg_offset = 0;
    while (arg_offset + 1 < argc) {
        const char * flag = argv[arg_offset + 1];
        if (!verify_only && std::strcmp(flag, "--verify") == 0) verify_only = true;
        else if (!strict_native && std::strcmp(flag, "--strict-native") == 0) strict_native = true;
        else break;
        ++arg_offset;
    }
    const int effective_argc = argc - arg_offset;
    int8_t tq2_map[4]{};
    const int8_t * tq2_map_ptr = nullptr;
    if (effective_argc == 2 && std::strcmp(argv[1 + arg_offset], "--help") == 0) {
        std::printf("usage: llama-idxexec-convert [--strict-native] INPUT.gguf OUTPUT.gguf [--tq2-code-map n0p0]\n"
                    "Converts supported TQ1_0, TQ2_0, legacy Pair-v6, STQ1_0,\n"
                    "I2_S, I2_V_4, Q2_0, PQ2_0 and PTQ1_0 weight tensors to standalone Mask32/Struct32.\n"
                    "I2_S preserves FP32 scale; Q2_0/PQ2_0/PTQ1_0 preserve FP16 groups. TQ2_0 requires\n"
                    "the model-specific ternary code map. Other tensors are copied.\n"
                    "Strict mode rejects any unconverted supported-family non-embedding tensor.\n"
                    "Verification: llama-idxexec-convert --verify [--strict-native] INPUT.gguf OUTPUT.gguf\n");
        return 0;
    }
    if (effective_argc != 3 && effective_argc != 5) {
        std::fprintf(stderr, "usage: llama-idxexec-convert INPUT.gguf OUTPUT.gguf [--tq2-code-map n0p0]\n");
        return 2;
    }
    if (effective_argc == 5) {
        if (std::strcmp(argv[3 + arg_offset], "--tq2-code-map") != 0 ||
            std::strlen(argv[4 + arg_offset]) != 4) {
            std::fprintf(stderr, "TQ2_0 needs --tq2-code-map and four symbols from n0p\n");
            return 2;
        }
        for (size_t i = 0; i < 4; ++i) {
            switch (argv[4 + arg_offset][i]) {
                case 'n': tq2_map[i] = -1; break;
                case '0': tq2_map[i] = 0; break;
                case 'p': tq2_map[i] = 1; break;
                default:
                    std::fprintf(stderr, "invalid TQ2_0 map; use n, 0, or p for each code\n");
                    return 2;
            }
        }
        bool has_negative = false, has_zero = false, has_positive = false;
        for (const int8_t value : tq2_map) {
            has_negative |= value == -1;
            has_zero |= value == 0;
            has_positive |= value == 1;
        }
        if (!has_negative || !has_zero || !has_positive) {
            std::fprintf(stderr, "TQ2_0 ternary map must contain -1, 0, and +1\n");
            return 2;
        }
        tq2_map_ptr = tq2_map;
    }

    const std::filesystem::path input_path = argv[1 + arg_offset];
    const std::filesystem::path output_path = argv[2 + arg_offset];
    std::error_code ec;
    if (!std::filesystem::is_regular_file(input_path, ec) || ec ||
        std::filesystem::absolute(input_path, ec).lexically_normal() ==
                std::filesystem::absolute(output_path, ec).lexically_normal() || ec ||
        (verify_only ? !std::filesystem::is_regular_file(output_path, ec)
                     : std::filesystem::exists(output_path, ec)) || ec) {
        std::fprintf(stderr, "input/output paths must differ; output must be absent for conversion and present for verification\n");
        return 2;
    }

    temporary_directory_cleanup temporary_cleanup;
    if (!create_temporary_directory(output_path, &temporary_cleanup)) {
        std::fprintf(stderr, "could not create a private temporary directory beside the output\n");
        return 1;
    }
    const std::filesystem::path temporary_path = temporary_cleanup.file;

    struct gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = nullptr;
    std::unique_ptr<gguf_context, gguf_deleter> gguf(
            gguf_init_from_file(input_path.string().c_str(), params));
    if (!gguf) {
        std::fprintf(stderr, "could not read input GGUF metadata\n");
        return 1;
    }

    const int64_t split_count_key = gguf_find_key(gguf.get(), "split.count");
    if (split_count_key >= 0 &&
        (gguf_get_kv_type(gguf.get(), split_count_key) != GGUF_TYPE_UINT16 ||
         gguf_get_val_u16(gguf.get(), split_count_key) > 1)) {
        std::fprintf(stderr,
                "split GGUF input is not supported by this single-file converter; convert a complete single-file GGUF\n");
        return 1;
    }

    const size_t input_data_offset = gguf_get_data_offset(gguf.get());
    std::vector<TensorSpec> converted;
    std::vector<TensorSpec> all_tensors;
    std::ifstream input(input_path, std::ios::binary);
    if (!input) {
        std::fprintf(stderr, "could not open input GGUF data\n");
        return 1;
    }
    try {
        all_tensors.reserve(size_t(gguf_get_n_tensors(gguf.get())));
        converted.reserve(size_t(gguf_get_n_tensors(gguf.get())));
    } catch (...) {
        return 1;
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        TensorSpec spec{};
        spec.id = i;
        spec.source_type = gguf_get_tensor_type(gguf.get(), i);
        spec.source_bytes = gguf_get_tensor_size(gguf.get(), i);
        const uint64_t tensor_offset = gguf_get_tensor_offset(gguf.get(), i);
        if (tensor_offset > UINT64_MAX - input_data_offset) return 1;
        spec.source_offset = uint64_t(input_data_offset) + tensor_offset;
        const char * tensor_name = gguf_get_tensor_name(gguf.get(), i);
        const bool lookup = is_row_lookup_tensor(tensor_name);
        bool did_convert = false;
        if (!lookup && make_tensor_spec(gguf.get(), i, input_data_offset, tq2_map_ptr, &spec)) {
            if (!new_source_exact(input, spec)) {
                std::fprintf(stderr,
                        "preserving tensor %s: nonfinite scale, nonternary +2 code, or invalid source payload\n",
                        tensor_name);
            } else {
                converted.push_back(spec);
                did_convert = true;
            }
        }
        const bool source_ternary = spec.source_type == GGML_TYPE_TQ1_0 ||
            spec.source_type == GGML_TYPE_TQ2_0 || spec.source_type == GGML_TYPE_STQ1_0 ||
            spec.source_type == GGML_TYPE_I2_S || spec.source_type == GGML_TYPE_I2_V_4 ||
            spec.source_type == GGML_TYPE_IDXEXEC_RESERVED_152 ||
            spec.source_type == GGML_TYPE_Q2_0 || spec.source_type == GGML_TYPE_PQ2_0 || spec.source_type == GGML_TYPE_PTQ1_0 ||
            spec.source_type == GGML_TYPE_Q2_MASK32_0 || spec.source_type == GGML_TYPE_T3P5_0 ||
            spec.source_type == GGML_TYPE_T3B8_0 || spec.source_type == GGML_TYPE_T3P20_0;
        if (strict_native && source_ternary && !lookup && !did_convert) {
            std::fprintf(stderr,
                "strict-native: tensor %s (type %d) cannot be converted losslessly; no output written\n",
                tensor_name, int(spec.source_type));
            return 1;
        }
        all_tensors.push_back(spec);
    }
    if (converted.empty()) {
        std::fprintf(stderr, "no convertible ternary matrix tensors found\n");
        return 1;
    }

    for (const auto & spec : converted) {
        gguf_set_tensor_type(gguf.get(), gguf_get_tensor_name(gguf.get(), spec.id),
                spec.target_type);
    }
    if (!gguf_write_to_file(gguf.get(), temporary_path.string().c_str(), true)) {
        std::filesystem::remove(temporary_path, ec);
        return 1;
    }

    // The source context retains its original data offset. Changing tensor
    // types changes the serialized header and all following tensor offsets,
    // so re-read the metadata-only output and use its actual layout.
    gguf_init_params output_params{};
    output_params.no_alloc = true;
    output_params.ctx = nullptr;
    std::unique_ptr<gguf_context, gguf_deleter> output_gguf(
            gguf_init_from_file(temporary_path.string().c_str(), output_params));
    if (!output_gguf || gguf_get_n_tensors(output_gguf.get()) != gguf_get_n_tensors(gguf.get())) {
        std::filesystem::remove(temporary_path, ec);
        std::fprintf(stderr, "could not read back the converted GGUF header\n");
        return 1;
    }
    const size_t output_data_offset = gguf_get_data_offset(output_gguf.get());

    std::fstream output(temporary_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!input || !output) {
        output.close();
        std::filesystem::remove(temporary_path, ec);
        return 1;
    }
    if (output_data_offset > uint64_t(std::numeric_limits<std::streamoff>::max())) {
        output.close();
        std::filesystem::remove(temporary_path, ec);
        std::fprintf(stderr, "output data offset exceeds stream limits\n");
        return 1;
    }
    output.seekp(std::streamoff(output_data_offset));
    if (!output.good()) {
        output.close();
        std::filesystem::remove(temporary_path, ec);
        return 1;
    }

    uint64_t cursor = output_data_offset;
    size_t converted_count = 0;
    for (const auto & spec : all_tensors) {
        const uint64_t tensor_offset = gguf_get_tensor_offset(output_gguf.get(), spec.id);
        const size_t target_bytes = gguf_get_tensor_size(output_gguf.get(), spec.id);
        if (tensor_offset > UINT64_MAX - output_data_offset) {
            output.close();
            std::filesystem::remove(temporary_path, ec);
            return 1;
        }
        const uint64_t destination_offset = uint64_t(output_data_offset) + tensor_offset;
        if (destination_offset < cursor || !write_zeros(output, destination_offset - cursor)) {
            output.close();
            std::filesystem::remove(temporary_path, ec);
            return 1;
        }
        const auto converted_it = std::find_if(converted.begin(), converted.end(),
                [&](const TensorSpec & item) { return item.id == spec.id; });
        const bool ok = converted_it == converted.end()
                ? append_source_tensor(input, output, spec)
                : append_converted_tensor(input, output,
                        *converted_it, target_bytes);
        if (!ok) {
            output.close();
            std::filesystem::remove(temporary_path, ec);
            std::fprintf(stderr, "failed while writing tensor %s\n",
                    gguf_get_tensor_name(gguf.get(), spec.id));
            return 1;
        }
        if (target_bytes > UINT64_MAX - destination_offset) {
            output.close();
            std::filesystem::remove(temporary_path, ec);
            return 1;
        }
        cursor = destination_offset + target_bytes;
        if (converted_it != converted.end()) ++converted_count;
    }
    const size_t alignment = gguf_get_alignment(output_gguf.get());
    const uint64_t padding = (alignment - cursor % alignment) % alignment;
    if (!write_zeros(output, padding)) {
        output.close();
        std::filesystem::remove(temporary_path, ec);
        return 1;
    }
    output.flush();
    if (!output.good()) {
        output.close();
        std::filesystem::remove(temporary_path, ec);
        return 1;
    }
    output.close();
    input.close();
    if (output.fail()) {
        std::fprintf(stderr, "failed to close the converted GGUF file\n");
        return 1;
    }
    if (padding > UINT64_MAX - cursor) {
        std::fprintf(stderr, "completed GGUF size exceeds the file format limits\n");
        return 1;
    }
    const uint64_t expected_file_size = cursor + padding;
    const uintmax_t actual_file_size = std::filesystem::file_size(temporary_path, ec);
    if (ec || actual_file_size != expected_file_size) {
        std::fprintf(stderr, "temporary GGUF size does not match the completed tensor layout\n");
        return 1;
    }
    if (verify_only) {
        const bool same = files_equal(temporary_path, output_path);
        if (!same) {
            std::fprintf(stderr, "verification failed: output differs from deterministic conversion\n");
            return 1;
        }
        std::printf("verified standalone GGUF: %zu tensors converted; output matches exact conversion\n",
                converted_count);
    } else {
        std::filesystem::create_hard_link(temporary_path, output_path, ec);
        if (ec) {
            std::fprintf(stderr, "could not publish completed output without replacing an existing file: %s\n",
                    ec.message().c_str());
            return 1;
        }
        std::printf("wrote standalone GGUF: %zu tensors converted; source file remains unchanged\n",
                converted_count);
    }
    return 0;
}
