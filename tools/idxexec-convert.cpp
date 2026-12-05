#include <idxexec/c_api.h>

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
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
    uint64_t source_codes_bytes = 0;
    uint64_t source_offset = 0;
    idxexec_v1_operation_desc operation{};
    idxexec_v1_weight_inputs weights{};
    idxexec_v1_repacked_weight_desc result{};
};

struct gguf_deleter {
    void operator()(gguf_context * ctx) const { gguf_free(ctx); }
};

bool mul_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (!result || (b != 0 && a > UINT64_MAX / b)) return false;
    *result = a * b;
    return true;
}

void set_source_view(idxexec_v1_weight_inputs & weights, const void * data,
        uint64_t bytes, uint64_t experts, uint64_t n, uint64_t row_bytes) {
    auto & view = weights.codes;
    view.data = data;
    view.bytes = bytes;
    view.type = IDXEXEC_V1_SCALAR_U8;
    view.memory = IDXEXEC_V1_MEMORY_HOST;
    view.rank = 3;
    view.extent[0] = experts;
    view.extent[1] = n;
    view.extent[2] = row_bytes;
    view.stride_bytes[0] = n * row_bytes;
    view.stride_bytes[1] = row_bytes;
    view.stride_bytes[2] = 1;
    weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_ROW_MAJOR_TERNARY_BLOCKS;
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
    if (!structural && !tq1 && !tq2 && !pair_v6 && !i2_s && !i2_v4) return false;

    const int64_t * ne = gguf_get_tensor_ne(gguf, tensor_id);
    if (!ne || ne[0] <= 0 || ne[1] <= 0 || ne[2] <= 0 || ne[3] != 1 ||
        ne[0] % 256 != 0) return false;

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
    value.target_type = structural ? GGML_TYPE_IDXEXEC_STRUCT32 : GGML_TYPE_IDXEXEC_MASK32;
    value.n = n;
    value.k = k;
    value.experts = experts;
    value.source_bytes = source_bytes;
    value.source_offset = uint64_t(data_offset) + tensor_offset;

    idxexec_v1_operation_desc_init(&value.operation);
    value.operation.shape = {1, n, k};
    value.operation.weight_scale = {
            i2_s || i2_v4 ? IDXEXEC_V1_SCALAR_F32 : IDXEXEC_V1_SCALAR_F16,
            IDXEXEC_V1_SCALE_REDUCTION_K, i2_s || i2_v4 ? uint32_t(k) : 256u};
    value.operation.weight_domain = structural ? IDXEXEC_V1_WEIGHT_STRUCT32
                                               : IDXEXEC_V1_WEIGHT_TERNARY;
    value.operation.weight_encoding = i2_s ? IDXEXEC_V1_ENCODING_I2_S_V1
            : i2_v4 ? IDXEXEC_V1_ENCODING_I2_V4_BASE3
            : structural
            ? IDXEXEC_V1_ENCODING_STQ1_0_SPLIT_CODE_V1
            : pair_v6 ? IDXEXEC_V1_ENCODING_TERNARY_PAIR_NIBBLES
            : tq1 ? IDXEXEC_V1_ENCODING_TQ1_0_BASE3_V1
                  : IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS_32_INTERLEAVED_V1;
    value.operation.weight_block_items = i2_s ? 128u : i2_v4 ? 4u : 256u;
    value.operation.weight_block_stride_bytes = i2_s ? 32u : i2_v4 ? 1u
            : structural ? 42u : tq1 ? 54u : 66u;
    value.operation.weight_scale_offset_bytes = i2_s || i2_v4 ? 0u
            : structural ? 40u : tq1 ? 52u : 64u;
    if (tq2) std::copy(tq2_map, tq2_map + 4, value.operation.code_to_trit);
    idxexec_v1_weight_inputs_init(&value.weights);
    if (pair_v6) {
        uint64_t code_bytes = 0;
        uint64_t scale_bytes = 0;
        const uint64_t tiles = n / 32;
        if (!mul_u64(experts, tiles, &code_bytes) ||
            !mul_u64(code_bytes, k / 4 * 32, &code_bytes) ||
            !mul_u64(experts, tiles, &scale_bytes) ||
            !mul_u64(scale_bytes, k / 256 * 64, &scale_bytes) ||
            code_bytes > source_bytes || scale_bytes != source_bytes - code_bytes) return false;
        value.source_codes_bytes = code_bytes;
        auto & codes = value.weights.codes;
        codes.bytes = code_bytes;
        codes.type = IDXEXEC_V1_SCALAR_U8;
        codes.memory = IDXEXEC_V1_MEMORY_HOST;
        codes.rank = 4;
        codes.extent[0] = experts;
        codes.extent[1] = tiles;
        codes.extent[2] = k / 4;
        codes.extent[3] = 32;
        codes.stride_bytes[0] = tiles * (k / 4) * 32;
        codes.stride_bytes[1] = (k / 4) * 32;
        codes.stride_bytes[2] = 32;
        codes.stride_bytes[3] = 1;
        value.weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_KQUARTET;
        auto & scales = value.weights.scales;
        scales.bytes = scale_bytes;
        scales.type = IDXEXEC_V1_SCALAR_F16;
        scales.memory = IDXEXEC_V1_MEMORY_HOST;
        scales.rank = 4;
        scales.extent[0] = experts;
        scales.extent[1] = tiles;
        scales.extent[2] = k / 256;
        scales.extent[3] = 32;
        scales.stride_bytes[0] = tiles * (k / 256) * 64;
        scales.stride_bytes[1] = (k / 256) * 64;
        scales.stride_bytes[2] = 64;
        scales.stride_bytes[3] = 2;
        value.weights.scales_layout = IDXEXEC_V1_SCALE_LAYOUT_EXPERT_TILE32_GROUP_LANE;
    } else if (i2_v4) {
        auto & codes = value.weights.codes;
        codes.data = nullptr;
        codes.bytes = source_bytes;
        codes.type = IDXEXEC_V1_SCALAR_U8;
        codes.memory = IDXEXEC_V1_MEMORY_HOST;
        codes.rank = 4;
        codes.extent[0] = experts;
        codes.extent[1] = k / 16;
        codes.extent[2] = n;
        codes.extent[3] = 4;
        codes.stride_bytes[0] = (k / 16) * n * 4;
        codes.stride_bytes[1] = n * 4;
        codes.stride_bytes[2] = 4;
        codes.stride_bytes[3] = 1;
        value.weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE4_KQUARTET;
    } else if (i2_s) {
        set_source_view(value.weights, nullptr, source_bytes, experts, n, row_bytes);
        value.weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_ROW_MAJOR_PACKED;
    } else {
        set_source_view(value.weights, nullptr, source_bytes, experts, n, row_bytes);
    }
    idxexec_v1_repacked_weight_desc_init(&value.result);
    const uint32_t target = structural ? IDXEXEC_V1_REPACK_STRUCT32_QR128_TILE32
            : IDXEXEC_V1_REPACK_TERNARY_MASK32_TILE32;
    if (idxexec_v1_repack_weights(&value.operation, &value.weights, target,
                nullptr, 0, nullptr, 0, &value.result) != IDXEXEC_V1_SUCCESS) return false;
    uint64_t expected_target_bytes = 0;
    if (!mul_u64(value.result.codes_bytes, 1, &expected_target_bytes) ||
        value.result.scales_bytes > UINT64_MAX - expected_target_bytes) return false;
    expected_target_bytes += value.result.scales_bytes;
    if (expected_target_bytes > SIZE_MAX) return false;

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
        spec.source_bytes > uint64_t(std::numeric_limits<std::streamsize>::max())) return false;
    std::vector<uint8_t> source;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    try {
        source.resize(size_t(spec.source_bytes));
        codes.resize(size_t(spec.result.codes_bytes));
        scales.resize(size_t(spec.result.scales_bytes));
    } catch (...) {
        return false;
    }
    if (!seek_read(input, spec.source_offset, source.data(), source.size())) return false;
    idxexec_v1_weight_inputs weights = spec.weights;
    weights.codes.data = source.data();
    if (spec.source_type == GGML_TYPE_IDXEXEC_RESERVED_152) {
        weights.codes.bytes = spec.source_codes_bytes;
        weights.scales.data = source.data() + size_t(spec.source_codes_bytes);
        weights.scales.bytes = spec.source_bytes - spec.source_codes_bytes;
    } else if (spec.source_type == GGML_TYPE_I2_V_4) {
        weights.codes.bytes = size_t(spec.source_bytes);
        weights.codes.stride_bytes[0] = (spec.k / 16) * spec.n * 4;
        weights.codes.stride_bytes[1] = spec.n * 4;
        weights.codes.stride_bytes[2] = 4;
        weights.codes.stride_bytes[3] = 1;
    } else if (spec.source_type == GGML_TYPE_I2_S) {
        const size_t row_bytes = ggml_row_size(spec.source_type, int64_t(spec.k));
        weights.codes.bytes = size_t(spec.source_bytes);
        weights.codes.extent[2] = row_bytes;
        weights.codes.stride_bytes[0] = spec.n * row_bytes;
        weights.codes.stride_bytes[1] = row_bytes;
    } else {
        const size_t row_bytes = ggml_row_size(spec.source_type, int64_t(spec.k));
        weights.codes.bytes = size_t(spec.source_bytes);
        weights.codes.extent[2] = row_bytes;
        weights.codes.stride_bytes[0] = spec.n * row_bytes;
        weights.codes.stride_bytes[1] = row_bytes;
    }
    idxexec_v1_repacked_weight_desc result = spec.result;
    if (idxexec_v1_repack_weights(&spec.operation, &weights,
                spec.target_type == GGML_TYPE_IDXEXEC_STRUCT32
                        ? IDXEXEC_V1_REPACK_STRUCT32_QR128_TILE32
                        : IDXEXEC_V1_REPACK_TERNARY_MASK32_TILE32,
                codes.data(), codes.size(), scales.data(), scales.size(),
                &result) != IDXEXEC_V1_SUCCESS) return false;
    if (codes.size() > expected_bytes || scales.size() != expected_bytes - codes.size()) {
        return false;
    }
    output.write(reinterpret_cast<const char *>(codes.data()), std::streamsize(codes.size()));
    output.write(reinterpret_cast<const char *>(scales.data()), std::streamsize(scales.size()));
    return output.good();
}

bool i2_s_scale_is_exact_f16(std::ifstream & input, const TensorSpec & spec) {
    if (spec.source_bytes < 32 || spec.source_offset > UINT64_MAX - spec.source_bytes) {
        return false;
    }
    float scale = 0.0f;
    if (!seek_read(input, spec.source_offset + spec.source_bytes - 32,
                &scale, sizeof(scale)) || !std::isfinite(scale) || scale < 0.0f) {
        return false;
    }
    const ggml_fp16_t half = ggml_fp32_to_fp16(scale);
    const float round_trip = ggml_fp16_to_fp32(half);
    return std::memcmp(&scale, &round_trip, sizeof(scale)) == 0;
}

} // namespace

int main(int argc, char ** argv) {
    const bool verify_only = argc >= 2 && std::strcmp(argv[1], "--verify") == 0;
    const int arg_offset = verify_only ? 1 : 0;
    const int effective_argc = argc - arg_offset;
    int8_t tq2_map[4]{};
    const int8_t * tq2_map_ptr = nullptr;
    if (effective_argc == 2 && std::strcmp(argv[1 + arg_offset], "--help") == 0) {
        std::printf("usage: llama-idxexec-convert INPUT.gguf OUTPUT.gguf [--tq2-code-map n0p0]\n"
                    "Converts supported TQ1_0, TQ2_0, legacy Pair-v6, STQ1_0,\n"
                    "I2_S, and I2_V_4 weight tensors to standalone Mask32/Struct32.\n"
                    "I2_S scales must be exactly representable in FP16. TQ2_0 requires\n"
                    "the model-specific ternary code map. Other tensors are copied.\n"
                    "Verification: llama-idxexec-convert --verify INPUT.gguf OUTPUT.gguf\n");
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
    std::filesystem::path temporary_path = output_path;
    if (verify_only) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        temporary_path += ".idxexec-verify-" + std::to_string(nonce) + ".gguf";
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(input_path, ec) || ec ||
        std::filesystem::absolute(input_path, ec).lexically_normal() ==
                std::filesystem::absolute(output_path, ec).lexically_normal() || ec ||
        (verify_only ? !std::filesystem::is_regular_file(output_path, ec)
                     : std::filesystem::exists(output_path, ec)) || ec ||
        std::filesystem::exists(temporary_path, ec) || ec) {
        std::fprintf(stderr, "input/output paths must differ; output must be absent for conversion and present for verification\n");
        return 2;
    }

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
        if (!is_row_lookup_tensor(tensor_name) &&
            make_tensor_spec(gguf.get(), i, input_data_offset, tq2_map_ptr, &spec)) {
            if (spec.source_type == GGML_TYPE_I2_S &&
                !i2_s_scale_is_exact_f16(input, spec)) {
                std::fprintf(stderr,
                        "preserving I2_S tensor %s: tensor scale is not exactly representable in FP16\n",
                        tensor_name);
            } else {
                converted.push_back(spec);
            }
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
    if (verify_only) {
        const bool same = files_equal(temporary_path, output_path);
        std::filesystem::remove(temporary_path, ec);
        if (!same) {
            std::fprintf(stderr, "verification failed: output differs from deterministic conversion\n");
            return 1;
        }
        std::printf("verified standalone GGUF: %zu tensors converted; output matches exact conversion\n",
                converted_count);
    } else {
        std::printf("wrote standalone GGUF: %zu tensors converted; source file remains unchanged\n",
                converted_count);
    }
    return 0;
}
