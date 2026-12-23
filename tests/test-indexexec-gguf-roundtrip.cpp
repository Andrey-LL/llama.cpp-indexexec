#include <ggml.h>
#include <gguf.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct native_type {
    ggml_type type;
    const char * name;
};

constexpr std::array<native_type, 7> native_types = {{
    { GGML_TYPE_IDXEXEC_STRUCT32,       "IDXEXEC_STRUCT32" },
    { GGML_TYPE_IDXEXEC_MASK32,         "IDXEXEC_MASK32" },
    { GGML_TYPE_IDXEXEC_MASK32_S64,     "IDXEXEC_MASK32_S64" },
    { GGML_TYPE_IDXEXEC_MASK32_S128,    "IDXEXEC_MASK32_S128" },
    { GGML_TYPE_IDXEXEC_MASK32_F32T,    "IDXEXEC_MASK32_F32T" },
    { GGML_TYPE_IDXEXEC_MASK32_S32,     "IDXEXEC_MASK32_S32" },
    { GGML_TYPE_IDXEXEC_MASK32_S16,     "IDXEXEC_MASK32_S16" },
}};

int copy_gguf(const char * input, const char * output) {
    ggml_context * tensors = nullptr;
    gguf_init_params params{};
    params.no_alloc = false;
    params.ctx = &tensors;
    gguf_context * gguf = gguf_init_from_file(input, params);
    if (gguf == nullptr) {
        std::fprintf(stderr, "C++ GGUF reader rejected %s\n", input);
        return 1;
    }
    gguf_context * copied = gguf_init_empty();
    bool ok = copied != nullptr;
    for (int64_t i = 0; ok && i < gguf_get_n_tensors(gguf); ++i) {
        ggml_tensor * tensor = ggml_get_tensor(tensors, gguf_get_tensor_name(gguf, i));
        if (tensor == nullptr || tensor->type != gguf_get_tensor_type(gguf, i)) {
            ok = false;
            break;
        }
        gguf_add_tensor(copied, tensor);
    }
    if (ok) {
        ok = gguf_write_to_file(copied, output, false);
    }
    gguf_free(copied);
    gguf_free(gguf);
    ggml_free(tensors);
    if (!ok) {
        std::fprintf(stderr, "C++ GGUF writer failed for %s\n", output);
        return 1;
    }
    return 0;
}

int generate_gguf(const char * output) {
    ggml_init_params params{};
    params.mem_size = 1u << 20;
    params.no_alloc = true;
    ggml_context * tensors = ggml_init(params);
    if (tensors == nullptr) {
        std::fprintf(stderr, "could not allocate GGML metadata context\n");
        return 1;
    }
    gguf_context * gguf = gguf_init_empty();
    std::vector<std::vector<uint8_t>> payloads;
    payloads.reserve(native_types.size() * 2);

    for (const native_type & native : native_types) {
        for (int signed_view = 0; signed_view != 2; ++signed_view) {
            const std::string name = std::string("native.") + native.name +
                (signed_view == 0 ? ".uint8" : ".int8");
            const int64_t ne[3] = { 256, 33, 2 };
            ggml_tensor * tensor = ggml_new_tensor(tensors, native.type, 3, ne);
            if (tensor == nullptr) {
                std::fprintf(stderr, "could not create tensor %s\n", name.c_str());
                gguf_free(gguf);
                ggml_free(tensors);
                return 1;
            }
            ggml_set_name(tensor, name.c_str());
            gguf_add_tensor(gguf, tensor);

            const size_t nbytes = ggml_nbytes(tensor);
            payloads.emplace_back(nbytes);
            std::vector<uint8_t> & payload = payloads.back();
            for (size_t i = 0; i < nbytes; ++i) {
                payload[i] = static_cast<uint8_t>(i + (signed_view == 0 ? 0 : 128));
            }
            gguf_set_tensor_data(gguf, name.c_str(), payload.data());
        }
    }

    // Exercise checked cumulative offset recomputation after a type change.
    const std::string changed_name = "native.IDXEXEC_MASK32.uint8";
    gguf_set_tensor_type(gguf, changed_name.c_str(), GGML_TYPE_IDXEXEC_MASK32_S128);
    const int64_t changed_id = gguf_find_tensor(gguf, changed_name.c_str());
    if (changed_id < 0 || payloads.size() <= 2) {
        gguf_free(gguf);
        ggml_free(tensors);
        return 1;
    }
    std::vector<uint8_t> & changed_payload = payloads[2];
    changed_payload.resize(gguf_get_tensor_size(gguf, changed_id));
    for (size_t i = 0; i < changed_payload.size(); ++i) {
        changed_payload[i] = static_cast<uint8_t>(i);
    }
    gguf_set_tensor_data(gguf, changed_name.c_str(), changed_payload.data());

    const bool ok = gguf_write_to_file(gguf, output, false);
    gguf_free(gguf);
    ggml_free(tensors);
    if (!ok) {
        std::fprintf(stderr, "C++ GGUF writer failed for %s\n", output);
        return 1;
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "copy") == 0) {
        return copy_gguf(argv[2], argv[3]);
    }
    if (argc == 3 && std::strcmp(argv[1], "generate") == 0) {
        return generate_gguf(argv[2]);
    }
    std::fprintf(stderr, "usage: test-indexexec-gguf-roundtrip copy INPUT OUTPUT | generate OUTPUT\n");
    return 2;
}
