#include "ggml-cpu-impl.h"
#include "ops.h"
#include "ggml-qv8.h"
#include "idxexec/indexed_matvec.hpp"

#include <algorithm>
#include <alloca.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

static float qv8_half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 31u;
    const uint32_t mant = h & 1023u;
    if (exp == 0) {
        const float v = mant == 0 ? 0.0f : std::ldexp(float(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        const uint32_t bits = sign | 0x7f800000u | (mant << 13);
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    const uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

static bool make_qv8_factory(size_t columns, idxexec::indexed_matvec_factory * factory) {
    idxexec::indexed_matvec_params p{};
    p.profile_id = "qv8-v2-add-mean-add";
    p.index_bits = 4;
    p.index_states = 16;
    p.logical_values_per_index = 8;
    p.reduction_items = uint32_t(columns);
    p.output_items_per_call = 32;
    p.semantics = idxexec::index_semantics::qv8_two_lut16;
    p.prepared = idxexec::prepared_layout::lut16_qv8_matvec_tile32;
    idxexec::indexed_matvec_selection selection{};
    selection.kernel_id = "auto";
    selection.backend = idxexec::backend_kind::cpu;
    const char * forced = std::getenv("GGML_QV8_MATVEC");
    if (forced && *forced) selection.kernel_id = forced;
    return idxexec::indexed_matvec_make_factory(p, selection, factory) &&
           factory->run_qv8_matvec != nullptr;
}

static inline int8_t qv8_saturate(double v) {
    const double rounded = std::nearbyint(v);
    return int8_t(rounded < -127.0 ? -127.0 : rounded > 127.0 ? 127.0 : rounded);
}

static void prepare_qv8(const ggml_qv8_extra * extra, const float * input,
                        int8_t * q, double * block_scales, int8_t * luts,
                        int32_t * means, double * step_out) {
    const size_t cols = extra->input_columns;
    for (size_t b = 0; b < cols / 32; ++b) {
        double amax = 0.0;
        for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(double(input[b * 32 + j])));
        const double s = amax > 0.0 ? amax / 127.0 : 1.0;
        block_scales[b] = s;
        for (size_t j = 0; j < 32; ++j) {
            const double v = std::nearbyint(double(input[b * 32 + j]) / s);
            q[b * 32 + j] = int8_t(v < -127.0 ? -127.0 : v > 127.0 ? 127.0 : v);
        }
    }

    double vmax = 1e-12;
    for (size_t g = 0; g < extra->input_groups; ++g) {
        const size_t block = (g * 8) / 32;
        const double xs = block_scales[block];
        const double cs = qv8_half_to_float(extra->code_scales[g]);
        const int8_t * books = extra->codebooks + g * 256;
        for (size_t state = 0; state < 16; ++state) {
            for (size_t table = 0; table < 2; ++table) {
                double dot = 0.0;
                const int8_t * code = books + (table * 16 + state) * 8;
                for (size_t k = 0; k < 8; ++k) dot += double(q[g * 8 + k]) * xs * double(code[k]) * cs;
                vmax = std::max(vmax, std::abs(dot));
            }
        }
    }
    const double step = std::max(vmax / 127.0 * double(extra->lut_factor), 1e-12);
    *step_out = step;

    for (size_t g = 0; g < extra->input_groups; ++g) {
        const size_t block = (g * 8) / 32;
        const double xs = block_scales[block];
        const double cs = qv8_half_to_float(extra->code_scales[g]);
        const int8_t * books = extra->codebooks + g * 256;
        for (size_t table = 0; table < 2; ++table) {
            for (size_t state = 0; state < 16; ++state) {
                double dot = 0.0;
                const int8_t * code = books + (table * 16 + state) * 8;
                for (size_t k = 0; k < 8; ++k) dot += double(q[g * 8 + k]) * xs * double(code[k]) * cs;
                luts[g * 32 + table * 16 + state] = qv8_saturate(dot / step);
            }
        }
        if (extra->kinds[g] == 1) {
            double dot = 0.0;
            const int8_t * mean = extra->means + g * 8;
            for (size_t k = 0; k < 8; ++k) dot += double(q[g * 8 + k]) * xs * double(mean[k]) * cs;
            const double rounded = std::nearbyint(dot / step);
            means[g] = int32_t(std::clamp(rounded, double(INT32_MIN), double(INT32_MAX)));
        } else {
            means[g] = 0;
        }
    }
}

} // namespace

extern "C" size_t ggml_qv8_work_size(const ggml_tensor * src0, int n_tasks) {
    const auto * extra = src0 ? static_cast<const ggml_qv8_extra *>(src0->extra) : nullptr;
    if (!extra || !extra->input_columns || n_tasks <= 0) return 0;
    return 0;
}

extern "C" void ggml_compute_forward_qv8(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * weights = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    const auto * extra = static_cast<const ggml_qv8_extra *>(weights->extra);
    GGML_ASSERT(extra && extra->codebooks && extra->means && extra->code_scales && extra->kinds);
    GGML_ASSERT(weights->type == GGML_TYPE_QV8 &&
                (input->type == GGML_TYPE_F32 || input->type == GGML_TYPE_F16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && weights->ne[0] == extra->input_columns);
    GGML_ASSERT(weights->ne[1] == extra->output_rows && extra->input_columns % 32 == 0);
    GGML_ASSERT(extra->output_rows % 32 == 0 && extra->input_groups == extra->input_columns / 8);
    GGML_ASSERT(std::isfinite(extra->lut_factor) && extra->lut_factor > 0.0f);
    for (size_t g = 0; g < extra->input_groups; ++g) {
        GGML_ASSERT(extra->kinds[g] <= 1);
        const float scale = qv8_half_to_float(extra->code_scales[g]);
        GGML_ASSERT(std::isfinite(scale) && scale > 0.0f);
    }

    idxexec::indexed_matvec_factory factory{};
    GGML_ASSERT(make_qv8_factory(extra->input_columns, &factory));
    const size_t cols = extra->input_columns;
    const size_t rows = extra->output_rows;
    const size_t groups = extra->input_groups;
    const size_t nvec = size_t(input->ne[1]) * size_t(input->ne[2]) * size_t(input->ne[3]);
    const size_t tiles = rows / 32;
    const size_t tile_begin = tiles * size_t(params->ith) / size_t(params->nth);
    const size_t tile_end = tiles * size_t(params->ith + 1) / size_t(params->nth);
    const size_t tile_count = tile_end - tile_begin;
    if (!tile_count) return;

    auto * q = static_cast<int8_t *>(alloca(cols));
    auto * input_f32 = static_cast<float *>(alloca(cols * sizeof(float)));
    auto * block_scales = static_cast<double *>(alloca((cols / 32) * sizeof(double)));
    auto * luts = static_cast<int8_t *>(alloca(groups * 32));
    auto * means = static_cast<int32_t *>(alloca(groups * sizeof(int32_t)));
    auto * partial = static_cast<int32_t *>(alloca(tile_count * 32 * sizeof(int32_t)));
    const auto * indices = static_cast<const uint8_t *>(weights->data);

    for (size_t iv = 0; iv < nvec; ++iv) {
        const size_t i3 = iv / (size_t(input->ne[2]) * size_t(input->ne[1]));
        const size_t rem = iv % (size_t(input->ne[2]) * size_t(input->ne[1]));
        const size_t i2 = rem / size_t(input->ne[1]);
        const size_t i1 = rem % size_t(input->ne[1]);
        const char * input_ptr = static_cast<const char *>(input->data) +
            i3 * input->nb[3] + i2 * input->nb[2] + i1 * input->nb[1];
        if (input->type == GGML_TYPE_F32) {
            std::memcpy(input_f32, input_ptr, cols * sizeof(float));
        } else {
            const auto * half = reinterpret_cast<const uint16_t *>(input_ptr);
            for (size_t i = 0; i < cols; ++i) input_f32[i] = qv8_half_to_float(half[i]);
        }
        double step = 1e-12;
        prepare_qv8(extra, input_f32, q, block_scales, luts, means, &step);

        idxexec::indexed_qv8_matvec_call call{};
        call.indices = indices;
        call.lut_pairs = luts;
        call.mean_terms = means;
        call.output = partial;
        call.output_begin = tile_begin * 32;
        call.output_count = tile_count * 32;
        call.group_count = groups;
        GGML_ASSERT(factory.run_qv8_matvec(&call));
        float * y = reinterpret_cast<float *>(static_cast<char *>(dst->data) + iv * size_t(dst->ne[0]));
        for (size_t r = 0; r < call.output_count; ++r) {
            y[call.output_begin + r] = float(double(partial[r]) * step);
        }
    }
}

extern "C" void ggml_compute_forward_qv8_get_rows(const ggml_compute_params * params,
                                                    ggml_tensor * dst) {
    const ggml_tensor * weights = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const auto * extra = static_cast<const ggml_qv8_extra *>(weights->extra);
    GGML_ASSERT(extra && extra->codebooks && extra->means && extra->code_scales && extra->kinds);
    GGML_ASSERT(weights->type == GGML_TYPE_QV8 && ids->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[0] == extra->input_columns && extra->output_rows % 32 == 0);

    const int64_t count = ggml_nelements(ids);
    const int64_t per_worker = (count + params->nth - 1) / params->nth;
    const int64_t begin = per_worker * params->ith;
    const int64_t end = MIN(begin + per_worker, count);
    const size_t groups = extra->input_groups;
    const auto * packed = static_cast<const uint8_t *>(weights->data);
    for (int64_t i = begin; i < end; ++i) {
        const int64_t i12 = i / (ids->ne[1] * ids->ne[0]);
        const int64_t rem12 = i - i12 * ids->ne[1] * ids->ne[0];
        const int64_t i11 = rem12 / ids->ne[0];
        const int64_t i10 = rem12 - i11 * ids->ne[0];
        const auto * id = reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) +
            i10 * ids->nb[0] + i11 * ids->nb[1] + i12 * ids->nb[2]);
        const int64_t row = *id;
        GGML_ASSERT(row >= 0 && row < extra->output_rows);
        auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data) +
            i10 * dst->nb[1] + i11 * dst->nb[2] + i12 * dst->nb[3]);
        for (size_t g = 0; g < groups; ++g) {
            const uint8_t index = packed[(size_t(row / 32) * groups + g) * 32 + size_t(row % 32)];
            const int8_t * books = extra->codebooks + g * 256;
            const int8_t * a = books + size_t(index & 15u) * 8;
            const int8_t * b = books + (16 + size_t(index >> 4)) * 8;
            const int8_t * mean = extra->means + g * 8;
            const float scale = qv8_half_to_float(extra->code_scales[g]);
            for (size_t k = 0; k < 8; ++k) {
                const int32_t value = int32_t(a[k]) + int32_t(b[k]) +
                    (extra->kinds[g] == 1 ? int32_t(mean[k]) : 0);
                out[g * 8 + k] = float(value) * scale;
            }
        }
    }
}
