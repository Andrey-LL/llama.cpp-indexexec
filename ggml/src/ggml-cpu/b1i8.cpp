#include "ggml-cpu-impl.h"
#include "ops.h"
#include "ggml-b1i8.h"
#include "idxexec/c_api.h"

#include <alloca.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace {

static inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float value = std::ldexp(float(mant), -24);
        return sign ? -value : value;
    }
    if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static void capture_b1i8_matvec(const ggml_compute_params * params,
                                const ggml_tensor * weights,
                                const float * input, const float * output,
                                size_t rows, size_t columns) {
    const char * dir = std::getenv("GGML_B1I8_MATVEC_CAPTURE_DIR");
    const char * target = std::getenv("GGML_B1I8_MATVEC_CAPTURE_TENSOR");
    if (!dir || !*dir || !target || std::strcmp(weights->name, target) != 0) return;
    if (params->nth != 1) {
        std::fprintf(stderr, "B1I8_MATVEC_CAPTURE requires one runtime thread\n");
        return;
    }
    static std::atomic<bool> captured{false};
    if (captured.exchange(true, std::memory_order_relaxed)) return;

    char path[4096];
    const int nw = std::snprintf(path, sizeof(path), "%s/%s.runtime.f32", dir, target);
    if (nw <= 0 || size_t(nw) >= sizeof(path)) return;
    FILE * f = std::fopen(path, "wb");
    if (!f) return;
    const char magic[8] = {'B','1','M','A','T','0','1','\0'};
    const uint32_t dims[2] = {uint32_t(rows), uint32_t(columns)};
    const bool ok = std::fwrite(magic, sizeof(magic), 1, f) == 1 &&
        std::fwrite(dims, sizeof(dims), 1, f) == 1 &&
        std::fwrite(input, sizeof(float), columns, f) == columns &&
        std::fwrite(output, sizeof(float), rows, f) == rows;
    std::fclose(f);
    if (ok) std::fprintf(stderr, "B1I8_MATVEC_CAPTURE tensor=%s rows=%zu columns=%zu\n",
                         target, rows, columns);
}

struct b1i8_context {
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;
    idxexec_v1_prepared_activations * activations = nullptr;
    idxexec_v1_workspace_requirement workspace_requirement{};
    void * workspace_data = nullptr;
    size_t workspace_bytes = 0;
    const char * kernel_id = nullptr;
    uint32_t status = IDXEXEC_V1_SUCCESS;
};

static size_t align_up(size_t value, size_t alignment) {
    if (value > SIZE_MAX - (alignment - 1)) return SIZE_MAX;
    return (value + alignment - 1) & ~(alignment - 1);
}

static uintptr_t align_address(uintptr_t value, size_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) return 0;
    if (value > UINTPTR_MAX - (alignment - 1)) return 0;
    return (value + alignment - 1) & ~(uintptr_t(alignment) - 1u);
}

static void set_const_view(idxexec_v1_const_tensor_view * view, const void * data,
                           uint64_t bytes, uint32_t type, uint32_t rank,
                           const uint64_t * extents, const uint64_t * strides) {
    std::memset(view, 0, sizeof(*view));
    view->data = data;
    view->bytes = bytes;
    view->type = type;
    view->memory = IDXEXEC_V1_MEMORY_HOST;
    view->rank = rank;
    for (uint32_t i = 0; i < rank; ++i) {
        view->extent[i] = extents[i];
        view->stride_bytes[i] = strides[i];
    }
}

static uint32_t init_operation(const ggml_b1i8_extra * extra,
                              idxexec_v1_operation_desc * operation) {
    if (!extra || !operation || extra->input_columns == 0 || extra->output_rows == 0 ||
        extra->input_groups != extra->input_columns / 4 ||
        extra->input_columns % 4 != 0 || extra->act_block < 4 ||
        extra->act_block % 4 != 0 || extra->input_columns % extra->act_block != 0) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    idxexec_v1_operation_desc_init(operation);
    operation->operation = IDXEXEC_V1_OPERATION_MATMUL;
    operation->shape.m = 1;
    operation->shape.n = extra->output_rows;
    operation->shape.k = extra->input_columns;
    operation->weight_domain = IDXEXEC_V1_WEIGHT_INDEXED_CODEBOOK;
    operation->weight_quantization.scheme = IDXEXEC_V1_QUANT_PREQUANTIZED;
    operation->codebook_size = 2;
    operation->weight_encoding = IDXEXEC_V1_ENCODING_B1I8_GROUP4_U4_V1;
    operation->weight_index_bits = 1;
    operation->weight_scale = {IDXEXEC_V1_SCALAR_F16,
            IDXEXEC_V1_SCALE_REDUCTION_K, 4};
    operation->activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
    operation->activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_F32_B1I8_LUT16;
    operation->activation_quantization = {IDXEXEC_V1_QUANT_B1I8_COMBINATION_LUT16_V1,
            1, extra->act_block, 1, IDXEXEC_V1_ROUNDING_RNE};
    operation->activation_code_type = IDXEXEC_V1_SCALAR_F32;
    operation->activation_scale = {IDXEXEC_V1_SCALAR_F32,
            IDXEXEC_V1_SCALE_REDUCTION_K, extra->act_block};
    operation->integer_dot_items = 1;
    operation->scale_application = IDXEXEC_V1_SCALE_INTEGER_SUM_THEN_SINGLE_FP32;
    operation->accumulator_type = IDXEXEC_V1_ACCUMULATOR_I32_THEN_FP32_SCALE;
    operation->require_exact_integer_dot = 1;
    operation->require_fp32_fma_order = 0;
    operation->allow_reassociation = 0;
    return IDXEXEC_V1_SUCCESS;
}

static uint32_t compile_plan(const ggml_b1i8_extra * extra,
                             idxexec_v1_plan ** plan,
                             idxexec_v1_workspace_requirement * workspace,
                             const char ** kernel_id) {
    idxexec_v1_operation_desc operation;
    uint32_t status = init_operation(extra, &operation);
    if (status != IDXEXEC_V1_SUCCESS) return status;

    idxexec_v1_target target;
    idxexec_v1_target_init(&target);
    target.backend = IDXEXEC_V1_BACKEND_CPU;
    idxexec_v1_optimization_policy policy;
    idxexec_v1_optimization_policy_init(&policy);
    const char * forced = std::getenv("GGML_B1I8_MATVEC");
    if (forced && *forced) policy.required_kernel_id = forced;

    status = idxexec_v1_compile(&operation, &target, &policy, plan);
    if (status != IDXEXEC_V1_SUCCESS) return status;
    idxexec_v1_workspace_requirement_init(workspace);
    status = idxexec_v1_plan_query_workspace(*plan, 1, workspace);
    if (status != IDXEXEC_V1_SUCCESS) {
        idxexec_v1_plan_destroy(*plan);
        *plan = nullptr;
        return status;
    }
    idxexec_v1_plan_info info;
    idxexec_v1_plan_info_init(&info);
    status = idxexec_v1_plan_get_info(*plan, &info);
    if (status == IDXEXEC_V1_SUCCESS && kernel_id) *kernel_id = info.kernel_id;
    if (status != IDXEXEC_V1_SUCCESS) {
        idxexec_v1_plan_destroy(*plan);
        *plan = nullptr;
    }
    return status;
}

static uint32_t prepare_weight_views(const ggml_tensor * tensor,
                                    const ggml_b1i8_extra * extra,
                                    idxexec_v1_weight_inputs * inputs) {
    if (!tensor || !extra || !inputs || !extra->codebooks || !extra->weight_scale) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const uint64_t groups = extra->input_groups;
    const uint64_t tile_bytes = groups * 16;
    const uint64_t code_extents[3] = {extra->output_rows / 32, groups, 16};
    const uint64_t code_strides[3] = {tile_bytes, 16, 1};
    const uint64_t book_extents[3] = {groups, 4, 2};
    const uint64_t book_strides[3] = {8, 2, 1};
    const uint64_t scale_extents[1] = {groups};
    const uint64_t scale_strides[1] = {sizeof(uint16_t)};

    idxexec_v1_weight_inputs_init(inputs);
    set_const_view(&inputs->codes, tensor->data, ggml_nbytes(tensor),
            IDXEXEC_V1_SCALAR_U8, 3, code_extents, code_strides);
    inputs->codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_KGROUP_U4;
    set_const_view(&inputs->codebook, extra->codebooks,
            groups * 8 * sizeof(int8_t), IDXEXEC_V1_SCALAR_I8, 3,
            book_extents, book_strides);
    set_const_view(&inputs->scales, extra->weight_scale,
            groups * sizeof(uint16_t), IDXEXEC_V1_SCALAR_F16, 1,
            scale_extents, scale_strides);
    inputs->scales_layout = IDXEXEC_V1_SCALE_LAYOUT_SHARED_REDUCTION_GROUP;
    inputs->expert_placement = IDXEXEC_V1_EXPERT_PLACEMENT_IDENTITY;
    return IDXEXEC_V1_SUCCESS;
}

static uint32_t create_context(const ggml_tensor * tensor,
                               const ggml_b1i8_extra * extra,
                               b1i8_context * context) {
    if (!context) return IDXEXEC_V1_INVALID_ARGUMENT;
    context->status = compile_plan(extra, &context->plan,
            &context->workspace_requirement, &context->kernel_id);
    if (context->status != IDXEXEC_V1_SUCCESS) return context->status;
    idxexec_v1_weight_inputs weights;
    context->status = prepare_weight_views(tensor, extra, &weights);
    if (context->status != IDXEXEC_V1_SUCCESS) return context->status;
    context->status = idxexec_v1_prepare_weights(context->plan, &weights, nullptr,
            &context->weights);
    return context->status;
}

static void destroy_context(b1i8_context * context) {
    if (!context) return;
    idxexec_v1_prepared_activations_destroy(context->activations);
    idxexec_v1_prepared_weights_destroy(context->weights);
    idxexec_v1_plan_destroy(context->plan);
    context->activations = nullptr;
    context->weights = nullptr;
    context->plan = nullptr;
}

static uint32_t prepare_activations(b1i8_context * context,
                                    const ggml_b1i8_extra * extra,
                                    const float * input, size_t columns) {
    if (!context || !context->plan || !context->weights || !input ||
        columns != extra->input_columns) return IDXEXEC_V1_INVALID_ARGUMENT;
    idxexec_v1_activation_inputs activations;
    idxexec_v1_activation_inputs_init(&activations);
    const uint64_t extents[2] = {1, columns};
    const uint64_t strides[2] = {columns * sizeof(float), sizeof(float)};
    set_const_view(&activations.codes, input, columns * sizeof(float),
            IDXEXEC_V1_SCALAR_F32, 2, extents, strides);
    const uint64_t coefficient_extent[1] = {1};
    const uint64_t coefficient_stride[1] = {sizeof(float)};
    set_const_view(&activations.scales, &extra->lut_coeff, sizeof(float),
            IDXEXEC_V1_SCALAR_F32, 1, coefficient_extent, coefficient_stride);

    idxexec_v1_workspace workspace;
    idxexec_v1_workspace_init(&workspace);
    workspace.data = context->workspace_data;
    workspace.bytes = context->workspace_bytes;
    workspace.memory = IDXEXEC_V1_MEMORY_HOST;
    idxexec_v1_prepared_activations_destroy(context->activations);
    context->activations = nullptr;
    return idxexec_v1_prepare_activations(context->plan, context->weights,
            &activations, &workspace, nullptr, &context->activations);
}

static uint32_t execute(const b1i8_context * context, const float * output,
                        size_t rows, size_t column_begin, size_t column_count) {
    if (!context || !context->plan || !context->weights || !context->activations || !output) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    args.output.data = const_cast<float *>(output);
    args.output.bytes = rows * sizeof(float);
    args.output.type = IDXEXEC_V1_SCALAR_F32;
    args.output.memory = IDXEXEC_V1_MEMORY_HOST;
    args.output.rank = 2;
    args.output.extent[0] = 1;
    args.output.extent[1] = rows;
    args.output.stride_bytes[0] = rows * sizeof(float);
    args.output.stride_bytes[1] = sizeof(float);
    args.row_begin = 0;
    args.row_count = 1;
    args.column_begin = column_begin;
    args.column_count = column_count;
    return idxexec_v1_execute(context->plan, context->weights,
            context->activations, &args);
}

static uint32_t shared_workspace_bytes(const ggml_tensor * src0, size_t * bytes,
                                       size_t * alignment) {
    if (!src0 || !bytes || !alignment) return IDXEXEC_V1_INVALID_ARGUMENT;
    const auto * extra = static_cast<const ggml_b1i8_extra *>(src0->extra);
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_workspace_requirement requirement{};
    uint32_t status = compile_plan(extra, &plan, &requirement, nullptr);
    if (status != IDXEXEC_V1_SUCCESS) return status;
    idxexec_v1_plan_destroy(plan);
    if (requirement.bytes > SIZE_MAX || requirement.alignment == 0 ||
        requirement.alignment > SIZE_MAX ||
        (requirement.alignment & (requirement.alignment - 1)) != 0) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    *alignment = size_t(requirement.alignment);
    size_t offset = align_up(sizeof(b1i8_context), alignof(b1i8_context));
    if (offset == SIZE_MAX || alignof(b1i8_context) - 1 > SIZE_MAX - offset) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    offset += alignof(b1i8_context) - 1;
    if (offset > SIZE_MAX - (*alignment - 1) ||
        offset + (*alignment - 1) > SIZE_MAX - size_t(requirement.bytes)) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    *bytes = offset + (*alignment - 1) + size_t(requirement.bytes);
    return IDXEXEC_V1_SUCCESS;
}

} // namespace

extern "C" size_t ggml_b1i8_work_size(const struct ggml_tensor * src0, int n_tasks) {
    const auto * extra = src0 ? static_cast<const ggml_b1i8_extra *>(src0->extra) : nullptr;
    if (!extra || n_tasks <= 0) {
        return 0;
    }
    const char * shared_env = std::getenv("GGML_B1I8_SHARED_PREP");
    if (!shared_env || !*shared_env || std::strcmp(shared_env, "0") == 0) return 0;
    size_t bytes = 0;
    size_t alignment = 0;
    if (shared_workspace_bytes(src0, &bytes, &alignment) != IDXEXEC_V1_SUCCESS) return 0;
    return bytes;
}

extern "C" void ggml_compute_forward_b1i8(const struct ggml_compute_params * params,
                                             struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const auto * extra = static_cast<const ggml_b1i8_extra *>(src0->extra);
    GGML_ASSERT(extra != nullptr && extra->codebooks != nullptr && extra->weight_scale != nullptr);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == extra->input_columns && src0->ne[1] == extra->output_rows);
    GGML_ASSERT(src0->ne[1] % 32 == 0 && extra->act_block != 0 && extra->act_block % 4 == 0);

    const size_t columns = size_t(src0->ne[0]);
    const size_t rows = size_t(src0->ne[1]);
    GGML_ASSERT(columns <= SIZE_MAX / sizeof(float));
    const size_t nvec = size_t(src1->ne[1]) * size_t(src1->ne[2]) * size_t(src1->ne[3]);
    const size_t tiles = rows / 32;
    const size_t tile_begin = (tiles * size_t(params->ith)) / size_t(params->nth);
    const size_t tile_end = (tiles * size_t(params->ith + 1)) / size_t(params->nth);
    const bool has_work = tile_begin < tile_end;
    const char * shared_env = std::getenv("GGML_B1I8_SHARED_PREP");
    const bool shared_prep = shared_env && *shared_env && std::strcmp(shared_env, "0") != 0;

    auto load_input = [&](size_t iv, float * output) {
        const size_t i3 = iv / (size_t(src1->ne[2]) * size_t(src1->ne[1]));
        const size_t rem = iv % (size_t(src1->ne[2]) * size_t(src1->ne[1]));
        const size_t i2 = rem / size_t(src1->ne[1]);
        const size_t i1 = rem % size_t(src1->ne[1]);
        const char * source = static_cast<const char *>(src1->data) +
                i3 * src1->nb[3] + i2 * src1->nb[2] + i1 * src1->nb[1];
        if (src1->type == GGML_TYPE_F32) {
            std::memcpy(output, source, columns * sizeof(float));
        } else {
            const auto * half = reinterpret_cast<const uint16_t *>(source);
            for (size_t i = 0; i < columns; ++i) output[i] = half_to_float(half[i]);
        }
    };

    static std::atomic<bool> logged{false};
    if (shared_prep) {
        GGML_ASSERT(params->wdata != nullptr);
        const uintptr_t base = reinterpret_cast<uintptr_t>(params->wdata);
        const uintptr_t context_address = align_address(base, alignof(b1i8_context));
        GGML_ASSERT(context_address != 0);
        auto * context = reinterpret_cast<b1i8_context *>(context_address);
        if (params->ith == 0) {
            new (context) b1i8_context{};
            context->status = create_context(src0, extra, context);
            if (context->status == IDXEXEC_V1_SUCCESS) {
                GGML_ASSERT(context->workspace_requirement.bytes <= SIZE_MAX &&
                        context->workspace_requirement.alignment > 0 &&
                        context->workspace_requirement.alignment <= SIZE_MAX &&
                        (context->workspace_requirement.alignment &
                         (context->workspace_requirement.alignment - 1)) == 0 &&
                        context->workspace_requirement.memory == IDXEXEC_V1_MEMORY_HOST &&
                        context_address <= UINTPTR_MAX - sizeof(b1i8_context));
                const uintptr_t workspace_address = align_address(
                        context_address + sizeof(b1i8_context),
                        size_t(context->workspace_requirement.alignment));
                GGML_ASSERT(workspace_address != 0);
                context->workspace_data = reinterpret_cast<void *>(workspace_address);
                context->workspace_bytes = size_t(context->workspace_requirement.bytes);
            }
            if (context->status == IDXEXEC_V1_SUCCESS &&
                !logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "B1I8_OPERATION kernel=%s workers=%d\n",
                        context->kernel_id ? context->kernel_id : "unknown", params->nth);
            }
        }
        ggml_barrier(params->threadpool);
        GGML_ASSERT(context->status == IDXEXEC_V1_SUCCESS);

        float * input = static_cast<float *>(alloca(columns * sizeof(float)));

        for (size_t iv = 0; iv < nvec; ++iv) {
            if (params->ith == 0) {
                load_input(iv, input);
                context->status = prepare_activations(context, extra, input, columns);
            }

            ggml_barrier(params->threadpool);
            GGML_ASSERT(context->status == IDXEXEC_V1_SUCCESS);

            if (has_work) {
                float * out = static_cast<float *>(dst->data) + iv * size_t(dst->ne[0]);
                const uint32_t status = execute(context, out, rows,
                        tile_begin * 32, (tile_end - tile_begin) * 32);
                GGML_ASSERT(status == IDXEXEC_V1_SUCCESS);
                if (iv == 0) capture_b1i8_matvec(params, src0, input, out, rows, columns);
            }

            ggml_barrier(params->threadpool);
        }
        if (params->ith == 0) destroy_context(context);
        return;
    }

    if (!has_work) return;
    b1i8_context context{};
    GGML_ASSERT(create_context(src0, extra, &context) == IDXEXEC_V1_SUCCESS);
    GGML_ASSERT(context.workspace_requirement.memory == IDXEXEC_V1_MEMORY_HOST);
    GGML_ASSERT(context.workspace_requirement.bytes <= SIZE_MAX &&
            context.workspace_requirement.alignment <= SIZE_MAX);
    const size_t workspace_size = size_t(context.workspace_requirement.bytes);
    const size_t workspace_alignment = size_t(context.workspace_requirement.alignment);
    GGML_ASSERT(workspace_alignment > 0 &&
            (workspace_alignment & (workspace_alignment - 1)) == 0 &&
            workspace_size <= SIZE_MAX - (workspace_alignment - 1));
    void * allocation = alloca(workspace_size + workspace_alignment - 1);
    const uintptr_t workspace_address = align_address(
            reinterpret_cast<uintptr_t>(allocation), workspace_alignment);
    GGML_ASSERT(workspace_address != 0);
    context.workspace_data = reinterpret_cast<void *>(workspace_address);
    context.workspace_bytes = workspace_size;
    float * input = static_cast<float *>(alloca(columns * sizeof(float)));
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "B1I8_OPERATION kernel=%s\n",
                context.kernel_id ? context.kernel_id : "unknown");
    }

    for (size_t iv = 0; iv < nvec; ++iv) {
        load_input(iv, input);
        GGML_ASSERT(prepare_activations(&context, extra, input, columns) ==
                IDXEXEC_V1_SUCCESS);

        float * out = static_cast<float *>(dst->data) + iv * size_t(dst->ne[0]);
        GGML_ASSERT(execute(&context, out, rows,
                tile_begin * 32, (tile_end - tile_begin) * 32) == IDXEXEC_V1_SUCCESS);
        if (iv == 0) capture_b1i8_matvec(params, src0, input, out, rows, columns);
    }
    destroy_context(&context);
}

extern "C" void ggml_compute_forward_b1i8_get_rows(const struct ggml_compute_params * params,
                                                      struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const auto * extra = static_cast<const ggml_b1i8_extra *>(src0->extra);
    GGML_ASSERT(extra != nullptr && extra->codebooks != nullptr && extra->weight_scale != nullptr);
    GGML_ASSERT(src0->type == GGML_TYPE_B1I8 && src1->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == extra->input_columns);

    const int64_t columns = src0->ne[0];
    const int64_t nr = ggml_nelements(src1);
    GGML_ASSERT(dst->ne[0] == columns && ggml_nrows(dst) == nr);

    const int64_t dr = (nr + params->nth - 1) / params->nth;
    const int64_t ir0 = dr * params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);
    const size_t groups = extra->input_groups;
    const size_t tile_bytes = groups * 16;
    const auto * packed = static_cast<const uint8_t *>(src0->data);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i / (src1->ne[1] * src1->ne[0]);
        const int64_t rem12 = i - i12 * src1->ne[1] * src1->ne[0];
        const int64_t i11 = rem12 / src1->ne[0];
        const int64_t i10 = rem12 - i11 * src1->ne[0];
        const auto * index_ptr = reinterpret_cast<const int32_t *>(
            static_cast<const char *>(src1->data) + i10 * src1->nb[0] +
            i11 * src1->nb[1] + i12 * src1->nb[2]);
        const int64_t row = *index_ptr;
        GGML_ASSERT(row >= 0 && row < extra->output_rows);

        auto * out = reinterpret_cast<float *>(
            static_cast<char *>(dst->data) + i10 * dst->nb[1] +
            i11 * dst->nb[2] + i12 * dst->nb[3]);
        const auto * tile = packed + (row / 32) * tile_bytes;
        const size_t lane = size_t(row & 31);
        for (size_t col = 0; col < size_t(columns); ++col) {
            const size_t group = col / 4;
            const size_t bit = col & 3;
            const uint8_t byte = tile[group * 16 + (lane >> 1)];
            const uint8_t nibble = uint8_t((byte >> ((lane & 1) * 4)) & 0x0fu);
            const int state_bit = (nibble >> bit) & 1;
            const int8_t q = extra->codebooks[group * 8 + bit * 2 + state_bit];
            out[col] = float(q) * half_to_float(extra->weight_scale[group]);
        }
    }
}
