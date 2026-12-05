#include "q2lut.cuh"
#include "ggml-cpu/ternary-operation.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(GGML_INDEXED_EXEC_CUDA_OPERATION)
#include <idxexec/c_api.h>
#endif

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
struct idxexec_operation_v2_entry {
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;

    ~idxexec_operation_v2_entry() {
        idxexec_v1_prepared_weights_destroy(weights);
        idxexec_v1_plan_destroy(plan);
    }
};

struct idxexec_operation_v2_pending {
    cudaEvent_t completion = nullptr;
    idxexec_v1_prepared_activations * activations = nullptr;
    std::shared_ptr<idxexec_operation_v2_entry> entry;
    const void * source_data = nullptr;
    void * workspace = nullptr;
    size_t workspace_bytes = 0;
    int device = 0;
};

struct idxexec_operation_v2_free_event {
    cudaEvent_t event = nullptr;
    int device = 0;
};

struct idxexec_operation_v2_free_workspace {
    void * data = nullptr;
    size_t bytes = 0;
    int device = 0;
};

using idxexec_operation_v2_key =
        std::tuple<const void *, const ggml_tensor *, int, int, int, int, int>;
using idxexec_operation_v2_mmid_key =
        std::tuple<const void *, const ggml_tensor *, int, int, int, int, int, int, int, int, int, int>;
static std::mutex idxexec_operation_v2_mutex;
static std::map<idxexec_operation_v2_key,
        std::shared_ptr<idxexec_operation_v2_entry>> idxexec_operation_v2_cache;
static std::map<idxexec_operation_v2_mmid_key,
        std::shared_ptr<idxexec_operation_v2_entry>> idxexec_operation_v2_mmid_cache;
static std::mutex idxexec_operation_v2_pending_mutex;
static std::vector<idxexec_operation_v2_pending> idxexec_operation_v2_pending_work;
static std::vector<idxexec_operation_v2_free_event> idxexec_operation_v2_free_events;
static std::vector<idxexec_operation_v2_free_workspace> idxexec_operation_v2_free_workspaces;

static void idxexec_operation_v2_cache_workspace_locked(
        void * workspace, size_t bytes, int device) {
    if (!workspace || bytes == 0) return;
    try {
        idxexec_operation_v2_free_workspaces.push_back({workspace, bytes, device});
    } catch (...) {
        int previous_device = 0;
        (void) cudaGetDevice(&previous_device);
        if (cudaSetDevice(device) == cudaSuccess) (void) cudaFree(workspace);
        (void) cudaSetDevice(previous_device);
    }
}

static void idxexec_operation_v2_reap_pending();

static bool idxexec_operation_v2_acquire_workspace(
        size_t required_bytes, size_t required_alignment, int device,
        void ** workspace, size_t * allocated_bytes) {
    if (!workspace || !allocated_bytes || required_bytes == 0) return false;
    *workspace = nullptr;
    *allocated_bytes = 0;
    idxexec_operation_v2_reap_pending();

    int previous_device = 0;
    (void) cudaGetDevice(&previous_device);
    if (cudaSetDevice(device) != cudaSuccess) return false;
    {
        std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
        auto best = idxexec_operation_v2_free_workspaces.end();
        for (auto it = idxexec_operation_v2_free_workspaces.begin();
             it != idxexec_operation_v2_free_workspaces.end(); ++it) {
            if (it->device == device && it->bytes >= required_bytes &&
                (best == idxexec_operation_v2_free_workspaces.end() ||
                 it->bytes < best->bytes)) {
                best = it;
            }
        }
        if (best != idxexec_operation_v2_free_workspaces.end()) {
            *workspace = best->data;
            *allocated_bytes = best->bytes;
            idxexec_operation_v2_free_workspaces.erase(best);
        }
    }
    if (!*workspace) {
        if (cudaMalloc(workspace, required_bytes) != cudaSuccess) {
            (void) cudaSetDevice(previous_device);
            return false;
        }
        *allocated_bytes = required_bytes;
    }
    const bool aligned = required_alignment <= 1 ||
            reinterpret_cast<uintptr_t>(*workspace) % required_alignment == 0;
    (void) cudaSetDevice(previous_device);
    if (!aligned) {
        int current_device = 0;
        (void) cudaGetDevice(&current_device);
        if (cudaSetDevice(device) == cudaSuccess) (void) cudaFree(*workspace);
        (void) cudaSetDevice(current_device);
        *workspace = nullptr;
        *allocated_bytes = 0;
        return false;
    }
    return true;
}

static void idxexec_operation_v2_release_idle_workspaces() {
    std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
    int previous_device = 0;
    (void) cudaGetDevice(&previous_device);
    for (const auto & workspace : idxexec_operation_v2_free_workspaces) {
        if (cudaSetDevice(workspace.device) == cudaSuccess) {
            (void) cudaFree(workspace.data);
        }
    }
    idxexec_operation_v2_free_workspaces.clear();
    (void) cudaSetDevice(previous_device);
}

static void idxexec_operation_v2_reap_pending_locked() {
    int previous_device = 0;
    (void) cudaGetDevice(&previous_device);
    for (auto it = idxexec_operation_v2_pending_work.begin();
         it != idxexec_operation_v2_pending_work.end();) {
        if (cudaSetDevice(it->device) != cudaSuccess ||
            cudaEventQuery(it->completion) != cudaSuccess) {
            ++it;
            continue;
        }
        idxexec_v1_prepared_activations_destroy(it->activations);
        idxexec_operation_v2_cache_workspace_locked(
                it->workspace, it->workspace_bytes, it->device);
        try {
            idxexec_operation_v2_free_events.push_back({it->completion, it->device});
        } catch (...) {
            (void) cudaEventDestroy(it->completion);
        }
        it = idxexec_operation_v2_pending_work.erase(it);
    }
    (void) cudaSetDevice(previous_device);
}

static void idxexec_operation_v2_reap_pending() {
    std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
    idxexec_operation_v2_reap_pending_locked();
}

static bool idxexec_operation_v2_defer_until_complete(
        std::shared_ptr<idxexec_operation_v2_entry> entry,
        idxexec_v1_prepared_activations * activations,
        void * workspace, size_t workspace_bytes, const void * source_data,
        int device, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
    idxexec_operation_v2_reap_pending_locked();

    int previous_device = 0;
    (void) cudaGetDevice(&previous_device);
    if (cudaSetDevice(device) != cudaSuccess) {
        return false;
    }
    cudaEvent_t completion = nullptr;
    const auto reusable = std::find_if(idxexec_operation_v2_free_events.begin(),
            idxexec_operation_v2_free_events.end(),
            [device](const idxexec_operation_v2_free_event & candidate) {
                return candidate.device == device;
            });
    if (reusable != idxexec_operation_v2_free_events.end()) {
        completion = reusable->event;
        idxexec_operation_v2_free_events.erase(reusable);
    } else if (cudaEventCreateWithFlags(&completion, cudaEventDisableTiming) != cudaSuccess) {
        completion = nullptr;
    }
    if (!completion || cudaEventRecord(completion, stream) != cudaSuccess) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(activations);
        idxexec_operation_v2_cache_workspace_locked(workspace, workspace_bytes, device);
        if (completion) (void) cudaEventDestroy(completion);
        (void) cudaSetDevice(previous_device);
        return false;
    }
    try {
        idxexec_operation_v2_pending_work.push_back({completion, activations,
                std::move(entry), source_data, workspace, workspace_bytes, device});
    } catch (...) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(activations);
        idxexec_operation_v2_cache_workspace_locked(workspace, workspace_bytes, device);
        (void) cudaEventDestroy(completion);
        (void) cudaSetDevice(previous_device);
        return false;
    }
    (void) cudaSetDevice(previous_device);
    return true;
}

static void idxexec_operation_v2_erase_range(const void * allocation_base,
                                              size_t allocation_bytes) {
    if (!allocation_base || allocation_bytes == 0) return;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(allocation_base);
    const uintptr_t end = allocation_bytes > UINTPTR_MAX - begin
            ? UINTPTR_MAX : begin + allocation_bytes;
    {
        std::lock_guard<std::mutex> pending_lock(idxexec_operation_v2_pending_mutex);
        idxexec_operation_v2_reap_pending_locked();
        int previous_device = 0;
        (void) cudaGetDevice(&previous_device);
        for (auto it = idxexec_operation_v2_pending_work.begin();
             it != idxexec_operation_v2_pending_work.end();) {
            const uintptr_t source = reinterpret_cast<uintptr_t>(it->source_data);
            if (source < begin || source >= end) {
                ++it;
                continue;
            }
            if (cudaSetDevice(it->device) != cudaSuccess ||
                cudaEventSynchronize(it->completion) != cudaSuccess) {
                ++it;
                continue;
            }
            idxexec_v1_prepared_activations_destroy(it->activations);
            idxexec_operation_v2_cache_workspace_locked(
                    it->workspace, it->workspace_bytes, it->device);
            try {
                idxexec_operation_v2_free_events.push_back({it->completion, it->device});
            } catch (...) {
                (void) cudaEventDestroy(it->completion);
            }
            it = idxexec_operation_v2_pending_work.erase(it);
        }
        (void) cudaSetDevice(previous_device);
    }
    std::lock_guard<std::mutex> lock(idxexec_operation_v2_mutex);
    for (auto it = idxexec_operation_v2_cache.begin();
         it != idxexec_operation_v2_cache.end();) {
        const uintptr_t source = reinterpret_cast<uintptr_t>(std::get<0>(it->first));
        if (source >= begin && source < end) it = idxexec_operation_v2_cache.erase(it);
        else ++it;
    }
    for (auto it = idxexec_operation_v2_mmid_cache.begin();
         it != idxexec_operation_v2_mmid_cache.end();) {
        const uintptr_t source = reinterpret_cast<uintptr_t>(std::get<0>(it->first));
        if (source >= begin && source < end) it = idxexec_operation_v2_mmid_cache.erase(it);
        else ++it;
    }
}

static void idxexec_cuda_set_const_view(idxexec_v1_const_tensor_view & view,
        const void * data, size_t bytes, uint32_t type, uint32_t memory,
        uint32_t rank, const uint64_t extent[4], const uint64_t strides[4]) {
    view.data = data;
    view.bytes = bytes;
    view.type = type;
    view.memory = memory;
    view.rank = rank;
    for (size_t i = 0; i < 4; ++i) {
        view.extent[i] = extent[i];
        view.stride_bytes[i] = strides[i];
    }
}

static void idxexec_cuda_set_mutable_view(idxexec_v1_mutable_tensor_view & view,
        void * data, size_t bytes, uint32_t type, uint32_t memory,
        uint32_t rank, const uint64_t extent[4], const uint64_t strides[4]) {
    view.data = data;
    view.bytes = bytes;
    view.type = type;
    view.memory = memory;
    view.rank = rank;
    for (size_t i = 0; i < 4; ++i) {
        view.extent[i] = extent[i];
        view.stride_bytes[i] = strides[i];
    }
}

static bool idxexec_cuda_operation_desc(
        const ggml_tensor * tensor, uint64_t rows, uint64_t output_rows,
        uint64_t input_columns, int scale_group, uint32_t routing,
        uint32_t global_experts, uint32_t routes_per_token, uint32_t channels,
        idxexec_v1_operation_desc * operation) {
    if (!tensor || !operation || rows == 0 || output_rows == 0 || input_columns == 0) {
        return false;
    }
    int8_t code_map[4]{};
    uint32_t block_items = 0;
    uint32_t block_stride = 0;
    uint32_t scale_offset = 0;
    uint32_t code_offset = 0;
    const bool stq1 = tensor->type == GGML_TYPE_STQ1_0;
    if (stq1) {
        // STQ1_0 is a native GGML block format, not a sidecar ternary format.
        block_items = 256;
        block_stride = 42;
        scale_offset = 40;
        code_offset = 0;
    } else if (!ggml_indexed_ternary_get_format(tensor, code_map, &block_items,
                       &block_stride, &scale_offset, &code_offset)) {
        return false;
    }
    if (scale_group != int(block_items) || input_columns % block_items != 0) {
        return false;
    }

    idxexec_v1_operation_desc_init(operation);
    operation->shape = {rows, output_rows, input_columns};
    operation->weight_domain = stq1 ? IDXEXEC_V1_WEIGHT_STRUCT32 : IDXEXEC_V1_WEIGHT_TERNARY;
    operation->weight_encoding = stq1 ? IDXEXEC_V1_ENCODING_STQ1_0_SPLIT_CODE_V1
                                      : IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS;
    for (size_t i = 0; i < 4; ++i) operation->code_to_trit[i] = code_map[i];
    operation->weight_block_items = block_items;
    operation->weight_block_stride_bytes = block_stride;
    operation->weight_scale_offset_bytes = scale_offset;
    operation->weight_code_offset_bytes = code_offset;
    operation->weight_scale = {IDXEXEC_V1_SCALAR_F16,
            IDXEXEC_V1_SCALE_REDUCTION_K, block_items};
    if (stq1) {
        if (block_items != 256 || block_stride != 42 || scale_offset != 40 || code_offset != 0) {
            return false;
        }
        operation->weight_block_items = 256;
        operation->weight_block_stride_bytes = 42;
        operation->weight_scale_offset_bytes = 40;
        operation->weight_code_offset_bytes = 0;
    }
    operation->activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
    if (stq1) {
        operation->activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_F32_BLOCK_Q8;
        operation->activation_quantization = {IDXEXEC_V1_QUANT_Q8_K_BLOCK_V1,
                1, 256, 8, IDXEXEC_V1_ROUNDING_RNE};
        operation->activation_code_type = IDXEXEC_V1_SCALAR_F32;
        operation->activation_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, 256};
        operation->integer_dot_items = 256;
    } else {
        operation->activation_encoding = IDXEXEC_V1_ACTIVATION_BLOCKED_I8_EMBEDDED_SCALE;
        operation->activation_code_type = IDXEXEC_V1_SCALAR_U8;
        operation->activation_scale = {IDXEXEC_V1_SCALAR_F16,
                IDXEXEC_V1_SCALE_REDUCTION_K, 32};
        operation->activation_block_stride_bytes = 36;
        operation->activation_code_offset_bytes = 4;
        operation->activation_code_stride_bytes = 1;
        operation->activation_scale_offset_bytes = 0;
        operation->integer_dot_items = 32;
    }
    operation->scale_application = IDXEXEC_V1_SCALE_NESTED_FP32_FMA;
    operation->accumulator_type = IDXEXEC_V1_ACCUMULATOR_FP32;
    operation->require_exact_integer_dot = 1;
    operation->require_fp32_fma_order = 1;
    operation->allow_reassociation = 0;
    operation->routing_kind = routing;
    operation->global_expert_count = global_experts;
    operation->routes_per_token = routes_per_token;
    if (routing == IDXEXEC_V1_ROUTING_TOPK_PER_TOKEN) {
        operation->activation_mapping = IDXEXEC_V1_ACTIVATION_MAP_CYCLIC_CHANNELS;
        operation->activation_channels_per_token = channels;
    } else {
        operation->activation_mapping = IDXEXEC_V1_ACTIVATION_MAP_ONE_ROW_PER_TOKEN;
        operation->activation_channels_per_token = 0;
    }
    return true;
}

static uint32_t idxexec_cuda_prepare_raw_ternary_weights(
        const ggml_tensor * tensor, const void * data, size_t bytes,
        size_t row_stride, size_t expert_stride, size_t experts, size_t rows,
        bool expert_sharded, int expert_base, cudaStream_t stream,
        const idxexec_v1_operation_desc * operation, idxexec_v1_plan * plan,
        idxexec_v1_prepared_weights ** prepared) {
    if (!tensor || !data || !plan || !prepared || bytes == 0 || row_stride == 0 ||
        expert_stride == 0 || experts == 0 || rows == 0 ||
        operation->weight_block_items == 0 ||
        operation->shape.k % operation->weight_block_items != 0) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t blocks = size_t(operation->shape.k / operation->weight_block_items);
    if (blocks > SIZE_MAX / operation->weight_block_stride_bytes) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t row_bytes = blocks * operation->weight_block_stride_bytes;
    if (row_bytes == 0 || row_stride < row_bytes ||
        rows - 1 > (SIZE_MAX - row_bytes) / row_stride) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t rows_span = (rows - 1) * row_stride + row_bytes;
    if (expert_stride < rows_span || experts - 1 > (SIZE_MAX - rows_span) / expert_stride ||
        bytes < (experts - 1) * expert_stride + rows_span) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }

    idxexec_v1_weight_inputs weights;
    idxexec_v1_weight_inputs_init(&weights);
    const uint64_t extent[4] = {uint64_t(experts), uint64_t(rows), uint64_t(row_bytes), 0};
    const uint64_t strides[4] = {expert_stride, row_stride, 1, 0};
    idxexec_cuda_set_const_view(weights.codes, data, bytes, IDXEXEC_V1_SCALAR_U8,
            IDXEXEC_V1_MEMORY_DEVICE, 3, extent, strides);
    weights.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_ROW_MAJOR_TERNARY_BLOCKS;
    if (expert_sharded) {
        if (expert_base < 0) return IDXEXEC_V1_INVALID_ARGUMENT;
        weights.expert_placement = IDXEXEC_V1_EXPERT_PLACEMENT_CONTIGUOUS_RANGE;
        weights.global_expert_base = uint32_t(expert_base);
    }
    return idxexec_v1_prepare_weights(plan, &weights,
            reinterpret_cast<void *>(stream), prepared);
}

static uint32_t idxexec_cuda_operation_execute_dense_impl(
        const ggml_tensor * tensor, const void * source_data, size_t source_bytes,
        size_t source_row_stride,
        const void * activation_data, size_t activation_bytes,
        size_t activation_row_stride, bool activation_f32, float * output,
        int ncols, int nrows, int nvec, int stride_vec_dst,
        int scale_group, int device, cudaStream_t stream) {
    if (!tensor || !source_data || !activation_data || !output || ncols <= 0 ||
        nrows <= 0 || nvec <= 0 || stride_vec_dst < nrows ||
        (activation_f32 != (tensor->type == GGML_TYPE_STQ1_0))) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    bool stream_capturing = false;
    {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const cudaError_t capture_status = cudaStreamIsCapturing(stream, &capture);
        stream_capturing = capture_status == cudaSuccess &&
                capture != cudaStreamCaptureStatusNone;
    }
    const size_t activation_item_bytes = activation_f32
            ? sizeof(float) : sizeof(block_q8_1);
    const size_t activation_items = activation_f32
            ? size_t(ncols) : size_t(ncols / QK8_1);
    if ((!activation_f32 && ncols % QK8_1 != 0) ||
        activation_items > SIZE_MAX / activation_item_bytes ||
        activation_row_stride < activation_items * activation_item_bytes ||
        size_t(nvec - 1) > (SIZE_MAX - activation_items * activation_item_bytes) /
                activation_row_stride ||
        activation_bytes < size_t(nvec - 1) * activation_row_stride +
                activation_items * activation_item_bytes) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    idxexec_operation_v2_reap_pending();
    const idxexec_operation_v2_key key{
        source_data, tensor, ncols, nrows, nvec, scale_group, device};
    std::shared_ptr<idxexec_operation_v2_entry> entry;
    {
        std::lock_guard<std::mutex> lock(idxexec_operation_v2_mutex);
        const auto found = idxexec_operation_v2_cache.find(key);
        if (found != idxexec_operation_v2_cache.end()) entry = found->second;
    }
    if (!entry) {
        try {
            entry = std::make_shared<idxexec_operation_v2_entry>();
        } catch (const std::bad_alloc &) {
            return IDXEXEC_V1_INSUFFICIENT_BUFFER;
        }
        idxexec_v1_operation_desc operation{};
        if (!idxexec_cuda_operation_desc(tensor, uint64_t(nvec), uint64_t(nrows),
                    uint64_t(ncols), scale_group, IDXEXEC_V1_ROUTING_DENSE,
                    0, 0, 0, &operation)) {
            return IDXEXEC_V1_UNSUPPORTED_FORMAT;
        }

        idxexec_v1_target target;
        idxexec_v1_target_init(&target);
        target.backend = IDXEXEC_V1_BACKEND_CUDA;
        target.device_index = device;
        uint32_t status = idxexec_v1_compile(&operation, &target, nullptr, &entry->plan);
        if (status != IDXEXEC_V1_SUCCESS) return status;

        status = idxexec_cuda_prepare_raw_ternary_weights(tensor, source_data,
                source_bytes, source_row_stride, source_bytes, 1, size_t(nrows),
                false, 0, stream, &operation, entry->plan, &entry->weights);
        if (status != IDXEXEC_V1_SUCCESS) {
            (void) cudaStreamSynchronize(stream);
            return status;
        }
        // The CUDA provider completes its weight preparation before returning.
        // Avoid a cross-stream event dependency during CUDA graph capture.
        {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_mutex);
            const auto inserted = idxexec_operation_v2_cache.emplace(key, entry);
            if (!inserted.second && inserted.first->second != entry) {
                (void) cudaStreamSynchronize(stream);
                entry = inserted.first->second;
            }
        }
    }
    idxexec_v1_activation_inputs activation_inputs;
    idxexec_v1_activation_inputs_init(&activation_inputs);
    const uint64_t activation_extent[4] = {uint64_t(nvec),
            uint64_t(activation_items), 0, 0};
    const uint64_t activation_strides[4] = {activation_row_stride,
            activation_item_bytes, 0, 0};
    idxexec_cuda_set_const_view(activation_inputs.codes, activation_data,
            activation_bytes, activation_f32 ? IDXEXEC_V1_SCALAR_F32 : IDXEXEC_V1_SCALAR_U8,
            IDXEXEC_V1_MEMORY_DEVICE, 2, activation_extent, activation_strides);
    idxexec_v1_workspace workspace;
    idxexec_v1_workspace_init(&workspace);
    idxexec_v1_workspace_requirement requirement{};
    requirement.struct_size = sizeof(requirement);
    uint32_t status = idxexec_v1_plan_query_workspace(entry->plan, uint64_t(nvec),
            &requirement);
    if (status != IDXEXEC_V1_SUCCESS || requirement.bytes > SIZE_MAX ||
        requirement.alignment > SIZE_MAX) {
        return status == IDXEXEC_V1_SUCCESS ? IDXEXEC_V1_INVALID_ARGUMENT : status;
    }
    workspace.memory = requirement.memory;
    void * workspace_data = nullptr;
    size_t workspace_allocated_bytes = 0;
    if (requirement.bytes != 0) {
        if (requirement.memory != IDXEXEC_V1_MEMORY_DEVICE ||
            !idxexec_operation_v2_acquire_workspace(size_t(requirement.bytes),
                    size_t(requirement.alignment), device, &workspace_data,
                    &workspace_allocated_bytes)) {
            return IDXEXEC_V1_INSUFFICIENT_BUFFER;
        }
        workspace.data = workspace_data;
        workspace.bytes = size_t(requirement.bytes);
    }
    idxexec_v1_prepared_activations * prepared_activations = nullptr;
    status = idxexec_v1_prepare_activations(entry->plan, entry->weights,
            &activation_inputs, &workspace, reinterpret_cast<void *>(stream),
            &prepared_activations);
    if (status != IDXEXEC_V1_SUCCESS) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        if (workspace_data) {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
            idxexec_operation_v2_cache_workspace_locked(
                    workspace_data, workspace_allocated_bytes, device);
        }
        return status;
    }

    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    const uint64_t output_extent[4] = {uint64_t(nvec), uint64_t(nrows), 0, 0};
    const uint64_t output_strides[4] = {size_t(stride_vec_dst) * sizeof(float), sizeof(float), 0, 0};
    idxexec_cuda_set_mutable_view(args.output, output,
            size_t(nvec) * size_t(stride_vec_dst) * sizeof(float),
            IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_DEVICE, 2,
            output_extent, output_strides);
    args.row_count = uint64_t(nvec);
    args.column_count = uint64_t(nrows);
    args.stream = reinterpret_cast<void *>(stream);
    // The provider prepares its computational view from the borrowed packed bytes.
    // Tensor storage remains Runtime-owned and execution stays ordered on its stream.
    status = idxexec_v1_execute(entry->plan, entry->weights, prepared_activations, &args);
    if (status != IDXEXEC_V1_SUCCESS) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        if (workspace_data) {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
            idxexec_operation_v2_cache_workspace_locked(
                    workspace_data, workspace_allocated_bytes, device);
        }
        return status;
    }
    // The dense Q8_1 CUDA provider borrows device-resident activation blocks;
    // after execute enqueues the kernel, its prepared handle owns no device data.
    // Avoid recording/querying a completion event in a graph capture: that event
    // is only needed for providers that retain temporary device allocations.
    if (stream_capturing && !activation_f32 && workspace_data == nullptr) {
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        return status;
    }
    if (!idxexec_operation_v2_defer_until_complete(entry, prepared_activations,
            workspace_data, workspace_allocated_bytes, source_data, device, stream)) {
        return IDXEXEC_V1_INTERNAL_ERROR;
    }
    return status;
}

uint32_t ggml_cuda_idxexec_operation_execute_dense(
        const ggml_tensor * tensor, const void * source_data, size_t source_bytes,
        size_t source_row_stride, const block_q8_1 * activations, float * output,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int scale_group, int device, cudaStream_t stream) {
    if (stride_vec_y <= 0 || ncols <= 0 || ncols % QK8_1 != 0 ||
        size_t(stride_vec_y) > SIZE_MAX / sizeof(block_q8_1)) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t row_stride = size_t(stride_vec_y) * sizeof(block_q8_1);
    const size_t row_bytes = size_t(ncols / QK8_1) * sizeof(block_q8_1);
    if (nvec <= 0 || size_t(nvec - 1) > (SIZE_MAX - row_bytes) / row_stride) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t bytes = size_t(nvec - 1) * row_stride + row_bytes;
    return idxexec_cuda_operation_execute_dense_impl(tensor, source_data, source_bytes,
            source_row_stride, activations, bytes, row_stride, false, output,
            ncols, nrows, nvec, stride_vec_dst, scale_group, device, stream);
}

uint32_t ggml_cuda_idxexec_operation_execute_dense_f32(
        const ggml_tensor * tensor, const void * source_data, size_t source_bytes,
        size_t source_row_stride, const float * activations, size_t activation_bytes,
        size_t activation_row_stride, float * output, int ncols, int nrows, int nvec,
        int stride_vec_dst, int scale_group, int device, cudaStream_t stream) {
    return idxexec_cuda_operation_execute_dense_impl(tensor, source_data, source_bytes,
            source_row_stride, activations, activation_bytes, activation_row_stride,
            true, output, ncols, nrows, nvec, stride_vec_dst, scale_group, device, stream);
}

uint32_t ggml_cuda_idxexec_operation_execute_mmid(
        const ggml_tensor * tensor, const void * source_data, size_t source_bytes,
        size_t source_row_stride, size_t source_expert_stride,
        const block_q8_1 * activations, const int32_t * expert_ids, float * output,
        int ncols, int nrows, int nexperts, int top_k, int channels, int tokens,
        int stride_vec_y, int ids_stride, size_t stride_slot_dst,
        size_t stride_token_dst, int scale_group, int device, bool expert_sharded,
        int expert_base, cudaStream_t stream,
        cudaEvent_t after_activation_prepare) {
    idxexec_operation_v2_reap_pending();
    const int64_t route_count_64 = int64_t(top_k) * tokens;
    const int64_t activation_rows_64 = int64_t(channels) * tokens;
    if (!tensor || !source_data || !activations || !expert_ids || !output ||
        ncols <= 0 || nrows <= 0 || nexperts <= 0 ||
        top_k <= 0 || channels <= 0 || tokens <= 0 || stride_vec_y <= 0 ||
        ids_stride < top_k || (scale_group != 64 && scale_group != 128) ||
        ncols % scale_group != 0 || ncols % QK8_1 != 0 ||
        route_count_64 > 65535 || activation_rows_64 > 65535 ||
        nrows > INT_MAX - 31 || (expert_sharded && expert_base < 0) ||
        stride_slot_dst < size_t(nrows) || stride_token_dst == 0) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }

    const size_t q8_blocks = size_t(ncols / QK8_1);
    if (size_t(stride_vec_y) < q8_blocks ||
        size_t(tokens) > SIZE_MAX / size_t(ids_stride) / sizeof(int32_t) ||
        size_t(tokens) > SIZE_MAX / stride_token_dst / sizeof(float)) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    if (size_t(ids_stride) > SIZE_MAX / sizeof(int32_t) ||
        stride_slot_dst < size_t(nrows) ||
        size_t(top_k) > SIZE_MAX / stride_slot_dst ||
        stride_token_dst < size_t(top_k) * stride_slot_dst ||
        size_t(stride_vec_y) > SIZE_MAX / sizeof(block_q8_1)) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }

    const int local_expert_base = expert_sharded ? expert_base : 0;
    const int global_expert_count = expert_sharded ? 0 : nexperts;
    const idxexec_operation_v2_mmid_key key{
        source_data, tensor, ncols, nrows, nexperts, top_k, channels, tokens,
        local_expert_base, global_expert_count, scale_group, device};
    std::shared_ptr<idxexec_operation_v2_entry> entry;
    {
        std::lock_guard<std::mutex> lock(idxexec_operation_v2_mutex);
        const auto found = idxexec_operation_v2_mmid_cache.find(key);
        if (found != idxexec_operation_v2_mmid_cache.end()) entry = found->second;
    }
    if (!entry) {
        try {
            entry = std::make_shared<idxexec_operation_v2_entry>();
        } catch (const std::bad_alloc &) {
            return IDXEXEC_V1_INSUFFICIENT_BUFFER;
        }
        idxexec_v1_operation_desc operation{};
        if (!idxexec_cuda_operation_desc(tensor, uint64_t(route_count_64),
                    uint64_t(nrows), uint64_t(ncols), scale_group,
                    IDXEXEC_V1_ROUTING_TOPK_PER_TOKEN,
                    uint32_t(global_expert_count), uint32_t(top_k),
                    uint32_t(channels), &operation)) {
            return IDXEXEC_V1_UNSUPPORTED_FORMAT;
        }

        idxexec_v1_target target;
        idxexec_v1_target_init(&target);
        target.backend = IDXEXEC_V1_BACKEND_CUDA;
        target.device_index = device;
        uint32_t status = idxexec_v1_compile(&operation, &target, nullptr, &entry->plan);
        if (status != IDXEXEC_V1_SUCCESS) return status;
        idxexec_v1_plan_info plan_info{};
        plan_info.struct_size = sizeof(plan_info);
        idxexec_v1_plan_get_info(entry->plan, &plan_info);
        std::fprintf(stderr,
                "[indexed-exec] CUDA MUL_MAT_ID OperationDesc kernel=%s K=%d N=%d experts=%d top_k=%d device=%d\n",
                plan_info.kernel_id ? plan_info.kernel_id : "<none>",
                ncols, nrows, nexperts, top_k, device);

        status = idxexec_cuda_prepare_raw_ternary_weights(tensor, source_data,
                source_bytes, source_row_stride, source_expert_stride,
                size_t(nexperts), size_t(nrows), expert_sharded, local_expert_base,
                stream, &operation, entry->plan, &entry->weights);
        if (status != IDXEXEC_V1_SUCCESS) {
            (void) cudaStreamSynchronize(stream);
            return status;
        }
        // The CUDA provider completes its weight preparation before returning.
        // Avoid a cross-stream event dependency during CUDA graph capture.
        {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_mutex);
            const auto inserted = idxexec_operation_v2_mmid_cache.emplace(key, entry);
            if (!inserted.second && inserted.first->second != entry) {
                (void) cudaStreamSynchronize(stream);
                entry = inserted.first->second;
            }
        }
    }
    const size_t activation_rows = size_t(activation_rows_64);
    const size_t activation_row_stride = size_t(stride_vec_y) * sizeof(block_q8_1);
    const size_t activation_row_bytes = q8_blocks * sizeof(block_q8_1);
    if (activation_rows - 1 > (SIZE_MAX - activation_row_bytes) / activation_row_stride) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t activation_bytes = (activation_rows - 1) * activation_row_stride +
            activation_row_bytes;
    idxexec_v1_activation_inputs activation_inputs;
    idxexec_v1_activation_inputs_init(&activation_inputs);
    const uint64_t activation_extent[4] = {activation_rows, q8_blocks, 0, 0};
    const uint64_t activation_strides[4] = {activation_row_stride,
            sizeof(block_q8_1), 0, 0};
    idxexec_cuda_set_const_view(activation_inputs.codes, activations, activation_bytes,
            IDXEXEC_V1_SCALAR_U8, IDXEXEC_V1_MEMORY_DEVICE, 2,
            activation_extent, activation_strides);

    const size_t id_row_stride = size_t(ids_stride) * sizeof(int32_t);
    const size_t id_row_bytes = size_t(top_k) * sizeof(int32_t);
    if (size_t(tokens - 1) > (SIZE_MAX - id_row_bytes) / id_row_stride) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t id_bytes = size_t(tokens - 1) * id_row_stride + id_row_bytes;
    const size_t output_route_bytes =
            (size_t(top_k - 1) * stride_slot_dst + size_t(nrows)) * sizeof(float);
    if (size_t(tokens - 1) >
            (SIZE_MAX / sizeof(float) - output_route_bytes / sizeof(float)) /
                    stride_token_dst) {
        return IDXEXEC_V1_INVALID_ARGUMENT;
    }
    const size_t output_bytes = size_t(tokens - 1) * stride_token_dst * sizeof(float) +
            output_route_bytes;

    idxexec_v1_workspace_requirement requirement{};
    requirement.struct_size = sizeof(requirement);
    if (idxexec_v1_plan_query_workspace(entry->plan, activation_rows,
                &requirement) != IDXEXEC_V1_SUCCESS ||
        requirement.memory != IDXEXEC_V1_MEMORY_DEVICE || requirement.bytes == 0 ||
        requirement.bytes > SIZE_MAX || requirement.bytes % sizeof(uint32_t) != 0) {
        return IDXEXEC_V1_UNSUPPORTED_TARGET;
    }
    void * workspace = nullptr;
    size_t workspace_allocated_bytes = 0;
    if (!idxexec_operation_v2_acquire_workspace(size_t(requirement.bytes),
            size_t(requirement.alignment), device, &workspace,
            &workspace_allocated_bytes)) return IDXEXEC_V1_INSUFFICIENT_BUFFER;
    idxexec_v1_workspace workspace_view;
    idxexec_v1_workspace_init(&workspace_view);
    workspace_view.data = workspace;
    workspace_view.bytes = requirement.bytes;
    workspace_view.memory = IDXEXEC_V1_MEMORY_DEVICE;
    idxexec_v1_prepared_activations * prepared_activations = nullptr;
    uint32_t status = idxexec_v1_prepare_activations(entry->plan, entry->weights,
            &activation_inputs, &workspace_view, reinterpret_cast<void *>(stream),
            &prepared_activations);
    if (status != IDXEXEC_V1_SUCCESS) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
            idxexec_operation_v2_cache_workspace_locked(
                    workspace, workspace_allocated_bytes, device);
        }
        return status;
    }
    if (after_activation_prepare && cudaEventRecord(after_activation_prepare, stream) != cudaSuccess) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        {
            std::lock_guard<std::mutex> lock(idxexec_operation_v2_pending_mutex);
            idxexec_operation_v2_cache_workspace_locked(
                    workspace, workspace_allocated_bytes, device);
        }
        return IDXEXEC_V1_INTERNAL_ERROR;
    }

    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    const uint64_t ids_extent[4] = {uint64_t(tokens), uint64_t(top_k), 0, 0};
    const uint64_t ids_strides[4] = {id_row_stride, sizeof(int32_t), 0, 0};
    idxexec_cuda_set_const_view(args.expert_ids, expert_ids, id_bytes,
            IDXEXEC_V1_SCALAR_I32, IDXEXEC_V1_MEMORY_DEVICE, 2,
            ids_extent, ids_strides);
    const uint64_t output_extent[4] = {uint64_t(tokens), uint64_t(top_k), uint64_t(nrows), 0};
    const uint64_t output_strides[4] = {stride_token_dst * sizeof(float),
            stride_slot_dst * sizeof(float), sizeof(float), 0};
    idxexec_cuda_set_mutable_view(args.output, output, output_bytes,
            IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_DEVICE, 3,
            output_extent, output_strides);
    args.stream = reinterpret_cast<void *>(stream);
    // The Runtime supplies device-resident Q8_1 and raw packed weights. Keep the
    // prepared handle, execution plan and workspace alive until the stream event.
    status = idxexec_v1_execute(entry->plan, entry->weights,
            prepared_activations, &args);
    if (status != IDXEXEC_V1_SUCCESS) {
        (void) cudaStreamSynchronize(stream);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        return status;
    }
    if (!idxexec_operation_v2_defer_until_complete(entry, prepared_activations,
            workspace, workspace_allocated_bytes,
            source_data, device, stream)) {
        return IDXEXEC_V1_INTERNAL_ERROR;
    }
    return status;
}
#endif

void ggml_cuda_idxexec_operation_forget_range(const void * allocation_base,
                                              size_t allocation_bytes) {
#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
    idxexec_operation_v2_erase_range(allocation_base, allocation_bytes);
    idxexec_operation_v2_release_idle_workspaces();
#else
    GGML_UNUSED(allocation_base);
    GGML_UNUSED(allocation_bytes);
#endif
}
