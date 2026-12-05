#include "ternary-operation.h"
#include "ggml-backend.h"

#include <idxexec/c_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

namespace {

constexpr uint64_t kStateMagic = UINT64_C(0x4944584554455232);
struct routed_plan_state {
    idxexec_v1_operation_desc operation{};
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;
    idxexec_v1_weight_inputs weight_inputs{};
    size_t activation_workspace_bytes = 0;
    size_t activation_workspace_offset = 0;
    size_t workspace_bytes = 0;
    size_t workspace_alignment = 1;
    std::mutex prepare_mutex;
    std::atomic<bool> weights_ready{false};
    bool weights_failed = false;

    ~routed_plan_state() {
        idxexec_v1_prepared_weights_destroy(weights);
        idxexec_v1_plan_destroy(plan);
    }
};

constexpr uint64_t kMmidWorkspaceMagic = UINT64_C(0x4944584d4d494432);
struct tensor_state;
struct mmid_workspace_cache {
    uint64_t magic = 0;
    bool activations_ready = false;
    idxexec_v1_prepared_activations * activations = nullptr;
    size_t activation_token_begin = SIZE_MAX;
    size_t activation_token_count = 0;
    const ggml_tensor * weights_tensor = nullptr;
    const ggml_tensor * activations_tensor = nullptr;
    const ggml_tensor * expert_ids_tensor = nullptr;
    int32_t expert_base = 0;
    bool expert_sharded = false;
    std::shared_ptr<tensor_state> state_owner;
    routed_plan_state * routed = nullptr;
};

struct route_key {
    uint32_t routes = 0;
    uint32_t channels = 0;
    uint32_t tokens = 0;
    int32_t expert_base = 0;
    bool expert_sharded = false;

    bool operator==(const route_key & other) const noexcept {
        return routes == other.routes && channels == other.channels &&
                tokens == other.tokens &&
                expert_base == other.expert_base && expert_sharded == other.expert_sharded;
    }
};

struct route_key_hash {
    size_t operator()(const route_key & key) const noexcept {
        size_t value = size_t(key.routes) * size_t(0x9e3779b1u) + key.channels;
        value ^= size_t(key.tokens) * size_t(0x27d4eb2du);
        value ^= size_t(uint32_t(key.expert_base)) * size_t(0x85ebca6bu);
        value ^= size_t(key.expert_sharded) * size_t(0xc2b2ae35u);
        return value;
    }
};

struct batch_plan_state {
    size_t input_rows = 0;
    idxexec_v1_operation_desc operation{};
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;
    idxexec_v1_weight_inputs weight_inputs{};
    size_t workspace_bytes = 0;
    size_t workspace_alignment = 1;
    std::mutex prepare_mutex;
    bool weights_ready = false;
    bool weights_failed = false;

    ~batch_plan_state() {
        idxexec_v1_prepared_weights_destroy(weights);
        idxexec_v1_plan_destroy(plan);
    }
};

struct tensor_state;
std::mutex g_states_mutex;
std::unordered_map<const ggml_tensor *, std::shared_ptr<tensor_state>> g_states;
std::atomic<uint64_t> g_state_generation{1};
std::once_flag g_meta_clone_callback_once;

bool mmid_bind_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_INDEXED_TERNARY_BIND_PROFILE");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

struct tensor_state {
    uint64_t magic = kStateMagic;
    ggml_tensor * tensor = nullptr;
    idxexec_v1_operation_desc operation{};
    idxexec_v1_plan * plan = nullptr;
    idxexec_v1_prepared_weights * weights = nullptr;
    idxexec_v1_weight_inputs weight_inputs{};
    bool weight_inputs_ready = false;
    bool weight_inputs_failed = false;
    size_t workspace_bytes = 0;
    size_t workspace_alignment = 1;
    std::mutex prepare_mutex;
    std::atomic<bool> weights_ready{false};
    bool weights_failed = false;
    std::mutex batch_mutex;
    std::unordered_map<size_t, std::shared_ptr<batch_plan_state>> batch_plans;
    std::mutex routes_mutex;
    std::unordered_map<route_key, std::unique_ptr<routed_plan_state>, route_key_hash> routes;

    ~tensor_state() {
        idxexec_v1_prepared_weights_destroy(weights);
        idxexec_v1_plan_destroy(plan);
    }
};

struct batch_activation_context {
    std::shared_ptr<batch_plan_state> batch;
    idxexec_v1_prepared_activations * activations = nullptr;
    size_t input_rows = 0;
    size_t output_rows = 0;
    std::atomic<size_t> calls_remaining{0};

    ~batch_activation_context() {
        idxexec_v1_prepared_activations_destroy(activations);
    }
};

bool physical_block_layout(const ggml_tensor * tensor,
                           uint32_t * block_items,
                           uint32_t * block_stride_bytes) {
    if (!tensor || !block_items || !block_stride_bytes || tensor->ne[0] <= 0 ||
        tensor->ne[1] <= 0 || tensor->ne[2] <= 0 || tensor->ne[3] != 1) {
        return false;
    }
    const int64_t items = ggml_blck_size(tensor->type);
    const size_t stride = ggml_type_size(tensor->type);
    if (tensor->type == GGML_TYPE_TQ1_0) {
        if (items != 256 || stride != 54 || tensor->ne[0] % 256 != 0 ||
            tensor->nb[0] != stride ||
            tensor->nb[1] < ggml_row_size(tensor->type, tensor->ne[0])) {
            return false;
        }
        *block_items = 256;
        *block_stride_bytes = 54;
        return true;
    }
    if (tensor->type == GGML_TYPE_STQ1_0) {
        // STQ1_0 is 64 four-weight selectors plus a separate sign bitplane
        // and one scale per 256 weights: 32 + 8 + 2 = 42 bytes.
        if (items != 256 || stride != 42 || tensor->ne[0] % 256 != 0 ||
            tensor->nb[0] != stride ||
            tensor->nb[1] < ggml_row_size(tensor->type, tensor->ne[0])) {
            return false;
        }
        *block_items = 256;
        *block_stride_bytes = 42;
        return true;
    }
    if (tensor->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
        tensor->type == GGML_TYPE_IDXEXEC_MASK32) {
        if (tensor->view_src != nullptr || items != 256 || stride != 66 ||
            tensor->ne[0] % 256 != 0 || ggml_nbytes(tensor) == 0) return false;
        *block_items = 256;
        *block_stride_bytes = 66;
        return true;
    }
    if (tensor->type == GGML_TYPE_I2_S) {
        // I2_S has a tensor-wide footer after the full packed payload. GGML
        // views do not carry an explicit footer offset/ownership contract, so
        // accepting one here could read an unrelated tail as the global scale.
        if (tensor->view_src != nullptr ||
            ggml_blck_size(tensor->type) != 128 || ggml_type_size(tensor->type) != 32 ||
            tensor->ne[0] % 128 != 0 || tensor->nb[0] != 32 ||
            tensor->nb[1] < ggml_row_size(tensor->type, tensor->ne[0])) {
            return false;
        }
        *block_items = 128;
        *block_stride_bytes = 32;
        return true;
    }
    if (tensor->type == GGML_TYPE_I2_V_4) {
        if (items != 4 || stride != 1 || tensor->ne[0] % 32 != 0 ||
            tensor->ne[3] != 1 || tensor->nb[0] != 1 ||
            tensor->nb[1] < ggml_row_size(tensor->type, tensor->ne[0])) {
            return false;
        }
        *block_items = 4;
        *block_stride_bytes = 1;
        return true;
    }
    if (items < 4 || items % 4 != 0 || tensor->ne[0] % items != 0 ||
        items > UINT32_MAX || stride > UINT32_MAX ||
        stride != sizeof(ggml_fp16_t) + size_t(items / 4) ||
        tensor->nb[0] != ggml_type_size(tensor->type) ||
        tensor->nb[1] < ggml_row_size(tensor->type, tensor->ne[0])) {
        return false;
    }
    *block_items = uint32_t(items);
    *block_stride_bytes = uint32_t(stride);
    return true;
}

ggml_type indexed_activation_type(const ggml_tensor * tensor) {
    if (tensor && (tensor->type == GGML_TYPE_I2_S || tensor->type == GGML_TYPE_I2_V_4)) {
        return GGML_TYPE_F32;
    }
    return tensor && (tensor->type == GGML_TYPE_STQ1_0 ||
                      tensor->type == GGML_TYPE_TQ1_0 ||
                      tensor->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                      tensor->type == GGML_TYPE_IDXEXEC_MASK32)
            ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
}

bool decode_code_map(const char * text, int8_t output[4]) {
    if (!text || std::strlen(text) != 4) return false;
    for (size_t code = 0; code < 4; ++code) {
        switch (text[code]) {
            case 'n':
            case '-': output[code] = -1; break;
            case '0': output[code] = 0; break;
            case 'p':
            case '+': output[code] = 1; break;
            default: return false;
        }
    }
    return true;
}

bool is_optimized_cpu_kernel(const char * kernel_id) {
    if (kernel_id == nullptr) return false;
    constexpr char x86_pair_v6[] = "x86.avx2.ternary-pair-v6";
    constexpr char arm_pair_v6[] = "arm64.neon.tbl1.ternary-pair-v6";
    constexpr char arm_struct32_qr128[] = "arm64.neon.tbl2.struct32-qr128";
    constexpr char x86_mask32[] = "x86.avx2.ternary-mask32-";
    constexpr char arm_mask32[] = "arm64.neon.tbl1.ternary-mask32-";
    constexpr char x86_struct32_qr128[] = "x86.avx2.ternary-pair-v6.struct32-qr128";
    return std::strncmp(kernel_id, x86_pair_v6, sizeof(x86_pair_v6) - 1) == 0 ||
            std::strncmp(kernel_id, arm_pair_v6, sizeof(arm_pair_v6) - 1) == 0 ||
            std::strncmp(kernel_id, arm_struct32_qr128,
                    sizeof(arm_struct32_qr128) - 1) == 0 ||
            std::strncmp(kernel_id, x86_mask32, sizeof(x86_mask32) - 1) == 0 ||
            std::strncmp(kernel_id, arm_mask32, sizeof(arm_mask32) - 1) == 0 ||
            std::strncmp(kernel_id, x86_struct32_qr128,
                    sizeof(x86_struct32_qr128) - 1) == 0;
}

void set_const_view(idxexec_v1_const_tensor_view & view, const void * data,
        uint64_t bytes, uint32_t type, uint32_t memory, uint32_t rank,
        const uint64_t extent[4], const uint64_t strides[4]) {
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

void set_mutable_view(idxexec_v1_mutable_tensor_view & view, void * data,
        uint64_t bytes, uint32_t type, uint32_t memory, uint32_t rank,
        const uint64_t extent[4], const uint64_t strides[4]) {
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

const char * plan_kernel_id(const idxexec_v1_plan * plan) {
    idxexec_v1_plan_info info{};
    info.struct_size = sizeof(info);
    return idxexec_v1_plan_get_info(plan, &info) == IDXEXEC_V1_SUCCESS
            ? info.kernel_id : nullptr;
}

uint32_t compile_cpu(const idxexec_v1_operation_desc & operation,
                     idxexec_v1_plan ** plan, bool allow_struct32) {
    idxexec_v1_target target;
    idxexec_v1_target_init(&target);
    target.backend = IDXEXEC_V1_BACKEND_CPU;
    idxexec_v1_optimization_policy policy;
    idxexec_v1_optimization_policy_init(&policy);
    policy.goal = IDXEXEC_V1_GOAL_BALANCED;
    policy.allow_repacking = operation.weight_encoding !=
                    IDXEXEC_V1_ENCODING_TERNARY_MASK32_TILE_V1 &&
            operation.weight_encoding != IDXEXEC_V1_ENCODING_STRUCT32_QR128_TILE_V1;
    policy.allow_struct32_specialization = allow_struct32 ? 1u : 0u;
    return idxexec_v1_compile(&operation, &target, &policy, plan);
}

bool query_workspace(const idxexec_v1_plan * plan, uint64_t rows,
                     idxexec_v1_workspace_requirement * requirement) {
    idxexec_v1_workspace_requirement_init(requirement);
    return idxexec_v1_plan_query_workspace(plan, rows, requirement) == IDXEXEC_V1_SUCCESS;
}

std::shared_ptr<tensor_state> get_state(const ggml_tensor * tensor) {
    if (!tensor) return {};
    struct thread_state_cache {
        const ggml_tensor * tensor = nullptr;
        uint64_t generation = 0;
        std::weak_ptr<tensor_state> state;
    };
    constexpr size_t cache_capacity = 1024;
    thread_local std::array<thread_state_cache, cache_capacity> cache{};
    const uint64_t generation = g_state_generation.load(std::memory_order_acquire);
    uintptr_t hash = reinterpret_cast<uintptr_t>(tensor) >> 4;
    hash ^= hash >> 17;
    hash *= uintptr_t(0xed5ad4bbu);
    auto & slot = cache[size_t(hash) & (cache_capacity - 1)];
    if (slot.tensor == tensor && slot.generation == generation) {
        if (auto state = slot.state.lock()) return state;
    }
    std::lock_guard<std::mutex> lock(g_states_mutex);
    const auto found = g_states.find(tensor);
    slot.tensor = tensor;
    slot.generation = g_state_generation.load(std::memory_order_relaxed);
    slot.state = found == g_states.end() ? std::weak_ptr<tensor_state>{} : found->second;
    return found == g_states.end() ? std::shared_ptr<tensor_state>{} : found->second;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t * result) {
    if (!result || (b != 0 && a > UINT64_MAX / b)) return false;
    *result = a * b;
    return true;
}

bool make_output_tiled_weight_inputs(tensor_state & state) {
    const ggml_tensor * tensor = state.tensor;
    if (!tensor || (tensor->type != GGML_TYPE_IDXEXEC_STRUCT32 &&
                    tensor->type != GGML_TYPE_IDXEXEC_MASK32)) return false;

    const uint64_t experts = uint64_t(tensor->ne[2]);
    const uint64_t tiles = uint64_t(tensor->ne[1] / 32 + (tensor->ne[1] % 32 != 0));
    const uint64_t quartets = uint64_t(tensor->ne[0] / 4);
    const uint64_t groups = uint64_t(tensor->ne[0] / 256);
    uint64_t code_tile_bytes, scale_tile_bytes, tile_count, codes_bytes, scales_bytes;
    if (!checked_mul_u64(quartets, 32, &code_tile_bytes) ||
        !checked_mul_u64(groups, 64, &scale_tile_bytes) ||
        !checked_mul_u64(experts, tiles, &tile_count) ||
        !checked_mul_u64(tile_count, code_tile_bytes, &codes_bytes) ||
        !checked_mul_u64(tile_count, scale_tile_bytes, &scales_bytes) ||
        codes_bytes > SIZE_MAX || scales_bytes > SIZE_MAX ||
        codes_bytes > ggml_nbytes(tensor) ||
        scales_bytes != ggml_nbytes(tensor) - size_t(codes_bytes)) return false;

    const uint64_t code_extent[4] = {experts, tiles, quartets, 32};
    const uint64_t code_strides[4] = {tiles * code_tile_bytes, code_tile_bytes, 32, 1};
    const uint64_t scale_extent[4] = {experts, tiles, groups, 32};
    const uint64_t scale_strides[4] = {tiles * scale_tile_bytes, scale_tile_bytes, 64, 2};
    const auto * data = static_cast<const uint8_t *>(tensor->data);
    idxexec_v1_weight_inputs_init(&state.weight_inputs);
    set_const_view(state.weight_inputs.codes, data, codes_bytes, IDXEXEC_V1_SCALAR_U8,
            IDXEXEC_V1_MEMORY_HOST, 4, code_extent, code_strides);
    set_const_view(state.weight_inputs.scales, data + size_t(codes_bytes), scales_bytes,
            IDXEXEC_V1_SCALAR_F16, IDXEXEC_V1_MEMORY_HOST, 4, scale_extent, scale_strides);
    state.weight_inputs.codes_layout = tensor->type == GGML_TYPE_IDXEXEC_STRUCT32
            ? IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_STQ1_GROUP_ORDER
            : IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE32_KQUARTET;
    state.weight_inputs.scales_layout = IDXEXEC_V1_SCALE_LAYOUT_EXPERT_TILE32_GROUP_LANE;
    return true;
}

bool make_weight_inputs(tensor_state & state) {
    ggml_tensor * tensor = state.tensor;
    if (!tensor || !tensor->data || !tensor->buffer ||
        !ggml_backend_buffer_is_host(tensor->buffer)) return false;
    const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
    idxexec_v1_weight_inputs_init(&state.weight_inputs);
    auto & codes = state.weight_inputs.codes;
    if (tensor->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
        tensor->type == GGML_TYPE_IDXEXEC_MASK32) {
        return make_output_tiled_weight_inputs(state);
    }
    if (tensor->type == GGML_TYPE_I2_V_4) {
        const uint64_t extent[4] = {uint64_t(tensor->ne[2]),
                uint64_t(tensor->ne[0] / 16), uint64_t(tensor->ne[1]), 4};
        const uint64_t strides[4] = {uint64_t(tensor->nb[2]),
                uint64_t(tensor->ne[1]) * 4, 4, 1};
        set_const_view(codes, tensor->data, ggml_nbytes(tensor), IDXEXEC_V1_SCALAR_U8,
                IDXEXEC_V1_MEMORY_HOST, 4, extent, strides);
        state.weight_inputs.codes_layout = IDXEXEC_V1_WEIGHT_LAYOUT_OUTPUT_TILE4_KQUARTET;
        return true;
    }
    const uint64_t extent[4] = {uint64_t(tensor->ne[2]),
            uint64_t(tensor->ne[1]), row_bytes, 0};
    const uint64_t strides[4] = {uint64_t(tensor->nb[2]),
            uint64_t(tensor->nb[1]), 1, 0};
    set_const_view(codes, tensor->data, ggml_nbytes(tensor), IDXEXEC_V1_SCALAR_U8,
            IDXEXEC_V1_MEMORY_HOST, 3, extent, strides);
    state.weight_inputs.codes_layout = tensor->type == GGML_TYPE_I2_S
            ? IDXEXEC_V1_WEIGHT_LAYOUT_ROW_MAJOR_PACKED
            : IDXEXEC_V1_WEIGHT_LAYOUT_ROW_MAJOR_TERNARY_BLOCKS;
    return true;
}

bool prepare_weights(tensor_state & state) {
    if (state.weights_ready.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lock(state.prepare_mutex);
    if (state.weights_ready.load(std::memory_order_relaxed)) return true;
    if (state.weights_failed || state.weight_inputs_failed) {
        state.weights_failed = true;
        return false;
    }
    if (!state.weight_inputs_ready) {
        if (!make_weight_inputs(state)) {
            state.weight_inputs_failed = true;
            state.weights_failed = true;
            return false;
        }
        state.weight_inputs_ready = true;
    }
    const uint32_t status = idxexec_v1_prepare_weights(
            state.plan, &state.weight_inputs, nullptr, &state.weights);
    if (status != IDXEXEC_V1_SUCCESS) {
        std::fprintf(stderr, "[indexed-exec] ternary weight preparation failed: status=%u\n",
                unsigned(status));
        state.weights_failed = true;
        return false;
    }
    state.weights_ready.store(true, std::memory_order_release);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr,
                "[indexed-exec] ternary OperationDesc backend=cpu kernel=%s block_items=%u\n",
                plan_kernel_id(state.plan) ? plan_kernel_id(state.plan) : "unknown",
                state.operation.weight_block_items);
    }
    return true;
}

bool ensure_weight_inputs(tensor_state & state) {
    std::lock_guard<std::mutex> lock(state.prepare_mutex);
    if (state.weight_inputs_ready) return true;
    if (state.weight_inputs_failed || !make_weight_inputs(state)) {
        state.weight_inputs_failed = true;
        return false;
    }
    state.weight_inputs_ready = true;
    return true;
}

bool prefill_batch_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CPU_INDEXED_TERNARY_PREFILL_BATCH");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

std::shared_ptr<batch_plan_state> get_batch_plan(tensor_state & state,
                                                  size_t input_rows) {
    if (input_rows == 0 || input_rows > UINT64_MAX ||
        state.operation.routing_kind != IDXEXEC_V1_ROUTING_DENSE) return {};
    std::lock_guard<std::mutex> lock(state.batch_mutex);
    const auto found = state.batch_plans.find(input_rows);
    if (found != state.batch_plans.end()) return found->second;
    std::shared_ptr<batch_plan_state> candidate;
    try {
        candidate = std::make_shared<batch_plan_state>();
    } catch (const std::bad_alloc &) {
        return {};
    }
    candidate->input_rows = input_rows;
    candidate->operation = state.operation;
    candidate->operation.shape.m = uint64_t(input_rows);
    if (compile_cpu(candidate->operation, &candidate->plan,
            candidate->operation.weight_domain == IDXEXEC_V1_WEIGHT_STRUCT32) != IDXEXEC_V1_SUCCESS ||
        !is_optimized_cpu_kernel(plan_kernel_id(candidate->plan))) {
        return {};
    }
    idxexec_v1_workspace_requirement requirement{};
    if (!query_workspace(candidate->plan, input_rows, &requirement) ||
        requirement.bytes > std::numeric_limits<size_t>::max() ||
        (requirement.bytes != 0 && requirement.alignment == 0)) {
        return {};
    }
    candidate->workspace_bytes = size_t(requirement.bytes);
    candidate->workspace_alignment = size_t(requirement.alignment);
    candidate->weight_inputs = state.weight_inputs;
    try {
        state.batch_plans.emplace(input_rows, candidate);
    } catch (const std::bad_alloc &) {
        return {};
    }
    return candidate;
}

bool prepare_batch_weights(batch_plan_state & batch) {
    std::lock_guard<std::mutex> lock(batch.prepare_mutex);
    if (batch.weights_ready) return true;
    if (batch.weights_failed) return false;
    const uint32_t status = idxexec_v1_prepare_weights(
            batch.plan, &batch.weight_inputs, nullptr, &batch.weights);
    if (status != IDXEXEC_V1_SUCCESS) {
        std::fprintf(stderr,
                "[indexed-exec] ternary batch weight preparation failed: status=%u\n",
                unsigned(status));
        batch.weights_failed = true;
        return false;
    }
    batch.weights_ready = true;
    return true;
}

bool mmid_layout_supported(const ggml_tensor * weights, const ggml_tensor * activations,
                           const ggml_tensor * expert_ids) {
    uint32_t block_items = 0;
    uint32_t block_stride_bytes = 0;
    if (!weights || weights->type == GGML_TYPE_I2_S ||
        !physical_block_layout(weights, &block_items, &block_stride_bytes) ||
        weights->ne[2] <= 1 || weights->ne[3] != 1 ||
        weights->ne[0] % ggml_blck_size(indexed_activation_type(weights)) != 0 ||
        !activations || !activations->buffer || !ggml_backend_buffer_is_host(activations->buffer) ||
        (activations->type != GGML_TYPE_F32 &&
         activations->type != indexed_activation_type(weights)) ||
        activations->ne[0] != weights->ne[0] || activations->ne[1] <= 0 ||
        activations->ne[2] <= 0 || activations->ne[3] != 1 ||
        !expert_ids || expert_ids->type != GGML_TYPE_I32 || expert_ids->ne[0] <= 0 ||
        expert_ids->ne[1] != activations->ne[2] || expert_ids->ne[2] != 1 ||
        expert_ids->ne[3] != 1 || !expert_ids->buffer ||
        !ggml_backend_buffer_is_host(expert_ids->buffer) ||
        weights->ne[1] <= 0 || activations->ne[1] > UINT32_MAX ||
        expert_ids->ne[0] > UINT32_MAX || weights->ne[2] > INT32_MAX) {
        return false;
    }
    return true;
}

routed_plan_state * get_routed_plan(tensor_state & state, uint32_t routes,
                                    uint32_t channels, uint32_t tokens,
                                    int32_t expert_base, bool expert_sharded) {
    if (routes == 0 || channels == 0 || tokens == 0 || state.tensor->ne[2] <= 1 ||
        state.tensor->ne[2] > INT32_MAX || expert_base < 0 ||
        int64_t(expert_base) + state.tensor->ne[2] > int64_t(INT32_MAX) + 1) {
        return nullptr;
    }
    if (uint64_t(routes) > UINT64_MAX / uint64_t(tokens)) return nullptr;
    const route_key key{routes, channels, tokens, expert_base, expert_sharded};
    struct thread_route_cache {
        const tensor_state * state = nullptr;
        uint64_t generation = 0;
        route_key key{};
        routed_plan_state * plan = nullptr;
    };
    constexpr size_t cache_capacity = 256;
    thread_local std::array<thread_route_cache, cache_capacity> cache{};
    const uint64_t generation = g_state_generation.load(std::memory_order_acquire);
    uintptr_t cache_hash = reinterpret_cast<uintptr_t>(&state) >> 4;
    cache_hash ^= route_key_hash{}(key);
    cache_hash ^= cache_hash >> 16;
    auto & slot = cache[size_t(cache_hash) & (cache_capacity - 1)];
    if (slot.state == &state && slot.generation == generation && slot.plan &&
        slot.key == key) {
        return slot.plan;
    }
    std::lock_guard<std::mutex> lock(state.routes_mutex);
    const auto found = state.routes.find(key);
    if (found != state.routes.end()) {
        slot = {&state, g_state_generation.load(std::memory_order_relaxed), key,
                found->second.get()};
        return found->second.get();
    }

    std::unique_ptr<routed_plan_state> routed;
    try {
        routed = std::make_unique<routed_plan_state>();
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
    routed->operation = state.operation;
    routed->operation.shape.m = uint64_t(routes) * uint64_t(tokens);
    routed->operation.routing_kind = IDXEXEC_V1_ROUTING_TOPK_PER_TOKEN;
    routed->operation.global_expert_count = expert_sharded
            ? 0u : uint32_t(state.tensor->ne[2]);
    routed->operation.routes_per_token = routes;
    routed->operation.activation_mapping = IDXEXEC_V1_ACTIVATION_MAP_CYCLIC_CHANNELS;
    routed->operation.activation_channels_per_token = channels;

    if (!make_weight_inputs(state)) return nullptr;
    routed->weight_inputs = state.weight_inputs;
    if (expert_sharded) {
        routed->weight_inputs.expert_placement = IDXEXEC_V1_EXPERT_PLACEMENT_CONTIGUOUS_RANGE;
        routed->weight_inputs.global_expert_base = uint32_t(expert_base);
    }

    const uint32_t compile_status = compile_cpu(routed->operation, &routed->plan,
            routed->operation.weight_domain == IDXEXEC_V1_WEIGHT_STRUCT32);
    if (compile_status != IDXEXEC_V1_SUCCESS) {
        std::fprintf(stderr,
                "[indexed-exec] ternary routed operation compile failed: status=%u routes=%u channels=%u\n",
                unsigned(compile_status), routes, channels);
        return nullptr;
    }
    idxexec_v1_workspace_requirement requirement{};
    if (uint64_t(channels) > UINT64_MAX / uint64_t(tokens) ||
        !query_workspace(routed->plan, uint64_t(channels) * uint64_t(tokens), &requirement) ||
        requirement.bytes > std::numeric_limits<size_t>::max() ||
        (requirement.bytes != 0 && requirement.alignment == 0)) return nullptr;
    routed->activation_workspace_bytes = size_t(requirement.bytes);
    const size_t activation_alignment = std::max(size_t(1), size_t(requirement.alignment));
    const size_t cache_alignment = alignof(mmid_workspace_cache);
    routed->workspace_alignment = std::max(activation_alignment, cache_alignment);
    const size_t cache_bytes = sizeof(mmid_workspace_cache);
    const size_t cache_remainder = cache_bytes % activation_alignment;
    const size_t cache_padding = cache_remainder == 0 ? 0 :
            activation_alignment - cache_remainder;
    if (cache_bytes > std::numeric_limits<size_t>::max() - cache_padding) return nullptr;
    routed->activation_workspace_offset = cache_bytes + cache_padding;
    if (routed->activation_workspace_offset >
            std::numeric_limits<size_t>::max() - routed->activation_workspace_bytes) {
        return nullptr;
    }
    routed->workspace_bytes = routed->activation_workspace_offset +
            routed->activation_workspace_bytes;
    routed_plan_state * result = routed.get();
    try {
        state.routes.emplace(key, std::move(routed));
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
    slot = {&state, g_state_generation.load(std::memory_order_relaxed), key, result};
    return result;
}

bool prepare_routed_weights(routed_plan_state & routed) {
    if (routed.weights_ready.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lock(routed.prepare_mutex);
    if (routed.weights_ready.load(std::memory_order_relaxed)) return true;
    if (routed.weights_failed) return false;
    const uint32_t status = idxexec_v1_prepare_weights(
            routed.plan, &routed.weight_inputs, nullptr, &routed.weights);
    if (status != IDXEXEC_V1_SUCCESS) {
        std::fprintf(stderr,
                "[indexed-exec] ternary routed weight preparation failed: status=%u\n",
                unsigned(status));
        routed.weights_failed = true;
        return false;
    }
    routed.weights_ready.store(true, std::memory_order_release);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr,
                "[indexed-exec] ternary OperationDesc backend=cpu routing=topk kernel=%s\n",
                plan_kernel_id(routed.plan) ? plan_kernel_id(routed.plan) : "unknown");
    }
    return true;
}

} // namespace

namespace {

constexpr size_t kMmidWorkspaceLimitPerWorker = 16u * 1024u * 1024u;

struct mmid_batch_plans {
    uint32_t token_limit = 0;
    routed_plan_state * full = nullptr;
    routed_plan_state * tail = nullptr;
};

mmid_batch_plans resolve_mmid_batch_plans(
        tensor_state & state, const ggml_tensor * weights,
        const ggml_tensor * activations, const ggml_tensor * expert_ids,
        int32_t expert_base, bool expert_sharded) {
    mmid_batch_plans result{};
    if (!weights || !activations || !expert_ids || expert_ids->ne[0] <= 0 ||
        expert_ids->ne[1] <= 0 || expert_ids->ne[0] > UINT32_MAX ||
        expert_ids->ne[1] > UINT32_MAX || activations->ne[1] <= 0 ||
        activations->ne[1] > UINT32_MAX) {
        return result;
    }

    const uint32_t routes = uint32_t(expert_ids->ne[0]);
    const uint32_t total_tokens = uint32_t(expert_ids->ne[1]);
    uint32_t candidate = total_tokens;
    while (candidate != 0) {
        auto * plan = get_routed_plan(state, routes, uint32_t(activations->ne[1]),
                candidate, expert_base, expert_sharded);
        if (plan && plan->workspace_bytes <= kMmidWorkspaceLimitPerWorker) {
            result.token_limit = candidate;
            result.full = plan;
            break;
        }
        if (candidate == 1) break;
        candidate = candidate / 2 + candidate % 2;
    }
    if (!result.full) return {};

    const uint32_t tail_tokens = total_tokens % result.token_limit;
    if (tail_tokens != 0) {
        result.tail = get_routed_plan(state, routes, uint32_t(activations->ne[1]),
                tail_tokens, expert_base, expert_sharded);
        if (!result.tail || result.tail->workspace_bytes >
                kMmidWorkspaceLimitPerWorker) {
            return {};
        }
    }
    return result;
}

struct mmid_plan_resolution {
    std::shared_ptr<tensor_state> state;
    mmid_batch_plans plans;
};

mmid_plan_resolution resolve_mmid_request(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, int32_t expert_base,
        bool expert_sharded) {
    mmid_plan_resolution result{};
    if (!weights || !mmid_layout_supported(weights, activations, expert_ids) ||
        expert_base < 0 || (expert_sharded &&
        int64_t(expert_base) + weights->ne[2] > int64_t(INT32_MAX) + 1)) {
        return result;
    }
    result.state = get_state(weights);
    if (!result.state) return result;
    result.plans = resolve_mmid_batch_plans(*result.state, weights, activations,
            expert_ids, expert_base, expert_sharded);
    if (!result.plans.full) result.state.reset();
    return result;
}

} // namespace

extern "C" int ggml_indexed_ternary_attach_tensor(ggml_tensor * tensor,
                                                    const char * code_map) {
    uint32_t block_items = 0;
    uint32_t block_stride_bytes = 0;
    if (!physical_block_layout(tensor, &block_items, &block_stride_bytes)) return 0;
    const ggml_type q8_type = indexed_activation_type(tensor);
    if (tensor->ne[0] % ggml_blck_size(q8_type) != 0) return -1;

    std::shared_ptr<tensor_state> state;
    try {
        state = std::make_shared<tensor_state>();
    } catch (const std::bad_alloc &) {
        return -1;
    }
    state->tensor = tensor;
    auto & op = state->operation;
    idxexec_v1_operation_desc_init(&op);
    op.operation = IDXEXEC_V1_OPERATION_MATMUL;
    op.shape = {1, uint64_t(tensor->ne[1]), uint64_t(tensor->ne[0])};
    if (tensor->type == GGML_TYPE_IDXEXEC_MASK32) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
        op.weight_encoding = IDXEXEC_V1_ENCODING_TERNARY_MASK32_TILE_V1;
        op.weight_block_items = 0;
        op.weight_block_stride_bytes = 0;
    } else if (tensor->type == GGML_TYPE_IDXEXEC_STRUCT32) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_STRUCT32;
        op.weight_encoding = IDXEXEC_V1_ENCODING_STRUCT32_QR128_TILE_V1;
        op.weight_block_items = 256;
        op.weight_block_stride_bytes = 66;
    } else if (tensor->type == GGML_TYPE_I2_S) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
        op.weight_encoding = IDXEXEC_V1_ENCODING_I2_S_V1;
        op.weight_block_items = 128;
        op.weight_block_stride_bytes = 32;
        op.activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_F32_TOKEN_Q8;
        op.activation_code_type = IDXEXEC_V1_SCALAR_F32;
        op.activation_quantization = {IDXEXEC_V1_QUANT_SYMMETRIC_Q8_TOKEN_V1,
                1, uint32_t(tensor->ne[0]), 8, IDXEXEC_V1_ROUNDING_RNE};
        op.activation_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, uint32_t(tensor->ne[0])};
        op.weight_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, uint32_t(tensor->ne[0])};
        op.integer_dot_items = 32;
    } else if (tensor->type == GGML_TYPE_I2_V_4) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
        op.weight_encoding = IDXEXEC_V1_ENCODING_I2_V4_BASE3;
        op.weight_block_items = 4;
        op.weight_block_stride_bytes = 1;
        op.activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_F32_TOKEN_Q8;
        op.activation_code_type = IDXEXEC_V1_SCALAR_F32;
        op.activation_quantization = {IDXEXEC_V1_QUANT_SYMMETRIC_Q8_TOKEN_V1,
                1, uint32_t(tensor->ne[0]), 8, IDXEXEC_V1_ROUNDING_RNE};
        op.activation_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, uint32_t(tensor->ne[0])};
        op.weight_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, uint32_t(tensor->ne[0])};
        op.integer_dot_items = 32;
    } else if (tensor->type == GGML_TYPE_STQ1_0) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_STRUCT32;
        op.weight_encoding = IDXEXEC_V1_ENCODING_STQ1_0_SPLIT_CODE_V1;
        op.weight_block_items = 256;
        op.weight_block_stride_bytes = 42;
        op.weight_scale_offset_bytes = 40;
        op.weight_code_offset_bytes = 0;
    } else if (tensor->type == GGML_TYPE_TQ1_0) {
        if (code_map != nullptr && code_map[0] != '\0') return -1;
        op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
        op.weight_encoding = IDXEXEC_V1_ENCODING_TQ1_0_BASE3_V1;
        op.weight_block_items = 256;
        op.weight_block_stride_bytes = 54;
        op.weight_scale_offset_bytes = 52;
        op.weight_code_offset_bytes = 0;
    } else {
        op.weight_domain = IDXEXEC_V1_WEIGHT_TERNARY;
        op.weight_encoding = IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS;
        if (!decode_code_map(code_map, op.code_to_trit)) return -1;
        op.weight_block_items = block_items;
        op.weight_block_stride_bytes = block_stride_bytes;
        op.weight_scale_offset_bytes = 0;
        op.weight_code_offset_bytes = sizeof(ggml_fp16_t);
    }
    if (tensor->type != GGML_TYPE_I2_S && tensor->type != GGML_TYPE_I2_V_4) {
        op.activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
        op.activation_encoding = IDXEXEC_V1_ACTIVATION_BLOCKED_I8_EMBEDDED_SCALE;
        op.activation_code_type = IDXEXEC_V1_SCALAR_U8;
        const uint32_t q8_items = uint32_t(ggml_blck_size(q8_type));
        const uint32_t q8_stride = uint32_t(ggml_type_size(q8_type));
        if (q8_type == GGML_TYPE_Q8_K) {
            op.activation_scale = {IDXEXEC_V1_SCALAR_F32,
                    IDXEXEC_V1_SCALE_REDUCTION_K, q8_items};
            op.activation_block_stride_bytes = q8_stride;
            op.activation_code_offset_bytes = 4;
            op.activation_code_stride_bytes = 1;
            op.activation_scale_offset_bytes = 0;
        } else {
            op.activation_scale = {IDXEXEC_V1_SCALAR_F16,
                    IDXEXEC_V1_SCALE_REDUCTION_K, q8_items};
            op.activation_block_stride_bytes = q8_stride;
            op.activation_code_offset_bytes = sizeof(ggml_fp16_t);
            op.activation_code_stride_bytes = 1;
            op.activation_scale_offset_bytes = 0;
        }
        op.weight_scale = {IDXEXEC_V1_SCALAR_F16,
                IDXEXEC_V1_SCALE_REDUCTION_K, op.weight_block_items};
        if (tensor->type == GGML_TYPE_IDXEXEC_MASK32) {
            op.weight_scale.block_items = 256;
        }
        op.integer_dot_items = q8_items;
    }
    op.require_exact_integer_dot = 1;
    op.require_fp32_fma_order = 1;
    op.allow_reassociation = 0;
    op.routing_kind = IDXEXEC_V1_ROUTING_DENSE;

    if (tensor->ne[2] == 1) {
        const uint32_t compile_status = compile_cpu(op, &state->plan,
                op.weight_domain == IDXEXEC_V1_WEIGHT_STRUCT32);
        if (compile_status != IDXEXEC_V1_SUCCESS) {
            std::fprintf(stderr, "[indexed-exec] ternary operation compile failed: status=%u\n",
                    unsigned(compile_status));
            return -1;
        }
        if (!is_optimized_cpu_kernel(plan_kernel_id(state->plan))) {
            std::fprintf(stderr,
                    "[indexed-exec] ternary CPU requires a supported optimized leaf; selected=%s\n",
                    plan_kernel_id(state->plan) ? plan_kernel_id(state->plan) : "unknown");
            return -1;
        }
        if (tensor->type == GGML_TYPE_STQ1_0) {
            static std::atomic_flag stq1_leaf_reported = ATOMIC_FLAG_INIT;
            if (!stq1_leaf_reported.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[indexed-exec] STQ1_0 CPU leaf selected: %s\n",
                        plan_kernel_id(state->plan));
            }
        }
        if (tensor->type == GGML_TYPE_TQ1_0) {
            static std::atomic_flag tq1_leaf_reported = ATOMIC_FLAG_INIT;
            if (!tq1_leaf_reported.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[indexed-exec] TQ1_0 CPU leaf selected: %s\n",
                        plan_kernel_id(state->plan));
            }
        }
        if (tensor->type == GGML_TYPE_I2_S) {
            static std::atomic_flag i2s_leaf_reported = ATOMIC_FLAG_INIT;
            if (!i2s_leaf_reported.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[indexed-exec] I2_S CPU leaf selected: %s\n",
                        plan_kernel_id(state->plan));
            }
        }
        if (tensor->type == GGML_TYPE_I2_V_4) {
            static std::atomic_flag i2v4_leaf_reported = ATOMIC_FLAG_INIT;
            if (!i2v4_leaf_reported.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr, "[indexed-exec] I2_V_4 CPU leaf selected: %s\n",
                        plan_kernel_id(state->plan));
            }
        }
        idxexec_v1_workspace_requirement requirement{};
        if (!query_workspace(state->plan, 1, &requirement) ||
            requirement.bytes > std::numeric_limits<size_t>::max() ||
            (requirement.bytes != 0 && requirement.alignment == 0)) return -1;
        state->workspace_bytes = size_t(requirement.bytes);
        state->workspace_alignment = size_t(requirement.alignment);
    }
    try {
        std::lock_guard<std::mutex> lock(g_states_mutex);
        const auto found = g_states.find(tensor);
        if (found != g_states.end()) {
            const auto & old_storage = found->second->operation;
            const auto & new_storage = state->operation;
            if (old_storage.weight_encoding != new_storage.weight_encoding) return -1;
            if (new_storage.weight_encoding == IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS &&
                std::memcmp(old_storage.code_to_trit, new_storage.code_to_trit, 4) != 0) return -1;
            return 1;
        }
        g_states.emplace(tensor, state);
        g_state_generation.fetch_add(1, std::memory_order_release);
    } catch (const std::bad_alloc &) {
        return -1;
    }
    std::call_once(g_meta_clone_callback_once, [] {
        ggml_backend_meta_set_tensor_state_callbacks(
                [](const ggml_tensor * source, ggml_tensor * destination,
                        ggml_backend_buffer_type_t destination_buft, void *) {
                    return ggml_indexed_ternary_clone_tensor_contract(
                            source, destination, destination_buft);
                },
                [](ggml_tensor * tensor, void *) {
                    ggml_indexed_ternary_release_tensor(tensor);
                }, nullptr);
    });
    return 1;
}

extern "C" int ggml_indexed_ternary_clone_tensor_contract(
        const ggml_tensor * source, ggml_tensor * destination,
        ggml_backend_buffer_type_t destination_buft) {
    const auto state = get_state(source);
    if (!state) return 0;
    if (!destination || destination_buft == nullptr) return -2;
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_TERNARY_MASK32_TILE_V1 ||
        state->operation.weight_encoding == IDXEXEC_V1_ENCODING_STRUCT32_QR128_TILE_V1) {
        ggml_backend_dev_t device = ggml_backend_buft_get_device(destination_buft);
        const bool host_buffer = ggml_backend_buft_is_host(destination_buft);
        const bool cpu_backend = device != nullptr
                ? ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU
                : host_buffer;
        if (!cpu_backend || !host_buffer || destination->type != source->type ||
            destination->view_src != nullptr ||
            destination->ne[0] != source->ne[0] || destination->ne[1] != source->ne[1] ||
            destination->ne[2] != source->ne[2] || destination->ne[3] != source->ne[3] ||
            ggml_nbytes(destination) != ggml_nbytes(source)) return -5;
        return ggml_indexed_ternary_attach_tensor(destination, nullptr) == 1 ? 1 : -5;
    }
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_STQ1_0_SPLIT_CODE_V1) {
        if (destination->type != GGML_TYPE_STQ1_0) return -5;
        return ggml_indexed_ternary_attach_tensor(destination, nullptr) == 1 ? 1 : -5;
    }
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_TQ1_0_BASE3_V1) {
        if (destination->type != GGML_TYPE_TQ1_0 ||
            destination->ne[0] != source->ne[0]) return -5;
        return ggml_indexed_ternary_attach_tensor(destination, nullptr) == 1 ? 1 : -5;
    }
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_I2_S_V1) {
        // I2_S has a tensor-wide scale footer. Meta's current physical shards
        // do not carry an explicit footer-preserving slice descriptor.
        return -5;
    }
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_I2_V4_BASE3) {
        return -5;
    }
    ggml_backend_dev_t device = ggml_backend_buft_get_device(destination_buft);
    const bool host_buffer = ggml_backend_buft_is_host(destination_buft);
    const enum ggml_backend_dev_type device_type = device != nullptr
            ? ggml_backend_dev_type(device) : GGML_BACKEND_DEVICE_TYPE_ACCEL;
    const char * device_name = device != nullptr ? ggml_backend_dev_name(device) : "unknown";
    const bool cpu_backend = device_type == GGML_BACKEND_DEVICE_TYPE_CPU ||
            (device == nullptr && host_buffer);
    const bool cuda_backend = device_type == GGML_BACKEND_DEVICE_TYPE_GPU &&
            device_name != nullptr && std::strncmp(device_name, "CUDA", 4) == 0;
    if (!cpu_backend && !cuda_backend) {
        return -3;
    }
    char code_map[5]{};
    for (size_t code = 0; code < 4; ++code) {
        switch (state->operation.code_to_trit[code]) {
            case -1: code_map[code] = 'n'; break;
            case 0:  code_map[code] = '0'; break;
            case 1:  code_map[code] = 'p'; break;
            default: return -4;
        }
    }
    const int status = ggml_indexed_ternary_attach_tensor(destination, code_map);
    // The source is known to carry a ternary contract, so an ineligible
    // physical slice must not be mistaken for an unregistered tensor. Meta
    // interprets zero as "no state to copy" and would otherwise fall back to
    // the tensor's legacy GGML type semantics.
    return status == 1 ? 1 : -5;
}

extern "C" bool ggml_indexed_ternary_tensor_enabled(const ggml_tensor * tensor) {
    return get_state(tensor) != nullptr;
}

extern "C" bool ggml_indexed_ternary_get_format(const ggml_tensor * tensor,
                                                   int8_t code_map[4],
                                                   uint32_t * block_items,
                                                   uint32_t * block_stride_bytes,
                                                   uint32_t * scale_offset_bytes,
                                                   uint32_t * code_offset_bytes) {
    auto state = get_state(tensor);
    if (!state || !code_map || !block_items || !block_stride_bytes ||
        !scale_offset_bytes || !code_offset_bytes) return false;
    if (state->operation.weight_encoding != IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS) return false;
    std::memcpy(code_map, state->operation.code_to_trit, 4);
    *block_items = state->operation.weight_block_items;
    *block_stride_bytes = state->operation.weight_block_stride_bytes;
    *scale_offset_bytes = state->operation.weight_scale_offset_bytes;
    *code_offset_bytes = state->operation.weight_code_offset_bytes;
    return true;
}

extern "C" bool ggml_indexed_ternary_decode_row(const ggml_tensor * tensor,
                                                   const void * source_row,
                                                   size_t source_bytes,
                                                   float * output,
                                                   size_t output_items) {
    auto state = get_state(tensor);
    if (!state || !source_row || !output || output_items < size_t(tensor->ne[0])) return false;
    if (state->operation.weight_encoding == IDXEXEC_V1_ENCODING_TQ1_0_BASE3_V1) {
        return idxexec_v1_decode_tq1_0_row(source_row, source_bytes,
                uint64_t(tensor->ne[0]), output, output_items) == IDXEXEC_V1_SUCCESS;
    }
    if (state->operation.weight_encoding != IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS) {
        return false;
    }
    return idxexec_v1_decode_ternary_2bit_blocks_row(state->operation.code_to_trit,
            state->operation.weight_block_items, state->operation.weight_block_stride_bytes,
            state->operation.weight_scale_offset_bytes, state->operation.weight_code_offset_bytes,
            source_row, source_bytes, uint64_t(tensor->ne[0]), output, output_items) ==
            IDXEXEC_V1_SUCCESS;
}

extern "C" bool ggml_indexed_ternary_pack_bitplanes(const ggml_tensor * tensor,
                                                       const void * source_rows,
                                                       size_t source_bytes,
                                                       size_t row_count,
                                                       size_t source_row_stride_bytes,
                                                       uint8_t * bitplanes,
                                                       size_t bitplane_bytes,
                                                       uint16_t * scales,
                                                       size_t scale_bytes) {
    auto state = get_state(tensor);
    if (!state || tensor->ne[0] <= 0 ||
        state->operation.weight_encoding != IDXEXEC_V1_ENCODING_TERNARY_2BIT_BLOCKS) {
        return false;
    }
    return idxexec_v1_pack_ternary_2bit_rows_to_sign_bitplanes(
            state->operation.code_to_trit, state->operation.weight_block_items,
            state->operation.weight_block_stride_bytes,
            state->operation.weight_scale_offset_bytes, state->operation.weight_code_offset_bytes,
            source_rows, source_bytes, row_count, source_row_stride_bytes,
            uint64_t(tensor->ne[0]), bitplanes, bitplane_bytes, scales, scale_bytes) ==
            IDXEXEC_V1_SUCCESS;
}

extern "C" size_t ggml_indexed_ternary_workspace_size(const ggml_tensor * tensor) {
    const auto state = get_state(tensor);
    return state ? state->workspace_bytes : 0;
}

extern "C" size_t ggml_indexed_ternary_workspace_alignment(const ggml_tensor * tensor) {
    const auto state = get_state(tensor);
    return state ? state->workspace_alignment : 1;
}

extern "C" bool ggml_indexed_ternary_execute_row(
        const ggml_tensor * tensor, const void * q8_0_row, size_t q8_0_row_bytes,
        float * output_row, size_t output_row_bytes,
        size_t column_begin, size_t column_count,
        void * workspace, size_t workspace_bytes) {
    auto state = get_state(tensor);
    if (!state || !q8_0_row || !output_row || !column_count ||
        column_begin > size_t(tensor->ne[1]) ||
        column_count > size_t(tensor->ne[1]) - column_begin ||
        output_row_bytes < size_t(tensor->ne[1]) * sizeof(float) ||
        workspace_bytes < state->workspace_bytes ||
        (state->workspace_bytes != 0 && !workspace) || !prepare_weights(*state)) {
        return false;
    }

    if (tensor->type == GGML_TYPE_I2_S || tensor->type == GGML_TYPE_I2_V_4) {
        const size_t expected_bytes = size_t(tensor->ne[0]) * sizeof(float);
        if (q8_0_row_bytes != expected_bytes) return false;
        idxexec_v1_activation_inputs activations;
        idxexec_v1_activation_inputs_init(&activations);
        const uint64_t extent[4] = {1, uint64_t(tensor->ne[0]), 0, 0};
        const uint64_t strides[4] = {q8_0_row_bytes, sizeof(float), 0, 0};
        set_const_view(activations.codes, q8_0_row, q8_0_row_bytes,
                IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_HOST, 2, extent, strides);
        idxexec_v1_workspace workspace_view;
        idxexec_v1_workspace_init(&workspace_view);
        workspace_view.data = workspace;
        workspace_view.bytes = workspace_bytes;
        idxexec_v1_prepared_activations * prepared_activations = nullptr;
        if (idxexec_v1_prepare_activations(state->plan, state->weights,
                    &activations, &workspace_view, nullptr,
                    &prepared_activations) != IDXEXEC_V1_SUCCESS) return false;

        idxexec_v1_execution_args args;
        idxexec_v1_execution_args_init(&args);
        const uint64_t out_extent[4] = {1, uint64_t(tensor->ne[1]), 0, 0};
        const uint64_t out_strides[4] = {output_row_bytes, sizeof(float), 0, 0};
        set_mutable_view(args.output, output_row, output_row_bytes,
                IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_HOST, 2,
                out_extent, out_strides);
        args.column_begin = column_begin;
        args.column_count = column_count;
        const uint32_t execution_status = idxexec_v1_execute(
                state->plan, state->weights, prepared_activations, &args);
        idxexec_v1_prepared_activations_destroy(prepared_activations);
        return execution_status == IDXEXEC_V1_SUCCESS;
    }

    const ggml_type q8_type = indexed_activation_type(tensor);
    const size_t q8_block_stride = ggml_type_size(q8_type);
    const size_t q8_blocks = size_t(tensor->ne[0]) / size_t(ggml_blck_size(q8_type));
    if (q8_blocks == 0 || q8_blocks > SIZE_MAX / q8_block_stride ||
        q8_blocks * q8_block_stride != q8_0_row_bytes) return false;

    idxexec_v1_activation_inputs activations;
    idxexec_v1_activation_inputs_init(&activations);
    const uint64_t extent[4] = {1, q8_blocks, 0, 0};
    const uint64_t strides[4] = {q8_0_row_bytes, q8_block_stride, 0, 0};
    set_const_view(activations.codes, q8_0_row, q8_0_row_bytes,
            IDXEXEC_V1_SCALAR_U8, IDXEXEC_V1_MEMORY_HOST, 2, extent, strides);
    idxexec_v1_workspace workspace_view;
    idxexec_v1_workspace_init(&workspace_view);
    workspace_view.data = workspace;
    workspace_view.bytes = workspace_bytes;
    idxexec_v1_prepared_activations * prepared_activations = nullptr;
    const uint32_t activation_status = idxexec_v1_prepare_activations(
            state->plan, state->weights, &activations, &workspace_view,
            nullptr, &prepared_activations);
    if (activation_status != IDXEXEC_V1_SUCCESS) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            idxexec_v1_workspace_requirement required{};
            query_workspace(state->plan, 1, &required);
            std::fprintf(stderr,
                    "[indexed-exec] ternary activation preparation failed: status=%u, workspace=%zu, required=%zu/%zu, ptr=%p, K=%lld, rank=%u, type=%u, shape=%llu,%llu, stride=%llu,%llu, bytes=%zu, layout=%u,%u,%u,%u, scales=%p/%u\n",
                    unsigned(activation_status), workspace_bytes, size_t(required.bytes),
                    required.alignment, workspace, (long long) tensor->ne[0],
                    activations.codes.rank, unsigned(activations.codes.type),
                    (unsigned long long) activations.codes.extent[0],
                    (unsigned long long) activations.codes.extent[1],
                    (unsigned long long) activations.codes.stride_bytes[0],
                    (unsigned long long) activations.codes.stride_bytes[1],
                    activations.codes.bytes,
                    state->operation.activation_block_stride_bytes,
                    state->operation.activation_code_offset_bytes,
                    state->operation.activation_code_stride_bytes,
                    state->operation.activation_scale_offset_bytes,
                    activations.scales.data, activations.scales.rank);
        }
        return false;
    }

    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    const uint64_t out_extent[4] = {1, uint64_t(tensor->ne[1]), 0, 0};
    const uint64_t out_strides[4] = {output_row_bytes, sizeof(float), 0, 0};
    set_mutable_view(args.output, output_row, output_row_bytes,
            IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_HOST, 2,
            out_extent, out_strides);
    args.column_begin = column_begin;
    args.column_count = column_count;
    const uint32_t execution_status = idxexec_v1_execute(
            state->plan, state->weights, prepared_activations, &args);
    idxexec_v1_prepared_activations_destroy(prepared_activations);
    if (execution_status != IDXEXEC_V1_SUCCESS) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr, "[indexed-exec] ternary operation execution failed: status=%u\n",
                    unsigned(execution_status));
        }
        return false;
    }
    return true;
}

extern "C" bool ggml_indexed_ternary_prefill_batch_enabled(void) {
    return prefill_batch_enabled();
}

extern "C" bool ggml_indexed_ternary_prefill_batch_enabled_for(
        const ggml_tensor * tensor) {
    const char * value = std::getenv("GGML_CPU_INDEXED_TERNARY_PREFILL_BATCH");
    if (value && value[0] == '0' && value[1] == '\0') return false;
    if (value && value[0] == '1' && value[1] == '\0') return true;
    return tensor && (tensor->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                      tensor->type == GGML_TYPE_IDXEXEC_MASK32);
}

extern "C" size_t ggml_indexed_ternary_batch_workspace_size(
        const ggml_tensor * tensor, size_t input_rows) {
    if (!ggml_indexed_ternary_prefill_batch_enabled_for(tensor)) return 0;
    auto state = get_state(tensor);
    if (!state || !ensure_weight_inputs(*state)) return 0;
    if (input_rows == 0) return 0;
    const size_t row_block = std::min(size_t(4), input_rows);
    const auto batch = get_batch_plan(*state, row_block);
    if (!batch) return 0;
    size_t result = batch->workspace_bytes;
    const size_t tail_rows = input_rows % row_block;
    if (tail_rows != 0) {
        const auto tail = get_batch_plan(*state, tail_rows);
        if (!tail) return 0;
        result = std::max(result, tail->workspace_bytes);
    }
    return result;
}

extern "C" size_t ggml_indexed_ternary_batch_workspace_alignment(
        const ggml_tensor * tensor, size_t input_rows) {
    if (!ggml_indexed_ternary_prefill_batch_enabled_for(tensor)) return 0;
    auto state = get_state(tensor);
    if (!state || !ensure_weight_inputs(*state)) return 0;
    if (input_rows == 0) return 0;
    const size_t row_block = std::min(size_t(4), input_rows);
    const auto batch = get_batch_plan(*state, row_block);
    if (!batch) return 0;
    size_t result = batch->workspace_alignment;
    const size_t tail_rows = input_rows % row_block;
    if (tail_rows != 0) {
        const auto tail = get_batch_plan(*state, tail_rows);
        if (!tail) return 0;
        result = std::max(result, tail->workspace_alignment);
    }
    return result;
}

extern "C" bool ggml_indexed_ternary_prepare_batch(
        const ggml_tensor * tensor, size_t input_rows, const void * q8_data,
        size_t q8_row_stride, void * workspace, size_t workspace_bytes,
        size_t execution_calls, void ** context_out) {
    if (context_out) *context_out = nullptr;
    if (!context_out || !q8_data || !workspace || execution_calls == 0 ||
        !ggml_indexed_ternary_prefill_batch_enabled_for(tensor)) return false;
    auto state = get_state(tensor);
    if (!state || !ensure_weight_inputs(*state)) return false;
    const auto batch = get_batch_plan(*state, input_rows);
    if (!batch || batch->workspace_bytes > workspace_bytes ||
        batch->workspace_alignment == 0 ||
        reinterpret_cast<uintptr_t>(workspace) % batch->workspace_alignment != 0 ||
        !prepare_batch_weights(*batch)) return false;

    const size_t k = size_t(batch->operation.shape.k);
    const bool dense_f32 = batch->operation.activation_encoding ==
            IDXEXEC_V1_ACTIVATION_DENSE_F32_TOKEN_Q8;
    const size_t block_items = batch->operation.activation_scale.block_items;
    if (k == 0 || block_items == 0 || k % block_items != 0) return false;
    const size_t block_count = k / block_items;
    size_t row_bytes = 0;
    if (dense_f32) {
        if (k > SIZE_MAX / sizeof(float)) return false;
        row_bytes = k * sizeof(float);
    } else {
        const size_t block_stride = batch->operation.activation_block_stride_bytes;
        if (block_stride == 0 || block_count > SIZE_MAX / block_stride) return false;
        row_bytes = block_count * block_stride;
    }
    if (q8_row_stride < row_bytes ||
        input_rows - 1 > (SIZE_MAX - row_bytes) / q8_row_stride) return false;
    const size_t q8_bytes = (input_rows - 1) * q8_row_stride + row_bytes;

    idxexec_v1_activation_inputs activations;
    idxexec_v1_activation_inputs_init(&activations);
    if (dense_f32) {
        const uint64_t extent[4] = {input_rows, k, 0, 0};
        const uint64_t stride[4] = {q8_row_stride, sizeof(float), 0, 0};
        set_const_view(activations.codes, q8_data, q8_bytes,
                IDXEXEC_V1_SCALAR_F32, IDXEXEC_V1_MEMORY_HOST, 2, extent, stride);
    } else {
        const uint64_t extent[4] = {input_rows, block_count, 0, 0};
        const uint64_t stride[4] = {q8_row_stride,
                batch->operation.activation_block_stride_bytes, 0, 0};
        set_const_view(activations.codes, q8_data, q8_bytes,
                IDXEXEC_V1_SCALAR_U8, IDXEXEC_V1_MEMORY_HOST, 2, extent, stride);
    }

    idxexec_v1_workspace workspace_view;
    idxexec_v1_workspace_init(&workspace_view);
    workspace_view.data = workspace;
    workspace_view.bytes = workspace_bytes;
    idxexec_v1_prepared_activations * prepared = nullptr;
    if (idxexec_v1_prepare_activations(batch->plan, batch->weights,
            &activations, &workspace_view, nullptr, &prepared) != IDXEXEC_V1_SUCCESS) {
        return false;
    }
    std::unique_ptr<batch_activation_context> context(
            new (std::nothrow) batch_activation_context());
    if (!context) {
        idxexec_v1_prepared_activations_destroy(prepared);
        return false;
    }
    context->batch = batch;
    context->activations = prepared;
    context->input_rows = input_rows;
    context->output_rows = size_t(batch->operation.shape.n);
    context->calls_remaining.store(execution_calls, std::memory_order_relaxed);
    static std::atomic_flag batch_logged = ATOMIC_FLAG_INIT;
    if (!batch_logged.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "[indexed-exec] prefill batch OperationDesc rows=%zu kernel=%s\n",
                input_rows, plan_kernel_id(batch->plan) ? plan_kernel_id(batch->plan) : "unknown");
    }
    *context_out = context.release();
    return true;
}

extern "C" bool ggml_indexed_ternary_execute_batch_tile(
        void * opaque_context, size_t row_begin, size_t row_count,
        size_t column_begin, size_t column_count, void * output,
        size_t output_bytes, size_t output_row_stride) {
    auto * context = static_cast<batch_activation_context *>(opaque_context);
    if (!context || !context->batch || !context->activations || !output ||
        row_count == 0 || row_begin > context->input_rows ||
        row_count > context->input_rows - row_begin || column_count == 0 ||
        column_begin > context->output_rows ||
        column_count > context->output_rows - column_begin ||
        output_row_stride < sizeof(float) ||
        context->output_rows > SIZE_MAX / sizeof(float) ||
        context->input_rows - 1 > SIZE_MAX / output_row_stride) return false;
    const size_t last_row = (context->input_rows - 1) * output_row_stride;
    const size_t row_bytes = context->output_rows * sizeof(float);
    if (last_row > SIZE_MAX - row_bytes || output_bytes < last_row + row_bytes) return false;

    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    args.row_begin = row_begin;
    args.row_count = row_count;
    args.column_begin = column_begin;
    args.column_count = column_count;
    const uint64_t extent[4] = {context->input_rows, context->output_rows, 0, 0};
    const uint64_t stride[4] = {output_row_stride, sizeof(float), 0, 0};
    set_mutable_view(args.output, output, output_bytes, IDXEXEC_V1_SCALAR_F32,
            IDXEXEC_V1_MEMORY_HOST, 2, extent, stride);
    if (idxexec_v1_execute(context->batch->plan, context->batch->weights,
            context->activations, &args) != IDXEXEC_V1_SUCCESS) return false;

    size_t remaining = context->calls_remaining.load(std::memory_order_acquire);
    do {
        if (remaining == 0) return false;
    } while (!context->calls_remaining.compare_exchange_weak(remaining,
            remaining - 1, std::memory_order_acq_rel, std::memory_order_acquire));
    if (remaining == 1) delete context;
    return true;
}

extern "C" bool ggml_indexed_ternary_mmid_supported(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, int32_t expert_base, bool expert_sharded) {
    return resolve_mmid_request(weights, activations, expert_ids, expert_base,
            expert_sharded).plans.full != nullptr;
}

extern "C" size_t ggml_indexed_ternary_mmid_batch_tokens(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, int32_t expert_base, bool expert_sharded) {
    return resolve_mmid_request(weights, activations, expert_ids, expert_base,
            expert_sharded).plans.token_limit;
}

extern "C" size_t ggml_indexed_ternary_mmid_workspace_size(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, int32_t expert_base, bool expert_sharded) {
    const auto plans = resolve_mmid_request(weights, activations, expert_ids,
            expert_base, expert_sharded).plans;
    if (!plans.full) return 0;
    return std::max(plans.full->workspace_bytes,
            plans.tail ? plans.tail->workspace_bytes : size_t(0));
}

extern "C" size_t ggml_indexed_ternary_mmid_workspace_alignment(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, int32_t expert_base, bool expert_sharded) {
    const auto plans = resolve_mmid_request(weights, activations, expert_ids,
            expert_base, expert_sharded).plans;
    if (!plans.full) return 1;
    return std::max(plans.full->workspace_alignment,
            plans.tail ? plans.tail->workspace_alignment : size_t(1));
}

extern "C" bool ggml_indexed_ternary_mmid_workspace_begin(
        void * workspace, size_t workspace_bytes) {
    if (!workspace || workspace_bytes < sizeof(mmid_workspace_cache) ||
        reinterpret_cast<uintptr_t>(workspace) % alignof(mmid_workspace_cache) != 0) {
        return false;
    }
    auto * cache = new (workspace) mmid_workspace_cache{};
    cache->magic = kMmidWorkspaceMagic;
    return true;
}

extern "C" bool ggml_indexed_ternary_mmid_workspace_bind(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const ggml_tensor * expert_ids, uint32_t token_count, int32_t expert_base,
        bool expert_sharded, void * workspace, size_t workspace_bytes) {
    if (!workspace || workspace_bytes < sizeof(mmid_workspace_cache)) return false;
    auto * cache = static_cast<mmid_workspace_cache *>(workspace);
    if (cache->magic != kMmidWorkspaceMagic ||
        !mmid_layout_supported(weights, activations, expert_ids) || expert_base < 0 ||
        token_count == 0 || token_count > expert_ids->ne[1] ||
        (expert_sharded && int64_t(expert_base) + weights->ne[2] > int64_t(INT32_MAX) + 1)) {
        return false;
    }
    const bool profile = mmid_bind_profile_enabled();
    using profile_clock = std::chrono::steady_clock;
    const auto t0 = profile ? profile_clock::now() : profile_clock::time_point{};
    auto state = cache->state_owner ? cache->state_owner : get_state(weights);
    const auto t1 = profile ? profile_clock::now() : profile_clock::time_point{};
    if (!state) return false;
    auto * routed = get_routed_plan(*state, uint32_t(expert_ids->ne[0]),
            uint32_t(activations->ne[1]), token_count, expert_base, expert_sharded);
    const auto t2 = profile ? profile_clock::now() : profile_clock::time_point{};
    if (!routed || workspace_bytes < routed->workspace_bytes) return false;
    if (!prepare_routed_weights(*routed)) return false;
    const auto t3 = profile ? profile_clock::now() : profile_clock::time_point{};

    if (profile) {
        static std::atomic<uint64_t> profile_calls{0};
        const uint64_t call = profile_calls.fetch_add(1, std::memory_order_relaxed);
        if (call < 32) {
            const auto us = [](profile_clock::time_point begin, profile_clock::time_point end) {
                return std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
            };
            std::fprintf(stderr,
                    "[indexed-exec-mmid-bind] k=%lld n=%lld experts=%lld routes=%u tokens=%u state_us=%lld plan_us=%lld weights_us=%lld\n",
                    (long long) weights->ne[0], (long long) weights->ne[1],
                    (long long) weights->ne[2], uint32_t(expert_ids->ne[0]), token_count,
                    (long long) us(t0, t1),
                    (long long) us(t1, t2), (long long) us(t2, t3));
        }
    }

    cache->weights_tensor = weights;
    cache->activations_tensor = activations;
    cache->expert_ids_tensor = expert_ids;
    cache->expert_base = expert_base;
    cache->expert_sharded = expert_sharded;
    cache->routed = routed;
    if (!cache->state_owner) cache->state_owner = std::move(state);
    cache->activations_ready = false;
    cache->activation_token_begin = SIZE_MAX;
    cache->activation_token_count = 0;
    return true;
}

extern "C" void ggml_indexed_ternary_mmid_workspace_end(
        void * workspace, size_t workspace_bytes) {
    if (!workspace || workspace_bytes < sizeof(mmid_workspace_cache)) return;
    auto * cache = static_cast<mmid_workspace_cache *>(workspace);
    if (cache->magic != kMmidWorkspaceMagic) return;
    idxexec_v1_prepared_activations_destroy(cache->activations);
    cache->activations = nullptr;
    cache->routed = nullptr;
    cache->state_owner.reset();
    cache->magic = 0;
    cache->~mmid_workspace_cache();
}

extern "C" bool ggml_indexed_ternary_execute_mmid_batch_range(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const void * q8_data, size_t q8_bytes, size_t q8_row_stride,
        size_t q8_token_stride, const ggml_tensor * expert_ids,
        ggml_tensor * output, size_t token_begin, size_t token_count,
        int32_t expert_base,
        bool expert_sharded, size_t column_begin, size_t column_count,
        void * workspace, size_t workspace_bytes,
        size_t route_begin, size_t route_count, bool prepare_only, bool read_only) {
    if (!weights || !activations || !expert_ids || !output ||
        !workspace || workspace_bytes < sizeof(mmid_workspace_cache) ||
        !q8_data || !expert_ids->data || !output->data ||
        weights->ne[0] <= 0 || weights->ne[1] <= 0 ||
        activations->ne[1] <= 0 || expert_ids->ne[0] <= 0 ||
        expert_ids->ne[1] <= 0 ||
        token_count == 0 || expert_ids->nb[1] == 0 || output->nb[2] == 0 ||
        output->ne[0] != weights->ne[1] ||
        output->ne[1] != expert_ids->ne[0] ||
        output->ne[2] != expert_ids->ne[1] || output->ne[3] != 1 ||
        token_begin > size_t(expert_ids->ne[1]) ||
        token_count > size_t(expert_ids->ne[1]) - token_begin ||
        (!prepare_only && !column_count) || column_begin > size_t(weights->ne[1]) ||
        column_count > size_t(weights->ne[1]) - column_begin) {
        return false;
    }
    auto * workspace_cache = static_cast<mmid_workspace_cache *>(workspace);
    routed_plan_state * routed = workspace_cache->routed;
    if (workspace_cache->magic != kMmidWorkspaceMagic || !workspace_cache->state_owner ||
        !routed || workspace_cache->weights_tensor != weights ||
        workspace_cache->activations_tensor != activations ||
        workspace_cache->expert_ids_tensor != expert_ids ||
        workspace_cache->expert_base != expert_base ||
        workspace_cache->expert_sharded != expert_sharded ||
        workspace_bytes < routed->workspace_bytes ||
        uint64_t(expert_ids->ne[0]) > UINT64_MAX / uint64_t(token_count) ||
        routed->operation.shape.m != uint64_t(expert_ids->ne[0]) * uint64_t(token_count)) {
        return false;
    }

    if ((prepare_only && read_only) || route_begin > routed->operation.shape.m ||
            route_count > routed->operation.shape.m - route_begin ||
            (!prepare_only && route_begin == routed->operation.shape.m)) return false;

    const bool token_f32 = weights->type == GGML_TYPE_I2_V_4;
    const ggml_type q8_type = indexed_activation_type(weights);
    const size_t q8_block_stride = ggml_type_size(q8_type);
    const int64_t q8_block_items_i64 = ggml_blck_size(q8_type);
    if (q8_block_stride == 0 || q8_block_items_i64 <= 0 ||
        weights->ne[0] % q8_block_items_i64 != 0) return false;
    const size_t q8_blocks = size_t(weights->ne[0]) / size_t(q8_block_items_i64);
    if (q8_blocks > SIZE_MAX / q8_block_stride || q8_row_stride == 0 || q8_token_stride == 0 ||
        q8_row_stride < q8_blocks * q8_block_stride ||
        size_t(activations->ne[1]) > SIZE_MAX / q8_row_stride ||
        q8_token_stride < q8_row_stride * size_t(activations->ne[1]) ||
        (token_count > 1 &&
         q8_token_stride != q8_row_stride * size_t(activations->ne[1])) ||
        token_begin > SIZE_MAX / q8_token_stride ||
        size_t(activations->ne[1]) > SIZE_MAX / token_count) return false;
    const size_t activation_rows = token_count * size_t(activations->ne[1]);
    if (activation_rows == 0 || activation_rows - 1 > SIZE_MAX / q8_row_stride) return false;
    const size_t q8_offset = token_begin * q8_token_stride;
    if (token_f32 && size_t(weights->ne[0]) > SIZE_MAX / sizeof(float)) return false;
    const size_t row_payload = token_f32 ?
            size_t(weights->ne[0]) * sizeof(float) : q8_blocks * q8_block_stride;
    const size_t last_row_offset = (activation_rows - 1) * q8_row_stride;
    if (q8_offset > q8_bytes || last_row_offset > q8_bytes - q8_offset ||
        row_payload > q8_bytes - q8_offset - last_row_offset) return false;
    const uint8_t * batch_q8 = static_cast<const uint8_t *>(q8_data) + q8_offset;

    idxexec_v1_activation_inputs activation_inputs;
    idxexec_v1_activation_inputs_init(&activation_inputs);
    const uint64_t activation_extent[4] = {uint64_t(activation_rows),
            token_f32 ? uint64_t(weights->ne[0]) : uint64_t(q8_blocks), 0, 0};
    const uint64_t activation_strides[4] = {q8_row_stride,
            token_f32 ? sizeof(float) : q8_block_stride, 0, 0};
    set_const_view(activation_inputs.codes, batch_q8, q8_bytes - q8_offset,
            token_f32 ? IDXEXEC_V1_SCALAR_F32 : IDXEXEC_V1_SCALAR_U8,
            IDXEXEC_V1_MEMORY_HOST, 2, activation_extent, activation_strides);

    // A published shared batch must never enter the lazy mutation path.
    if (read_only && (!workspace_cache->activations_ready ||
            workspace_cache->activation_token_begin != token_begin ||
            workspace_cache->activation_token_count != token_count)) return false;
    if (!workspace_cache->activations_ready ||
        workspace_cache->activation_token_begin != token_begin ||
        workspace_cache->activation_token_count != token_count) {
        idxexec_v1_prepared_activations_destroy(workspace_cache->activations);
        workspace_cache->activations = nullptr;
        workspace_cache->activations_ready = false;
        idxexec_v1_workspace workspace_view;
        idxexec_v1_workspace_init(&workspace_view);
        auto * workspace_bytes_begin = static_cast<uint8_t *>(workspace) +
                routed->activation_workspace_offset;
        workspace_view.data = workspace_bytes_begin;
        workspace_view.bytes = routed->activation_workspace_bytes;
        workspace_view.memory = IDXEXEC_V1_MEMORY_HOST;
        const uint32_t activation_status = idxexec_v1_prepare_activations(
                routed->plan, routed->weights, &activation_inputs, &workspace_view,
                nullptr, &workspace_cache->activations);
        if (activation_status != IDXEXEC_V1_SUCCESS) {
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr,
                        "[indexed-exec] ternary routed activation preparation failed: status=%u\n",
                        unsigned(activation_status));
            }
            return false;
        }
        workspace_cache->activations_ready = true;
        workspace_cache->activation_token_begin = token_begin;
        workspace_cache->activation_token_count = token_count;
    }
    if (!workspace_cache->activations_ready || !workspace_cache->activations) return false;
    if (prepare_only) return true;

    if (expert_ids->nb[1] == 0 || output->nb[2] == 0 ||
        token_begin > SIZE_MAX / expert_ids->nb[1] ||
        token_begin > SIZE_MAX / output->nb[2]) return false;
    const size_t ids_offset = token_begin * expert_ids->nb[1];
    const size_t output_offset = token_begin * output->nb[2];
    if (ids_offset > ggml_nbytes(expert_ids) || output_offset > ggml_nbytes(output)) {
        return false;
    }
    idxexec_v1_execution_args args;
    idxexec_v1_execution_args_init(&args);
    const uint64_t ids_extent[4] = {uint64_t(token_count), uint64_t(expert_ids->ne[0]), 0, 0};
    const uint64_t ids_strides[4] = {uint64_t(expert_ids->nb[1]),
            uint64_t(expert_ids->nb[0]), 0, 0};
    set_const_view(args.expert_ids,
            static_cast<const uint8_t *>(expert_ids->data) + ids_offset,
            ggml_nbytes(expert_ids) - ids_offset, IDXEXEC_V1_SCALAR_I32,
            IDXEXEC_V1_MEMORY_HOST, 2, ids_extent, ids_strides);
    const uint64_t output_extent[4] = {uint64_t(token_count), uint64_t(expert_ids->ne[0]),
            uint64_t(weights->ne[1]), 0};
    const uint64_t output_strides[4] = {uint64_t(output->nb[2]),
            uint64_t(output->nb[1]), uint64_t(output->nb[0]), 0};
    set_mutable_view(args.output,
            static_cast<uint8_t *>(output->data) + output_offset,
            ggml_nbytes(output) - output_offset, IDXEXEC_V1_SCALAR_F32,
            IDXEXEC_V1_MEMORY_HOST, 3, output_extent, output_strides);
    args.row_begin = route_begin;
    args.row_count = route_count;
    args.column_begin = column_begin;
    args.column_count = column_count;
    const uint32_t execution_status = idxexec_v1_execute(
            routed->plan, routed->weights, workspace_cache->activations, &args);
    if (execution_status != IDXEXEC_V1_SUCCESS) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(stderr,
                    "[indexed-exec] ternary routed operation execution failed: status=%u\n",
                    unsigned(execution_status));
        }
        return false;
    }
    return true;
}

extern "C" bool ggml_indexed_ternary_execute_mmid_batch(
        const ggml_tensor * weights, const ggml_tensor * activations,
        const void * q8_data, size_t q8_bytes, size_t q8_row_stride,
        size_t q8_token_stride, const ggml_tensor * expert_ids,
        ggml_tensor * output, size_t token_begin, size_t token_count,
        int32_t expert_base, bool expert_sharded,
        size_t column_begin, size_t column_count, void * workspace,
        size_t workspace_bytes) {
    return ggml_indexed_ternary_execute_mmid_batch_range(weights, activations,
            q8_data, q8_bytes, q8_row_stride, q8_token_stride, expert_ids,
            output, token_begin, token_count, expert_base, expert_sharded,
            column_begin, column_count, workspace, workspace_bytes, 0, 0, false, false);
}

extern "C" void ggml_indexed_ternary_release_tensor(ggml_tensor * tensor) {
    const auto state = get_state(tensor);
    if (!state) return;
    {
        std::lock_guard<std::mutex> lock(g_states_mutex);
        const auto found = g_states.find(tensor);
        if (found == g_states.end() || found->second.get() != state.get()) return;
        g_states.erase(found);
        g_state_generation.fetch_add(1, std::memory_order_release);
    }
}
