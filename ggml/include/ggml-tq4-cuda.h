#pragma once

#include <stdint.h>

// Runtime-owned custom-operation contract for persistent TurboQuant KV.
// The ordinary ggml custom callback remains the CPU reference implementation;
// CUDA backends recognize this tag and execute the same operation on-device.
enum {
    GGML_TQ4_CUDA_OP_MAGIC = 0x54345143, // "T4QC"
    // ggml_custom_op_params occupies six int32 slots on 64-bit targets
    // (function pointer, task count, userdata pointer).
    GGML_TQ4_CUDA_OP_PARAM_MAGIC = 6,
    GGML_TQ4_CUDA_OP_PARAM_KIND = 7,
    GGML_TQ4_CUDA_OP_PARAM_KV_SIZE = 8,
    GGML_TQ4_CUDA_OP_PARAM_MAX_EMBD = 9,
    GGML_TQ4_CUDA_OP_PARAM_V_TRANSPOSED = 10,
    GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE = 11,
    GGML_TQ4_CUDA_OP_PARAM_KQ_SCALE = 12,
    GGML_TQ4_CUDA_OP_KIND_K_ENCODE = 1,
    GGML_TQ4_CUDA_OP_KIND_V_ENCODE = 2,
    GGML_TQ4_CUDA_OP_KIND_DIRECT_ATTN = 3,
};
