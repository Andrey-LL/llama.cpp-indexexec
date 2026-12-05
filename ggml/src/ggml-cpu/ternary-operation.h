#pragma once

#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Attach the selected 2-bit-to-trit map to a tensor with embedded FP16 scales.
GGML_API int ggml_indexed_ternary_attach_tensor(struct ggml_tensor * tensor,
                                                const char * code_map);
GGML_API int ggml_indexed_ternary_clone_tensor_contract(
        const struct ggml_tensor * source, struct ggml_tensor * destination,
        ggml_backend_buffer_type_t destination_buft);
GGML_API bool ggml_indexed_ternary_tensor_enabled(const struct ggml_tensor * tensor);
GGML_API bool ggml_indexed_ternary_get_format(const struct ggml_tensor * tensor,
                                               int8_t code_map[4],
                                               uint32_t * block_items,
                                               uint32_t * block_stride_bytes,
                                               uint32_t * scale_offset_bytes,
                                               uint32_t * code_offset_bytes);
GGML_API bool ggml_indexed_ternary_decode_row(const struct ggml_tensor * tensor,
                                               const void * source_row,
                                               size_t source_bytes,
                                               float * output,
                                               size_t output_items);
GGML_API bool ggml_indexed_ternary_pack_bitplanes(const struct ggml_tensor * tensor,
                                                   const void * source_rows,
                                                   size_t source_bytes,
                                                   size_t row_count,
                                                   size_t source_row_stride_bytes,
                                                   uint8_t * bitplanes,
                                                   size_t bitplane_bytes,
                                                   uint16_t * scales,
                                                   size_t scale_bytes);
GGML_API size_t ggml_indexed_ternary_workspace_size(const struct ggml_tensor * tensor);
GGML_API size_t ggml_indexed_ternary_workspace_alignment(const struct ggml_tensor * tensor);
GGML_API bool ggml_indexed_ternary_execute_row(const struct ggml_tensor * tensor,
                                               const void * q8_0_row,
                                               size_t q8_0_row_bytes,
                                               float * output_row,
                                               size_t output_row_bytes,
                                               size_t column_begin,
                                               size_t column_count,
                                               void * workspace,
                                               size_t workspace_bytes);
GGML_API bool ggml_indexed_ternary_prefill_batch_enabled(void);
GGML_API bool ggml_indexed_ternary_prefill_batch_enabled_for(
        const struct ggml_tensor * tensor);
GGML_API size_t ggml_indexed_ternary_batch_workspace_size(
        const struct ggml_tensor * tensor, size_t input_rows);
GGML_API size_t ggml_indexed_ternary_batch_workspace_alignment(
        const struct ggml_tensor * tensor, size_t input_rows);
GGML_API bool ggml_indexed_ternary_prepare_batch(
        const struct ggml_tensor * tensor, size_t input_rows, const void * q8_data,
        size_t q8_row_stride, void * workspace, size_t workspace_bytes,
        size_t execution_calls, void ** context_out);
GGML_API bool ggml_indexed_ternary_execute_batch_tile(
        void * context, size_t row_begin, size_t row_count,
        size_t column_begin, size_t column_count, void * output,
        size_t output_bytes, size_t output_row_stride);
GGML_API bool ggml_indexed_ternary_mmid_supported(const struct ggml_tensor * weights,
                                                  const struct ggml_tensor * activations,
                                                  const struct ggml_tensor * expert_ids,
                                                  int32_t expert_base,
                                                  bool expert_sharded);
GGML_API size_t ggml_indexed_ternary_mmid_batch_tokens(
        const struct ggml_tensor * weights, const struct ggml_tensor * activations,
        const struct ggml_tensor * expert_ids, int32_t expert_base,
        bool expert_sharded);
GGML_API size_t ggml_indexed_ternary_mmid_workspace_size(
        const struct ggml_tensor * weights, const struct ggml_tensor * activations,
        const struct ggml_tensor * expert_ids, int32_t expert_base,
        bool expert_sharded);
GGML_API size_t ggml_indexed_ternary_mmid_workspace_alignment(
        const struct ggml_tensor * weights, const struct ggml_tensor * activations,
        const struct ggml_tensor * expert_ids, int32_t expert_base,
        bool expert_sharded);
GGML_API bool ggml_indexed_ternary_mmid_workspace_begin(
        void * workspace, size_t workspace_bytes);
GGML_API bool ggml_indexed_ternary_mmid_workspace_bind(
        const struct ggml_tensor * weights,
        const struct ggml_tensor * activations,
        const struct ggml_tensor * expert_ids,
        uint32_t token_count, int32_t expert_base, bool expert_sharded,
        void * workspace, size_t workspace_bytes);
GGML_API void ggml_indexed_ternary_mmid_workspace_end(
        void * workspace, size_t workspace_bytes);
GGML_API bool ggml_indexed_ternary_execute_mmid_batch(
        const struct ggml_tensor * weights, const struct ggml_tensor * activations,
        const void * q8_data, size_t q8_bytes, size_t q8_row_stride,
        size_t q8_token_stride, const struct ggml_tensor * expert_ids,
        struct ggml_tensor * output, size_t token_begin, size_t token_count,
        int32_t expert_base,
        bool expert_sharded,
        size_t column_begin, size_t column_count, void * workspace,
        size_t workspace_bytes);
// Internal GGML adapter: prepare_only initializes the batch on its owner.
// Subsequent range calls may share the same workspace after a GGML barrier.
// No bind/end/prepare mutation is permitted while readers are executing.
GGML_API bool ggml_indexed_ternary_execute_mmid_batch_range(
        const struct ggml_tensor * weights, const struct ggml_tensor * activations,
        const void * q8_data, size_t q8_bytes, size_t q8_row_stride,
        size_t q8_token_stride, const struct ggml_tensor * expert_ids,
        struct ggml_tensor * output, size_t token_begin, size_t token_count,
        int32_t expert_base, bool expert_sharded,
        size_t column_begin, size_t column_count, void * workspace,
        size_t workspace_bytes, size_t route_begin, size_t route_count,
        bool prepare_only, bool read_only);
GGML_API void ggml_indexed_ternary_release_tensor(struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif
