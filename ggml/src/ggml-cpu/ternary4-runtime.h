#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_ternary4_sidecar_is_enabled(void);
bool ggml_ternary4_bytepair_mode_enabled_for(const char * tensor_name, bool is_mmid,
                                             int execution_phase);
bool ggml_ternary4_direct_q4_enabled(bool is_mmid);
bool ggml_ternary4_tensor_supported(const char * name, int64_t input_columns, int64_t output_rows);
// Metadata-only check for CUDA weight preparation. It verifies that the
// versioned ternary sidecar names this tensor shape and scale group; it does
// not depend on host CPU ISA availability or inspect packed Q2 code values.
bool ggml_ternary4_weight_contract_supported(const char * name,
                                             int64_t input_columns,
                                             int64_t output_rows_per_expert,
                                             int64_t expert_count,
                                             int64_t scale_group);
bool ggml_ternary4_mmid_tensor_supported(const char * name, int64_t input_columns,
                                        int64_t local_output_rows, int64_t expert_base, int64_t expert_count,
                                         int64_t * sidecar_output_rows);
void ggml_ternary4_report_nonindexed_fallback(const char * name,
                                              int64_t input_columns,
                                              int64_t output_rows);
size_t ggml_ternary4_workspace_size(int64_t input_columns, int64_t worker_count);
bool ggml_ternary4_prepare_activation_workspace(int64_t input_columns,
                                                const char * tensor_name,
                                                int64_t output_rows,
                                                bool is_mmid,
                                                const void * q8_input,
                                                const float * f32_input,
                                                void * workspace,
                                                int execution_phase);
bool ggml_ternary4_operation_desc_enabled(void);
size_t ggml_ternary4_operation_desc_mmid_workspace_size(const char * name,
                                                       int64_t input_columns,
                                                       int64_t output_rows,
                                                       int64_t expert_base,
                                                       int64_t expert_count,
                                                       int64_t tokens,
                                                       int64_t routes_per_token,
                                                       int64_t activation_channels);
bool ggml_ternary4_prepare_operation_desc_mmid(const char * name,
                                               int64_t input_columns,
                                               int64_t output_rows,
                                               int64_t expert_base,
                                               int64_t expert_count,
                                               int64_t tokens,
                                               int64_t routes_per_token,
                                               int64_t activation_channels,
                                               int worker_count,
                                               const void * q8_blocks,
                                               size_t q8_bytes,
                                               size_t q8_row_stride,
                                               void * workspace,
                                               size_t workspace_bytes,
                                               void ** context);
bool ggml_ternary4_execute_operation_desc_mmid(void * context,
                                              int64_t row_begin,
                                              int64_t row_count,
                                              int64_t column_begin,
                                              int64_t column_count,
                                              const void * route_ids,
                                              size_t route_id_bytes,
                                              size_t route_token_stride,
                                              size_t route_stride,
                                              void * output,
                                              size_t output_bytes,
                                              size_t output_token_stride,
                                              size_t output_route_stride,
                                              size_t output_column_stride);
// Called once per Runtime worker after it has finished using the shared
// prepared context; the last caller releases the context.
void ggml_ternary4_release_operation_desc_mmid(void * context);
bool ggml_ternary4_compute_tile(const char * name,
                                int64_t input_columns,
                                int64_t sidecar_output_rows,
                                size_t output_columns,
                                size_t tile_index,
                                size_t worker_index,
                                size_t worker_count,
                                const void * workspace,
                                void * output_row,
                                size_t output_bytes,
                                size_t output_column_stride);
// Execute a contiguous range of 32-output tiles assigned to one Runtime worker.
// OperationDesc validates the operation once for the whole range.
bool ggml_ternary4_compute_tiles(const char * name,
                                 int64_t input_columns,
                                 int64_t sidecar_output_rows,
                                 size_t output_columns,
                                 size_t first_tile,
                                 size_t tile_count,
                                 size_t worker_index,
                                 size_t worker_count,
                                 const void * workspace,
                                 void * output_row,
                                 size_t output_bytes,
                                 size_t output_column_stride);
bool ggml_ternary4_compute_tile_pair2(const char * name,
                                     int64_t input_columns,
                                     int64_t output_rows,
                                     size_t tile_index,
                                     size_t worker_index,
                                     size_t worker_count,
                                     const void * workspace0,
                                     const void * workspace1,
                                     float output0[32],
                                     float output1[32]);
bool ggml_ternary4_pair_batch2_available(void);

#ifdef __cplusplus
}
#endif
