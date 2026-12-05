#pragma once

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

bool ggml_q4k_lut_enabled(void);
size_t ggml_q4k_lut_workspace_size(size_t k);
bool ggml_q4k_lut_prepare_activations(const void * q8_input, size_t k,
                                     void * workspace, size_t workspace_bytes);
bool ggml_q4k_lut_cache_source(const struct ggml_tensor * weight,
                              const void * source, size_t source_bytes);
void * ggml_q4k_lut_matrix_handle(const struct ggml_tensor * weight);
bool ggml_q4k_lut_matrix_ready(const struct ggml_tensor * weight);
bool ggml_q4k_lut_compute_handle(const void * matrix_handle,
                                 const void * activation_workspace,
                                 float * output,
                                 size_t output_begin,
                                 size_t output_count);
bool ggml_q4k_lut_compute(const struct ggml_tensor * weight,
                          const void * activation_workspace,
                          float * output,
                          size_t output_begin,
                          size_t output_count);
bool ggml_q4k_lut_compute_q8(const struct ggml_tensor * weight,
                             const void * q8_input,
                             float * output,
                             size_t output_begin,
                             size_t output_count);

#ifdef __cplusplus
}
#endif
