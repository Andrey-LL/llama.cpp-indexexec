#pragma once

#include <cstddef>

bool ggml_onebit12_sidecar_is_enabled();

// Scratch for one complete [K,N] onebit12 GEMV.  The producer is called once
// after Q8 quantization and before output workers are released.
size_t ggml_onebit12_activation_workspace_size(int input_columns, int output_rows);

bool ggml_onebit12_prepare_activation_workspace(const char * tensor_name,
                                                int input_columns,
                                                int output_rows,
                                                const void * q8_input,
                                                void * workspace);

bool ggml_onebit12_sidecar_gemv(const char * tensor_name,
                                int input_columns,
                                int output_rows,
                                int output_begin,
                                int output_count,
                                const void * q8_input,
                                const void * table_workspace,
                                float * output);
