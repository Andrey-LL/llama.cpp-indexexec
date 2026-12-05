#pragma once

#include <stdint.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtime metadata attached to a GGML_TYPE_QV8 tensor by the GGUF loader.
// The base tensor stores one packed low/high codebook index per row/eight
// inputs, transposed to [output_tile32][group][row].
struct ggml_qv8_extra {
    const int8_t * codebooks;       // [groups][2][16][8]
    const int8_t * means;           // [groups][8]
    const uint16_t * code_scales;   // IEEE FP16, [groups]
    const uint8_t * kinds;          // [groups], 0=ADD, 1=MEAN_ADD
    float lut_factor;
    uint32_t input_groups;
    uint32_t input_columns;
    uint32_t output_rows;
    uint16_t codebooks_idx;
    uint16_t means_idx;
    uint16_t scales_idx;
    uint16_t kinds_idx;
    uint16_t factor_idx;
    size_t codebooks_offs;
    size_t means_offs;
    size_t scales_offs;
    size_t kinds_offs;
    size_t factor_offs;
    void * owned_codebooks;
    void * owned_means;
    void * owned_scales;
    void * owned_kinds;
    void * owned_factor;
};

size_t ggml_qv8_work_size(const struct ggml_tensor * src0, int n_tasks);
void ggml_compute_forward_qv8(const struct ggml_compute_params * params,
                              struct ggml_tensor * dst);
void ggml_compute_forward_qv8_get_rows(const struct ggml_compute_params * params,
                                       struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
