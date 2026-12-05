#pragma once

#include <stdint.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Metadata attached to a GGML_TYPE_B1I8 weight tensor by the GGUF loader.
// The base tensor data is already in the ARM tile32 execution layout:
// [output_tile32][input_group4][16 packed 4-bit row codes].
struct ggml_b1i8_extra {
    const int8_t  * codebooks;       // [input_groups][4][2]
    const uint16_t * weight_scale;   // IEEE FP16, [input_groups]
    float lut_coeff;
    uint32_t act_block;
    uint32_t input_groups;
    uint32_t input_columns;
    uint32_t output_rows;
    uint16_t codebooks_idx;
    uint16_t weight_scale_idx;
    uint16_t lut_coeff_idx;
    size_t codebooks_offs;
    size_t weight_scale_offs;
    size_t lut_coeff_offs;
    void * owned_codebooks;
    void * owned_weight_scale;
    void * owned_lut_coeff;
};

#ifdef __cplusplus
}
#endif
