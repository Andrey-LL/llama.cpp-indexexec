#pragma once

#include "common.cuh"

// Decode-only experimental path for the row-grouped Q2_MASK32_0 layout.
void ggml_cuda_mul_mat_vec_q2_mask32(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream);
