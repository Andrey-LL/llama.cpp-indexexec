#pragma once

#include "common.cuh"

// Decode-only experimental path for the lane-major Q2 layout.
void ggml_cuda_mul_mat_vec_q2_lane4(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream);
