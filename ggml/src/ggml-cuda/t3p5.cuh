#pragma once

#include "common.cuh"

void ggml_cuda_mul_mat_vec_t3p5(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream);

void ggml_cuda_mul_mat_vec_t3b8(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream);

void ggml_cuda_mul_mat_vec_t3p20(
        const void * vx, const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        cudaStream_t stream);
