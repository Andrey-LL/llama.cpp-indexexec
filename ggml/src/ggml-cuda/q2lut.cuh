#pragma once

#include "common.cuh"

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
#include <idxexec/c_api.h>
extern "C" bool ggml_indexed_ternary_tensor_enabled(const ggml_tensor * tensor);
#endif

// Native Runtime Q2/PQ2 fallback. Explicit indexed-exec tensor contracts are
// sent to the library through the C ABI before this fallback is considered.
void ggml_cuda_mul_mat_vec_q2lut(
        const ggml_tensor * weights, const void * vx,
        const block_q8_1 * vy, float * dst,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        bool pq2, int weight_scale_inputs,
        ggml_cuda_pool & pool, cudaStream_t stream);

bool ggml_cuda_q2lut_mmid_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);

void ggml_cuda_quantize_q8_1_match_q8_0(
        const float * src, block_q8_1 * dst, int ncols, int ncols_padded,
        int nchannels, int ntokens, size_t stride_channel, size_t stride_token,
        cudaStream_t stream);

void ggml_cuda_validate_q2lut_mmid(
        const char * tensor_name, const void * vx, const float * src1,
        const block_q8_1 * vy, const int32_t * ids, const float * dst,
        int ncols, int nrows, int nexperts, int top_k, int nchannels_y, int ntokens,
        size_t row_stride_x, size_t expert_stride_x, int stride_vec_y,
        int ids_stride, size_t stride_slot_dst, size_t stride_token_dst,
        size_t stride_channel_src1, size_t stride_token_src1, int weight_scale_inputs,
        bool pq2, bool expert_sharded, int expert_base, cudaStream_t stream);

void ggml_cuda_mul_mat_id_q2lut(
        const ggml_tensor * weights, const void * vx,
        const block_q8_1 * vy, const int32_t * ids, float * dst,
        int ncols, int nrows, int nexperts, int top_k, int nchannels_y, int ntokens,
        size_t row_stride_x, size_t expert_stride_x, int stride_vec_y,
        int ids_stride, size_t stride_slot_dst, size_t stride_token_dst,
        int weight_scale_inputs, bool pq2, bool expert_sharded, int expert_base,
        ggml_cuda_pool & pool, cudaStream_t stream);

#ifdef GGML_INDEXED_EXEC_CUDA_OPERATION
void ggml_cuda_idxexec_operation_forget_range(const void * allocation_base,
                                             size_t allocation_bytes);
uint32_t ggml_cuda_idxexec_operation_execute_dense(
        const ggml_tensor * weights, const void * source_data, size_t source_bytes,
        size_t source_row_stride,
        const block_q8_1 * activations, float * output,
        int ncols, int nrows, int nvec, int stride_vec_y, int stride_vec_dst,
        int scale_group, int device, cudaStream_t stream);
uint32_t ggml_cuda_idxexec_operation_execute_dense_f32(
        const ggml_tensor * weights, const void * source_data, size_t source_bytes,
        size_t source_row_stride,
        const float * activations, size_t activation_bytes, size_t activation_row_stride,
        float * output, int ncols, int nrows, int nvec, int stride_vec_dst,
        int scale_group, int device, cudaStream_t stream);
uint32_t ggml_cuda_idxexec_operation_execute_mmid(
        const ggml_tensor * weights, const void * source_data, size_t source_bytes,
        size_t source_row_stride, size_t source_expert_stride,
        const block_q8_1 * activations, const int32_t * expert_ids, float * output,
        int ncols, int nrows, int nexperts, int top_k, int channels, int tokens,
        int stride_vec_y, int ids_stride, size_t stride_slot_dst,
        size_t stride_token_dst, int scale_group, int device, bool expert_sharded,
        int expert_base, cudaStream_t stream,
        cudaEvent_t after_activation_prepare);
#endif
