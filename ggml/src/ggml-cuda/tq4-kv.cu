#include "tq4-kv.cuh"

#include "common.cuh"
#include "ggml-tq4-cuda.h"
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
#include <idxexec/c_api.h>
#endif

#include <cuda_fp16.h>

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <array>
#include <vector>

namespace {

static std::atomic_flag tq4_cuda_dispatch_logged[3] = {
    ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT,
};
static std::mutex tq4_cuda_audit_mutex;

constexpr int kDim = 128;
constexpr int kCodeBytes = 64;
constexpr int kRecordBytes = 66;

static int tq4_cuda_op_layer(const ggml_tensor * op) {
    const char * marker = std::strrchr(op->name, 'l');
    if (marker == nullptr || marker == op->name || marker[-1] != '_') return 0;
    char * end = nullptr;
    const long value = std::strtol(marker + 1, &end, 10);
    return end == marker + 1 || *end != '\0' ? 0 : int(value);
}

static float tq4_host_load_native_float(const uint8_t * ptr, int source_type, int native_type) {
    float value;
    if (source_type == GGML_TYPE_F16) {
        const __half half = *reinterpret_cast<const __half *>(ptr);
        value = __half2float(half);
    } else {
        std::memcpy(&value, ptr, sizeof(value));
        if (native_type == GGML_TYPE_F16) value = __half2float(__float2half_rn(value));
    }
    return value;
}

static uint64_t tq4_host_hash_source_vector(
        const uint8_t * src, int64_t nb0, int64_t nb1, int64_t nb2,
        int64_t token, int64_t head, int64_t head_dim,
        int source_type, int native_type) {
    uint64_t hash = 14695981039346656037ull;
    for (int dim = 0; dim < kDim; ++dim) {
        const float value = dim < head_dim ? tq4_host_load_native_float(
                src + token * nb2 + head * nb1 + int64_t(dim) * nb0,
                source_type, native_type) : 0.0f;
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int byte = 0; byte < 4; ++byte) {
            hash = (hash ^ uint8_t(bits >> (byte * 8))) * 1099511628211ull;
        }
    }
    return hash;
}

static void tq4_cuda_audit_records(
        char kind, const ggml_tensor * src, int native_type,
        const ggml_tensor * codes, const ggml_tensor * norms_or_null,
        const ggml_tensor * records_or_null, const ggml_tensor * indices,
        int64_t n_tokens, int64_t kv_size, int64_t max_embd,
        bool v_transposed, cudaStream_t stream, const ggml_tensor * op) {
    const char * path = std::getenv("LLAMA_TQ4_CUDA_CACHE_AUDIT_PATH");
    if (path == nullptr || path[0] == '\0') return;
    char * end = nullptr;
    const char * max_slot_env = std::getenv("LLAMA_TQ4_CACHE_AUDIT_MAX_SLOT");
    const long long max_slot = max_slot_env == nullptr ? 0 : std::strtoll(max_slot_env, &end, 10);
    if (max_slot <= 0 || end == max_slot_env || *end != '\0') return;

    std::vector<uint8_t> code_copy;
    if (kind == 'K') {
        const size_t codes_bytes = ggml_nbytes(codes);
        code_copy.resize(codes_bytes);
        CUDA_CHECK(cudaMemcpyAsync(code_copy.data(), codes->data, codes_bytes,
                cudaMemcpyDeviceToHost, stream));
    }

    std::vector<uint8_t> norm_copy;
    std::vector<uint8_t> record_copy;
    if (kind == 'K') {
        const size_t bytes = ggml_nbytes(norms_or_null);
        norm_copy.resize(bytes);
        CUDA_CHECK(cudaMemcpyAsync(norm_copy.data(), norms_or_null->data, bytes,
                cudaMemcpyDeviceToHost, stream));
    } else {
        const size_t bytes = ggml_nbytes(records_or_null);
        record_copy.resize(bytes);
        CUDA_CHECK(cudaMemcpyAsync(record_copy.data(), records_or_null->data, bytes,
                cudaMemcpyDeviceToHost, stream));
    }
    std::vector<uint8_t> src_copy(ggml_nbytes(src));
    CUDA_CHECK(cudaMemcpyAsync(src_copy.data(), src->data, src_copy.size(),
            cudaMemcpyDeviceToHost, stream));
    std::vector<uint8_t> index_copy(ggml_nbytes(indices));
    CUDA_CHECK(cudaMemcpyAsync(index_copy.data(), indices->data, index_copy.size(),
            cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int layer = tq4_cuda_op_layer(op);
    const int64_t heads = kind == 'K' ? codes->ne[2] : records_or_null->ne[0] / kRecordBytes;
    std::lock_guard<std::mutex> lock(tq4_cuda_audit_mutex);
    int64_t first_logged_slot = -1;
    int64_t last_logged_slot = -1;
    int64_t logged_tokens = 0;
    int64_t selfcheck_code_mismatch_records = 0;
    int64_t selfcheck_norm_mismatch_records = 0;
    FILE * file = std::fopen(path, "ab+");
    if (file == nullptr) return;
    std::fseek(file, 0, SEEK_END);
    if (std::ftell(file) == 0) std::fprintf(file, "TQ4CACHEAUDITv2\n");

    for (int64_t token = 0; token < n_tokens; ++token) {
        int64_t first_index = 0;
        const size_t index_offset = size_t(token * (v_transposed ? max_embd : 1) * indices->nb[0]);
        std::memcpy(&first_index, index_copy.data() + index_offset, sizeof(first_index));
        int64_t stream_index;
        int64_t slot;
        if (kind == 'V' && v_transposed) {
            const int64_t stream_stride = kv_size * max_embd;
            stream_index = first_index / stream_stride;
            slot = first_index % kv_size;
        } else {
            stream_index = first_index / kv_size;
            slot = first_index % kv_size;
        }
        if (slot < 0 || slot >= max_slot) continue;
        if (first_logged_slot < 0) first_logged_slot = slot;
        last_logged_slot = slot;
        ++logged_tokens;
        for (int64_t head = 0; head < heads; ++head) {
            const uint8_t * record;
            uint16_t norm_bits;
            if (kind == 'K') {
                const size_t code_offset = size_t(stream_index * codes->nb[3] +
                        head * codes->nb[2] + slot * codes->nb[1]);
                const size_t norm_offset = size_t(stream_index * norms_or_null->nb[3] +
                        head * norms_or_null->nb[2] + slot * norms_or_null->nb[1]);
                record = code_copy.data() + code_offset;
                std::memcpy(&norm_bits, norm_copy.data() + norm_offset, sizeof(norm_bits));
            } else {
                const size_t record_offset = size_t(stream_index * records_or_null->nb[2] +
                        slot * records_or_null->nb[1] + head * kRecordBytes);
                record = record_copy.data() + record_offset;
                std::memcpy(&norm_bits, record + kCodeBytes, sizeof(norm_bits));
            }
            std::fprintf(file, "%c %d %lld %lld %lld %04x ", kind, layer,
                    (long long) stream_index, (long long) slot, (long long) head,
                    unsigned(norm_bits));
            const uint64_t source_hash = tq4_host_hash_source_vector(src_copy.data(),
                    src->nb[0], src->nb[1], src->nb[2], token, head, src->ne[0],
                    int(src->type), native_type);
            std::array<float, kDim> source_values{};
            for (int dim = 0; dim < src->ne[0]; ++dim) {
                source_values[dim] = tq4_host_load_native_float(src_copy.data() + token * src->nb[2] +
                        head * src->nb[1] + int64_t(dim) * src->nb[0], int(src->type), native_type);
            }
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
            uint8_t reference_codes[kCodeBytes];
            uint16_t reference_norm = 0;
            const uint32_t reference_status = idxexec_v1_quantize_turboquant_tq4_128_v1(
                    source_values.data(), kDim, reference_codes, sizeof(reference_codes), &reference_norm);
            if (reference_status != IDXEXEC_V1_SUCCESS ||
                std::memcmp(reference_codes, record, kCodeBytes) != 0) {
                ++selfcheck_code_mismatch_records;
            }
            if (reference_status != IDXEXEC_V1_SUCCESS || reference_norm != norm_bits) {
                ++selfcheck_norm_mismatch_records;
            }
#endif
            std::fprintf(file, "%016llx ", (unsigned long long) source_hash);
            for (int i = 0; i < kCodeBytes; ++i) std::fprintf(file, "%02x", unsigned(record[i]));
            std::fputc('\n', file);
        }
    }
    std::fprintf(stderr, "[tq4-cuda-audit] kind=%c layer=%d tokens=%lld slot_span=%lld:%lld heads=%lld idx_ne0=%lld idx_ne1=%lld idx_nb0=%lld selfcheck_code_mismatch_records=%lld selfcheck_norm_mismatch_records=%lld\n",
            kind, layer, (long long) logged_tokens,
            (long long) first_logged_slot, (long long) last_logged_slot,
            (long long) heads, (long long) indices->ne[0], (long long) indices->ne[1],
            (long long) indices->nb[0], (long long) selfcheck_code_mismatch_records,
            (long long) selfcheck_norm_mismatch_records);
    std::fclose(file);
}

__host__ __device__ __forceinline__ int32_t tq4_custom_param(const ggml_tensor * op, int index) {
    return reinterpret_cast<const int32_t *>(op->op_params)[index];
}

} // namespace

bool ggml_cuda_tq4_custom_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_CUSTOM ||
            tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_MAGIC) != GGML_TQ4_CUDA_OP_MAGIC) {
        return false;
    }
    const int kind = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KIND);
    if (kind == GGML_TQ4_CUDA_OP_KIND_K_ENCODE) {
        const auto * src = op->src[0];
        const auto * idx = op->src[1];
        const auto * codes = op->src[2];
        const auto * norms = op->src[3];
        const bool supported = op->type == GGML_TYPE_I32 && ggml_is_scalar(op) && src && idx && codes && norms &&
                (src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_F32) &&
                idx->type == GGML_TYPE_I64 && codes->type == GGML_TYPE_I8 && norms->type == GGML_TYPE_I16 &&
                src->ne[0] > 0 && src->ne[0] <= kDim &&
                src->ne[1] == codes->ne[2] && src->ne[1] == norms->ne[2] &&
                src->ne[2] > 0 && src->ne[3] == 1 && codes->ne[0] == kCodeBytes &&
                norms->ne[0] == 1 && codes->ne[1] == norms->ne[1] &&
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE) == codes->ne[1] &&
                codes->ne[3] == norms->ne[3] && idx->ne[0] >= src->ne[2];
        if (std::getenv("LLAMA_TQ4_CUDA_CACHE_AUDIT_PATH") != nullptr) {
            std::fprintf(stderr, "[tq4-cuda-support] kind=K op=%s supported=%d src=%lldx%lldx%lld idx=%lldx%lld codes=%lldx%lldx%lldx%lld norm=%lldx%lldx%lldx%lld\n",
                    op->name, int(supported), (long long) src->ne[0], (long long) src->ne[1],
                    (long long) src->ne[2], (long long) idx->ne[0], (long long) idx->ne[1],
                    (long long) codes->ne[0], (long long) codes->ne[1], (long long) codes->ne[2],
                    (long long) codes->ne[3], (long long) norms->ne[0], (long long) norms->ne[1],
                    (long long) norms->ne[2], (long long) norms->ne[3]);
        }
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
        return supported;
#else
        return false;
#endif
    }
    if (kind == GGML_TQ4_CUDA_OP_KIND_V_ENCODE) {
        const auto * src = op->src[0];
        const auto * idx = op->src[1];
        const auto * records = op->src[2];
        const bool transposed = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_V_TRANSPOSED) != 0;
        const int64_t max_embd = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_MAX_EMBD);
        const bool supported = op->type == GGML_TYPE_I32 && ggml_is_scalar(op) && src && idx && records &&
                (src->type == GGML_TYPE_F16 || src->type == GGML_TYPE_F32) &&
                idx->type == GGML_TYPE_I64 && records->type == GGML_TYPE_I8 &&
                src->ne[0] > 0 && src->ne[0] <= kDim &&
                src->ne[1] * kRecordBytes <= records->ne[0] &&
                src->ne[2] > 0 && src->ne[3] == 1 && records->ne[0] % kRecordBytes == 0 &&
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE) == records->ne[1] &&
                (!transposed || (max_embd > 0 && idx->ne[0] >= src->ne[2] * max_embd)) &&
                (transposed || idx->ne[0] >= src->ne[2]);
        if (std::getenv("LLAMA_TQ4_CUDA_CACHE_AUDIT_PATH") != nullptr) {
            std::fprintf(stderr, "[tq4-cuda-support] kind=V op=%s supported=%d src=%lldx%lldx%lld idx=%lldx%lld records=%lldx%lldx%lld transposed=%d max_embd=%lld\n",
                    op->name, int(supported), (long long) src->ne[0], (long long) src->ne[1],
                    (long long) src->ne[2], (long long) idx->ne[0], (long long) idx->ne[1],
                    (long long) records->ne[0], (long long) records->ne[1], (long long) records->ne[2],
                    int(transposed), (long long) max_embd);
        }
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
        return supported;
#else
        return false;
#endif
    }
    if (kind == GGML_TQ4_CUDA_OP_KIND_DIRECT_ATTN) {
        const auto * q = op->src[0];
        const auto * codes = op->src[1];
        const auto * norms = op->src[2];
        const auto * records = op->src[3];
        const auto * mask = op->src[4];
        const auto * query_cache_idxs = op->src[7];
        return op->type == GGML_TYPE_F32 && q && codes && norms && records && mask &&
                query_cache_idxs && query_cache_idxs->type == GGML_TYPE_I64 &&
                (q->type == GGML_TYPE_F16 || q->type == GGML_TYPE_F32) &&
                codes->type == GGML_TYPE_I8 && norms->type == GGML_TYPE_I16 &&
                records->type == GGML_TYPE_I8 && (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32) &&
                q->ne[0] > 0 && q->ne[0] <= kDim && q->ne[2] > 0 && q->ne[3] == 1 &&
                codes->ne[0] == kCodeBytes && codes->ne[1] == norms->ne[1] &&
                codes->ne[2] == norms->ne[2] && codes->ne[3] == norms->ne[3] &&
                codes->ne[2] > 0 && codes->ne[3] > 0 &&
                records->ne[0] >= codes->ne[2] * kRecordBytes && records->ne[1] == codes->ne[1] &&
                records->ne[2] == codes->ne[3] &&
                query_cache_idxs->ne[0] >= q->ne[2] && query_cache_idxs->nb[0] >= sizeof(int64_t) &&
                codes->view_src && codes->view_src->ne[1] > 0 && codes->nb[3] > 0 &&
                codes->view_offs % codes->nb[3] == 0 &&
                int64_t(codes->view_offs / codes->nb[3]) + codes->ne[3] <= codes->view_src->ne[3] &&
                mask->ne[2] == 1 && mask->ne[3] > 0 &&
                q->ne[1] % codes->ne[2] == 0 &&
                q->ne[1] / codes->ne[2] > 0 &&
                mask->ne[0] == codes->ne[1] && mask->ne[1] > 0 &&
                mask->ne[1] * mask->ne[3] == q->ne[2] &&
                op->ne[0] % q->ne[1] == 0 &&
                op->ne[0] / q->ne[1] > 0 && op->ne[0] / q->ne[1] <= kDim &&
                op->ne[1] == q->ne[2] &&
                op->src[5] != nullptr && op->src[6] != nullptr && op->src[7] != nullptr;
    }
    return false;
}

void ggml_cuda_tq4_custom(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    const int kind = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KIND);
    const int log_index = kind == GGML_TQ4_CUDA_OP_KIND_K_ENCODE ? 0 :
            kind == GGML_TQ4_CUDA_OP_KIND_V_ENCODE ? 1 : 2;
    if (std::getenv("LLAMA_TQ4_CUDA_CACHE_AUDIT_PATH") != nullptr) {
        if (kind == GGML_TQ4_CUDA_OP_KIND_K_ENCODE || kind == GGML_TQ4_CUDA_OP_KIND_V_ENCODE) {
            std::fprintf(stderr, "[tq4-cuda-call] kind=%s op=%s tokens=%lld\n",
                    kind == GGML_TQ4_CUDA_OP_KIND_K_ENCODE ? "K" : "V", op->name,
                    (long long) op->src[0]->ne[2]);
        } else {
            std::fprintf(stderr, "[tq4-cuda-call] kind=ATTN op=%s q_tokens=%lld kv_tokens=%lld\n",
                    op->name, (long long) op->src[0]->ne[2], (long long) op->src[1]->ne[1]);
        }
    }
    if (!tq4_cuda_dispatch_logged[log_index].test_and_set(std::memory_order_relaxed)) {
        const char * kind_name = log_index == 0 ? "K_ENCODE" :
                log_index == 1 ? "V_ENCODE" : "DIRECT_ATTN";
        std::fprintf(stderr, "[tq4-cuda] dispatch=%s device=%d op=%s\n",
                kind_name, ctx.device, op->name);
    }
    if (kind == GGML_TQ4_CUDA_OP_KIND_K_ENCODE) {
        const ggml_tensor * src = op->src[0];
        const ggml_tensor * idx = op->src[1];
        ggml_tensor * codes = op->src[2];
        ggml_tensor * norms = op->src[3];
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
        idxexec_v1_tq4_kv_cuda_encode_args args;
        idxexec_v1_tq4_kv_cuda_encode_args_init(&args);
        args.source_type = src->type == GGML_TYPE_F16 ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.native_type = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE) == GGML_TYPE_F16
                ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.kind = IDXEXEC_V1_TQ4_CACHE_K;
        args.source = src->data;
        args.indices = static_cast<const int64_t *>(idx->data);
        args.output = static_cast<uint8_t *>(codes->data);
        args.norms = static_cast<uint16_t *>(norms->data);
        args.result = static_cast<int32_t *>(op->data);
        args.source_stride_dim_bytes = src->nb[0];
        args.source_stride_head_bytes = src->nb[1];
        args.source_stride_token_bytes = src->nb[2];
        args.indices_stride_bytes = idx->nb[0];
        args.output_stride_slot_bytes = codes->nb[1];
        args.output_stride_head_bytes = codes->nb[2];
        args.output_stride_stream_bytes = codes->nb[3];
        args.norm_stride_slot_bytes = norms->nb[1];
        args.norm_stride_head_bytes = norms->nb[2];
        args.norm_stride_stream_bytes = norms->nb[3];
        args.head_dim = src->ne[0];
        args.n_heads = src->ne[1];
        args.n_tokens = src->ne[2];
        args.kv_size = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE);
        args.n_streams = codes->ne[3];
        args.stream = ctx.stream();
        const uint32_t status = idxexec_v1_tq4_kv_encode_cuda_v1(&args);
        if (status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("indexed-exec CUDA TQ4 K encoding failed (status=%u)", status);
        }
#else
        GGML_UNUSED(ctx);
        GGML_UNUSED(src);
        GGML_UNUSED(idx);
        GGML_UNUSED(codes);
        GGML_UNUSED(norms);
        GGML_ABORT("TQ4 CUDA K encoding requires indexed-exec CUDA support");
#endif
        tq4_cuda_audit_records('K', src,
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE),
                codes, norms, nullptr, idx, src->ne[2],
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE), 0, false, ctx.stream(), op);
    } else if (kind == GGML_TQ4_CUDA_OP_KIND_V_ENCODE) {
        const ggml_tensor * src = op->src[0];
        const ggml_tensor * idx = op->src[1];
        ggml_tensor * records = op->src[2];
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
        idxexec_v1_tq4_kv_cuda_encode_args args;
        idxexec_v1_tq4_kv_cuda_encode_args_init(&args);
        args.source_type = src->type == GGML_TYPE_F16 ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.native_type = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE) == GGML_TYPE_F16
                ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.kind = IDXEXEC_V1_TQ4_CACHE_V;
        args.source = src->data;
        args.indices = static_cast<const int64_t *>(idx->data);
        args.output = static_cast<uint8_t *>(records->data);
        args.result = static_cast<int32_t *>(op->data);
        args.source_stride_dim_bytes = src->nb[0];
        args.source_stride_head_bytes = src->nb[1];
        args.source_stride_token_bytes = src->nb[2];
        args.indices_stride_bytes = idx->nb[0];
        args.output_stride_slot_bytes = records->nb[1];
        args.output_stride_head_bytes = kRecordBytes;
        args.output_stride_stream_bytes = records->nb[2];
        args.head_dim = src->ne[0];
        args.n_heads = src->ne[1];
        args.n_tokens = src->ne[2];
        args.kv_size = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE);
        args.n_streams = records->ne[2];
        args.max_embd = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_MAX_EMBD);
        args.v_transposed = tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_V_TRANSPOSED) != 0;
        args.stream = ctx.stream();
        const uint32_t status = idxexec_v1_tq4_kv_encode_cuda_v1(&args);
        if (status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("indexed-exec CUDA TQ4 V encoding failed (status=%u)", status);
        }
#else
        GGML_UNUSED(ctx);
        GGML_UNUSED(src);
        GGML_UNUSED(idx);
        GGML_UNUSED(records);
        GGML_ABORT("TQ4 CUDA V encoding requires indexed-exec CUDA support");
#endif
        tq4_cuda_audit_records('V', src,
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE),
                nullptr, nullptr, records, idx, src->ne[2],
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_KV_SIZE),
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_MAX_EMBD),
                tq4_custom_param(op, GGML_TQ4_CUDA_OP_PARAM_V_TRANSPOSED) != 0,
                ctx.stream(), op);
    } else {
        const ggml_tensor * q = op->src[0];
        const ggml_tensor * codes = op->src[1];
        const ggml_tensor * norms = op->src[2];
        const ggml_tensor * records = op->src[3];
        const ggml_tensor * mask = op->src[4];
        const ggml_tensor * query_cache_idxs = op->src[7];
#if defined(GGML_INDEXED_EXEC_TQ4_CUDA)
        idxexec_v1_tq4_kv_attention_cuda_args args;
        idxexec_v1_tq4_kv_attention_cuda_args_init(&args);
        args.query_type = q->type == GGML_TYPE_F16 ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.mask_type = mask->type == GGML_TYPE_F16 ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
        args.query = q->data;
        args.k_codes = static_cast<const uint8_t *>(codes->data);
        args.k_norms = static_cast<const uint16_t *>(norms->data);
        args.v_records = static_cast<const uint8_t *>(records->data);
        args.query_cache_indices = static_cast<const int64_t *>(query_cache_idxs->data);
        args.mask = mask->data;
        args.output = static_cast<float *>(op->data);
        std::memcpy(&args.attention_scale,
                &op->op_params[GGML_TQ4_CUDA_OP_PARAM_KQ_SCALE], sizeof(args.attention_scale));
        args.query_stride_dim_bytes = q->nb[0];
        args.query_stride_head_bytes = q->nb[1];
        args.query_stride_token_bytes = q->nb[2];
        args.k_stride_token_bytes = codes->nb[1];
        args.k_stride_head_bytes = codes->nb[2];
        args.k_stride_stream_bytes = codes->nb[3];
        args.k_norm_stride_token_bytes = norms->nb[1];
        args.k_norm_stride_head_bytes = norms->nb[2];
        args.k_norm_stride_stream_bytes = norms->nb[3];
        args.v_stride_token_bytes = records->nb[1];
        args.v_stride_head_bytes = kRecordBytes;
        args.v_stride_stream_bytes = records->nb[2];
        args.indices_stride_token_bytes = query_cache_idxs->nb[0];
        args.mask_stride_value_bytes = mask->nb[0];
        args.mask_stride_token_bytes = mask->nb[1];
        args.mask_stride_stream_bytes = mask->nb[3];
        args.output_stride_value_bytes = op->nb[0];
        args.output_stride_token_bytes = op->nb[1];
        args.head_dim = q->ne[0];
        args.value_dim = op->ne[0] / q->ne[1];
        args.n_heads = q->ne[1];
        args.n_kv_heads = codes->ne[2];
        args.n_query_tokens = q->ne[2];
        args.n_kv = codes->ne[1];
        args.cache_size = codes->view_src->ne[1];
        args.stream_base = codes->view_offs / codes->nb[3];
        args.n_streams = codes->ne[3];
        args.mask_tokens_per_stream = mask->ne[1];
        args.stream = ctx.stream();
        const uint32_t status = idxexec_v1_tq4_kv_attention_cuda_v1(&args);
        if (status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("indexed-exec CUDA TQ4 attention failed (status=%u)", status);
        }
#else
        GGML_UNUSED(ctx);
        GGML_ABORT("TQ4 CUDA attention requires indexed-exec CUDA support");
#endif
    }
    CUDA_CHECK(cudaGetLastError());
}
