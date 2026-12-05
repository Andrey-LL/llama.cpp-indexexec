#include "llama-graph.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-tq4-v-encoder.hpp"
#include "ggml-tq4-cuda.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "ggml-cpu.h"

#if defined(GGML_INDEXED_EXEC)
#include <idxexec/c_api.h>
#endif

#include <cassert>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

static float llama_moe_reduce_load_f32(const ggml_tensor * tensor,
                                       int64_t i0, int64_t i1, int64_t i2) {
    float value;
    const char * ptr = static_cast<const char *>(tensor->data) +
        i0 * tensor->nb[0] + i1 * tensor->nb[1] + i2 * tensor->nb[2];
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

static void llama_moe_reduce_store_f32(ggml_tensor * tensor,
                                       int64_t i0, int64_t i1, float value) {
    char * ptr = static_cast<char *>(tensor->data) +
        i0 * tensor->nb[0] + i1 * tensor->nb[1];
    std::memcpy(ptr, &value, sizeof(value));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((target("avx2"), noinline, optimize("fp-contract=off")))
#else
__attribute__((target("avx2"), noinline))
#endif
static void llama_moe_weighted_reduce_add_avx2(
        ggml_tensor * dst, int64_t token, int64_t begin, int64_t end) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const ggml_tensor * experts = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    const ggml_tensor * addend  = dst->src[2];
    const char * expert_token = static_cast<const char *>(experts->data) + token * experts->nb[2];
    const char * addend_token = static_cast<const char *>(addend->data) + token * addend->nb[1];
    char * dst_token = static_cast<char *>(dst->data) + token * dst->nb[1];

    const __m256 weight0 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 0, token));
    const __m256 weight1 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 1, token));
    const __m256 weight2 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 2, token));
    const __m256 weight3 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 3, token));
    const __m256 weight4 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 4, token));
    const __m256 weight5 = _mm256_set1_ps(llama_moe_reduce_load_f32(weights, 0, 5, token));
    const float * row0 = reinterpret_cast<const float *>(expert_token);
    const float * row1 = reinterpret_cast<const float *>(expert_token + experts->nb[1]);
    const float * row2 = reinterpret_cast<const float *>(expert_token + 2 * experts->nb[1]);
    const float * row3 = reinterpret_cast<const float *>(expert_token + 3 * experts->nb[1]);
    const float * row4 = reinterpret_cast<const float *>(expert_token + 4 * experts->nb[1]);
    const float * row5 = reinterpret_cast<const float *>(expert_token + 5 * experts->nb[1]);
    const float * shared_values = reinterpret_cast<const float *>(addend_token);
    float * dst_values = reinterpret_cast<float *>(dst_token);

    int64_t j = begin;
    for (; j + 8 <= end; j += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(row0 + j), weight0);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(row1 + j), weight1));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(row2 + j), weight2));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(row3 + j), weight3));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(row4 + j), weight4));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(row5 + j), weight5));
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(shared_values + j));
        _mm256_storeu_ps(dst_values + j, acc);
    }
    for (; j < end; ++j) {
        float acc = llama_moe_reduce_load_f32(experts, j, 0, token) *
                    llama_moe_reduce_load_f32(weights, 0, 0, token);
        for (int64_t e = 1; e < 6; ++e) {
            const float term = llama_moe_reduce_load_f32(experts, j, e, token) *
                               llama_moe_reduce_load_f32(weights, 0, e, token);
            acc = acc + term;
        }
        acc = acc + llama_moe_reduce_load_f32(addend, j, token, 0);
        llama_moe_reduce_store_f32(dst, j, token, acc);
    }
}
#endif

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
static void llama_moe_weighted_reduce_add_callback(
        ggml_tensor * dst, int ith, int nth, void * userdata) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    GGML_UNUSED(userdata);
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    const char * trace = std::getenv("GGML_CUDA_NEMOTRON_MOE_FUSED_REDUCE_TRACE");
    if (ith == 0 && trace && trace[0] != '0') {
        std::fprintf(stderr, "[runtime-cpu] Nemotron fused MoE reduction callback tensor=%s top_k=%lld hidden=%lld tokens=%lld\n",
                dst->name, (long long) dst->src[0]->ne[1], (long long) dst->ne[0],
                (long long) dst->ne[1]);
    } else if (ith == 0 && !logged.test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "%s: Nemotron fused MoE reduction callback active\n", __func__);
    }
    const ggml_tensor * experts = dst->src[0]; // [hidden, top_k, tokens]
    const ggml_tensor * weights = dst->src[1]; // [1, top_k, tokens], already scaled
    const ggml_tensor * addend  = dst->src[2]; // [hidden, tokens], shared expert

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 && addend->type == GGML_TYPE_F32);
    GGML_ASSERT(experts->ne[0] == dst->ne[0] && experts->ne[1] == weights->ne[1]);
    GGML_ASSERT(experts->ne[2] == dst->ne[1] && experts->ne[3] == 1);
    GGML_ASSERT(weights->ne[0] == 1 && weights->ne[2] == dst->ne[1] && weights->ne[3] == 1);
    GGML_ASSERT(addend->ne[0] == dst->ne[0] && addend->ne[1] == dst->ne[1]);
    GGML_ASSERT(addend->ne[2] == 1 && addend->ne[3] == 1);
    GGML_ASSERT(nth > 0 && ith >= 0 && ith < nth);

    const int64_t hidden = dst->ne[0];
    const int64_t tokens = dst->ne[1];
    const int64_t begin = hidden * ith / nth;
    const int64_t end = hidden * (ith + 1) / nth;

    for (int64_t t = 0; t < tokens; ++t) {
#if defined(__SSE2__)
        const bool contiguous_f32 = experts->nb[0] == sizeof(float) &&
                                    addend->nb[0] == sizeof(float) &&
                                    dst->nb[0] == sizeof(float);
        if (contiguous_f32) {
            const char * expert_token = static_cast<const char *>(experts->data) + t * experts->nb[2];
            const char * addend_token = static_cast<const char *>(addend->data) + t * addend->nb[1];
            char * dst_token = static_cast<char *>(dst->data) + t * dst->nb[1];
            if (experts->ne[1] == 6) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (ggml_cpu_has_avx2()) {
                    static std::atomic_flag avx2_logged = ATOMIC_FLAG_INIT;
                    if (ith == 0 && !avx2_logged.test_and_set(std::memory_order_relaxed)) {
                        std::fprintf(stderr, "%s: AVX2 top-k=6 path active\n", __func__);
                    }
                    llama_moe_weighted_reduce_add_avx2(dst, t, begin, end);
                    continue;
                }
#endif
                const __m128 weight0 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 0, t));
                const __m128 weight1 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 1, t));
                const __m128 weight2 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 2, t));
                const __m128 weight3 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 3, t));
                const __m128 weight4 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 4, t));
                const __m128 weight5 = _mm_set1_ps(llama_moe_reduce_load_f32(weights, 0, 5, t));
                const char * expert0_row = expert_token;
                const char * expert1_row = expert_token + experts->nb[1];
                const char * expert2_row = expert_token + 2 * experts->nb[1];
                const char * expert3_row = expert_token + 3 * experts->nb[1];
                const char * expert4_row = expert_token + 4 * experts->nb[1];
                const char * expert5_row = expert_token + 5 * experts->nb[1];
                const float * shared_values = reinterpret_cast<const float *>(addend_token);
                float * dst_values = reinterpret_cast<float *>(dst_token);

                int64_t j = begin;
                for (; j + 4 <= end; j += 4) {
                    const float * row0 = reinterpret_cast<const float *>(expert0_row);
                    const float * row1 = reinterpret_cast<const float *>(expert1_row);
                    const float * row2 = reinterpret_cast<const float *>(expert2_row);
                    const float * row3 = reinterpret_cast<const float *>(expert3_row);
                    const float * row4 = reinterpret_cast<const float *>(expert4_row);
                    const float * row5 = reinterpret_cast<const float *>(expert5_row);
                    __m128 acc = _mm_mul_ps(_mm_loadu_ps(row0 + j), weight0);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row1 + j), weight1));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row2 + j), weight2));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row3 + j), weight3));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row4 + j), weight4));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(row5 + j), weight5));
                    acc = _mm_add_ps(acc, _mm_loadu_ps(shared_values + j));
                    _mm_storeu_ps(dst_values + j, acc);
                }
                for (; j < end; ++j) {
                    float acc = llama_moe_reduce_load_f32(experts, j, 0, t) *
                                llama_moe_reduce_load_f32(weights, 0, 0, t);
                    for (int64_t e = 1; e < 6; ++e) {
                        const float term = llama_moe_reduce_load_f32(experts, j, e, t) *
                                           llama_moe_reduce_load_f32(weights, 0, e, t);
                        acc = acc + term;
                    }
                    acc = acc + llama_moe_reduce_load_f32(addend, j, t, 0);
                    llama_moe_reduce_store_f32(dst, j, t, acc);
                }
                continue;
            }
            int64_t j = begin;
            for (; j + 4 <= end; j += 4) {
                const float weight0 = llama_moe_reduce_load_f32(weights, 0, 0, t);
                const float * expert0 = reinterpret_cast<const float *>(expert_token);
                __m128 acc = _mm_mul_ps(_mm_loadu_ps(expert0 + j), _mm_set1_ps(weight0));
                for (int64_t e = 1; e < experts->ne[1]; ++e) {
                    const char * expert_row = expert_token + e * experts->nb[1];
                    const float * expert_values = reinterpret_cast<const float *>(expert_row);
                    const float weight = llama_moe_reduce_load_f32(weights, 0, e, t);
                    const __m128 term = _mm_mul_ps(_mm_loadu_ps(expert_values + j), _mm_set1_ps(weight));
                    acc = _mm_add_ps(acc, term);
                }
                const float * shared_values = reinterpret_cast<const float *>(addend_token);
                acc = _mm_add_ps(acc, _mm_loadu_ps(shared_values + j));
                float * dst_values = reinterpret_cast<float *>(dst_token);
                _mm_storeu_ps(dst_values + j, acc);
            }
            for (; j < end; ++j) {
                float acc = llama_moe_reduce_load_f32(experts, j, 0, t) *
                            llama_moe_reduce_load_f32(weights, 0, 0, t);
                for (int64_t e = 1; e < experts->ne[1]; ++e) {
                    const float term = llama_moe_reduce_load_f32(experts, j, e, t) *
                                       llama_moe_reduce_load_f32(weights, 0, e, t);
                    acc = acc + term;
                }
                acc = acc + llama_moe_reduce_load_f32(addend, j, t, 0);
                llama_moe_reduce_store_f32(dst, j, t, acc);
            }
            continue;
        }
#endif
        for (int64_t j = begin; j < end; ++j) {
            float acc = llama_moe_reduce_load_f32(experts, j, 0, t) *
                        llama_moe_reduce_load_f32(weights, 0, 0, t);
            for (int64_t e = 1; e < experts->ne[1]; ++e) {
                const float term = llama_moe_reduce_load_f32(experts, j, e, t) *
                                   llama_moe_reduce_load_f32(weights, 0, e, t);
                acc = acc + term;
            }
            acc = acc + llama_moe_reduce_load_f32(addend, j, t, 0);
            llama_moe_reduce_store_f32(dst, j, t, acc);
        }
    }
}

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention requires an f16 mask
    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

// impl

void llm_graph_input_dspark_logsnr::set_input(const llama_ubatch * ubatch) {
    // v_feat was precomputed at graph-build time and does not depend on the ubatch
    GGML_UNUSED(ubatch);
    if (feat && !v_feat.empty()) {
        GGML_ASSERT((int64_t) v_feat.size() == ggml_nelements(feat));
        ggml_backend_tensor_set(feat, v_feat.data(), 0, ggml_nbytes(feat));
    }
}

bool llm_graph_input_dspark_logsnr::can_reuse(const llm_graph_params & params) {
    // v_feat is a function of n_tokens and n_seqs_unq, both already checked by
    // llm_graph_params::allow_reuse, and of min/max_log_snr, fixed per model
    return feat && feat->ne[1] == params.ubatch.n_tokens;
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(h));
    }

    // TODO: extend llama_ubatch to differentiate between token embeddings and hidden states
    //       for now, we assume that the hidden state is always provided as an embedding
    //       ref: https://github.com/ggml-org/llama.cpp/pull/23643
    if (ubatch->embd) {
        GGML_ASSERT(n_embd == h->ne[0]);

        ggml_backend_tensor_set(h, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(h));
    }
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (h      && h->ne[1]      == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            const float pos = ubatch->pos[i];
            attn_scale_data[i] = std::log(
                std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
            ) * f_attn_temp_scale + 1.0;
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL)) // qwen3 reranking & embedding models use last token
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input_rs(const llama_memory_recurrent_context * mctx_cur, const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx_cur->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx_cur->s_copy(i);
        }
    }

    if (s_write_rows) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_write_rows->buffer));
        int64_t * data = (int64_t *) s_write_rows->data;

        // destination cache row of (snapshot slot s, seq i) = s*mem_size + head + i,
        // matching the strided-cpy destination of the legacy gathered path
        const uint32_t mem_size = mctx_cur->get_size();
        const uint32_t rs_head  = mctx_cur->get_head();
        const int64_t  n_seqs   = ubatch->n_seqs;

        for (int64_t r = 0; r < s_write_rows->ne[0]; ++r) {
            data[r] = (r / n_seqs) * (int64_t) mem_size + (int64_t) rs_head + (r % n_seqs);
        }
    }
}

bool llm_graph_input_rs::can_reuse_rs(const llama_memory_recurrent_context * mctx_cur, const llm_graph_params & params) {
    bool res = true;

    res &= s_copy->ne[0] == mctx_cur->get_n_rs();

    res &= s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= s_copy_extra->ne[0] == mctx_cur->get_n_rs() - params.ubatch.n_seqs;

    if (s_write_rows) {
        res &= s_write_rows->ne[0] ==
            std::min<int64_t>(params.ubatch.n_seq_tokens, s_write_K) * params.ubatch.n_seqs;
    }

    res &= head == mctx_cur->get_head();
    res &= rs_z == mctx_cur->get_rs_z();
    res &= rs_inplace == (params.ubatch.n_seq_tokens == 1 &&
        mctx_cur->rs_inplace_ok(params.ubatch.n_seqs));

    return res;
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    set_input_rs(mctx, ubatch);
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    return can_reuse_rs(mctx, params);
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = ubatch->n_tokens;
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (cparams.causal_attn && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    GGML_ASSERT(self_kq_mask);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));
    if (self_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    } else {
        fill_mask((float       *) self_kq_mask->data, ggml_nelements(self_kq_mask), 0, LLAMA_SWA_TYPE_NONE);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_kq_mask_swa);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
        if (self_kq_mask_swa->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        } else {
            fill_mask((float       *) self_kq_mask_swa->data, ggml_nelements(self_kq_mask_swa), hparams.n_swa, hparams.swa_type);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);
    mctx->set_input_v_idxs(self_v_idxs, ubatch);

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->set_input_v_rot(self_v_rot);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_kq_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(self_kq_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    mctx->get_mla()->set_input_kq_mask(self_kq_mask_mla, ubatch, cparams.causal_attn);

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_kq_mask(self_kq_mask_lid, ubatch, cparams.causal_attn);

    mctx->get_lid()->set_input_k_rot(self_k_rot_lid);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(self_kq_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_kq_mask(self_kq_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (self_v_rot && self_v_rot->buffer) {
        mctx->get_base()->set_input_v_rot(self_v_rot);
    }

    if (self_k_rot_swa && self_k_rot_swa->buffer) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }

    if (self_v_rot_swa && self_v_rot_swa->buffer) {
        mctx->get_swa()->set_input_v_rot(self_v_rot_swa);
    }
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_k_rot && self_k_rot->buffer) {
        mctx->get_base()->set_input_k_rot(self_k_rot);
    }

    if (self_k_rot_swa && self_k_rot_swa->buffer) {
        mctx->get_swa()->set_input_k_rot(self_k_rot_swa);
    }
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_kq_mask_swa && self_kq_mask_swa->buffer) {
        res &= can_reuse_kq_mask(self_kq_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") != 0 && cparams.flash_attn) || (strcmp(name, "lid") == 0 && cparams.fused_lid) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_kq_mask && self_kq_mask->buffer) {
        mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
    }

    if (self_k_rot) {
        mctx->set_input_k_rot(self_k_rot);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);

    if (inp_csa.k_rot && inp_csa.k_rot->buffer) {
        mctx->get_csa()->set_input_k_rot(inp_csa.k_rot);
    }

    if (inp_hca.k_rot && inp_hca.k_rot->buffer) {
        mctx->get_hca()->set_input_k_rot(inp_hca.k_rot);
    }

    if (inp_lid.k_rot && inp_lid.k_rot->buffer) {
        mctx->get_lid()->set_input_k_rot(inp_lid.k_rot);
    }
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_kq_mask && inp_raw->self_kq_mask->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_kq_mask, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_kq_mask);

    const int64_t n_enc    = cross_kq_mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_kq_mask->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_kq_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_kq_mask->data);
    } else {
        fill_mask((float *) cross_kq_mask->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    if (inp_attn->self_k_rot) {
        mctx->get_attn()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        mctx->get_attn()->set_input_v_rot(inp_attn->self_v_rot);
    }

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->can_reuse_rs(mctx->get_recr(), params);

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->can_reuse_rs(mctx->get_recr(), params);

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_kq_mask && inp_attn->self_kq_mask->buffer) {
        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_kq_mask_swa && inp_attn->self_kq_mask_swa->buffer) {
        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
    }

    if (inp_attn->self_k_rot) {
        attn_ctx->get_base()->set_input_k_rot(inp_attn->self_k_rot);
    }

    if (inp_attn->self_v_rot) {
        attn_ctx->get_base()->set_input_v_rot(inp_attn->self_v_rot);
    }

    if (inp_attn->self_k_rot_swa) {
        attn_ctx->get_swa()->set_input_k_rot(inp_attn->self_k_rot_swa);
    }

    if (inp_attn->self_v_rot_swa) {
        attn_ctx->get_swa()->set_input_v_rot(inp_attn->self_v_rot_swa);
    }

    inp_rs->set_input_rs(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_kq_mask(inp_attn->self_kq_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->can_reuse_rs(mctx->get_recr(), params);

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();

    buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false));

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size(); ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    for (auto * tensor : t_sampled) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_probs) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_sampled_logits) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto * tensor : t_candidates) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    arch             (params.arch),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (cparams.warmup ? hparams.n_expert : hparams.n_expert_used),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    hadamard_rotations(params.hadamard_rotations),
    hadamard_inverses (params.hadamard_inverses),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s) const {
    ggml_tensor * cur_mm = cur;
    if (hadamard_rotations) {
        const auto it = hadamard_rotations->find(w);
        if (it != hadamard_rotations->end()) {
            const auto & t = it->second;
            // another folded weight on this same activation already built the transform
            const auto memo_key = std::make_pair((const ggml_tensor *) cur, (const ggml_tensor *) t.rot);
            const auto memo_it  = hadamard_memo.find(memo_key);
            if (memo_it != hadamard_memo.end()) {
                cur_mm = memo_it->second;
            } else {
            if (t.perm_rep > 1) {
                // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
                ggml_tensor * x = ggml_is_contiguous(cur_mm) ? cur_mm : ggml_cont(ctx0, cur_mm);
                const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
                x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
                x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
                cur_mm = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
            }
            if (t.signs) {
                cur_mm = ggml_mul(ctx0, cur_mm, t.signs);
            }
            cur_mm = llama_mul_mat_hadamard(ctx0, cur_mm, t.rot);
            hadamard_memo[memo_key] = cur_mm;
            }
        }
    }

    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur_mm);

    if (w_s) {
        res = ggml_mul(ctx0, res, w_s);
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_lora_branch(
          const char  * name,
          ggml_tensor * cur) const {
    ggml_tensor * res = nullptr;

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight_named(name);
        if (lw == nullptr) {
            continue;
        }

        const float scale = lw->get_scale(lora.first->alpha, lora.second);
        ggml_tensor * branch = ggml_mul_mat(ctx0, lw->b, ggml_mul_mat(ctx0, lw->a, cur));
        branch = ggml_scale(ctx0, branch, scale);
        res = res ? ggml_add(ctx0, res, branch) : branch;
    }

    return res;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * w_s) const {
    ggml_tensor * cur_mm = cur;
    if (hadamard_rotations) {
        const auto it = hadamard_rotations->find(w);
        if (it != hadamard_rotations->end()) {
            const auto & t = it->second;
            // another folded weight on this same activation already built the transform
            const auto memo_key = std::make_pair((const ggml_tensor *) cur, (const ggml_tensor *) t.rot);
            const auto memo_it  = hadamard_memo.find(memo_key);
            if (memo_it != hadamard_memo.end()) {
                cur_mm = memo_it->second;
            } else {
            if (t.perm_rep > 1) {
                // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
                ggml_tensor * x = ggml_is_contiguous(cur_mm) ? cur_mm : ggml_cont(ctx0, cur_mm);
                const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
                x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
                x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
                cur_mm = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
            }
            if (t.signs) {
                cur_mm = ggml_mul(ctx0, cur_mm, t.signs);
            }
            cur_mm = llama_mul_mat_hadamard(ctx0, cur_mm, t.rot);
            hadamard_memo[memo_key] = cur_mm;
            }
        }
    }

    ggml_tensor * res = ggml_mul_mat_id(ctx0, w, cur_mm, ids);

    if (w_s) {
        const int64_t n_expert = w_s->ne[0];
        const int64_t n_tokens = cur->ne[2];
        ggml_tensor * s = ggml_reshape_3d(ctx0, w_s, 1, n_expert, 1);
        s = ggml_repeat_4d(ctx0, s, 1, n_expert, n_tokens, 1);
        s = ggml_get_rows(ctx0, s, ids);
        res = ggml_mul(ctx0, res, s);
    }
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il,
             ggml_tensor * q_norm_in,
             ggml_tensor * k_norm_in,
             ggml_tensor * v_norm_in) const {
    const int64_t n_embd_q  = n_embd_head * n_head;
    const int64_t n_embd_kv = n_embd_head * n_head_kv;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        GGML_ASSERT(q_norm_in == nullptr && k_norm_in == nullptr && v_norm_in == nullptr);
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur, layer.wqkv_s);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        Qcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head,    n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1], 0);
        Kcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q));
        Vcur = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tokens,
            ggml_row_size(qkv->type, n_embd_head), qkv->nb[1],
            ggml_row_size(qkv->type, n_embd_q + n_embd_kv));
    } else {
        // separate Q/K/V path
        ggml_tensor * q_input = q_norm_in ? build_norm(cur, q_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
        ggml_tensor * k_input = k_norm_in ? build_norm(cur, k_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
        ggml_tensor * v_input = v_norm_in ? build_norm(cur, v_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
        Qcur = build_lora_mm(layer.wq, q_input, layer.wq_s);
        cb(Qcur, "Qcur", il);
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            cb(Qcur, "Qcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, k_input, layer.wk_s);
        cb(Kcur, "Kcur", il);
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            cb(Kcur, "Kcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, v_input, layer.wv_s);
        cb(Vcur, "Vcur", il);
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            cb(Vcur, "Vcur", il);
        }
        if (hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    }

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il,
         ggml_tensor * up_norm_in,
         ggml_tensor * gate_norm_in,
         ggml_tensor * down_norm_in) const {
    // NVFP4 support is currently restricted to
    // 1) LORA absence (*_s would be applied after LORA residual, which is incorrect)
    // 2) bias absense (*_s would be applied after bias addition, which is incorrect)
    // TODO: disambiguate LLM-architectural scales (which use *_s) from NVFP4 scale_2 (which also uses *_s currently)
    auto has_lora = [this](ggml_tensor * w) {
        if (!w) {
            return false;
        }
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return false;
    };

    GGML_ASSERT(!up_s   || !up_b   || !up   || up->type   != GGML_TYPE_NVFP4);
    GGML_ASSERT(!gate_s || !gate_b || !gate || gate->type != GGML_TYPE_NVFP4);
    GGML_ASSERT(!down_s || !down_b || !down || down->type != GGML_TYPE_NVFP4);
    GGML_ASSERT(!up_s   || !up   || up->type   != GGML_TYPE_NVFP4 || !has_lora(up));
    GGML_ASSERT(!gate_s || !gate || gate->type != GGML_TYPE_NVFP4 || !has_lora(gate));
    GGML_ASSERT(!down_s || !down || down->type != GGML_TYPE_NVFP4 || !has_lora(down));

    ggml_tensor * up_input = up_norm_in ? build_norm(cur, up_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
    ggml_tensor * tmp = up ? build_lora_mm(up, up_input) : up_input;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    ggml_tensor * gate_input = gate_norm_in
                            ? build_norm(tmp, gate_norm_in, nullptr, LLM_NORM_RMS, il) : tmp;
                    cur = build_lora_mm(gate, gate_input);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    ggml_tensor * gate_input = gate_norm_in
                            ? build_norm(cur, gate_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
                    cur = build_lora_mm(gate, gate_input);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                        cb(tmp, "ffn_up_clamped", il);

                        if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 ||
                                (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_clamp(ctx0, cur, -INFINITY, limit);
                            cb(cur, "ffn_gate_clamped", il);
                            cur = ggml_swiglu_split(ctx0, cur, tmp);
                        } else {
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        ggml_tensor * down_input = down_norm_in
                ? build_norm(cur, down_norm_in, nullptr, LLM_NORM_RMS, il) : cur;
        cur = build_lora_mm(down, down_input);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * moe_post_add) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        up_exps_s,
        gate_exps_s,
        down_exps_s,
        selected_experts_in,
        moe_post_add
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * up_exps_s,
         ggml_tensor * gate_exps_s,
         ggml_tensor * down_exps_s,
         ggml_tensor * selected_experts_in,
         ggml_tensor * moe_post_add) const {
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    // Experimental training-free expert reduction for the Qwen3.5 MoE route.
    // Execute top-k1 experts, but normalize their weights by the probability
    // mass of top-k2. This is intentionally opt-in and does not alter GGUF.
    static const char * k1_env = std::getenv("LLAMA_MOE_K1");
    static const char * k2_env = std::getenv("LLAMA_MOE_K2");
    static const auto parse_route_width = [](const char * value) {
        if (value == nullptr) {
            return int64_t(0);
        }
        char * end = nullptr;
        const int64_t parsed = std::strtoll(value, &end, 10);
        GGML_ASSERT(end != value && end != nullptr && *end == '\0');
        return parsed;
    };
    static const int64_t requested_k1 = parse_route_width(k1_env);
    static const int64_t requested_k2 = parse_route_width(k2_env);
    const bool k1k2_requested = k1_env != nullptr || k2_env != nullptr;
    bool k1k2_active = false;

    GGML_ASSERT(!k1k2_requested || (k1_env != nullptr && k2_env != nullptr));
    if (k1k2_requested) {
        GGML_ASSERT(arch == LLM_ARCH_QWEN35MOE);
        GGML_ASSERT(requested_k1 > 0 && requested_k1 < hparams.n_expert_used);
        GGML_ASSERT(requested_k2 > requested_k1 && requested_k2 <= n_expert);

        // Keep model warmup at its original route width. The regular graph
        // applies k1/k2 to both prompt batches and single-token decode.
        if (!cparams.warmup && n_expert_used == hparams.n_expert_used) {
            GGML_ASSERT(gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX);
            GGML_ASSERT(norm_w);
            GGML_ASSERT(exp_probs_b == nullptr);
            GGML_ASSERT(hparams.n_expert_groups <= 1);
            GGML_ASSERT(selected_experts_in == nullptr);
            n_expert_used = requested_k1;
            k1k2_active = true;

            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                LLAMA_LOG_INFO("%s: experimental MoE route enabled: execute top-%lld, normalize by top-%lld mass\n",
                        __func__, (long long) requested_k1, (long long) requested_k2);
            }
        }
    }

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        }
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        ggml_tensor * norm_weights = weights;
        int64_t n_norm_weights = n_expert_used;

        if (k1k2_active) {
            ggml_tensor * reference_experts = ggml_argsort_top_k(ctx0, selection_probs, requested_k2);
            cb(reference_experts, "ffn_moe_reference_topk", il);
            norm_weights = ggml_get_rows(ctx0, probs, reference_experts);
            n_norm_weights = requested_k2;
        }

        if (k1k2_active) {
            norm_weights = ggml_reshape_2d(ctx0, norm_weights, n_norm_weights, n_tokens);
        }

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, norm_weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        // Avoid division by zero, clamp to smallest number representable by F16
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * up = nullptr;
    ggml_tensor * experts = nullptr;

    if (gate_up_exps) {
        // merged gate_up path: one mul_mat_id, then split into gate and up views
        ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, selected_experts, up_exps_s); // [n_ff*2, n_expert_used, n_tokens]
        cb(gate_up, "ffn_moe_gate_up", il);

        if (up_exps_s) {
            cb(gate_up, "ffn_moe_gate_up_scaled", il);
        }

        if (gate_up_exps_b) {
            gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, selected_experts);
            cb(gate_up, "ffn_moe_gate_up_biased", il);
        }

        const int64_t n_ff = gate_up->ne[0] / 2;
        cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
        cb(cur, "ffn_moe_gate", il);
        up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
        cb(up, "ffn_moe_up", il);
    } else {
        // separate gate and up path
        up = build_lora_mm_id(up_exps, cur, selected_experts, up_exps_s); // [n_ff, n_expert_used, n_tokens]
        cb(up, "ffn_moe_up", il);

        if (up_exps_s) {
            cb(up, "ffn_moe_up_scaled", il);
        }

        if (up_exps_b) {
            up = ggml_add_id(ctx0, up, up_exps_b, selected_experts);
            cb(up, "ffn_moe_up_biased", il);
        }

        if (gate_exps) {
            cur = build_lora_mm_id(gate_exps, cur, selected_experts, gate_exps_s); // [n_ff, n_expert_used, n_tokens]
            cb(cur, "ffn_moe_gate", il);
        } else {
            cur = up;
        }

        if (gate_exps_s) {
            cb(cur, "ffn_moe_gate_scaled", il);
        }

        if (gate_exps_b) {
            cur = ggml_add_id(ctx0, cur, gate_exps_b, selected_experts);
            cb(cur, "ffn_moe_gate_biased", il);
        }
    }

    const bool has_gate = gate_exps || gate_up_exps;

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate_exps) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_exp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        up = ggml_clamp(ctx0, up, -limit, limit);
                        cb(up, "ffn_moe_up_clamped", il);

                        if (arch == LLM_ARCH_DEEPSEEK4 || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_clamp(ctx0, cur, -INFINITY, limit);
                            cb(cur, "ffn_moe_gate_clamped", il);
                            cur = ggml_swiglu_split(ctx0, cur, up);
                        } else {
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_moe_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_moe_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, up);
                        }
                        cb(cur, "ffn_moe_swiglu_limited", il);
                        break;
                    }
                }
            }

            if (has_gate) {
                cur = ggml_swiglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_moe_silu", il);
            } break;
        case LLM_FFN_SITU:
            {
                // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                GGML_ASSERT(has_gate);
                const float beta = hparams.situ_beta;
                const float lb   = hparams.situ_linear_beta;

                ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                if (lb > 0.0f) {
                    up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                }
                cur = ggml_mul(ctx0, act, up);
                cb(cur, "ffn_moe_situ", il);
            } break;
        case LLM_FFN_GELU:
            if (has_gate) {
                cur = ggml_geglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_moe_gelu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            {
                // TODO: move to hparams?
                constexpr float alpha = 1.702f;
                constexpr float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                cb(cur, "ffn_moe_swiglu_oai", il);
            } break;
        case LLM_FFN_RELU:
            if (has_gate) {
                cur = ggml_reglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_reglu", il);
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_moe_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            if (has_gate) {
                // TODO: add support for gated squared relu
                GGML_ABORT("fatal error: gated squared relu not implemented");
            } else {
                cur = ggml_relu(ctx0, cur);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_moe_relu_sqr", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    experts = build_lora_mm_id(down_exps, cur, selected_experts, down_exps_s); // [n_embd, n_expert_used, n_tokens]
    cb(experts, "ffn_moe_down", il);

    if (down_exps_s) {
        cb(experts, "ffn_moe_down_scaled", il);
    }

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    if (moe_post_add != nullptr) {
        GGML_ASSERT(!weight_before_ffn);
        GGML_ASSERT(experts->type == GGML_TYPE_F32);
        GGML_ASSERT(weights->type == GGML_TYPE_F32);
        GGML_ASSERT(moe_post_add->type == GGML_TYPE_F32);
        GGML_ASSERT(experts->ne[0] == n_embd && experts->ne[1] == weights->ne[1]);
        GGML_ASSERT(experts->ne[2] == n_tokens);
        GGML_ASSERT(weights->ne[0] == 1);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        GGML_ASSERT(moe_post_add->ne[0] == n_embd && moe_post_add->ne[1] == n_tokens);

        ggml_tensor * args[] = { experts, weights, moe_post_add };
        ggml_tensor * result = ggml_custom_4d(ctx0, GGML_TYPE_F32,
                n_embd, n_tokens, 1, 1,
                args, sizeof(args) / sizeof(args[0]),
                &llama_moe_weighted_reduce_add_callback,
                GGML_N_TASKS_MAX, nullptr);
        cb(result, "ffn_moe_weighted_reduce_add", il);
        ggml_build_forward_expand(gf, result);
        return result;
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // During warmup, cap graph aggregation at the model's normal route width.
    // In the experimental k1/k2 path, aggregate only the experts actually run.
    const int64_t n_expert_aggregate = k1k2_active ? n_expert_used : hparams.n_expert_used;

    // order the views before the adds
    for (int64_t i = 0; i < n_expert_aggregate; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    // note: warmup is explicitly capped at hparams.n_expert_used
    //       to avoid potentially a large number of add nodes during warmup
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14753
    ggml_tensor * moe_out = cur_experts[0];

    for (int64_t i = 1; i < n_expert_aggregate; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_aggregate == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp->tokens, "inp_tokens", -1);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

    // select one of the 2 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 2> inps;

    // token embeddings path (ubatch.token != nullptr)
    {
        auto & cur = inps[0];

        cur = ggml_get_rows(ctx0, tok_embd, inp->tokens);

        // a Hadamard-latent embedding table stores rotated rows; restore the
        // primal basis right after the lookup: h = s * (H z)
        if (hadamard_inverses) {
            const auto it = hadamard_inverses->find(tok_embd);
            if (it != hadamard_inverses->end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, inp->tokens)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }
    }

    // vector embeddings path (ubatch.embd != nullptr)
    {
        auto & cur = inps[1];

        cur = inp->embd;
    }

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.token ? 0 : 1);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // For Granite architecture
    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    if (hparams.f_embedding_scale != 0.0f && (ubatch.token || hparams.n_deepstack_layers == 0)) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd());

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "attn_scale");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
               float   kq_scale,
                 int   il) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = k->ne[3];

    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[3]/n_stream, 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && kq_b == nullptr;
    if (use_flash_attn) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        cb(kq, "kq", il);

        // note: this op tends to require high floating point range
        //       while for some models F16 is enough, for others it is not, so we default to F32 here
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        if (arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        if (kq_b) {
            kq = ggml_add(ctx0, kq, kq_b);
            cb(kq, "kq_plus_kq_b", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cb(kqv, "kqv", il);

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = ggml_mul_mat(ctx0, v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the number of KV values is equal to the number of tokens in the batch
    inp->self_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
    ggml_set_input(inp->self_kq_mask);

    inp->self_kq_mask_cnv = inp->self_kq_mask;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp->self_kq_mask_swa);

        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    } else {
        inp->self_kq_mask_swa     = nullptr;
        inp->self_kq_mask_swa_cnv = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    inp->self_k_rot = mctx_cur->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->build_input_v_rot(ctx0);

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

// Record the integer query representation actually consumed by the direct TQ4
// QK path. This is opt-in and restricted to multi-token prefill; no float query
// activation is written to disk.
static void llama_tq4_audit_query_record(
        int layer, int64_t query_token, int64_t n_query_tokens, int64_t head,
        const int8_t * codes, float scale) {
    struct config {
        std::string path;
        long long max_token;
    };
    static const config cfg = [] {
        config value{};
        const char * path = std::getenv("LLAMA_TQ4_QUERY_AUDIT_PATH");
        const char * max_token_env = std::getenv("LLAMA_TQ4_QUERY_AUDIT_MAX_TOKEN");
        if (path != nullptr) value.path = path;
        if (max_token_env != nullptr) {
            char * end = nullptr;
            value.max_token = std::strtoll(max_token_env, &end, 10);
            if (end == max_token_env || *end != '\0') value.max_token = 0;
        }
        return value;
    }();
    if (cfg.path.empty() || cfg.max_token <= 0 || n_query_tokens <= 1 ||
            query_token < 0 || query_token >= cfg.max_token) return;

    static std::mutex mutex;
    static FILE * file = nullptr;
    static std::string opened_path;
    static bool open_failed = false;
    std::lock_guard<std::mutex> lock(mutex);
    if (file == nullptr && !open_failed) {
        file = std::fopen(cfg.path.c_str(), "wb");
        if (file == nullptr) {
            open_failed = true;
            std::fprintf(stderr, "TQ4_QUERY_AUDIT_ERROR unable to open output\n");
            return;
        }
        opened_path = cfg.path;
        std::fprintf(file, "TQ4QUERYAUDITv1\n");
    }
    if (file == nullptr || opened_path != cfg.path) return;

    uint32_t scale_bits;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    std::fprintf(file, "Q %d %lld %lld %08x ", layer,
            static_cast<long long>(query_token), static_cast<long long>(head), scale_bits);
    for (size_t i = 0; i < turboquant_kv::kDim; ++i) {
        std::fprintf(file, "%02x", unsigned(static_cast<uint8_t>(codes[i])));
    }
    std::fputc('\n', file);
}

static void llama_tq4_prepare_query_head(
        const ggml_tensor * q,
        int64_t head,
        int64_t query_token,
        int layer,
        int8_t q_even_odd[turboquant_kv::kDim],
        float & scale,
        float attention_scale) {
#if defined(GGML_INDEXED_EXEC)
    const uint32_t input_type = q->type == GGML_TYPE_F16
            ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
    const size_t scalar_bytes = input_type == IDXEXEC_V1_SCALAR_F16 ? 2u : sizeof(float);
    const auto * q_data = static_cast<const uint8_t *>(q->data);
    const uint8_t * query = q_data + query_token * q->nb[2] + head * q->nb[1];
    idxexec_v1_tq4_query_prepare_args args;
    idxexec_v1_tq4_query_prepare_args_init(&args);
    args.input_type = input_type;
    args.input = query;
    args.input_bytes = uint64_t(q->ne[0] - 1) * uint64_t(q->nb[0]) + scalar_bytes;
    args.input_stride_bytes = uint64_t(q->nb[0]);
    args.head_dim = uint64_t(q->ne[0]);
    args.attention_scale = attention_scale;
    args.output_codes = q_even_odd;
    args.output_code_bytes = turboquant_kv::kDim;
    args.output_scale = &scale;
    const uint32_t status = idxexec_v1_tq4_query_prepare_v1(&args);
    if (status != IDXEXEC_V1_SUCCESS) {
        GGML_ABORT("indexed-exec TQ4 query preparation failed (status=%u)", status);
    }
    llama_tq4_audit_query_record(layer, query_token, q->ne[2], head,
            q_even_odd, scale);
#else
    GGML_UNUSED(q);
    GGML_UNUSED(head);
    GGML_UNUSED(query_token);
    GGML_UNUSED(layer);
    GGML_UNUSED(q_even_odd);
    GGML_UNUSED(scale);
    GGML_UNUSED(attention_scale);
    GGML_ABORT("TQ4 direct attention requires indexed-exec cache kernels");
#endif
}

#if defined(GGML_INDEXED_EXEC)
constexpr size_t LLAMA_TQ4_QK_TILE = 32;

static std::once_flag llama_tq4_operation_plan_once;
static idxexec_v1_plan * llama_tq4_operation_plan = nullptr;
static uint32_t llama_tq4_operation_plan_status = IDXEXEC_V1_INTERNAL_ERROR;

static const idxexec_v1_plan * llama_tq4_get_operation_plan() {
    std::call_once(llama_tq4_operation_plan_once, [] {
        idxexec_v1_operation_desc operation;
        idxexec_v1_operation_desc_init(&operation);
        operation.shape = {4, LLAMA_TQ4_QK_TILE, turboquant_kv::kDim};
        operation.weight_domain = IDXEXEC_V1_WEIGHT_INDEXED_CODEBOOK;
        operation.codebook_size = 16;
        operation.weight_quantization = {IDXEXEC_V1_QUANT_TURBOQUANT_TQ4_128_V1,
                1, turboquant_kv::kDim, 4, IDXEXEC_V1_ROUNDING_RNE};
        operation.weight_encoding = IDXEXEC_V1_ENCODING_INDEXED_U4;
        operation.weight_index_bits = 4;
        operation.activation_domain = IDXEXEC_V1_ACTIVATION_SIGNED_Q8;
        operation.activation_encoding = IDXEXEC_V1_ACTIVATION_DENSE_I8;
        operation.activation_code_type = IDXEXEC_V1_SCALAR_I8;
        operation.activation_quantization.scheme = IDXEXEC_V1_QUANT_PREQUANTIZED;
        operation.activation_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, turboquant_kv::kDim};
        operation.weight_scale = {IDXEXEC_V1_SCALAR_F32,
                IDXEXEC_V1_SCALE_REDUCTION_K, turboquant_kv::kDim};
        operation.integer_dot_items = turboquant_kv::kDim;
        operation.scale_application = IDXEXEC_V1_SCALE_NESTED_FP32_FMA;
        operation.accumulator_type = IDXEXEC_V1_ACCUMULATOR_FP32;
        operation.accumulate_into_output = 0;
        operation.require_exact_integer_dot = 1;
        operation.require_fp32_fma_order = 1;
        operation.allow_reassociation = 0;
        operation.routing_kind = IDXEXEC_V1_ROUTING_DENSE;

        idxexec_v1_target target;
        idxexec_v1_target_init(&target);
        target.backend = IDXEXEC_V1_BACKEND_CPU;
        llama_tq4_operation_plan_status = idxexec_v1_compile(
                &operation, &target, nullptr, &llama_tq4_operation_plan);
        if (llama_tq4_operation_plan_status != IDXEXEC_V1_SUCCESS) {
            std::fprintf(stderr, "[tq4-operation-desc] compile failed status=%u\n",
                    unsigned(llama_tq4_operation_plan_status));
            return;
        }
        idxexec_v1_plan_info info{};
        info.struct_size = sizeof(info);
        idxexec_v1_plan_get_info(llama_tq4_operation_plan, &info);
        std::fprintf(stderr, "[tq4-operation-desc] selected kernel=%s backend=cpu\n",
                info.kernel_id ? info.kernel_id : "(null)");
    });
    return llama_tq4_operation_plan_status == IDXEXEC_V1_SUCCESS
            ? llama_tq4_operation_plan : nullptr;
}

static bool llama_tq4_prepare_operation_weights(
        const idxexec_v1_plan * plan,
        const ggml_tensor * codes,
        const uint8_t * codes_data,
        int64_t kv_head,
        int64_t tile,
        int64_t tile_count,
        std::array<uint8_t, LLAMA_TQ4_QK_TILE * (turboquant_kv::kDim / 2)> & tail_codes,
        const std::array<float, LLAMA_TQ4_QK_TILE> & unit_scales,
        idxexec_v1_prepared_weights ** prepared) {
    if (!prepared || tile_count <= 0 || tile_count > int64_t(LLAMA_TQ4_QK_TILE) ||
        codes->ne[0] != int64_t(turboquant_kv::kDim / 2) || codes->nb[0] != 1 ||
        codes->nb[1] < int64_t(turboquant_kv::kDim / 2)) {
        return false;
    }
    constexpr size_t packed_row_bytes = turboquant_kv::kDim / 2;
    const bool padded = tile_count < int64_t(LLAMA_TQ4_QK_TILE);
    const uint8_t * tile_data = codes_data + kv_head * codes->nb[2] + tile * codes->nb[1];
    size_t row_stride = size_t(codes->nb[1]);
    size_t view_bytes = (LLAMA_TQ4_QK_TILE - 1) * row_stride + packed_row_bytes;
    if (padded) {
        tail_codes.fill(0);
        for (int64_t row = 0; row < tile_count; ++row) {
            std::memcpy(tail_codes.data() + size_t(row) * packed_row_bytes,
                    tile_data + row * codes->nb[1], packed_row_bytes);
        }
        tile_data = tail_codes.data();
        row_stride = packed_row_bytes;
        view_bytes = tail_codes.size();
    }

    idxexec_v1_weight_inputs weights;
    idxexec_v1_weight_inputs_init(&weights);
    weights.codes.data = tile_data;
    weights.codes.bytes = view_bytes;
    weights.codes.type = IDXEXEC_V1_SCALAR_U8;
    weights.codes.memory = IDXEXEC_V1_MEMORY_HOST;
    weights.codes.rank = 3;
    weights.codes.extent[0] = 1;
    weights.codes.extent[1] = LLAMA_TQ4_QK_TILE;
    weights.codes.extent[2] = packed_row_bytes;
    weights.codes.stride_bytes[1] = row_stride;
    weights.codes.stride_bytes[2] = 1;
    weights.scales.data = unit_scales.data();
    weights.scales.bytes = sizeof(unit_scales);
    weights.scales.type = IDXEXEC_V1_SCALAR_F32;
    weights.scales.memory = IDXEXEC_V1_MEMORY_HOST;
    weights.scales.rank = 3;
    weights.scales.extent[0] = 1;
    weights.scales.extent[1] = LLAMA_TQ4_QK_TILE;
    weights.scales.extent[2] = 1;
    weights.scales.stride_bytes[1] = sizeof(float);
    weights.scales.stride_bytes[2] = sizeof(float);
    idxexec_v1_prepared_weights_destroy(*prepared);
    *prepared = nullptr;
    return idxexec_v1_prepare_weights(plan, &weights, nullptr, prepared) == IDXEXEC_V1_SUCCESS;
}

static bool llama_tq4_prepare_operation_activations(
        const idxexec_v1_plan * plan,
        const idxexec_v1_prepared_weights * weights,
        const int8_t q_even_odd[4][turboquant_kv::kDim],
        const std::array<float, 4> & unit_scales,
        const idxexec_v1_workspace & workspace,
        std::array<int8_t, 4 * turboquant_kv::kDim> * row_major,
        idxexec_v1_prepared_activations ** prepared) {
    if (!row_major || !prepared) return false;
    for (size_t head = 0; head < 4; ++head) {
        for (size_t group = 0; group < 4; ++group) {
            for (size_t pair = 0; pair < 16; ++pair) {
                (*row_major)[head * turboquant_kv::kDim + group * 32 + pair * 2] =
                        q_even_odd[head][group * 32 + pair];
                (*row_major)[head * turboquant_kv::kDim + group * 32 + pair * 2 + 1] =
                        q_even_odd[head][group * 32 + 16 + pair];
            }
        }
    }
    idxexec_v1_activation_inputs activations;
    idxexec_v1_activation_inputs_init(&activations);
    activations.codes.data = row_major->data();
    activations.codes.bytes = row_major->size();
    activations.codes.type = IDXEXEC_V1_SCALAR_I8;
    activations.codes.memory = IDXEXEC_V1_MEMORY_HOST;
    activations.codes.rank = 2;
    activations.codes.extent[0] = 4;
    activations.codes.extent[1] = turboquant_kv::kDim;
    activations.codes.stride_bytes[0] = turboquant_kv::kDim;
    activations.codes.stride_bytes[1] = 1;
    activations.scales.data = unit_scales.data();
    activations.scales.bytes = sizeof(unit_scales);
    activations.scales.type = IDXEXEC_V1_SCALAR_F32;
    activations.scales.memory = IDXEXEC_V1_MEMORY_HOST;
    activations.scales.rank = 2;
    activations.scales.extent[0] = 4;
    activations.scales.extent[1] = 1;
    activations.scales.stride_bytes[0] = sizeof(float);
    activations.scales.stride_bytes[1] = sizeof(float);
    return idxexec_v1_prepare_activations(plan, weights, &activations,
            &workspace, nullptr, prepared) == IDXEXEC_V1_SUCCESS;
}
#endif

#if defined(GGML_INDEXED_EXEC)
static constexpr size_t LLAMA_TQ4_V_RECORD_BYTES = IDXEXEC_V1_TQ4_KV_RECORD_BYTES;
#else
static constexpr size_t LLAMA_TQ4_V_RECORD_BYTES = 66;
#endif

#if defined(GGML_INDEXED_EXEC)
static uint32_t llama_tq4_direct_softmax_mode() {
    const char * setting = std::getenv("LLAMA_TQ4_DIRECT_SOFTMAX_AVX2");
    if (!setting || std::strcmp(setting, "1") != 0) return IDXEXEC_V1_TQ4_SOFTMAX_EXACT;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return IDXEXEC_V1_TQ4_SOFTMAX_FAST_APPROX_AVX2;
    }
#endif
    return IDXEXEC_V1_TQ4_SOFTMAX_EXACT;
}

static void llama_tq4_direct_attention_callback(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * codes = dst->src[1];
    const ggml_tensor * norms = dst->src[2];
    const ggml_tensor * v = dst->src[3];
    const ggml_tensor * mask = dst->src[4];
    const ggml_tensor * k_write = dst->src[5];
    const ggml_tensor * query_cache_idxs = dst->src[7];
    GGML_ASSERT(q && codes && norms && v && mask);
    GGML_ASSERT(q->ne[0] > 0 && q->ne[0] <= int64_t(turboquant_kv::kDim) &&
            q->ne[2] > 0 && q->ne[3] == 1);
    GGML_ASSERT(mask->ne[0] == codes->ne[1] && mask->ne[1] > 0);
    GGML_ASSERT(mask->ne[2] == 1 && mask->ne[3] > 0 &&
            mask->ne[1] * mask->ne[3] == q->ne[2]);
    GGML_ASSERT(codes->type == GGML_TYPE_I8 && norms->type == GGML_TYPE_I16);
    GGML_ASSERT(k_write && query_cache_idxs && query_cache_idxs->type == GGML_TYPE_I64);
    const ggml_tensor * k_storage = codes->view_src;
    GGML_ASSERT(query_cache_idxs->ne[0] >= q->ne[2] && query_cache_idxs->nb[0] >= sizeof(int64_t));
    GGML_ASSERT(k_storage && codes->nb[3] > 0 && k_storage->ne[1] > 0);
    GGML_ASSERT(codes->view_offs % codes->nb[3] == 0);
    const int64_t cache_stream_size = k_storage->ne[1];
    const int64_t cache_stream_base = int64_t(codes->view_offs / codes->nb[3]);
    GGML_ASSERT(cache_stream_base >= 0 &&
            cache_stream_base + codes->ne[3] <= k_storage->ne[3]);
    const bool v_is_tq4 = v->type == GGML_TYPE_I8;
    GGML_ASSERT(v_is_tq4 || v->type == GGML_TYPE_F16 || v->type == GGML_TYPE_F32);
    GGML_ASSERT(codes->ne[0] == turboquant_kv::kDim / 2);
    GGML_ASSERT(codes->ne[1] == norms->ne[1]);

    const int64_t n_heads = q->ne[1];
    GGML_ASSERT(n_heads > 0);
    const int64_t v_head_dim = dst->ne[0] / n_heads;
    const int64_t n_kv_heads = codes->ne[2];
    const int64_t n_kv = codes->ne[1];
    GGML_ASSERT(n_kv_heads > 0 && n_heads % n_kv_heads == 0);
    const int64_t query_heads_per_kv = n_heads / n_kv_heads;
    const int64_t query_groups_per_kv = (query_heads_per_kv + 3) / 4;
    if (v_is_tq4) {
        GGML_ASSERT(v->nb[0] == sizeof(uint8_t));
        GGML_ASSERT(v->ne[0] >= n_kv_heads * int64_t(LLAMA_TQ4_V_RECORD_BYTES));
        GGML_ASSERT(v->ne[1] == n_kv);
    } else {
        GGML_ASSERT(v->ne[0] == n_kv && v->ne[2] == turboquant_kv::kDim);
    }
    GGML_ASSERT(dst->ne[0] % n_heads == 0 &&
            v_head_dim > 0 && v_head_dim <= int64_t(turboquant_kv::kDim) &&
            dst->ne[1] == q->ne[2] && dst->ne[2] == 1);
    float attention_scale = 0.0f;
    std::memcpy(&attention_scale,
            &dst->op_params[GGML_TQ4_CUDA_OP_PARAM_KQ_SCALE], sizeof(attention_scale));
    auto * out = static_cast<uint8_t *>(dst->data);
    if (n_kv == 0) {
        std::memset(out, 0, ggml_nbytes(dst));
        return;
    }
    const auto * q_codes = static_cast<const uint8_t *>(codes->data);
    const auto * norm_data = static_cast<const uint8_t *>(norms->data);
    const auto * v_data = static_cast<const uint8_t *>(v->data);
    const auto * mask_data = static_cast<const uint8_t *>(mask->data);
    const char * stage_trace_env = std::getenv("LLAMA_TQ4_DIRECT_STAGE_TRACE");
    const bool trace_stages = stage_trace_env && std::strcmp(stage_trace_env, "0") != 0;

    const int64_t n_query_tokens = q->ne[2];
    const int layer = static_cast<int>(reinterpret_cast<intptr_t>(userdata)) - 1;
    const int64_t tasks_per_token = n_kv_heads * query_groups_per_kv;
    const int64_t task_count = n_query_tokens * tasks_per_token;
    const int64_t task_begin = task_count * ith / nth;
    const int64_t task_end = task_count * (ith + 1) / nth;

    // Experimental multi-token CPU prefill, no new threadpool or KV storage.
    // Each GGML worker owns disjoint (query block, KV head, query-head group).
    // Keep 32-slot tiles and one online-softmax state per query to preserve
    // coefficient quantization, mask semantics and accumulation order.
    const char * qb_env = std::getenv("LLAMA_TQ4_QUERY_BLOCK");
    const int64_t qb = qb_env && std::strcmp(qb_env, "4") == 0 ? 4 :
            qb_env && std::strcmp(qb_env, "2") == 0 ? 2 : 1;
    if (qb > 1 && n_query_tokens > 1 && v_is_tq4) {
        GGML_ASSERT(codes->nb[0] == 1);
        const int64_t blocks_per_mask_stream = (mask->ne[1] + qb - 1) / qb;
        const int64_t n_block_tasks = mask->ne[3] * blocks_per_mask_stream * tasks_per_token;
        const int64_t block_begin = n_block_tasks * ith / nth;
        const int64_t block_end = n_block_tasks * (ith+1) / nth;
        const uint32_t softmax_mode = llama_tq4_direct_softmax_mode();
        const auto stream_of = [&](int64_t token) -> int64_t {
            int64_t slot=-1;
            std::memcpy(&slot, static_cast<const uint8_t *>(query_cache_idxs->data) +
                    token*query_cache_idxs->nb[0], sizeof(slot));
            GGML_ASSERT(slot>=0);
            const int64_t stream=slot/cache_stream_size-cache_stream_base;
            GGML_ASSERT(stream>=0 && stream<codes->ne[3]);
            return stream;
        };
        const auto masked_tile = [&](const uint8_t * row, int64_t count) -> bool {
            for (int64_t lane=0;lane<count;++lane) {
                const uint8_t * p=row+lane*mask->nb[0];
                if (mask->type==GGML_TYPE_F16) {
                    uint16_t bits; std::memcpy(&bits,p,sizeof(bits));
                    if (bits!=0xfc00u) return false;
                } else if (mask->type==GGML_TYPE_F32) {
                    uint32_t bits; std::memcpy(&bits,p,sizeof(bits));
                    if (bits!=0xff800000u) return false;
                } else return false;
            }
            return true;
        };
        uint64_t qprep_ns=0,qk_ns=0,cache_ns=0,final_ns=0;
        uint64_t qk_calls=0,tiles_skipped=0;
        const auto elapsed = [](std::chrono::steady_clock::time_point start) -> uint64_t {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-start).count();
        };
        for (int64_t task=block_begin;task<block_end;++task) {
            const int64_t block_id=task/tasks_per_token;
            const int64_t mask_stream=block_id/blocks_per_mask_stream;
            const int64_t first_in_stream=(block_id%blocks_per_mask_stream)*qb;
            const int64_t first=mask_stream*mask->ne[1]+first_in_stream;
            const int64_t last=std::min(first+qb,(mask_stream+1)*mask->ne[1]);
            const int64_t task_in_token=task%tasks_per_token;
            const int64_t kh=task_in_token/query_groups_per_kv;
            const int64_t query_group=task_in_token%query_groups_per_kv;
            const int64_t head_base=kh*query_heads_per_kv+query_group*4;
            const uint32_t heads=uint32_t(std::min<int64_t>(4,query_heads_per_kv-query_group*4));
            // Never share K/V across different physical streams, even if a
            // nonstandard ubatch places their query rows next to each other.
            for (int64_t start=first;start<last;) {
                const int64_t stream=stream_of(start);
                uint32_t groups=1;
                while (start+groups<last && stream_of(start+groups)==stream) ++groups;
                const uint8_t * kc=q_codes+stream*codes->nb[3]+kh*codes->nb[2];
                const uint8_t * kn=norm_data+stream*norms->nb[3]+kh*norms->nb[2];
                const uint8_t * vr=v_data+stream*v->nb[2]+kh*LLAMA_TQ4_V_RECORD_BYTES;
                alignas(32) int8_t queries[4][4][turboquant_kv::kDim]{};
                float scales[4][4]{};
                idxexec_v1_tq4_kv_attention_state states[4];
                auto stamp=trace_stages?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
                for (uint32_t g=0;g<groups;++g) {
                    idxexec_v1_tq4_kv_attention_state_init(&states[g]);
                    for (uint32_t h=0;h<heads;++h) llama_tq4_prepare_query_head(q,
                            head_base+h,start+g,layer,queries[g][h],scales[g][h],attention_scale);
                }
                if (trace_stages) qprep_ns+=elapsed(stamp);
                for (int64_t tile=0;tile<n_kv;tile+=LLAMA_TQ4_QK_TILE) {
                    const uint32_t count=uint32_t(std::min<int64_t>(LLAMA_TQ4_QK_TILE,n_kv-tile));
                    const uint8_t * masks[4]{};
                    bool skip[4]{};
                    bool any=false;
                    for (uint32_t g=0;g<groups;++g) {
                        const int64_t local_token=(start+g)%mask->ne[1];
                        masks[g]=mask_data+mask_stream*mask->nb[3]+local_token*mask->nb[1]+tile*mask->nb[0];
                        skip[g]=masked_tile(masks[g],count);
                        any|=!skip[g];
                    }
                    if (!any) { ++tiles_skipped; continue; }
                    alignas(32) float dots[4][4*LLAMA_TQ4_QK_TILE];
                    if (trace_stages) stamp=std::chrono::steady_clock::now();
                    const uint32_t qk_status=idxexec_v1_tq4_qk_cpu_block_v1(
                            kc+tile*codes->nb[1],uint64_t(count-1)*codes->nb[1]+turboquant_kv::kDim/2,
                            codes->nb[1],count,&queries[0][0][0],sizeof(queries),groups,
                            &dots[0][0],sizeof(dots)/sizeof(float));
                    if (qk_status!=IDXEXEC_V1_SUCCESS) GGML_ABORT("TQ4 query-block QK failed (%u)",qk_status);
                    ++qk_calls;
                    if (trace_stages) { qk_ns+=elapsed(stamp); stamp=std::chrono::steady_clock::now(); }
                    for (uint32_t g=0;g<groups;++g) {
                        if (skip[g]) continue;
                        idxexec_v1_tq4_kv_attention_cpu_tile_args a;
                        idxexec_v1_tq4_kv_attention_cpu_tile_args_init(&a);
                        a.mask_type=mask->type==GGML_TYPE_F16?IDXEXEC_V1_SCALAR_F16:IDXEXEC_V1_SCALAR_F32;
                        a.v_encoding=IDXEXEC_V1_TQ4_ATTENTION_V_PACKED;
                        a.softmax_mode=softmax_mode;
                        a.token_count=count;
                        a.active_heads=heads;
                        a.qk_dots=dots[g]; a.qk_dots_bytes=sizeof(dots[g]);
                        a.qk_head_stride_bytes=LLAMA_TQ4_QK_TILE*sizeof(float);
                        a.query_scales=scales[g]; a.query_scale_count=4;
                        a.key_norms=reinterpret_cast<const uint16_t *>(kn+tile*norms->nb[1]);
                        a.key_norms_bytes=uint64_t(count-1)*norms->nb[1]+sizeof(uint16_t);
                        a.key_norm_stride_bytes=norms->nb[1];
                        a.mask=masks[g]; a.mask_stride_bytes=mask->nb[0];
                        a.mask_bytes=uint64_t(count-1)*mask->nb[0]+(mask->type==GGML_TYPE_F16?2:4);
                        a.v_records=vr+tile*v->nb[1]; a.v_record_stride_bytes=v->nb[1];
                        a.v_records_bytes=uint64_t(count-1)*v->nb[1]+IDXEXEC_V1_TQ4_KV_RECORD_BYTES;
                        a.state=&states[g];
                        const uint32_t status=idxexec_v1_tq4_kv_attention_cpu_tile_v1(&a);
                        if (status!=IDXEXEC_V1_SUCCESS) GGML_ABORT("TQ4 query-block PV failed (%u)",status);
                    }
                    if (trace_stages) cache_ns+=elapsed(stamp);
                }
                if (trace_stages) stamp=std::chrono::steady_clock::now();
                for (uint32_t g=0;g<groups;++g) {
                    float finalized[4][turboquant_kv::kDim];
                    const uint32_t status=idxexec_v1_tq4_kv_pv_finalize_v1(
                            states[g].accumulators,4*turboquant_kv::kDim,states[g].running_sum,4,1u,
                            &finalized[0][0],4*turboquant_kv::kDim);
                    if (status!=IDXEXEC_V1_SUCCESS) GGML_ABORT("TQ4 query-block finalize failed (%u)",status);
                    for (uint32_t h=0;h<heads;++h) for (size_t d=0;d<size_t(v_head_dim);++d) {
                        const float value=finalized[h][d];
                        std::memcpy(out+(start+g)*dst->nb[1]+((head_base+h)*v_head_dim+d)*dst->nb[0],
                                &value,sizeof(value));
                    }
                }
                if (trace_stages) final_ns+=elapsed(stamp);
                start+=groups;
            }
        }
        if (trace_stages) std::fprintf(stderr,
                "TQ4_QUERY_BLOCK layer=%d ith=%d nth=%d B=%lld calls=%llu skipped=%llu qprep_us=%.3f qk_us=%.3f cache_us=%.3f inverse_v_us=%.3f\n",
                layer,ith,nth,(long long)qb,(unsigned long long)qk_calls,(unsigned long long)tiles_skipped,
                qprep_ns/1000.,qk_ns/1000.,cache_ns/1000.,final_ns/1000.);
        return;
    }
#if defined(GGML_INDEXED_EXEC)
    const char * direct_qk_env = std::getenv("LLAMA_TQ4_DIRECT_QK_LEAF");
    const bool direct_qk = direct_qk_env && std::strcmp(direct_qk_env, "1") == 0;
    const idxexec_v1_plan * tq4_qk_plan = direct_qk ? nullptr : llama_tq4_get_operation_plan();
    if (!direct_qk && !tq4_qk_plan) {
        GGML_ABORT("TQ4 QK OperationDesc compilation failed");
    }
    std::array<float, LLAMA_TQ4_QK_TILE> tq4_unit_weight_scales{};
    tq4_unit_weight_scales.fill(1.0f);
    constexpr std::array<float, 4> tq4_unit_activation_scales = {1.0f, 1.0f, 1.0f, 1.0f};
    std::array<uint8_t, LLAMA_TQ4_QK_TILE * (turboquant_kv::kDim / 2)> tq4_tail_codes{};
    idxexec_v1_prepared_weights * tq4_prepared_weights = nullptr;
    alignas(32) std::array<uint8_t, 512> tq4_activation_workspace{};
    idxexec_v1_workspace_requirement tq4_workspace_requirement{};
    tq4_workspace_requirement.struct_size = sizeof(tq4_workspace_requirement);
    if (!direct_qk && idxexec_v1_plan_query_workspace(tq4_qk_plan, 4,
                &tq4_workspace_requirement) != IDXEXEC_V1_SUCCESS) {
        GGML_ABORT("TQ4 QK OperationDesc workspace query failed");
    }
    if (tq4_workspace_requirement.bytes > tq4_activation_workspace.size() ||
        tq4_workspace_requirement.alignment > 32) {
        GGML_ABORT("TQ4 QK OperationDesc workspace exceeds Runtime worker buffer");
    }
    idxexec_v1_workspace tq4_workspace;
    idxexec_v1_workspace_init(&tq4_workspace);
    tq4_workspace.data = tq4_activation_workspace.data();
    tq4_workspace.bytes = tq4_activation_workspace.size();
    tq4_workspace.memory = IDXEXEC_V1_MEMORY_HOST;
    idxexec_v1_prepared_activations * prepared_q = nullptr;
    std::array<float, 4 * LLAMA_TQ4_QK_TILE> tq4_raw_dots{};
#endif
    uint64_t qprep_ns = 0;
    uint64_t qk_ns = 0;
    uint64_t cache_ns = 0;
    uint64_t inverse_v_ns = 0;
    for (int64_t task = task_begin; task < task_end; ++task) {
        const int64_t query_token = task / tasks_per_token;
        int64_t query_cache_slot = -1;
        std::memcpy(&query_cache_slot,
                static_cast<const uint8_t *>(query_cache_idxs->data) +
                        query_token * query_cache_idxs->nb[0],
                sizeof(query_cache_slot));
        if (query_cache_slot < 0) {
            GGML_ABORT("TQ4 direct attention got negative cache slot (layer=%d, query_token=%lld, slot=%lld)",
                    layer, (long long) query_token, (long long) query_cache_slot);
        }
        const int64_t query_stream = query_cache_slot / cache_stream_size - cache_stream_base;
        if (query_stream < 0 || query_stream >= codes->ne[3]) {
            GGML_ABORT("TQ4 direct attention query stream is outside the cache view "
                    "(layer=%d, query_token=%lld, slot=%lld, stream=%lld, "
                    "cache_stream_size=%lld, view_base=%lld, view_streams=%lld, cache_streams=%lld)",
                    layer, (long long) query_token, (long long) query_cache_slot,
                    (long long) query_stream, (long long) cache_stream_size,
                    (long long) cache_stream_base, (long long) codes->ne[3],
                    (long long) k_storage->ne[3]);
        }
        const int64_t query_mask_stream = query_token / mask->ne[1];
        const int64_t query_mask_token = query_token % mask->ne[1];
        GGML_ASSERT(query_mask_stream < mask->ne[3]);
        const uint8_t * task_codes = q_codes + query_stream * codes->nb[3];
        const uint8_t * task_norms = norm_data + query_stream * norms->nb[3];
        const uint8_t * task_v_data = v_data + query_stream * v->nb[2];
        const int64_t task_in_token = task % tasks_per_token;
        const int64_t kh = task_in_token / query_groups_per_kv;
        const int64_t query_group = task_in_token % query_groups_per_kv;
        const int64_t query_head_base = kh * query_heads_per_kv + query_group * 4;
        const int64_t query_heads_in_group = std::min<int64_t>(
                4, query_heads_per_kv - query_group * 4);
        int8_t q_even_odd[4][turboquant_kv::kDim];
        float q_scale[4];
        auto stage_start = trace_stages ? std::chrono::steady_clock::now()
                                        : std::chrono::steady_clock::time_point{};
        for (int gh = 0; gh < 4; ++gh) {
            if (gh >= query_heads_in_group) {
                std::fill(q_even_odd[gh], q_even_odd[gh] + turboquant_kv::kDim, int8_t(0));
                q_scale[gh] = 0.0f;
                continue;
            }
            llama_tq4_prepare_query_head(q, query_head_base + gh, query_token, layer,
                    q_even_odd[gh], q_scale[gh], attention_scale);
        }
        if (trace_stages) {
            qprep_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - stage_start).count();
        }

#if defined(GGML_INDEXED_EXEC)
        std::array<int8_t, 4 * turboquant_kv::kDim> q_row_major{};
        if (!direct_qk) {
            if (trace_stages) stage_start = std::chrono::steady_clock::now();
            const int64_t first_tile_count = std::min<int64_t>(
                    int64_t(LLAMA_TQ4_QK_TILE), n_kv);
            if (!llama_tq4_prepare_operation_weights(tq4_qk_plan, codes, task_codes,
                        kh, 0, first_tile_count, tq4_tail_codes,
                        tq4_unit_weight_scales, &tq4_prepared_weights) ||
                !llama_tq4_prepare_operation_activations(tq4_qk_plan, tq4_prepared_weights,
                        q_even_odd, tq4_unit_activation_scales, tq4_workspace,
                        &q_row_major, &prepared_q)) {
                GGML_ABORT("TQ4 QK OperationDesc preparation failed");
            }
            if (trace_stages) {
                qk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - stage_start).count();
            }
        }
#endif

        idxexec_v1_tq4_kv_attention_state cache_state;
        idxexec_v1_tq4_kv_attention_state_init(&cache_state);
        for (int64_t tile = 0; tile < n_kv; tile += int64_t(LLAMA_TQ4_QK_TILE)) {
            const int64_t tile_count = std::min<int64_t>(
                    int64_t(LLAMA_TQ4_QK_TILE), n_kv - tile);
            // A fully masked tile cannot change the online softmax state.
            // Inspect the native mask, not physical slot order or SWA metadata.
            const uint8_t * tile_mask = mask_data +
                    query_mask_stream * mask->nb[3] + query_mask_token * mask->nb[1] +
                    tile * mask->nb[0];
            bool all_masked = true;
            for (int64_t lane = 0; lane < tile_count; ++lane) {
                const uint8_t * item = tile_mask + lane * mask->nb[0];
                bool masked = false;
                if (mask->type == GGML_TYPE_F16) {
                    uint16_t bits;
                    std::memcpy(&bits, item, sizeof(bits));
                    masked = bits == 0xfc00u; // -inf, not a finite bias
                } else if (mask->type == GGML_TYPE_F32) {
                    uint32_t bits;
                    std::memcpy(&bits, item, sizeof(bits));
                    masked = bits == 0xff800000u;
                }
                if (!masked) { all_masked = false; break; }
            }
            if (all_masked) continue;
            if (trace_stages) stage_start = std::chrono::steady_clock::now();
#if defined(GGML_INDEXED_EXEC)
            if (direct_qk) {
                GGML_ASSERT(codes->nb[0] == 1);
                const uint8_t * keys = task_codes + kh*codes->nb[2] + tile*codes->nb[1];
                const uint64_t key_bytes = uint64_t(tile_count-1)*codes->nb[1]+turboquant_kv::kDim/2;
                const uint32_t status = idxexec_v1_tq4_qk_cpu_block_v1(keys,key_bytes,codes->nb[1],
                        uint32_t(tile_count),&q_even_odd[0][0],sizeof(q_even_odd),1,
                        tq4_raw_dots.data(),tq4_raw_dots.size());
                if (status != IDXEXEC_V1_SUCCESS) GGML_ABORT("TQ4 direct QK failed (%u)",status);
            } else {
                if (tile != 0 && !llama_tq4_prepare_operation_weights(tq4_qk_plan,
                            codes, task_codes, kh, tile, tile_count, tq4_tail_codes,
                            tq4_unit_weight_scales, &tq4_prepared_weights)) {
                    GGML_ABORT("TQ4 QK weight preparation failed at tile %lld",
                            (long long) tile);
                }
                idxexec_v1_execution_args qk_args;
                idxexec_v1_execution_args_init(&qk_args);
                qk_args.output.data = tq4_raw_dots.data();
                qk_args.output.bytes = sizeof(tq4_raw_dots);
                qk_args.output.type = IDXEXEC_V1_SCALAR_F32;
                qk_args.output.memory = IDXEXEC_V1_MEMORY_HOST;
                qk_args.output.rank = 2;
                qk_args.output.extent[0] = 4;
                qk_args.output.extent[1] = LLAMA_TQ4_QK_TILE;
                qk_args.output.stride_bytes[0] = LLAMA_TQ4_QK_TILE * sizeof(float);
                qk_args.output.stride_bytes[1] = sizeof(float);
                qk_args.column_count = uint64_t(tile_count);
                if (idxexec_v1_execute(tq4_qk_plan, tq4_prepared_weights,
                            prepared_q, &qk_args) != IDXEXEC_V1_SUCCESS) {
                    GGML_ABORT("TQ4 QK OperationDesc execution failed at tile %lld",
                            (long long) tile);
                }
            }
#endif
            if (trace_stages) {
                qk_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - stage_start).count();
                stage_start = std::chrono::steady_clock::now();
            }

            idxexec_v1_tq4_kv_attention_cpu_tile_args cache_args;
            idxexec_v1_tq4_kv_attention_cpu_tile_args_init(&cache_args);
            cache_args.mask_type = mask->type == GGML_TYPE_F16
                    ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
            cache_args.v_encoding = v_is_tq4
                    ? IDXEXEC_V1_TQ4_ATTENTION_V_PACKED : IDXEXEC_V1_TQ4_ATTENTION_V_DENSE;
            cache_args.softmax_mode = llama_tq4_direct_softmax_mode();
            cache_args.token_count = uint64_t(tile_count);
            cache_args.active_heads = uint32_t(query_heads_in_group);
            cache_args.qk_dots = tq4_raw_dots.data();
            cache_args.qk_dots_bytes = sizeof(tq4_raw_dots);
            cache_args.qk_head_stride_bytes = LLAMA_TQ4_QK_TILE * sizeof(float);
            cache_args.query_scales = q_scale;
            cache_args.query_scale_count = 4;
            cache_args.key_norms = reinterpret_cast<const uint16_t *>(
                    task_norms + kh * norms->nb[2] + tile * norms->nb[1]);
            cache_args.key_norms_bytes = uint64_t(tile_count - 1) * uint64_t(norms->nb[1]) +
                    sizeof(uint16_t);
            cache_args.key_norm_stride_bytes = uint64_t(norms->nb[1]);
            const uint8_t * query_mask = mask_data +
                    query_mask_stream * mask->nb[3] + query_mask_token * mask->nb[1] +
                    tile * mask->nb[0];
            cache_args.mask = query_mask;
            cache_args.mask_bytes = uint64_t(tile_count - 1) * uint64_t(mask->nb[0]) +
                    (mask->type == GGML_TYPE_F16 ? sizeof(uint16_t) : sizeof(float));
            cache_args.mask_stride_bytes = uint64_t(mask->nb[0]);
            if (v_is_tq4) {
                cache_args.v_records = task_v_data + tile * v->nb[1] +
                        kh * LLAMA_TQ4_V_RECORD_BYTES;
                cache_args.v_records_bytes = uint64_t(tile_count - 1) * uint64_t(v->nb[1]) +
                        IDXEXEC_V1_TQ4_KV_RECORD_BYTES;
                cache_args.v_record_stride_bytes = uint64_t(v->nb[1]);
            } else {
                cache_args.v_type = v->type == GGML_TYPE_F16
                        ? IDXEXEC_V1_SCALAR_F16 : IDXEXEC_V1_SCALAR_F32;
                cache_args.dense_value_dim = turboquant_kv::kDim;
                cache_args.dense_token_stride_bytes = uint64_t(v->nb[0]);
                cache_args.dense_dimension_stride_bytes = uint64_t(v->nb[2]);
                const size_t scalar_bytes = v->type == GGML_TYPE_F16
                        ? sizeof(uint16_t) : sizeof(float);
                for (int gh = 0; gh < query_heads_in_group; ++gh) {
                    const int64_t head = query_head_base + gh;
                    cache_args.dense_values[gh] = v_data + tile * v->nb[0] +
                            (head / 4) * v->nb[1];
                    cache_args.dense_value_bytes[gh] =
                            uint64_t(tile_count - 1) * uint64_t(v->nb[0]) +
                            uint64_t(turboquant_kv::kDim - 1) * uint64_t(v->nb[2]) +
                            scalar_bytes;
                }
            }
            cache_args.state = &cache_state;
            const uint32_t cache_status =
                    idxexec_v1_tq4_kv_attention_cpu_tile_v1(&cache_args);
            if (cache_status != IDXEXEC_V1_SUCCESS) {
                GGML_ABORT("indexed-exec TQ4 cache attention tile failed (status=%u)", cache_status);
            }
            if (trace_stages) {
                cache_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - stage_start).count();
            }
        }

        auto inverse_start = trace_stages ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
        float finalized[4][turboquant_kv::kDim];
        const uint32_t finalize_status = idxexec_v1_tq4_kv_pv_finalize_v1(
                cache_state.accumulators, 4 * turboquant_kv::kDim,
                cache_state.running_sum, 4, v_is_tq4 ? 1u : 0u,
                &finalized[0][0], 4 * turboquant_kv::kDim);
        if (finalize_status != IDXEXEC_V1_SUCCESS) {
            GGML_ABORT("indexed-exec TQ4 PV finalization failed (status=%u)", finalize_status);
        }
        for (int gh = 0; gh < 4; ++gh) {
            if (gh >= query_heads_in_group) continue;
            const int64_t head = query_head_base + gh;
            for (size_t dim = 0; dim < size_t(v_head_dim); ++dim) {
                const float value = finalized[gh][dim];
                std::memcpy(out + query_token * dst->nb[1] +
                        (head * v_head_dim + dim) * dst->nb[0],
                        &value, sizeof(value));
            }
        }
        if (trace_stages && v_is_tq4) {
            inverse_v_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - inverse_start).count();
        }
        idxexec_v1_prepared_activations_destroy(prepared_q);
        idxexec_v1_prepared_weights_destroy(tq4_prepared_weights);
        prepared_q = nullptr;
        tq4_prepared_weights = nullptr;
    }
    if (trace_stages) {
        int cpu = -1;
#if defined(__linux__)
        cpu = sched_getcpu();
#endif
        static thread_local int previous_cpu = -1;
        const int migrated = previous_cpu >= 0 && cpu >= 0 && cpu != previous_cpu;
        previous_cpu = cpu;
        std::fprintf(stderr,
                "TQ4_DIRECT_STAGE layer=%s ith=%d nth=%d cpu=%d migrated=%d query_heads=%lld qprep_us=%.3f qk_us=%.3f cache_us=%.3f inverse_v_us=%.3f cache_kernel=%s qprep_kernel=%s\n",
                dst->name, ith, nth, cpu, migrated, (long long) (task_end - task_begin),
                qprep_ns / 1000.0, qk_ns / 1000.0, cache_ns / 1000.0,
                inverse_v_ns / 1000.0,
                v_is_tq4 ? "indexed-exec_tq4_cache_pv" :
                        "indexed-exec_dense_cache_pv",
                "indexed-exec_tq4_query");
    }
}
#else
static void llama_tq4_direct_attention_callback(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(dst);
    GGML_UNUSED(ith);
    GGML_UNUSED(nth);
    GGML_UNUSED(userdata);
    GGML_ABORT("TQ4 direct attention requires the indexed-exec cache ABI");
}
#endif

static ggml_tensor * llama_build_tq4_direct_attention(
        ggml_context * ctx0,
        const llama_hparams & hparams,
        const llama_kv_cache_context * mctx_cur,
        ggml_tensor * q_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * query_cache_idxs,
        float kq_scale,
        int il,
        bool is_swa) {
    GGML_ASSERT(mctx_cur != nullptr && q_cur != nullptr && kq_mask != nullptr);

    const bool tq4_cache_active = mctx_cur->is_tq4_k_cache() || mctx_cur->is_tq4_v_cache();
    if (!tq4_cache_active) {
        return nullptr;
    }

    const bool tq4_direct_cache_supported = mctx_cur->supports_tq4_direct_decode(q_cur->ne[2], il);
    const bool tq4_direct_graph_supported = q_cur->ne[0] > 0 &&
            q_cur->ne[0] <= int64_t(turboquant_kv::kDim) &&
            hparams.n_embd_head_v(il) > 0 &&
            hparams.n_embd_head_v(il) <= turboquant_kv::kDim &&
            q_cur->ne[2] > 0 && q_cur->ne[3] == 1 &&
            kq_mask->ne[1] > 0 && kq_mask->ne[2] == 1 &&
            kq_mask->ne[1] * kq_mask->ne[3] == q_cur->ne[2] &&
            std::isfinite(kq_scale) && kq_scale > 0.0f &&
            kq_b == nullptr && sinks == nullptr && v_mla == nullptr &&
            query_cache_idxs != nullptr;
    if (!(tq4_direct_cache_supported && tq4_direct_graph_supported)) {
        GGML_ABORT("TQ4 KV cache requires direct TQ4 attention; refusing to materialize a native K/V cache copy (layer=%d, tokens=%lld, swa=%d, cache_supported=%d, graph_supported=%d)",
                il, (long long) q_cur->ne[2], is_swa, tq4_direct_cache_supported,
                tq4_direct_graph_supported);
    }

    ggml_tensor * k_codes = mctx_cur->get_k_tq4_codes(ctx0, il);
    ggml_tensor * k_norms = mctx_cur->get_k_tq4_norms(ctx0, il);
    const char * direct_trace = std::getenv("LLAMA_TQ4_DIRECT_TRACE");
    const size_t path_index = is_swa ? 1 : 0;
    static std::atomic_flag direct_path_reported[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    static std::atomic_flag multi_token_reported[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
    if (q_cur->ne[2] > 1 && direct_trace && std::strcmp(direct_trace, "0") != 0 &&
            !multi_token_reported[path_index].test_and_set(std::memory_order_relaxed)) {
        std::fprintf(stderr, "TQ4_DIRECT_MULTI_TOKEN_SELECTED layer=%d q_tokens=%lld mask_tokens=%lld swa=%d\n",
                il, (long long) q_cur->ne[2], (long long) kq_mask->ne[1], is_swa);
    }
    if (direct_trace && std::strcmp(direct_trace, "0") != 0 &&
            !direct_path_reported[path_index].test_and_set(std::memory_order_relaxed)) {
        const bool tq4_v = mctx_cur->is_tq4_v_cache();
        const char * pv_kernel = tq4_v ? "indexed-exec_tq4_cache_pv" :
                "indexed-exec_dense_cache_pv";
        std::fprintf(stderr,
                "TQ4_DIRECT_ATTN_SELECTED layer=%d q_tokens=%lld swa=%d k=tq4 v=%s pv_kernel=%s heads=%lld kv_heads=%lld head_dim=%lld\n",
                il, (long long) q_cur->ne[2], is_swa, tq4_v ? "tq4" : "native",
                pv_kernel, (long long) q_cur->ne[1], (long long) k_codes->ne[2],
                (long long) q_cur->ne[0]);
    }

    ggml_tensor * v_read = mctx_cur->is_tq4_v_cache()
            ? mctx_cur->get_v_tq4_records(ctx0, il)
            : mctx_cur->get_v(ctx0, il);
    ggml_tensor * k_write = mctx_cur->get_k_write(il);
    ggml_tensor * v_write = mctx_cur->get_v_write(il);
    GGML_ASSERT(k_write != nullptr && v_write != nullptr);
    ggml_tensor * args[] = { q_cur, k_codes, k_norms, v_read, kq_mask,
            k_write, v_write, query_cache_idxs };
    ggml_tensor * cur = ggml_custom_4d(ctx0, GGML_TYPE_F32,
            hparams.n_embd_head_v(il) * q_cur->ne[1], q_cur->ne[2], q_cur->ne[3], 1,
            args, sizeof(args) / sizeof(args[0]), &llama_tq4_direct_attention_callback,
            GGML_N_TASKS_MAX, reinterpret_cast<void *>(static_cast<intptr_t>(il + 1)));
    std::memcpy(&cur->op_params[GGML_TQ4_CUDA_OP_PARAM_KQ_SCALE],
            &kq_scale, sizeof(kq_scale));
    auto * tq4_params = reinterpret_cast<int32_t *>(cur->op_params);
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_MAGIC] = GGML_TQ4_CUDA_OP_MAGIC;
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_KIND] = GGML_TQ4_CUDA_OP_KIND_DIRECT_ATTN;
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_KV_SIZE] = int32_t(k_codes->ne[1]);
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_MAX_EMBD] = int32_t(v_read->ne[0]);
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_V_TRANSPOSED] = 1;
    tq4_params[GGML_TQ4_CUDA_OP_PARAM_NATIVE_TYPE] = int32_t(q_cur->type);
    ggml_format_name(cur, "tq4_direct_attn_l%d", il);
    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * wo_norm_in) const {
    GGML_ASSERT(v_mla == nullptr);

    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }

    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        // hook point for KV cache calibration tooling (e.g. tools/kv-mean-center): this is
        // exactly the K tensor that cpy_k() writes into the cache, after any RoPE/rotation
        // the architecture applies upstream
        cb(k_cur, "k_cache_in", il);

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * kq_mask = inp->get_kq_mask();

    ggml_tensor * cur = llama_build_tq4_direct_attention(ctx0, hparams, mctx_cur,
            q_cur, kq_mask, kq_b, sinks, v_mla, inp->get_k_idxs(), kq_scale, il, false);
    if (cur == nullptr) {
        ggml_tensor * q = q_cur;
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }

    if (wo) {
        if (wo_norm_in) {
            cur = build_norm(cur, wo_norm_in, nullptr, LLM_NORM_RMS, il);
        }
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE || arch == LLM_ARCH_JAIS2) {
            // GLM4, GLM4_MOE, and JAIS2 seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            cur = build_lora_mm(wo, cur);
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
            if (wo_s) {
                cur = ggml_mul(ctx0, cur, wo_s);
            }
        } else {
            cur = build_lora_mm(wo, cur, wo_s);
        }
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->get_kq_mask_mla();

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    kq_mask_top_k = ggml_add(ctx0, kq_mask_top_k, kq_mask);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask_top_k, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa : inp->self_k_rot;
    auto * v_rot = is_swa ? inp->self_v_rot_swa : inp->self_v_rot;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    const auto * mctx_iswa = inp->mctx;

    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    ggml_tensor * q = q_cur;
    ggml_tensor * cur = llama_build_tq4_direct_attention(ctx0, hparams, mctx_cur,
            q, kq_mask, kq_b, sinks, v_mla,
            is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs(),
            kq_scale, il, is_swa);
    if (cur == nullptr) {
        ggml_tensor * k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa : inp->self_k_rot;

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_kq_mask = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_kq_mask);

    inp->cross_kq_mask_cnv = inp->cross_kq_mask;

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * wo_s,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->get_kq_mask_cross();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur, wo_s);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask_mla = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
        inp->self_kq_mask_mla_cnv = inp->self_kq_mask_mla;
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        // ensure that mask type matches fused lightning indexer use (requires f16 mask)
        auto cparams_copy = cparams;
        cparams_copy.flash_attn = cparams.fused_lid;

        inp->self_kq_mask_lid = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams_copy);
        inp->self_kq_mask_lid_cnv = inp->self_kq_mask_lid;

        inp->self_k_rot_lid = mctx_cur->get_lid()->build_input_k_rot(ctx0);
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    inp_swa->self_kq_mask_cnv = inp_swa->self_kq_mask;

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    inp->self_k_rot = mctx_base->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_base->build_input_v_rot(ctx0);

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);
    inp->self_v_rot = mctx_cur->get_base()->build_input_v_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);
    inp->self_v_rot_swa = mctx_cur->get_swa()->build_input_v_rot(ctx0);

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        inp->self_kq_mask_cnv = inp->self_kq_mask;
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        inp->self_kq_mask_swa_cnv = inp->self_kq_mask_swa;
    }

    inp->self_k_rot = mctx_cur->get_base()->build_input_k_rot(ctx0);

    inp->self_k_rot_swa = mctx_cur->get_swa()->build_input_k_rot(ctx0);

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_kq_mask = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);
    inp_raw->self_kq_mask_cnv = inp_raw->self_kq_mask;

    inp_raw->self_k_rot = raw_ctx->build_input_k_rot(ctx0);
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->build_input_k_rot(ctx0);
    inp->inp_hca.k_rot = mctx_cur->get_hca()->build_input_k_rot(ctx0);
    inp->inp_lid.k_rot = mctx_cur->get_lid()->build_input_k_rot(ctx0);

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy_main,
        ggml_tensor * state_copy_extra,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // {state_size, rs_size} -> {state_size, n_seqs}
    ggml_tensor * output_states = get_state_rows(ctx0, states, state_copy_main);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_get_rows(ctx0, states, state_copy_extra);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);

    inp->s_copy_main  = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_extra = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs * inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->rs_inplace = ubatch.n_seq_tokens == 1 &&
        mctx_cur->rs_inplace_ok((uint32_t) n_seqs);

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows);
}

ggml_tensor * llm_graph_context::build_rs_cache_view(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs) const {
    const auto * kv_state = inp->mctx;

    const uint32_t n_rs     = kv_state->get_n_rs();
    const uint32_t rs_head  = kv_state->get_head();
    const  int32_t rs_zero  = kv_state->get_rs_z();

    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // same cache hygiene as build_rs, minus the main gather (the consumer reads
    // per-seq rows via inp->s_copy_main directly, inside the GDN op).
    //
    // KNOWN LIMITATION (tracked follow-up): build_rs gathers the main rows
    // BEFORE this extra relocation, so an overlapping main row is read before
    // being overwritten. rows mode defers the main read into the consumer, and
    // s_copy() maps a main row to an arbitrary cache slot (idx*size + src0),
    // which can fall inside the extra destination [rs_head+n_seqs, rs_head+n_rs)
    // during a cache reorder -- so this relocation could clobber a main row the
    // consumer will later read. Not reachable on the current single-sequence
    // decode path, but it is a real multi-sequence hazard; the correct fix is
    // to order the relocation AFTER the GDN read (build_rs's read-before-write
    // ordering), which is a graph-dependency refactor left as follow-up.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));

    ggml_tensor * states_extra = ggml_get_rows(ctx0, states, inp->s_copy_extra);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return states;
}

ggml_tensor * llm_graph_context::build_rs_write_rows(
        llm_graph_input_rs * inp,
            int64_t   K,
            int64_t   n_seq_tokens,
            int64_t   n_seqs) const {
    const int64_t n_write = std::min(n_seq_tokens, K);

    if (inp->s_write_rows == nullptr) {
        inp->s_write_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_write * n_seqs);
        ggml_set_input(inp->s_write_rows);
        inp->s_write_K = K;
    }

    GGML_ASSERT(inp->s_write_K == K);
    GGML_ASSERT(inp->s_write_rows->ne[0] == n_write * n_seqs);

    return inp->s_write_rows;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
        inp_attn->self_kq_mask_cnv = inp_attn->self_kq_mask;
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_kq_mask_swa = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        inp_attn->self_kq_mask_swa_cnv = inp_attn->self_kq_mask_swa;
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    if (!cparams.embeddings) {
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (arch == LLM_ARCH_MODERN_BERT) {
                    // modern bert gte reranker builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    if (arch == LLM_ARCH_MODERN_BERT) {
                        cur = ggml_gelu(ctx0, cur);
                    } else {
                        cur = ggml_tanh(ctx0, cur);
                    }
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // add a dummy row to keep the single-output graph static regardless of active samplers
    // multi-output graphs can still vary with the number of output rows
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> dummy_row = { 0 };

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);

        // inactive samplers always work on the first row
        const bool active = it != sampling_rows.end();
        const auto & rows = active ? it->second : dummy_row;
        const int i_out   = active ? 1          : 0;

        for (uint32_t i = 0; i < rows.size(); ++i) {
            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], rows[i] * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[rows[i]] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[rows[i]] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[rows[i]] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[rows[i]] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
