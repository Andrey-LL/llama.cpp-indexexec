#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    common_params params;
    params.sampling.seed = 1234;
    params.kv_unified = false;
    params.n_parallel = 3;
    params.n_ctx = 384;
    params.n_batch = 48;
    params.n_ubatch = 48;

    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    ggml_backend_load_all();
    common_init_result_ptr init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (init->model() == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "%s: failed to initialize model/context\n", __func__);
        return 1;
    }

    constexpr int n_seq = 3;
    constexpr int n_prompt_per_seq = 8;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(init->model()));
    if (n_vocab <= n_seq * (n_prompt_per_seq + 1)) {
        std::fprintf(stderr, "%s: model vocabulary is too small for distinct test tokens\n", __func__);
        return 1;
    }

    std::vector<std::vector<llama_token>> seq_prompts(n_seq, std::vector<llama_token>(n_prompt_per_seq));
    std::vector<llama_token> seq_continuations(n_seq);
    for (int seq = 0; seq < n_seq; ++seq) {
        const int token_base = 1 + seq * (n_prompt_per_seq + 1);
        for (int pos = 0; pos < n_prompt_per_seq; ++pos) {
            seq_prompts[seq][pos] = token_base + pos;
        }
        seq_continuations[seq] = token_base + n_prompt_per_seq;
    }

    auto run_wave = [&](const std::vector<int> & source_for_stream,
                        std::vector<std::vector<float>> & logits_by_stream,
                        std::vector<std::vector<uint8_t>> * states_by_stream) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);

        llama_batch prompt = llama_batch_init(n_seq * n_prompt_per_seq, 0, 1);
        for (int pos = 0; pos < n_prompt_per_seq; ++pos) {
            for (int seq = 0; seq < n_seq; ++seq) {
                const int source = source_for_stream[seq];
                const bool output = pos == n_prompt_per_seq - 1;
                common_batch_add(prompt, seq_prompts[source][pos], pos, { seq }, output);
            }
        }
        if (llama_decode(ctx, prompt) != 0) {
            std::fprintf(stderr, "%s: multi-stream TQ4 prompt decode failed\n", __func__);
            llama_batch_free(prompt);
            return false;
        }

        if (states_by_stream) {
            states_by_stream->assign(n_seq, {});
            for (int seq = 0; seq < n_seq; ++seq) {
                const size_t state_size = llama_state_seq_get_size(ctx, seq);
                if (state_size == 0) {
                    std::fprintf(stderr, "%s: empty TQ4 state for stream %d\n", __func__, seq);
                    llama_batch_free(prompt);
                    return false;
                }
                auto & state = (*states_by_stream)[seq];
                state.resize(state_size);
                if (llama_state_seq_get_data(ctx, state.data(), state.size(), seq) != state.size()) {
                    std::fprintf(stderr, "%s: failed to save TQ4 state for stream %d\n", __func__, seq);
                    llama_batch_free(prompt);
                    return false;
                }
            }
        }

        llama_batch continuation = llama_batch_init(n_seq, 0, n_seq);
        for (int seq = 0; seq < n_seq; ++seq) {
            const int source = source_for_stream[seq];
            common_batch_add(continuation, seq_continuations[source], n_prompt_per_seq, { seq }, true);
        }
        if (llama_decode(ctx, continuation) != 0) {
            std::fprintf(stderr, "%s: multi-stream TQ4 continuation failed\n", __func__);
            llama_batch_free(continuation);
            llama_batch_free(prompt);
            return false;
        }

        logits_by_stream.assign(n_seq, std::vector<float>(n_vocab));
        for (int seq = 0; seq < n_seq; ++seq) {
            const float * logits = llama_get_logits_ith(ctx, seq);
            if (logits == nullptr) {
                std::fprintf(stderr, "%s: missing logits for stream %d\n", __func__, seq);
                llama_batch_free(continuation);
                llama_batch_free(prompt);
                return false;
            }
            std::copy(logits, logits + n_vocab, logits_by_stream[seq].begin());
        }

        llama_batch_free(continuation);
        llama_batch_free(prompt);
        return true;
    };

    // Move each distinct token history to another physical stream while keeping
    // batch shape and execution backend unchanged. A correct independent cache
    // must produce the same logits for that history regardless of stream slot.
    std::vector<std::vector<float>> original_logits;
    std::vector<std::vector<float>> permuted_logits;
    std::vector<std::vector<uint8_t>> prompt_states;
    if (!run_wave({ 0, 1, 2 }, original_logits, &prompt_states)) {
        return 1;
    }

    // Restore all three packed-cache states into an empty cache, then continue
    // them together and compare with the uninterrupted run above.
    llama_memory_clear(llama_get_memory(ctx), true);
    for (int seq = 0; seq < n_seq; ++seq) {
        const auto & state = prompt_states[seq];
        if (llama_state_seq_set_data(ctx, state.data(), state.size(), seq) != state.size()) {
            std::fprintf(stderr, "%s: failed to restore TQ4 state for stream %d\n", __func__, seq);
            return 1;
        }
    }

    llama_batch restored_continuation = llama_batch_init(n_seq, 0, n_seq);
    for (int seq = 0; seq < n_seq; ++seq) {
        common_batch_add(restored_continuation, seq_continuations[seq], n_prompt_per_seq, { seq }, true);
    }
    if (llama_decode(ctx, restored_continuation) != 0) {
        std::fprintf(stderr, "%s: restored multi-stream continuation failed\n", __func__);
        llama_batch_free(restored_continuation);
        return 1;
    }

    for (int seq = 0; seq < n_seq; ++seq) {
        const float * restored = llama_get_logits_ith(ctx, seq);
        if (restored == nullptr) {
            std::fprintf(stderr, "%s: missing restored logits for stream %d\n", __func__, seq);
            llama_batch_free(restored_continuation);
            return 1;
        }
        float max_abs = 0.0f;
        for (int token = 0; token < n_vocab; ++token) {
            if (!std::isfinite(restored[token]) || !std::isfinite(original_logits[seq][token])) {
                std::fprintf(stderr, "%s: non-finite restored logits for stream %d token %d\n",
                        __func__, seq, token);
                llama_batch_free(restored_continuation);
                return 1;
            }
            max_abs = std::max(max_abs, std::fabs(restored[token] - original_logits[seq][token]));
        }
        if (max_abs > 1e-3f) {
            std::fprintf(stderr, "%s: restored stream %d differs from uninterrupted run (max_abs=%g)\n",
                    __func__, seq, max_abs);
            llama_batch_free(restored_continuation);
            return 1;
        }
        std::fprintf(stderr, "%s: restored stream %d continuation matches (max_abs=%g)\n",
                __func__, seq, max_abs);
    }
    llama_batch_free(restored_continuation);

    // Remove sequence 1, copy sequence 0 into its freed stream, and verify the
    // copied packed K/norm/V data yields the same next-token logits on both
    // streams.
    llama_memory_t memory = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(memory, 1, -1, -1)) {
        std::fprintf(stderr, "%s: failed to remove TQ4 stream 1 before reuse\n", __func__);
        return 1;
    }
    llama_memory_seq_cp(memory, 0, 1, -1, -1);

    llama_batch copied_continuation = llama_batch_init(2, 0, 2);
    common_batch_add(copied_continuation, seq_continuations[0], n_prompt_per_seq + 1, { 0 }, true);
    common_batch_add(copied_continuation, seq_continuations[0], n_prompt_per_seq + 1, { 1 }, true);
    if (llama_decode(ctx, copied_continuation) != 0) {
        std::fprintf(stderr, "%s: copied TQ4 stream continuation failed\n", __func__);
        llama_batch_free(copied_continuation);
        return 1;
    }
    const float * source_logits = llama_get_logits_ith(ctx, 0);
    const float * copied_logits = llama_get_logits_ith(ctx, 1);
    if (source_logits == nullptr || copied_logits == nullptr) {
        std::fprintf(stderr, "%s: missing logits after TQ4 stream copy\n", __func__);
        llama_batch_free(copied_continuation);
        return 1;
    }
    float copy_max_abs = 0.0f;
    for (int token = 0; token < n_vocab; ++token) {
        if (!std::isfinite(source_logits[token]) || !std::isfinite(copied_logits[token])) {
            std::fprintf(stderr, "%s: non-finite logits after TQ4 stream copy\n", __func__);
            llama_batch_free(copied_continuation);
            return 1;
        }
        copy_max_abs = std::max(copy_max_abs, std::fabs(source_logits[token] - copied_logits[token]));
    }
    if (copy_max_abs > 1e-3f) {
        std::fprintf(stderr, "%s: copied stream differs from source (max_abs=%g)\n",
                __func__, copy_max_abs);
        llama_batch_free(copied_continuation);
        return 1;
    }
    std::fprintf(stderr, "%s: copied stream reuse matches source (max_abs=%g)\n", __func__, copy_max_abs);
    llama_batch_free(copied_continuation);

    if (!run_wave({ 1, 2, 0 }, permuted_logits, nullptr)) {
        return 1;
    }

    for (int seq = 0; seq < n_seq; ++seq) {
        const int source = (seq + 1) % n_seq;
        float max_abs = 0.0f;
        int original_argmax = 0;
        int permuted_argmax = 0;
        for (int token = 0; token < n_vocab; ++token) {
            const float expected = original_logits[source][token];
            const float actual = permuted_logits[seq][token];
            if (!std::isfinite(expected) || !std::isfinite(actual)) {
                std::fprintf(stderr, "%s: non-finite logits for stream %d token %d\n",
                        __func__, seq, token);
                return 1;
            }
            max_abs = std::max(max_abs, std::fabs(actual - expected));
            if (expected > original_logits[source][original_argmax]) original_argmax = token;
            if (actual > permuted_logits[seq][permuted_argmax]) permuted_argmax = token;
        }
        if (max_abs > 1e-3f || original_argmax != permuted_argmax) {
            std::fprintf(stderr,
                    "%s: stream permutation changed history %d (max_abs=%g argmax=%d/%d)\n",
                    __func__, source, max_abs, original_argmax, permuted_argmax);
            return 1;
        }
        std::fprintf(stderr, "%s: history %d preserved across stream permutation (max_abs=%g)\n",
                __func__, source, max_abs);
    }

    std::fprintf(stderr, "%s: PASS (%d distinct non-unified TQ4 streams, restore and stream-permutation checks)\n",
            __func__, n_seq);
    return 0;
}
