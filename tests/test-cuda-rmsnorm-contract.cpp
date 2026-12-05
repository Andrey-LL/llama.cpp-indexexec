#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct result {
    std::vector<float> input;
    std::vector<float> output;
};

static bool run_rms_norm(ggml_backend_t backend, const std::vector<float> & input, result * out) {
    ggml_init_params params{ 2 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) return false;
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 4);
    ggml_tensor * y = ggml_rms_norm(ctx, x, 1e-5f);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buffer == nullptr) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    ggml_backend_synchronize(backend);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    out->input.resize(input.size());
    out->output.resize(input.size());
    ggml_backend_tensor_get(x, out->input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_get(y, out->output.data(), 0, out->output.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return true;
}

int main() {
    constexpr size_t n = 4096 * 4;
    std::vector<float> input(n);
    for (size_t i = 0; i < n; ++i) {
        const float phase = float((i * 37) % 4093) * 0.0017f;
        input[i] = std::sin(phase) * 0.75f + float(i % 19) * 0.0031f;
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (cpu == nullptr) {
        std::fprintf(stderr, "CPU backend initialization failed\n");
        if (cuda != nullptr) ggml_backend_free(cuda);
        return 1;
    }
    if (cuda == nullptr) {
        std::fprintf(stderr, "SKIP: CUDA device 0 is unavailable\n");
        if (cpu != nullptr) ggml_backend_free(cpu);
        return 77;
    }

    result cpu_result;
    result cuda_result;
    const bool ok = run_rms_norm(cpu, input, &cpu_result) &&
            run_rms_norm(cuda, input, &cuda_result);
    ggml_backend_free(cuda);
    ggml_backend_free(cpu);
    if (!ok || std::memcmp(cpu_result.input.data(), cuda_result.input.data(),
                    n * sizeof(float)) != 0) {
        std::fprintf(stderr, "RMS_NORM CPU/CUDA inputs differ or execution failed\n");
        return 2;
    }

    float max_abs = 0.0f;
    size_t differing = 0;
    for (size_t i = 0; i < n; ++i) {
        const float diff = std::fabs(cpu_result.output[i] - cuda_result.output[i]);
        max_abs = std::max(max_abs, diff);
        differing += cpu_result.output[i] != cuda_result.output[i];
    }
    const char * match_cpu = std::getenv("GGML_CUDA_RMS_NORM_MATCH_CPU");
    const bool expect_match = match_cpu != nullptr && std::strcmp(match_cpu, "1") == 0;
    std::printf("RMS_NORM input=identical mode=%s differing=%zu/%zu max_abs=%.9g\n",
            expect_match ? "cpu-order" : "native", differing, n, max_abs);
    if ((expect_match && differing != 0) || (!expect_match && max_abs > 1e-4f)) {
        return 3;
    }
    return 0;
}
