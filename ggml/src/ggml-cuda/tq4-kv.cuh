#pragma once

struct ggml_backend_cuda_context;
struct ggml_tensor;

bool ggml_cuda_tq4_custom_supported(const ggml_tensor * op);
void ggml_cuda_tq4_custom(ggml_backend_cuda_context & ctx, ggml_tensor * op);
