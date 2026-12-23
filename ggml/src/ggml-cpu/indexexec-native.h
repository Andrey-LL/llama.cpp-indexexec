#pragma once
#include <stdbool.h>
#include <stddef.h>
struct ggml_tensor;
struct ggml_compute_params;
#ifdef __cplusplus
extern "C" {
#endif
bool ggml_indexexec_native_type(const struct ggml_tensor * t);
bool ggml_indexexec_native_enabled(void);
bool ggml_indexexec_native_supports(const struct ggml_tensor * op);
bool ggml_indexexec_native_work_size(int n_threads,const struct ggml_tensor *op,size_t *size);
bool ggml_indexexec_native_compute(struct ggml_compute_params *params,struct ggml_tensor *op);
#ifdef __cplusplus
}
#endif
