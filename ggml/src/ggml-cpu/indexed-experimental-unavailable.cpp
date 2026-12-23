#include "ggml-cpu-impl.h"
#include "ops.h"

extern "C" size_t ggml_b1i8_work_size(const ggml_tensor *, int) {
    return 0;
}

extern "C" void ggml_compute_forward_b1i8(const ggml_compute_params *, ggml_tensor *) {
    GGML_ABORT("B1I8 execution is not built in this indexed-exec package");
}

extern "C" void ggml_compute_forward_b1i8_get_rows(const ggml_compute_params *, ggml_tensor *) {
    GGML_ABORT("B1I8 execution is not built in this indexed-exec package");
}

extern "C" size_t ggml_qv8_work_size(const ggml_tensor *, int) {
    return 0;
}

extern "C" void ggml_compute_forward_qv8(const ggml_compute_params *, ggml_tensor *) {
    GGML_ABORT("QV8 execution is not built in this indexed-exec package");
}

extern "C" void ggml_compute_forward_qv8_get_rows(const ggml_compute_params *, ggml_tensor *) {
    GGML_ABORT("QV8 execution is not built in this indexed-exec package");
}
