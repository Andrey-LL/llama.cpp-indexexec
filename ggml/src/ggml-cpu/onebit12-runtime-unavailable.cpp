#include "onebit12-runtime.h"

// Keep the call sites linkable when the experimental OneBit12 adapter is not built.
bool ggml_onebit12_sidecar_is_enabled() {
    return false;
}

size_t ggml_onebit12_activation_workspace_size(int, int) {
    return 0;
}

bool ggml_onebit12_prepare_activation_workspace(const char *, int, int,
                                                const void *, void *) {
    return false;
}

bool ggml_onebit12_sidecar_gemv(const char *, int, int, int, int,
                                const void *, const void *, float *) {
    return false;
}
