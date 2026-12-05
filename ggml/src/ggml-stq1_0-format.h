#pragma once

#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define GGML_STQ1_0_LOCAL __attribute__((visibility("hidden")))
#else
#define GGML_STQ1_0_LOCAL
#endif

// Private bridge from GGML's C quantization hooks to the indexed-exec C++
// format decoder. Matrix execution does not use this entry point.
#ifdef __cplusplus
extern "C" {
#endif
GGML_STQ1_0_LOCAL int ggml_stq1_0_format_decode_to_float(
        const void * x, int64_t block_count, float * y);
#ifdef __cplusplus
}
#endif
