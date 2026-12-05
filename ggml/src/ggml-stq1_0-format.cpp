#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-stq1_0-format.h"

#include <idxexec/c_api.h>

#include <cstddef>

static_assert(sizeof(block_stq1_0) == 42, "GGML STQ1_0 block size changed");
static_assert(offsetof(block_stq1_0, qs) == 0, "GGML STQ1_0 code offset changed");
static_assert(offsetof(block_stq1_0, sign) == 32, "GGML STQ1_0 sign offset changed");
static_assert(offsetof(block_stq1_0, d) == 40, "GGML STQ1_0 scale offset changed");

extern "C" int ggml_stq1_0_format_decode_to_float(
        const void * x, int64_t block_count, float * y) {
    if (block_count < 0 || uint64_t(block_count) > UINT64_MAX / 256) return 0;
    return idxexec_v1_decode_stq1_0_row(
            x, uint64_t(block_count), y, uint64_t(block_count) * 256) == IDXEXEC_V1_SUCCESS;
}
