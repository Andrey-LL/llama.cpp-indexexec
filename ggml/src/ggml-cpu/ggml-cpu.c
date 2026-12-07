#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#if defined(GGML_INDEXED_EXEC)
#include "ternary4-runtime.h"
#include "ternary-operation.h"
#endif
#if defined(GGML_INDEXED_EXEC_Q4K)
#include "q4k-runtime.h"
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_I2_S] = {
        .from_float               = NULL,
        // I2_S has no native/scalar dot path. Registered matrices are
        // intercepted by indexed-exec and consume the source F32 vector.
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_I2_V_4] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_IDXEXEC_STRUCT32] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_S64] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_S128] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_F32T] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_S32] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_S16] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_S128_Q8_0] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_0, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_TOKEN_Q8] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_F32, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_Q8_0] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_0, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32_TQ12_Q8_K] = {
        .from_float = NULL, .vec_dot = NULL,
        .vec_dot_type = GGML_TYPE_Q8_K, .nrows = 1,
    },
    [GGML_TYPE_IDXEXEC_MASK32] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ2_0] = {
        .from_float               = quantize_row_pq2_0,
        .vec_dot                  = ggml_vec_dot_pq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
#ifdef GGML_USE_IDXEXEC_STQ1_0
    [GGML_TYPE_STQ1_0] = {
        .from_float               = NULL,
        // STQ1_0 matrix operations are intercepted by the indexed-exec
        // OperationDesc path and use its generated AVX2 pair-v6 leaf.
        // No scalar/native dot fallback is registered for this format.
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
#endif
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_T3P5_0] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_T3B8_0] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_T3P20_0] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_MASK32_0] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_B1I8] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_QV8] = {
        .from_float               = NULL,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
#ifdef GGML_USE_IDXEXEC_TQ1_0
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
#else
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
#endif
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph
    atomic_int  execution_phase; // Runtime phase for phase-specific CPU kernels

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

// PQ2_0 rows can use the author-runtime Q8_K activation format only when the
// row spans whole 256-element activation blocks. Keep Q8_0 for valid 128-wide
// PQ2_0 rows that cannot be represented by Q8_K.
static inline bool ggml_cpu_pq2_needs_q8_0(const struct ggml_tensor * src0) {
    return src0->type == GGML_TYPE_PQ2_0 && (src0->ne[0] % QK_K) != 0;
}

static inline enum ggml_type ggml_cpu_vec_dot_type(const struct ggml_tensor * src0) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return GGML_TYPE_Q8_0;
    }
    return type_traits_cpu[src0->type].vec_dot_type;
}

// For PQ2_0 x Q8_K, the AVX2 dot uses an invariant sum(q) correction for
// every output row. Encode its eight SIMD-lane sums per 128-value half in the
// otherwise-unused-by-this-dot Q8_K bsums slots. This representation is
// private to this quantizer/dot pair; ordinary Q8_K consumers keep standard
// contiguous-16 bsums.
static void quantize_row_q8_K_pq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    GGML_ASSERT(k % QK_K == 0);
    quantize_row_q8_K(x, vy, k);

    block_q8_K * GGML_RESTRICT y = vy;
    for (int64_t ib = 0; ib < k / QK_K; ++ib) {
        for (int half = 0; half < 2; ++half) {
            for (int lane = 0; lane < 8; ++lane) {
                const int offset = (lane & 1) * 16 + lane / 2;
                int32_t sum = 0;
                for (int chunk = 0; chunk < 4; ++chunk) {
                    for (int j = 0; j < 4; ++j) {
                        sum += y[ib].qs[half * 128 + chunk * 32 + offset + 4 * j];
                    }
                }
                GGML_ASSERT(sum >= INT16_MIN && sum <= INT16_MAX);
                y[ib].bsums[half * 8 + lane] = (int16_t) sum;
            }
        }
    }
}

static inline bool ggml_cpu_pq2_q8k_uses_precomputed(const struct ggml_tensor * src0,
                                                     const struct ggml_tensor * src1,
                                                     enum ggml_type vec_dot_type) {
#if defined(__AVX2__) && !defined(GGML_CPU_GENERIC)
    const char * const enabled = getenv("GGML_CPU_PQ2_Q8K_BASELINE_HOIST");
    return enabled != NULL && enabled[0] == '1' && enabled[1] == '\0' &&
           src0->type == GGML_TYPE_PQ2_0 && src1->type == GGML_TYPE_F32 &&
           vec_dot_type == GGML_TYPE_Q8_K;
#else
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    GGML_UNUSED(vec_dot_type);
    return false;
#endif
}

static inline ggml_vec_dot_t ggml_cpu_vec_dot(const struct ggml_tensor * src0,
                                               const struct ggml_tensor * src1,
                                               enum ggml_type vec_dot_type) {
    if (ggml_cpu_pq2_needs_q8_0(src0)) {
        return ggml_vec_dot_pq2_0_q8_0;
    }
    if (ggml_cpu_pq2_q8k_uses_precomputed(src0, src1, vec_dot_type)) {
        return ggml_vec_dot_pq2_0_q8_K_precomputed;
    }
    return type_traits_cpu[src0->type].vec_dot;
}

// Experimental Mask32 activation conversion. Existing Q8_K layout only.
// This file is also embedded in the patch; no ABI or weight format change.
#if defined(GGML_INDEXED_EXEC)
static void mask32_qn_from_q8(const float * x, void * vy, int64_t k, int bits) {
    GGML_ASSERT(k % QK_K == 0 && bits >= 4 && bits <= 7);
    quantize_row_q8_K(x, vy, k);
    block_q8_K * y = vy;
    const int step = 1 << (8 - bits);
    const int limit = (1 << (bits - 1)) - 1;
    for (int64_t b = 0; b < k / QK_K; ++b) {
        block_q8_K * v = y + b;
        v->d *= (float) step; // retain sign of stock GGML scale
        for (int j = 0; j < QK_K; ++j) {
            const int s = v->qs[j];
            const int a = s < 0 ? -s : s;
            int q = a / step;
            const int rem = a % step;
            q += rem > step / 2 || (rem == step / 2 && (q & 1));
            q = MIN(q, limit);
            v->qs[j] = (int8_t) (s < 0 ? -q : q);
        }
        for (int g = 0; g < QK_K / 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += v->qs[16*g + j];
            v->bsums[g] = (int16_t) sum;
        }
    }
}
#define MASK32_QN_WRAPPER(B) \
    static void mask32_q##B(const float * x, void * y, int64_t k) { \
        mask32_qn_from_q8(x, y, k, B); \
    }
MASK32_QN_WRAPPER(7)
MASK32_QN_WRAPPER(6)
MASK32_QN_WRAPPER(5)
MASK32_QN_WRAPPER(4)
#undef MASK32_QN_WRAPPER

static void mask32_l1_q8(const float * x, void * vy, int64_t k) {
    GGML_ASSERT(k % QK_K == 0);
    block_q8_K * y = vy;
    for (int64_t b = 0; b < k / QK_K; ++b, x += QK_K) {
        float amax = 0.0f, l1max = 0.0f;
        for (int j = 0; j < QK_K; j += 4) {
            float l1 = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float a = fabsf(x[j + i]);
                amax = fmaxf(amax, a);
                l1 += a;
            }
            l1max = fmaxf(l1max, l1);
        }
        block_q8_K * v = y + b;
        const float d = fmaxf(amax / 127.0f, l1max / 252.999f);
        if (d == 0.0f && amax == 0.0f) {
            memset(v, 0, sizeof(*v));
            continue;
        }
        // Defensive fallback: the existing exact hybrid handles unsafe Q8.
        if (!(d > 0.0f) || !isfinite(d)) {
            quantize_row_q8_K(x, v, QK_K);
            continue;
        }
        v->d = d;
        bool safe = true;
        for (int j = 0; j < QK_K; j += 4) {
            int sum = 0;
            for (int i = 0; i < 4; ++i) {
                const float z = nearbyintf(x[j + i] / d);
                const int q = (int) fmaxf(-127.0f, fminf(127.0f, z));
                v->qs[j+i] = (int8_t) q;
                sum += q < 0 ? -q : q;
            }
            safe = safe && sum <= 255;
        }
        if (!safe) {
            quantize_row_q8_K(x, v, QK_K);
            continue;
        }
        for (int g = 0; g < QK_K / 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) sum += v->qs[16*g + j];
            v->bsums[g] = (int16_t) sum;
        }
    }
}

static void mask32_activation_trace(int phase, const char * mode) {
    const char * enabled = getenv("GGML_CPU_MASK32_ACT_TRACE");
    if (!enabled || strcmp(enabled, "1") != 0) return;
    static atomic_int emitted[3] = {
        ATOMIC_VAR_INIT(0), ATOMIC_VAR_INIT(0), ATOMIC_VAR_INIT(0),
    };
    const int slot = phase == GGML_CPU_EXECUTION_PHASE_PREFILL ? 0 :
            phase == GGML_CPU_EXECUTION_PHASE_DECODE ? 1 : 2;
    if (atomic_fetch_add_explicit(&emitted[slot], 1, memory_order_relaxed) >= 8) return;
    const char * phase_name = phase == GGML_CPU_EXECUTION_PHASE_PREFILL ? "prefill" :
            phase == GGML_CPU_EXECUTION_PHASE_DECODE ? "decode" : "none";
    fprintf(stderr, "MASK32_ACT_SELECTED phase=%s mode=%s\n", phase_name,
            mode ? mode : "q8");
}

static ggml_from_float_t mask32_experimental_quantizer(
        const struct ggml_tensor * src0, const struct ggml_tensor * src1,
        enum ggml_type vec_dot_type, int phase) {
    if (src0->type != GGML_TYPE_IDXEXEC_MASK32 || src1->type != GGML_TYPE_F32 ||
            vec_dot_type != GGML_TYPE_Q8_K) return NULL;
    const char * mode = NULL;
    if (phase == GGML_CPU_EXECUTION_PHASE_PREFILL) {
        mode = getenv("GGML_CPU_MASK32_ACT_PREFILL");
    } else if (phase == GGML_CPU_EXECUTION_PHASE_DECODE) {
        mode = getenv("GGML_CPU_MASK32_ACT_DECODE");
    }
    mask32_activation_trace(phase, mode);
    if (!mode || !strcmp(mode, "q8")) return NULL;
    if (!strcmp(mode, "l1q8")) return mask32_l1_q8;
    if (!strcmp(mode, "q7")) return mask32_q7;
    if (!strcmp(mode, "q6")) return mask32_q6;
    if (!strcmp(mode, "q5")) return mask32_q5;
    if (!strcmp(mode, "q4")) return mask32_q4;
    GGML_ABORT("unknown Mask32 experimental activation mode: %s", mode);
    return NULL;
}
#endif

static inline ggml_from_float_t ggml_cpu_from_float(const struct ggml_tensor * src0,
                                                     const struct ggml_tensor * src1,
                                                     enum ggml_type vec_dot_type, int phase) {
#if defined(GGML_INDEXED_EXEC)
    ggml_from_float_t candidate = mask32_experimental_quantizer(src0, src1, vec_dot_type, phase);
    if (candidate) return candidate;
#else
    GGML_UNUSED(phase);
#endif
    if (ggml_cpu_pq2_q8k_uses_precomputed(src0, src1, vec_dot_type)) {
        return quantize_row_q8_K_pq2_0;
    }
    return type_traits_cpu[vec_dot_type].from_float;
}

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    GGML_UNUSED(type);
    enum ggml_type const vec_dot_type = ggml_cpu_vec_dot_type(src0);
    ggml_vec_dot_t const vec_dot      = ggml_cpu_vec_dot(src0, src1, vec_dot_type);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                    memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
    }
}


// Optional quality-calibration capture for post-training quantization.
// Enabled only when GGML_B1I8_CALIB_CAPTURE_DIR is set.  Thread 0 appends
// real src1 vectors for each linear weight tensor as raw IEEE-FP16 rows:
//   <dir>/<safe tensor name>.calib-w<width>.f16
// The Python pipeline converts these bounded raw files to per-tensor .npy.
static void ggml_b1i8_capture_matmul_input(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * src0,
        const struct ggml_tensor * src1) {
    if (params->ith != 0) {
        return;
    }

    const char * dir = getenv("GGML_B1I8_CALIB_CAPTURE_DIR");
    if (dir == NULL || dir[0] == '\0' || src0 == NULL || src1 == NULL) {
        return;
    }

    // Capture ordinary 2-D linear weights and a tied token embedding when it
    // is used as the LM head through MUL_MAT. GET_ROWS is captured separately.
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src0->name[0] == '\0') {
        return;
    }
    const bool tied_token_embedding = strcmp(src0->name, "token_embd.weight") == 0;
    if ((!tied_token_embedding && strstr(src0->name, "embed") != NULL) ||
        strstr(src0->name, "norm") != NULL ||
        strstr(src0->name, "rope") != NULL ||
        strstr(src0->name, "position") != NULL ||
        strstr(src0->name, "bias") != NULL) {
        return;
    }

    const int64_t width = src0->ne[0];
    if (width <= 0 || src1->ne[0] != width) {
        return;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return;
    }

    int64_t max_rows = 256;
    const char * max_rows_env = getenv("GGML_B1I8_CALIB_MAX_ROWS");
    if (max_rows_env != NULL && max_rows_env[0] != '\0') {
        const long long parsed = atoll(max_rows_env);
        if (parsed > 0) {
            max_rows = parsed;
        }
    }

    char safe[GGML_MAX_NAME];
    size_t si = 0;
    for (size_t i = 0; src0->name[i] != '\0' && si + 1 < sizeof(safe); ++i) {
        const unsigned char c = (unsigned char) src0->name[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        safe[si++] = ok ? (char) c : '_';
    }
    safe[si] = '\0';

    char path[4096];
    const int nw = snprintf(path, sizeof(path), "%s/%s.calib-w%" PRId64 ".f16", dir, safe, width);
    if (nw <= 0 || (size_t) nw >= sizeof(path)) {
        return;
    }

    FILE * f = fopen(path, "ab+");
    if (f == NULL) {
        return;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return;
    }
    const long end = ftell(f);
    if (end < 0) {
        fclose(f);
        return;
    }

    const int64_t row_bytes = width * (int64_t) sizeof(ggml_fp16_t);
    int64_t have_rows = row_bytes > 0 ? (int64_t) end / row_bytes : max_rows;
    int64_t remaining = max_rows - have_rows;
    if (remaining <= 0) {
        fclose(f);
        return;
    }

    ggml_fp16_t * temp = NULL;
    if (src1->type == GGML_TYPE_F32) {
        temp = (ggml_fp16_t *) malloc((size_t) width * sizeof(ggml_fp16_t));
        if (temp == NULL) {
            fclose(f);
            return;
        }
    }

    for (int64_t i3 = 0; i3 < src1->ne[3] && remaining > 0; ++i3) {
        for (int64_t i2 = 0; i2 < src1->ne[2] && remaining > 0; ++i2) {
            for (int64_t i1 = 0; i1 < src1->ne[1] && remaining > 0; ++i1) {
                const char * row = (const char *) src1->data +
                    i1 * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3];

                if (src1->type == GGML_TYPE_F16) {
                    if (fwrite(row, sizeof(ggml_fp16_t), (size_t) width, f) != (size_t) width) {
                        remaining = 0;
                        break;
                    }
                } else {
                    ggml_fp32_to_fp16_row((const float *) row, temp, width);
                    if (fwrite(temp, sizeof(ggml_fp16_t), (size_t) width, f) != (size_t) width) {
                        remaining = 0;
                        break;
                    }
                }
                --remaining;
            }
        }
    }

    free(temp);
    fclose(f);
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    ggml_b1i8_capture_matmul_input(params, src0, src1);

    // B1I8 owns its complete worker partition and synchronization. It must
    // bypass the generic chunk loop, otherwise the whole matmul is repeated
    // once per generic chunk.
    if (src0->type == GGML_TYPE_B1I8) {
        ggml_compute_forward_b1i8(params, dst);
        return;
    }
    #if defined(GGML_INDEXED_EXEC)
    if (src0->type == GGML_TYPE_QV8) {
        ggml_compute_forward_qv8(params, dst);
        return;
    }
    #endif

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type native_vec_dot_type = ggml_cpu_vec_dot_type(src0);
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if defined(GGML_INDEXED_EXEC_Q4K)
    const bool q4k_lut_candidate = !params->use_ref && ggml_q4k_lut_enabled() &&
            src0->type == GGML_TYPE_Q4_K && src1->type == GGML_TYPE_F32 &&
            src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[1] == 1 &&
            src1->ne[0] == src0->ne[0] && src0->ne[0] % QK_K == 0;
#else
    const bool q4k_lut_candidate = false;
#endif
#if defined(GGML_INDEXED_EXEC)
    const bool indexed_ternary_weights = ggml_indexed_ternary_tensor_enabled(src0);
    const enum ggml_type indexed_ternary_activation_type =
            (src0->type == GGML_TYPE_I2_S || src0->type == GGML_TYPE_I2_V_4)
            ? GGML_TYPE_F32 : (src0->type == GGML_TYPE_STQ1_0 ||
                               src0->type == GGML_TYPE_TQ1_0 ||
                               src0->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                               src0->type == GGML_TYPE_IDXEXEC_MASK32)
                    ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    const bool operation_desc_ternary_candidate = indexed_ternary_weights &&
            (src1->type == GGML_TYPE_F32 || src1->type == indexed_ternary_activation_type) &&
            src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->ne[2] == 1 && src1->ne[3] == 1 &&
            src1->ne[1] > 0 && src1->ne[0] == src0->ne[0];
    const bool indexed_ternary4_candidate = !params->use_ref &&
            (src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_PQ2_0) &&
            (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_0) &&
            src0->ne[2] == 1 && src0->ne[3] == 1 &&
            src1->ne[2] == 1 && src1->ne[3] == 1 && src1->ne[1] > 0 &&
            src1->ne[0] == src0->ne[0] &&
            ggml_ternary4_tensor_supported(src0->name, ne00, ne01);
    const int indexed_ternary4_phase = ggml_threadpool_get_execution_phase(params->threadpool);
    const bool indexed_ternary4_bytepair_active = indexed_ternary4_candidate &&
            ggml_ternary4_bytepair_mode_enabled_for(src0->name, false, indexed_ternary4_phase);
    static atomic_int ternary4_phase_trace_enabled = -1;
    int trace_enabled = atomic_load_explicit(&ternary4_phase_trace_enabled, memory_order_relaxed);
    if (trace_enabled < 0) {
        const char * trace_env = getenv("GGML_CPU_TERNARY4_PHASE_TRACE");
        const int value = trace_env && trace_env[0] != '0';
        int expected = -1;
        atomic_compare_exchange_strong_explicit(&ternary4_phase_trace_enabled, &expected, value,
                memory_order_relaxed, memory_order_relaxed);
        trace_enabled = atomic_load_explicit(&ternary4_phase_trace_enabled, memory_order_relaxed);
    }
    static atomic_int ternary4_phase_trace_count = 0;
    if (indexed_ternary4_candidate && trace_enabled &&
            atomic_fetch_add_explicit(&ternary4_phase_trace_count, 1, memory_order_relaxed) < 1024) {
        fprintf(stderr, "TERNARY4_MATMUL_PHASE_TRACE pool=%p name=%s phase=%d bytepair=%d rows=%lld\n",
                (void *) params->threadpool, src0->name, indexed_ternary4_phase, indexed_ternary4_bytepair_active,
                (long long) src1->ne[1]);
    }
    const bool direct_q4_candidate = indexed_ternary4_candidate && src1->type == GGML_TYPE_F32 &&
            ggml_ternary4_direct_q4_enabled(false);
#else
    const bool indexed_ternary_weights = false;
    const bool operation_desc_ternary_candidate = false;
    const enum ggml_type indexed_ternary_activation_type =
            (src0->type == GGML_TYPE_I2_S || src0->type == GGML_TYPE_I2_V_4)
            ? GGML_TYPE_F32 : (src0->type == GGML_TYPE_STQ1_0 ||
                               src0->type == GGML_TYPE_TQ1_0 ||
                               src0->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                               src0->type == GGML_TYPE_IDXEXEC_MASK32)
                    ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    const bool indexed_ternary4_candidate = false;
    const bool indexed_ternary4_bytepair_active = false;
    const bool direct_q4_candidate = false;
#endif
#if defined(GGML_INDEXED_EXEC)
    if (indexed_ternary_weights && !operation_desc_ternary_candidate) {
        GGML_ABORT("indexed-exec ternary MUL_MAT contract is unsupported for tensor %s", src0->name);
    }
#endif
    if ((src0->type == GGML_TYPE_I2_S || src0->type == GGML_TYPE_I2_V_4) &&
        !indexed_ternary_weights) {
        GGML_ABORT("I2_V ternary MUL_MAT requires its registered indexed-exec contract: %s", src0->name);
    }
    // OperationDesc declares the activation block format for each registered
    // ternary storage contract. Preserve STQ1_0's author Q8_K contract while
    // the two-bit indexed path continues to consume Q8_0.
    const enum ggml_type vec_dot_type = operation_desc_ternary_candidate
            ? indexed_ternary_activation_type
            : indexed_ternary4_candidate ? GGML_TYPE_Q8_0 : native_vec_dot_type;
    ggml_from_float_t const from_float = ggml_cpu_from_float(src0, src1, vec_dot_type,
            ggml_threadpool_get_execution_phase(params->threadpool));
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    const bool indexed_ternary4_must_run = indexed_ternary4_candidate &&
            (src1->type == GGML_TYPE_Q8_0 || indexed_ternary4_bytepair_active ||
             direct_q4_candidate);
    if (src1_cont && !q4k_lut_candidate && !indexed_ternary4_must_run &&
        !operation_desc_ternary_candidate) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type && !direct_q4_candidate) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        // F16 src1 converts straight to float, so wdata rows must be floats; a quantized vec_dot_type would overrun the buffer
        GGML_ASSERT(src1->type == GGML_TYPE_F32 ||
                    (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const char * src1_block = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    char * dst_block = wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    const int64_t n_block = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F32) {
                        from_float((const float *) src1_block, dst_block, n_block);
                    } else {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_block, (float *) dst_block, n_block);
                    }
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if defined(GGML_INDEXED_EXEC)
#if defined(GGML_INDEXED_EXEC_Q4K)
    if (q4k_lut_candidate &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne11 == 1 &&
        ne10 == ne00 && ne00 % QK_K == 0) {
        const size_t rows = (size_t) ne01;
        const size_t chunk = rows / (size_t) nth;
        const size_t rem = rows % (size_t) nth;
        const size_t begin = chunk * (size_t) ith + rem * (size_t) ith / (size_t) nth;
        const size_t end = chunk * (size_t) (ith + 1) + rem * (size_t) (ith + 1) / (size_t) nth;
        if (begin != end && !ggml_q4k_lut_compute_q8(src0, params->wdata, (float *) dst->data,
                                                     begin, end - begin)) {
            GGML_ABORT("Q4_K LUT matvec failed");
        }
        return;
    }
#endif

    if (operation_desc_ternary_candidate &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne10 == ne00 && ne11 > 0) {
        const size_t input_rows = (size_t) ne11;
        const size_t output_rows = (size_t) ne01;
        const size_t q8_row_bytes = ggml_row_size(vec_dot_type, ne10);
        if (q8_row_bytes == 0 || input_rows > SIZE_MAX / q8_row_bytes) {
            GGML_ABORT("indexed-exec ternary Q8 row size overflow");
        }
        const size_t q8_bytes = src1->type == GGML_TYPE_F32 &&
                src0->type != GGML_TYPE_I2_S && src0->type != GGML_TYPE_I2_V_4
                ? q8_row_bytes * input_rows : 0;
        const size_t batch_tiles = (output_rows + 31) / 32;
        const size_t batch_rows = MIN((size_t) 4, input_rows);
        const bool batch_task_count_safe = batch_tiles != 0 &&
                batch_tiles <= (size_t) INT_MAX;
        const size_t batch_row_groups = batch_rows == 0 ? 0 : input_rows / batch_rows +
                (input_rows % batch_rows != 0);
        const size_t batch_workspace_bytes = input_rows > 1 &&
                batch_row_groups >= (size_t) nth && batch_task_count_safe &&
                ggml_indexed_ternary_prefill_batch_enabled_for(src0)
                ? ggml_indexed_ternary_batch_workspace_size(src0, input_rows) : 0;
        const size_t batch_workspace_alignment = batch_workspace_bytes != 0
                ? ggml_indexed_ternary_batch_workspace_alignment(src0, input_rows) : 0;
        const bool use_prefill_batch = batch_workspace_bytes != 0 &&
                batch_workspace_alignment != 0;
        const size_t scratch_bytes = use_prefill_batch ? batch_workspace_bytes :
                ggml_indexed_ternary_workspace_size(src0);
        const size_t scratch_alignment = use_prefill_batch ? batch_workspace_alignment :
                ggml_indexed_ternary_workspace_alignment(src0);
        if (scratch_alignment == 0 || q8_bytes > SIZE_MAX - (scratch_alignment - 1) ||
            scratch_bytes > SIZE_MAX - (scratch_alignment - 1)) {
            GGML_ABORT("indexed-exec ternary activation workspace overflow");
        }
        if ((q8_bytes != 0 || scratch_bytes != 0) && params->wdata == NULL) {
            GGML_ABORT("indexed-exec ternary workspace is missing");
        }
        const uintptr_t q8_end_address = (uintptr_t) params->wdata + q8_bytes;
        if (q8_end_address < (uintptr_t) params->wdata) {
            GGML_ABORT("indexed-exec ternary workspace address overflow");
        }
        const size_t scratch_padding = (scratch_alignment -
                q8_end_address % scratch_alignment) % scratch_alignment;
        const size_t scratch_offset = q8_bytes + scratch_padding;
        const size_t scratch_remainder = scratch_bytes % scratch_alignment;
        const size_t scratch_stride = scratch_remainder == 0 ? scratch_bytes :
                scratch_bytes + (scratch_alignment - scratch_remainder);
        const bool split_rows = input_rows >= (size_t) nth;
        if (!use_prefill_batch && !split_rows && input_rows > SIZE_MAX / (size_t) nth) {
            GGML_ABORT("indexed-exec ternary activation workspace overflow");
        }
        const size_t scratch_count = use_prefill_batch ? (size_t) nth :
                (split_rows ? input_rows : input_rows * (size_t) nth);
        if (scratch_count != 0 && scratch_stride > SIZE_MAX / scratch_count) {
            GGML_ABORT("indexed-exec ternary activation workspace overflow");
        }
        size_t scratch_total = scratch_count * scratch_stride;
        if (scratch_offset > params->wsize ||
            scratch_total > params->wsize - scratch_offset) {
            GGML_ABORT("indexed-exec ternary workspace exceeds the CPU plan");
        }
        char * scratch_base = params->wdata
                ? (char *) params->wdata + scratch_offset : NULL;

        // Mask32 small-M: each activation row is prepared once. Reuse the
        // existing excess per-worker scratch, not a new persistent cache.
        if (src0->type == GGML_TYPE_IDXEXEC_MASK32 && !use_prefill_batch &&
                !split_rows && nth > 1 && scratch_base &&
                scratch_stride >= sizeof(void *)) {
            const size_t shared_bytes = ggml_indexed_ternary_batch_workspace_size(src0, 1);
            const size_t shared_align = ggml_indexed_ternary_batch_workspace_alignment(src0, 1);
            if (shared_bytes != 0 && shared_bytes <= scratch_bytes &&
                    shared_align != 0 && scratch_alignment % shared_align == 0) {
                const size_t tiles = output_rows / 32 + (output_rows % 32 != 0);
                const size_t workers = (size_t) nth;
                const size_t active = MIN(tiles, workers);
                GGML_ASSERT(active > 0);
                const char * shared_lut_profile = getenv("GGML_CPU_TERNARY4_PROFILE");
                if (ith == 0 && shared_lut_profile && shared_lut_profile[0] == '1') {
                    fprintf(stderr,
                            "[ternary4-runtime] Mask32 dense shared-LUT M=%zu N=%zu workers=%zu active=%zu\n",
                            input_rows, output_rows, workers, active);
                }
                // The old allocation is input_rows * nth * scratch_stride.
                // Plane 0 holds input_rows LUTs. Plane 1 holds context pointers.
                // memcpy avoids introducing an alignment requirement for pointers.
                char * contexts = scratch_base + input_rows * scratch_stride;
                if ((size_t) ith < input_rows) {
                    const size_t row = (size_t) ith;
                    const void * q8_row = src1->type == vec_dot_type
                            ? (const char *) src1->data + row * (size_t) nb11
                            : (const char *) params->wdata + row * q8_row_bytes;
                    void * ctx = NULL;
                    if (!ggml_indexed_ternary_prepare_batch(src0, 1, q8_row,
                            q8_row_bytes, scratch_base + row * scratch_stride,
                            shared_bytes, active, &ctx) || !ctx) {
                        GGML_ABORT("Mask32 shared dense activation preparation failed");
                    }
                    memcpy(contexts + row * sizeof(ctx), &ctx, sizeof(ctx));
                }
                ggml_barrier(params->threadpool);
                const size_t w = (size_t) ith;
                const size_t first = tiles / workers * w + MIN(w, tiles % workers);
                const size_t count = tiles / workers + (w < tiles % workers);
                if (count != 0) {
                    const size_t begin = first * 32;
                    const size_t end = first + count == tiles
                            ? output_rows : (first + count) * 32;
                    for (size_t row = 0; row < input_rows; ++row) {
                        void * ctx = NULL;
                        memcpy(&ctx, contexts + row * sizeof(ctx), sizeof(ctx));
                        void * output = (char *) dst->data + row * (size_t) nb1;
                        // The existing batch API destroys ctx after exactly
                        // active successful calls; each worker calls once per row.
                        if (!ggml_indexed_ternary_execute_batch_tile(ctx, 0, 1,
                                begin, end - begin, output, (size_t) nb1, (size_t) nb1)) {
                            GGML_ABORT("Mask32 shared dense execution failed");
                        }
                    }
                }
                return;
            }
        }

        if (use_prefill_batch) {
            const size_t row_block = batch_rows;
            const size_t row_groups = input_rows / row_block +
                    (input_rows % row_block != 0);
            const void * q8_batch = src1->type == vec_dot_type
                    ? src1->data : params->wdata;
            const size_t q8_row_stride = src1->type == vec_dot_type
                    ? (size_t) nb11 : q8_row_bytes;
            const size_t output_row_stride = (size_t) nb1;
            if (!q8_batch || output_rows > SIZE_MAX / sizeof(float) ||
                output_row_stride < output_rows * sizeof(float) ||
                input_rows > SIZE_MAX / output_row_stride ||
                (input_rows > 1 && q8_row_stride > SIZE_MAX / (input_rows - 1))) {
                GGML_ABORT("indexed-exec ternary batch buffer layout is invalid");
            }
            // Assign complete row blocks to workers. Each worker owns an
            // independent activation workspace, prepares its block once,
            // then walks all output tiles without a barrier per block.
            void * activation_workspace = scratch_base + (size_t) ith * scratch_stride;
            for (size_t group = (size_t) ith; group < row_groups; group += (size_t) nth) {
                const size_t row_begin = group * row_block;
                const size_t row_count = MIN(row_block, input_rows - row_begin);
                const void * q8_group = (const char *) q8_batch +
                        row_begin * q8_row_stride;
                void * context = NULL;
                if (!ggml_indexed_ternary_prepare_batch(src0, row_count,
                        q8_group, q8_row_stride, activation_workspace,
                        batch_workspace_bytes, 1, &context) || !context) {
                    GGML_ABORT("indexed-exec batched OperationDesc preparation failed");
                }
                void * output_group = (char *) dst->data + row_begin * output_row_stride;
                const size_t group_output_bytes = row_count * output_row_stride;
                if (!ggml_indexed_ternary_execute_batch_tile(context,
                        0, row_count, 0, output_rows, output_group,
                        group_output_bytes, output_row_stride)) {
                    GGML_ABORT("indexed-exec batched OperationDesc tile execution failed");
                }
            }
            return;
        }

        size_t row_begin = 0;
        size_t row_end = input_rows;
        if (split_rows) {
            const size_t chunk = input_rows / (size_t) nth;
            const size_t rem = input_rows % (size_t) nth;
            row_begin = chunk * (size_t) ith + rem * (size_t) ith / (size_t) nth;
            row_end = chunk * (size_t) (ith + 1) + rem * (size_t) (ith + 1) / (size_t) nth;
        }
        if (split_rows) {
            for (size_t row = row_begin; row < row_end; ++row) {
                const void * q8_row = src1->type == vec_dot_type
                        ? (const char *) src1->data + row * (size_t) nb11
                        : (const char *) params->wdata + row * q8_row_bytes;
                const size_t workspace_index = split_rows
                        ? row : (size_t) ith * input_rows + row;
                void * row_workspace = scratch_stride != 0
                        ? scratch_base + workspace_index * scratch_stride : NULL;
                float * output_row = (float *) ((char *) dst->data + row * (size_t) nb1);
                if (!ggml_indexed_ternary_execute_row(src0, q8_row, q8_row_bytes,
                        output_row, (size_t) nb1, 0, output_rows,
                        row_workspace, scratch_bytes)) {
                    GGML_ABORT("indexed-exec ternary OperationDesc execution failed");
                }
            }
        } else {
            const size_t tiles = output_rows / 32 + (output_rows % 32 != 0);
            if (tiles == 0) {
                GGML_ABORT("indexed-exec ternary output tile count overflow");
            }
            const size_t worker_count = (size_t) nth;
            const size_t worker_index = (size_t) ith;
            const size_t base_tiles = tiles / worker_count;
            const size_t extra_tiles = tiles % worker_count;
            const size_t worker_tile_begin = base_tiles * worker_index +
                    MIN(worker_index, extra_tiles);
            const size_t worker_tile_count = base_tiles +
                    (worker_index < extra_tiles ? 1 : 0);

            // Dense decode has few activation rows and many output tiles.
            // Give each worker one contiguous tile range, then prepare each
            // row's activation LUT once for that whole range. Preparing one
            // 32-column tile per queued task rebuilt the same LUT repeatedly
            // and made the amount of preparation grow with N.
            if (worker_tile_count != 0) {
                const size_t worker_tile_end = worker_tile_begin + worker_tile_count;
                const size_t column_begin = worker_tile_begin * 32;
                const size_t column_end = worker_tile_end == tiles
                        ? output_rows : worker_tile_end * 32;
                const size_t column_count = column_end - column_begin;
                for (size_t row = 0; row < input_rows; ++row) {
                    const void * q8_row = src1->type == vec_dot_type
                            ? (const char *) src1->data + row * (size_t) nb11
                            : (const char *) params->wdata + row * q8_row_bytes;
                    const size_t workspace_index = (size_t) ith * input_rows + row;
                    void * row_workspace = scratch_stride != 0
                            ? scratch_base + workspace_index * scratch_stride : NULL;
                    float * output_row = (float *) ((char *) dst->data + row * (size_t) nb1);
                    if (!ggml_indexed_ternary_execute_row(src0, q8_row, q8_row_bytes,
                            output_row, (size_t) nb1, column_begin, column_count,
                            row_workspace, scratch_bytes)) {
                        GGML_ABORT("indexed-exec ternary OperationDesc execution failed");
                    }
                }
            }
        }
        return;
    }

    const bool ternary4_matvec_shape =
        (src0->type == GGML_TYPE_PTQ1_0 || src0->type == GGML_TYPE_PQ2_0 || src0->type == GGML_TYPE_Q2_0) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_0) &&
        ne02 == 1 && ne03 == 1 &&
        ne12 == 1 && ne13 == 1 && ne11 > 0 && ne10 == ne00;
    const bool ternary4_indexed_matvec = !params->use_ref && ternary4_matvec_shape &&
        ggml_ternary4_tensor_supported(src0->name, ne00, ne01);
    if (!params->use_ref && ternary4_matvec_shape && !ternary4_indexed_matvec) {
        ggml_ternary4_report_nonindexed_fallback(src0->name, ne00, ne01);
    }

    if (ternary4_indexed_matvec) {
        const size_t input_rows = (size_t) ne11;
        const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0, ne10);
        if (q8_row_bytes == 0 || input_rows > SIZE_MAX / q8_row_bytes) {
            GGML_ABORT("ternary4 MUL_MAT Q8 workspace size overflow");
        }
        const size_t q8_bytes = src1->type == GGML_TYPE_F32 ? q8_row_bytes * input_rows : 0;
        if (q8_bytes > SIZE_MAX - (GGML_CACHE_LINE - 1)) {
            GGML_ABORT("ternary4 MUL_MAT Q8 workspace alignment overflow");
        }
        const size_t scratch_offset = (q8_bytes + GGML_CACHE_LINE - 1) &
                                      ~(size_t)(GGML_CACHE_LINE - 1);
        const size_t workspace_bytes = ggml_ternary4_workspace_size(ne10, nth);
        if (workspace_bytes == 0 || workspace_bytes > SIZE_MAX - (GGML_CACHE_LINE - 1)) {
            GGML_ABORT("ternary4 MUL_MAT activation workspace size overflow");
        }
        const size_t workspace_stride = (workspace_bytes + GGML_CACHE_LINE - 1) &
                                        ~(size_t)(GGML_CACHE_LINE - 1);
        if (input_rows > (SIZE_MAX - scratch_offset) / workspace_stride) {
            GGML_ABORT("ternary4 MUL_MAT activation workspace size overflow");
        }
        void * scratch_base = (char *) params->wdata + scratch_offset;
        const size_t row_chunk = input_rows / (size_t) nth;
        const size_t row_rem = input_rows % (size_t) nth;
        const size_t row_begin = row_chunk * (size_t) ith + row_rem * (size_t) ith / (size_t) nth;
        const size_t row_end = row_chunk * (size_t) (ith + 1) +
                               row_rem * (size_t) (ith + 1) / (size_t) nth;
        for (size_t row = row_begin; row < row_end; ++row) {
            const void * q8_row = direct_q4_candidate ? NULL :
                    (src1->type == GGML_TYPE_Q8_0
                        ? (const char *) src1->data + row * nb11
                        : (const char *) params->wdata + row * q8_row_bytes);
            const float * f32_row = direct_q4_candidate ? (const float *)
                    ((const char *) src1->data + row * nb11) : NULL;
            void * row_workspace = (char *) scratch_base + row * workspace_stride;
            if (!ggml_ternary4_prepare_activation_workspace(ne10, src0->name, ne01, false, q8_row,
                                                            f32_row, row_workspace,
                                                            ggml_threadpool_get_execution_phase(params->threadpool))) {
                GGML_ABORT("ternary4 activation table preparation failed");
            }
        }
        ggml_barrier(params->threadpool);
        const size_t tiles = ((size_t) ne01 + 31) / 32;
        if (tiles == 0 || input_rows > SIZE_MAX / tiles) {
            GGML_ABORT("ternary4 tile task count overflow");
        }
        const size_t total_tasks = input_rows * tiles;
        const char * tile_major_env = getenv("GGML_CPU_TERNARY4_PREFILL_WEIGHT_TILE_MAJOR");
        const bool weight_tile_major = tile_major_env != NULL && tile_major_env[0] != '\0' &&
                                       strcmp(tile_major_env, "0") != 0;
        static atomic_flag batch_dispatch_reported = ATOMIC_FLAG_INIT;
        if (input_rows > 1 && !atomic_flag_test_and_set_explicit(
                    &batch_dispatch_reported, memory_order_relaxed)) {
            fprintf(stderr, "[ternary4-runtime] batched MUL_MAT rows=%zu output_tiles=%zu\n",
                    input_rows, tiles);
        }
        const char * batch2_env = getenv("GGML_CPU_TERNARY4_PREFILL_BATCH2");
        const bool use_pair_batch2 = batch2_env != NULL && batch2_env[0] != '\0' &&
                                     strcmp(batch2_env, "0") != 0 && input_rows > 1 &&
                                     !ggml_ternary4_operation_desc_enabled() &&
                                     !ggml_ternary4_bytepair_mode_enabled_for(src0->name, false,
                                             ggml_threadpool_get_execution_phase(params->threadpool));
        if (use_pair_batch2) {
            const size_t row_pairs = (input_rows + 1) / 2;
            if (row_pairs > SIZE_MAX / tiles) {
                GGML_ABORT("ternary4 pair-batch2 task count overflow");
            }
            const size_t pair_tasks = row_pairs * tiles;
            const size_t task_chunk = pair_tasks / (size_t) nth;
            const size_t task_rem = pair_tasks % (size_t) nth;
            const size_t task_begin = task_chunk * (size_t) ith +
                                      task_rem * (size_t) ith / (size_t) nth;
            const size_t task_end = task_chunk * (size_t) (ith + 1) +
                                    task_rem * (size_t) (ith + 1) / (size_t) nth;
            for (size_t task = task_begin; task < task_end; ++task) {
                const size_t pair = weight_tile_major ? task % row_pairs : task / tiles;
                const size_t tile = weight_tile_major ? task / row_pairs : task % tiles;
                const size_t row0 = pair * 2;
                void * workspace0 = (char *) scratch_base + row0 * workspace_stride;
                float values0[32];
                const size_t output_begin = tile * 32;
                const size_t valid = MIN((size_t) 32, (size_t) ne01 - output_begin);
                char * output0 = (char *) dst->data + row0 * nb1;
                if (row0 + 1 < input_rows) {
                    void * workspace1 = (char *) scratch_base + (row0 + 1) * workspace_stride;
                    float values1[32];
                    if (!ggml_ternary4_compute_tile_pair2(src0->name, ne00, ne01, tile,
                            (size_t) ith, (size_t) nth, workspace0, workspace1, values0, values1)) {
                        GGML_ABORT("ternary4 pair-batch2 matrix tile execution failed");
                    }
                    char * output1 = (char *) dst->data + (row0 + 1) * nb1;
                    memcpy(output1 + output_begin * nb0, values1, valid * sizeof(float));
                } else if (!ggml_ternary4_compute_tile(src0->name, ne00, ne01,
                        (size_t) ne01, tile, (size_t) ith, (size_t) nth, workspace0,
                        output0, (size_t) nb1, (size_t) nb0)) {
                    GGML_ABORT("ternary4 odd-tail matrix tile execution failed");
                }
                if (row0 + 1 < input_rows) {
                    memcpy(output0 + output_begin * nb0, values0, valid * sizeof(float));
                }
            }
            static atomic_flag pair_batch2_reported = ATOMIC_FLAG_INIT;
            if (!atomic_flag_test_and_set_explicit(&pair_batch2_reported, memory_order_relaxed)) {
                fprintf(stderr, "[ternary4-runtime] prefill pair-batch2 rows=%zu output_tiles=%zu weight_tile_major=%d\n",
                        input_rows, tiles, (int) weight_tile_major);
            }
            return;
        }
        const size_t task_chunk = total_tasks / (size_t) nth;
        const size_t task_rem = total_tasks % (size_t) nth;
        const size_t task_begin = task_chunk * (size_t) ith +
                                  task_rem * (size_t) ith / (size_t) nth;
        const size_t task_end = task_chunk * (size_t) (ith + 1) +
                                task_rem * (size_t) (ith + 1) / (size_t) nth;
        if (!weight_tile_major) {
            size_t task = task_begin;
            while (task < task_end) {
                const size_t row = task / tiles;
                const size_t first_tile = task % tiles;
                const size_t row_task_end = (row + 1) * tiles;
                const size_t range_end = MIN(task_end, row_task_end);
                const size_t tile_count = range_end - task;
                void * row_workspace = (char *) scratch_base + row * workspace_stride;
                char * output_row = (char *) dst->data + row * nb1;
                if (!ggml_ternary4_compute_tiles(src0->name, ne00, ne01,
                        (size_t) ne01, first_tile, tile_count, (size_t) ith,
                        (size_t) nth, row_workspace, output_row,
                        (size_t) nb1, (size_t) nb0)) {
                    GGML_ABORT("ternary4 matrix tile range execution failed");
                }
                task = range_end;
            }
        } else {
            for (size_t task = task_begin; task < task_end; ++task) {
                const size_t row = task % input_rows;
                const size_t tile = task / input_rows;
                void * row_workspace = (char *) scratch_base + row * workspace_stride;
                char * output_row = (char *) dst->data + row * nb1;
                if (!ggml_ternary4_compute_tile(src0->name, ne00, ne01, (size_t) ne01, tile,
                        (size_t) ith, (size_t) nth, row_workspace, output_row,
                        (size_t) nb1, (size_t) nb0)) {
                    GGML_ABORT("ternary4 matrix tile execution failed");
                }
            }
        }
        if (weight_tile_major) {
            static atomic_flag tile_major_reported = ATOMIC_FLAG_INIT;
            if (!atomic_flag_test_and_set_explicit(&tile_major_reported, memory_order_relaxed)) {
                fprintf(stderr, "[ternary4-runtime] prefill weight-tile-major rows=%zu output_tiles=%zu\n",
                        input_rows, tiles);
            }
        }
        return;
    }
#endif

#if GGML_USE_LLAMAFILE
    if (src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

struct ggml_cpu_mmid_phase_worker_profile {
    atomic_uint_fast64_t calls;
    atomic_uint_fast64_t q8_work_us;
    atomic_uint_fast64_t split_init_wait_us;
    atomic_uint_fast64_t q8_wait_us;
    atomic_uint_fast64_t workspace_work_us;
    atomic_uint_fast64_t workspace_wait_us;
    atomic_uint_fast64_t tile_work_us;
};

static struct ggml_cpu_mmid_phase_worker_profile ggml_cpu_mmid_phase_workers[GGML_MAX_N_THREADS];
static atomic_int ggml_cpu_mmid_phase_profile_state = ATOMIC_VAR_INIT(-1);
static atomic_flag ggml_cpu_mmid_phase_profile_atexit_registered = ATOMIC_FLAG_INIT;

static void ggml_cpu_mmid_phase_profile_dump(void) {
    uint64_t sums[7] = { 0 };
    uint64_t max_workers[7] = { 0 };
    uint64_t worker_calls = 0;
    int workers = 0;

    for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
        struct ggml_cpu_mmid_phase_worker_profile * profile = &ggml_cpu_mmid_phase_workers[i];
        const uint64_t calls = atomic_load_explicit(&profile->calls, memory_order_relaxed);
        if (calls == 0) {
            continue;
        }

        const uint64_t values[7] = {
            calls,
            atomic_load_explicit(&profile->q8_work_us, memory_order_relaxed),
            atomic_load_explicit(&profile->split_init_wait_us, memory_order_relaxed),
            atomic_load_explicit(&profile->q8_wait_us, memory_order_relaxed),
            atomic_load_explicit(&profile->workspace_work_us, memory_order_relaxed),
            atomic_load_explicit(&profile->workspace_wait_us, memory_order_relaxed),
            atomic_load_explicit(&profile->tile_work_us, memory_order_relaxed),
        };
        workers++;
        worker_calls += calls;
        for (int j = 0; j < 7; ++j) {
            sums[j] += values[j];
            if (values[j] > max_workers[j]) {
                max_workers[j] = values[j];
            }
        }
        fprintf(stderr,
                "[ggml-mmid-phase-profile-worker] worker=%d calls=%" PRIu64 " q8_work_us=%" PRIu64
                " split_init_wait_us=%" PRIu64 " q8_wait_us=%" PRIu64 " workspace_work_us=%" PRIu64
                " workspace_wait_us=%" PRIu64 " tile_work_us=%" PRIu64 "\n",
                i, calls, values[1], values[2], values[3], values[4], values[5], values[6]);
    }

    if (worker_calls != 0) {
        fprintf(stderr,
                "[ggml-mmid-phase-profile] workers=%d worker_calls=%" PRIu64
                " q8_work_sum_us=%" PRIu64 " q8_work_max_worker_us=%" PRIu64
                " split_init_wait_sum_us=%" PRIu64 " split_init_wait_max_worker_us=%" PRIu64
                " q8_wait_sum_us=%" PRIu64 " q8_wait_max_worker_us=%" PRIu64
                " workspace_work_sum_us=%" PRIu64 " workspace_work_max_worker_us=%" PRIu64
                " workspace_wait_sum_us=%" PRIu64 " workspace_wait_max_worker_us=%" PRIu64
                " tile_work_sum_us=%" PRIu64 " tile_work_max_worker_us=%" PRIu64 "\n",
                workers, worker_calls, sums[1], max_workers[1], sums[2], max_workers[2],
                sums[3], max_workers[3], sums[4], max_workers[4], sums[5], max_workers[5],
                sums[6], max_workers[6]);
    }
}

static bool ggml_cpu_mmid_phase_profile_enabled(void) {
    int state = atomic_load_explicit(&ggml_cpu_mmid_phase_profile_state, memory_order_relaxed);
    if (state < 0) {
        const char * value = getenv("GGML_CPU_MMID_PHASE_PROFILE");
        const int enabled = value != NULL && value[0] != '\0' && strcmp(value, "0") != 0;
        int expected = -1;
        if (atomic_compare_exchange_strong_explicit(&ggml_cpu_mmid_phase_profile_state, &expected, enabled,
                    memory_order_relaxed, memory_order_relaxed)) {
            state = enabled;
        } else {
            state = expected;
        }
    }

    if (state != 0 && !atomic_flag_test_and_set_explicit(
                &ggml_cpu_mmid_phase_profile_atexit_registered, memory_order_relaxed)) {
        atexit(ggml_cpu_mmid_phase_profile_dump);
    }
    return state != 0;
}

static void ggml_cpu_mmid_phase_profile_record(
        int worker,
        uint64_t q8_work_us,
        uint64_t split_init_wait_us,
        uint64_t q8_wait_us,
        uint64_t workspace_work_us,
        uint64_t workspace_wait_us,
        uint64_t tile_work_us) {
    GGML_ASSERT(worker >= 0 && worker < GGML_MAX_N_THREADS);
    struct ggml_cpu_mmid_phase_worker_profile * profile = &ggml_cpu_mmid_phase_workers[worker];
    atomic_fetch_add_explicit(&profile->calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->q8_work_us, q8_work_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->split_init_wait_us, split_init_wait_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->q8_wait_us, q8_wait_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->workspace_work_us, workspace_work_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->workspace_wait_us, workspace_wait_us, memory_order_relaxed);
    atomic_fetch_add_explicit(&profile->tile_work_us, tile_work_us, memory_order_relaxed);
}

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    enum ggml_type    const vec_dot_type = ggml_cpu_vec_dot_type(src0);
    ggml_vec_dot_t    const vec_dot      = ggml_cpu_vec_dot(src0, src1, vec_dot_type);

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

#if defined(GGML_INDEXED_EXEC)
// Pair-v6 expert sidecars store each expert with its own 32-row padding and
// flatten those padded rows in expert-major order. Activation rows follow the
// src1 [K, expert-slot, token] layout and are selected with slot modulo ne[1].
static bool ggml_ternary4_mmid_pair_v6_supported(
        const struct ggml_tensor * src0,
        const struct ggml_tensor * src1,
        const struct ggml_tensor * ids,
        int64_t worker_count,
        int64_t * sidecar_rows) {
    const size_t weight_scale_block = src0->type == GGML_TYPE_Q2_0 ? 64 : 128;
    if ((src0->type != GGML_TYPE_PQ2_0 && src0->type != GGML_TYPE_Q2_0) ||
        src0->ne[2] <= 1 || src0->ne[3] != 1 ||
        src0->ne[0] <= 0 || src0->ne[0] % (int64_t) weight_scale_block != 0 || src0->ne[1] <= 0 ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_Q8_0) ||
        src1->ne[0] != src0->ne[0] ||
        src1->ne[1] <= 0 || ids->ne[0] % src1->ne[1] != 0 ||
        src1->ne[2] != ids->ne[1] || src1->ne[3] != 1 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] <= 0 || ids->ne[1] <= 0 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || worker_count <= 0 ||
        (type_traits_cpu[src0->type].vec_dot_type != GGML_TYPE_Q8_0 &&
         src0->type != GGML_TYPE_PQ2_0)) {
        return false;
    }

    const int64_t tiles_per_expert = src0->ne[1] / 32 + (src0->ne[1] % 32 != 0);
    if (tiles_per_expert <= 0 || tiles_per_expert > INT64_MAX / 32) return false;
    const int64_t padded_rows_per_expert = tiles_per_expert * 32;
    if (src0->ne[2] > INT64_MAX / padded_rows_per_expert) return false;
    const int64_t local_sidecar_rows = padded_rows_per_expert * src0->ne[2];
    if (ids->ne[0] > INT64_MAX / ids->ne[1]) return false;
    const int64_t selected_rows = ids->ne[0] * ids->ne[1];
    if (selected_rows > INT64_MAX / tiles_per_expert) return false;

    const size_t workspace_bytes = ggml_ternary4_workspace_size(src0->ne[0], worker_count);
    if (workspace_bytes == 0 || workspace_bytes > SIZE_MAX - (CACHE_LINE_SIZE - 1)) return false;
    const size_t workspace_stride = (workspace_bytes + CACHE_LINE_SIZE - 1) & ~(size_t)(CACHE_LINE_SIZE - 1);
    if ((uint64_t) src1->ne[1] > SIZE_MAX / (uint64_t) src1->ne[2]) return false;
    const size_t workspace_count = (size_t) src1->ne[1] * (size_t) src1->ne[2];
    if (workspace_count == 0 || workspace_count > SIZE_MAX / workspace_stride) return false;
    const char * expert_split_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool expert_split = expert_split_env != NULL && strcmp(expert_split_env, "1") == 0;
    const int64_t expert_base = expert_split ? ggml_get_op_params_i32(src0, 0) : 0;
    const bool tensor_supported = ggml_ternary4_mmid_tensor_supported(
            src0->name, src0->ne[0], local_sidecar_rows, expert_base, src0->ne[2], sidecar_rows);
    return tensor_supported;
}

#endif

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const bool phase_profile = ggml_cpu_mmid_phase_profile_enabled();
    uint64_t phase_q8_work_us = 0;
    uint64_t phase_split_init_wait_us = 0;
    uint64_t phase_q8_wait_us = 0;
    uint64_t phase_workspace_work_us = 0;
    uint64_t phase_workspace_wait_us = 0;
    uint64_t phase_tile_start_us = 0;
    uint64_t phase_tile_work_us = 0;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

#if defined(GGML_INDEXED_EXEC)
    int64_t pair_v6_sidecar_rows = 0;
    const char * indexed_expert_split_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool indexed_expert_sharded = indexed_expert_split_env != NULL &&
            strcmp(indexed_expert_split_env, "1") == 0;
    const int32_t indexed_expert_base = indexed_expert_sharded
            ? ggml_get_op_params_i32(src0, 0) : 0;
    const bool indexed_mmid_supported = ggml_indexed_ternary_mmid_supported(
            src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
    if (ggml_indexed_ternary_tensor_enabled(src0) && !indexed_mmid_supported) {
        GGML_ABORT("indexed-exec ternary MUL_MAT_ID contract is unsupported for tensor %s", src0->name);
    }
    const bool pair_v6_mmid_supported = !indexed_mmid_supported &&
            ggml_ternary4_mmid_pair_v6_supported(
                    src0, src1, ids, nth, &pair_v6_sidecar_rows);
    const bool operation_desc_mmid_input =
            src1->type == GGML_TYPE_F32 ||
            (src1->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(src1));
    const size_t operation_desc_mmid_workspace = !indexed_mmid_supported &&
            operation_desc_mmid_input
            ? ggml_ternary4_operation_desc_mmid_workspace_size(
                    src0->name, ne00, ne01, indexed_expert_base, ne02, ids->ne[1],
                    ids->ne[0], src1->ne[1])
            : 0;
    const bool direct_q4_mmid = pair_v6_mmid_supported && src1->type == GGML_TYPE_F32 &&
            ggml_ternary4_direct_q4_enabled(true);
    const enum ggml_type vec_dot_type = indexed_mmid_supported
            ? ((src0->type == GGML_TYPE_I2_S || src0->type == GGML_TYPE_I2_V_4)
                    ? GGML_TYPE_F32 :
              (src0->type == GGML_TYPE_STQ1_0 || src0->type == GGML_TYPE_TQ1_0 ||
               src0->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
               src0->type == GGML_TYPE_IDXEXEC_MASK32)
                    ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0)
            : pair_v6_mmid_supported ? GGML_TYPE_Q8_0 : ggml_cpu_vec_dot_type(src0);
    static atomic_int mmid_phase_trace_enabled = -1;
    int mmid_trace_enabled = atomic_load_explicit(&mmid_phase_trace_enabled, memory_order_relaxed);
    if (mmid_trace_enabled < 0) {
        const char * trace_env = getenv("GGML_CPU_TERNARY4_PHASE_TRACE");
        const int value = trace_env && trace_env[0] != '0';
        int expected = -1;
        atomic_compare_exchange_strong_explicit(&mmid_phase_trace_enabled, &expected, value,
                memory_order_relaxed, memory_order_relaxed);
        mmid_trace_enabled = atomic_load_explicit(&mmid_phase_trace_enabled, memory_order_relaxed);
    }
    static atomic_int mmid_phase_trace_count = 0;
    if (ith == 0 && pair_v6_mmid_supported && mmid_trace_enabled &&
            atomic_fetch_add_explicit(&mmid_phase_trace_count, 1, memory_order_relaxed) < 2048) {
        const int mmid_phase = ggml_threadpool_get_execution_phase(params->threadpool);
        const bool mmid_bytepair_active = ggml_ternary4_bytepair_mode_enabled_for(src0->name, true, mmid_phase);
        fprintf(stderr, "TERNARY4_MMID_PHASE_TRACE name=%s phase=%d bytepair=%d rows=%lld tokens=%lld top_k=%d\n",
                src0->name, mmid_phase, (int) mmid_bytepair_active, (long long) ne01,
                (long long) src1->ne[2], n_ids);
    }
#else
    const bool direct_q4_mmid = false;
    const enum ggml_type vec_dot_type = ggml_cpu_vec_dot_type(src0);
#endif
    ggml_from_float_t const from_float = ggml_cpu_from_float(src0, src1, vec_dot_type,
            ggml_threadpool_get_execution_phase(params->threadpool));

    // Diagnostic parity probe: hash the logical activation and route IDs at
    // the CPU MMID boundary. CUDA's Q2LUT scalar validator emits the same
    // hashes so a hybrid run can distinguish differing inputs from differing
    // per-expert arithmetic without dumping activations.
    const char * mmid_hash_env = getenv("GGML_CPU_TERNARY4_MMID_INPUT_HASH");
    if (ith == 0 && mmid_hash_env != NULL && mmid_hash_env[0] != '\0' && mmid_hash_env[0] != '0' &&
            src1->type == GGML_TYPE_F32) {
        uint64_t input_hash = UINT64_C(1469598103934665603);
        uint64_t ids_hash = UINT64_C(1469598103934665603);
        for (int64_t token = 0; token < src1->ne[2]; ++token) {
            for (int64_t channel = 0; channel < src1->ne[1]; ++channel) {
                const float * row = (const float *) ((const char *) src1->data +
                        (size_t) token * src1->nb[2] + (size_t) channel * src1->nb[1]);
                for (int64_t k = 0; k < src1->ne[0]; ++k) {
                    const uint8_t * bytes = (const uint8_t *) (row + k);
                    for (size_t b = 0; b < sizeof(float); ++b) {
                        input_hash ^= bytes[b];
                        input_hash *= UINT64_C(1099511628211);
                    }
                }
            }
        }
        for (int64_t token = 0; token < ids->ne[1]; ++token) {
            for (int64_t slot = 0; slot < ids->ne[0]; ++slot) {
                const uint8_t * bytes = (const uint8_t *) ids->data +
                        (size_t) slot * ids->nb[0] + (size_t) token * ids->nb[1];
                for (size_t b = 0; b < sizeof(int32_t); ++b) {
                    ids_hash ^= bytes[b];
                    ids_hash *= UINT64_C(1099511628211);
                }
            }
        }
        fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID input hash tensor=%s K=%lld N=%lld input=%016" PRIx64 " ids=%016" PRIx64 "\n",
                src0->name, (long long) ne00, (long long) ne01, input_hash, ids_hash);
    }

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type && !direct_q4_mmid) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

#if defined(GGML_INDEXED_EXEC)
    size_t pair_v6_workspace_bytes = 0;
    size_t pair_v6_workspace = 0;
    size_t pair_v6_workspace_count = 0;
    size_t pair_v6_workspace_total = 0;
    size_t indexed_mmid_workspace_bytes = 0;
    size_t indexed_mmid_workspace_stride = 0;
    size_t indexed_mmid_workspace_total = 0;
    void * indexed_mmid_workspace_base = NULL;
    if (indexed_mmid_supported) {
        const size_t alignment = ggml_indexed_ternary_mmid_workspace_alignment(
                src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
        indexed_mmid_workspace_bytes = ggml_indexed_ternary_mmid_workspace_size(
                src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
        if (alignment == 0 || indexed_mmid_workspace_bytes == SIZE_MAX ||
            indexed_mmid_workspace_bytes > SIZE_MAX - (alignment - 1)) {
            GGML_ABORT("indexed-exec routed CPU workspace size overflow");
        }
        const size_t remainder = indexed_mmid_workspace_bytes % alignment;
        indexed_mmid_workspace_stride = remainder == 0 ? indexed_mmid_workspace_bytes :
                indexed_mmid_workspace_bytes + (alignment - remainder);
        if (indexed_mmid_workspace_stride != 0 &&
            (size_t) nth > SIZE_MAX / indexed_mmid_workspace_stride) {
            GGML_ABORT("indexed-exec routed CPU workspace size overflow");
        }
        indexed_mmid_workspace_total = indexed_mmid_workspace_stride * (size_t) nth;
        const size_t before_alignment = (size_t) ((char *) wdata_cur - (char *) params->wdata);
        if (before_alignment > params->wsize || alignment - 1 > params->wsize - before_alignment ||
            indexed_mmid_workspace_total > params->wsize - before_alignment - (alignment - 1)) {
            GGML_ABORT("indexed-exec routed CPU workspace exceeds planned scratch");
        }
        indexed_mmid_workspace_base = incr_ptr_aligned(&wdata_cur,
                indexed_mmid_workspace_total, alignment);
        GGML_ASSERT(params->wsize >= (size_t) ((char *) wdata_cur - (char *) params->wdata));
    }
    const size_t pair_v6_q8_row_bytes = ggml_row_size(vec_dot_type, ne00);
    if (pair_v6_mmid_supported) {
        pair_v6_workspace_bytes = ggml_ternary4_workspace_size(ne00, nth);
        if (pair_v6_workspace_bytes == 0 ||
            pair_v6_workspace_bytes > SIZE_MAX - (CACHE_LINE_SIZE - 1)) {
            GGML_ABORT("ternary4 expert workspace size overflow");
        }
        pair_v6_workspace = (pair_v6_workspace_bytes + CACHE_LINE_SIZE - 1) &
                            ~(size_t)(CACHE_LINE_SIZE - 1);
        pair_v6_workspace_count = (size_t) src1->ne[1] * (size_t) src1->ne[2];
        if (pair_v6_workspace_count == 0 ||
            pair_v6_workspace > SIZE_MAX / pair_v6_workspace_count) {
            GGML_ABORT("ternary4 expert workspace size overflow");
        }
        pair_v6_workspace_total = pair_v6_workspace * pair_v6_workspace_count;
        const size_t workspace_offset = (size_t) ((char *) wdata_cur - (char *) params->wdata);
        GGML_ASSERT(workspace_offset <= params->wsize &&
                    pair_v6_workspace_total <= params->wsize - workspace_offset);
    }
#endif

    const uint64_t phase_q8_start_us = phase_profile ? ggml_time_us() : 0;
    if (src1->type != vec_dot_type && !direct_q4_mmid) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
#endif
    }
    if (phase_profile && src1->type != vec_dot_type && !direct_q4_mmid) {
        phase_q8_work_us = ggml_time_us() - phase_q8_start_us;
    }

    const char * mmid_q8_hash_env = getenv("GGML_CPU_TERNARY4_MMID_Q8_HASH");
    if (!direct_q4_mmid && mmid_q8_hash_env != NULL && mmid_q8_hash_env[0] != '\0' && mmid_q8_hash_env[0] != '0' &&
            src1->type == GGML_TYPE_F32) {
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            const uint8_t * bytes = (const uint8_t *) params->wdata;
            const size_t q8_row_bytes = ggml_row_size(vec_dot_type, ne10);
            const size_t q8_bytes = q8_row_bytes * (size_t) ne11 * (size_t) ne12 * (size_t) ne13;
            uint64_t hash = UINT64_C(1469598103934665603);
            for (size_t i = 0; i < q8_bytes; ++i) {
                hash ^= bytes[i];
                hash *= UINT64_C(1099511628211);
            }
            fprintf(stderr,
                    "[ternary4-runtime] MUL_MAT_ID Q8_0 hash tensor=%s rows=%lld blocks_per_row=%lld bytes=%zu hash=%016" PRIx64 "\n",
                    src0->name, (long long) (ne11 * ne12 * ne13),
                    (long long) (ne10 / ggml_blck_size(vec_dot_type)), q8_bytes, hash);
        }
        ggml_barrier(params->threadpool);
    }

#if defined(GGML_INDEXED_EXEC)
    const char * expert_split_trace_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
    const bool expert_split_trace = expert_split_trace_env != NULL && strcmp(expert_split_trace_env, "1") == 0;
    const int64_t expert_base_trace = expert_split_trace ? ggml_get_op_params_i32(src0, 0) : 0;
    const char * ternary4_profile_env = getenv("GGML_CPU_TERNARY4_PROFILE");
    if (ith == 0 && ternary4_profile_env && ternary4_profile_env[0] == '1') {
        const char * dispatch = operation_desc_mmid_workspace != 0 ? "operation-desc" :
                pair_v6_mmid_supported ? "indexed-pair-v6" : "runtime-native";
        fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID dispatch=%s tensor=%s type=%d K=%lld N=%lld experts=%lld expert_base=%lld expert_split=%d sidecar_rows=%lld tokens=%lld top_k=%lld\n",
                dispatch,
                src0->name, (int) src0->type, (long long) src0->ne[0], (long long) src0->ne[1],
                (long long) src0->ne[2], (long long) expert_base_trace, (int) expert_split_trace,
                (long long) pair_v6_sidecar_rows,
                (long long) ids->ne[1], (long long) ids->ne[0]);
    }
    if (indexed_mmid_supported && ith == 0) {
        static atomic_flag indexed_mmid_reported = ATOMIC_FLAG_INIT;
        if (!atomic_flag_test_and_set_explicit(&indexed_mmid_reported, memory_order_relaxed)) {
            fprintf(stderr,
                    "[indexed-exec] CPU MUL_MAT_ID OperationDesc active K=%lld N=%lld top_k=%lld channels=%lld\n",
                    (long long) ne00, (long long) ne01,
                    (long long) ids->ne[0], (long long) ne11);
        }
    }
    if (!pair_v6_mmid_supported && !indexed_mmid_supported &&
            operation_desc_mmid_workspace == 0 &&
            (src0->type == GGML_TYPE_Q2_0 || src0->type == GGML_TYPE_PQ2_0)) {
        ggml_ternary4_report_nonindexed_fallback(src0->name, ne00, ne01);
    }
    if (indexed_mmid_supported) {
        if (src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_I2_V_4) {
            // Every activation row is quantized by its owning worker above.
            // The OperationDesc consumes the complete routed batch afterward.
            const uint64_t q8_wait_start_us = phase_profile ? ggml_time_us() : 0;
            ggml_barrier(params->threadpool);
            if (phase_profile) {
                phase_q8_wait_us = ggml_time_us() - q8_wait_start_us;
            }
        }
        const size_t q8_row_bytes = pair_v6_q8_row_bytes;
        const void * q8_data = src1->type == vec_dot_type ? src1->data : params->wdata;
        size_t q8_bytes = ggml_nbytes(src1);
        size_t q8_row_stride = (size_t) nb11;
        size_t q8_token_stride = (size_t) nb12;
        if (src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_I2_V_4) {
            if ((size_t) ne11 != 0 && q8_row_bytes > SIZE_MAX / (size_t) ne11) {
                GGML_ABORT("indexed-exec routed activation row size overflow");
            }
            q8_token_stride = q8_row_bytes * (size_t) ne11;
            if ((size_t) ne12 != 0 && q8_token_stride > SIZE_MAX / (size_t) ne12) {
                GGML_ABORT("indexed-exec routed activation size overflow");
            }
            q8_bytes = q8_token_stride * (size_t) ne12;
            q8_row_stride = q8_row_bytes;
        }
        const size_t batch_token_limit = ggml_indexed_ternary_mmid_batch_tokens(
                src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
        if (batch_token_limit == 0) {
            GGML_ABORT("indexed-exec routed CPU batch limit resolution failed");
        }
        if ((size_t) ne11 != 0 && q8_row_stride > SIZE_MAX / (size_t) ne11) {
            GGML_ABORT("indexed-exec routed activation row span overflow");
        }
        const size_t q8_token_payload = q8_row_stride * (size_t) ne11;
        const bool q8_batch_contiguous = ids->ne[1] <= 1 ||
                q8_token_stride == q8_token_payload;
        // Prefill: use the existing GGML chunk counter to assign complete
        // token batches, avoiding N independent preparations of the same batch.
        // Keep the original N-split path when there are too few token groups.
        if (src0->type == GGML_TYPE_IDXEXEC_MASK32 && ids->ne[1] > 1 && nth > 1) {
            const size_t limit = batch_token_limit;
            const size_t step = q8_batch_contiguous ? limit : 1;
            const size_t tokens = (size_t) ids->ne[1];
            const size_t groups = tokens / step + (tokens % step != 0);
            if (groups >= (size_t) nth && groups <= (size_t) INT_MAX - (size_t) nth) {
                if (ith == 0 && ternary4_profile_env && ternary4_profile_env[0] == '1') {
                    fprintf(stderr,
                            "[ternary4-runtime] Mask32 MMID token-chunks tokens=%zu batch-limit=%zu step=%zu groups=%zu workers=%d\n",
                            tokens, limit, step, groups, nth);
                }
                GGML_ASSERT(indexed_mmid_workspace_base != NULL);
                void * workspace = (char *) indexed_mmid_workspace_base +
                        (size_t) ith * indexed_mmid_workspace_stride;
                const size_t ws = indexed_mmid_workspace_bytes;
                const uint64_t prep_start = phase_profile ? ggml_time_us() : 0;
                if (!ggml_indexed_ternary_mmid_workspace_begin(workspace, ws)) {
                    GGML_ABORT("Mask32 MMID token workspace init failed");
                }
                if (phase_profile) phase_workspace_work_us = ggml_time_us() - prep_start;
                if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
                const uint64_t wait_start = phase_profile ? ggml_time_us() : 0;
                ggml_barrier(params->threadpool);
                if (phase_profile) phase_workspace_wait_us = ggml_time_us() - wait_start;
                const uint64_t compute_start = phase_profile ? ggml_time_us() : 0;
                int group = ith;
                while (group < (int) groups) {
                    const size_t begin = (size_t) group * step;
                    const size_t count = MIN(step, tokens - begin);
                    if (!ggml_indexed_ternary_mmid_workspace_bind(src0, src1, ids,
                            (uint32_t) count, indexed_expert_base, indexed_expert_sharded,
                            workspace, ws) ||
                        !ggml_indexed_ternary_execute_mmid_batch(src0, src1, q8_data,
                            q8_bytes, q8_row_stride, q8_token_stride, ids, dst,
                            begin, count, indexed_expert_base, indexed_expert_sharded,
                            0, (size_t) ne01, workspace, ws)) {
                        GGML_ABORT("Mask32 MMID token chunk execution failed");
                    }
                    // With exactly one group per worker no queue access is needed.
                    if (groups == (size_t) nth) break;
                    group = ggml_threadpool_chunk_add(params->threadpool, 1);
                }
                if (phase_profile) phase_tile_work_us = ggml_time_us() - compute_start;
                ggml_indexed_ternary_mmid_workspace_end(workspace, ws);
                if (phase_profile) {
                    ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us,
                            phase_split_init_wait_us, phase_q8_wait_us,
                            phase_workspace_work_us, phase_workspace_wait_us, phase_tile_work_us);
                }
                return;
            }
        }
        const int64_t output_tiles = ne01 / 32 + (ne01 % 32 != 0);
        if (ids->ne[1] <= 0 || output_tiles <= 0) {
            GGML_ABORT("indexed-exec routed task count overflow");
        }
        // Share one prepared activation batch across the workers whenever its
        // workspace fits. The existing GGML chunk counter dynamically assigns
        // flattened route-row/output-tile rectangles; each result region has a
        // single owner. Large batches that exceed the prepared-plan limit use
        // the token-group path above.
        if (src0->type == GGML_TYPE_IDXEXEC_MASK32 && nth > 1 && ids->ne[1] > 1 &&
                (size_t) ids->ne[1] <= batch_token_limit &&
                (uint64_t) ids->ne[1] <= UINT32_MAX &&
                q8_batch_contiguous) {
            void * shared = indexed_mmid_workspace_base;
            const size_t ws = indexed_mmid_workspace_bytes;
            const size_t token_count = (size_t) ids->ne[1];
            if (ids->ne[0] > INT64_MAX / ids->ne[1]) {
                GGML_ABORT("Mask32 MMID route-row count overflow");
            }
            const int64_t route_rows = ids->ne[0] * ids->ne[1];
            const uint64_t prep_start = phase_profile ? ggml_time_us() : 0;
            if (ith == 0) {
                if (!ggml_indexed_ternary_mmid_workspace_begin(shared, ws) ||
                    !ggml_indexed_ternary_mmid_workspace_bind(src0, src1, ids,
                            (uint32_t) token_count, indexed_expert_base,
                            indexed_expert_sharded, shared, ws) ||
                    !ggml_indexed_ternary_execute_mmid_batch_range(src0, src1,
                            q8_data, q8_bytes, q8_row_stride, q8_token_stride, ids, dst,
                            0, token_count, indexed_expert_base, indexed_expert_sharded,
                            0, 0, shared, ws, 0, 0, true, false)) {
                    GGML_ABORT("Mask32 shared MMID batch preparation failed");
                }
                if (phase_profile) phase_workspace_work_us = ggml_time_us() - prep_start;
            }
            const uint64_t wait_start = phase_profile ? ggml_time_us() : 0;
            ggml_barrier(params->threadpool);
            if (phase_profile) phase_workspace_wait_us = ggml_time_us() - wait_start;
            const uint64_t compute_start = phase_profile ? ggml_time_us() : 0;
            const int64_t target_tasks = nth <= INT_MAX / 2 ? nth * 2 : INT_MAX;
            // Aim for roughly two route tasks per worker. Keeping every
            // range under the stack-grouping threshold caused many tiny
            // O(R^2) grouping passes during prefill; larger ranges use the
            // existing bounded vector+sort path inside IndexedExec.
            const int64_t route_chunk = MAX(INT64_C(1),
                    route_rows / target_tasks +
                            (route_rows % target_tasks != 0));
            const int64_t route_groups = route_rows / route_chunk +
                    (route_rows % route_chunk != 0);
            const int64_t desired_tile_groups = target_tasks / route_groups +
                    (target_tasks % route_groups != 0);
            const int64_t tile_groups = MIN(output_tiles,
                    MAX(INT64_C(1), desired_tile_groups));
            const int64_t tile_base = output_tiles / tile_groups;
            const int64_t tile_rem = output_tiles % tile_groups;
            const bool dynamic_task_count_safe = tile_groups > 0 &&
                    route_groups <= (INT_MAX - (int64_t) nth) / tile_groups;
            const bool use_dynamic_tasks = dynamic_task_count_safe;
            if (ith == 0 && ternary4_profile_env && ternary4_profile_env[0] == '1') {
                fprintf(stderr,
                        "[ternary4-runtime] Mask32 MMID shared-batch tokens=%zu routes=%lld channels=%lld N=%lld workers=%d tasks=%lld dynamic=%d\n",
                        token_count, (long long) ids->ne[0], (long long) ne11,
                        (long long) ne01, nth,
                        (long long) (use_dynamic_tasks ? route_groups * tile_groups : nth),
                        (int) use_dynamic_tasks);
            }
            if (dynamic_task_count_safe) {
                const int64_t task_count = route_groups * tile_groups;
                if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
                ggml_barrier(params->threadpool);
                for (int64_t task = ith; task < task_count;
                     task = ggml_threadpool_chunk_add(params->threadpool, 1)) {
                    const int64_t route_group = task / tile_groups;
                    const int64_t group = task % tile_groups;
                    const int64_t route_begin = route_group * route_chunk;
                    const int64_t route_count = MIN(route_chunk, route_rows - route_begin);
                    const int64_t first_tile = group * tile_base + MIN(group, tile_rem);
                    const int64_t tile_end = first_tile + tile_base + (group < tile_rem);
                    const size_t column_begin = (size_t) first_tile * 32;
                    const size_t column_end = tile_end == output_tiles
                            ? (size_t) ne01 : (size_t) tile_end * 32;
                    if (!ggml_indexed_ternary_execute_mmid_batch_range(src0, src1,
                            q8_data, q8_bytes, q8_row_stride, q8_token_stride, ids, dst,
                            0, token_count, indexed_expert_base, indexed_expert_sharded,
                            column_begin, column_end - column_begin, shared, ws,
                            (size_t) route_begin, (size_t) route_count, false, true)) {
                        GGML_ABORT("Mask32 dynamic MMID route/tile task failed");
                    }
                }
            } else {
                // Extremely large route counts cannot be represented by the
                // existing int-sized GGML chunk counter; preserve the safe N
                // partition for those uncommon geometries.
                const int64_t workers = nth;
                const int64_t tile_chunk = output_tiles / workers;
                const int64_t worker_tile_rem = output_tiles % workers;
                const int64_t first_tile = tile_chunk * ith +
                        MIN((int64_t) ith, worker_tile_rem);
                const int64_t tile_end = first_tile + tile_chunk +
                        (ith < worker_tile_rem ? 1 : 0);
                if (first_tile != tile_end) {
                    const size_t column_begin = (size_t) first_tile * 32;
                    const size_t column_end = tile_end == output_tiles
                            ? (size_t) ne01 : (size_t) tile_end * 32;
                    if (!ggml_indexed_ternary_execute_mmid_batch_range(src0, src1,
                            q8_data, q8_bytes, q8_row_stride, q8_token_stride, ids, dst,
                            0, token_count, indexed_expert_base, indexed_expert_sharded,
                            column_begin, column_end - column_begin, shared, ws,
                            0, 0, false, true)) {
                        GGML_ABORT("Mask32 shared MMID N-range execution failed");
                    }
                }
            }
            if (phase_profile) phase_tile_work_us = ggml_time_us() - compute_start;
            // Every worker (also idle ones) must leave the read phase before
            // thread 0 destroys the prepared activation object.
            const uint64_t finish_start = phase_profile ? ggml_time_us() : 0;
            ggml_barrier(params->threadpool);
            if (phase_profile) phase_workspace_wait_us += ggml_time_us() - finish_start;
            if (ith == 0) ggml_indexed_ternary_mmid_workspace_end(shared, ws);
            if (phase_profile) {
                ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us,
                        phase_split_init_wait_us, phase_q8_wait_us,
                        phase_workspace_work_us, phase_workspace_wait_us, phase_tile_work_us);
            }
            return;
        }
        const int64_t workers = nth;
        const int64_t tile_chunk = output_tiles / workers;
        const int64_t tile_rem = output_tiles % workers;
        const int64_t first_tile = tile_chunk * ith + MIN((int64_t) ith, tile_rem);
        const int64_t tile_end = first_tile + tile_chunk + (ith < tile_rem ? 1 : 0);
        if (ith == 0 && ternary4_profile_env && ternary4_profile_env[0] == '1') {
            fprintf(stderr,
                    "[ternary4-runtime] Mask32 MMID N-ranges tokens=%lld tiles=%lld workers=%lld batch-limit=%zu contiguous=%d\n",
                    (long long) ids->ne[1], (long long) output_tiles, (long long) workers,
                    batch_token_limit, (int) q8_batch_contiguous);
        }
        if (first_tile == tile_end) {
            if (phase_profile) {
                ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us,
                        phase_split_init_wait_us, phase_q8_wait_us,
                        0, 0, 0);
            }
            return;
        }
        void * worker_workspace = indexed_mmid_workspace_base
                ? (char *) indexed_mmid_workspace_base +
                        (size_t) ith * indexed_mmid_workspace_stride
                : NULL;
        const uint64_t workspace_start_us = phase_profile ? ggml_time_us() : 0;
        if (!ggml_indexed_ternary_mmid_workspace_begin(
                    worker_workspace, indexed_mmid_workspace_bytes)) {
            GGML_ABORT("indexed-exec routed CPU workspace initialization failed");
        }
        if (phase_profile) {
            phase_workspace_work_us = ggml_time_us() - workspace_start_us;
            phase_tile_start_us = ggml_time_us();
        }
        const size_t safe_batch_token_limit = q8_batch_contiguous
                ? batch_token_limit : 1;
        const size_t column_begin = (size_t) first_tile * 32;
        const size_t remaining_columns = (size_t) ne01 - column_begin;
        const size_t tiles_here = (size_t) (tile_end - first_tile);
        const size_t column_count = tiles_here >= remaining_columns / 32 +
                (remaining_columns % 32 != 0)
                ? remaining_columns : tiles_here * 32;
        for (size_t token_begin = 0; token_begin < (size_t) ids->ne[1];
             token_begin += safe_batch_token_limit) {
            const size_t token_count = MIN(safe_batch_token_limit,
                    (size_t) ids->ne[1] - token_begin);
            if (!ggml_indexed_ternary_mmid_workspace_bind(src0, src1, ids,
                        (uint32_t) token_count, indexed_expert_base,
                        indexed_expert_sharded, worker_workspace,
                        indexed_mmid_workspace_bytes)) {
                GGML_ABORT("indexed-exec routed CPU plan binding failed");
            }
            if (!ggml_indexed_ternary_execute_mmid_batch(
                        src0, src1, q8_data, q8_bytes, q8_row_stride,
                        q8_token_stride, ids, dst, token_begin, token_count,
                        indexed_expert_base, indexed_expert_sharded,
                        column_begin, column_count, worker_workspace,
                        indexed_mmid_workspace_bytes)) {
                GGML_ABORT("indexed-exec CPU routed OperationDesc batch execution failed");
            }
        }
        if (phase_profile) {
            phase_tile_work_us = ggml_time_us() - phase_tile_start_us;
        }
        ggml_indexed_ternary_mmid_workspace_end(
                worker_workspace, indexed_mmid_workspace_bytes);
        if (phase_profile) {
            ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us,
                    phase_split_init_wait_us, phase_q8_wait_us,
                    phase_workspace_work_us, phase_workspace_wait_us, phase_tile_work_us);
        }
        return;
    }
    if (pair_v6_mmid_supported || operation_desc_mmid_workspace != 0) {
        const char * expert_split_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
        const bool expert_sharded = expert_split_env != NULL && strcmp(expert_split_env, "1") == 0;
        const int64_t expert_base = expert_sharded ? ggml_get_op_params_i32(src0, 0) : 0;
        if (expert_base < 0 || expert_base > INT32_MAX - ne02) {
            GGML_ABORT("invalid CPU expert shard origin/count: base=%lld count=%lld",
                    (long long) expert_base, (long long) ne02);
        }
        if (operation_desc_mmid_workspace != 0) {
            const size_t operation_desc_workspace_offset =
                    (size_t) ((char *) wdata_cur - (char *) params->wdata);
            if (operation_desc_workspace_offset > params->wsize ||
                CACHE_LINE_SIZE > params->wsize - operation_desc_workspace_offset ||
                operation_desc_mmid_workspace > params->wsize - operation_desc_workspace_offset -
                        CACHE_LINE_SIZE) {
                GGML_ABORT("OperationDesc MMID workspace exceeds planned scratch");
            }
            // F32 -> Q8_0 conversion above is split across workers. The
            // prepared-activation builder reads every converted row, so all
            // workers must finish conversion before ith=0 prepares it.
            ggml_barrier(params->threadpool);
            void * operation_desc_context = NULL;
            if (ith == 0) {
                const void * q8_blocks = src1->type == GGML_TYPE_Q8_0
                        ? src1->data : params->wdata;
                const size_t q8_row_stride = src1->type == GGML_TYPE_Q8_0
                        ? (size_t) nb11 : pair_v6_q8_row_bytes;
                const size_t activation_channels = (size_t) src1->ne[1];
                const size_t activation_tokens = (size_t) src1->ne[2];
                if (activation_channels != 0 && activation_tokens >
                        SIZE_MAX / activation_channels) {
                    GGML_ABORT("OperationDesc MMID activation row count overflow");
                }
                const size_t activation_rows = activation_channels * activation_tokens;
                if (src1->type != GGML_TYPE_Q8_0 && pair_v6_q8_row_bytes != 0 &&
                        activation_rows > SIZE_MAX / pair_v6_q8_row_bytes) {
                    GGML_ABORT("OperationDesc MMID converted activation size overflow");
                }
                const size_t q8_bytes = src1->type == GGML_TYPE_Q8_0
                        ? ggml_nbytes(src1)
                        : activation_rows * pair_v6_q8_row_bytes;
                const bool prepared = ggml_ternary4_prepare_operation_desc_mmid(
                        src0->name, ne00, ne01, expert_base, ne02, ids->ne[1],
                        ids->ne[0], src1->ne[1], nth, q8_blocks, q8_bytes, q8_row_stride,
                        (char *) wdata_cur + CACHE_LINE_SIZE,
                        operation_desc_mmid_workspace, &operation_desc_context);
                if (!prepared || !operation_desc_context) {
                    GGML_ABORT("OperationDesc MMID preparation failed");
                }
                memcpy(wdata_cur, &operation_desc_context, sizeof(operation_desc_context));
            }
            ggml_barrier(params->threadpool);
            memcpy(&operation_desc_context, wdata_cur, sizeof(operation_desc_context));
            if (!operation_desc_context) {
                GGML_ABORT("OperationDesc MMID context is unavailable");
            }
            if (ids->ne[1] <= 0 || ids->ne[0] > INT64_MAX / ids->ne[1]) {
                GGML_ABORT("OperationDesc MMID route count overflow");
            }
            const int64_t route_count = ids->ne[0] * ids->ne[1];
            const int64_t output_tile_count = ne01 / 32 + (ne01 % 32 != 0);
            if (route_count < output_tile_count) {
                if (route_count > INT64_MAX / output_tile_count) {
                    GGML_ABORT("OperationDesc MMID route-tile task count overflow");
                }
                // Match the established Runtime's contiguous flattened
                // route x output-tile partition. Assigning every worker the
                // same column range across all routes creates multiple
                // distant weight streams per worker at decode batch sizes.
                const int64_t total_tasks = route_count * output_tile_count;
                const int64_t workers = nth;
                const int64_t target_chunks = workers * 4;
                const int64_t task_batch = total_tasks / target_chunks +
                        (total_tasks % target_chunks != 0);
                const int64_t initial_tasks = workers * task_batch;
                const bool use_dynamic_tasks = workers > 1 && total_tasks > workers &&
                        task_batch <= INT_MAX && initial_tasks <= INT_MAX &&
                        task_batch <= INT_MAX - initial_tasks &&
                        total_tasks <= INT_MAX - initial_tasks - task_batch;
                if (use_dynamic_tasks) {
                    if (ith == 0) {
                        ggml_threadpool_chunk_set(params->threadpool, (int) initial_tasks);
                    }
                    ggml_barrier(params->threadpool);
                    for (int64_t task_begin = (int64_t) ith * task_batch;
                         task_begin < total_tasks;
                         task_begin = ggml_threadpool_chunk_add(
                                 params->threadpool, (int) task_batch)) {
                        const int64_t task_end = MIN(task_begin + task_batch, total_tasks);
                        int64_t task = task_begin;
                        while (task < task_end) {
                            const int64_t route = task / output_tile_count;
                            const int64_t first_tile = task % output_tile_count;
                            const int64_t tiles_here = MIN(task_end - task,
                                    output_tile_count - first_tile);
                            const int64_t column_begin = first_tile * 32;
                            const int64_t remaining_columns = ne01 - column_begin;
                            const int64_t remaining_tiles = remaining_columns / 32 +
                                    (remaining_columns % 32 != 0);
                            const int64_t column_count = tiles_here >= remaining_tiles
                                    ? remaining_columns : tiles_here * 32;
                            if (!ggml_ternary4_execute_operation_desc_mmid(
                                    operation_desc_context, route, 1,
                                    column_begin, column_count,
                                    ids->data, ggml_nbytes(ids), (size_t) ids->nb[1], (size_t) ids->nb[0],
                                    dst->data, ggml_nbytes(dst), (size_t) nb2,
                                    (size_t) nb1, (size_t) nb0)) {
                                GGML_ABORT("OperationDesc MMID execution failed");
                            }
                            task += tiles_here;
                        }
                    }
                } else {
                    const int64_t task_chunk = total_tasks / workers;
                    const int64_t task_rem = total_tasks % workers;
                    int64_t task = task_chunk * ith + MIN((int64_t) ith, task_rem);
                    const int64_t task_end = task + task_chunk + (ith < task_rem ? 1 : 0);
                    while (task < task_end) {
                        const int64_t route = task / output_tile_count;
                        const int64_t first_tile = task % output_tile_count;
                        const int64_t tiles_here = MIN(task_end - task,
                                output_tile_count - first_tile);
                        const int64_t column_begin = first_tile * 32;
                        const int64_t remaining_columns = ne01 - column_begin;
                        const int64_t remaining_tiles = remaining_columns / 32 +
                                (remaining_columns % 32 != 0);
                        const int64_t column_count = tiles_here >= remaining_tiles
                                ? remaining_columns : tiles_here * 32;
                        if (!ggml_ternary4_execute_operation_desc_mmid(
                                operation_desc_context, route, 1,
                                column_begin, column_count,
                                ids->data, ggml_nbytes(ids), (size_t) ids->nb[1], (size_t) ids->nb[0],
                                dst->data, ggml_nbytes(dst), (size_t) nb2,
                                (size_t) nb1, (size_t) nb0)) {
                            GGML_ABORT("OperationDesc MMID execution failed");
                        }
                        task += tiles_here;
                    }
                }
            } else {
                const int64_t workers = nth;
                const int64_t target_chunks = workers * 4;
                const int64_t route_batch = route_count / target_chunks +
                        (route_count % target_chunks != 0);
                const int64_t initial_routes = workers * route_batch;
                const bool use_dynamic_routes = workers > 1 && route_count > workers &&
                        route_batch <= INT_MAX && initial_routes <= INT_MAX &&
                        route_batch <= INT_MAX - initial_routes &&
                        route_count <= INT_MAX - initial_routes - route_batch;
                if (use_dynamic_routes) {
                    if (ith == 0) {
                        ggml_threadpool_chunk_set(params->threadpool, (int) initial_routes);
                    }
                    ggml_barrier(params->threadpool);
                    for (int64_t route_begin = (int64_t) ith * route_batch;
                         route_begin < route_count;
                         route_begin = ggml_threadpool_chunk_add(
                                 params->threadpool, (int) route_batch)) {
                        const int64_t route_rows = MIN(route_batch, route_count - route_begin);
                        if (!ggml_ternary4_execute_operation_desc_mmid(
                                operation_desc_context, route_begin, route_rows,
                                0, ne01,
                                ids->data, ggml_nbytes(ids), (size_t) ids->nb[1], (size_t) ids->nb[0],
                                dst->data, ggml_nbytes(dst), (size_t) nb2,
                                (size_t) nb1, (size_t) nb0)) {
                            GGML_ABORT("OperationDesc MMID execution failed");
                        }
                    }
                } else {
                    const int64_t route_chunk = route_count / workers;
                    const int64_t route_rem = route_count % workers;
                    const int64_t route_begin = route_chunk * ith + MIN((int64_t) ith, route_rem);
                    const int64_t route_rows = route_chunk + (ith < route_rem ? 1 : 0);
                    if (route_rows != 0 &&
                        !ggml_ternary4_execute_operation_desc_mmid(
                                operation_desc_context, route_begin, route_rows,
                                0, ne01,
                                ids->data, ggml_nbytes(ids), (size_t) ids->nb[1], (size_t) ids->nb[0],
                                dst->data, ggml_nbytes(dst), (size_t) nb2,
                                (size_t) nb1, (size_t) nb0)) {
                        GGML_ABORT("OperationDesc MMID execution failed");
                    }
                }
            }
            // All workers own one context reference. The last worker to
            // finish releases the prepared handles; the graph scheduler's
            // node barrier provides the ordering before any next node uses
            // this scratch region.
            ggml_ternary4_release_operation_desc_mmid(operation_desc_context);
            if (ith == 0) {
                operation_desc_context = NULL;
                memcpy(wdata_cur, &operation_desc_context, sizeof(operation_desc_context));
                static atomic_flag operation_desc_mmid_reported = ATOMIC_FLAG_INIT;
                if (!atomic_flag_test_and_set_explicit(&operation_desc_mmid_reported,
                            memory_order_relaxed)) {
                    fprintf(stderr,
                            "[ternary4-runtime] active API=operation-desc routing=topk tensor=%s K=%lld N=%lld routes=%lld tokens=%lld\n",
                            src0->name, (long long) ne00, (long long) ne01,
                            (long long) ids->ne[0], (long long) ids->ne[1]);
                }
            }
            if (phase_profile) {
                ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us,
                        phase_split_init_wait_us, phase_q8_wait_us,
                        phase_workspace_work_us, phase_workspace_wait_us, 0);
            }
            return;
        }
        if (ith == 0 && expert_sharded) {
            // Each backend owns complete experts but the meta output keeps the
            // full [N, top_k, tokens] shape. Initialize unowned route slots so
            // the following PARTIAL reduction joins disjoint values only.
            memset(dst->data, 0, ggml_nbytes(dst));
        }
        if (expert_sharded) {
            const uint64_t wait_start_us = phase_profile ? ggml_time_us() : 0;
            ggml_barrier(params->threadpool);
            if (phase_profile) {
                phase_split_init_wait_us = ggml_time_us() - wait_start_us;
            }
        }
        const size_t q8_row_bytes = pair_v6_q8_row_bytes;
        const size_t pair_v6_workspace_offset =
                (size_t) ((char *) wdata_cur - (char *) params->wdata);
        GGML_ASSERT(pair_v6_workspace_bytes > 0 && pair_v6_workspace_offset <= params->wsize &&
                    pair_v6_workspace_total <= params->wsize - pair_v6_workspace_offset);
        // Wait for every worker's Q8 conversion before preparing the shared
        // activation workspace. Standard MUL_MAT_ID scratch above provides an
        // aligned workspace base at wdata_cur.
        const uint64_t q8_wait_start_us = phase_profile ? ggml_time_us() : 0;
        ggml_barrier(params->threadpool);
        if (phase_profile) {
            phase_q8_wait_us = ggml_time_us() - q8_wait_start_us;
        }
        const size_t workspace_chunk = pair_v6_workspace_count / (size_t) nth;
        const size_t workspace_rem = pair_v6_workspace_count % (size_t) nth;
        const size_t workspace_begin = workspace_chunk * (size_t) ith +
                                       workspace_rem * (size_t) ith / (size_t) nth;
        const size_t workspace_end = workspace_chunk * (size_t) (ith + 1) +
                                     workspace_rem * (size_t) (ith + 1) / (size_t) nth;
        const uint64_t workspace_start_us = phase_profile ? ggml_time_us() : 0;
        for (size_t row = workspace_begin; row < workspace_end; ++row) {
            const size_t input_slot = row % (size_t) src1->ne[1];
            const size_t input_token = row / (size_t) src1->ne[1];
            const void * q8_row = direct_q4_mmid ? NULL :
                    (src1->type == GGML_TYPE_Q8_0
                        ? (const char *) src1->data + input_token * nb12 + input_slot * nb11
                        : (const char *) params->wdata + row * q8_row_bytes);
            const float * f32_row = direct_q4_mmid ? (const float *)
                    ((const char *) src1->data + input_token * nb12 + input_slot * nb11) : NULL;
            void * row_workspace = (char *) wdata_cur + row * pair_v6_workspace;
            if (!ggml_ternary4_prepare_activation_workspace(ne00, src0->name,
                                                            pair_v6_sidecar_rows, true, q8_row,
                                                            f32_row, row_workspace,
                                                            ggml_threadpool_get_execution_phase(params->threadpool))) {
                GGML_ABORT("ternary4 expert activation workspace preparation failed");
            }
        }
        if (phase_profile) {
            phase_workspace_work_us = ggml_time_us() - workspace_start_us;
        }
        const uint64_t workspace_wait_start_us = phase_profile ? ggml_time_us() : 0;
        ggml_barrier(params->threadpool);
        if (phase_profile) {
            phase_workspace_wait_us = ggml_time_us() - workspace_wait_start_us;
            phase_tile_start_us = ggml_time_us();
        }
        const int64_t tiles_per_expert = ne01 / 32 + (ne01 % 32 != 0);
        if (pair_v6_sidecar_rows <= 0 || pair_v6_sidecar_rows % 32 != 0) {
            GGML_ABORT("ternary4 expert sidecar has invalid per-expert tile stride");
        }
        // Expert-axis sharding leaves N unchanged. Each expert keeps the
        // original independent 32-row padding, while the sidecar tile index
        // remains global so either device can address its experts in place.
        const int64_t sidecar_tiles_per_expert = tiles_per_expert;
        if (sidecar_tiles_per_expert < tiles_per_expert) {
            GGML_ABORT("ternary4 expert sidecar is shorter than the local output shard");
        }
        const int64_t selected_rows = ids->ne[0] * ids->ne[1];
        const char * expert_tile_group_env = getenv("GGML_CPU_TERNARY4_EXPERT_TILE_GROUP");
        const bool enough_expert_reuse = selected_rows / n_as >= 4;
        const bool use_expert_tile_group = expert_tile_group_env
                ? strcmp(expert_tile_group_env, "0") != 0
                : enough_expert_reuse && tiles_per_expert >= nth;
        // Whole-expert CPU shards schedule only routes assigned to their shard.
        const bool compact_cpu_routes = expert_sharded && !use_expert_tile_group;
        int64_t cpu_route_count = selected_rows;
        if (compact_cpu_routes) {
            if (ith == 0) {
                cpu_route_count = 0;
                for (int64_t token_row = 0; token_row < ids->ne[1]; ++token_row) {
                    for (int id = 0; id < n_ids; ++id) {
                        const int32_t global_expert = *(const int32_t *) ((const char *) ids->data +
                                id * ids->nb[0] + token_row * ids->nb[1]);
                        if (global_expert < expert_base || global_expert >= expert_base + n_as) {
                            continue;
                        }
                        GGML_ASSERT(global_expert >= 0 && global_expert < ne02);
                        matrix_rows[cpu_route_count++] = (struct mmid_row_mapping) {id, (int32_t) token_row};
                    }
                }
                matrix_row_counts[0] = cpu_route_count;
            }
            ggml_barrier(params->threadpool);
            cpu_route_count = matrix_row_counts[0];
        }
        const int64_t total_tasks = cpu_route_count * tiles_per_expert;
        const char * contiguous_tasks_env = getenv("GGML_CPU_TERNARY4_MMID_CONTIGUOUS_TILES");
        const bool contiguous_tasks_default = src0->ne[2] > 1 && ids->ne[1] == 1 &&
                total_tasks >= 32LL * nth;
        const bool contiguous_tasks = contiguous_tasks_env != NULL
                ? contiguous_tasks_env[0] != '\0' && strcmp(contiguous_tasks_env, "0") != 0
                : contiguous_tasks_default;
        const char * route_hoist_env = getenv("GGML_CPU_TERNARY4_MMID_ROUTE_HOIST");
        const bool route_hoist = contiguous_tasks && route_hoist_env != NULL &&
                route_hoist_env[0] != '\0' && strcmp(route_hoist_env, "0") != 0;
        const int64_t task_chunk = total_tasks / nth;
        const int64_t task_rem = total_tasks % nth;
        const int64_t task_begin = task_chunk * ith + MIN((int64_t) ith, task_rem);
        const int64_t task_end = task_begin + task_chunk + (ith < task_rem ? 1 : 0);
        static atomic_flag compact_routes_reported = ATOMIC_FLAG_INIT;
        if (compact_cpu_routes && ith == 0 && !atomic_flag_test_and_set_explicit(
                    &compact_routes_reported, memory_order_relaxed)) {
            fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID compact CPU routes active owned=%lld/%lld tasks=%lld threads=%d\n",
                    (long long) cpu_route_count, (long long) selected_rows,
                    (long long) total_tasks, nth);
        }
        static atomic_flag contiguous_tasks_reported = ATOMIC_FLAG_INIT;
        if (contiguous_tasks && ith == 0 && !atomic_flag_test_and_set_explicit(
                    &contiguous_tasks_reported, memory_order_relaxed)) {
            fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID contiguous tile scheduling tasks=%lld threads=%d mode=%s\n",
                    (long long) total_tasks, nth, contiguous_tasks_env ? "forced" : "auto");
        }
        static atomic_flag route_hoist_reported = ATOMIC_FLAG_INIT;
        if (route_hoist && ith == 0 && !atomic_flag_test_and_set_explicit(
                    &route_hoist_reported, memory_order_relaxed)) {
            fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID route-hoist enabled tasks=%lld routes=%lld tiles_per_route=%lld\n",
                    (long long) total_tasks, (long long) selected_rows,
                    (long long) tiles_per_expert);
        }
        if (use_expert_tile_group) {
            // Build the existing expert-to-row map, then process small groups
            // of rows selecting the same expert while one output tile is hot.
            // The V7 leaf and arithmetic are unchanged; group-sized tasks keep
            // load balancing across workers when expert counts are skewed.
            if (ith == 0) {
                memset(matrix_row_counts, 0, (size_t) n_as * sizeof(int64_t));
                for (int64_t token_row = 0; token_row < ids->ne[1]; ++token_row) {
                    for (int id = 0; id < n_ids; ++id) {
                        const int32_t global_expert = *(const int32_t *) ((const char *) ids->data +
                                id * ids->nb[0] + token_row * ids->nb[1]);
                        if (expert_sharded &&
                                (global_expert < expert_base || global_expert >= expert_base + n_as)) {
                            continue;
                        }
                        GGML_ASSERT(global_expert >= 0 && global_expert < ne02);
                        const int32_t expert = (int32_t) (global_expert - expert_base);
                        GGML_ASSERT(expert >= 0 && expert < n_as);
                        MMID_MATRIX_ROW(expert, matrix_row_counts[expert]) =
                                (struct mmid_row_mapping) {id, (int32_t) token_row};
                        matrix_row_counts[expert] += 1;
                    }
                }
            }
            ggml_barrier(params->threadpool);
            const char * expert_batch2_env = getenv("GGML_CPU_TERNARY4_EXPERT_BATCH2");
            const bool expert_batch2 = expert_batch2_env != NULL && expert_batch2_env[0] != '\0' &&
                    strcmp(expert_batch2_env, "0") != 0 && ggml_ternary4_pair_batch2_available();
            static atomic_flag expert_group_reported = ATOMIC_FLAG_INIT;
            if (ith == 0 && !atomic_flag_test_and_set_explicit(
                    &expert_group_reported, memory_order_relaxed)) {
                fprintf(stderr, "[ternary4-runtime] expert-tile-group MUL_MAT_ID tokens=%lld top_k=%d experts=%lld tiles=%lld row_group=8 batch2=%d\n",
                        (long long) ids->ne[1], n_ids, (long long) n_as,
                        (long long) tiles_per_expert, (int) expert_batch2);
            }
            const int64_t row_group_size = 8;
            for (int64_t expert = 0; expert < n_as; ++expert) {
                const int64_t expert_rows = matrix_row_counts[expert];
                if (expert_rows == 0) continue;
                const size_t expert_row_base = (size_t) expert * (size_t) n_ids * (size_t) ids->ne[1];
                const int64_t row_groups = (expert_rows + row_group_size - 1) / row_group_size;
                const int64_t expert_tasks = tiles_per_expert * row_groups;
                for (int64_t task = ith; task < expert_tasks; task += nth) {
                    const int64_t tile = task / row_groups;
                    const int64_t row_group = task % row_groups;
                    const int64_t row_begin = tile * 32;
                    const size_t valid = (size_t) MIN((int64_t) 32, ne01 - row_begin);
                    const size_t global_expert = (size_t) (expert_base + expert);
                    const size_t tile_index = global_expert * (size_t) sidecar_tiles_per_expert + (size_t) tile;
                    const int64_t local_begin = row_group * row_group_size;
                    const int64_t local_end = MIN(local_begin + row_group_size, expert_rows);
                    for (int64_t local_row = local_begin; local_row < local_end; ++local_row) {
                        const struct mmid_row_mapping row_mapping = matrix_rows[expert_row_base + (size_t) local_row];
                        const size_t selected_slot = (size_t) row_mapping.i1;
                        const size_t token_row = (size_t) row_mapping.i2;
                        const size_t input_row = token_row * (size_t) ne11 + selected_slot % (size_t) ne11;
                        const void * row_workspace = (const char *) wdata_cur + input_row * pair_v6_workspace;
                        if (expert_batch2 && local_row + 1 < local_end) {
                            const struct mmid_row_mapping next_mapping = matrix_rows[
                                    expert_row_base + (size_t) local_row + 1];
                            const size_t next_slot = (size_t) next_mapping.i1;
                            const size_t next_token = (size_t) next_mapping.i2;
                            const size_t next_input_row = next_token * (size_t) ne11 + next_slot % (size_t) ne11;
                            const void * next_workspace = (const char *) wdata_cur +
                                    next_input_row * pair_v6_workspace;
                            float values0[32], values1[32];
                            if (ggml_ternary4_compute_tile_pair2(src0->name, ne00, pair_v6_sidecar_rows,
                                    tile_index, (size_t) ith, (size_t) nth, row_workspace,
                                    next_workspace, values0, values1)) {
                                char * dst0 = (char *) dst->data + selected_slot * (size_t) nb1 +
                                        token_row * (size_t) nb2 + (size_t) row_begin * (size_t) nb0;
                                char * dst1 = (char *) dst->data + next_slot * (size_t) nb1 +
                                        next_token * (size_t) nb2 + (size_t) row_begin * (size_t) nb0;
                                memcpy(dst0, values0, valid * sizeof(float));
                                memcpy(dst1, values1, valid * sizeof(float));
                                ++local_row;
                                continue;
                            }
                        }
                        char * dst_row = (char *) dst->data + selected_slot * (size_t) nb1 +
                                token_row * (size_t) nb2;
                        if (!ggml_ternary4_compute_tile(src0->name, ne00, pair_v6_sidecar_rows,
                                (size_t) ne01, tile_index, (size_t) ith, (size_t) nth,
                                row_workspace, dst_row, (size_t) nb1, (size_t) nb0)) {
                            GGML_ABORT("ternary4 expert-tile-group execution failed");
                        }
                    }
                }
            }
            const char * output_hash_env = getenv("GGML_CPU_TERNARY4_MMID_OUTPUT_HASH");
            if (output_hash_env != NULL && output_hash_env[0] != '\0' && output_hash_env[0] != '0') {
                ggml_barrier(params->threadpool);
                if (ith == 0) {
                    uint64_t hash = UINT64_C(1469598103934665603);
                    const uint8_t * bytes = (const uint8_t *) dst->data;
                    for (size_t i = 0; i < ggml_nbytes(dst); ++i) {
                        hash ^= bytes[i];
                        hash *= UINT64_C(1099511628211);
                    }
                    fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID output hash tensor=%s bytes=%zu hash=%016" PRIx64 "\n",
                            src0->name, ggml_nbytes(dst), hash);
                }
                ggml_barrier(params->threadpool);
            }
            if (phase_profile) {
                ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us, phase_split_init_wait_us,
                        phase_q8_wait_us, phase_workspace_work_us, phase_workspace_wait_us,
                        ggml_time_us() - phase_tile_start_us);
            }
            return;
        }
        if (route_hoist && task_begin < task_end) {
            // The contiguous worker range contains complete runs of output
            // tiles for each selected route, except at its two boundaries.
            // Resolve route IDs and activation workspace once per run; each
            // tile still enters the same pair-v6 leaf with the same inputs.
            const int64_t first_route = task_begin / tiles_per_expert;
            const int64_t last_route = (task_end - 1) / tiles_per_expert;
            for (int64_t selected_row = first_route; selected_row <= last_route; ++selected_row) {
                const int64_t route_task_begin = selected_row * tiles_per_expert;
                const int64_t tile_begin = MAX((int64_t) 0, task_begin - route_task_begin);
                const int64_t tile_end = MIN(tiles_per_expert, task_end - route_task_begin);
                const struct mmid_row_mapping route = compact_cpu_routes
                        ? matrix_rows[selected_row]
                        : (struct mmid_row_mapping) {
                                (int32_t) (selected_row % ids->ne[0]),
                                (int32_t) (selected_row / ids->ne[0])};
                const int64_t selected_expert = route.i1;
                const int64_t token_row = route.i2;
                const int32_t global_expert = *(const int32_t *) ((const char *) ids->data +
                        selected_expert * ids->nb[0] + token_row * ids->nb[1]);
                if (expert_sharded &&
                        (global_expert < expert_base || global_expert >= expert_base + n_as)) {
                    continue;
                }
                GGML_ASSERT(global_expert >= 0 && global_expert < ne02);
                const int32_t expert = (int32_t) (global_expert - expert_base);
                GGML_ASSERT(expert >= 0 && expert < n_as);
                const size_t global_expert_index = (size_t) global_expert;
                const size_t input_row = (size_t) token_row * (size_t) ne11 +
                        (size_t) (selected_expert % ne11);
                const void * row_workspace = (const char *) wdata_cur + input_row * pair_v6_workspace;
                char * dst_route = (char *) dst->data + (size_t) selected_expert * nb1 +
                        (size_t) token_row * nb2;
                for (int64_t tile = tile_begin; tile < tile_end; ++tile) {
                    const size_t tile_index = global_expert_index * (size_t) sidecar_tiles_per_expert +
                            (size_t) tile;
                    if (tile_index >= (size_t) pair_v6_sidecar_rows / 32) {
                        GGML_ABORT("ternary4 expert sidecar tile is outside the original expert range");
                    }
                    if (!ggml_ternary4_compute_tile(src0->name, ne00, pair_v6_sidecar_rows,
                            (size_t) ne01, tile_index, (size_t) ith, (size_t) nth,
                            row_workspace, dst_route, (size_t) nb1, (size_t) nb0)) {
                        GGML_ABORT("ternary4 expert tile execution failed");
                    }
                }
            }
        } else for (int64_t task = contiguous_tasks ? task_begin : ith;
                task < (contiguous_tasks ? task_end : total_tasks);
                task += contiguous_tasks ? 1 : nth) {
            const int64_t selected_row = task / tiles_per_expert;
            const struct mmid_row_mapping route = compact_cpu_routes
                    ? matrix_rows[selected_row]
                    : (struct mmid_row_mapping) {
                            (int32_t) (selected_row % ids->ne[0]),
                            (int32_t) (selected_row / ids->ne[0])};
            const int64_t selected_expert = route.i1;
            const int64_t token_row = route.i2;
            const int64_t tile = task % tiles_per_expert;
            const int32_t global_expert = *(const int32_t *) ((const char *) ids->data +
                    selected_expert * ids->nb[0] + token_row * ids->nb[1]);
            if (expert_sharded &&
                    (global_expert < expert_base || global_expert >= expert_base + n_as)) {
                continue;
            }
            GGML_ASSERT(global_expert >= 0 && global_expert < ne02);
            const int32_t expert = (int32_t) (global_expert - expert_base);
            GGML_ASSERT(expert >= 0 && expert < n_as);

            const size_t tile_index = (size_t) global_expert * (size_t) sidecar_tiles_per_expert + (size_t) tile;
            if (tile_index >= (size_t) pair_v6_sidecar_rows / 32) {
                GGML_ABORT("ternary4 expert sidecar tile is outside the original expert range");
            }
            const size_t input_row = (size_t) token_row * (size_t) ne11 +
                    (size_t) (selected_expert % ne11);
            const size_t workspace_row = input_row;
            const void * row_workspace = (const char *) wdata_cur + workspace_row * pair_v6_workspace;
            char * dst_row = (char *) dst->data + selected_expert * nb1 + token_row * nb2;
            if (!ggml_ternary4_compute_tile(src0->name, ne00, pair_v6_sidecar_rows,
                    (size_t) ne01, tile_index, (size_t) ith, (size_t) nth,
                    row_workspace, dst_row, (size_t) nb1, (size_t) nb0)) {
                GGML_ABORT("ternary4 expert tile execution failed");
            }
        }
        const char * output_hash_env = getenv("GGML_CPU_TERNARY4_MMID_OUTPUT_HASH");
        if (output_hash_env != NULL && output_hash_env[0] != '\0' && output_hash_env[0] != '0') {
            ggml_barrier(params->threadpool);
            if (ith == 0) {
                uint64_t hash = UINT64_C(1469598103934665603);
                const uint8_t * bytes = (const uint8_t *) dst->data;
                for (size_t i = 0; i < ggml_nbytes(dst); ++i) {
                    hash ^= bytes[i];
                    hash *= UINT64_C(1099511628211);
                }
                fprintf(stderr, "[ternary4-runtime] MUL_MAT_ID output hash tensor=%s bytes=%zu hash=%016" PRIx64 "\n",
                        src0->name, ggml_nbytes(dst), hash);
            }
            ggml_barrier(params->threadpool);
        }
        if (phase_profile) {
            ggml_cpu_mmid_phase_profile_record(ith, phase_q8_work_us, phase_split_init_wait_us,
                    phase_q8_wait_us, phase_workspace_work_us, phase_workspace_wait_us,
                    ggml_time_us() - phase_tile_start_us);
        }
        return;
    }
#endif

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                assert(i02 >= 0 && i02 < n_as);

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(const struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
        case GGML_OP_SET_ROWS:
            {
                // FIXME: get_rows can use additional threads, but the cost of launching additional threads
                // decreases performance with GPU offloading
                //n_tasks = n_threads;
                n_tasks = 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

void ggml_threadpool_set_execution_phase(struct ggml_threadpool * threadpool, int phase) {
    if (!threadpool) return;
    const int valid_phase = phase == GGML_CPU_EXECUTION_PHASE_PREFILL ||
            phase == GGML_CPU_EXECUTION_PHASE_DECODE ? phase : GGML_CPU_EXECUTION_PHASE_NONE;
    atomic_store_explicit(&threadpool->execution_phase, valid_phase, memory_order_release);
}

int ggml_threadpool_get_execution_phase(struct ggml_threadpool * threadpool) {
    return threadpool
            ? atomic_load_explicit(&threadpool->execution_phase, memory_order_acquire)
            : 0;
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        if (node->src[0]->type == GGML_TYPE_B1I8) {
                            cur = ggml_b1i8_work_size(node->src[0], n_tasks);
                        }
                        #if defined(GGML_INDEXED_EXEC)
                        else if (node->src[0]->type == GGML_TYPE_QV8) {
                            cur = ggml_qv8_work_size(node->src[0], n_tasks);
                        }
                        else if (ggml_indexed_ternary_tensor_enabled(node->src[0]) &&
                                 (node->src[1]->type == GGML_TYPE_F32 ||
                                  node->src[1]->type == ((node->src[0]->type == GGML_TYPE_STQ1_0 ||
                                          node->src[0]->type == GGML_TYPE_TQ1_0 ||
                                          node->src[0]->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                                          node->src[0]->type == GGML_TYPE_IDXEXEC_MASK32)
                                          ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0)) &&
                                 node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                                 node->src[1]->ne[0] == node->src[0]->ne[0] &&
                                 node->src[1]->ne[1] > 0 &&
                                 node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1) {
                            const size_t input_rows = (size_t) node->src[1]->ne[1];
                            const enum ggml_type indexed_q8_type =
                                    (node->src[0]->type == GGML_TYPE_I2_S ||
                                     node->src[0]->type == GGML_TYPE_I2_V_4)
                                    ? GGML_TYPE_F32 :
                                    (node->src[0]->type == GGML_TYPE_STQ1_0 ||
                                     node->src[0]->type == GGML_TYPE_TQ1_0 ||
                                     node->src[0]->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                                     node->src[0]->type == GGML_TYPE_IDXEXEC_MASK32)
                                    ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
                            const size_t q8_row_bytes = ggml_row_size(indexed_q8_type,
                                                                      node->src[1]->ne[0]);
                            const size_t batch_tiles = ((size_t) node->src[0]->ne[1] + 31) / 32;
                            const size_t batch_rows = MIN((size_t) 4, input_rows);
                            const size_t batch_row_groups = batch_rows == 0 ? 0 :
                                    input_rows / batch_rows + (input_rows % batch_rows != 0);
                            const bool batch_task_count_safe = batch_tiles != 0 &&
                                    batch_tiles <= (size_t) INT_MAX;
                            const size_t batch_scratch = input_rows > 1 &&
                                    batch_row_groups >= (size_t) n_tasks && batch_task_count_safe &&
                                    ggml_indexed_ternary_prefill_batch_enabled_for(node->src[0])
                                    ? ggml_indexed_ternary_batch_workspace_size(
                                            node->src[0], input_rows) : 0;
                            const size_t batch_alignment = batch_scratch != 0
                                    ? ggml_indexed_ternary_batch_workspace_alignment(
                                            node->src[0], input_rows) : 0;
                            const bool use_prefill_batch = batch_scratch != 0 &&
                                    batch_alignment != 0;
                            const size_t scratch = use_prefill_batch ? batch_scratch :
                                    ggml_indexed_ternary_workspace_size(node->src[0]);
                            const size_t alignment = use_prefill_batch ? batch_alignment :
                                    ggml_indexed_ternary_workspace_alignment(node->src[0]);
                            if (q8_row_bytes != 0 && input_rows <= SIZE_MAX / q8_row_bytes &&
                                alignment != 0 && scratch <= SIZE_MAX - (alignment - 1)) {
                                const size_t q8_bytes = node->src[1]->type == GGML_TYPE_F32 &&
                                        node->src[0]->type != GGML_TYPE_I2_S &&
                                        node->src[0]->type != GGML_TYPE_I2_V_4
                                        ? q8_row_bytes * input_rows : 0;
                                if (q8_bytes <= SIZE_MAX - (alignment - 1)) {
                                    const size_t q8_end = q8_bytes + alignment - 1;
                                    const size_t remainder = scratch % alignment;
                                    const size_t scratch_stride = remainder == 0 ? scratch :
                                            scratch + (alignment - remainder);
                                    const size_t multiplier = use_prefill_batch ?
                                            (size_t) n_tasks :
                                            (input_rows >= (size_t) n_tasks
                                                    ? 1u : (size_t) n_tasks);
                                    if (input_rows <= SIZE_MAX / multiplier) {
                                        const size_t scratch_count = use_prefill_batch ?
                                                (size_t) n_tasks :
                                                input_rows * multiplier;
                                        if (scratch_stride == 0 ||
                                            scratch_count <= SIZE_MAX / scratch_stride) {
                                            const size_t scratch_total =
                                                    scratch_count * scratch_stride;
                                            const bool scratch_valid = true;
                                            cur = scratch_valid && scratch_total <= SIZE_MAX - q8_end
                                                    ? q8_end + scratch_total : 0;
                                        }
                                    }
                                }
                            }
                        }
        else if ((node->src[0]->type == GGML_TYPE_PTQ1_0 ||
                  node->src[0]->type == GGML_TYPE_PQ2_0 ||
                  node->src[0]->type == GGML_TYPE_Q2_0) &&
                                 (node->src[1]->type == GGML_TYPE_F32 ||
                                  node->src[1]->type == GGML_TYPE_Q8_0) &&
                                 node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                                 node->src[1]->ne[0] > 0 && node->src[1]->ne[1] > 0 &&
                                 node->src[1]->ne[2] == 1 &&
                                 node->src[1]->ne[3] == 1 &&
                                 node->src[1]->ne[0] == node->src[0]->ne[0] &&
                                 ggml_ternary4_tensor_supported(node->src[0]->name,
                                     node->src[0]->ne[0], node->src[0]->ne[1])) {
                            const size_t input_rows = (size_t) node->src[1]->ne[1];
                            const size_t q8_row_bytes = ggml_row_size(GGML_TYPE_Q8_0,
                                                                      node->src[1]->ne[0]);
                            const size_t scratch = ggml_ternary4_workspace_size(
                                    node->src[1]->ne[0], n_tasks);
                            if (q8_row_bytes != 0 && input_rows <= SIZE_MAX / q8_row_bytes &&
                                scratch > 0 && scratch <= SIZE_MAX - (GGML_CACHE_LINE - 1)) {
                                const size_t q8_bytes = node->src[1]->type == GGML_TYPE_F32
                                    ? q8_row_bytes * input_rows : 0;
                                if (q8_bytes <= SIZE_MAX - (GGML_CACHE_LINE - 1)) {
                                    const size_t q8_end = (q8_bytes + GGML_CACHE_LINE - 1) &
                                                          ~(size_t)(GGML_CACHE_LINE - 1);
                                    const size_t workspace_stride = (scratch + GGML_CACHE_LINE - 1) &
                                                                    ~(size_t)(GGML_CACHE_LINE - 1);
                                    cur = input_rows <= (SIZE_MAX - q8_end) / workspace_stride
                                        ? q8_end + input_rows * workspace_stride : 0;
                                }
                            }
                        }
                        #endif
                        else {
                            const enum ggml_type vec_dot_type = ggml_cpu_vec_dot_type(node->src[0]);

                            if (node->src[1]->type != vec_dot_type) {
                                cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                            }
                        }
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        if (src0->type == GGML_TYPE_I2_S) {
                            GGML_ABORT("I2_S MUL_MAT_ID is unsupported until a routed I2_S executor is registered: %s", src0->name);
                        }
                        enum ggml_type vec_dot_type = ggml_cpu_vec_dot_type(src0);
#if defined(GGML_INDEXED_EXEC)
                        const char * indexed_expert_split_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
                        const bool indexed_expert_sharded = indexed_expert_split_env != NULL &&
                                strcmp(indexed_expert_split_env, "1") == 0;
                        const int32_t indexed_expert_base = indexed_expert_sharded
                                ? ggml_get_op_params_i32(src0, 0) : 0;
                        const bool indexed_mmid_supported = ggml_indexed_ternary_mmid_supported(
                                src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
                        int64_t pair_v6_sidecar_rows = 0;
                        const bool pair_v6_supported = !indexed_mmid_supported &&
                                ggml_ternary4_mmid_pair_v6_supported(
                                    src0, src1, ids, n_tasks, &pair_v6_sidecar_rows);
                        if (indexed_mmid_supported) {
                            vec_dot_type = (src0->type == GGML_TYPE_I2_S ||
                                            src0->type == GGML_TYPE_I2_V_4)
                                    ? GGML_TYPE_F32 :
                                    (src0->type == GGML_TYPE_STQ1_0 ||
                                     src0->type == GGML_TYPE_TQ1_0 ||
                                     src0->type == GGML_TYPE_IDXEXEC_STRUCT32 ||
                                     src0->type == GGML_TYPE_IDXEXEC_MASK32)
                                    ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
                        } else if (pair_v6_supported) {
                            vec_dot_type = GGML_TYPE_Q8_0;
                        }
#endif
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
#if defined(GGML_INDEXED_EXEC)
                        {
                            size_t extra = 0;
                            bool workspace_required = false;
                            bool workspace_valid = true;
                            if (pair_v6_supported) {
                                workspace_required = true;
                                const size_t workspace_bytes = ggml_ternary4_workspace_size(
                                        src0->ne[0], n_tasks);
                                if (workspace_bytes == 0 ||
                                    workspace_bytes > SIZE_MAX - (CACHE_LINE_SIZE - 1)) {
                                    workspace_valid = false;
                                } else {
                                    const size_t workspace_stride =
                                            (workspace_bytes + CACHE_LINE_SIZE - 1) &
                                            ~(size_t)(CACHE_LINE_SIZE - 1);
                                    const size_t channels = (size_t) src1->ne[1];
                                    const size_t tokens = (size_t) src1->ne[2];
                                    if (channels == 0 || tokens > SIZE_MAX / channels) {
                                        workspace_valid = false;
                                    } else {
                                        const size_t workspace_count = channels * tokens;
                                        if (workspace_count == 0 ||
                                            workspace_stride > SIZE_MAX / workspace_count) {
                                            workspace_valid = false;
                                        } else {
                                            extra = workspace_stride * workspace_count;
                                        }
                                    }
                                }
                            }
                            const bool operation_desc_mmid_input =
                                    src1->type == GGML_TYPE_F32 ||
                                    (src1->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(src1));
                            if (!indexed_mmid_supported && operation_desc_mmid_input) {
                                const char * expert_split_env = getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");
                                const int64_t expert_base = expert_split_env != NULL &&
                                        strcmp(expert_split_env, "1") == 0
                                        ? ggml_get_op_params_i32(src0, 0) : 0;
                                const size_t operation_desc_workspace =
                                        ggml_ternary4_operation_desc_mmid_workspace_size(
                                                src0->name, src0->ne[0], src0->ne[1],
                                                expert_base, src0->ne[2], ids->ne[1],
                                                ids->ne[0], src1->ne[1]);
                                if (operation_desc_workspace != 0) {
                                    workspace_required = true;
                                    if (extra > SIZE_MAX - CACHE_LINE_SIZE) {
                                        workspace_valid = false;
                                    } else {
                                        extra = MAX(extra, operation_desc_workspace);
                                        if (extra > SIZE_MAX - CACHE_LINE_SIZE) {
                                            workspace_valid = false;
                                        } else {
                                            extra += CACHE_LINE_SIZE;
                                        }
                                    }
                                }
                            }
                            if (workspace_required) {
                                if (!workspace_valid || extra == 0 || cur > SIZE_MAX - extra) {
                                    cur = 0;
                                } else {
                                    cur += extra;
                                }
                            }
                        }
                        if (indexed_mmid_supported) {
                            const size_t alignment = ggml_indexed_ternary_mmid_workspace_alignment(
                                    src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
                            const size_t workspace = ggml_indexed_ternary_mmid_workspace_size(
                                    src0, src1, ids, indexed_expert_base, indexed_expert_sharded);
                            if (alignment == 0 || workspace == SIZE_MAX ||
                                workspace > SIZE_MAX - (alignment - 1)) {
                                cur = 0;
                            } else {
                                const size_t remainder = workspace % alignment;
                                const size_t stride = remainder == 0 ? workspace :
                                        workspace + (alignment - remainder);
                                const size_t workers = (size_t) n_tasks;
                                const size_t padding = alignment - 1;
                                if (stride != 0 && workers > (SIZE_MAX - padding) / stride) {
                                    cur = 0;
                                } else {
                                    const size_t extra = padding + stride * workers;
                                    cur = cur <= SIZE_MAX - extra ? cur + extra : 0;
                                }
                            }
                        }
#endif
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        const int64_t K   = ggml_get_op_params_i32(node, 0);
                        const bool two_pass = ggml_get_op_params_i32(node, 3) != 0;
                        const bool kda = node->src[3]->ne[0] == S_v;
                        const int64_t per_thread = S_v + (two_pass ? S_v : 0) + (two_pass && kda ? S_v : 0) + (K > 1 ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards
static bool ggml_cpu_disable_moe_add_fusion = false; // initialized once in ggml_cpu_init(), read-only afterwards
static bool ggml_cpu_moe_add_fusion_trace = false; // initialized once in ggml_cpu_init(), read-only afterwards
static atomic_int ggml_cpu_moe_add_fusion_trace_count = 0;

// Fuse the left-to-right ADD chain used to aggregate expert views. Keep the
// per-element FP32 addition order identical to the original graph while
// avoiding intermediate tensors and worker barriers between the ADD nodes.
#define GGML_CPU_MOE_ADD_MAX_EXPERTS 32

static bool ggml_cpu_moe_add_is_ordered_view(
        const struct ggml_tensor * view,
        const struct ggml_tensor * experts,
        const struct ggml_tensor * shape,
        int64_t expert_index) {
    if (view == NULL || experts == NULL || shape == NULL ||
        view->op != GGML_OP_VIEW || view->view_src != experts ||
        view->type != GGML_TYPE_F32 || experts->type != GGML_TYPE_F32 ||
        view->nb[0] != sizeof(float) ||
        experts->ne[0] != shape->ne[0] ||
        experts->ne[1] <= expert_index ||
        experts->ne[2] != shape->ne[1] || experts->ne[3] != 1 ||
        shape->ne[2] != 1 || shape->ne[3] != 1 ||
        !ggml_are_same_shape(view, shape)) {
        return false;
    }

    return view->view_offs == (size_t) expert_index * experts->nb[1];
}

static void ggml_cpu_compute_moe_add_chain(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst,
        const struct ggml_tensor * const * expert_views,
        int n_experts,
        const struct ggml_tensor * epilogue_src) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(n_experts >= 3 && n_experts <= GGML_CPU_MOE_ADD_MAX_EXPERTS);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t n_rows = ggml_nrows(dst);
    const int64_t rows_per_thread = (n_rows + params->nth - 1) / params->nth;
    const int64_t row_begin = rows_per_thread * params->ith;
    const int64_t row_end = MIN(row_begin + rows_per_thread, n_rows);

    for (int64_t row = row_begin; row < row_end; ++row) {
        const int64_t i3 = row / (ne2 * ne1);
        const int64_t i2 = (row - i3 * ne2 * ne1) / ne1;
        const int64_t i1 = row - i3 * ne2 * ne1 - i2 * ne1;
        float * dst_row = (float *) ((char *) dst->data +
                i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        const struct ggml_tensor * view0 = expert_views[0];
        const struct ggml_tensor * view1 = expert_views[1];
        const float * src0_row = (const float *) ((const char *) view0->data +
                i1 * view0->nb[1] + i2 * view0->nb[2] + i3 * view0->nb[3]);
        const float * src1_row = (const float *) ((const char *) view1->data +
                i1 * view1->nb[1] + i2 * view1->nb[2] + i3 * view1->nb[3]);

        ggml_vec_add_f32((int) ne0, dst_row, src0_row, src1_row);

        for (int expert = 2; expert < n_experts; ++expert) {
            const struct ggml_tensor * view = expert_views[expert];
            const float * src_row = (const float *) ((const char *) view->data +
                    i1 * view->nb[1] + i2 * view->nb[2] + i3 * view->nb[3]);
            ggml_vec_add_f32((int) ne0, dst_row, dst_row, src_row);
        }

        if (epilogue_src != NULL) {
            const float * epilogue_row = (const float *) ((const char *) epilogue_src->data +
                    i1 * epilogue_src->nb[1] + i2 * epilogue_src->nb[2] + i3 * epilogue_src->nb[3]);
            ggml_vec_add_f32((int) ne0, dst_row, dst_row, epilogue_row);
        }
    }
}

static int ggml_cpu_try_fuse_moe_add_chain(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params) {
    if (ggml_cpu_disable_moe_add_fusion || params->use_ref ||
        node_n < 0 || node_n >= cgraph->n_nodes) {
        return 0;
    }

    const struct ggml_tensor * first_add = cgraph->nodes[node_n];
    if (first_add->op != GGML_OP_ADD || first_add->type != GGML_TYPE_F32 ||
        first_add->src[0] == NULL || first_add->src[1] == NULL ||
        first_add->src[0]->op != GGML_OP_VIEW || first_add->src[1]->op != GGML_OP_VIEW) {
        return 0;
    }

    const struct ggml_tensor * experts = first_add->src[0]->view_src;
    if (experts == NULL ||
        !ggml_cpu_moe_add_is_ordered_view(first_add->src[0], experts, first_add, 0) ||
        !ggml_cpu_moe_add_is_ordered_view(first_add->src[1], experts, first_add, 1) ||
        first_add->ne[0] > INT_MAX) {
        return 0;
    }

    const struct ggml_tensor * expert_views[GGML_CPU_MOE_ADD_MAX_EXPERTS];
    expert_views[0] = first_add->src[0];
    expert_views[1] = first_add->src[1];
    int n_experts = 2;

    while (n_experts < GGML_CPU_MOE_ADD_MAX_EXPERTS && node_n + n_experts - 1 < cgraph->n_nodes) {
        const struct ggml_tensor * add = cgraph->nodes[node_n + n_experts - 1];
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 ||
            add->src[0] != cgraph->nodes[node_n + n_experts - 2] || add->src[1] == NULL ||
            !ggml_cpu_moe_add_is_ordered_view(add->src[1], experts, first_add, n_experts)) {
            break;
        }
        expert_views[n_experts++] = add->src[1];
    }

    // The fusion is worthwhile for a multi-add chain; requiring at least
    // three experts also keeps ordinary two-input ADDs on the regular path.
    if (n_experts < 3 || n_experts == GGML_CPU_MOE_ADD_MAX_EXPERTS) {
        return 0;
    }

    const int n_expert_adds = n_experts - 1;
    const struct ggml_tensor * last_expert_add = cgraph->nodes[node_n + n_expert_adds - 1];
    const struct ggml_tensor * epilogue_src = NULL;
    int n_adds = n_expert_adds;

    // Qwen3-MoE applies the residual as the immediately following ADD.
    // Fuse it as the final vector addition while preserving its original
    // operand order: (((expert0 + expert1) + ...) + expertN) + residual.
    if (node_n + n_expert_adds < cgraph->n_nodes) {
        const struct ggml_tensor * residual_add = cgraph->nodes[node_n + n_expert_adds];
        if (residual_add->op == GGML_OP_ADD && residual_add->type == GGML_TYPE_F32 &&
            residual_add->src[0] == last_expert_add && residual_add->src[1] != NULL &&
            residual_add->src[1]->type == GGML_TYPE_F32 &&
            residual_add->src[1]->nb[0] == sizeof(float) &&
            ggml_are_same_shape(residual_add->src[1], last_expert_add) &&
            ggml_are_same_shape(residual_add, last_expert_add)) {
            epilogue_src = residual_add->src[1];
            n_adds++;
        }
    }

    int node_idxs[GGML_CPU_MOE_ADD_MAX_EXPERTS];
    enum ggml_op ops[GGML_CPU_MOE_ADD_MAX_EXPERTS];
    for (int i = 0; i < n_adds; ++i) {
        node_idxs[i] = node_n + i;
        ops[i] = GGML_OP_ADD;
    }
    if (!ggml_can_fuse_ext(cgraph, node_idxs, ops, n_adds)) {
        return 0;
    }

    struct ggml_tensor * final_add = cgraph->nodes[node_n + n_adds - 1];
    if (!ggml_is_contiguous(final_add)) {
        return 0;
    }

    ggml_cpu_compute_moe_add_chain(params, final_add, expert_views, n_experts, epilogue_src);

    if (ggml_cpu_moe_add_fusion_trace &&
        atomic_fetch_add_explicit(&ggml_cpu_moe_add_fusion_trace_count, 1, memory_order_relaxed) < 3) {
        fprintf(stderr, "[ggml-cpu-moe-add-fusion] experts=%d residual=%d shape=%" PRId64 "x%" PRId64 " nodes_skipped=%d\n",
                n_experts, epilogue_src != NULL, final_add->ne[0], final_add->ne[1], n_adds - 1);
    }

    return n_adds - 1;
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_ADD) {
        const int n_moe_adds_fused = ggml_cpu_try_fuse_moe_add_chain(cgraph, node_n, params);
        if (n_moe_adds_fused > 0) {
            return n_moe_adds_fused;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

// Optional graph-op wall-time profiler. Set GGML_CPU_NODE_PROFILE=1 to enable.
// Thread 0 measures through each worker barrier, so this reports critical-path
// wall time per graph node rather than summed worker CPU time.
static atomic_int ggml_cpu_node_profile_wall_us[GGML_OP_COUNT];
static atomic_int ggml_cpu_node_profile_count[GGML_OP_COUNT];
static atomic_uint_fast64_t ggml_cpu_node_dispatch_worker_us[GGML_OP_COUNT];
static atomic_uint_fast64_t ggml_cpu_node_barrier_worker_us[GGML_OP_COUNT];
static atomic_uint_fast64_t ggml_cpu_serial_barriers_skipped;
static atomic_flag ggml_cpu_node_profile_atexit_registered = ATOMIC_FLAG_INIT;

static bool ggml_cpu_node_profile_enabled(void) {
    const char * value = getenv("GGML_CPU_NODE_PROFILE");
    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

static bool ggml_cpu_node_wait_profile_enabled(void) {
    const char * value = getenv("GGML_CPU_NODE_WAIT_PROFILE");
    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

static bool ggml_cpu_serial_graph_ops_enabled(void) {
    const char * value = getenv("GGML_CPU_SERIAL_GRAPH_OPS");
    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

// A single-task node is executed by worker 0; the other workers do not touch
// its output. Barriers can be coalesced across a run of such nodes, provided
// the next computed group is also single-task. The barrier before the next
// multi-task group (or the final graph barrier) still publishes all results.
// This list is deliberately explicit: ggml_get_n_tasks() is a planning and
// workspace hint, and several ops that report one task still partition work
// using params->nth when the graph has multiple workers.
static bool ggml_cpu_node_is_single_worker(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_DIAG:
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
        case GGML_OP_GET_ROWS_BACK:
            return true;
        default:
            return false;
    }
}

// These independent, pointwise/copy-like ops can be run by worker 0 for small
// outputs. Keeping the bound low limits serial work; it also makes neighboring
// small ops eligible for barrier coalescing. Do not add reductions or ops with
// internal barriers here.
static bool ggml_cpu_node_can_run_serial(const struct ggml_tensor * node) {
    if (ggml_nelements(node) > 1024) {
        return false;
    }

    switch (node->op) {
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_UNARY:
        case GGML_OP_GET_ROWS:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_DIV:
        case GGML_OP_MUL:
            return true;
        default:
            return false;
    }
}

static int ggml_cpu_find_computed_node(const struct ggml_cgraph * cgraph, int node_n, int direction) {
    for (int i = node_n; i >= 0 && i < cgraph->n_nodes; i += direction) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_op_is_empty(node->op) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return i;
        }
    }
    return -1;
}

static bool ggml_cpu_node_is_serial_in_graph(const struct ggml_cgraph * cgraph, int node_n) {
    if (node_n < 0 || node_n >= cgraph->n_nodes) {
        return false;
    }

    const struct ggml_tensor * node = cgraph->nodes[node_n];
    if (ggml_cpu_node_is_single_worker(node)) {
        return true;
    }
    if (!ggml_cpu_node_can_run_serial(node)) {
        return false;
    }

    const int previous_n = ggml_cpu_find_computed_node(cgraph, node_n - 1, -1);
    const int next_n = ggml_cpu_find_computed_node(cgraph, node_n + 1, 1);
    return (previous_n >= 0 &&
            (ggml_cpu_node_is_single_worker(cgraph->nodes[previous_n]) ||
             ggml_cpu_node_can_run_serial(cgraph->nodes[previous_n]))) ||
           (next_n >= 0 &&
            (ggml_cpu_node_is_single_worker(cgraph->nodes[next_n]) ||
             ggml_cpu_node_can_run_serial(cgraph->nodes[next_n])));
}

static bool ggml_cpu_can_skip_serial_graph_barrier(
        const struct ggml_cgraph * cgraph,
        int node_n,
        int n_fused,
        const struct ggml_tensor * node) {
    if (n_fused > 0 || !ggml_cpu_node_is_serial_in_graph(cgraph, node_n) ||
            (!ggml_cpu_node_is_single_worker(node) && !ggml_cpu_node_can_run_serial(node))) {
        return false;
    }

    for (int next_n = node_n + 1; next_n < cgraph->n_nodes; ++next_n) {
        const struct ggml_tensor * next = cgraph->nodes[next_n];
        if (ggml_op_is_empty(next->op) ||
                (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        return ggml_cpu_node_is_serial_in_graph(cgraph, next_n);
    }

    // No further computed group exists. The final graph barrier is sufficient.
    return true;
}

static bool ggml_cpu_node_profile_tensors_enabled(void) {
    const char * value = getenv("GGML_CPU_NODE_PROFILE_TENSORS");
    return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

static void ggml_cpu_node_profile_dump_tensor(const struct ggml_tensor * node,
                                               uint64_t wall_us) {
    if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
        return;
    }

    const struct ggml_tensor * weights = node->src[0];
    const struct ggml_tensor * activations = node->src[1];
    if (weights == NULL || activations == NULL) {
        return;
    }

    bool indexed = false;
#if defined(GGML_INDEXED_EXEC)
    if (node->op == GGML_OP_MUL_MAT &&
            (weights->type == GGML_TYPE_PTQ1_0 || weights->type == GGML_TYPE_PQ2_0 ||
             weights->type == GGML_TYPE_Q2_0) &&
            activations->type == GGML_TYPE_F32 &&
            weights->ne[2] == 1 && weights->ne[3] == 1 &&
            activations->ne[2] == 1 && activations->ne[3] == 1 &&
            activations->ne[1] > 0 && activations->ne[0] == weights->ne[0]) {
        indexed = ggml_ternary4_tensor_supported(weights->name, weights->ne[0], weights->ne[1]);
    }
#endif

    fprintf(stderr,
            "[ggml-node-tensor-profile] op=%s weight=%s weight_type=%d weight_ne=%lldx%lldx%lldx%lld activation_type=%d activation_ne=%lldx%lldx%lldx%lld indexed=%d critical_wall_us=%" PRIu64 "\n",
            ggml_op_name(node->op), weights->name, weights->type,
            (long long) weights->ne[0], (long long) weights->ne[1],
            (long long) weights->ne[2], (long long) weights->ne[3],
            activations->type, (long long) activations->ne[0],
            (long long) activations->ne[1], (long long) activations->ne[2],
            (long long) activations->ne[3], indexed, wall_us);
}

static void ggml_cpu_node_profile_dump(void) {
    const uint64_t skipped_barriers = atomic_load_explicit(
            &ggml_cpu_serial_barriers_skipped, memory_order_relaxed);
    if (skipped_barriers != 0) {
        fprintf(stderr, "[ggml-serial-barrier-profile] skipped=%" PRIu64 "\n", skipped_barriers);
    }

    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        const int count = atomic_load_explicit(&ggml_cpu_node_profile_count[op], memory_order_relaxed);
        const int wall_us = atomic_load_explicit(&ggml_cpu_node_profile_wall_us[op], memory_order_relaxed);
        const uint64_t dispatch_worker_us = atomic_load_explicit(&ggml_cpu_node_dispatch_worker_us[op], memory_order_relaxed);
        const uint64_t barrier_worker_us = atomic_load_explicit(&ggml_cpu_node_barrier_worker_us[op], memory_order_relaxed);
        if (count > 0) {
            fprintf(stderr, "[ggml-node-profile] op=%s nodes=%d critical_wall_ms=%.3f\n",
                    ggml_op_name((enum ggml_op) op), count, (double) wall_us / 1000.0);
            if (ggml_cpu_node_wait_profile_enabled()) {
                fprintf(stderr,
                        "[ggml-node-wait-profile] op=%s nodes=%d worker_dispatch_ms=%.3f worker_graph_barrier_wait_ms=%.3f\n",
                        ggml_op_name((enum ggml_op) op), count,
                        (double) dispatch_worker_us / 1000.0,
                        (double) barrier_worker_us / 1000.0);
            }
        }
    }
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

    const bool serial_graph_ops_enabled = ggml_cpu_serial_graph_ops_enabled();
    const bool node_wait_profile_enabled = ggml_cpu_node_wait_profile_enabled();
    const bool node_profile_enabled = state->ith == 0 &&
        (ggml_cpu_node_profile_enabled() || node_wait_profile_enabled);
    const bool node_profile_tensors_enabled = node_profile_enabled && ggml_cpu_node_profile_tensors_enabled();
    uint64_t node_profile_wall_us[GGML_OP_COUNT] = { 0 };
    uint32_t node_profile_count[GGML_OP_COUNT] = { 0 };
    uint64_t node_dispatch_worker_us[GGML_OP_COUNT] = { 0 };
    uint64_t node_barrier_worker_us[GGML_OP_COUNT] = { 0 };
    uint64_t serial_barriers_skipped = 0;
    uint64_t pending_node_profile_start_us = 0;
    enum ggml_op pending_node_profile_op = GGML_OP_NONE;
    struct ggml_tensor * pending_node_profile_tensor = NULL;
    bool pending_node_profile = false;

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const enum ggml_op profile_op = node->op;
        const uint64_t profile_start_us = (node_profile_enabled || node_wait_profile_enabled) ? ggml_time_us() : 0;

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const bool force_serial_node = serial_graph_ops_enabled &&
                ggml_cpu_node_can_run_serial(node) &&
                ggml_cpu_node_is_serial_in_graph(cgraph, node_n);
        int n_fused = 0;
        if (force_serial_node) {
            if (state->ith == 0) {
                struct ggml_compute_params serial_params = params;
                serial_params.ith = 0;
                serial_params.nth = 1;
                ggml_compute_forward(&serial_params, node);
            }
        } else {
            n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
            if (n_fused > 0) {
                node_n += n_fused;
            } else {
                ggml_compute_forward(&params, node);
            }
        }
        const bool skip_serial_barrier = serial_graph_ops_enabled &&
                ggml_cpu_can_skip_serial_graph_barrier(
                    cgraph, node_n, n_fused, node);
        serial_barriers_skipped += skip_serial_barrier;

        const uint64_t profile_compute_done_us = node_wait_profile_enabled ? ggml_time_us() : 0;
        if (node_wait_profile_enabled) {
            node_dispatch_worker_us[profile_op] += profile_compute_done_us - profile_start_us;
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes && !skip_serial_barrier) {
            const uint64_t profile_barrier_start_us = node_wait_profile_enabled ? ggml_time_us() : 0;
            ggml_barrier(state->threadpool);
            if (node_wait_profile_enabled) {
                node_barrier_worker_us[profile_op] += ggml_time_us() - profile_barrier_start_us;
            }
            if (node_profile_enabled) {
                const uint64_t wall_us = ggml_time_us() - profile_start_us;
                node_profile_wall_us[profile_op] += wall_us;
                node_profile_count[profile_op]++;
                if (node_profile_tensors_enabled) {
                    ggml_cpu_node_profile_dump_tensor(node, wall_us);
                }
            }
        } else if (node_profile_enabled) {
            pending_node_profile_start_us = profile_start_us;
            pending_node_profile_op = profile_op;
            pending_node_profile_tensor = node;
            pending_node_profile = true;
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

    if (node_profile_enabled) {
        if (pending_node_profile) {
            const uint64_t wall_us = ggml_time_us() - pending_node_profile_start_us;
            node_profile_wall_us[pending_node_profile_op] += wall_us;
            node_profile_count[pending_node_profile_op]++;
            if (node_profile_tensors_enabled && pending_node_profile_tensor != NULL) {
                ggml_cpu_node_profile_dump_tensor(pending_node_profile_tensor, wall_us);
            }
        }
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            if (node_profile_count[op] != 0) {
                atomic_fetch_add_explicit(&ggml_cpu_node_profile_count[op],
                        (int) node_profile_count[op], memory_order_relaxed);
                atomic_fetch_add_explicit(&ggml_cpu_node_profile_wall_us[op],
                        (int) node_profile_wall_us[op], memory_order_relaxed);
            }
        }
    }

    if (node_wait_profile_enabled) {
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            if (node_dispatch_worker_us[op] != 0 || node_barrier_worker_us[op] != 0) {
                atomic_fetch_add_explicit(&ggml_cpu_node_dispatch_worker_us[op],
                        node_dispatch_worker_us[op], memory_order_relaxed);
                atomic_fetch_add_explicit(&ggml_cpu_node_barrier_worker_us[op],
                        node_barrier_worker_us[op], memory_order_relaxed);
            }
        }
    }

    if (state->ith == 0 && serial_barriers_skipped != 0) {
        atomic_fetch_add_explicit(&ggml_cpu_serial_barriers_skipped,
                serial_barriers_skipped, memory_order_relaxed);
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->execution_phase  = 0;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Keep the OpenMP/main thread on the highest-numbered selected CPU.
    // On this phone the highest CPU in a mixed set is X1; assigning worker 0
    // in ascending order would place the graph-driving thread on an A55.
    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    if ((ggml_cpu_node_profile_enabled() || ggml_cpu_node_wait_profile_enabled() ||
            ggml_cpu_serial_graph_ops_enabled()) &&
        !atomic_flag_test_and_set_explicit(&ggml_cpu_node_profile_atexit_registered, memory_order_relaxed)) {
        atexit(ggml_cpu_node_profile_dump);
    }

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }
    if (cplan->execution_phase != GGML_CPU_EXECUTION_PHASE_NONE) {
        ggml_threadpool_set_execution_phase(threadpool, cplan->execution_phase);
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        {
            const char * env = getenv("GGML_CPU_DISABLE_MOE_ADD_FUSION");
            ggml_cpu_disable_moe_add_fusion = (env != NULL && atoi(env) == 1);
        }

        {
            const char * env = getenv("GGML_CPU_MOE_ADD_FUSION_TRACE");
            ggml_cpu_moe_add_fusion_trace = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
