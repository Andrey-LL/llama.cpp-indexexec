# Exact AVX2 paths for direct TQ4 attention

The x86 AVX2 paths accelerate two existing operations in the direct TQ4
attention path. They do not change the model, weight quantization method,
TQ4 codebook, cache format, scale storage, or output contract.

## Operations and reference results

The K/V encoder first applies the existing sign rotation and Hadamard transform
to a 128-element FP32 vector. It computes the same FP16 norm and classifies
each transformed FP32 value against the same 15 FP32 codebook boundaries
multiplied by that norm. The AVX2 path uses an ordered four-level decision tree
and packs the resulting 4-bit codes in the existing byte layout. Strict `>`
comparisons preserve the scalar behavior at exact boundaries.

The Query path receives the already rotated 128 FP32 values and the existing
positive quantization scale. It computes
`clip(lround(value / scale), -127, 127)`, where `lround` rounds halfway values
away from zero, then writes the existing even/odd INT8 layout. The AVX2 path
reproduces that rounding rule before packing. The attention scale and later QK
and PV operations are unchanged.

Both paths were compared against the scalar reference byte for byte, including
the stored FP16 K/V norm, Query INT8 values, and Query FP32 scale.

## Dispatch

On x86-64 GCC/Clang builds, AVX2 is selected automatically when the running CPU
supports it. Other architectures and unsupported x86 builds keep the scalar
path. Set either environment variable to `0` to force the corresponding scalar
path for A/B checks:

```text
LLAMA_TQ4_CACHE_AVX2_BUCKETIZER=0
LLAMA_TQ4_DIRECT_QPREP_AVX2=0
```

Setting a variable to `1` requests AVX2 and still falls back when the CPU or
compiler build does not provide it. Both settings are read once at first use,
so set them before starting the process.

## Verification

The standalone Runtime test is registered as `test-tq4-avx2.cpp`. With Runtime
tests enabled, build and run it using:

```bash
cmake -S . -B build -DLLAMA_BUILD_TESTS=ON
cmake --build build --target test-tq4-avx2
ctest --test-dir build -R tq4-avx2 --output-on-failure
```

The test checks the bucketizer against the scalar implementation on random
thresholds, exact boundaries and adjacent FP32 values, NaN and infinities; it
also compares complete K/V records and Query quantization/layout. Its optional
`--bench` mode reports these operations separately from full-model inference.

On the local Intel Core i7-6700HQ, compiled with `-O3 -march=skylake` and pinned
to CPUs 4-7, one test run measured average per-call times of 468.1 ns scalar vs
111.7 ns AVX2 for bucketization, 996.6 ns vs 635.2 ns for complete TQ4 vector
encoding, and 671.9 ns vs 69.2 ns for Query quantization and layout. Correctness
passed in the same run. These are leaf measurements. A paired full-model
prefill comparison was not completed: the attempted cold mmap audit drove host
swap close to capacity, so its partial run is excluded and no model-level speed
claim is made.
