# indexed-exec OperationDesc CUDA backend

The OperationDesc backend is provided by the independently built and installed
`indexed-exec` shared library. Runtime compiles only its adapter and links the
installed package; it does not compile indexed-exec sources. It currently
covers the Runtime's packed ternary bit-plane Q8 matvec and routed matvec paths.
This is a bounded Runtime integration, not a claim that every GGML operation or
quantization format uses OperationDesc.

## Build OperationDesc without pair-v6 leaves

Build and install indexed-exec first, with its CUDA operation provider enabled.
Then configure Runtime against the installed package prefix:

```sh
cmake -S /path/to/indexed-exec -B /path/to/indexed-exec-build \
  -DIDXEXEC_BUILD_CUDA_OPERATION=ON \
  -DIDXEXEC_BUILD_TESTS=ON \
  -DIDXEXEC_BUILD_BENCH=OFF \
  -DCMAKE_INSTALL_PREFIX=/path/to/idxexec-prefix
cmake --build /path/to/indexed-exec-build --parallel
cmake --install /path/to/indexed-exec-build

cmake -S . -B build-idxexec-operation \
  -DGGML_CUDA=ON \
  -DGGML_INDEXED_EXEC=ON \
  -DCMAKE_PREFIX_PATH=/path/to/idxexec-prefix \
  -DGGML_CUDA_USE_IDXEXEC_OPERATION_V2=ON \
  -DCMAKE_CUDA_ARCHITECTURES=50 \
  -DLLAMA_BUILD_TESTS=ON

cmake --build build-idxexec-operation --target test-idxexec-cuda-operation
ctest --test-dir build-idxexec-operation \
  -R '^test-idxexec-cuda-operation$' --output-on-failure
```

`GGML_CUDA_USE_IDXEXEC_OPERATION_V2` enables the OperationDesc adapter. The
CUDA provider is part of the installed indexed-exec library. Runtime calls its
fixed-layout C ABI v1 through a small C++ adapter, so rebuilding Runtime is not
needed when replacing the library with an ABI-compatible release. A Runtime
rebuild is required when its adapter or GGML integration changes.

## Runtime selection

Set `GGML_CUDA_IDXEXEC_OPERATION_V2=1` to select OperationDesc for registered
bit-plane weight views. Set `GGML_CUDA_IDXEXEC_OPERATION_V2_REQUIRE=1` while
validating a workload to abort if its dense or routed Q2 operation would fall
back instead of using OperationDesc.

Bit-plane preparation is controlled with `GGML_CUDA_IDXEXEC_BITPLANE=1`, or
separately with `GGML_CUDA_IDXEXEC_BITPLANE_DENSE` and
`GGML_CUDA_IDXEXEC_BITPLANE_MMID`. A per-operation setting takes precedence
over the shared setting.

## Current test coverage and limits

`test-idxexec-cuda-operation` checks exact integer dots and bitwise FP32 output
against an ordered reference for dense execution and routed top-k execution. It
covers scale groups 64 and 128, signed Q8 edge values, padded activation and
output strides, non-local expert IDs, and untouched output padding. It is a
GPU leaf/runtime-adapter correctness test; it does not measure model throughput
or claim end-to-end speedup.

The test also creates a synthetic Q2_0 weight tensor in a CUDA backend buffer,
uploads its host data through `ggml_backend_tensor_set`, checks that Runtime
repacked and registered the device weight view as bitplanes, and executes that
view through the OperationDesc dispatch. This exercises Runtime buffer upload
and repacking for a small synthetic tensor. It also builds one-node dense and
routed `MUL_MAT_ID` GGML graphs for the native Q2_0 CUDA path and the
OperationDesc path, then checks their outputs bitwise for the same input and
weight values. The routed graph uses device-resident expert IDs, two activation
channels, and a non-local expert ID. This does not exercise GGUF loading or a
complete model graph.

The Runtime still owns tensor upload, quantized-weight repacking, and dispatch
from its GGML graph. The OperationDesc adapter describes and executes the
operation through indexed-exec, while the CUDA provider owns the GPU kernel.
This integration does not yet migrate every Runtime operation, quantizer, or
routing contract to the new public API.
