# llama.cpp-indexexec

[Русский](README.ru.md) · [IndexExec](https://github.com/Andrey-LL/indexexec)

A companion runtime for IndexExec, derived from the llama.cpp family including the PrismML fork. Its purpose is to run models containing IndexExec Mask32 and Struct32 ternary tensors while retaining llama.cpp's model loading, graph construction, inference and ordinary backend infrastructure.

IndexExec is the primary computational library. This runtime consumes the installed `ggml::ggml` package. It is not a new inference engine and does not claim compatibility with arbitrary stock GGML binaries or every GGUF model.

## Build (CPU)

First build and install the matching [IndexExec](https://github.com/Andrey-LL/indexexec) release using its instructions. Use the same compiler/toolchain and architecture. From this repository:

```sh
# Set this to the absolute path of the IndexExec installation.
INDEXEXEC_PREFIX=/absolute/path/to/indexexec/install
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_USE_SYSTEM_GGML=ON \
  -Dggml_DIR="$INDEXEXEC_PREFIX/lib/cmake/ggml" \
  -DCMAKE_BUILD_RPATH="$INDEXEXEC_PREFIX/lib" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel
LD_LIBRARY_PATH="$INDEXEXEC_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ctest --test-dir build --output-on-failure
```

When `LLAMA_BUILD_TESTS` is enabled, the converter test requires Python 3 and NumPy; it uses the repository's `gguf-py` package.

Do not link against a stock GGML build. Only the matching IndexExec package is intended for native ternary execution. The vendored source tree is not the recommended release build route. Check the installed library paths if the loader finds another GGML library.

## Convert a model

Conversion is offline. Keep the original file. Strict mode requires every recognized convertible-family non-embedding matrix to convert:

```sh
./build/bin/llama-idxexec-convert --strict-native input.gguf output.gguf
./build/bin/llama-idxexec-convert --verify --strict-native input.gguf output.gguf
```

For TQ2_0 input, supply the exact model-specific `--tq2-code-map` (four symbols from `n0p`) to both commands. There is no universal safe map. The converter supports selected TQ1_0, TQ2_0, Q2_0, PQ2_0, PTQ1_0, legacy Pair-v6, STQ1_0, I2_S and I2_V_4 tensors. It preserves the input scale bits and granularity: Q2_0 uses FP16 per 64 values, PQ2_0/PTQ1_0 use FP16 per 128, and I2_S uses one FP32 tensor scale. Those select Mask32 scale variants without changing ternary codes. Mask32 scale layouts for 32- and 16-value groups are implemented in GGML for a source decoder that declares those groups; no current converter input type is mapped to them yet. Strict conversion rejects unsupported convertible-family matrix tensors; it is not a guarantee of complete model compatibility. Row-lookup tensors and other formats are handled separately; check that all remaining operations are supported. Split GGUF inputs are not supported by this single-file converter. See [converter support and limits](docs/idxexec-convert.md).

This converter accepts GGUF, not arbitrary model containers. Custom `.ttf` packages are outside its scope; they may contain model-specific graphs, side tensors and tensor names that standard GGUF readers do not accept. In particular, converting only the ternary matrices would not make a TTS package runnable by this Runtime.

## Run

```sh
GGML_CPU_INDEXEXEC_ACT_PREFILL=q8 \
GGML_CPU_INDEXEXEC_ACT_DECODE=q8 \
./build/bin/llama-cli -m output.gguf -ngl 0 -t 4 -p "Hello" -n 64
```

Native ternary CPU execution is the intended release scope. CUDA acceleration of the custom formats and TurboQuant KV-cache extensions are not included in the support claim. Optional AVX2 Q8 preparation is restricted to prefill; the measured global opt-in showed no decode gain. See the [IndexExec benchmark record](https://github.com/Andrey-LL/indexexec/blob/private-seed/1.0/docs/BENCHMARKS.md) and its raw data.

## Attribution and license

Derived from [llama.cpp](https://github.com/ggml-org/llama.cpp), including [PrismML's fork](https://github.com/PrismML-Eng/llama.cpp), and uses [IndexExec](https://github.com/Andrey-LL/indexexec). Original IndexExec-specific runtime integration contributions and project documentation are licensed under Apache-2.0. Inherited llama.cpp, PrismML, GGML and third-party code remains under its respective original license. The audited GGML MIT license is preserved at [`licenses/LICENSE-GGML-MIT.txt`](licenses/LICENSE-GGML-MIT.txt). See [`NOTICE`](NOTICE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and [upstream provenance](docs/UPSTREAM.md).
