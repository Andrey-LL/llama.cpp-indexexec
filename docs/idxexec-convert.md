# GGUF conversion

`llama-idxexec-convert` creates a new single-file GGUF. It converts supported ternary matrix tensors to the native IndexExec tiled representation and copies other tensors and model metadata. The input file is not modified.

For ordinary conversion, the output path must not exist. The converter builds the complete GGUF in a private temporary directory beside the destination, checks the completed file, then publishes it atomically without replacing an existing path. If another process creates the destination first, the conversion fails and preserves that file. The destination filesystem must support hard links. For `--verify`, the converted output must already exist; the tool rebuilds a temporary file and compares it byte-for-byte with that output.

```sh
llama-idxexec-convert INPUT.gguf OUTPUT.gguf
llama-idxexec-convert --strict-native INPUT.gguf OUTPUT.gguf
llama-idxexec-convert --verify --strict-native INPUT.gguf OUTPUT.gguf
```

The converter handles one complete GGUF file. Split GGUF inputs are rejected. The `--strict-native` option rejects a tensor from a recognized ternary source family if it cannot be converted losslessly, except for tensors kept in their source type for row lookup. Other unsupported/non-ternary tensors are copied in ordinary mode.

## Supported source tensors

| Source type | Native output | Source scale | Conditions |
| --- | --- | --- | --- |
| TQ1_0 | Mask32 | FP16 per 256 weights | K is a multiple of 256 |
| TQ2_0 | Mask32 | FP16 per 256 weights | K is a multiple of 256; requires an explicit model-specific code map |
| Legacy Pair-v6, type 152 | Mask32 | FP16 per 256 weights | K is a multiple of 256; N must be a multiple of 32 |
| I2_S | Mask32_F32T | One tensor-wide FP32 | K is a multiple of 128; finite FP32 scale bits are copied without FP16 conversion |
| I2_V_4 | Mask32 | Implicit scale 1.0 stored as FP16 | K is a multiple of 256 |
| STQ1_0 | Struct32 | FP16 per 256 weights | K is a multiple of 256; each quartet must match Struct32's one-zero/three-signed-values contract |
| Q2_0 | Mask32_S64 | FP16 per 64 weights | K is a multiple of 64; code 3 is accepted only in a zero-scale block |
| PQ2_0 | Mask32_S128 | FP16 per 128 weights | K is a multiple of 128; code 3 is accepted only in a zero-scale block |
| PTQ1_0 | Mask32_S128 | FP16 per 128 weights | K is a multiple of 128 |

S16 and S32 layouts exist in GGML but are not emitted by the current source decoders. Unsupported tensor types are not converted by this tool.

For TQ2_0, pass a four-character map after the input and output paths. Each character maps one packed code and must be `n` (-1), `0` (zero), or `p` (+1). The map must contain all three values. For example:

```sh
llama-idxexec-convert --strict-native INPUT.gguf OUTPUT.gguf --tq2-code-map n0p0
llama-idxexec-convert --verify --strict-native INPUT.gguf OUTPUT.gguf --tq2-code-map n0p0
```

The converter does not infer a TQ2_0 map from a histogram or GGUF type ID. Use the model's declared code contract.

## Memory and temporary storage

The converter is not streaming per tensor yet. While converting one matrix it holds that source tensor and the encoded code and scale planes in memory; peak memory can approach their combined size, plus GGUF metadata and buffers. Copying an unchanged tensor also uses a tensor-sized buffer. Large MoE models therefore need substantial RAM, as well as enough free space in the destination directory's filesystem for the temporary output. The temporary file is removed after success or a reported conversion error.

## Physical output size

For `E` experts, `T = ceil(N / 32)` output tiles, and input width `K`, Mask32/Struct32 code bytes are `E * T * (K / 4) * 32`. For a scale group of `g` weights, add `E * T * (K / g) * 64` scale bytes. For Mask32_F32T, add one 4-byte tensor scale instead. The last output tile is padded to 32 lanes; the logical GGUF shape remains unchanged.

The formats use distinct GGUF IDs for scale layout. The weight code planes remain the same for all Mask32 scale groups. No weight approximation or inference-time repacking is performed by conversion.

Known token/position embedding tensors are kept in their source formats because Runtime accesses them by row lookup. This is name-based protection for the known tensor patterns, not a general model-graph compatibility guarantee. Check all remaining tensor and operation types before using a converted model.
