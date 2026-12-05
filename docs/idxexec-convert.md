# IndexedExec standalone GGUF conversion

`llama-idxexec-convert` writes a new single-file GGUF with supported ternary
matrix tensors stored in the IndexedExec output-tiled format. The input file is
not modified. Existing non-converted tensors and model metadata are copied.

```bash
llama-idxexec-convert input.gguf output.gguf
llama-idxexec-convert input.gguf output.gguf --tq2-code-map n0p0
llama-idxexec-convert --verify input.gguf output.gguf --tq2-code-map n0p0
```

The output path must not exist for conversion. Verification rebuilds the output
from the input and checks that every output byte matches. Use the same TQ2 map
for conversion and verification.

| Source tensor type | Output type | Conditions |
| --- | --- | --- |
| TQ1_0 | IDXEXEC_MASK32 | K is a multiple of 256 |
| TQ2_0 | IDXEXEC_MASK32 | K is a multiple of 256; an explicit model-specific map is required |
| Legacy Pair-v6 (type 152) | IDXEXEC_MASK32 | K is a multiple of 256; N must contain complete 32-output tiles |
| I2_S | IDXEXEC_MASK32 | K is a multiple of 256; tensor-wide FP32 scale must round-trip exactly through FP16 |
| I2_V_4 | IDXEXEC_MASK32 | K is a multiple of 256; source scale is implicit 1.0 |
| STQ1_0 | IDXEXEC_STRUCT32 | K is a multiple of 256 |

The TQ2 map contains four symbols, one per packed two-bit code: `n` means -1,
`0` means zero, and `p` means +1. It must include all three values. For example,
`n0p0` means code 0 -> -1, code 1 -> 0, code 2 -> +1, and code 3 -> 0. The
converter does not infer a code map from a histogram.

Mask32 and Struct32 use 32-output tiles. The final output tile may be partial;
its physical payload is padded to 32 lanes. Their physical byte size is
`experts * ceil(N / 32) * (K / 256) * 2112`. GGUF readers must use the logical
tensor shape for operations and this physical size for storage.

If an I2_S scale is not exactly representable in FP16, the converter preserves
that tensor in its source type instead of changing its scale. Token and
position embedding tensors remain in their source type because they use row
lookup operations. Split GGUF inputs are not supported by this single-file
converter.
