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

| Source tensor type | Output type (GGUF ID) | Q8 activation contract |
| --- | --- | --- |
| TQ1_0 | Mask32_TQ12_Q8_K (163) | Q8_K; stock TQ1 floating lane-reduction schedule |
| TQ2_0 | Mask32_TQ12_Q8_K (163) | Q8_K; stock TQ2 floating lane-reduction schedule; explicit model-specific code map required |
| Q2_0 | Mask32_S64 (155) | Q8_0 |
| PQ2_0 | Mask32_S128 (156) | Q8_K when K is divisible by 256; otherwise Q8_0 |
| PTQ1_0 | Mask32_S128_Q8_0 (160) | Q8_0 |
| Legacy Pair-v6 (type 152) | Mask32_Q8_0 (162) | Q8_0; K multiple of 256 and complete 32-output tiles |
| I2_S | Mask32_F32T (157) | Token-wide symmetric Q8; exact FP32 tensor scale is retained |
| I2_V_4 | Mask32_TOKEN_Q8 (161) | Token-wide symmetric Q8; source weight scale is implicit 1.0 |
| STQ1_0 | Struct32 (153) | Q8_K |

All rows also require K to satisfy the source format's scale-group and block constraints. The Q8 activation type is part of the execution contract, separate from the packed weight layout. Types 160–163 preserve that contract while retaining the same physical code/scale payload as the corresponding Mask32 scale layout. The optional L1-Q8 and lower-bit activation modes are not stock-parity comparisons.

The TQ2 map contains four symbols, one per packed two-bit code: `n` means -1,
`0` means zero, and `p` means +1. It must include all three values. For example,
`n0p0` means code 0 -> -1, code 1 -> 0, code 2 -> +1, and code 3 -> 0. The
converter does not infer a code map from a histogram.

Mask32 and Struct32 use 32-output tiles. The final output tile may be partial;
its physical payload is padded to 32 lanes. Their physical byte size is
`experts * ceil(N / 32) * (K / 256) * 2112`. GGUF readers must use the logical
tensor shape for operations and this physical size for storage.

I2_S uses Mask32_F32T: its original tensor-wide FP32 weight scale is stored
as FP32 and is never converted through FP16. Token and position embedding
tensors remain in their source type because they use row-lookup operations.
Split GGUF inputs are not supported by this single-file converter.
