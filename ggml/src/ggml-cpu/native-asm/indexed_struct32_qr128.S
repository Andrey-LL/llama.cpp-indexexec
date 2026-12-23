.intel_syntax noprefix
.text

/*
 * Structural ternary QR128 AVX2 leaf.
 *
 * A prepared byte contains a canonical 4-bit state and bit 4 requests a
 * global sign flip. The activation table contains signed q and q+r bytes for
 * d = 128*q + r, with q rounded symmetrically to nearest. The leaf biases
 * q and q+r to unsigned bytes, evaluates 127*q + (q+r) with VPMADDUBSW,
 * then removes the exact constant bias. This keeps the full dot in INT16.
 */
.macro STRUCT32_QR128_GROUP code_offset, lut_offset
    vmovdqu ymm0, YMMWORD PTR [rdi + \code_offset]
    vpand ymm1, ymm0, YMMWORD PTR [rip + .Lqr128_index_mask]
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lut_offset]
    vpshufb ymm2, ymm2, ymm1
    vbroadcasti128 ymm3, XMMWORD PTR [rsi + \lut_offset + 16]
    vpshufb ymm3, ymm3, ymm1
    vpsllw ymm5, ymm0, 3
    vpor ymm5, ymm5, YMMWORD PTR [rip + .Lqr128_one]
    vpsignb ymm2, ymm2, ymm5
    vpsignb ymm3, ymm3, ymm5
    vpaddb ymm2, ymm2, YMMWORD PTR [rip + .Lqr128_q_bias]
    vpaddb ymm3, ymm3, YMMWORD PTR [rip + .Lqr128_r_bias]
    vpunpcklbw ymm6, ymm2, ymm3
    vpunpckhbw ymm7, ymm2, ymm3
    vpmaddubsw ymm6, ymm6, YMMWORD PTR [rip + .Lqr128_coefficients]
    vpmaddubsw ymm7, ymm7, YMMWORD PTR [rip + .Lqr128_coefficients]
    vpsubw ymm6, ymm6, YMMWORD PTR [rip + .Lqr128_bias_correction]
    vpsubw ymm7, ymm7, YMMWORD PTR [rip + .Lqr128_bias_correction]
    vpaddw ymm8, ymm8, ymm6
    vpaddw ymm9, ymm9, ymm7
.endm

/* Q8_K/256-tile specialization. Both LUT planes are biased by 128. VPSIGNB
 * applies the selector's global sign while preserving the bias modulo 256;
 * VPMADDUBSW then produces 16384+d without saturation. Sixty-four quartets
 * cancel the bias modulo INT16, while the actual structural dot fits INT16.
 */
.macro STRUCT32_QR128_GROUP_FAST code_offset, lut_offset
    vmovdqu ymm0, YMMWORD PTR [rdi + \code_offset]
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lut_offset]
    vpshufb ymm2, ymm2, ymm0
    vbroadcasti128 ymm3, XMMWORD PTR [rsi + \lut_offset + 16]
    vpshufb ymm3, ymm3, ymm0
    vpaddb ymm1, ymm0, YMMWORD PTR [rip + .Lqr128_sign_bias]
    vpsignb ymm2, ymm2, ymm1
    vpsignb ymm3, ymm3, ymm1
    /* Preserve ymm4..7, which the Q8_0 kernels use for FP32 subtotals. */
    vpunpcklbw ymm10, ymm2, ymm3
    vpunpckhbw ymm11, ymm2, ymm3
    vpmaddubsw ymm10, ymm10, YMMWORD PTR [rip + .Lqr128_coefficients]
    vpmaddubsw ymm11, ymm11, YMMWORD PTR [rip + .Lqr128_coefficients]
    vpaddw ymm8, ymm8, ymm10
    vpaddw ymm9, ymm9, ymm11
.endm

.macro STRUCT32_QR128_TO_FP32
    vpmovsxwd ymm0, xmm8
    vextracti128 xmm1, ymm8, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm9
    vextracti128 xmm3, ymm9, 1
    vpmovsxwd ymm3, xmm3
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
.endm

.macro STRUCT32_QR128_Q8_KERNEL name, q8_blocks_per_weight_scale
.p2align 5
.globl \name
.hidden \name
.type \name, @function
\name:
    test r9, r9
    jz .Lqr128_q8_return_\@
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    xor r10d, r10d
.Lqr128_q8_loop_\@:
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    STRUCT32_QR128_GROUP 0, 0
    STRUCT32_QR128_GROUP 32, 32
    STRUCT32_QR128_GROUP 64, 64
    STRUCT32_QR128_GROUP 96, 96
    STRUCT32_QR128_GROUP 128, 128
    STRUCT32_QR128_GROUP 160, 160
    STRUCT32_QR128_GROUP 192, 192
    STRUCT32_QR128_GROUP 224, 224
    add rdi, 256
    add rsi, 256
    STRUCT32_QR128_TO_FP32
    vbroadcastss ymm10, DWORD PTR [rdx]
    vfmadd231ps ymm4, ymm10, ymm0
    vfmadd231ps ymm6, ymm10, ymm1
    vfmadd231ps ymm5, ymm10, ymm2
    vfmadd231ps ymm7, ymm10, ymm3
    add rdx, 4
    inc r10
    dec r9
    test r10b, (\q8_blocks_per_weight_scale - 1)
    jnz .Lqr128_q8_next_\@
    vcvtph2ps ymm0, XMMWORD PTR [rcx]
    vcvtph2ps ymm1, XMMWORD PTR [rcx + 16]
    vcvtph2ps ymm2, XMMWORD PTR [rcx + 32]
    vcvtph2ps ymm3, XMMWORD PTR [rcx + 48]
    vfmadd231ps ymm12, ymm4, ymm0
    vfmadd231ps ymm13, ymm5, ymm1
    vfmadd231ps ymm14, ymm6, ymm2
    vfmadd231ps ymm15, ymm7, ymm3
    add rcx, 64
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
.Lqr128_q8_next_\@:
    test r9, r9
    jnz .Lqr128_q8_loop_\@
    vmovups YMMWORD PTR [r8], ymm12
    vmovups YMMWORD PTR [r8 + 32], ymm13
    vmovups YMMWORD PTR [r8 + 64], ymm14
    vmovups YMMWORD PTR [r8 + 96], ymm15
    vzeroupper
.Lqr128_q8_return_\@:
    ret
.size \name, .-\name
.endm

.macro STRUCT32_QR128_Q8K_KERNEL name
.p2align 5
.globl \name
.hidden \name
.type \name, @function
\name:
    test r9, r9
    jz .Lqr128_q8k_return_\@
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    xor r10d, r10d
.Lqr128_q8k_loop_\@:
    STRUCT32_QR128_GROUP_FAST 0, 0
    STRUCT32_QR128_GROUP_FAST 32, 32
    STRUCT32_QR128_GROUP_FAST 64, 64
    STRUCT32_QR128_GROUP_FAST 96, 96
    STRUCT32_QR128_GROUP_FAST 128, 128
    STRUCT32_QR128_GROUP_FAST 160, 160
    STRUCT32_QR128_GROUP_FAST 192, 192
    STRUCT32_QR128_GROUP_FAST 224, 224
    add rdi, 256
    add rsi, 256
    inc r10
    dec r9
    test r10b, 7
    jnz .Lqr128_q8k_next_\@
    STRUCT32_QR128_TO_FP32
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    vbroadcastss ymm10, DWORD PTR [rdx]
    vfmadd231ps ymm4, ymm10, ymm0
    vfmadd231ps ymm6, ymm10, ymm1
    vfmadd231ps ymm5, ymm10, ymm2
    vfmadd231ps ymm7, ymm10, ymm3
    vcvtph2ps ymm0, XMMWORD PTR [rcx]
    vcvtph2ps ymm1, XMMWORD PTR [rcx + 16]
    vcvtph2ps ymm2, XMMWORD PTR [rcx + 32]
    vcvtph2ps ymm3, XMMWORD PTR [rcx + 48]
    vfmadd231ps ymm12, ymm4, ymm0
    vfmadd231ps ymm13, ymm5, ymm1
    vfmadd231ps ymm14, ymm6, ymm2
    vfmadd231ps ymm15, ymm7, ymm3
    add rdx, 4
    add rcx, 64
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
.Lqr128_q8k_next_\@:
    test r9, r9
    jnz .Lqr128_q8k_loop_\@
    vmovups YMMWORD PTR [r8], ymm12
    vmovups YMMWORD PTR [r8 + 32], ymm13
    vmovups YMMWORD PTR [r8 + 64], ymm14
    vmovups YMMWORD PTR [r8 + 96], ymm15
    vzeroupper
.Lqr128_q8k_return_\@:
    ret
.size \name, .-\name
.endm

/* Structural Q6 direct-LUT leaf. Each quartet's activation table stores the
 * 16 canonical signed dot products directly as bytes. The selector's low
 * nibble indexes that table; bit 4 requests a sign flip. Q6 bounds each
 * structural dot to [-93, 93], so eight quartets accumulate safely in INT16.
 */
.macro STRUCT32_Q6_LUT16_GROUP code_offset, lut_offset
    vmovdqu ymm0, YMMWORD PTR [rdi + \code_offset]
    vpand ymm1, ymm0, YMMWORD PTR [rip + .Lq6_lut16_index_mask]
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lut_offset]
    vpshufb ymm2, ymm2, ymm1
    vpsllw ymm10, ymm0, 3
    vpor ymm10, ymm10, YMMWORD PTR [rip + .Lq6_lut16_one]
    vpsignb ymm2, ymm2, ymm10
    vpmovsxbw ymm11, xmm2
    vextracti128 xmm3, ymm2, 1
    vpmovsxbw ymm3, xmm3
    vpaddw ymm8, ymm8, ymm11
    vpaddw ymm9, ymm9, ymm3
.endm

.macro STRUCT32_Q6_LUT16_KERNEL name, q8_blocks_per_weight_scale
.p2align 5
.globl \name
.hidden \name
.type \name, @function
\name:
    test r9, r9
    jz .Lq6_lut16_return_\@
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    xor r10d, r10d
.Lq6_lut16_q8_\@:
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    STRUCT32_Q6_LUT16_GROUP 0, 0
    STRUCT32_Q6_LUT16_GROUP 32, 16
    STRUCT32_Q6_LUT16_GROUP 64, 32
    STRUCT32_Q6_LUT16_GROUP 96, 48
    STRUCT32_Q6_LUT16_GROUP 128, 64
    STRUCT32_Q6_LUT16_GROUP 160, 80
    STRUCT32_Q6_LUT16_GROUP 192, 96
    STRUCT32_Q6_LUT16_GROUP 224, 112
    add rdi, 256
    add rsi, 128

    vpmovsxwd ymm0, xmm8
    vextracti128 xmm1, ymm8, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm9
    vextracti128 xmm3, ymm9, 1
    vpmovsxwd ymm3, xmm3
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vbroadcastss ymm10, DWORD PTR [rdx]
    vfmadd231ps ymm4, ymm10, ymm0
    vfmadd231ps ymm5, ymm10, ymm1
    vfmadd231ps ymm6, ymm10, ymm2
    vfmadd231ps ymm7, ymm10, ymm3
    add rdx, 4
    inc r10
    dec r9
    test r10b, (\q8_blocks_per_weight_scale - 1)
    jnz .Lq6_lut16_next_\@

    vcvtph2ps ymm0, XMMWORD PTR [rcx]
    vcvtph2ps ymm1, XMMWORD PTR [rcx + 16]
    vcvtph2ps ymm2, XMMWORD PTR [rcx + 32]
    vcvtph2ps ymm3, XMMWORD PTR [rcx + 48]
    vfmadd231ps ymm12, ymm4, ymm0
    vfmadd231ps ymm13, ymm5, ymm1
    vfmadd231ps ymm14, ymm6, ymm2
    vfmadd231ps ymm15, ymm7, ymm3
    add rcx, 64
    vpxor ymm4, ymm4, ymm4
    vpxor ymm5, ymm5, ymm5
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
.Lq6_lut16_next_\@:
    test r9, r9
    jnz .Lq6_lut16_q8_\@
    vmovups YMMWORD PTR [r8], ymm12
    vmovups YMMWORD PTR [r8 + 32], ymm13
    vmovups YMMWORD PTR [r8 + 64], ymm14
    vmovups YMMWORD PTR [r8 + 96], ymm15
    vzeroupper
.Lq6_lut16_return_\@:
    ret
.size \name, .-\name
.endm

.section .rodata
.p2align 5
.Lqr128_index_mask: .fill 32, 1, 15
.Lqr128_one: .fill 32, 1, 1
.Lqr128_q_bias: .fill 32, 1, 4
.Lqr128_r_bias: .fill 32, 1, 128
.Lqr128_sign_bias: .fill 32, 1, 112
.Lqr128_coefficients:
.rept 16
    .byte 127, 1
.endr
.Lqr128_bias_correction:
.rept 16
    .word 636
.endr
.Lq6_lut16_index_mask: .fill 32, 1, 15
.Lq6_lut16_one: .fill 32, 1, 1

.text
STRUCT32_QR128_Q8_KERNEL idxexec_x86_avx2_struct32_qr128_scale64_fma_asm, 2
STRUCT32_QR128_Q8_KERNEL idxexec_x86_avx2_struct32_qr128_scale128_fma_asm, 4
STRUCT32_QR128_Q8_KERNEL idxexec_x86_avx2_struct32_qr128_scale256_fma_asm, 8
STRUCT32_QR128_Q8K_KERNEL idxexec_x86_avx2_struct32_qr128_q8k_scale256_fma_asm
STRUCT32_Q6_LUT16_KERNEL idxexec_x86_avx2_struct32_q6_lut16_scale64_fma_asm, 2
STRUCT32_Q6_LUT16_KERNEL idxexec_x86_avx2_struct32_q6_lut16_scale128_fma_asm, 4

.section .note.GNU-stack,"",@progbits
