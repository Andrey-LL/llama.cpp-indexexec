.intel_syntax noprefix
.text

/* Exact ternary Mask32 tile kernel.
   code byte: positive positions in low nibble, negative in high nibble.
   LUT quartet: signed low/high radix-32 digits for all 16 subset sums.
   ABI: codes, LUTs, Q8_K scales, FP16 weight scales, out[32], K/32 blocks. */
.macro MASK32_RG codeoff, lutoff
    vmovdqu ymm0, YMMWORD PTR [rdi + \codeoff]
    vpand ymm1, ymm0, ymm11
    vpsrlw ymm0, ymm0, 4
    vpand ymm0, ymm0, ymm11
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lutoff]
    vbroadcasti128 ymm3, XMMWORD PTR [rsi + \lutoff + 16]
    vpshufb ymm4, ymm2, ymm1
    vpshufb ymm5, ymm3, ymm1
    vpshufb ymm2, ymm2, ymm0
    vpshufb ymm3, ymm3, ymm0
    vpsubb ymm4, ymm4, ymm2
    vpsubb ymm5, ymm5, ymm3
    vpaddb ymm8, ymm8, ymm4
    vpaddb ymm9, ymm9, ymm5
.endm

.macro MASK32_FOUR codeoff, lutoff
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    MASK32_RG \codeoff, \lutoff
    MASK32_RG \codeoff + 32, \lutoff + 32
    MASK32_RG \codeoff + 64, \lutoff + 64
    MASK32_RG \codeoff + 96, \lutoff + 96
    vpunpcklbw ymm0, ymm8, ymm9
    vpunpckhbw ymm1, ymm8, ymm9
    vpmaddubsw ymm0, ymm10, ymm0
    vpmaddubsw ymm1, ymm10, ymm1
    vpaddw ymm6, ymm6, ymm0
    vpaddw ymm7, ymm7, ymm1
.endm

.p2align 5
.globl idxexec_x86_avx2_mask32_q8k_fma
.hidden idxexec_x86_avx2_mask32_q8k_fma
.hidden idxexec_x86_avx2_mask32_q8k_fma
.type idxexec_x86_avx2_mask32_q8k_fma, @function
idxexec_x86_avx2_mask32_q8k_fma:
    test r9, r9
    jz .Lmask32_return
    sub rsp, 128
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    vmovdqa ymm11, YMMWORD PTR [rip + .Lmask32_nibble]
    vmovdqa ymm10, YMMWORD PTR [rip + .Lmask32_radix]
.Lmask32_block:
    mov r10d, 2
.Lmask32_half:
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    mov r11d, 4
.Lmask32_loop:
    MASK32_FOUR 0, 0
    MASK32_FOUR 128, 128
    add rdi, 256
    add rsi, 256
    dec r11d
    jnz .Lmask32_loop
    vpmovsxwd ymm0, xmm6
    vextracti128 xmm1, ymm6, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm7
    vextracti128 xmm3, ymm7, 1
    vpmovsxwd ymm3, xmm3
    dec r10d
    jz .Lmask32_finish
    vmovdqu YMMWORD PTR [rsp], ymm0
    vmovdqu YMMWORD PTR [rsp + 32], ymm2
    vmovdqu YMMWORD PTR [rsp + 64], ymm1
    vmovdqu YMMWORD PTR [rsp + 96], ymm3
    jmp .Lmask32_half
.Lmask32_finish:
    vpaddd ymm0, ymm0, YMMWORD PTR [rsp]
    vpaddd ymm2, ymm2, YMMWORD PTR [rsp + 32]
    vpaddd ymm1, ymm1, YMMWORD PTR [rsp + 64]
    vpaddd ymm3, ymm3, YMMWORD PTR [rsp + 96]
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vbroadcastss ymm4, DWORD PTR [rdx]
    vmulps ymm0, ymm0, ymm4
    vmulps ymm1, ymm1, ymm4
    vmulps ymm2, ymm2, ymm4
    vmulps ymm3, ymm3, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx]
    vfmadd231ps ymm12, ymm0, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 16]
    vfmadd231ps ymm13, ymm2, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 32]
    vfmadd231ps ymm14, ymm1, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 48]
    vfmadd231ps ymm15, ymm3, ymm4
    add rdx, 4
    add rcx, 64
    sub r9, 8
    jnz .Lmask32_block
    vmovups YMMWORD PTR [r8], ymm12
    vmovups YMMWORD PTR [r8 + 32], ymm13
    vmovups YMMWORD PTR [r8 + 64], ymm14
    vmovups YMMWORD PTR [r8 + 96], ymm15
    add rsp, 128
    vzeroupper
.Lmask32_return:
    ret
.size idxexec_x86_avx2_mask32_q8k_fma, .-idxexec_x86_avx2_mask32_q8k_fma

/* Build 16 exact subset sums from four signed Q8 values. */
.macro MASK32_BUILD inputoff, outputoff
    vpbroadcastd ymm0, DWORD PTR [rdi + \inputoff]
    vpmaddubsw ymm1, ymm8, ymm0
    vpmaddubsw ymm2, ymm9, ymm0
    vphaddw ymm1, ymm1, ymm2
    vpaddw ymm1, ymm1, ymm10
    vpsraw ymm2, ymm1, 5
    vpand ymm1, ymm1, ymm11
    vpsubw ymm1, ymm1, ymm10
    vpacksswb ymm1, ymm1, ymm2
    vpermq ymm1, ymm1, 0xd8
    vmovdqu YMMWORD PTR [rsi + \outputoff], ymm1
.endm

.p2align 5
.globl idxexec_x86_avx2_mask32_build_q8k_row
.hidden idxexec_x86_avx2_mask32_build_q8k_row
.hidden idxexec_x86_avx2_mask32_build_q8k_row
.type idxexec_x86_avx2_mask32_build_q8k_row, @function
idxexec_x86_avx2_mask32_build_q8k_row:
    test rdx, rdx
    jz .Lmask32_build_return
    vmovdqa ymm8, YMMWORD PTR [rip + .Lmask32_build_a]
    vmovdqa ymm9, YMMWORD PTR [rip + .Lmask32_build_b]
    vmovdqa ymm10, YMMWORD PTR [rip + .Lmask32_build_16]
    vmovdqa ymm11, YMMWORD PTR [rip + .Lmask32_build_31]
    cmp rdx, 4
    jb .Lmask32_build_tail
.p2align 4
.Lmask32_build_loop:
    MASK32_BUILD 0, 0
    MASK32_BUILD 4, 32
    MASK32_BUILD 8, 64
    MASK32_BUILD 12, 96
    add rdi, 16
    add rsi, 128
    sub rdx, 4
    cmp rdx, 4
    jae .Lmask32_build_loop
.Lmask32_build_tail:
    test rdx, rdx
    jz .Lmask32_build_done
.Lmask32_build_one:
    MASK32_BUILD 0, 0
    add rdi, 4
    add rsi, 32
    dec rdx
    jnz .Lmask32_build_one
.Lmask32_build_done:
    vzeroupper
.Lmask32_build_return:
    ret
.size idxexec_x86_avx2_mask32_build_q8k_row, .-idxexec_x86_avx2_mask32_build_q8k_row

/* Return 1 iff every quartet has sum(abs(q[0..3])) <= 255.
   Input: rdi = signed Q8 bytes, rsi = number of quartets (multiple of 8).
   VPABSB produces 0x80 for -128; VPMADDUBSW consumes that byte as unsigned,
   so the full signed-Q8 magnitude is retained without a special case. */
.p2align 5
.globl idxexec_x86_avx2_mask32_classify_q8k_l1
.hidden idxexec_x86_avx2_mask32_classify_q8k_l1
.hidden idxexec_x86_avx2_mask32_classify_q8k_l1
.type idxexec_x86_avx2_mask32_classify_q8k_l1, @function
idxexec_x86_avx2_mask32_classify_q8k_l1:
    test rsi, rsi
    jz .Lmask32_classify_safe
    test rsi, 7
    jnz .Lmask32_classify_unsafe
    vmovdqa ymm0, YMMWORD PTR [rip + .Lmask32_classify_ones8]
    vmovdqa ymm1, YMMWORD PTR [rip + .Lmask32_classify_ones16]
    vmovdqa ymm2, YMMWORD PTR [rip + .Lmask32_classify_limit]
.Lmask32_classify_loop:
    vmovdqu ymm3, YMMWORD PTR [rdi]
    vpabsb ymm3, ymm3
    vpmaddubsw ymm3, ymm3, ymm0
    vpmaddwd ymm3, ymm3, ymm1
    vpcmpgtd ymm3, ymm3, ymm2
    vptest ymm3, ymm3
    jnz .Lmask32_classify_unsafe
    add rdi, 32
    sub rsi, 8
    jnz .Lmask32_classify_loop
.Lmask32_classify_safe:
    mov eax, 1
    vzeroupper
    ret
.Lmask32_classify_unsafe:
    xor eax, eax
    vzeroupper
    ret
.size idxexec_x86_avx2_mask32_classify_q8k_l1, .-idxexec_x86_avx2_mask32_classify_q8k_l1

/* Build an exact 16-byte subset table for each quartet. The caller must
   first prove sum(abs(q[0..3])) <= 255 for every quartet in the Q8_K block.
   Output slots retain the Mask32 32-byte stride; the upper half is unused. */
.macro MASK32_BUILD_BYTE inputoff, outputoff
    vpbroadcastd ymm0, DWORD PTR [rdi + \inputoff]
    vpmaddubsw ymm1, ymm8, ymm0
    vpmaddubsw ymm2, ymm9, ymm0
    vphaddw ymm1, ymm1, ymm2
    vpminsb xmm3, xmm0, xmm12
    vpmaddubsw xmm3, xmm13, xmm3
    vpmaddwd xmm3, xmm3, XMMWORD PTR [rip + .Lmask32_build_ones16]
    vpshufb xmm3, xmm3, XMMWORD PTR [rip + .Lmask32_build_replicate]
    vpbroadcastw ymm3, xmm3
    vpsubw ymm1, ymm1, ymm3
    vextracti128 xmm2, ymm1, 1
    vpackuswb xmm1, xmm1, xmm2
    vmovdqu XMMWORD PTR [rsi + \outputoff], xmm1
.endm

.p2align 5
.globl idxexec_x86_avx2_mask32_build_byte_q8k_row
.hidden idxexec_x86_avx2_mask32_build_byte_q8k_row
.hidden idxexec_x86_avx2_mask32_build_byte_q8k_row
.type idxexec_x86_avx2_mask32_build_byte_q8k_row, @function
idxexec_x86_avx2_mask32_build_byte_q8k_row:
    test rdx, rdx
    jz .Lmask32_byte_build_return
    vmovdqa ymm8, YMMWORD PTR [rip + .Lmask32_build_a]
    vmovdqa ymm9, YMMWORD PTR [rip + .Lmask32_build_b]
    vpxor xmm12, xmm12, xmm12
    vmovdqa xmm13, XMMWORD PTR [rip + .Lmask32_build_ones8]
    cmp rdx, 4
    jb .Lmask32_byte_build_tail
.p2align 4
.Lmask32_byte_build_loop:
    MASK32_BUILD_BYTE 0, 0
    MASK32_BUILD_BYTE 4, 32
    MASK32_BUILD_BYTE 8, 64
    MASK32_BUILD_BYTE 12, 96
    add rdi, 16
    add rsi, 128
    sub rdx, 4
    cmp rdx, 4
    jae .Lmask32_byte_build_loop
.Lmask32_byte_build_tail:
    test rdx, rdx
    jz .Lmask32_byte_build_done
.Lmask32_byte_build_one:
    MASK32_BUILD_BYTE 0, 0
    add rdi, 4
    add rsi, 32
    dec rdx
    jnz .Lmask32_byte_build_one
.Lmask32_byte_build_done:
    vzeroupper
.Lmask32_byte_build_return:
    ret
.size idxexec_x86_avx2_mask32_build_byte_q8k_row, .-idxexec_x86_avx2_mask32_build_byte_q8k_row

/* Compact exact byte tables: 16 contiguous bytes per quartet. */
.p2align 5
.globl idxexec_x86_avx2_mask32_build_compact_byte_q8k_row
.hidden idxexec_x86_avx2_mask32_build_compact_byte_q8k_row
.hidden idxexec_x86_avx2_mask32_build_compact_byte_q8k_row
.type idxexec_x86_avx2_mask32_build_compact_byte_q8k_row, @function
idxexec_x86_avx2_mask32_build_compact_byte_q8k_row:
    test rdx, rdx
    jz .Lmask32_compact_byte_return
    vmovdqa ymm8, YMMWORD PTR [rip + .Lmask32_build_a]
    vmovdqa ymm9, YMMWORD PTR [rip + .Lmask32_build_b]
    vpxor xmm12, xmm12, xmm12
    vmovdqa xmm13, XMMWORD PTR [rip + .Lmask32_build_ones8]
    cmp rdx, 4
    jb .Lmask32_compact_byte_tail
.p2align 4
.Lmask32_compact_byte_loop:
    MASK32_BUILD_BYTE 0, 0
    MASK32_BUILD_BYTE 4, 16
    MASK32_BUILD_BYTE 8, 32
    MASK32_BUILD_BYTE 12, 48
    add rdi, 16
    add rsi, 64
    sub rdx, 4
    cmp rdx, 4
    jae .Lmask32_compact_byte_loop
.Lmask32_compact_byte_tail:
    test rdx, rdx
    jz .Lmask32_compact_byte_done
.Lmask32_compact_byte_one:
    MASK32_BUILD_BYTE 0, 0
    add rdi, 4
    add rsi, 16
    dec rdx
    jnz .Lmask32_compact_byte_one
.Lmask32_compact_byte_done:
    vzeroupper
.Lmask32_compact_byte_return:
    ret
.size idxexec_x86_avx2_mask32_build_compact_byte_q8k_row, .-idxexec_x86_avx2_mask32_build_compact_byte_q8k_row

/* Exact adaptive Q8_K Mask32 consumer. flags[block] selects the byte LUT
   only when every quartet in that 256-element block has span <=255; otherwise
   the original two-plane radix-32 path is used. LUT slots always retain a
   fixed 32-byte stride so each row has one simple workspace layout. */
.macro MASK32_HYBRID_BYTE_GROUP codeoff, lutoff
    vmovdqu ymm0, YMMWORD PTR [rdi + \codeoff]
    vpand ymm1, ymm0, ymm11
    vpsrlw ymm0, ymm0, 4
    vpand ymm0, ymm0, ymm11
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lutoff]
    vpshufb ymm3, ymm2, ymm1
    vpshufb ymm2, ymm2, ymm0
    vpunpcklbw ymm0, ymm3, ymm2
    vpunpckhbw ymm1, ymm3, ymm2
    vpmaddubsw ymm0, ymm0, ymm5
    vpmaddubsw ymm1, ymm1, ymm5
    vpaddw ymm8, ymm8, ymm0
    vpaddw ymm9, ymm9, ymm1
.endm

.p2align 5
.globl idxexec_x86_avx2_mask32_hybrid_q8k_fma
.hidden idxexec_x86_avx2_mask32_hybrid_q8k_fma
.hidden idxexec_x86_avx2_mask32_hybrid_q8k_fma
.type idxexec_x86_avx2_mask32_hybrid_q8k_fma, @function
idxexec_x86_avx2_mask32_hybrid_q8k_fma:
    test r9, r9
    jz .Lmask32_hybrid_return
    mov rax, QWORD PTR [rsp + 8]
    sub rsp, 128
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    vmovdqa ymm11, YMMWORD PTR [rip + .Lmask32_nibble]
    vmovdqa ymm10, YMMWORD PTR [rip + .Lmask32_radix]
.Lmask32_hybrid_block:
    cmp BYTE PTR [rax], 0
    jne .Lmask32_hybrid_radix
    vmovdqa ymm5, YMMWORD PTR [rip + .Lmask32_byte_coefficients]
    vpxor ymm8, ymm8, ymm8
    vpxor ymm9, ymm9, ymm9
    mov r10d, 8
.Lmask32_hybrid_byte_loop:
    cmp r9, 8
    jbe .Lmask32_hybrid_byte_no_prefetch
    prefetcht0 [rdi + 1024]
    prefetcht0 [rdi + 1088]
    prefetcht0 [rdi + 1152]
    prefetcht0 [rdi + 1216]
.Lmask32_hybrid_byte_no_prefetch:
    MASK32_HYBRID_BYTE_GROUP 0, 0
    MASK32_HYBRID_BYTE_GROUP 32, 32
    MASK32_HYBRID_BYTE_GROUP 64, 64
    MASK32_HYBRID_BYTE_GROUP 96, 96
    MASK32_HYBRID_BYTE_GROUP 128, 128
    MASK32_HYBRID_BYTE_GROUP 160, 160
    MASK32_HYBRID_BYTE_GROUP 192, 192
    MASK32_HYBRID_BYTE_GROUP 224, 224
    add rdi, 256
    add rsi, 256
    dec r10d
    jnz .Lmask32_hybrid_byte_loop
    vpmovsxwd ymm0, xmm8
    vextracti128 xmm1, ymm8, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm9
    vextracti128 xmm3, ymm9, 1
    vpmovsxwd ymm3, xmm3
    jmp .Lmask32_hybrid_scale
.Lmask32_hybrid_radix:
    mov r10d, 2
.Lmask32_hybrid_half:
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    mov r11d, 4
.Lmask32_hybrid_radix_loop:
    cmp r9, 8
    jbe .Lmask32_hybrid_radix_no_prefetch
    prefetcht0 [rdi + 1024]
    prefetcht0 [rdi + 1088]
    prefetcht0 [rdi + 1152]
    prefetcht0 [rdi + 1216]
.Lmask32_hybrid_radix_no_prefetch:
    MASK32_FOUR 0, 0
    MASK32_FOUR 128, 128
    add rdi, 256
    add rsi, 256
    dec r11d
    jnz .Lmask32_hybrid_radix_loop
    vpmovsxwd ymm0, xmm6
    vextracti128 xmm1, ymm6, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm7
    vextracti128 xmm3, ymm7, 1
    vpmovsxwd ymm3, xmm3
    dec r10d
    jz .Lmask32_hybrid_radix_finish
    vmovdqu YMMWORD PTR [rsp], ymm0
    vmovdqu YMMWORD PTR [rsp + 32], ymm2
    vmovdqu YMMWORD PTR [rsp + 64], ymm1
    vmovdqu YMMWORD PTR [rsp + 96], ymm3
    jmp .Lmask32_hybrid_half
.Lmask32_hybrid_radix_finish:
    vpaddd ymm0, ymm0, YMMWORD PTR [rsp]
    vpaddd ymm2, ymm2, YMMWORD PTR [rsp + 32]
    vpaddd ymm1, ymm1, YMMWORD PTR [rsp + 64]
    vpaddd ymm3, ymm3, YMMWORD PTR [rsp + 96]
.Lmask32_hybrid_scale:
    vcvtdq2ps ymm0, ymm0
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vbroadcastss ymm4, DWORD PTR [rdx]
    vmulps ymm0, ymm0, ymm4
    vmulps ymm1, ymm1, ymm4
    vmulps ymm2, ymm2, ymm4
    vmulps ymm3, ymm3, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx]
    vfmadd231ps ymm12, ymm0, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 16]
    vfmadd231ps ymm13, ymm2, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 32]
    vfmadd231ps ymm14, ymm1, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 48]
    vfmadd231ps ymm15, ymm3, ymm4
    add rdx, 4
    add rcx, 64
    inc rax
    sub r9, 8
    jnz .Lmask32_hybrid_block
    vmovups YMMWORD PTR [r8], ymm12
    vmovups YMMWORD PTR [r8 + 32], ymm13
    vmovups YMMWORD PTR [r8 + 64], ymm14
    vmovups YMMWORD PTR [r8 + 96], ymm15
    add rsp, 128
    vzeroupper
.Lmask32_hybrid_return:
    ret
.size idxexec_x86_avx2_mask32_hybrid_q8k_fma, .-idxexec_x86_avx2_mask32_hybrid_q8k_fma

/* A Mask32 Q8_K block is split into eight 32-code segments. flags[segment]
   chooses exact radix32 (0), unsigned-byte accumulation (1), or paired
   signed-byte accumulation (2). The LUT stream is compact: 256 bytes for a
   wide segment and 128 bytes for either byte mode. */
.macro MASK32_SEG_BYTE_GROUP codeoff, lutoff
    vmovdqu ymm0, YMMWORD PTR [rdi + \codeoff]
    vpand ymm1, ymm0, ymm11
    vpsrlw ymm0, ymm0, 4
    vpand ymm0, ymm0, ymm11
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lutoff]
    vpshufb ymm3, ymm2, ymm1
    vpshufb ymm2, ymm2, ymm0
    vpunpcklbw ymm0, ymm3, ymm2
    vpunpckhbw ymm1, ymm3, ymm2
    vpmaddubsw ymm0, ymm0, ymm5
    vpmaddubsw ymm1, ymm1, ymm5
    vpaddw ymm6, ymm6, ymm0
    vpaddw ymm7, ymm7, ymm1
.endm

.macro MASK32_SEG_SMALL codeoff, lutoff
    vmovdqu ymm0, YMMWORD PTR [rdi + \codeoff]
    vpand ymm1, ymm0, ymm11
    vpsrlw ymm0, ymm0, 4
    vpand ymm0, ymm0, ymm11
    vbroadcasti128 ymm2, XMMWORD PTR [rsi + \lutoff]
    vpshufb ymm3, ymm2, ymm1
    vpshufb ymm2, ymm2, ymm0
    vpsubb ymm3, ymm3, ymm2
    vpaddb ymm8, ymm8, ymm3
.endm

.macro MASK32_SEG_SMALL2 codeoff, lutoff
    vpxor ymm8, ymm8, ymm8
    MASK32_SEG_SMALL \codeoff, \lutoff
    MASK32_SEG_SMALL \codeoff + 32, \lutoff + 16
    vpxor ymm2, ymm2, ymm2
    vpunpcklbw ymm0, ymm8, ymm2
    vpunpckhbw ymm1, ymm8, ymm2
    vpmaddubsw ymm0, ymm5, ymm0
    vpmaddubsw ymm1, ymm5, ymm1
    vpaddw ymm6, ymm6, ymm0
    vpaddw ymm7, ymm7, ymm1
.endm

.p2align 5
.globl idxexec_x86_avx2_mask32_segmented_q8k_fma
.hidden idxexec_x86_avx2_mask32_segmented_q8k_fma
.hidden idxexec_x86_avx2_mask32_segmented_q8k_fma
.type idxexec_x86_avx2_mask32_segmented_q8k_fma, @function
idxexec_x86_avx2_mask32_segmented_q8k_fma:
    test r9, r9
    jz .Lmask32_segmented_return
    mov rax, QWORD PTR [rsp + 8]
    sub rsp, 128
    vpxor ymm0, ymm0, ymm0
    vmovups YMMWORD PTR [rsp], ymm0
    vmovups YMMWORD PTR [rsp + 32], ymm0
    vmovups YMMWORD PTR [rsp + 64], ymm0
    vmovups YMMWORD PTR [rsp + 96], ymm0
    vmovdqa ymm11, YMMWORD PTR [rip + .Lmask32_nibble]
    vmovdqa ymm10, YMMWORD PTR [rip + .Lmask32_radix]
.Lmask32_segmented_block:
    vpxor ymm12, ymm12, ymm12
    vpxor ymm13, ymm13, ymm13
    vpxor ymm14, ymm14, ymm14
    vpxor ymm15, ymm15, ymm15
    cmp r9, 8
    jbe .Lmask32_segmented_no_prefetch
    prefetcht0 [rdi + 1024]
    prefetcht0 [rdi + 1088]
    prefetcht0 [rdi + 1152]
    prefetcht0 [rdi + 1216]
.Lmask32_segmented_no_prefetch:
    mov r10d, 8
.Lmask32_segmented_segment:
    vpxor ymm6, ymm6, ymm6
    vpxor ymm7, ymm7, ymm7
    cmp BYTE PTR [rax], 0
    je .Lmask32_segmented_wide
    cmp BYTE PTR [rax], 2
    je .Lmask32_segmented_small
    vmovdqa ymm5, YMMWORD PTR [rip + .Lmask32_byte_coefficients]
    MASK32_SEG_BYTE_GROUP 0, 0
    MASK32_SEG_BYTE_GROUP 32, 16
    MASK32_SEG_BYTE_GROUP 64, 32
    MASK32_SEG_BYTE_GROUP 96, 48
    MASK32_SEG_BYTE_GROUP 128, 64
    MASK32_SEG_BYTE_GROUP 160, 80
    MASK32_SEG_BYTE_GROUP 192, 96
    MASK32_SEG_BYTE_GROUP 224, 112
    add rsi, 128
    jmp .Lmask32_segmented_next
.Lmask32_segmented_small:
    vmovdqa ymm5, YMMWORD PTR [rip + .Lmask32_one_coefficients]
    MASK32_SEG_SMALL2 0, 0
    MASK32_SEG_SMALL2 64, 32
    MASK32_SEG_SMALL2 128, 64
    MASK32_SEG_SMALL2 192, 96
    add rsi, 128
    jmp .Lmask32_segmented_next
.Lmask32_segmented_wide:
    MASK32_FOUR 0, 0
    MASK32_FOUR 128, 128
    add rsi, 256
.Lmask32_segmented_next:
    vpmovsxwd ymm0, xmm6
    vextracti128 xmm1, ymm6, 1
    vpmovsxwd ymm1, xmm1
    vpmovsxwd ymm2, xmm7
    vextracti128 xmm3, ymm7, 1
    vpmovsxwd ymm3, xmm3
    vpaddd ymm12, ymm12, ymm0
    vpaddd ymm14, ymm14, ymm1
    vpaddd ymm13, ymm13, ymm2
    vpaddd ymm15, ymm15, ymm3
    add rdi, 256
    inc rax
    dec r10d
    jnz .Lmask32_segmented_segment

    vcvtdq2ps ymm0, ymm12
    vcvtdq2ps ymm1, ymm13
    vcvtdq2ps ymm2, ymm14
    vcvtdq2ps ymm3, ymm15
    vbroadcastss ymm4, DWORD PTR [rdx]
    vmulps ymm0, ymm0, ymm4
    vmulps ymm1, ymm1, ymm4
    vmulps ymm2, ymm2, ymm4
    vmulps ymm3, ymm3, ymm4
    vcvtph2ps ymm4, XMMWORD PTR [rcx]
    vmovups ymm5, YMMWORD PTR [rsp]
    vfmadd231ps ymm5, ymm0, ymm4
    vmovups YMMWORD PTR [rsp], ymm5
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 16]
    vmovups ymm5, YMMWORD PTR [rsp + 32]
    vfmadd231ps ymm5, ymm1, ymm4
    vmovups YMMWORD PTR [rsp + 32], ymm5
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 32]
    vmovups ymm5, YMMWORD PTR [rsp + 64]
    vfmadd231ps ymm5, ymm2, ymm4
    vmovups YMMWORD PTR [rsp + 64], ymm5
    vcvtph2ps ymm4, XMMWORD PTR [rcx + 48]
    vmovups ymm5, YMMWORD PTR [rsp + 96]
    vfmadd231ps ymm5, ymm3, ymm4
    vmovups YMMWORD PTR [rsp + 96], ymm5
    add rdx, 4
    add rcx, 64
    sub r9, 8
    jnz .Lmask32_segmented_block
    vmovups ymm0, YMMWORD PTR [rsp]
    vmovups ymm1, YMMWORD PTR [rsp + 32]
    vmovups ymm2, YMMWORD PTR [rsp + 64]
    vmovups ymm3, YMMWORD PTR [rsp + 96]
    vmovups YMMWORD PTR [r8], ymm0
    vmovups YMMWORD PTR [r8 + 32], ymm1
    vmovups YMMWORD PTR [r8 + 64], ymm2
    vmovups YMMWORD PTR [r8 + 96], ymm3
    add rsp, 128
    vzeroupper
.Lmask32_segmented_return:
    ret
.size idxexec_x86_avx2_mask32_segmented_q8k_fma, .-idxexec_x86_avx2_mask32_segmented_q8k_fma

.section .rodata
.p2align 5
.Lmask32_nibble: .fill 32, 1, 15
.Lmask32_radix: .fill 16, 2, 0x2001
.Lmask32_build_a: .long 0, 0x1, 0x100, 0x101, 0x1000000, 0x1000001, 0x1000100, 0x1000101
.Lmask32_build_b: .long 0x10000, 0x10001, 0x10100, 0x10101, 0x1010000, 0x1010001, 0x1010100, 0x1010101
.Lmask32_build_16: .fill 16, 2, 16
.Lmask32_build_31: .fill 16, 2, 31
.Lmask32_build_ones8: .fill 16, 1, 1
.Lmask32_build_ones16: .fill 8, 2, 1
.Lmask32_classify_ones8: .fill 32, 1, 1
.Lmask32_classify_ones16: .fill 16, 2, 1
.Lmask32_classify_limit: .fill 8, 4, 255
.Lmask32_build_replicate: .byte 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1
.p2align 5
.Lmask32_byte_coefficients: .fill 16, 2, 0xff01
.Lmask32_one_coefficients: .fill 16, 2, 0x0101
.section .note.GNU-stack,"",@progbits
