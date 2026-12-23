.text
.p2align 4
.global idxexec_arm64_mask32_q8k_fma
#if defined(__ELF__)
.hidden idxexec_arm64_mask32_q8k_fma
#endif
.type idxexec_arm64_mask32_q8k_fma, %function
// x0 = Mask32 codes for one tile, starting at an 8-output lane group
// x1 = radix-32 LUT bytes [64 quartets][low[16], high[16]]
// s0 = Q8_K activation scale for this 256-element block
// x2 = FP16 weight scales for the same 8 output lanes
// x3 = FP32 output accumulators for the same 8 output lanes
// Each quartet uses TBL1 only. Integer dots are exact for the full Q8 range.
idxexec_arm64_mask32_q8k_fma:
    movi    v16.8h, #0
    movi    v17.8h, #0
    movi    v30.16b, #0xf
    fmov    s31, s0
    mov     x4, #64
.Lmask32_neon_quartet:
    ld1     {v0.8b}, [x0]
    add     x0, x0, #32
    ld1     {v18.16b, v19.16b}, [x1], #32
    and     v20.8b, v0.8b, v30.8b
    ushr    v21.8b, v0.8b, #4

    tbl     v22.8b, {v18.16b}, v20.8b
    tbl     v23.8b, {v18.16b}, v21.8b
    sub     v22.8b, v22.8b, v23.8b
    saddw   v16.8h, v16.8h, v22.8b
    tbl     v22.8b, {v19.16b}, v20.8b
    tbl     v23.8b, {v19.16b}, v21.8b
    sub     v22.8b, v22.8b, v23.8b
    saddw   v17.8h, v17.8h, v22.8b
    subs    x4, x4, #1
    b.ne    .Lmask32_neon_quartet

    sshll   v26.4s, v16.4h, #0
    sshll2  v27.4s, v16.8h, #0
    sshll   v28.4s, v17.4h, #0
    sshll2  v29.4s, v17.8h, #0
    shl     v28.4s, v28.4s, #5
    shl     v29.4s, v29.4s, #5
    add     v16.4s, v26.4s, v28.4s
    add     v17.4s, v27.4s, v29.4s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    dup     v31.4s, v31.s[0]
    fmul    v16.4s, v16.4s, v31.4s
    fmul    v17.4s, v17.4s, v31.4s
    ld1     {v18.8h}, [x2]
    fcvtl   v19.4s, v18.4h
    fcvtl2  v20.4s, v18.8h
    ld1     {v21.4s, v22.4s}, [x3]
    fmla    v21.4s, v16.4s, v19.4s
    fmla    v22.4s, v17.4s, v20.4s
    st1     {v21.4s, v22.4s}, [x3]
    ret
.size idxexec_arm64_mask32_q8k_fma, .-idxexec_arm64_mask32_q8k_fma

// Exact adaptive-byte Mask32 consumer. The builder is selected only when
// every activation quartet has L1 norm <= 255, so the complete 256-value
// dot fits in signed 16-bit accumulation. Each unsigned LUT entry is a
// subset sum shifted by the quartet's negative baseline; subtracting the
// positive/negative lookups cancels that baseline.
.p2align 4
.global idxexec_arm64_mask32_byte_q8k_fma
#if defined(__ELF__)
.hidden idxexec_arm64_mask32_byte_q8k_fma
#endif
.type idxexec_arm64_mask32_byte_q8k_fma, %function
// x0 = Mask32 codes for one tile, starting at an 8-output lane group
// x1 = compact LUTs, one 16-byte table in each 32-byte quartet slot
// s0 = Q8_K activation scale for this 256-element block
// x2 = FP16 weight scales for the same 8 output lanes
// x3 = FP32 output accumulators for the same 8 output lanes
idxexec_arm64_mask32_byte_q8k_fma:
    movi    v16.8h, #0
    movi    v30.16b, #0xf
    fmov    s31, s0
    mov     x4, #64
.Lmask32_byte_quartet:
    ld1     {v0.8b}, [x0]
    add     x0, x0, #32
    ld1     {v18.16b}, [x1]
    add     x1, x1, #32
    and     v20.8b, v0.8b, v30.8b
    ushr    v21.8b, v0.8b, #4
    tbl     v22.8b, {v18.16b}, v20.8b
    tbl     v23.8b, {v18.16b}, v21.8b
    usubl   v24.8h, v22.8b, v23.8b
    add     v16.8h, v16.8h, v24.8h
    subs    x4, x4, #1
    b.ne    .Lmask32_byte_quartet

    sshll   v26.4s, v16.4h, #0
    sshll2  v27.4s, v16.8h, #0
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    dup     v31.4s, v31.s[0]
    fmul    v26.4s, v26.4s, v31.4s
    fmul    v27.4s, v27.4s, v31.4s
    ld1     {v18.8h}, [x2]
    fcvtl   v19.4s, v18.4h
    fcvtl2  v20.4s, v18.8h
    ld1     {v21.4s, v22.4s}, [x3]
    fmla    v21.4s, v26.4s, v19.4s
    fmla    v22.4s, v27.4s, v20.4s
    st1     {v21.4s, v22.4s}, [x3]
    ret
.size idxexec_arm64_mask32_byte_q8k_fma, .-idxexec_arm64_mask32_byte_q8k_fma

// Return 1 iff every quartet has sum(abs(q[0..3])) <= 255. ABS leaves the
// magnitude of -128 as unsigned byte 0x80; UADALP preserves that value.
.p2align 4
.global idxexec_arm64_mask32_classify_q8k_l1
#if defined(__ELF__)
.hidden idxexec_arm64_mask32_classify_q8k_l1
#endif
.type idxexec_arm64_mask32_classify_q8k_l1, %function
// x0 = signed Q8_K activation bytes; x1 = quartet count (multiple of 4)
idxexec_arm64_mask32_classify_q8k_l1:
    cbz     x1, .Lmask32_classify_safe
    movi    v2.4s, #255
.Lmask32_classify_loop:
    ld1     {v0.16b}, [x0], #16
    abs     v0.16b, v0.16b
    uaddlp  v1.8h, v0.16b
    uaddlp  v1.4s, v1.8h
    cmhi    v3.4s, v1.4s, v2.4s
    umaxv   s3, v3.4s
    fmov    w3, s3
    cbnz    w3, .Lmask32_classify_unsafe
    subs    x1, x1, #4
    b.ne    .Lmask32_classify_loop
.Lmask32_classify_safe:
    mov     w0, #1
    ret
.Lmask32_classify_unsafe:
    mov     w0, #0
    ret
.size idxexec_arm64_mask32_classify_q8k_l1, .-idxexec_arm64_mask32_classify_q8k_l1

// Build 16 exact subset values per quartet. w3 selects the representation:
// 0 = signed radix-32 low/high planes; 1 = exact unsigned byte LUT when the
// caller has proved the quartet L1 bound. The same 32-byte slot is retained.
.p2align 4
.global idxexec_arm64_mask32_build_q8k_row
#if defined(__ELF__)
.hidden idxexec_arm64_mask32_build_q8k_row
#endif
.type idxexec_arm64_mask32_build_q8k_row, %function
// x0 = signed activation bytes; x1 = output table area; x2 = quartet count
// w3 = byte-safe mode
idxexec_arm64_mask32_build_q8k_row:
    cbz     x2, .Lmask32_builder_done
    mov     w5, w3
    adrp    x9, .Lmask32_subset_masks
    add     x9, x9, :lo12:.Lmask32_subset_masks
    ld1     {v16.8h, v17.8h, v18.8h}, [x9]
    movi    v24.8h, #0
.Lmask32_builder_loop:
    ldr     s0, [x0]
    sshll   v1.8h, v0.8b, #0
    dup     v2.8h, v1.h[0]
    dup     v3.8h, v1.h[1]
    dup     v4.8h, v1.h[2]
    dup     v5.8h, v1.h[3]
    and     v2.16b, v2.16b, v16.16b
    and     v3.16b, v3.16b, v17.16b
    and     v4.16b, v4.16b, v18.16b
    add     v19.8h, v2.8h, v3.8h
    add     v19.8h, v19.8h, v4.8h
    add     v20.8h, v19.8h, v5.8h
    cbnz    w5, .Lmask32_builder_byte

    movi    v31.8h, #16
    add     v21.8h, v19.8h, v31.8h
    sshr    v22.8h, v21.8h, #5
    shl     v23.8h, v22.8h, #5
    sub     v23.8h, v19.8h, v23.8h
    add     v25.8h, v20.8h, v31.8h
    sshr    v26.8h, v25.8h, #5
    shl     v27.8h, v26.8h, #5
    sub     v27.8h, v20.8h, v27.8h
    xtn     v28.8b, v23.8h
    xtn     v29.8b, v27.8h
    xtn     v30.8b, v22.8h
    xtn     v31.8b, v26.8h
    stp     d28, d29, [x1]
    add     x4, x1, #16
    stp     d30, d31, [x4]
    b       .Lmask32_builder_next

.Lmask32_builder_byte:
    dup     v21.8h, v1.h[0]
    dup     v22.8h, v1.h[1]
    dup     v23.8h, v1.h[2]
    dup     v25.8h, v1.h[3]
    smin    v21.8h, v21.8h, v24.8h
    smin    v22.8h, v22.8h, v24.8h
    smin    v23.8h, v23.8h, v24.8h
    smin    v25.8h, v25.8h, v24.8h
    add     v21.8h, v21.8h, v22.8h
    add     v21.8h, v21.8h, v23.8h
    add     v21.8h, v21.8h, v25.8h
    sub     v19.8h, v19.8h, v21.8h
    sub     v20.8h, v20.8h, v21.8h
    xtn     v28.8b, v19.8h
    xtn     v29.8b, v20.8h
    stp     d28, d29, [x1]

.Lmask32_builder_next:
    add     x0, x0, #4
    add     x1, x1, #32
    subs    x2, x2, #1
    b.ne    .Lmask32_builder_loop
.Lmask32_builder_done:
    ret
.size idxexec_arm64_mask32_build_q8k_row, .-idxexec_arm64_mask32_build_q8k_row

.section .rodata
.p2align 4
.Lmask32_subset_masks:
    .hword 0, 0xffff, 0, 0xffff, 0, 0xffff, 0, 0xffff
    .hword 0, 0, 0xffff, 0xffff, 0, 0, 0xffff, 0xffff
    .hword 0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff
.section .note.GNU-stack,"",%progbits
