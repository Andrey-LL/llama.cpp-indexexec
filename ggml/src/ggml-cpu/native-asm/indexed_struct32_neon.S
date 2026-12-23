.text
.p2align 4
.global idxexec_arm64_struct32_tbl2_wide_dot32
.hidden idxexec_arm64_struct32_tbl2_wide_dot32
.type idxexec_arm64_struct32_tbl2_wide_dot32,%function
// x0: 64*32 selector bytes; x1: 64 quartets of 32 low then 32 high bytes;
// x2: 32 int16 outputs; x3: quartet count in [1,64]. The total signed dot
// is bounded by 64*3*128 = 24576, so the final INT16 result is exact.
idxexec_arm64_struct32_tbl2_wide_dot32:
    movi v16.8h, #0
    movi v17.8h, #0
    movi v18.8h, #0
    movi v19.8h, #0
    movi v20.16b, #0
    movi v21.16b, #0
1:
    ld1 {v0.16b,v1.16b},[x1],#32
    ld1 {v2.16b,v3.16b},[x1],#32
    ldp q4,q5,[x0],#32
    tbl v6.16b,{v0.16b,v1.16b},v4.16b
    tbl v7.16b,{v0.16b,v1.16b},v5.16b
    tbl v4.16b,{v2.16b,v3.16b},v4.16b
    tbl v5.16b,{v2.16b,v3.16b},v5.16b
    uaddw v16.8h,v16.8h,v6.8b
    uaddw2 v17.8h,v17.8h,v6.16b
    uaddw v18.8h,v18.8h,v7.8b
    uaddw2 v19.8h,v19.8h,v7.16b
    add v20.16b,v20.16b,v4.16b
    add v21.16b,v21.16b,v5.16b
    subs x3,x3,#1
    b.ne 1b
    shll v0.8h,v20.8b,#8
    shll2 v1.8h,v20.16b,#8
    shll v2.8h,v21.8b,#8
    shll2 v3.8h,v21.16b,#8
    add v16.8h,v16.8h,v0.8h
    add v17.8h,v17.8h,v1.8h
    add v18.8h,v18.8h,v2.8h
    add v19.8h,v19.8h,v3.8h
    stp q16,q17,[x2]
    stp q18,q19,[x2,#32]
    ret
.size idxexec_arm64_struct32_tbl2_wide_dot32,.-idxexec_arm64_struct32_tbl2_wide_dot32

.p2align 4
.global idxexec_arm64_struct32_tbl2_byte_dot32
.hidden idxexec_arm64_struct32_tbl2_byte_dot32
.type idxexec_arm64_struct32_tbl2_byte_dot32,%function
// x1: 64 signed-byte dots per quartet; precondition: all dots fit [-127,127].
idxexec_arm64_struct32_tbl2_byte_dot32:
    movi v16.8h,#0
    movi v17.8h,#0
    movi v18.8h,#0
    movi v19.8h,#0
2:
    ld1 {v0.16b,v1.16b},[x1],#32
    ldp q2,q3,[x0],#32
    tbl v4.16b,{v0.16b,v1.16b},v2.16b
    tbl v5.16b,{v0.16b,v1.16b},v3.16b
    saddw v16.8h,v16.8h,v4.8b
    saddw2 v17.8h,v17.8h,v4.16b
    saddw v18.8h,v18.8h,v5.8b
    saddw2 v19.8h,v19.8h,v5.16b
    subs x3,x3,#1
    b.ne 2b
    stp q16,q17,[x2]
    stp q18,q19,[x2,#32]
    ret
.size idxexec_arm64_struct32_tbl2_byte_dot32,.-idxexec_arm64_struct32_tbl2_byte_dot32
.section .note.GNU-stack,"",%progbits
