#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef cl_intel_subgroups
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#else
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef cl_intel_required_subgroup_size
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define INTEL_GPU 1
#define REQD_SUBGROUP_SIZE_16 __attribute__((intel_reqd_sub_group_size(16)))
#define REQD_SUBGROUP_SIZE_32 __attribute__((intel_reqd_sub_group_size(32)))
#elif defined(cl_qcom_reqd_sub_group_size)
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#define ADRENO_GPU 1
#define REQD_SUBGROUP_SIZE_64  __attribute__((qcom_reqd_sub_group_size("half")))
#define REQD_SUBGROUP_SIZE_128 __attribute__((qcom_reqd_sub_group_size("full")))
#endif

#define QK1_0 128
#define QK1_0_BYTES (QK1_0/8)              // 16 quant bytes per block
#define QK1_0_BLK_BYTES (QK1_0_BYTES + 2)  // d + qs in original tensor = 18

#define NB_Q1_0 16 // quants handled per thread (two qs bytes)

#ifdef INTEL_GPU
#define N_R0_Q1_0 4 // number of rows each subgroup works on
#define N_SG_Q1_0 2 // number of subgroups in a work group
#define N_SIMDWIDTH 16 // subgroup size
#elif defined (ADRENO_GPU)
#define N_R0_Q1_0 4
#define N_SG_Q1_0 2
#define N_SIMDWIDTH 64
#endif

#ifdef INTEL_GPU
REQD_SUBGROUP_SIZE_16
#elif defined (ADRENO_GPU)
REQD_SUBGROUP_SIZE_64
#endif
kernel void kernel_mul_mv_q1_0_f32_flat(
    global char * src0_q,
    global half * src0_d,
    global char * src1,
    ulong         offset1,
    global char * dst,
    ulong         offsetd,
    int           ne00,
    int           ne01,
    ulong         nb01,
    ulong         nb02,
    ulong         nb03,
    int           ne12,
    ulong         nb11,
    ulong         nb12,
    ulong         nb13,
    int           ne0,
    int           ne1,
    int           r2,
    int           r3
) {
    src1 = (global char*)((global char*)src1 + offset1);
    dst  = (global char*)((global char*)dst  + offsetd);

    int nb = ne00/QK1_0;

    int r0 = get_group_id(0);
    int r1 = get_group_id(1);
    int im = get_group_id(2);

    int first_row = (r0*N_SG_Q1_0 + get_sub_group_id()) * N_R0_Q1_0;

    uint i12 = im%ne12;
    uint i13 = im/ne12;

    ulong offset_src1 = r1*nb11 + i12*nb12 + i13*nb13;
    global float * y  = (global float *) (src1 + offset_src1);

    // pointers to src0 rows (flat: q bytes + scales)
    uint offset_src0_base = first_row*nb01 + (i12/r2)*nb02 + (i13/r3)*nb03;

    global uchar * ax0, * ax1, * ax2, * ax3;
    global half  * ad0, * ad1, * ad2, * ad3;
    uint offset_src0;

    offset_src0 = (offset_src0_base + 0*nb01) / QK1_0_BLK_BYTES;
    ax0 = (global uchar *) ((global char *) src0_q + offset_src0*QK1_0_BYTES);
    ad0 = (global half  *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = (offset_src0_base + 1*nb01) / QK1_0_BLK_BYTES;
    ax1 = (global uchar *) ((global char *) src0_q + offset_src0*QK1_0_BYTES);
    ad1 = (global half  *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = (offset_src0_base + 2*nb01) / QK1_0_BLK_BYTES;
    ax2 = (global uchar *) ((global char *) src0_q + offset_src0*QK1_0_BYTES);
    ad2 = (global half  *) ((global char *) src0_d + offset_src0*sizeof(half));

    offset_src0 = (offset_src0_base + 3*nb01) / QK1_0_BLK_BYTES;
    ax3 = (global uchar *) ((global char *) src0_q + offset_src0*QK1_0_BYTES);
    ad3 = (global half  *) ((global char *) src0_d + offset_src0*sizeof(half));

    const short ix = get_sub_group_local_id()/8;
    const short il = get_sub_group_local_id()%8;

    global float * yb = y + ix*QK1_0 + il*NB_Q1_0;

    float8 yl_lo;
    float8 yl_hi;
    float4 sumf = 0.f;

    // each thread handles NB_Q1_0 = 16 quants (two qs bytes) at a time
    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        yl_lo = vload8(0, yb);
        yl_hi = vload8(0, yb + 8);
        float sumy = yl_lo.s0 + yl_lo.s1 + yl_lo.s2 + yl_lo.s3
                   + yl_lo.s4 + yl_lo.s5 + yl_lo.s6 + yl_lo.s7
                   + yl_hi.s0 + yl_hi.s1 + yl_hi.s2 + yl_hi.s3
                   + yl_hi.s4 + yl_hi.s5 + yl_hi.s6 + yl_hi.s7;

        uint b0, b1;
        float acc;

        b0 = ax0[ib*QK1_0_BYTES + il*2 + 0];
        b1 = ax0[ib*QK1_0_BYTES + il*2 + 1];
        acc  = yl_lo.s0*(float)((b0 >> 0) & 1) + yl_lo.s1*(float)((b0 >> 1) & 1)
             + yl_lo.s2*(float)((b0 >> 2) & 1) + yl_lo.s3*(float)((b0 >> 3) & 1)
             + yl_lo.s4*(float)((b0 >> 4) & 1) + yl_lo.s5*(float)((b0 >> 5) & 1)
             + yl_lo.s6*(float)((b0 >> 6) & 1) + yl_lo.s7*(float)((b0 >> 7) & 1)
             + yl_hi.s0*(float)((b1 >> 0) & 1) + yl_hi.s1*(float)((b1 >> 1) & 1)
             + yl_hi.s2*(float)((b1 >> 2) & 1) + yl_hi.s3*(float)((b1 >> 3) & 1)
             + yl_hi.s4*(float)((b1 >> 4) & 1) + yl_hi.s5*(float)((b1 >> 5) & 1)
             + yl_hi.s6*(float)((b1 >> 6) & 1) + yl_hi.s7*(float)((b1 >> 7) & 1);
        sumf.s0 += (float)ad0[ib] * (2.0f*acc - sumy);

        b0 = ax1[ib*QK1_0_BYTES + il*2 + 0];
        b1 = ax1[ib*QK1_0_BYTES + il*2 + 1];
        acc  = yl_lo.s0*(float)((b0 >> 0) & 1) + yl_lo.s1*(float)((b0 >> 1) & 1)
             + yl_lo.s2*(float)((b0 >> 2) & 1) + yl_lo.s3*(float)((b0 >> 3) & 1)
             + yl_lo.s4*(float)((b0 >> 4) & 1) + yl_lo.s5*(float)((b0 >> 5) & 1)
             + yl_lo.s6*(float)((b0 >> 6) & 1) + yl_lo.s7*(float)((b0 >> 7) & 1)
             + yl_hi.s0*(float)((b1 >> 0) & 1) + yl_hi.s1*(float)((b1 >> 1) & 1)
             + yl_hi.s2*(float)((b1 >> 2) & 1) + yl_hi.s3*(float)((b1 >> 3) & 1)
             + yl_hi.s4*(float)((b1 >> 4) & 1) + yl_hi.s5*(float)((b1 >> 5) & 1)
             + yl_hi.s6*(float)((b1 >> 6) & 1) + yl_hi.s7*(float)((b1 >> 7) & 1);
        sumf.s1 += (float)ad1[ib] * (2.0f*acc - sumy);

        b0 = ax2[ib*QK1_0_BYTES + il*2 + 0];
        b1 = ax2[ib*QK1_0_BYTES + il*2 + 1];
        acc  = yl_lo.s0*(float)((b0 >> 0) & 1) + yl_lo.s1*(float)((b0 >> 1) & 1)
             + yl_lo.s2*(float)((b0 >> 2) & 1) + yl_lo.s3*(float)((b0 >> 3) & 1)
             + yl_lo.s4*(float)((b0 >> 4) & 1) + yl_lo.s5*(float)((b0 >> 5) & 1)
             + yl_lo.s6*(float)((b0 >> 6) & 1) + yl_lo.s7*(float)((b0 >> 7) & 1)
             + yl_hi.s0*(float)((b1 >> 0) & 1) + yl_hi.s1*(float)((b1 >> 1) & 1)
             + yl_hi.s2*(float)((b1 >> 2) & 1) + yl_hi.s3*(float)((b1 >> 3) & 1)
             + yl_hi.s4*(float)((b1 >> 4) & 1) + yl_hi.s5*(float)((b1 >> 5) & 1)
             + yl_hi.s6*(float)((b1 >> 6) & 1) + yl_hi.s7*(float)((b1 >> 7) & 1);
        sumf.s2 += (float)ad2[ib] * (2.0f*acc - sumy);

        b0 = ax3[ib*QK1_0_BYTES + il*2 + 0];
        b1 = ax3[ib*QK1_0_BYTES + il*2 + 1];
        acc  = yl_lo.s0*(float)((b0 >> 0) & 1) + yl_lo.s1*(float)((b0 >> 1) & 1)
             + yl_lo.s2*(float)((b0 >> 2) & 1) + yl_lo.s3*(float)((b0 >> 3) & 1)
             + yl_lo.s4*(float)((b0 >> 4) & 1) + yl_lo.s5*(float)((b0 >> 5) & 1)
             + yl_lo.s6*(float)((b0 >> 6) & 1) + yl_lo.s7*(float)((b0 >> 7) & 1)
             + yl_hi.s0*(float)((b1 >> 0) & 1) + yl_hi.s1*(float)((b1 >> 1) & 1)
             + yl_hi.s2*(float)((b1 >> 2) & 1) + yl_hi.s3*(float)((b1 >> 3) & 1)
             + yl_hi.s4*(float)((b1 >> 4) & 1) + yl_hi.s5*(float)((b1 >> 5) & 1)
             + yl_hi.s6*(float)((b1 >> 6) & 1) + yl_hi.s7*(float)((b1 >> 7) & 1);
        sumf.s3 += (float)ad3[ib] * (2.0f*acc - sumy);

        yb += N_SIMDWIDTH*NB_Q1_0;
    }

    global float * dst_f32 = (global float *) dst + (ulong)im*ne0*ne1 + (ulong)r1*ne0;

    float4 tot = (float4)(
        sub_group_reduce_add(sumf.s0),
        sub_group_reduce_add(sumf.s1),
        sub_group_reduce_add(sumf.s2),
        sub_group_reduce_add(sumf.s3)
    );

    if (get_sub_group_local_id() == 0) {
        if (first_row + 0 < ne01) dst_f32[first_row + 0] = tot.s0;
        if (first_row + 1 < ne01) dst_f32[first_row + 1] = tot.s1;
        if (first_row + 2 < ne01) dst_f32[first_row + 2] = tot.s2;
        if (first_row + 3 < ne01) dst_f32[first_row + 3] = tot.s3;
    }
}

#ifdef INTEL_GPU
// Q8_0 activation preparation for the B1 G8 LUT path. One workgroup handles
// one 32-value block and uses the same reciprocal/rounding semantics as CPU.
kernel void kernel_quantize_q1_lut256_q8_0(
    global char * src1,
    ulong offset1,
    global char * q8,
    global half * d_q8,
    int K
) {
    const uint block = (uint) get_group_id(0);
    const uint lid = (uint) get_local_id(0);
    local float values[32];
    local float amax_values[32];
    global float * x = (global float *) ((global char *) src1 + offset1);

    const float v = x[block * 32u + lid];
    values[lid] = v;
    amax_values[lid] = fabs(v);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint stride = 16u; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            amax_values[lid] = fmax(amax_values[lid], amax_values[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float d = amax_values[0] / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    if (lid == 0u) {
        d_q8[block] = convert_half_rte(d);
    }
    const float q = clamp(round(values[lid] * id), -127.0f, 127.0f);
    q8[block * 32u + lid] = convert_char_sat_rtz(q);
}

// This is the benchmark's b1_g8_lut_build dataflow: one global work-item
// builds one entry in the 256-entry table for one packed B1 byte.
kernel void kernel_build_q1_lut256_q8_0(
    global const char * q8,
    global short * lut,
    uint groups
) {
    const uint id = (uint) get_global_id(0);
    const uint group = id >> 8;
    const uint code = id & 255u;
    if (group >= groups) {
        return;
    }

    const uint k = group * 8u;
    int sum = 0;
    for (uint j = 0; j < 8u; ++j) {
        const int v = (int) q8[k + j];
        sum += ((code >> j) & 1u) ? v : -v;
    }
    lut[id] = (short) sum;
}

// Scaled model form of the benchmark's b1_g8_gemv_lut kernel. The packed
// weight byte remains the table index; Q8_0 and Q1_0 scales are applied at
// their original 32- and 128-value block boundaries.
kernel void kernel_mul_mv_q1_0_lut256_global(
    global uchar * src0_q,
    global half  * src0_d,
    global short * lut,
    global half  * d_q8,
    global char  * dst,
    ulong offsetd,
    int K,
    int rows
) {
    const uint row = (uint) get_global_id(0);
    if (row >= (uint) rows) {
        return;
    }

    const uint blocks = (uint) K >> 7;
    float total = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        float q1_sum = 0.0f;
        for (uint q8 = 0; q8 < 4u; ++q8) {
            int q8_sum = 0;
            const uint first_group = b * 16u + q8 * 4u;
            for (uint g_in_q8 = 0; g_in_q8 < 4u; ++g_in_q8) {
                const uint group = first_group + g_in_q8;
                const uchar code = src0_q[(ulong) group * rows + row];
                q8_sum += (int) lut[(ulong) group * 256u + (uint) code];
            }
            q1_sum += convert_float(d_q8[b * 4u + q8]) * (float) q8_sum;
        }
        total += convert_float(src0_d[(ulong) b * rows + row]) * q1_sum;
    }

    global float * out = (global float *) ((global char *) dst + offsetd);
    out[row] = total;
}

// Control path: the same G8-packed B1 bytes and scale boundaries as the LUT
// path, with the eight signed products evaluated directly.
kernel void kernel_mul_mv_q1_0_lut256_direct(
    global uchar * src0_q,
    global half  * src0_d,
    global char  * q8,
    global half  * d_q8,
    global char  * dst,
    ulong offsetd,
    int K,
    int rows
) {
    const uint row = (uint) get_global_id(0);
    if (row >= (uint) rows) {
        return;
    }

    const uint blocks = (uint) K >> 7;
    float total = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        float q1_sum = 0.0f;
        for (uint q8_block = 0; q8_block < 4u; ++q8_block) {
            int q8_sum = 0;
            const uint first_group = b * 16u + q8_block * 4u;
            for (uint g_in_q8 = 0; g_in_q8 < 4u; ++g_in_q8) {
                const uint group = first_group + g_in_q8;
                const uchar code = src0_q[(ulong) group * rows + row];
                const uint k = group * 8u;
                for (uint j = 0; j < 8u; ++j) {
                    const int v = (int) q8[k + j];
                    q8_sum += ((code >> j) & 1u) ? v : -v;
                }
            }
            q1_sum += convert_float(d_q8[b * 4u + q8_block]) * (float) q8_sum;
        }
        total += convert_float(src0_d[(ulong) b * rows + row]) * q1_sum;
    }

    global float * out = (global float *) ((global char *) dst + offsetd);
    out[row] = total;
}
#endif
