#pragma once
// Exact signed-max Q8_K preparation for the IndexExec LUT builder.
// This helper produces d and qs only; bsums are not used by IndexExec.
// Return false to let the original quantizer handle any exceptional input.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cstdint>
#include <cstring>
namespace ixq8 {
__attribute__((target("avx2"))) inline bool prepare(const float *x,int8_t *q,float &d){
    // Match the reference magic-round contract only under RN. The fallback
    // is also used for nonfinite/extreme magnitudes, leaving their existing
    // semantics untouched. Integer bit tests remain valid with fast-math.
    if((_mm_getcsr()&_MM_ROUND_MASK)!=_MM_ROUND_NEAREST)return false;
    const auto abs_mask=_mm256_set1_epi32(0x7fffffff);
    auto m=_mm256_setzero_si256();
    for(int i=0;i<256;i+=8){auto v=_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x+i)),abs_mask);m=_mm256_max_epu32(m,v);}
    auto h=_mm_max_epu32(_mm256_castsi256_si128(m),_mm256_extracti128_si256(m,1));
    h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0x4e));h=_mm_max_epu32(h,_mm_shuffle_epi32(h,0xb1));
    const uint32_t bits=uint32_t(_mm_cvtsi128_si32(h));
    if(!bits){d=0.f;std::memset(q,0,256);return true;}
    // Safe normal range for both signed reciprocal and its inverse.
    if(bits<0x03800000u||bits>0x7b800000u)return false;
    const auto maxbits=_mm256_set1_epi32(int(bits));float signed_max=0;
    for(int i=0;i<256;i+=8){const auto v=_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(x+i)),abs_mask);const unsigned mask=unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v,maxbits))));if(mask){signed_max=x[i+__builtin_ctz(mask)];break;}}
    // Retain the two distinct reference divisions and one rounded multiply.
    const auto inv=_mm_div_ss(_mm_set_ss(-127.f),_mm_set_ss(signed_max));
    d=_mm_cvtss_f32(_mm_div_ss(_mm_set_ss(1.f),inv));
    const auto invv=_mm256_set1_ps(_mm_cvtss_f32(inv));
    for(int i=0;i<256;i+=32){
        const auto v0=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i),invv));
        const auto v1=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i+8),invv));
        const auto v2=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i+16),invv));
        const auto v3=_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+i+24),invv));
        const auto p0=_mm256_permute4x64_epi64(_mm256_packs_epi32(v0,v1),0xd8);
        const auto p1=_mm256_permute4x64_epi64(_mm256_packs_epi32(v2,v3),0xd8);
        const auto p=_mm256_permute4x64_epi64(_mm256_packs_epi16(p0,p1),0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q+i),p);
    }
    return true;
}
} // namespace ixq8
#endif
