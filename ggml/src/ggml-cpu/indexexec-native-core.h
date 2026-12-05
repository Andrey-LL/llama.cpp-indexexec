#pragma once
// Fixed-format arithmetic only. No GGML graph, heap allocation or plan objects.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define IX_X86 1
#define IX_AVX __attribute__((target("avx2,fma,f16c")))
#elif defined(__aarch64__)
#include <arm_neon.h>
#define IX_ARM 1
#endif
namespace ixnative {
enum class Format { mask, structural };
enum class Mode { q8=8, l1=9, q7=7, q6=6, q5=5, q4=4 };
constexpr size_t block_items=256, lut_block_bytes=2048, tile_lanes=32;
// In production the existing assembly is imported verbatim from the local library.
#if defined(IX_NATIVE_EXISTING_ASM) && defined(IX_X86)
extern "C" void idxexec_x86_avx2_mask32_build_q8k_row(const int8_t*,uint8_t*,size_t);
extern "C" void idxexec_x86_avx2_mask32_build_byte_q8k_row(const int8_t*,uint8_t*,size_t);
extern "C" void idxexec_x86_avx2_mask32_build_compact_byte_q8k_row(const int8_t*,uint8_t*,size_t);
extern "C" int idxexec_x86_avx2_mask32_classify_q8k_l1(const int8_t*,size_t);
extern "C" void idxexec_x86_avx2_mask32_hybrid_q8k_fma(const uint8_t*,const uint8_t*,const float*,const uint16_t*,float*,size_t,const uint8_t*);
extern "C" void idxexec_x86_avx2_struct32_qr128_q8k_scale256_fma_asm(const uint8_t*,const uint8_t*,const float*,const uint16_t*,float*,size_t);
#elif defined(IX_NATIVE_EXISTING_ASM) && defined(IX_ARM)
extern "C" void idxexec_arm64_mask32_q8k_fma(const uint8_t*,const uint8_t*,float,const uint16_t*,float*);
extern "C" void idxexec_arm64_mask32_byte_q8k_fma(const uint8_t*,const uint8_t*,float,const uint16_t*,float*);
extern "C" void idxexec_arm64_mask32_build_q8k_row(const int8_t*,uint8_t*,size_t,uint32_t);
extern "C" int idxexec_arm64_mask32_classify_q8k_l1(const int8_t*,size_t);
extern "C" void idxexec_arm64_struct32_tbl2_wide_dot32(const uint8_t*,const uint8_t*,int16_t*,size_t);
extern "C" void idxexec_arm64_struct32_tbl2_byte_dot32(const uint8_t*,const uint8_t*,int16_t*,size_t);
#endif
inline bool accelerated() {
#if defined(IX_X86)
    static const bool ok=[](){__builtin_cpu_init();return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")&&__builtin_cpu_supports("f16c");}();return ok;
#elif defined(IX_ARM)
    return true;
#else
    return false;
#endif
}
inline int abs8(int a){return a<0?-a:a;}
inline void quartet(Format f,const int8_t *a,size_t q,int x[4]) {
    // STQ1_0 groups are physical, NOT adjacent logical K values.
    if(f==Format::structural){size_t j=(q/16)*64+q%16;for(size_t i=0;i<4;i++)x[i]=a[j+i*16];}
    else for(size_t i=0;i<4;i++)x[i]=a[q*4+i];
}
inline int dot(Format f,uint8_t code,const int x[4]) {
    if(f==Format::mask){int d=0;for(int j=0;j<4;j++)d+=x[j]*(((code>>j)&1)-((code>>(j+4))&1));return d;}
    int d=0,n=0; const int z=(code&15)>>2;for(int j=0;j<4;j++)if(j!=z){int neg=n==0?0:((code>>(2-n))&1);d+=neg?-x[j]:x[j];++n;}return code&16?-d:d;
}
inline float half(uint16_t h){
    const uint32_t sign=uint32_t(h&0x8000)<<16; uint32_t e=(h>>10)&31,m=h&1023,b;
    if(!e){if(!m)b=sign;else{int ep=-14;while(!(m&1024)){m<<=1;--ep;}b=sign|(uint32_t(ep+127)<<23)|((m&1023)<<13);}}
    else b=sign|((e==31?255:e+112)<<23)|(m<<13);
    float r;std::memcpy(&r,&b,4);return r;
}
inline void requantize(int8_t *a,float &d,Mode mode){
    int bits=int(mode);if(bits<4||bits>7)return;const int step=1<<(8-bits),lim=(1<<(bits-1))-1;d*=float(step);
    for(size_t i=0;i<256;i++){int v=a[i],m=abs8(v),q=m/step,r=m%step;q+=(r>step/2||(r==step/2&&(q&1)));q=std::min(q,lim);a[i]=int8_t(v<0?-q:q);}
}
// Caller supplies the original GGML Q8_K quantizer as fallback. L1 is for
// Mask32 adjacent quartets, or Struct32 physical quartets, respectively.
inline bool l1_quantize(Format f,const float *x,int8_t *a,float &d){
    float amax=0,lmax=0;
    for(size_t i=0;i<256;i++)if(!std::isfinite(x[i]))return false;else amax=std::max(amax,std::fabs(x[i]));
    for(size_t q=0;q<64;q++){float s=0;for(size_t j=0;j<4;j++){size_t i=f==Format::mask?4*q+j:(q/16)*64+q%16+16*j;s+=std::fabs(x[i]);}lmax=std::max(lmax,s);}
    d=std::max(amax/127.0f,lmax/252.999f);
    if(!amax){std::memset(a,0,256);d=0;return true;}if(!(d>0)||!std::isfinite(d))return false;
    for(size_t i=0;i<256;i++)a[i]=int8_t(std::max(-127.0f,std::min(127.0f,std::nearbyint(x[i]/d))));
    for(size_t q=0;q<64;q++){int v[4];quartet(f,a,q,v);int s=0;for(int j:v)s+=abs8(j);if(s>255)return false;}
    return true;
}
// LUT mode 0 = original unsigned byte mask; 1 = original wide radix32/QR128;
// 2 = compact signed byte, 16 bytes/quartet, used for bounded Q6/Q5/Q4.
inline bool compact_mode(Mode m){return m==Mode::q6||m==Mode::q5||m==Mode::q4;}
inline int signed_width(Mode m){return m==Mode::q4?4:m==Mode::q5?2:1;}
#if defined(IX_ARM)
inline uint8_t build_struct_tbl2(const int8_t *a,uint8_t *lut);
#endif
// 16 canonical structural dot products / 16 ordinary subset sums in parallel.
struct Coeff { alignas(32) int16_t v[4][16]; };
constexpr Coeff make_coeff(Format f){Coeff c{};for(int s=0;s<16;s++)for(int j=0;j<4;j++){
    if(f==Format::mask)c.v[j][s]=(s>>j)&1;
    else {int z=s/4;if(j==z)c.v[j][s]=0;else{int n=j-(j>z);c.v[j][s]=n==0?1:((s>>(2-n))&1)?-1:1;}}
}return c;}
inline constexpr Coeff mask_coeff=make_coeff(Format::mask),struct_coeff=make_coeff(Format::structural);
#if defined(IX_X86)
IX_AVX inline void build_simd(Format f,const int8_t *a,uint8_t *lut,bool compact){
    const auto &c=f==Format::mask?mask_coeff:struct_coeff;__m256i cv[4];for(int j=0;j<4;j++)cv[j]=_mm256_load_si256((const __m256i*)c.v[j]);
    for(size_t q=0;q<64;q++){int x[4];quartet(f,a,q,x);__m256i v=_mm256_setzero_si256();
        for(int j=0;j<4;j++)v=_mm256_add_epi16(v,_mm256_mullo_epi16(cv[j],_mm256_set1_epi16(int16_t(x[j]))));
        auto pack=[](__m256i t) __attribute__((target("avx2"))) {return _mm_packs_epi16(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));};
        auto packu=[](__m256i t) __attribute__((target("avx2"))) {return _mm_packus_epi16(_mm256_castsi256_si128(t),_mm256_extracti128_si256(t,1));};
        if(compact){_mm_storeu_si128((__m128i*)(lut+q*16),pack(v));}
        else if(f==Format::structural){__m256i qv=_mm256_sign_epi16(_mm256_srli_epi16(_mm256_add_epi16(_mm256_abs_epi16(v),_mm256_set1_epi16(64)),7),v);__m256i r=_mm256_sub_epi16(v,_mm256_mullo_epi16(qv,_mm256_set1_epi16(127)));qv=_mm256_add_epi16(qv,_mm256_set1_epi16(128));r=_mm256_add_epi16(r,_mm256_set1_epi16(128));_mm_storeu_si128((__m128i*)(lut+q*32),packu(qv));_mm_storeu_si128((__m128i*)(lut+q*32+16),packu(r));}
        else {__m256i h=_mm256_srai_epi16(_mm256_add_epi16(v,_mm256_set1_epi16(16)),5);__m256i l=_mm256_sub_epi16(v,_mm256_slli_epi16(h,5));_mm_storeu_si128((__m128i*)(lut+q*32),pack(l));_mm_storeu_si128((__m128i*)(lut+q*32+16),pack(h));}
    }
}
#endif
#if defined(IX_ARM)
inline void build_simd(Format f,const int8_t *a,uint8_t *lut,bool compact){
    const auto &c=f==Format::mask?mask_coeff:struct_coeff;int16x8_t cv[4][2];for(int j=0;j<4;j++)for(int h=0;h<2;h++)cv[j][h]=vld1q_s16(c.v[j]+8*h);
    for(size_t q=0;q<64;q++){int x[4];quartet(f,a,q,x);int16x8_t v[2];for(int h=0;h<2;h++){v[h]=vmulq_n_s16(cv[0][h],x[0]);for(int j=1;j<4;j++)v[h]=vmlaq_n_s16(v[h],cv[j][h],x[j]);}
        if(compact){vst1q_s8((int8_t*)lut+q*16,vcombine_s8(vmovn_s16(v[0]),vmovn_s16(v[1])));continue;}
        int16x8_t lo[2],hi[2];for(int h=0;h<2;h++){if(f==Format::structural){auto m=vshrq_n_s16(vaddq_s16(vabsq_s16(v[h]),vdupq_n_s16(64)),7);hi[h]=vbslq_s16(vcltq_s16(v[h],vdupq_n_s16(0)),vnegq_s16(m),m);lo[h]=vmlsq_n_s16(v[h],hi[h],127);}else{hi[h]=vshrq_n_s16(vaddq_s16(v[h],vdupq_n_s16(16)),5);lo[h]=vsubq_s16(v[h],vshlq_n_s16(hi[h],5));}}
        auto pack=[](int16x8_t *x){return vcombine_s8(vmovn_s16(x[0]),vmovn_s16(x[1]));};if(f==Format::structural){vst1q_s8((int8_t*)lut+q*32,pack(hi));vst1q_s8((int8_t*)lut+q*32+16,pack(lo));}else{vst1q_s8((int8_t*)lut+q*32,pack(lo));vst1q_s8((int8_t*)lut+q*32+16,pack(hi));}
    }
}
#endif
inline void build_scalar(Format f,const int8_t *a,uint8_t *lut,bool compact){
    for(size_t q=0;q<64;q++){int x[4];quartet(f,a,q,x);for(int s=0;s<16;s++){int d=0;if(f==Format::mask){for(int j=0;j<4;j++)if(s&(1<<j))d+=x[j];}else d=dot(f,uint8_t(s),x);
        if(compact){lut[q*16+s]=uint8_t(int8_t(d));continue;}
        if(f==Format::mask){int h=(d+16>=0?(d+16)/32:-((-d-16+31)/32));lut[q*32+s]=uint8_t(int8_t(d-32*h));lut[q*32+16+s]=uint8_t(int8_t(h));}
        else{int h=(abs8(d)+64)/128;if(d<0)h=-h;lut[q*32+s]=uint8_t(int8_t(h+128));lut[q*32+16+s]=uint8_t(int8_t(d-127*h+128));}
    }}
}
inline uint8_t build_block(Format f,const int8_t *a,uint8_t *lut,Mode mode){
    // Only choose signed compact if the real values satisfy the bound. This
    // also makes prequantized input and diagnostic callers safe.
    bool compact=compact_mode(mode);if(compact){int bound=(1<<(int(mode)-1))-1;for(size_t i=0;i<256;i++)if(abs8(a[i])>bound){compact=false;break;}}
    if(compact){
#if defined(IX_NATIVE_EXISTING_ASM) && defined(IX_X86)
        if(f==Format::mask&&accelerated()){idxexec_x86_avx2_mask32_build_compact_byte_q8k_row(a,lut,64);return 2;}
#endif
#if defined(IX_X86) || defined(IX_ARM)
        if(accelerated()){build_simd(f,a,lut,true);return 2;}
#endif
        build_scalar(f,a,lut,true);return 2;
    }
#if defined(IX_ARM)
    if(f==Format::structural)return build_struct_tbl2(a,lut);
#endif
#if defined(IX_NATIVE_EXISTING_ASM) && defined(IX_X86)
    if(f==Format::mask&&accelerated()){bool b=idxexec_x86_avx2_mask32_classify_q8k_l1(a,64)!=0;if(b)idxexec_x86_avx2_mask32_build_byte_q8k_row(a,lut,64);else idxexec_x86_avx2_mask32_build_q8k_row(a,lut,64);return b?0:1;}
#elif defined(IX_NATIVE_EXISTING_ASM) && defined(IX_ARM)
    if(f==Format::mask){bool b=idxexec_arm64_mask32_classify_q8k_l1(a,64)!=0;idxexec_arm64_mask32_build_q8k_row(a,lut,64,b?1:0);return b?0:1;}
#endif
#if defined(IX_X86) || defined(IX_ARM)
    if(accelerated()){build_simd(f,a,lut,false);return f==Format::structural?5:1;}
#endif
    build_scalar(f,a,lut,false);return f==Format::structural?5:1;
}
#if defined(IX_X86)
IX_AVX inline __m256i compact_dot(Format f,const uint8_t *c,const uint8_t *l){
    __m256i w=_mm256_loadu_si256((const __m256i*)c), t=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)l));
    __m256i p=_mm256_shuffle_epi8(t,_mm256_and_si256(w,_mm256_set1_epi8(15)));
    if(f==Format::mask){__m256i n=_mm256_shuffle_epi8(t,_mm256_and_si256(_mm256_srli_epi16(w,4),_mm256_set1_epi8(15)));return _mm256_sub_epi8(p,n);}
    return _mm256_sign_epi8(p,_mm256_or_si256(_mm256_slli_epi16(w,3),_mm256_set1_epi8(1)));
}
template<int G> IX_AVX inline void compact_tile_x86(Format f,const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,float *out,size_t blocks,size_t lut_stride){
    __m256 r[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
    for(size_t b=0;b<blocks;b++){__m256i lo=_mm256_setzero_si256(),hi=lo;const uint8_t *w=codes+b*2048,*l=lut+b*lut_stride;
        for(size_t q=0;q<64;q+=G){__m256i t=compact_dot(f,w+q*32,l+q*16);for(int j=1;j<G;j++)t=_mm256_add_epi8(t,compact_dot(f,w+(q+j)*32,l+(q+j)*16));lo=_mm256_add_epi16(lo,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(t)));hi=_mm256_add_epi16(hi,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(t,1)));}
        __m128i v[4]={_mm256_castsi256_si128(lo),_mm256_extracti128_si256(lo,1),_mm256_castsi256_si128(hi),_mm256_extracti128_si256(hi,1)};
        for(int j=0;j<4;j++){__m256 a=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v[j])),_mm256_set1_ps(d[b]));r[j]=_mm256_fmadd_ps(a,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(sc+b*32+j*8))),r[j]);}}
    for(int j=0;j<4;j++)_mm256_storeu_ps(out+j*8,r[j]);
}
#endif
#if defined(IX_ARM)
// Every Struct32 state omits exactly one term and chooses signs for the
// other three. Both signs of every state exist. Hence byte-safe iff
// sum(abs(x)) - min(abs(x)) <= 127 for every physical quartet.
inline bool struct_tbl2_byte_safe(const int8_t *a){
    uint16x8_t maximum=vdupq_n_u16(0);
    for(size_t base=0;base<256;base+=64){
        // ABS(-128) has byte representation 0x80; unsigned reinterpretation
        // preserves the required magnitude 128. All sums widen to uint16.
        const uint8x16_t a0=vreinterpretq_u8_s8(vabsq_s8(vld1q_s8(a+base)));
        const uint8x16_t a1=vreinterpretq_u8_s8(vabsq_s8(vld1q_s8(a+base+16)));
        const uint8x16_t a2=vreinterpretq_u8_s8(vabsq_s8(vld1q_s8(a+base+32)));
        const uint8x16_t a3=vreinterpretq_u8_s8(vabsq_s8(vld1q_s8(a+base+48)));
        const uint8x16_t mn=vminq_u8(vminq_u8(a0,a1),vminq_u8(a2,a3));
        const uint16x8_t lo=vsubq_u16(vaddq_u16(vaddl_u8(vget_low_u8(a0),vget_low_u8(a1)),vaddl_u8(vget_low_u8(a2),vget_low_u8(a3))),vmovl_u8(vget_low_u8(mn)));
        const uint16x8_t hi=vsubq_u16(vaddq_u16(vaddl_high_u8(a0,a1),vaddl_high_u8(a2,a3)),vmovl_high_u8(mn));
        maximum=vmaxq_u16(maximum,vmaxq_u16(lo,hi));
    }
    return vmaxvq_u16(maximum)<=127;
}
// Keep the exact existing TBL2 byte/plane ABI. Select the layout once,
// then emit it directly with vector narrowing instead of scalar packing
// of 32 states and subsequent in-place compaction.
template<bool Byte>
inline void build_struct_tbl2_rows(const int8_t *a,uint8_t *lut){
    int16x8_t coeff[4][2];
    for(int j=0;j<4;j++)for(int h=0;h<2;h++)coeff[j][h]=vld1q_s16(struct_coeff.v[j]+8*h);
    for(size_t q=0;q<64;q++){
        int x[4];quartet(Format::structural,a,q,x);
        int16x8_t v[2];
        for(int h=0;h<2;h++){
            v[h]=vmulq_n_s16(coeff[0][h],int16_t(x[0]));
            for(int j=1;j<4;j++)v[h]=vmlaq_n_s16(v[h],coeff[j][h],int16_t(x[j]));
        }
        const int16x8_t n0=vnegq_s16(v[0]),n1=vnegq_s16(v[1]);
        uint8_t *p=lut+q*(Byte?32:64);
        vst1q_u8(p,vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(v[0]),vmovn_s16(v[1]))));
        vst1q_u8(p+16,vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(n0),vmovn_s16(n1))));
        if(!Byte){
            vst1q_u8(p+32,vreinterpretq_u8_s8(vcombine_s8(vshrn_n_s16(v[0],8),vshrn_n_s16(v[1],8))));
            vst1q_u8(p+48,vreinterpretq_u8_s8(vcombine_s8(vshrn_n_s16(n0,8),vshrn_n_s16(n1,8))));
        }
    }
}
inline uint8_t build_struct_tbl2(const int8_t *a,uint8_t *lut){
    if(struct_tbl2_byte_safe(a)){
        build_struct_tbl2_rows<true>(a,lut);
        return 3;
    }
    build_struct_tbl2_rows<false>(a,lut);
    return 4;
}
inline void struct_tbl2_tile_arm(const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,const uint8_t *flags,float *out,size_t blocks,size_t lut_stride){
    float32x4_t r[8];for(auto &v:r)v=vdupq_n_f32(0);
    alignas(16) int16_t sums[32];
    for(size_t b=0;b<blocks;b++){
        const uint8_t *lb=lut+b*lut_stride;
        if(flags[b]==3)idxexec_arm64_struct32_tbl2_byte_dot32(codes+b*2048,lb,sums,64);
        else idxexec_arm64_struct32_tbl2_wide_dot32(codes+b*2048,lb,sums,64);
        for(int j=0;j<8;j++){
            const int32x4_t iv=vmovl_s16(vld1_s16(sums+4*j));
            const float32x4_t scaled=vmulq_n_f32(vcvtq_f32_s32(iv),d[b]);
            float wv[4];for(int i=0;i<4;i++)wv[i]=half(sc[b*32+4*j+i]);
            const float32x4_t ws=vld1q_f32(wv);
            r[j]=vfmaq_f32(r[j],scaled,ws);
        }
    }
    for(int j=0;j<8;j++)vst1q_f32(out+4*j,r[j]);
}
inline int8x16_t compact_dot_arm(Format f,const uint8_t *c,int8x16_t t){uint8x16_t w=vld1q_u8(c);int8x16_t p=vqtbl1q_s8(t,vandq_u8(w,vdupq_n_u8(15)));if(f==Format::mask)return vsubq_s8(p,vqtbl1q_s8(t,vshrq_n_u8(w,4)));int8x16_t s=vreinterpretq_s8_u8(vtstq_u8(w,vdupq_n_u8(16)));return vsubq_s8(veorq_s8(p,s),s);}
template<int G> inline void compact_tile_arm(Format f,const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,float *out,size_t blocks,size_t lut_stride){
    float32x4_t r[8];for(auto &v:r)v=vdupq_n_f32(0);
    for(size_t b=0;b<blocks;b++){int16x8_t a[4];for(auto &v:a)v=vdupq_n_s16(0);const auto *w=codes+b*2048,*l=lut+b*lut_stride;
        for(size_t q=0;q<64;q+=G){int8x16_t t[2];auto table=vld1q_s8((const int8_t*)l+q*16);for(int h=0;h<2;h++)t[h]=compact_dot_arm(f,w+q*32+16*h,table);for(int j=1;j<G;j++){table=vld1q_s8((const int8_t*)l+(q+j)*16);for(int h=0;h<2;h++)t[h]=vaddq_s8(t[h],compact_dot_arm(f,w+(q+j)*32+16*h,table));}for(int h=0;h<2;h++){a[h*2]=vaddw_s8(a[h*2],vget_low_s8(t[h]));a[h*2+1]=vaddw_high_s8(a[h*2+1],t[h]);}}
        for(int j=0;j<8;j++){int32x4_t v=j%2?vmovl_high_s16(a[j/2]):vmovl_s16(vget_low_s16(a[j/2]));float wv[4];for(int i=0;i<4;i++)wv[i]=half(sc[b*32+j*4+i]);r[j]=vfmaq_f32(r[j],vmulq_n_f32(vcvtq_f32_s32(v),d[b]),vld1q_f32(wv));}}
    for(int j=0;j<8;j++)vst1q_f32(out+4*j,r[j]);
}
// Exact QR128: keep quotient and remainder sums in INT16 until the block end.
inline void struct_wide_arm(const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,float *out,size_t blocks){
    float32x4_t r[8];for(auto &v:r)v=vdupq_n_f32(0);
    for(size_t b=0;b<blocks;b++){int16x8_t a[4],z[4];for(int i=0;i<4;i++)a[i]=z[i]=vdupq_n_s16(0);const auto *w=codes+b*2048,*l=lut+b*2048;
        for(size_t q=0;q<64;q++){auto qt=vld1q_s8((const int8_t*)l+q*32),rt=vld1q_s8((const int8_t*)l+q*32+16);for(int h=0;h<2;h++){auto x=compact_dot_arm(Format::structural,w+q*32+h*16,qt),y=compact_dot_arm(Format::structural,w+q*32+h*16,rt);a[h*2]=vaddw_s8(a[h*2],vget_low_s8(x));a[h*2+1]=vaddw_high_s8(a[h*2+1],x);z[h*2]=vaddw_s8(z[h*2],vget_low_s8(y));z[h*2+1]=vaddw_high_s8(z[h*2+1],y);}}
        for(int i=0;i<4;i++)z[i]=vmlaq_n_s16(z[i],a[i],127);
        for(int j=0;j<8;j++){auto v=j%2?vmovl_high_s16(z[j/2]):vmovl_s16(vget_low_s16(z[j/2]));float wv[4];for(int i=0;i<4;i++)wv[i]=half(sc[b*32+j*4+i]);r[j]=vfmaq_f32(r[j],vmulq_n_f32(vcvtq_f32_s32(v),d[b]),vld1q_f32(wv));}}
    for(int j=0;j<8;j++)vst1q_f32(out+4*j,r[j]);
}
#endif
inline int table_dot(Format f,uint8_t c,const uint8_t *t,uint8_t flag){
    auto s=[](uint8_t v){return int(int8_t(v));};
    if(f==Format::mask){int p=c&15,n=c>>4;if(flag==2)return int(int8_t(uint8_t(t[p]-t[n])));if(flag==0)return int(t[p])-int(t[n]);return s(t[p])-s(t[n])+32*(s(t[16+p])-s(t[16+n]));}
    int i=c&15,v=flag==2?s(t[i]):flag==5?127*(int(t[i])-128)+(int(t[16+i])-128):127*s(t[i])+s(t[16+i]);return c&16?-v:v;
}
inline void scalar_tile(Format f,const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,const uint8_t *flags,float *out,size_t blocks,size_t lut_stride){
    std::fill(out,out+32,0.f);for(size_t b=0;b<blocks;b++){int sums[32]{};for(size_t q=0;q<64;q++){const auto *base=lut+b*lut_stride;const auto *t=base+q*(flags[b]==2?16:flags[b]==3?32:flags[b]==4?64:32);for(size_t i=0;i<32;i++){const uint8_t code=codes[b*2048+q*32+i];if(f==Format::structural&&(flags[b]==3||flags[b]==4)){int v;if(flags[b]==3)v=int(int8_t(t[code&31]));else v=int(int16_t(uint16_t(t[code&31])|(uint16_t(t[32+(code&31)])<<8)));sums[i]+=v;}else sums[i]+=table_dot(f,code,t,flags[b]);}}for(size_t i=0;i<32;i++)out[i]=std::fma(float(sums[i])*d[b],half(sc[b*32+i]),out[i]);}
}
inline void tile(Format f,const uint8_t *codes,const uint8_t *lut,const float *d,const uint16_t *sc,const uint8_t *flags,float *out,size_t blocks,Mode mode,size_t lut_stride,bool force_ref=false){
    if(!force_ref&&accelerated()){
        bool all_compact=compact_mode(mode),all_qr=true,all_tbl2=(f==Format::structural),all_fastqr=(f==Format::structural);
        for(size_t b=0;b<blocks;b++){
            all_compact&=flags[b]==2;
            all_qr&=flags[b]<=1;
            all_tbl2&=(flags[b]==3||flags[b]==4);
            all_fastqr&=flags[b]==5;
        }
        (void)all_fastqr;
        if(all_compact){int g=signed_width(mode);
#if defined(IX_X86)
            if(g==4)compact_tile_x86<4>(f,codes,lut,d,sc,out,blocks,lut_stride);else if(g==2)compact_tile_x86<2>(f,codes,lut,d,sc,out,blocks,lut_stride);else compact_tile_x86<1>(f,codes,lut,d,sc,out,blocks,lut_stride);return;
#elif defined(IX_ARM)
            if(g==4)compact_tile_arm<4>(f,codes,lut,d,sc,out,blocks,lut_stride);else if(g==2)compact_tile_arm<2>(f,codes,lut,d,sc,out,blocks,lut_stride);else compact_tile_arm<1>(f,codes,lut,d,sc,out,blocks,lut_stride);return;
#endif
        }
        if(all_tbl2){
#if defined(IX_ARM)
            struct_tbl2_tile_arm(codes,lut,d,sc,flags,out,blocks,lut_stride);return;
#endif
        }
#if defined(IX_NATIVE_EXISTING_ASM) && defined(IX_X86)
        if(all_fastqr){idxexec_x86_avx2_struct32_qr128_q8k_scale256_fma_asm(codes,lut,d,sc,out,blocks*8);return;}
#endif
        if(all_qr){
#if defined(IX_NATIVE_EXISTING_ASM) && defined(IX_X86)
            if(f==Format::mask){idxexec_x86_avx2_mask32_hybrid_q8k_fma(codes,lut,d,sc,out,blocks*8,flags);return;}
#elif defined(IX_NATIVE_EXISTING_ASM) && defined(IX_ARM)
            if(f==Format::mask){std::fill(out,out+32,0.f);for(size_t b=0;b<blocks;b++)for(size_t j=0;j<32;j+=8){auto fn=flags[b]==0?idxexec_arm64_mask32_byte_q8k_fma:idxexec_arm64_mask32_q8k_fma;fn(codes+b*2048+j,lut+b*2048,d[b],sc+b*32+j,out+j); }return;}
#endif
        }
    }
    scalar_tile(f,codes,lut,d,sc,flags,out,blocks,lut_stride);
}
} // namespace ixnative
