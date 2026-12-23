#pragma once
// Exact scale-plane variants. No persisted repacking, no extra quantization.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define IXS_X86 1
#define IXS_AVX __attribute__((target("avx2,fma,f16c")))
#elif defined(__aarch64__)
#include <arm_neon.h>
#define IXS_ARM 1
#endif
namespace ixscale {
inline float half(uint16_t h) {
    const uint32_t sign=uint32_t(h&0x8000)<<16; uint32_t e=(h>>10)&31,m=h&1023,b;
    if(!e){if(!m)b=sign;else{int ep=-14;while(!(m&1024)){m<<=1;--ep;}b=sign|(uint32_t(ep+127)<<23)|((m&1023)<<13);}}
    else b=sign|((e==31?255:e+112)<<23)|(m<<13);
    float r;std::memcpy(&r,&b,4);return r;
}
inline int signed_byte(uint8_t v){return v<128?int(v):int(v)-256;}
inline int lookup(uint8_t c,const uint8_t*t,uint8_t flag){int p=c&15,n=c>>4;
    if(flag==0)return int(t[p])-int(t[n]);
    if(flag==2)return signed_byte(uint8_t(t[p]-t[n]));
    return signed_byte(t[p])-signed_byte(t[n])+32*(signed_byte(t[16+p])-signed_byte(t[16+n]));
}
// g=16/32/64/128: FP16 per group per output. g=0: tensor-wide FP32.
// K is a multiple of g (tensor mode: 128). Q8 preparation pads the last
// activation block with zeros. Weight payload is never padded along K.
inline void scalar(const uint8_t*w,const uint8_t*lut,const float*d,const uint16_t*s,
        float tensor_scale,const uint8_t*flags,float*out,size_t k,size_t g,size_t stride){
    std::fill(out,out+32,0.f);
    for(size_t b=0;b<(k+255)/256;++b){size_t n=std::min(size_t(256),k-256*b),step=g?g:n;
        const size_t ts=flags[b]==2?16:32;
        for(size_t z=0;z<n;z+=step){int sum[32]{};
            for(size_t q=z/4;q<(z+step)/4;++q)for(size_t j=0;j<32;++j)
                sum[j]+=lookup(w[(b*64+q)*32+j],lut+b*stride+q*ts,flags[b]);
            for(size_t j=0;j<32;++j)out[j]=std::fma(float(sum[j])*d[b],g?half(s[(b*256/g+z/g)*32+j]):tensor_scale,out[j]);
        }
    }
}
#if defined(IXS_X86)
// Work in 16-bit partial sums, never more than 128 input values at once.
// AVX2 unpack order: lanes 0..7,16..23 / 8..15,24..31.
IXS_AVX inline void partial(const uint8_t*w,const uint8_t*l,uint8_t flag,size_t nq,__m256i&lo,__m256i&hi){
    const auto mask=_mm256_set1_epi8(15), coef=_mm256_set1_epi16(0xff01),zero=_mm256_setzero_si256();
    lo=hi=zero;
    if(flag==1){const auto radix=_mm256_set1_epi16(0x2001);
        for(size_t q=0;q<nq;q+=4){auto a=zero,b=zero;
            for(size_t j=0;j<4;++j){auto c=_mm256_loadu_si256((const __m256i*)(w+(q+j)*32));auto p=_mm256_and_si256(c,mask),n=_mm256_and_si256(_mm256_srli_epi16(c,4),mask);
                auto t=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(l+(q+j)*32)));
                auto u=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(l+(q+j)*32+16)));
                a=_mm256_add_epi8(a,_mm256_sub_epi8(_mm256_shuffle_epi8(t,p),_mm256_shuffle_epi8(t,n)));
                b=_mm256_add_epi8(b,_mm256_sub_epi8(_mm256_shuffle_epi8(u,p),_mm256_shuffle_epi8(u,n)));
            }
            lo=_mm256_add_epi16(lo,_mm256_maddubs_epi16(radix,_mm256_unpacklo_epi8(a,b)));
            hi=_mm256_add_epi16(hi,_mm256_maddubs_epi16(radix,_mm256_unpackhi_epi8(a,b)));
        }
    }else for(size_t q=0;q<nq;++q){
        auto c=_mm256_loadu_si256((const __m256i*)(w+q*32));auto p=_mm256_and_si256(c,mask),n=_mm256_and_si256(_mm256_srli_epi16(c,4),mask);
        auto t=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(l+q*(flag==2?16:32))));
        auto x=_mm256_shuffle_epi8(t,p),y=_mm256_shuffle_epi8(t,n);
        if(flag==2){x=_mm256_sub_epi8(x,y);y=_mm256_cmpgt_epi8(zero,x);
            lo=_mm256_add_epi16(lo,_mm256_unpacklo_epi8(x,y));hi=_mm256_add_epi16(hi,_mm256_unpackhi_epi8(x,y));
        }else{lo=_mm256_add_epi16(lo,_mm256_maddubs_epi16(_mm256_unpacklo_epi8(x,y),coef));hi=_mm256_add_epi16(hi,_mm256_maddubs_epi16(_mm256_unpackhi_epi8(x,y),coef));}
    }
}
IXS_AVX inline void expand(__m256i lo,__m256i hi,__m256i v[4]){v[0]=_mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo));v[1]=_mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi));v[2]=_mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo,1));v[3]=_mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi,1));}
IXS_AVX inline void avx(const uint8_t*w,const uint8_t*lut,const float*d,const uint16_t*s,float tensor_scale,const uint8_t*flags,float*out,size_t k,size_t g,size_t stride){
    __m256 r[4];for(auto&v:r)v=_mm256_setzero_ps();
    for(size_t b=0;b<(k+255)/256;++b){size_t n=std::min(size_t(256),k-256*b),step=g?g:n,ts=flags[b]==2?16:32;
        for(size_t z=0;z<n;z+=step){__m256i lo,hi,v[4];size_t first=std::min(step,size_t(128));
            const auto*wc=w+(b*64+z/4)*32;const auto*lc=lut+b*stride+z/4*ts;
            partial(wc,lc,flags[b],first/4,lo,hi);expand(lo,hi,v);
            if(step>first){__m256i u[4];partial(wc+first/4*32,lc+first/4*ts,flags[b],(step-first)/4,lo,hi);expand(lo,hi,u);for(int j=0;j<4;++j)v[j]=_mm256_add_epi32(v[j],u[j]);}
            for(int j=0;j<4;++j){auto scale=g?_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(s+(b*256/g+z/g)*32+j*8))):_mm256_set1_ps(tensor_scale);
                r[j]=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(v[j]),_mm256_set1_ps(d[b])),scale,r[j]);}
        }
    }for(int j=0;j<4;++j)_mm256_storeu_ps(out+j*8,r[j]);
}
#endif
#if defined(IXS_ARM)
inline void partial_arm(const uint8_t*w,const uint8_t*l,uint8_t flag,size_t nq,int16x8_t z[4]){
    for(int j=0;j<4;++j)z[j]=vdupq_n_s16(0);
    for(size_t q=0;q<nq;++q){const uint8_t*t=l+q*(flag==2?16:32);auto a=vld1q_u8(t);
        for(int j=0;j<2;++j){auto c=vld1q_u8(w+q*32+j*16),p=vandq_u8(c,vdupq_n_u8(15)),n=vshrq_n_u8(c,4);auto x=vqtbl1q_u8(a,p),y=vqtbl1q_u8(a,n);int16x8_t lo,hi;
            if(flag==0){lo=vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(x),vget_low_u8(y)));hi=vreinterpretq_s16_u16(vsubl_high_u8(x,y));}
            else {auto v=vreinterpretq_s8_u8(vsubq_u8(x,y));lo=vmovl_s8(vget_low_s8(v));hi=vmovl_high_s8(v);
                if(flag==1){auto h=vld1q_u8(t+16);auto dh=vreinterpretq_s8_u8(vsubq_u8(vqtbl1q_u8(h,p),vqtbl1q_u8(h,n)));lo=vaddq_s16(lo,vshlq_n_s16(vmovl_s8(vget_low_s8(dh)),5));hi=vaddq_s16(hi,vshlq_n_s16(vmovl_high_s8(dh),5));}}
            z[2*j]=vaddq_s16(z[2*j],lo);z[2*j+1]=vaddq_s16(z[2*j+1],hi);
        }
    }
}
inline void arm(const uint8_t*w,const uint8_t*lut,const float*d,const uint16_t*s,float tensor_scale,const uint8_t*flags,float*out,size_t k,size_t g,size_t stride){
    float32x4_t r[8];for(auto&v:r)v=vdupq_n_f32(0);
    for(size_t b=0;b<(k+255)/256;++b){size_t n=std::min(size_t(256),k-256*b),step=g?g:n,ts=flags[b]==2?16:32;
        for(size_t z=0;z<n;z+=step){int16x8_t v[4],u[4];size_t first=std::min(step,size_t(128));const auto*wc=w+(b*64+z/4)*32;const auto*lc=lut+b*stride+z/4*ts;
            partial_arm(wc,lc,flags[b],first/4,v);if(step>first)partial_arm(wc+first/4*32,lc+first/4*ts,flags[b],(step-first)/4,u);
            for(int j=0;j<8;++j){auto x=j%2?vmovl_high_s16(v[j/2]):vmovl_s16(vget_low_s16(v[j/2]));if(step>first)x=vaddq_s32(x,j%2?vmovl_high_s16(u[j/2]):vmovl_s16(vget_low_s16(u[j/2])));
                float sc[4];for(int i=0;i<4;++i)sc[i]=g?half(s[(b*256/g+z/g)*32+j*4+i]):tensor_scale;
                r[j]=vfmaq_f32(r[j],vmulq_n_f32(vcvtq_f32_s32(x),d[b]),vld1q_f32(sc));}
        }
    }for(int j=0;j<8;++j)vst1q_f32(out+j*4,r[j]);
}
#endif
inline void tile(const uint8_t*w,const uint8_t*lut,const float*d,const uint16_t*s,float tensor_scale,const uint8_t*flags,float*out,size_t k,size_t g,size_t stride,bool ref){
#if defined(IXS_X86)
    static const bool ok=[](){__builtin_cpu_init();return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma")&&__builtin_cpu_supports("f16c");}();if(!ref&&ok){avx(w,lut,d,s,tensor_scale,flags,out,k,g,stride);return;}
#elif defined(IXS_ARM)
    if(!ref){arm(w,lut,d,s,tensor_scale,flags,out,k,g,stride);return;}
#endif
    scalar(w,lut,d,s,tensor_scale,flags,out,k,g,stride);
}
} // namespace ixscale
