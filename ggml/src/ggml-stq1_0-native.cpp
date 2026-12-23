#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-stq1_0-format.h"
#include "ggml.h"
#include <cstddef>
#include <cstdint>
static_assert(sizeof(block_stq1_0)==42 && offsetof(block_stq1_0,d)==40,"STQ1_0 layout");
extern "C" int ggml_stq1_0_format_decode_to_float(const void *x,int64_t blocks,float *y){
    if(blocks<0||uint64_t(blocks)>SIZE_MAX/256||(!x&&blocks)||(!y&&blocks))return 0;
    static constexpr uint8_t cb[32]={
        0xA9,0x89,0x29,0x09,0xA6,0x86,0x26,0x06,0x9A,0x92,0x1A,0x12,0x6A,0x62,0x4A,0x42,
        0x01,0x21,0x81,0xA1,0x04,0x24,0x84,0xA4,0x10,0x18,0x90,0x98,0x40,0x48,0x60,0x68};
    const auto *p=static_cast<const block_stq1_0*>(x);
    for(int64_t b=0;b<blocks;b++){const float d=ggml_fp16_to_fp32(p[b].d);for(size_t g=0;g<64;g++){unsigned s=(p[b].qs[g/2]>>(4*(g&1)))&15u;s|=((p[b].sign[g/8]>>(g&7))&1u)<<4;unsigned w=cb[s];for(size_t j=0;j<4;j++)y[size_t(b)*256+(g/16)*64+g%16+j*16]=float(int((w>>(2*j))&3)-1)*d;}}
    return 1;
}
