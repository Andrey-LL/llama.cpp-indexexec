#include "indexexec-native.h"
#include "indexexec-native-core.h"
#include "indexexec-scaled-mask.h"
#include "indexexec-q8-prepare-avx2.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <climits>
#include <atomic>
#include <cstdio>
#include <new>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {
using namespace ixnative;
static_assert(sizeof(block_q8_K)==292 && offsetof(block_q8_K,qs)==4,"Q8_K contract");
struct Route {size_t expert, row, output;};
struct Layout {size_t k,n,e,tile,blocks,rows,routes,lut_stride,row_stride,scale_offset,flag_offset,route_offset,count_offset,total;bool routed;};
bool mul(size_t a,size_t b,size_t &v){if(b&&a>SIZE_MAX/b)return false;v=a*b;return true;}
bool add(size_t a,size_t b,size_t &v){if(a>SIZE_MAX-b)return false;v=a+b;return true;}
bool align64(size_t a,size_t &v){return add(a,63,v)&&(v&=~size_t(63),true);}
size_t ceildiv(size_t a,size_t b){return a/b+(a%b!=0);}
// 0 = one FP32 tensor scale; otherwise original FP16 group granularity.
size_t scale_group(enum ggml_type t){
    if(t==GGML_TYPE_IDXEXEC_MASK32_S64)return 64;
    if(t==GGML_TYPE_IDXEXEC_MASK32_S128)return 128;
    if(t==GGML_TYPE_IDXEXEC_MASK32_F32T)return 0;
    if(t==GGML_TYPE_IDXEXEC_MASK32_S32)return 32;
    if(t==GGML_TYPE_IDXEXEC_MASK32_S16)return 16;
    return 256;
}
bool shape(const ggml_tensor *op,Layout &l){
    if(!op||(op->op!=GGML_OP_MUL_MAT&&op->op!=GGML_OP_MUL_MAT_ID))return false;
    auto *w=op->src[0],*a=op->src[1];if(!ggml_indexexec_native_type(w)||!a||w->view_src||w->ne[3]!=1||a->ne[3]!=1||op->type!=GGML_TYPE_F32||op->nb[0]!=4)return false;
    if(w->ne[0]<=0||w->ne[0]%ggml_blck_size(w->type)||w->ne[1]<=0||w->ne[2]<=0||a->ne[0]!=w->ne[0]||a->ne[1]<=0||a->ne[2]<=0||op->ne[0]!=w->ne[1]||op->ne[3]!=1)return false;
    if((a->type!=GGML_TYPE_F32&&a->type!=GGML_TYPE_Q8_K)||a->nb[0]!=ggml_type_size(a->type))return false;
    // Current persisted format stores complete code plane then scale plane.
    l={};l.k=w->ne[0];l.n=w->ne[1];l.e=w->ne[2];l.tile=ceildiv(l.n,32);l.blocks=ceildiv(l.k,256);l.routed=op->op==GGML_OP_MUL_MAT_ID;l.lut_stride=lut_block_bytes;
#if defined(IX_ARM)
    // Struct32 TBL2 uses 64 bytes/quartet for exact wide LUTs. Byte LUTs
    // compact in place to half that size; reserve the maximum per K block.
    if(w->type==GGML_TYPE_IDXEXEC_STRUCT32)l.lut_stride=4096;
#endif
    if(!mul(size_t(a->ne[1]),size_t(a->ne[2]),l.rows))return false;
    if(l.routed){auto *ids=op->src[2];if(!ids||ids->type!=GGML_TYPE_I32||ids->nb[0]!=4||ids->ne[0]<=0||ids->ne[1]!=a->ne[2]||ids->ne[2]!=1||ids->ne[3]!=1||ids->ne[0]%a->ne[1]||op->ne[1]!=ids->ne[0]||op->ne[2]!=ids->ne[1])return false;
        // No custom expert sharding in the native first cut. Existing A/B path
        // can still handle its own special sharded convention.
        const char *split=std::getenv("LLAMA_CPU_GPU_MOE_EXPERT_SPLIT");if(split&&strcmp(split,"1")==0)return false;
        if(!mul(size_t(ids->ne[0]),size_t(ids->ne[1]),l.routes))return false;
    }else {if(a->ne[2]%w->ne[2]||op->ne[1]!=a->ne[1]||op->ne[2]!=a->ne[2])return false;l.routes=l.rows;}
    size_t x,y,weight_bytes,route_bytes,count_bytes;
    const size_t group=scale_group(w->type);
    if(a->type==GGML_TYPE_Q8_K && l.k%256)return false;
    if(!mul(l.tile,l.e,x)||!mul(x,l.k/ggml_blck_size(w->type),x)||
       !mul(x,32*ggml_type_size(w->type),weight_bytes)||
       (!group&&!add(weight_bytes,sizeof(float),weight_bytes))||weight_bytes!=ggml_nbytes(w))return false;
    if(!mul(l.blocks,l.lut_stride,l.scale_offset)||!mul(l.blocks,sizeof(float),x)||!add(l.scale_offset,x,l.flag_offset)||!add(l.flag_offset,l.blocks,x)||!align64(x,l.row_stride)||!mul(l.row_stride,l.rows,x)||!align64(x,l.route_offset)||!mul(l.routes,sizeof(Route),route_bytes)||!add(l.route_offset,route_bytes,x)||!align64(x,l.count_offset)||!add(l.e,1,y)||!mul(y,2*sizeof(size_t),count_bytes)||!add(l.count_offset,count_bytes,x)||!add(x,63,l.total))return false;
    // ggml_threadpool_chunk_add uses signed int. Leave headroom for workers.
    if(!mul(l.routes,l.tile,x)||x>size_t(INT_MAX/2))return false;
    return true;
}
Mode read_mode(const ggml_compute_params *p,const ggml_tensor *op,Format f){
    int phase=ggml_threadpool_get_execution_phase(p->threadpool);
    // With plain GGML callers, no logical phase is available. Default to Q8
    // rather than silently quantizing a one-token prefill or a speculative batch.
    const char *s=nullptr;
    if(phase==GGML_CPU_EXECUTION_PHASE_PREFILL)s=std::getenv("GGML_CPU_INDEXEXEC_ACT_PREFILL");
    else if(phase==GGML_CPU_EXECUTION_PHASE_DECODE)s=std::getenv("GGML_CPU_INDEXEXEC_ACT_DECODE");
    if(!s&&f==Format::mask){if(phase==GGML_CPU_EXECUTION_PHASE_PREFILL)s=std::getenv("GGML_CPU_MASK32_ACT_PREFILL");else if(phase==GGML_CPU_EXECUTION_PHASE_DECODE)s=std::getenv("GGML_CPU_MASK32_ACT_DECODE");}
    if(op->src[1]->type==GGML_TYPE_Q8_K||!s||!strcmp(s,"q8"))return Mode::q8;
    if(!strcmp(s,"l1q8"))return Mode::l1;
    if(!strcmp(s,"q7"))return Mode::q7;
    if(!strcmp(s,"q6"))return Mode::q6;
    if(!strcmp(s,"q5"))return Mode::q5;
    if(!strcmp(s,"q4"))return Mode::q4;
    GGML_ABORT("IndexExec native: unknown activation mode %s",s);return Mode::q8;
}
const uint8_t *input_row(const ggml_tensor *a,size_t row){return static_cast<const uint8_t*>(a->data)+(row%size_t(a->ne[1]))*a->nb[1]+(row/size_t(a->ne[1]))*a->nb[2];}
float *output_row(ggml_tensor *op,size_t row){return reinterpret_cast<float*>(static_cast<uint8_t*>(op->data)+(row%size_t(op->ne[1]))*op->nb[1]+(row/size_t(op->ne[1]))*op->nb[2]);}
int32_t expert_id(const ggml_tensor *ids,size_t r){int32_t v;std::memcpy(&v,static_cast<const uint8_t*>(ids->data)+(r%size_t(ids->ne[0]))*ids->nb[0]+(r/size_t(ids->ne[0]))*ids->nb[1],4);return v;}
void prepare_one(Format f,Mode m,const ggml_tensor *a,const Layout &l,uint8_t *ws,size_t row,size_t b,ggml_from_float_t q8,bool fast_q8){
    const auto *src=input_row(a,row);block_q8_K block{};
    if(a->type==GGML_TYPE_Q8_K)std::memcpy(&block,src+b*sizeof(block),sizeof(block));
    else {auto *x=reinterpret_cast<const float*>(src+b*256*sizeof(float));
        float padded[256];const size_t valid=std::min(size_t(256),l.k-b*256);
        if(valid<256){std::copy(x,x+valid,padded);std::fill(padded+valid,padded+256,0.f);x=padded;}
        if(m!=Mode::l1||!l1_quantize(f,x,block.qs,block.d)){
        bool prepared=false;
#if defined(IX_X86)
        if(fast_q8&&m==Mode::q8)prepared=ixq8::prepare(x,block.qs,block.d);
#else
        (void)fast_q8;
#endif
        if(!prepared)q8(x,&block,256);
        requantize(block.qs,block.d,m);
    }}
    auto *base=ws+row*l.row_stride;auto *sc=reinterpret_cast<float*>(base+l.scale_offset);sc[b]=block.d;base[l.flag_offset+b]=build_block(f,block.qs,base+b*l.lut_stride,m);
}
} // namespace
extern "C" bool ggml_indexexec_native_type(const ggml_tensor *t){return t&&(t->type==GGML_TYPE_IDXEXEC_MASK32||t->type==GGML_TYPE_IDXEXEC_STRUCT32||t->type==GGML_TYPE_IDXEXEC_MASK32_S64||t->type==GGML_TYPE_IDXEXEC_MASK32_S128||t->type==GGML_TYPE_IDXEXEC_MASK32_F32T||t->type==GGML_TYPE_IDXEXEC_MASK32_S32||t->type==GGML_TYPE_IDXEXEC_MASK32_S16);}
extern "C" bool ggml_indexexec_native_enabled(){
#if defined(GGML_INDEXEXEC_NATIVE_ONLY)
    return true;
#else
    const char *s=std::getenv("GGML_CPU_INDEXEXEC_NATIVE");return s&&strcmp(s,"1")==0;
#endif
}
extern "C" bool ggml_indexexec_native_supports(const ggml_tensor *op){Layout l{};return ggml_indexexec_native_enabled()&&shape(op,l);}
extern "C" bool ggml_indexexec_native_work_size(int, const ggml_tensor *op,size_t *size){Layout l{};if(!ggml_indexexec_native_enabled()||!shape(op,l))return false;*size=l.total;return true;}
extern "C" bool ggml_indexexec_native_compute(ggml_compute_params *p,ggml_tensor *op){
    Layout l{};if(!ggml_indexexec_native_enabled()||!shape(op,l))return false;
    const auto *w=op->src[0],*a=op->src[1];GGML_ASSERT(w->data&&a->data&&op->data&&p->wdata&&p->wsize>=l.total&&p->nth>0&&p->ith>=0&&p->ith<p->nth);
    GGML_ASSERT(!w->buffer||ggml_backend_buffer_is_host(w->buffer));
    GGML_ASSERT(!a->buffer||ggml_backend_buffer_is_host(a->buffer));
    auto *ws=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p->wdata)+63)&~uintptr_t(63));
    auto *routes=reinterpret_cast<Route*>(ws+l.route_offset);auto *counts=reinterpret_cast<size_t*>(ws+l.count_offset);auto *next=counts+l.e+1;
    const Format f=w->type==GGML_TYPE_IDXEXEC_STRUCT32?Format::structural:Format::mask;const Mode mode=read_mode(p,op,f);
    bool fast_q8=false;
#if defined(IX_X86)
    static const bool q8_opt=[](){const char *v=std::getenv("GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2");return v&&std::strcmp(v,"1")==0;}();
    // The measured gain is prefill-only. Decode keeps the baseline quantizer.
    fast_q8=q8_opt&&!p->use_ref&&mode==Mode::q8&&accelerated()&&
            ggml_threadpool_get_execution_phase(p->threadpool)==1;
#endif
    const size_t ith=p->ith,nth=p->nth;
    if(ith==0){const char *trace=std::getenv("GGML_CPU_INDEXEXEC_NATIVE_TRACE");if(trace&&strcmp(trace,"1")==0){
        static std::atomic<unsigned> seen[3]{};const int phase=ggml_threadpool_get_execution_phase(p->threadpool);unsigned key=(f==Format::mask?0:12)+(l.routed?6:0)+unsigned(int(mode)-4);unsigned bit=1u<<key;
        if(!(seen[phase>=0&&phase<=2?phase:0].fetch_or(bit,std::memory_order_relaxed)&bit))std::fprintf(stderr,"INDEXEXEC_NATIVE mode=%d format=%s op=%s phase=%d\n",int(mode),f==Format::mask?"mask32":"struct32",l.routed?"mmid":"mm",phase);
    }}
    // GGML's existing modulo mapping for MUL_MAT_ID. Group once, not once
    // per worker; no model routing or expert selection is performed here.
    if(ith==0){
        if(l.routed){auto *ids=op->src[2];GGML_ASSERT(ids->data);std::fill(counts,counts+l.e+1,0);for(size_t r=0;r<l.routes;r++){int e=expert_id(ids,r);GGML_ASSERT(e>=0&&size_t(e)<l.e);++counts[size_t(e)+1];}for(size_t e=0;e<l.e;e++){counts[e+1]+=counts[e];next[e]=counts[e];}for(size_t r=0;r<l.routes;r++){size_t e=size_t(expert_id(ids,r)),slot=r%size_t(ids->ne[0]),token=r/size_t(ids->ne[0]);::new (static_cast<void*>(routes+next[e]++)) Route{e,token*size_t(a->ne[1])+slot%size_t(a->ne[1]),r};}}
        else {for(size_t r=0;r<l.rows;r++){size_t batch=r/size_t(a->ne[1]);::new (static_cast<void*>(routes+r)) Route{batch/(size_t(a->ne[2])/l.e),r,r};}}
        ggml_threadpool_chunk_set(p->threadpool,int(nth));
    }
    // Each independent Q8_K block is quantized and its LUT built by one
    // worker. A single shared barrier publishes the LUTs and route mapping.
    auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;GGML_ASSERT(q8);
    const size_t prep=l.rows*l.blocks;const size_t p0=(prep/nth)*ith+std::min(ith,prep%nth),p1=p0+prep/nth+(ith<prep%nth);
    for(size_t j=p0;j<p1;j++)prepare_one(f,mode,a,l,ws,j/l.blocks,j%l.blocks,q8,fast_q8);
    if(nth>1)ggml_barrier(p->threadpool);
    const size_t group=scale_group(w->type);
    const auto *codes=static_cast<const uint8_t*>(w->data);
    const auto *scale_bytes=codes+l.e*l.tile*l.k*8;
    const auto *scales=reinterpret_cast<const uint16_t*>(scale_bytes);
    float tensor_scale=0.f;if(!group)std::memcpy(&tensor_scale,scale_bytes,sizeof(float));
    // Chunk assignment uses the existing GGML counter, no worker creation,
    // private threadpool, queue, TP or EP. Small M splits N; larger M groups
    // routes and reuses a weight tile across a group of activation rows.
    const size_t rchunk=std::max(size_t(1),std::min(size_t(16),ceildiv(l.routes,2*nth)));
    const size_t rg=ceildiv(l.routes,rchunk),ntarget=std::min(l.tile,std::max(size_t(1),ceildiv(2*nth,rg)));
    const size_t tchunk=ceildiv(l.tile,ntarget),tg=ceildiv(l.tile,tchunk),tasks=rg*tg;
    GGML_ASSERT(tasks<=size_t(INT_MAX/2));
    for(size_t task=ith;task<tasks;task=size_t(ggml_threadpool_chunk_add(p->threadpool,1))){
        const size_t r0=(task/tg)*rchunk,r1=std::min(l.routes,r0+rchunk),t0=(task%tg)*tchunk,t1=std::min(l.tile,t0+tchunk);
        for(size_t rb=r0;rb<r1;){size_t re=rb+1;while(re<r1&&routes[re].expert==routes[rb].expert)++re;size_t e=routes[rb].expert;
            for(size_t t=t0;t<t1;t++){const size_t tile_idx=e*l.tile+t;const auto *wc=codes+tile_idx*l.k*8;const auto *sc=group?scales+tile_idx*(l.k/group)*32:nullptr;const size_t lanes=std::min(size_t(32),l.n-t*32);
                for(size_t r=rb;r<re;r++){const auto &rt=routes[r];const auto *base=ws+rt.row*l.row_stride;float *dst=output_row(op,rt.output)+t*32;float tail[32];float *res=lanes==32?dst:tail;
                    if(group==256)tile(f,wc,base,reinterpret_cast<const float*>(base+l.scale_offset),sc,base+l.flag_offset,res,l.blocks,mode,l.lut_stride,p->use_ref);
                    else ixscale::tile(wc,base,reinterpret_cast<const float*>(base+l.scale_offset),sc,tensor_scale,base+l.flag_offset,res,l.k,group,l.lut_stride,p->use_ref);if(lanes!=32)std::memcpy(dst,tail,lanes*sizeof(float));}
            }rb=re;}
    }
    return true;
}
