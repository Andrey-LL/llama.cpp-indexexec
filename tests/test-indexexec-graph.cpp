// Public GGML CPU backend integration test. No private symbols or weight repacking.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);std::exit(1);}}while(0)
static float mul_no_fma(float a,float b){volatile float r=a*b;return r;}
static float add_no_fma(float a,float b){volatile float r=a+b;return r;}
static float hsum8_ref(const float v[8]){const float r0=add_no_fma(v[4],v[0]),r1=add_no_fma(v[5],v[1]),r2=add_no_fma(v[6],v[2]),r3=add_no_fma(v[7],v[3]);return add_no_fma(add_no_fma(r0,r2),add_no_fma(r1,r3));}
using SetRef=void(*)(ggml_backend_t,bool);
using SetPhase=void(*)(ggml_backend_t,int);
static void run(ggml_backend_t be,bool structural,bool routed,bool prequant,int K,int N,int tokens,int experts,int na1,int topk,bool narrow,bool extreme,SetRef set_ref){
    const int B=K/256,T=(N+31)/32,rows=na1*tokens,outputs=routed?topk*tokens:rows;
    std::mt19937 rng(5421+K+N+int(structural)+int(routed)*2+int(prequant)*4+int(narrow)*8);
    const auto type=structural?GGML_TYPE_IDXEXEC_STRUCT32:GGML_TYPE_IDXEXEC_MASK32;
    ggml_init_params ip{};ip.mem_size=2*1024*1024;ip.no_alloc=true;
    auto *ctx=ggml_init(ip);CHECK(ctx);
    auto *w=ggml_new_tensor_3d(ctx,type,K,N,experts);
    auto *a=ggml_new_tensor_3d(ctx,prequant?GGML_TYPE_Q8_K:GGML_TYPE_F32,K,na1,tokens);
    auto *ids=routed?ggml_new_tensor_2d(ctx,GGML_TYPE_I32,topk,tokens):nullptr;
    auto *out=routed?ggml_mul_mat_id(ctx,w,a,ids):ggml_mul_mat(ctx,w,a);
    auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);
    CHECK(ggml_backend_supports_op(be,out));
    auto *buffer=ggml_backend_alloc_ctx_tensors(ctx,be);CHECK(buffer);
    CHECK(ggml_backend_supports_op(be,out));
    const size_t code_size=size_t(experts)*T*B*2048,scale_count=size_t(experts)*T*B*32;
    std::vector<uint8_t> wb(code_size+scale_count*2);std::vector<uint16_t> hs(scale_count);
    constexpr uint16_t scale_bits[]={0x3c00,0x3800,0x3400,0x0001,0x8001};
    constexpr float scale_values[]={1.f,.5f,.25f,0x1p-24f,-0x1p-24f};
    for(size_t j=0;j<code_size;++j){if(structural)wb[j]=rng()%32;else{unsigned c=0;for(int z=0;z<4;++z){int v=rng()%3;if(v==1)c|=1u<<z;if(v==2)c|=16u<<z;}wb[j]=uint8_t(c);}}
    if(!structural)for(size_t j=0;j<code_size;j+=32){wb[j]=0xf0;wb[j+1]=0x0f;wb[j+2]=0;}
    for(size_t j=0;j<scale_count;++j)hs[j]=scale_bits[j%5];
    std::memcpy(wb.data()+code_size,hs.data(),scale_count*2);CHECK(ggml_nbytes(w)==wb.size());
    std::vector<int8_t> q(size_t(rows)*K);std::vector<float> d(size_t(rows)*B),xf(size_t(rows)*K);
    std::vector<uint8_t> aq(size_t(rows)*B*292);std::vector<int32_t> route(size_t(topk)*tokens);
    for(size_t b=0;b<size_t(rows)*B;++b){
        d[b]=(b&1?-1.f:1.f)*.03125f;
        for(int j=0;j<256;++j){int v=narrow?int(rng()%21)-10:(prequant?int(rng()%256)-128:int(rng()%253)-126);
            if(j==0)v=prequant?-128:-127; // unique max for F32 -> same signed d
            if(extreme&&prequant&&b%B==0)v=-128;
            if(extreme&&prequant&&b%B==1)v=127;
            q[b*256+j]=int8_t(v);xf[b*256+j]=float(v)*d[b];}
        auto *p=aq.data()+b*292;std::memcpy(p,&d[b],4);std::memcpy(p+4,q.data()+b*256,256);
        for(int g=0;g<16;++g){int16_t sum=0;for(int j=0;j<16;++j)sum+=q[b*256+g*16+j];std::memcpy(p+260+g*2,&sum,2);}
    }
    for(int t=0;t<tokens;++t)for(int j=0;j<topk;++j)route[t*topk+j]=(t+j)%experts;
    ggml_backend_tensor_set(w,wb.data(),0,wb.size());
    if(prequant)ggml_backend_tensor_set(a,aq.data(),0,aq.size());else ggml_backend_tensor_set(a,xf.data(),0,xf.size()*4);
    if(routed)ggml_backend_tensor_set(ids,route.data(),0,route.size()*4);
    std::vector<float> expected(size_t(outputs)*N),got(expected.size());
    for(int r=0;r<outputs;++r){const int e=routed?route[r]:(r/na1)/(tokens/experts),ar=routed?(r/topk)*na1+(r%topk)%na1:r;
      for(int n=0;n<N;++n){float z=0;size_t ti=size_t(e)*T+n/32;for(int b=0;b<B;++b){int sum=0;const auto *av=q.data()+(size_t(ar)*B+b)*256;
        for(int g=0;g<64;++g){unsigned c=wb[(ti*B+b)*2048+g*32+n%32];int nz=0;for(int j=0;j<4;++j){int wv=0;int ai=4*g+j;
            if(structural){ai=(g/16)*64+g%16+j*16;if(j!=int((c&15)>>2)){wv=nz==0||!(c&(1u<<(2-nz)))?1:-1;if(c&16)wv=-wv;++nz;}}
            else wv=int((c>>j)&1)-int((c>>(j+4))&1);
            sum+=wv*int(av[ai]);}}
        z=std::fma(float(sum)*d[size_t(ar)*B+b],scale_values[((ti*B+b)*32+n%32)%5],z);}
        expected[size_t(r)*N+n]=z;}}
    for(int attempt=0;attempt<(set_ref?3:2);++attempt){
        if(set_ref)set_ref(be,attempt==2);
        CHECK(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out,got.data(),0,got.size()*4);
        for(size_t j=0;j<got.size();++j)if(std::memcmp(&expected[j],&got[j],4)){std::fprintf(stderr,"Mismatch r=%zu n=%zu expected=%.9g got=%.9g ref=%d\n",j/size_t(N),j%size_t(N),expected[j],got[j],attempt==2);std::exit(1);}
    }
    if(set_ref)set_ref(be,false);
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
    std::printf("PASS %s %s %s K=%d N=%d tokens=%d experts=%d narrow=%d extreme=%d\n",structural?"Struct32":"Mask32",routed?"MMID":"MM",prequant?"Q8_K":"F32",K,N,tokens,experts,int(narrow),int(extreme));
}
// Exercise the new scale policies through the actual GGML graph, including
// multiple experts, output tails, K tails, prequantized Q8_K, F32 and ref mode.
static void run_scaled(ggml_backend_t be,int g,int K,bool routed,bool prequant,SetRef set_ref){
    const int N=33,E=2,M=4,A=1,R=routed?2*M:M,T=2,B=(K+255)/256;
    auto type=g==0?GGML_TYPE_IDXEXEC_MASK32_F32T:g==16?GGML_TYPE_IDXEXEC_MASK32_S16:g==32?GGML_TYPE_IDXEXEC_MASK32_S32:g==64?GGML_TYPE_IDXEXEC_MASK32_S64:GGML_TYPE_IDXEXEC_MASK32_S128;
    ggml_init_params ip{};ip.mem_size=2*1024*1024;ip.no_alloc=true;
    auto *ctx=ggml_init(ip);CHECK(ctx);
    auto *w=ggml_new_tensor_3d(ctx,type,K,N,E);
    auto *a=ggml_new_tensor_3d(ctx,prequant?GGML_TYPE_Q8_K:GGML_TYPE_F32,K,A,M);
    auto *ids=routed?ggml_new_tensor_2d(ctx,GGML_TYPE_I32,2,M):nullptr;
    auto *out=routed?ggml_mul_mat_id(ctx,w,a,ids):ggml_mul_mat(ctx,w,a);
    auto *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);CHECK(ggml_backend_supports_op(be,out));
    auto *buffer=ggml_backend_alloc_ctx_tensors(ctx,be);CHECK(buffer);
    const size_t codes=size_t(E)*T*K*8,ns=g?size_t(E)*T*(K/g)*32:0;
    std::vector<uint8_t> wb(codes+(g?ns*2:4));std::vector<uint16_t> hs(ns);
    constexpr uint16_t bits[]={0x3c00,0x3800,0x3400,0x0001,0x8001};
    constexpr float scales[]={1.f,.5f,.25f,0x1p-24f,-0x1p-24f};
    const float tensor_scale=.1f;
    std::mt19937 rng(5421+K+g);
    for(size_t i=0;i<codes;++i){uint8_t c=0;for(int j=0;j<4;++j){int v=rng()%3;if(v==1)c|=1u<<j;if(v==2)c|=16u<<j;}wb[i]=c;}
    for(size_t i=0;i<ns;++i)hs[i]=bits[i%5];
    if(g)std::memcpy(wb.data()+codes,hs.data(),ns*2);else std::memcpy(wb.data()+codes,&tensor_scale,4);
    CHECK(ggml_nbytes(w)==wb.size());CHECK(ggml_validate_row_data(type,wb.data(),wb.size()));
    std::vector<float> xf(size_t(M)*K),d(size_t(M)*B);std::vector<int8_t> q(size_t(M)*K);
    std::vector<uint8_t> aq(size_t(M)*B*292);std::vector<int32_t> routes(size_t(M)*2);
    for(int t=0;t<M;++t)for(int b=0;b<B;++b){size_t off=size_t(t)*K+b*256;const int valid=std::min(256,K-b*256);d[t*B+b]=.03125f;
        for(int i=0;i<valid;++i){int v=i%32==0?-127:int(rng()%253)-126;if(prequant&&b==0&&i==0)v=-128;q[off+i]=int8_t(v);xf[off+i]=float(v)*d[t*B+b];}
        if(prequant){CHECK(valid==256);auto*p=aq.data()+(t*B+b)*292;std::memcpy(p,&d[t*B+b],4);std::memcpy(p+4,q.data()+off,256);for(int j=0;j<16;++j){int16_t sum=0;for(int i=0;i<16;++i)sum+=q[off+j*16+i];std::memcpy(p+260+j*2,&sum,2);}}
    }
    for(int t=0;t<M;++t){routes[t*2]=t%E;routes[t*2+1]=(t+1)%E;}
    ggml_backend_tensor_set(w,wb.data(),0,wb.size());if(prequant)ggml_backend_tensor_set(a,aq.data(),0,aq.size());else ggml_backend_tensor_set(a,xf.data(),0,xf.size()*4);
    if(routed)ggml_backend_tensor_set(ids,routes.data(),0,routes.size()*4);
    std::vector<float> expect(size_t(R)*N),got(expect.size());
    for(int r=0;r<R;++r){const int t=routed?r/2:r,e=routed?routes[r]:t/(M/E);
        for(int n=0;n<N;++n){size_t ti=size_t(e)*T+n/32;float y=0;
            if(g==0){
                // F32T is the legacy token-Q8 contract: use one activation
                // scale for K, FMA each 32-input integer dot into one partial,
                // then apply the tensor-wide FP32 weight scale once.
                float partial=0.0f;
                for(int ag=0;ag<(K+31)/32;++ag){int sum=0;const int begin=ag*32,end=std::min(K,begin+32);
                    for(int x=begin;x<end;++x){uint8_t c=wb[(ti*(K/4)+x/4)*32+n%32];sum+=q[t*K+x]*(int((c>>(x%4))&1)-int((c>>(x%4+4))&1));}
                    partial=std::fma(float(sum),d[t*B],partial);
                }
                y=std::fma(partial,tensor_scale,0.0f);
                expect[size_t(r)*N+n]=y;
                continue;
            }
            if(g==64){
                for(int wg=0;wg<K;wg+=64){float subtotal=0.0f;
                    for(int ag=wg;ag<wg+64;ag+=32){int dot=0;for(int x=ag;x<ag+32;++x){uint8_t c=wb[(ti*(K/4)+x/4)*32+n%32];dot+=q[t*K+x]*(int((c>>(x%4))&1)-int((c>>(x%4+4))&1));}
                        subtotal=add_no_fma(subtotal,mul_no_fma(.03125f,float(dot)));}
                    const float ws=scales[((ti*(K/g)+wg/g)*32+n%32)%5];
                    y=add_no_fma(y,mul_no_fma(ws,subtotal));
                }
                expect[size_t(r)*N+n]=y;
                continue;
            }
            if(g==128){
                float lanes[8]={};
                for(int wg=0;wg<K;wg+=128){int sums[8]={};
                    if(K%256==0){
                        for(int x=0;x<128;++x){const int k=wg+x;uint8_t c=wb[(ti*(K/4)+k/4)*32+n%32];const int trit=int((c>>(k%4))&1)-int((c>>(k%4+4))&1);const unsigned local=unsigned(x)%32u;const unsigned lane=2u*(local%4u)+local/16u;sums[lane]+=trit*q[t*K+k];}
                        const float scale=scales[((ti*(K/g)+wg/g)*32+n%32)%5]*d[t*B+(wg/256)];
                        for(int lane=0;lane<8;++lane)lanes[lane]=std::fma(float(sums[lane]),scale,lanes[lane]);
                    }else{
                        float partial[8]={};
                        for(int sub=0;sub<4;++sub){int sub_sums[8]={};
                            for(int x=0;x<32;++x){const int k=wg+sub*32+x;uint8_t c=wb[(ti*(K/4)+k/4)*32+n%32];const int trit=int((c>>(k%4))&1)-int((c>>(k%4+4))&1);const unsigned lane=2u*(unsigned(x)%4u)+unsigned(x)/16u;sub_sums[lane]+=trit*q[t*K+k];}
                            for(int lane=0;lane<8;++lane)partial[lane]=std::fma(.03125f,float(sub_sums[lane]),partial[lane]);
                        }
                        const float ws=scales[((ti*(K/g)+wg/g)*32+n%32)%5];
                        for(int lane=0;lane<8;++lane)lanes[lane]=std::fma(ws,partial[lane],lanes[lane]);
                    }
                }
                y=hsum8_ref(lanes);expect[size_t(r)*N+n]=y;
                continue;
            }
            for(int b=0;b<B;++b){int count=std::min(256,K-b*256),step=g?g:count;for(int z=0;z<count;z+=step){int sum=0;
                for(int i=z;i<z+step;++i){int x=b*256+i;uint8_t c=wb[(ti*(K/4)+x/4)*32+n%32];sum+=q[t*K+x]*(int((c>>(x%4))&1)-int((c>>(x%4+4))&1));}
                float s=g?scales[((ti*(K/g)+(b*256+z)/g)*32+n%32)%5]:tensor_scale;
                y=std::fma(float(sum)*d[t*B+b],s,y);
            }}expect[size_t(r)*N+n]=y;
        }
    }
    for(bool use_ref:{false,true}){set_ref(be,use_ref);CHECK(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);ggml_backend_tensor_get(out,got.data(),0,got.size()*4);CHECK(!std::memcmp(expect.data(),got.data(),got.size()*4));}
    set_ref(be,false);ggml_backend_buffer_free(buffer);ggml_free(ctx);std::printf("PASS scaled g=%d K=%d routed=%d prequant=%d\n",g,K,int(routed),int(prequant));
}

int main(int argc,char **argv){
    const char*name=argc==2?argv[1]:"CPU";CHECK(argc<=2);
    const bool cpu=std::strcmp(name,"CPU")==0;
    ggml_backend_t be=nullptr;
    ggml_backend_reg_t reg=nullptr;
    if(cpu){
        be=ggml_backend_cpu_init();
    }else{
        ggml_backend_load_all();
        auto dev=ggml_backend_dev_by_name(name);
        CHECK(dev);be=ggml_backend_dev_init(dev,nullptr);CHECK(be);
        reg=ggml_backend_dev_backend_reg(dev);
    }
    CHECK(be);
    auto threads=cpu?ggml_backend_cpu_set_n_threads:
        reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    auto ref=cpu?ggml_backend_cpu_set_use_ref:
        reinterpret_cast<SetRef>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_set_use_ref"));
    auto phase=cpu?ggml_backend_cpu_set_execution_phase:
        reinterpret_cast<SetPhase>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_set_execution_phase"));
    if(cpu)CHECK(threads&&ref&&phase);
    for(int nt:{1,4}){if(!cpu&&nt==4)break;if(cpu)threads(be,nt);
      if(cpu){phase(be,0);for(int g:{0,16,32,64,128})for(bool routed:{false,true}){
        run_scaled(be,g,g==64?192:g==128?384:384,routed,false,ref);
        if(g!=0&&g!=64)run_scaled(be,g,512,routed,true,ref);
      }}
      for(bool s:{false,true})for(bool q:{false,true}){
        if(cpu){phase(be,2);}
        run(be,s,false,q,256,33,1,1,1,1,false,q,ref);
        if(cpu){phase(be,1);}
        run(be,s,false,q,512,129,4,2,3,1,true,false,ref);
        run(be,s,false,q,512,129,1,1,8,1,true,false,ref);
        run(be,s,true,q,512,97,5,4,2,4,false,q,ref);
      }
    }
    ggml_backend_free(be);return 0;
}
