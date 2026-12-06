// Public GGML backend integration test. No private CPU symbols, no repacking.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x);std::exit(1);}}while(0)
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
int main(int argc,char **argv){
    const char*name=argc==2?argv[1]:"CPU";CHECK(argc<=2);
    ggml_backend_load_all();
    const bool cpu=std::strcmp(name,"CPU")==0;
    auto dev=cpu?ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU):ggml_backend_dev_by_name(name);
    CHECK(dev);auto be=ggml_backend_dev_init(dev,nullptr);CHECK(be);auto reg=ggml_backend_dev_backend_reg(dev);
    auto threads=reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads"));
    auto ref=reinterpret_cast<SetRef>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_set_use_ref"));
    auto phase=reinterpret_cast<SetPhase>(ggml_backend_reg_get_proc_address(reg,"ggml_backend_cpu_set_execution_phase"));
    if(cpu)CHECK(threads&&ref&&phase);
    for(int nt:{1,4}){if(!cpu&&nt==4)break;if(cpu)threads(be,nt);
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
