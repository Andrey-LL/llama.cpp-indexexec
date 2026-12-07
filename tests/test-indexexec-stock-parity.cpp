// Compare the native Mask32 graph with the actual GGML CPU vec_dot callbacks
// for the source formats that provide a stock implementation.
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
#include <vector>

extern "C" void ggml_vec_dot_pq2_0_q8_0(int n, float * s, size_t bs,
        const void * x, size_t bx, const void * y, size_t by, int nrc);

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Contract {
    const char * name;
    ggml_type source;
    ggml_type target;
    size_t group;
    size_t source_block_bytes;
    size_t source_scale_offset;
};

static uint16_t get_scale_bits(const Contract & c, const uint8_t * row, size_t k) {
    const size_t block = k / c.group;
    uint16_t bits = 0;
    std::memcpy(&bits, row + block*c.source_block_bytes + c.source_scale_offset, sizeof(bits));
    return bits;
}

static std::vector<uint8_t> make_mask32(const Contract & c, const uint8_t * source,
        int64_t k, int64_t n, size_t source_row_bytes) {
    const size_t tiles = (size_t(n)+31)/32;
    const size_t quartets = size_t(k)/4;
    const size_t groups = size_t(k)/c.group;
    const size_t code_bytes = tiles*size_t(k)*8;
    std::vector<uint8_t> result(code_bytes + tiles*groups*64, 0);
    std::vector<float> decoded(static_cast<size_t>(k));
    const auto * src_traits = ggml_get_type_traits(c.source);
    CHECK(src_traits && src_traits->to_float);
    for (int64_t out=0; out<n; ++out) {
        const uint8_t * row=source+size_t(out)*source_row_bytes;
        src_traits->to_float(row,decoded.data(),k);
        const size_t tile=size_t(out)/32,lane=size_t(out)%32;
        for (size_t x=0;x<size_t(k);++x) {
            const uint16_t scale_bits=get_scale_bits(c,row,(x/c.group)*c.group);
            const float scale=ggml_fp16_to_fp32(scale_bits);
            CHECK(scale>0.0f);
            const int trit=int(std::lrint(decoded[x]/scale));
            CHECK(trit>=-1&&trit<=1&&decoded[x]==float(trit)*scale);
            const size_t q=x/4, bit=x%4;
            const size_t off=(tile*quartets+q)*32+lane;
            if (trit > 0) result[off] |= uint8_t(1u<<bit);
            if (trit < 0) result[off] |= uint8_t(1u<<(bit+4));
        }
        for (size_t g=0;g<groups;++g) {
            const uint16_t bits=get_scale_bits(c,row,g*c.group);
            const size_t off=code_bytes+(tile*groups+g)*64+lane*2;
            std::memcpy(result.data()+off,&bits,sizeof(bits));
        }
    }
    return result;
}

static void run_contract(ggml_backend_t backend, const Contract & c, int64_t k,
        bool pq2_hoist, bool f32_input=false) {
    constexpr int64_t n=33;
    const size_t row_bytes=ggml_row_size(c.source,k);
    CHECK(row_bytes>0 && k%int64_t(c.group)==0);
    const auto * cpu_traits=ggml_get_type_traits_cpu(c.source);
    CHECK(cpu_traits && cpu_traits->from_float && cpu_traits->vec_dot);

    std::vector<uint8_t> source_weights(size_t(n)*row_bytes);
    std::vector<float> original(size_t(n)*size_t(k));
    for (int64_t out=0;out<n;++out) {
        float * row=original.data()+size_t(out)*size_t(k);
        for (int64_t x=0;x<k;++x) {
            const int v=int((size_t(x)*7+size_t(out)*3+size_t(x/17))%3)-1;
            static constexpr float scales[]={0.1f,0.33325f,0.75f,1.5f};
            row[x]=float(v)*scales[(size_t(out)+size_t(x)/c.group)%4];
        }
        cpu_traits->from_float(row,source_weights.data()+size_t(out)*row_bytes,k);
    }

    const auto target_weights=make_mask32(c,source_weights.data(),k,n,row_bytes);
    ggml_init_params ip{};
    ip.mem_size=4*1024*1024;
    ip.no_alloc=true;
    ggml_context * ctx=ggml_init(ip);
    CHECK(ctx);
    ggml_tensor * src=ggml_new_tensor_2d(ctx,c.source,k,n);
    ggml_tensor * dst=ggml_new_tensor_2d(ctx,c.target,k,n);
    const bool q8k = c.source==GGML_TYPE_TQ1_0 || c.source==GGML_TYPE_TQ2_0 ||
            (c.source==GGML_TYPE_PQ2_0 && k%256==0);
    const ggml_type activation_type = (f32_input || pq2_hoist) ? GGML_TYPE_F32 :
            q8k ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    const ggml_type q8_type = q8k ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    ggml_tensor * activation=ggml_new_tensor_2d(ctx,activation_type,k,1);
    ggml_tensor * activation_quantized=ggml_new_tensor_2d(ctx,q8_type,k,1);
    ggml_tensor * out_src=ggml_mul_mat(ctx,src,activation);
    ggml_tensor * out_dst=ggml_mul_mat(ctx,dst,activation);
    ggml_tensor * out_src_q8=ggml_mul_mat(ctx,src,activation_quantized);
    ggml_tensor * out_dst_q8=ggml_mul_mat(ctx,dst,activation_quantized);
    ggml_cgraph * graph_src=ggml_new_graph(ctx);
    ggml_cgraph * graph_dst=ggml_new_graph(ctx);
    ggml_cgraph * graph_src_q8=ggml_new_graph(ctx);
    ggml_cgraph * graph_dst_q8=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph_src,out_src);
    ggml_build_forward_expand(graph_dst,out_dst);
    ggml_build_forward_expand(graph_src_q8,out_src_q8);
    ggml_build_forward_expand(graph_dst_q8,out_dst_q8);
    const bool source_graph_supported = ggml_backend_supports_op(backend,out_src);
    CHECK(ggml_backend_supports_op(backend,out_dst));
    const bool source_q8_graph_supported = ggml_backend_supports_op(backend,out_src_q8);
    CHECK(ggml_backend_supports_op(backend,out_dst_q8));
    ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    CHECK(buffer);

    std::vector<float> x(static_cast<size_t>(k));
    for (int64_t i=0;i<k;++i) {
        const int v=int((size_t(i)*29+size_t(i/11)*7)%503)-251;
        x[size_t(i)]=float(v)*0.00317f;
    }
    ggml_backend_tensor_set(src,source_weights.data(),0,source_weights.size());
    ggml_backend_tensor_set(dst,target_weights.data(),0,target_weights.size());
    std::vector<uint8_t> activation_q;
    if (activation_type==GGML_TYPE_F32) {
        ggml_backend_tensor_set(activation,x.data(),0,x.size()*sizeof(float));
    } else {
        const size_t a_bytes=ggml_row_size(activation_type,k);
        activation_q.resize(a_bytes);
        if (activation_type==GGML_TYPE_Q8_K) {
            constexpr size_t q8k_block_bytes=292;
            for (size_t block=0;block<size_t(k)/256;++block) {
                uint8_t * p=activation_q.data()+block*q8k_block_bytes;
                const float d=1.0f;
                std::memcpy(p,&d,sizeof(d));
                const int8_t * qs=reinterpret_cast<const int8_t *>(p+4);
                int8_t * qwrite=reinterpret_cast<int8_t *>(p+4);
                for (int i=0;i<256;++i) qwrite[i]=int8_t(int((size_t(i)*37+block*11)%255)-127);
                int16_t * bsums=reinterpret_cast<int16_t *>(p+4+256);
                for (int i=0;i<16;++i) {int sum=0;for(int j=0;j<16;++j)sum+=qs[i*16+j];bsums[i]=int16_t(sum);}
            }
        } else {
            for (size_t block=0;block<size_t(k)/32;++block) {
                uint8_t * p=activation_q.data()+block*34;
                const uint16_t d=0x3c00;
                std::memcpy(p,&d,sizeof(d));
                int8_t * q=reinterpret_cast<int8_t *>(p+2);
                for(int i=0;i<32;++i)q[i]=int8_t(int((size_t(i+block*32)*37)%255)-127);
            }
        }
        ggml_backend_tensor_set(activation,activation_q.data(),0,activation_q.size());
    }

    std::vector<float> baseline(static_cast<size_t>(n));
    std::vector<float> actual(static_cast<size_t>(n));
    if (pq2_hoist) setenv("GGML_CPU_PQ2_Q8K_BASELINE_HOIST","1",1);
    else unsetenv("GGML_CPU_PQ2_Q8K_BASELINE_HOIST");
    if (source_graph_supported) {
        CHECK(ggml_backend_graph_compute(backend,graph_src)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out_src,baseline.data(),0,baseline.size()*sizeof(float));
    } else {
        CHECK(activation_type != GGML_TYPE_F32);
        ggml_vec_dot_t dot=cpu_traits->vec_dot;
        CHECK(dot);
        for (size_t out=0;out<baseline.size();++out) {
            ggml_vec_dot_t source_dot = dot;
            if (c.source==GGML_TYPE_PQ2_0 && activation_type==GGML_TYPE_Q8_0) {
                source_dot=ggml_vec_dot_pq2_0_q8_0;
            }
            source_dot(int(k),&baseline[out],sizeof(float),source_weights.data()+out*row_bytes,row_bytes,
                    activation_q.data(),activation_q.size(),1);
        }
    }
    unsetenv("GGML_CPU_PQ2_Q8K_BASELINE_HOIST");
    CHECK(ggml_backend_graph_compute(backend,graph_dst)==GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out_dst,actual.data(),0,actual.size()*sizeof(float));
    if (activation_type==GGML_TYPE_F32) {
        std::vector<uint8_t> quantized(ggml_row_size(q8_type,k));
        ggml_from_float_t quantizer=ggml_get_type_traits_cpu(q8_type)->from_float;
        CHECK(quantizer);
        quantizer(x.data(),quantized.data(),int(k));
        ggml_backend_tensor_set(activation_quantized,quantized.data(),0,quantized.size());

        std::vector<float> stock_q8(actual.size());
        std::vector<float> native_q8(actual.size());
        if (source_q8_graph_supported) {
            CHECK(ggml_backend_graph_compute(backend,graph_src_q8)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out_src_q8,stock_q8.data(),0,stock_q8.size()*sizeof(float));
        } else {
            ggml_vec_dot_t source_dot=cpu_traits->vec_dot;
            if (c.source==GGML_TYPE_PQ2_0 && q8_type==GGML_TYPE_Q8_0) source_dot=ggml_vec_dot_pq2_0_q8_0;
            CHECK(source_dot);
            for(size_t out=0;out<stock_q8.size();++out) source_dot(int(k),&stock_q8[out],sizeof(float),
                    source_weights.data()+out*row_bytes,row_bytes,quantized.data(),quantized.size(),1);
        }
        CHECK(ggml_backend_graph_compute(backend,graph_dst_q8)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out_dst_q8,native_q8.data(),0,native_q8.size()*sizeof(float));
        auto first_difference=[](const std::vector<float>& lhs,const std::vector<float>& rhs)->size_t {
            for(size_t i=0;i<lhs.size();++i) if(std::memcmp(&lhs[i],&rhs[i],sizeof(float))!=0) return i;
            return lhs.size();
        };
        const size_t stock_quant_diff=first_difference(baseline,stock_q8);
        const size_t native_quant_diff=first_difference(actual,native_q8);
        const size_t q8_parity_diff=first_difference(stock_q8,native_q8);
        CHECK(stock_quant_diff==baseline.size());
        CHECK(native_quant_diff==actual.size());
        CHECK(q8_parity_diff==actual.size());
    }
    for (size_t i=0;i<actual.size();++i) {
        if (std::memcmp(&baseline[i],&actual[i],sizeof(float))!=0) {
            uint32_t stock_bits=0,native_bits=0;
            std::memcpy(&stock_bits,&baseline[i],sizeof(stock_bits));
            std::memcpy(&native_bits,&actual[i],sizeof(native_bits));
            std::fprintf(stderr,"PARITY FAIL %s K=%lld hoist=%d out=%zu stock=%.9g native=%.9g bits=%08x/%08x\n",
                    c.name,(long long)k,int(pq2_hoist),i,baseline[i],actual[i],
                    stock_bits,native_bits);
            std::exit(1);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::printf("PASS source-stock-parity %s K=%lld hoist=%d stock=%s\n",c.name,(long long)k,int(pq2_hoist),
            source_graph_supported?"graph":"vec_dot");
}

static void run_custom_contract(ggml_backend_t backend, ggml_type weight_type,
        ggml_type activation_type, const char * name) {
    constexpr int64_t k = 512;
    constexpr int64_t n = 33;
    constexpr size_t weight_group = 256;
    constexpr size_t activation_group = 32;
    const size_t tiles = (size_t(n) + 31) / 32;
    const size_t code_bytes = tiles * size_t(k) * 8;
    const size_t scale_groups = size_t(k) / weight_group;
    std::vector<uint8_t> weights(code_bytes + tiles * scale_groups * 64, 0);
    std::vector<uint16_t> scale_bits(size_t(n) * scale_groups);
    const uint16_t scale_values[] = {0x3800, 0x3c00, 0x3a00, 0x3400};

    for (int64_t out = 0; out < n; ++out) {
        const size_t tile = size_t(out) / 32;
        const size_t lane = size_t(out) % 32;
        for (size_t group = 0; group < scale_groups; ++group) {
            const uint16_t bits = weight_type == GGML_TYPE_IDXEXEC_MASK32_TOKEN_Q8
                    ? uint16_t(0x3c00)
                    : scale_values[(size_t(out) + group) % 4];
            scale_bits[size_t(out) * scale_groups + group] = bits;
            const size_t scale_offset = code_bytes + (tile * scale_groups + group) * 64 + lane * 2;
            std::memcpy(weights.data() + scale_offset, &bits, sizeof(bits));
        }
        for (size_t x = 0; x < size_t(k); ++x) {
            const int trit = int((x * 7 + size_t(out) * 3 + x / 19) % 3) - 1;
            const size_t quartet = x / 4;
            const size_t bit = x % 4;
            const size_t offset = (tile * (size_t(k) / 4) + quartet) * 32 + lane;
            if (trit > 0) weights[offset] |= uint8_t(1u << bit);
            if (trit < 0) weights[offset] |= uint8_t(1u << (bit + 4));
        }
    }

    std::vector<uint8_t> activation(ggml_row_size(activation_type, k));
    std::vector<int8_t> activation_codes(static_cast<size_t>(k));
    std::vector<float> activation_scales(size_t(k) / activation_group);
    if (activation_type == GGML_TYPE_Q8_0) {
        for (size_t group = 0; group < size_t(k) / activation_group; ++group) {
            const uint16_t bits = group % 2 == 0 ? uint16_t(0x2800) : uint16_t(0x2400);
            const size_t offset = group * 34;
            std::memcpy(activation.data() + offset, &bits, sizeof(bits));
            activation_scales[group] = ggml_fp16_to_fp32(bits);
            for (size_t x = 0; x < activation_group; ++x) {
                const int code = int((group * 31 + x * 17) % 255) - 127;
                activation_codes[group * activation_group + x] = int8_t(code);
                activation[offset + 2 + x] = uint8_t(int8_t(code));
            }
        }
    } else {
        CHECK(activation_type == GGML_TYPE_F32);
        const float token_scale = 1.0f / 128.0f;
        std::vector<float> input(static_cast<size_t>(k));
        for (size_t x = 0; x < size_t(k); ++x) {
            const int code = x == 0 ? -127 : int((x * 17) % 253) - 126;
            activation_codes[x] = int8_t(code);
            input[x] = float(code) * token_scale;
        }
        activation_scales.assign(size_t(k) / activation_group, token_scale);
        // The F32 graph input is retained below; the target performs token-Q8 preparation.
        activation.resize(input.size() * sizeof(float));
        std::memcpy(activation.data(), input.data(), activation.size());
    }

    ggml_init_params params{};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, weight_type, k, n);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, activation_type, k, 1);
    ggml_tensor * out = ggml_mul_mat(ctx, w, a);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    CHECK(ggml_backend_supports_op(backend, out));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buffer);
    CHECK(ggml_nbytes(w) == weights.size());
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    ggml_backend_tensor_set(a, activation.data(), 0, activation.size());
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(static_cast<size_t>(n));
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));

    std::vector<float> expected(size_t(n), 0.0f);
    for (size_t out_index = 0; out_index < size_t(n); ++out_index) {
        const size_t tile = out_index / 32;
        const size_t lane = out_index % 32;
        for (size_t group = 0; group < scale_groups; ++group) {
            float partial = 0.0f;
            for (size_t ag = group * (weight_group / activation_group);
                 ag < (group + 1) * (weight_group / activation_group); ++ag) {
                int32_t dot = 0;
                for (size_t j = 0; j < activation_group; ++j) {
                    const size_t x = ag * activation_group + j;
                    const size_t offset = (tile * (size_t(k) / 4) + x / 4) * 32 + lane;
                    const uint8_t code = weights[offset];
                    const int trit = int((code >> (x % 4)) & 1) -
                            int((code >> (x % 4 + 4)) & 1);
                    dot += trit * int(activation_codes[x]);
                }
                partial = std::fma(float(dot), activation_scales[ag], partial);
            }
            const float ws = ggml_fp16_to_fp32(scale_bits[out_index * scale_groups + group]);
            expected[out_index] = std::fma(partial, ws, expected[out_index]);
        }
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0) {
            uint32_t expected_bits = 0, actual_bits = 0;
            std::memcpy(&expected_bits, &expected[i], sizeof(expected_bits));
            std::memcpy(&actual_bits, &actual[i], sizeof(actual_bits));
            std::fprintf(stderr, "CUSTOM CONTRACT FAIL %s out=%zu expected=%08x actual=%08x\n",
                    name, i, expected_bits, actual_bits);
            std::exit(1);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::printf("PASS custom-source-contract %s K=%lld\n", name, (long long)k);
}

int main() {
    setenv("GGML_CPU_INDEXEXEC_ACT_PREFILL","q8",1);
    setenv("GGML_CPU_INDEXEXEC_ACT_DECODE","q8",1);
    setenv("GGML_CPU_INDEXEXEC_Q8_PREPARE_AVX2","0",1);
    ggml_backend_load_all();
    ggml_backend_dev_t dev=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(dev);
    ggml_backend_t backend=ggml_backend_dev_init(dev,nullptr);
    CHECK(backend);
    ggml_backend_cpu_set_n_threads(backend,1);
    ggml_backend_cpu_set_execution_phase(backend,GGML_CPU_EXECUTION_PHASE_NONE);

    const Contract tq1{"TQ1_0",GGML_TYPE_TQ1_0,GGML_TYPE_IDXEXEC_MASK32_TQ12_Q8_K,256,54,52};
    const Contract tq2{"TQ2_0",GGML_TYPE_TQ2_0,GGML_TYPE_IDXEXEC_MASK32_TQ12_Q8_K,256,66,64};
    const Contract q2 {"Q2_0",GGML_TYPE_Q2_0,GGML_TYPE_IDXEXEC_MASK32_S64,64,18,0};
    const Contract pq2{"PQ2_0",GGML_TYPE_PQ2_0,GGML_TYPE_IDXEXEC_MASK32_S128,128,34,0};
    const Contract ptq1{"PTQ1_0",GGML_TYPE_PTQ1_0,GGML_TYPE_IDXEXEC_MASK32_S128_Q8_0,128,28,26};
    run_contract(backend,tq1,256,false);
    run_contract(backend,tq1,512,false);
    run_contract(backend,tq2,512,false);
    run_contract(backend,q2,256,false);
    run_contract(backend,pq2,128,false);  // source PQ2_0 uses Q8_0 for non-256 K
    run_contract(backend,pq2,256,false);  // source PQ2_0 uses Q8_K for full blocks
    run_contract(backend,pq2,256,true);   // author Q8_K precomputed baseline path
    run_contract(backend,pq2,384,false);  // Q8_0 selection when K is not 256-aligned
    run_contract(backend,ptq1,384,false);
    run_contract(backend,tq1,256,false,true);
    run_contract(backend,tq1,512,false,true);
    run_contract(backend,tq2,512,false,true);
    run_contract(backend,q2,256,false,true);
    run_contract(backend,pq2,128,false,true);
    run_contract(backend,pq2,256,false,true);
    run_contract(backend,pq2,384,false,true);
    run_contract(backend,ptq1,384,false,true);
    run_custom_contract(backend,GGML_TYPE_IDXEXEC_MASK32_TOKEN_Q8,GGML_TYPE_F32,"I2_V_4 token-Q8");
    run_custom_contract(backend,GGML_TYPE_IDXEXEC_MASK32_Q8_0,GGML_TYPE_Q8_0,"Pair-v6 Q8_0");
    ggml_backend_free(backend);
    return 0;
}
