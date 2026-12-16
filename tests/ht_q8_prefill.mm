// Synthetic Q8 prefill, with odd byte offsets for both weights and affine tables.
#include <array>
#include <cstdlib>
#define main ht_dense_fixture_main
#include "ht_branches.mm"
#undef main

int main() {
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        check(dev!=nil,"device");
        auto queue=[dev newCommandQueue];
        q4m::HtBranches a,b,c;
        unsetenv("LUNAMICA_Q8_REG");
        unsetenv("LUNAMICA_Q8_PREFILL");
        a.init(dev);
        setenv("LUNAMICA_Q8_PREFILL","1",1);
        b.init(dev);
        setenv("LUNAMICA_Q8_REG","1",1);
        c.init(dev);
        unsetenv("LUNAMICA_Q8_REG");
        check(!b.use_q8_registers(8,2048,32,false) && c.use_q8_registers(8,128,32,false) &&
              !c.use_q8_registers(8,127,32,false) && !c.use_q8_registers(8,129,33,false) &&
              !c.use_q8_registers(8,128,64,true) && !c.use_q8_registers(6,128,64,false) &&
              !c.use_q8_registers(16,128,64,false), "Q8 register dispatch guard");
        unsetenv("LUNAMICA_Q8_PREFILL");
        check(!a.use_q8_prefill(8,64,32,false) && b.use_q8_prefill(8,64,32,false),"configuration");
        check(!b.use_q8_prefill(6,64,32,false) && !b.use_q8_prefill(16,64,32,false) &&
              !b.use_q8_prefill(8,63,32,false) && !b.use_q8_prefill(8,64,33,false) &&
              !b.use_q8_prefill(8,64,32,true),"Q8 dispatch guard");
        for(uint32_t r:{32u,63u,64u,65u,127u,128u,129u}) {
            trial(dev,queue,b,8,r,64,192,false,false,3);
            trial(dev,queue,b,8,r,32,64,false,false,1);
            trial(dev,queue,c,8,r,64,192,false,false,3);
            trial(dev,queue,c,8,r,32,64,false,false,1);
        }
        trial(dev,queue,b,8,64,64,128,true,false,1);
        trial(dev,queue,b,8,64,64,128,true,true,1);
        auto make=[&](size_t n) {
            auto r=[dev newBufferWithLength:n+16 options:MTLResourceStorageModeShared];
            check(r!=nil,"buffer");
            return r;
        };
        for(auto shape : {std::array<uint32_t,3>{2048,2048,2048}, {2048,8192,2048},
                          {2048,4096,2048},{2048,2048,4096},{129,96,192},{63,32,64},
                          {64,32,64},{65,33,128},{513,32,2048},{193,128,256},{127,128,64},{128,128,64},{256,2048,2048}}) @autoreleasepool {
            const auto [m,n,k]=shape;
            Matrix w{{},{},{},n,k,0,8};
            w.w={make(n*k),1,n*k,nullptr,mi::DType::U32,{n,k/4}};
            w.s={make(n*k/32),3,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
            w.b={make(n*k/32),1,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
            auto bytes=[](const mi::TensorView& t) {return static_cast<uint8_t*>([(id<MTLBuffer>)t.buffer contents])+t.offset;};
            auto codes=bytes(w.w), scales=bytes(w.s), offsets=bytes(w.b);
            for(uint32_t i=0;i<n*k;++i) codes[i]=uint8_t(i*111+(i>>11)*19+(i>>5)*13);
            for(uint32_t g=0;g<n*k/64;++g) {
                // Include less regular mantissas to expose rounding differences.
                const auto sc=bf(g%2 ? 0.0000193f*(37+g%239) : 0.00091f*(1+g%8));
                const auto bias=bf(g%2 ? -0.001213f*(42+(g*13)%337) : -0.125f*(1+g%5));
                std::memcpy(scales+g*2,&sc,2);std::memcpy(offsets+g*2,&bias,2);
            }
            auto x=make(m*k*2), y=make(m*n*4), ref=make(m*n*4);
            for(uint32_t i=0;i<m*k;++i)
                static_cast<__fp16*>(x.contents)[i]=(int((i*31+(i>>7))%511)-255)/
                    (i%3 ? (129.72f+0.517f*(i%127)) : 256.f);
            auto once=[&](auto& mat,id<MTLBuffer> out) {
                auto cb=[queue commandBuffer];
                auto enc=[cb computeCommandEncoder];
                mat.encode(enc,w,x,0,out,0,m);
                [enc endEncoding];[cb commit];[cb waitUntilCompleted];
                check(!cb.error,"GPU command");
                return 1000.*(cb.GPUEndTime-cb.GPUStartTime);
            };
            std::memset(y.contents,0xff,m*n*4);
            once(a,ref);once(b,y);
            for(uint32_t i=0;i<m*n;++i)
                check(std::isfinite(static_cast<float*>(y.contents)[i]),"missing output");
            check(!std::memcmp(ref.contents,y.contents,m*n*4),"dense bit mismatch");
            std::memset(y.contents,0xff,m*n*4);
            once(c,y);
            check(!std::memcmp(ref.contents,y.contents,m*n*4),"Q8 register bit mismatch");
            for(int j=0;j<4;++j) {
                double first,second;
                if(j==0 || j==3){first=once(a,ref);second=once(b,y);}
                else{second=once(b,y);first=once(a,ref);}
                std::printf("Q8 %u %u %u trial %d gpu_ms %.4f %.4f\n",m,n,k,j,first,second);
                if(j==0 || j==3){first=once(b,ref);second=once(c,y);}
                else{second=once(c,y);first=once(b,ref);}
                check(!std::memcmp(ref.contents,y.contents,m*n*4),"Q8 timed pair mismatch");
                std::printf("Q8-reg %u %u %u trial %d gpu_ms %.4f %.4f\n",m,n,k,j,first,second);
            }
        }
    }
    return 0;
}
