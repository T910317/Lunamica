// Exact Q8 single-row differential including unaligned scales, head and odd offsets.
#include <array>
#include <cstdlib>
#define main ht_vector_fixture_main
#include "ht_branches.mm"
#undef main

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        check(dev != nil, "device");
        auto queue = [dev newCommandQueue];
        q4m::HtBranches a,b;
        unsetenv("LUNAMICA_FAST_DECODE");
        a.init(dev);
        setenv("LUNAMICA_FAST_DECODE","1",1);
        b.init(dev);
        unsetenv("LUNAMICA_FAST_DECODE");
        check(!a.use_q8_decode(8,1,8192,2048,false) && b.use_q8_decode(8,1,8192,2048,false) &&
              !b.use_q8_decode(8,1,1024,2048,true) && !b.use_q8_decode(8,1,63,2048,false) &&
              !b.use_q8_decode(8,1,1024,192,false) && !b.use_q8_decode(8,2,1024,2048,false) &&
              !b.use_q8_decode(6,1,8192,2048,false) && !b.use_q8_decode(16,1,8192,2048,false),
              "single-row Q8 dispatch guard");
        for (uint32_t cols : {3u,4u,64u,65u,512u,640u}) {
            trial(dev,queue,b,8,1,cols,256,false,false,3);
            trial(dev,queue,b,8,1,cols,192,false,false,1);
            trial(dev,queue,b,8,1,cols,2048,true,false,1);
        }
        auto make = [&](size_t n) {
            auto out = [dev newBufferWithLength:n + 64 options:MTLResourceStorageModeShared];
            check(out != nil,"buffer");
            return out;
        };
        for (auto shape : {std::array<uint32_t,2>{8192,2048},{4096,2048},{2048,4096},{512,2048},{2048,512},{640,2048},{248320,2048}}) @autoreleasepool {
            const auto [n,k]=shape;
            const uint32_t count = n>20000 ? 1 : n*k<2000000 ? 48 : 12;
            Matrix w{{},{},{},n,k,0,8};
            w.w={make(n*k),1,n*k,nullptr,mi::DType::U32,{n,k/4}};
            w.s={make(n*k/32),3,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
            w.b={make(n*k/32),1,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
            auto bytes=[](const mi::TensorView& t) {return static_cast<uint8_t*>([(id<MTLBuffer>)t.buffer contents])+t.offset;};
            auto codes=bytes(w.w), scales=bytes(w.s), offsets=bytes(w.b);
            for(uint32_t i=0;i<n*k;++i) codes[i]=uint8_t(i*111u+(i>>11)*19u+(i>>5)*13u);
            for(uint32_t g=0;g<n*k/64;++g) {
                // Include less regular mantissas to expose rounding differences.
                const auto sc=bf(g%2 ? 0.0000193f*(37+g%239) : 0.00091f*(1+g%8));
                const auto bias=bf(g%2 ? -0.001213f*(42+(g*13)%337) : -0.125f*(1+g%5));
                std::memcpy(scales+g*2,&sc,2);std::memcpy(offsets+g*2,&bias,2);
            }
            auto x=make(k*2), y=make(n*4), ref=make(n*4);
            for(uint32_t i=0;i<k;++i)
                static_cast<__fp16*>(x.contents)[i+16]=(int((i*31+(i>>7))%511)-255)/
                    (i%3 ? (129.72f+0.517f*(i%127)) : 256.f);
            auto once=[&](auto& mat,id<MTLBuffer> out) {
                auto cb=[queue commandBuffer];
                auto enc=[cb computeCommandEncoder];
                for (uint32_t repeat=0; repeat<count; repeat++) {
                    mat.encode(enc,w,x,32,out,32,1);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc endEncoding];[cb commit];[cb waitUntilCompleted];
                check(!cb.error,"GPU command");
                return 1000.*(cb.GPUEndTime-cb.GPUStartTime)/count;
            };
            std::memset(y.contents,0xff,y.length);
            std::memset(ref.contents,0xff,ref.length);
            once(a,ref);once(b,y);
            for(uint32_t i=0;i<n;++i)
                check(std::isfinite(static_cast<float*>(y.contents)[8+i]),"missing output");
            check(!std::memcmp(ref.contents,y.contents,y.length),"decode bit mismatch");
            for(int j=0;j<6;++j) {
                double first,second;
                if(j%2==0){first=once(a,ref);second=once(b,y);}
                else{second=once(b,y);first=once(a,ref);}
                std::printf("Q8-vec %u %u trial %d gpu_ms %.6f %.6f\n",n,k,j,first,second);
            }
        }
    }
    return 0;
}
