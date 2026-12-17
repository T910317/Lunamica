// Paired BF16 gates in a mixed GDN input. Cover Q8+Q8+BF16+BF16, odd shard
// offsets, full FP32 intermediates, untouched padding and dispatch fallbacks.
#include <array>
#include <cstdlib>
#define main ht_gdn_fixture_main
#include "ht_branches.mm"
#undef main

int main() {
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        check(dev!=nil,"device");
        auto queue=[dev newCommandQueue];
        q4m::HtBranches base,mixed;
        setenv("LUNAMICA_FAST_DECODE","1",1);
        unsetenv("LUNAMICA_FAST_GDN");
        base.init(dev);
        setenv("LUNAMICA_FAST_GDN","1",1);
        mixed.init(dev);
        auto alloc=[&](size_t n) {
            auto t = [dev newBufferWithLength:n+32 options:MTLResourceStorageModeShared];
            check(t!=nil,"device memory");
            memset(t.contents,0xff,t.length);
            return t;
        };
        auto matrix=[&](uint32_t n, uint32_t bits, uint32_t bias) {
            const uint32_t k=2048;
            Matrix mat{{},{},{},n,k,0,bits};
            if (bits==8) {
                mat.w={alloc(n*k),3,n*k,nullptr,mi::DType::U32,{n,k/4}};
                mat.s={alloc(n*k/32),1,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
                mat.b={alloc(n*k/32),3,n*k/32,nullptr,mi::DType::BF16,{n,k/64}};
                auto codes=static_cast<uint8_t*>([(id<MTLBuffer>)mat.w.buffer contents])+3;
                for (uint32_t i=0;i<n*k;i++) codes[i]=uint8_t(i*119u+(i>>13)*9u+bias);
            } else {
                mat.w={alloc(n*k*2),3,n*k*2,nullptr,mi::DType::BF16,{n,k}};
            }
            for (auto* v:{&mat.w,&mat.s,&mat.b}) {
                if (!v->valid() || v->dtype!=mi::DType::BF16) continue;
                auto p=static_cast<uint8_t*>([(id<MTLBuffer>)v->buffer contents])+v->offset;
                for (uint32_t i=0;i<v->nbytes/2;++i) {
                    const auto h=bf(float(int((i*31u+bias)%47u)-19)/(912.731f+float(i%257)));
                    memcpy(p+2*i,&h,2);
                }
            }
            return mat;
        };
        struct Group {Matrix qkv,z,a,b;};
        Group w{matrix(8192,8,3),matrix(4096,8,59),matrix(32,16,4),matrix(32,16,5)};
        auto x=alloc(2048*2);
        using Results=std::array<id<MTLBuffer>,4>;
        auto buffers=[&] {return Results{alloc(8192*4),alloc(4096*4),alloc(32*4),alloc(32*4)};};
        auto ref=buffers(),out=buffers();
        auto once=[&](bool fused, int reps) {
            auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
            if (fused) {
                auto rejects=[&](const Group& g, uint32_t rows, const q4m::HtBranches& ht) {
                    check(!ht.try_gdn_gates(enc,g.a,g.b,x,out[2],out[3],rows),"unexpected fused dispatch");
                };
                rejects(w,2,mixed);
                rejects(w,1,base);
                auto bad=w;bad.a.bits=8;rejects(bad,1,mixed);
                bad=w;bad.b.w.nbytes-=1;rejects(bad,1,mixed);
                bad=w;bad.a.w.dtype=mi::DType::F16;rejects(bad,1,mixed);
                bad=w;bad.b.out=31;rejects(bad,1,mixed);
            }
            for (int j=0;j<reps;++j) {
                if (fused) {
                    mixed.encode(enc,w.qkv,x,0,out[0],0,1);
                    mixed.encode(enc,w.z,x,0,out[1],0,1);
                    check(mixed.try_gdn_gates(enc,w.a,w.b,x,out[2],out[3],1),"no fusion");
                } else {
                    base.encode(enc,w.qkv,x,0,ref[0],0,1);
                    base.encode(enc,w.z,x,0,ref[1],0,1);
                    base.encode(enc,w.a,x,0,ref[2],0,1);
                    base.encode(enc,w.b,x,0,ref[3],0,1);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];[cb commit];[cb waitUntilCompleted];
            check(!cb.error,"GDN dispatch error");
            return 1000.*(cb.GPUEndTime-cb.GPUStartTime)/reps;
        };
        for(int i=0;i<26;++i) {
            for(int k=0;k<2048;k++)
                static_cast<__fp16*>(x.contents)[k]=float((k*127+i*119)%233-101)/
                    (i%2 ? (107.27f+0.7f*float(k%23)) : 128.f);
            const bool f=i%2;
            const int reps=i<2?1:8;
            auto first=once(f,reps),second=once(!f,reps);
            for(size_t j=0;j<ref.size();++j) {
                for (size_t k=0;k<(ref[j].length-32)/4;++k)
                    check(std::isfinite(static_cast<float*>(out[j].contents)[k]),"GDN value");
                check(!memcmp(ref[j].contents,out[j].contents,ref[j].length),"GDN output changed");
            }
            std::printf("GDN %d %.6f %.6f\n",i,f?second:first,f?first:second);
        }
    }
    return 0;
}
