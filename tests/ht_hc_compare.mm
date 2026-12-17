// Compare the same synthetic tensors after a fresh initialization of each path.
// CPU references for mix, inject+mix, final and injection live in ht_hc_bf16.mm.
// Use its compile command with ht_hc_compare in place of ht_hc_bf16.
// MOMETAL_NO_BINARCHIVE=1 build/ht_hc_compare --fast
// hc-gpu rows are M, stage (0 mix, 1 inject_mix, 2 final), pair, reference ms, candidate ms.
#define main ht_hc_fixture_main
#include "ht_hc_bf16.mm"
#undef main
#include "ht_hc_tile.hpp"

namespace {
double score(const auto* ref, const auto* val, size_t length, size_t width) {
    double max_row=0;
    for(size_t j=0;j<length;j+=width) {
        double norm=0,diff=0;
        for(size_t i=j;i<j+width;++i) {
            const double a=ref[i],b=val[i];
            if(!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("invalid HC output");
            norm+=a*a;diff+=(a-b)*(a-b);
        }
        max_row=std::max(max_row,std::sqrt(diff/std::max(1e-12,norm)));
    }
    return max_row;
}

// With --fast, compare the existing FP32 tile against the optional kernel
// byte for byte. Interleave the timed commands after two warm-up pairs.
void compare(bool fast) {
    auto dev=MTLCreateSystemDefaultDevice();
    auto queue=[dev newCommandQueue];
    q4m::HyperConn ref,alt;
    q4m::Dims dims;dims.max_rows=2048;
    std::mt19937 rng(7113);
    auto mix=weights(dev,rng,true), final=weights(dev,rng,false);
    // Odd byte addresses are legal in an affine checkpoint.
    for(auto* w:{&mix.down.w,&mix.up.w,&final.down.w,&final.up.w}) {
        const auto p=static_cast<uint8_t*>([(id<MTLBuffer>)w->buffer contents])+1;
        std::memmove(p,w->host_ptr,w->nbytes);
        w->host_ptr=p;w->offset=1;
    }
    auto h=shared(dev,2048*K*4),y=shared(dev,2048*D*4);
    auto hx=shared(dev,(2048+32)*K*4);
    auto xa=shared(dev,2048*D*2),xb=shared(dev,(2048+32)*D*2);
    auto ia=shared(dev,2048*HC*4),ib=shared(dev,(2048+32)*HC*4);
    auto ra=fast ? shared(dev,2048*R*4) : nil, rb=fast ? shared(dev,2048*R*4) : nil;
    auto exact=[](Buffer l,Buffer r,size_t n,const char* why) {
        if(std::memcmp(l.contents,r.contents,n)) throw std::runtime_error(why);
    };
    auto H=static_cast<float*>(h.contents);
    auto Y=static_cast<float*>(y.contents);
    std::uniform_real_distribution<float> u(-1,1);
    for(size_t j=0;j<2048*K;++j) H[j]=u(rng)*float(1+j/D%HC);
    for(size_t j=0;j<2048*D;++j) Y[j]=u(rng);
    auto run=[&](auto& c, Buffer state, Buffer x, Buffer inj, uint32_t M,int stage,bool serial,
                 Buffer rank=nil) {
        auto cb=[queue commandBuffer];
        auto enc=[cb computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
        if(stage==0)c.encode_mix(enc,mix,state,x,inj,M);
        if(stage==1)c.encode_inject_mix(enc,mix,state,y,x,inj,M);
        if(stage==2)c.encode_final(enc,final,state,x,M);
        [enc endEncoding];
        if(rank) {
            auto blit=[cb blitCommandEncoder];
            [blit copyFromBuffer:q4m::hc_test_probe.rank sourceOffset:0 toBuffer:rank
                destinationOffset:0 size:M*R*4];
            [blit endEncoding];
        }
        [cb commit];[cb waitUntilCompleted];
        if (cb.error)throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        return 1000.*(cb.GPUEndTime-cb.GPUStartTime);
    };
    unsetenv("LUNAMICA_FAST_HC");
    unsetenv("LUNAMICA_FAST_HC_VEC");
    if(fast) setenv("LUNAMICA_HC_TILE","1",1);
    else unsetenv("LUNAMICA_HC_TILE");
    ref.init(dev,dims);run(ref,h,xa,ia,1,0,true);
    if(fast) {
        setenv("LUNAMICA_FAST_HC","1",1);
        setenv("LUNAMICA_FAST_HC_VEC","1",1);
    }
    setenv("LUNAMICA_HC_TILE","1",1);alt.init(dev,dims);run(alt,h,xb,ib,1,0,true);
    if (ref.using_ht_tile() || alt.using_ht_tile()) throw std::runtime_error("short dispatch used tile");
    const std::vector<float> initial(H,H+2048*K);
    std::vector<uint32_t> rows{1,17,31,32,33,65,127,128,129,479,512,2048};
    if(fast) rows={1,2,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,479,511,512,513,1024,1536,2047,2048};
    for(uint32_t m:rows) @autoreleasepool {
        for(bool serial:{false,true}) {
            std::memcpy(h.contents,initial.data(),m*K*4);
            std::memcpy(hx.contents,h.contents,m*K*4);
            auto guard=[&](Buffer b,size_t stride,bool check){
                auto start=static_cast<uint8_t*>(b.contents)+m*stride;
                if(!check)std::memset(start,0xa5,32*stride);
                else if(!std::all_of(start,start+32*stride,[](uint8_t v){return v==0xa5;}))
                    throw std::runtime_error("HC wrote beyond last row");
            };
            auto tails=[&](bool check){
                guard(xb,D*2,check);guard(ib,HC*4,check);guard(hx,K*4,check);
            };
            tails(false);
            for(int stage:{0,1,2}){
                std::memset(xb.contents,0xff,m*D*2);
                if(!stage) std::memset(ib.contents,0xff,m*HC*4);
                const double a=run(ref,h,xa,ia,m,stage,serial,ra);
                if(q4m::hc_test_probe.fast) throw std::runtime_error("HC fast selected by default");
                const double b=run(alt,hx,xb,ib,m,stage,serial,rb);
                tails(true);
                if(ref.using_ht_tile()!=(fast && m>=32) || alt.using_ht_tile()!=(m>=32))
                    throw std::runtime_error("wrong HC dispatch");
                if(q4m::hc_test_probe.fast!=(fast && (m==1 || m>=32)))
                    throw std::runtime_error("wrong fast HC dispatch");
                if(fast) {
                    exact(ra,rb,m*R*4,"HC FP32 rank");
                    exact(ia,ib,m*HC*4,"HC inject");
                    exact(h,hx,m*K*4,"HC state");
                    exact(xa,xb,m*D*2,"HC result");
                    std::printf("hc-check %u %d %d exact\n",m,stage,int(serial));
                    continue;
                }
                double dx=score(static_cast<__fp16*>(xa.contents),static_cast<__fp16*>(xb.contents),m*D,D);
                double di=score(static_cast<float*>(ia.contents),static_cast<float*>(ib.contents),m*HC,HC);
                double dh=score(H,static_cast<float*>(hx.contents),m*K,K);
                std::printf("HC %u %d %d GPU_ms %.4f %.4f max_row %.8g %.8g %.8g\n",m,int(serial),stage,a,b,dx,di,dh);
                if(dx>1e-3 || di>1e-3 || dh>1e-3 || (m<32 && (dx||di||dh)))
                    throw std::runtime_error("row error");
            }
            if(fast && !serial && (m==1 || m>=32)) {
                for(int stage:{0,1,2}) for(int j=-2;j<8;++j) {
                    double a,b;
                    if(j%4==0 || j%4==3) {
                        a=run(ref,h,xa,ia,m,stage,false); b=run(alt,hx,xb,ib,m,stage,false);
                    } else {
                        b=run(alt,hx,xb,ib,m,stage,false); a=run(ref,h,xa,ia,m,stage,false);
                    }
                    if(j>=0) std::printf("hc-gpu %u %d %d %.6f %.6f\n",m,stage,j,a,b);
                }
                tails(true);
                exact(ia,ib,m*HC*4,"repeated HC inject");
                exact(h,hx,m*K*4,"repeated HC state");
                exact(xa,xb,m*D*2,"repeated HC result");
            }
        }
    }
    unsetenv("LUNAMICA_HC_TILE");alt.init(dev,dims);run(alt,hx,xb,ib,32,0,true);
    run(alt,hx,xb,ib,128,0,true);
    if(q4m::hc_test_probe.fast) throw std::runtime_error("fast HC requires tiling");
    run(alt,hx,xb,ib,1,0,true);
    if(q4m::hc_test_probe.fast) throw std::runtime_error("HC single requires tile profile");
    setenv("LUNAMICA_FAST_HC_VEC","0",1);
    setenv("LUNAMICA_FAST_HC","0",1);
    setenv("LUNAMICA_HC_TILE","1",1);ref.init(dev,dims);run(ref,h,xa,ia,32,0,true);
    run(ref,h,xa,ia,128,0,true);
    if(q4m::hc_test_probe.fast) throw std::runtime_error("stale fast HC pipeline");
    if(alt.using_ht_tile() || !ref.using_ht_tile())throw std::runtime_error("stale HC pipeline on reinit");
    run(ref,h,xa,ia,1,0,true);
    if(q4m::hc_test_probe.fast) throw std::runtime_error("stale single HC pipeline");
    unsetenv("LUNAMICA_FAST_HC_VEC");
    unsetenv("LUNAMICA_FAST_HC");
    unsetenv("LUNAMICA_HC_TILE");
}
}
int main(int argc,char** argv) {
    @autoreleasepool {
        try {compare(argc>1 && !std::strcmp(argv[1],"--fast"));}
        catch(const std::exception& e){ std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
    }
    return 0;
}
