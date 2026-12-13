// Compare the same synthetic tensors after a fresh initialization of each path.
// CPU references for mix, inject+mix, final and injection live in ht_hc_bf16.mm.
#define main ht_hc_fixture_main
#include "ht_hc_bf16.mm"
#undef main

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

void compare() {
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
    auto H=static_cast<float*>(h.contents);
    auto Y=static_cast<float*>(y.contents);
    std::uniform_real_distribution<float> u(-1,1);
    for(size_t j=0;j<2048*K;++j) H[j]=u(rng)*float(1+j/D%HC);
    for(size_t j=0;j<2048*D;++j) Y[j]=u(rng);
    auto run=[&](auto& c, Buffer state, Buffer x, Buffer inj, uint32_t M,int stage,bool serial) {
        auto cb=[queue commandBuffer];
        auto enc=[cb computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
        if(stage==0)c.encode_mix(enc,mix,state,x,inj,M);
        if(stage==1)c.encode_inject_mix(enc,mix,state,y,x,inj,M);
        if(stage==2)c.encode_final(enc,final,state,x,M);
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if (cb.error)throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        return 1000.*(cb.GPUEndTime-cb.GPUStartTime);
    };
    unsetenv("LUNAMICA_HC_TILE");ref.init(dev,dims);run(ref,h,xa,ia,1,0,true);
    setenv("LUNAMICA_HC_TILE","1",1);alt.init(dev,dims);run(alt,h,xb,ib,1,0,true);
    if (ref.using_ht_tile() || alt.using_ht_tile()) throw std::runtime_error("short dispatch used tile");
    const std::vector<float> initial(H,H+2048*K);
    for(uint32_t m:{1u,17u,31u,32u,33u,65u,127u,128u,129u,479u,512u,2048u}) @autoreleasepool {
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
                const double a=run(ref,h,xa,ia,m,stage,serial);
                const double b=run(alt,hx,xb,ib,m,stage,serial);
                tails(true);
                if(ref.using_ht_tile() || alt.using_ht_tile()!=(m>=32))
                    throw std::runtime_error("wrong HC dispatch");
                double dx=score(static_cast<__fp16*>(xa.contents),static_cast<__fp16*>(xb.contents),m*D,D);
                double di=score(static_cast<float*>(ia.contents),static_cast<float*>(ib.contents),m*HC,HC);
                double dh=score(H,static_cast<float*>(hx.contents),m*K,K);
                std::printf("HC %u %d %d GPU_ms %.4f %.4f max_row %.8g %.8g %.8g\n",m,int(serial),stage,a,b,dx,di,dh);
                if(dx>1e-3 || di>1e-3 || dh>1e-3 || (m<32 && (dx||di||dh)))
                    throw std::runtime_error("row error");
            }
        }
    }
    unsetenv("LUNAMICA_HC_TILE");alt.init(dev,dims);run(alt,hx,xb,ib,32,0,true);
    setenv("LUNAMICA_HC_TILE","1",1);ref.init(dev,dims);run(ref,h,xa,ia,32,0,true);
    if(alt.using_ht_tile() || !ref.using_ht_tile())throw std::runtime_error("stale HC pipeline on reinit");
}
}
int main() {
    @autoreleasepool {
        try {compare();}
        catch(const std::exception& e){ std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
    }
    return 0;
}
