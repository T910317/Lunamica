// Offline only. No base model, downloads, services or speculative decoding.
// clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -Isrc/core -Isrc/models/qwen4 -Ishaders \
//   -framework Foundation -framework Metal -DHT_OUTPUT_STANDALONE tests/ht_output_adapter.mm \
//   src/core/{metal_ctx,safetensors}.mm -o build/ht_output_adapter
// MOMETAL_NO_BINARCHIVE=1 build/ht_output_adapter /path/to/peft
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "ht_output_adapter.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#include <unistd.h>
#ifdef HT_OUTPUT_STANDALONE
#include "embedded_metallib.hpp"
namespace mi {
const EmbeddedMetallib* embedded_metallibs_begin() noexcept { return nullptr; }
const EmbeddedMetallib* embedded_metallibs_end() noexcept { return nullptr; }
} // namespace mi
#endif

namespace {
constexpr uint32_t D = 2048, V = 248320, R = 37;
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
template<class Fn> void reject(Fn fn) {
    try { fn(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid adapter inputs were accepted");
}

// Read the original file bytes independently of SafetensorsStore's alignment copies.
std::vector<double> reference(const std::string& dir, const std::vector<__fp16>& x) {
    std::ifstream f(dir + "/adapter_model.safetensors", std::ios::binary);
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n),8);
    require(f && n > 0 && n < 1024*1024, "bad test header");
    std::string header(n,' ');
    f.read(header.data(), n);
    const auto h = mi::parse_json(header);
    auto read = [&](const char* name, int rows, int cols) {
        const auto& t = h[name];
        const auto& off = t["data_offsets"];
        require(t["dtype"].as_string() == "BF16" && t["shape"][0].as_int() == rows &&
                t["shape"][1].as_int() == cols && off[1].as_int()-off[0].as_int() == rows*cols*2, "wrong fixture");
        std::vector<uint16_t> v(rows*cols);
        f.seekg(8+n+off[0].as_int());
        f.read(reinterpret_cast<char*>(v.data()),v.size()*2);
        require(f.good(), "short test tensor");
        return v;
    };
    const auto a = read("base_model.model.lm_head.lora_A.weight",R,D);
    const auto b = read("base_model.model.lm_head.lora_B.weight",V,R);
    auto bf = [](uint16_t u) { return double(std::bit_cast<float>(uint32_t(u) << 16)); };
    std::vector<double> z(R), out(V);
    for (uint32_t j = 0; j < R; ++j)
        for (uint32_t d = 0; d < D; ++d) z[j] += bf(a[j*D+d]) * x[d];
    for (uint32_t v = 0; v < V; ++v)
        for (uint32_t j = 0; j < R; ++j) out[v] += bf(b[v*R+j]) * z[j];
    return out; // The real fixture has alpha/r = 37/37.
}

void run(id<MTLCommandQueue> queue, const std::string& dir, const std::vector<__fp16>& x,
         const std::vector<double>& delta, float scale, bool offset, bool tie) {
    const auto dev = queue.device;
    q4m::HtOutputAdapter adapter;
    adapter.init(dev,dir,D,V,scale);
    require(adapter.ready(), "adapter failed to initialize");
    auto buf = [&](size_t bytes) {
        auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(b != nil, "test buffer allocation failed");
        std::memset(b.contents, 0x55, bytes);
        return b;
    };
    // Nonzero byte offsets represent a single selected row from a longer prefill.
    const size_t xo = offset ? 2*D : 0, lo = offset ? 4*V : 0, ao = offset ? 4 : 0;
    auto xb = buf(xo + 2*D + 4), lb = buf(lo + 4*V + 4), ab = buf(ao + 8);
    std::memcpy(static_cast<uint8_t*>(xb.contents)+xo,x.data(),D*2);
    auto* logits = static_cast<float*>(lb.contents) + lo/4;
    auto* arg = static_cast<uint32_t*>(ab.contents) + ao/4;
    const auto [mn,mx] = std::minmax_element(delta.begin(),delta.end());
    const size_t low = mn-delta.begin(), high = mx-delta.begin();
    require(*mx-*mn > 1e-5, "degenerate adapter fixture");
    std::vector<float> base(V, -float(2 + 2*std::max(std::abs(*mn),std::abs(*mx))));
    base[low] = 0;
    base[high] = -float((*mx-*mn)/4);
    if (tie) base[42] = base[9021] = 1;
    std::copy(base.begin(),base.end(),logits);
    *arg = uint32_t(low);
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoderWithDispatchType:offset ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
    reject([&] { adapter.encode(enc,xb,xo,lb,ab,lo+8,ao); });
    reject([&] { adapter.encode(enc,xb,xo,lb,ab,lo,ao+1); });
    adapter.encode(enc,xb,xo,lb,ab,lo,ao);
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    require(cb.status == MTLCommandBufferStatusCompleted, "Metal failed");
    require(arg[1] == 0x55555555 && std::bit_cast<uint32_t>(logits[V]) == 0x55555555, "write past selected row");
    if (offset) require(arg[-1] == 0x55555555 && std::bit_cast<uint32_t>(logits[-1]) == 0x55555555, "previous row changed");
    require(std::memcmp(static_cast<uint8_t*>(xb.contents)+xo,x.data(),D*2) == 0, "hidden row changed");
    double worst = 0, best = -INFINITY;
    uint32_t token = 0;
    for (uint32_t v = 0; v < V; ++v) {
        const double expected = base[v] + scale*delta[v];
        if (expected > best) { best = expected; token = v; }
        const double err = std::abs(logits[v]-expected);
        require(std::isfinite(err) && err <= 2e-5 + 2e-6*std::abs(expected), "logits mismatch");
        if (scale == 0) require(logits[v] == base[v], "scale zero changed logits");
        worst = std::max(worst,err);
    }
    require(*arg == token && (tie ? token == 42 : token == high), "argmax mismatch");
    std::printf("scale=%g selected_row=%u max_abs=%.3g argmax=%u OK\n",scale,unsigned(offset),worst,*arg);
}
// Make a small, separate rank-1 adapter, never edit the supplied PEFT files.
// Check error causes, including variants that would silently mis-scale logits.
void formats(id<MTLCommandQueue> queue, const std::string& original, const std::vector<__fp16>& x) {
    struct Fixture {
        char dir[32] = "ht_output_fixture.XXXXXXXX";
        Fixture() { require(mkdtemp(dir) != nullptr, "fixture directory failed"); }
        ~Fixture() {
            unlink((std::string(dir)+"/adapter_model.safetensors").c_str());
            unlink((std::string(dir)+"/adapter_config.json").c_str());
            rmdir(dir);
        }
    } fixture;
    const std::string dir = fixture.dir;
    auto config = mi::parse_json(mi::read_file_to_string(original+"/adapter_config.json")).as_object();
    config["r"] = 1;
    config["lora_alpha"] = 2;
    const auto write_cfg = [&](const mi::Json::Object& cfg) {
        std::ofstream(dir+"/adapter_config.json") << mi::Json(cfg).dump();
    };
    const auto write_model = [&](const char* dtype, bool transpose, bool wrong_key) {
        using mi::Json;
        Json::Object a,b,hdr;
        a["dtype"] = dtype;
        a["shape"] = transpose ? Json::Array{2048,1} : Json::Array{1,2048};
        a["data_offsets"] = Json::Array{0,2048*2};
        b["dtype"] = "BF16";
        b["shape"] = Json::Array{248320,1};
        b["data_offsets"] = Json::Array{2048*2,(2048+248320)*2};
        hdr[wrong_key ? "other.weight" : "base_model.model.lm_head.lora_A.weight"] = a;
        hdr["base_model.model.lm_head.lora_B.weight"] = b;
        const std::string json = Json(hdr).dump();
        const uint64_t n = json.size();
        std::vector<uint16_t> data(D+V,0);
        data[0] = 0x3f80; data[D+5] = 0x3f80; data[D+11] = 0xbf80;
        std::ofstream f(dir+"/adapter_model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<const char*>(&n),8).write(json.data(),n);
        f.write(reinterpret_cast<const char*>(data.data()),data.size()*2);
        require(f.good(),"write fixture");
    };
    auto invalid = [&](const char* reason) {
        q4m::HtOutputAdapter a;
        try { a.init(queue.device,dir,D,V); }
        catch (const std::exception& e) {
            require(!a.ready() && std::string(e.what()).find(reason) != std::string::npos, "wrong rejection reason");
            return;
        }
        throw std::runtime_error("malformed PEFT was accepted");
    };
    write_cfg(config);
    write_model("F16",false,false); invalid("bad BF16 matrix");
    write_model("BF16",true,false); invalid("bad BF16 matrix");
    write_model("BF16",false,true); invalid("Missing tensor");
    write_model("BF16",false,false);
    auto unsupported = config;
    unsupported["use_rslora"] = true;
    write_cfg(unsupported); invalid("unsupported PEFT option");
    unsupported = config;
    unsupported["target_modules"] = mi::Json::Array{"lm_head","other"};
    write_cfg(unsupported); invalid("expected plain");
    write_cfg(config);
    std::vector<double> delta(V);
    delta[5] = 2.0*x[0]; delta[11] = -delta[5];
    run(queue,dir,x,delta,0.75f,true,false);
    std::puts("rank-1 alpha/r and unsupported PEFT rejections OK");
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            require(argc == 2, "expected PEFT directory");
            const std::string dir = argv[1];
            auto dev = MTLCreateSystemDefaultDevice();
            require(dev != nil, "Metal GPU required");
            q4m::HtOutputAdapter disabled;
            require(!disabled.ready(), "adapter auto-enabled");
            reject([&] { disabled.init(dev,dir,D+1,V,1); });
            reject([&] { disabled.init(dev,dir,D,V-1,1); });
            reject([&] { disabled.init(dev,dir,D,V,std::numeric_limits<float>::infinity()); });
            reject([&] { disabled.init(dev,dir,D,V,1,true); });
            require(!disabled.ready(), "failed load enabled adapter");
            std::vector<__fp16> x(D);
            for (uint32_t d = 0; d < D; ++d) x[d] = __fp16(std::sin(0.72*d) + 0.25*std::cos(0.011*d));
            auto delta = reference(dir,x);
            auto q = [dev newCommandQueue];
            run(q,dir,x,delta,1,false,false);
            run(q,dir,x,delta,0.5f,true,false);
            run(q,dir,x,delta,0,true,true);
            formats(q,dir,x);
        } catch (const std::exception& e) {
            std::fprintf(stderr,"ht_output_adapter: %s\n",e.what());
            return 1;
        }
    }
    return 0;
}
