// Standalone native replay. Invoke via ht35_replay.py. No tokenizer,
// sampling, suffix matching, prompt cache restore, server, or text output.
#include "runtime.hpp"
#include "ht_config.hpp"
#include "ht35_policy.hpp"
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Timing { double wall, native; };
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid replay");
}

int number(std::string_view s) {
    int v=0;
    auto r=std::from_chars(s.begin(),s.end(),v);
    require(r.ec==std::errc{} && r.ptr==s.end() && v>0);
    return v;
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

template<class Model>
std::vector<Timing> replay(Model& model, const std::vector<int>& ids, int prefix) {
    const auto n=int(ids.size());
    require(prefix>0 && prefix<n && n<=model.info().max_seq_len);
    for (int v : ids) require(v>=0 && v<model.info().vocab_size);
    std::vector<Timing> steps;
    steps.reserve(n-prefix+1);
    model.reset();
    require(model.position()==0);
    for (int offset=0; offset<n;) {
        mi::ScopedAutoreleasePool pool;
        const int count=offset ? 1 : prefix;
        mi::StepStats st{};
        int prediction=-1;
        const auto start=Clock::now();
        if (!offset) {
            require(model.forward(ids.data(),count,&prediction,&st)!=nullptr);
        } else {
            // Ignore the prediction, even if it equals EOS. Never feed it back.
            prediction=model.forward_greedy(ids[offset],&st);
        }
        const auto wall=elapsed(start);
        offset+=count;
        require(st.tokens_processed==count && model.position()==offset);
        require(prediction>=0 && prediction<model.info().vocab_size);
        require(std::isfinite(st.gpu_ms) && st.gpu_ms>=0);
        steps.push_back({wall,st.gpu_ms});
    }
    return steps;
}

// Pure control-flow test. No model files, Metal device or inference.
struct Fake {
    mi::ModelInfo data{};
    std::vector<int> seen;
    bool wrong=false;
    const mi::ModelInfo& info() const { return data; }
    void reset() { seen.clear(); }
    int position() const { return int(seen.size()); }
    const float* forward(const int* p, int count, int* next, mi::StepStats* st) {
        static float sentinel=0;
        seen.insert(seen.end(),p,p+count);
        st->tokens_processed=count;
        *next=0;
        return &sentinel;
    }
    int forward_greedy(int token, mi::StepStats* st) {
        seen.push_back(token);
        st->tokens_processed=wrong ? 0 : 1;
        return 0;
    }
};

void self_test() {
    Fake f;
    f.data.vocab_size=16;
    f.data.max_seq_len=6;
    f.data.eos_token_ids={0};
    const std::vector<int> flow{1,2,5,0,7,9};
    for (int prefix : {1,3,5}) {
        const auto timings=replay(f,flow,prefix);
        require(timings.size()==flow.size()-prefix+1 && f.seen==flow);
    }
    auto fails=[&](const std::vector<int>& ids,int prefix) {
        try { (void)replay(f,ids,prefix); } catch (const std::runtime_error&) {return;}
        require(false);
    };
    fails(flow,0); fails(flow,6); fails({3,-1},1); fails({3,16},1); fails({1,2,3,4,5,6,7},2);
    f.wrong=true;
    fails(flow,2);
    std::puts("PASS offline fixed input, ignored EOS predictions, bounds and processed counts");
}

void verify_packs(const mi::ModelLoadConfig& cfg, int layers) {
    const auto* spec=std::getenv("LUNAMICA_HT35");
    if (!spec) return;
    require(cfg.ane_dir!="off" && layers>0);
    const auto plan=q4m::Ht35Plan::parse(spec,unsigned(layers));
    require(!plan.census && !plan.cpu);
    // The bridge can build a missing routed pack. Demand its existing
    // verified counterpart before starting a benchmark instead.
    for (unsigned l=0; l<plan.expert.size(); ++l) {
        if (plan.expert[l]<0) continue;
        mi::AneLinearBuildOptions opt;
        opt.model_dir=cfg.model_dir;
        opt.rows=int(plan.rows/plan.blocks());
        opt.format="f16";
        opt.workers=1;
        opt.packs={mi::qwen4_ane_routed_pack(l,unsigned(plan.expert[l]),plan.gain,plan.sg)};
        opt.out_dir=cfg.ane_dir+"/ht35/"+opt.packs.front().name+"-r"+std::to_string(opt.rows);
        require(mi::verify_ane_linear_packs(opt,opt.out_dir));
    }
}
}

int main(int argc,char** argv) {
    const char* phase="arguments";
    try {
        if (argc==2 && std::string_view(argv[1])=="--self-test") { self_test(); return 0; }
        require(argc==6);
        static_assert(sizeof(int)==4 && std::endian::native==std::endian::little);
        std::vector<int> ids(50001);
        std::cin.read(reinterpret_cast<char*>(ids.data()),ids.size()*4);
        const auto bytes=std::cin.gcount();
        require(std::cin.eof() && !std::cin.bad() && bytes>0 && bytes%4==0 && bytes<=50000*4);
        ids.resize(bytes/4);
        mi::ModelLoadConfig cfg;
        cfg.model_dir=argv[1]; cfg.ane_dir=argv[2]; cfg.ane_tag="f16";
        cfg.ane_rows=number(argv[3]); cfg.ane_rows_explicit=true;
        const int prefix=number(argv[4]);
        cfg.max_seq_len=number(argv[5]); cfg.max_seq_explicit=true;
        cfg.kv_bits=16; cfg.kv_bits_explicit=true;
        cfg.mtp_path="off"; cfg.dflash_dir="off"; cfg.enable_pld=false;
        require(prefix<int(ids.size()) && int(ids.size())<=cfg.max_seq_len);
        require(cfg.ane_dir=="off" || cfg.ane_dir.starts_with('/'));
        require(!std::getenv("MOMETAL_QWEN4_DUMP") && !std::getenv("LUNAMICA_LOCAL"));
        require(std::getenv("LUNAMICA_OUTPUT_PEFT") && *std::getenv("LUNAMICA_OUTPUT_PEFT"));
        phase="mixed-config";
        const auto config=mi::parse_json(mi::read_text_file(cfg.model_dir+"/config.json"));
        const auto type=config["model_type"].as_string();
        require((type=="qwen4_moe" || type=="qwen4_moe_text") && q4m::ht_mixed(config));
        const auto& text=config.contains("text_config") ? config["text_config"] : config;
        phase="existing-ht35-packs";
        mi::ScopedAutoreleasePool pool;
        verify_packs(cfg,text["num_hidden_layers"].as_int(0));
        phase="model-load";
        const auto start=Clock::now();
        mi::RuntimeContext runtime;
        auto model=runtime.load_model(cfg);
        const double load=elapsed(start);
        const auto& info=model->info();
        const auto& desc=info.quant_desc;
        phase="model-contract";
        require(info.arch=="qwen4" && !model->has_mtp() && !model->has_dflash() &&
                desc.starts_with("6/8-bit affine g64 + bf16 (mlx), f16 KV") &&
                desc.find("lm_head PEFT")!=std::string::npos);
        if (cfg.ane_dir!="off")
            require(desc.find("ANE-f16-io-v1-r"+std::to_string(cfg.ane_rows))!=std::string::npos);
        phase="fixed-replay";
        auto samples=replay(*model,ids,prefix);
        std::printf("REPLAY_OK %.9f %d %d %d\n",load,info.num_layers,info.max_seq_len,model->position());
        for (const auto& s : samples) std::printf("REPLAY_MS %.9f %.9f\n",s.wall,s.native);
        return 0;
    } catch (...) {
        // Model exceptions can contain file paths or actual token IDs.
        std::fprintf(stderr,"REPLAY_ERROR %s\n",phase);
        return 1;
    }
}
