// Model-free and Metal-free. Run from the checkout root:
// clang++ -std=c++20 -Wall -Wextra -Werror -Isrc/models/qwen4 tests/ht35_finish.cpp -o build/ht35_finish
// build/ht35_finish
#include "ht35_finish.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using q4m::Ht35Finish;
struct Step {
    size_t layer_idx;
    int pass = 0;
    bool is_final_pass = true;
    bool save_anchor = false, workspace_entry = false, cross_mixer = false;
    bool save_s0 = false, save_sprev = false, apply_loop_cd = false;
};
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
constexpr Ht35Finish::Path path{.mixed=true, .text=true};
constexpr uint32_t full[3] = {2048,2048,2048};

void boundaries() {
    std::vector<Step> steps{{0},{1},{2}};
    auto reject = [&](const char* flag, Ht35Finish::Path p, const uint32_t (&rows)[3], size_t layers=3) {
        for (bool last : {false,true}) {
            const auto plan = Ht35Finish::plan(flag,p,steps,layers,rows,last);
            for (size_t s=0; s<=steps.size(); ++s)
                for (unsigned c=0; c<4; ++c) check(!plan.omit(s,c),"unsafe omission");
        }
    };
    reject(nullptr,path,full);
    for (const char* flag : {"","0","2","true"," 1","1 ","01","1\n"}) reject(flag,path,full);
    reject("1",path,{1536,1536,1024});  // 4096, including a short continuation
    reject("1",path,{1024,1024,1024});
    reject("1",path,{2048,2048,0});
    reject("1",path,{2049,2048,1});
    reject("1",path,full,2);
    reject("1",path,full,4);
    for (auto field : {&Ht35Finish::Path::mixed,&Ht35Finish::Path::text,&Ht35Finish::Path::dump,
                       &Ht35Finish::Path::loop,&Ht35Finish::Path::edit,&Ht35Finish::Path::draft,
                       &Ht35Finish::Path::spec,&Ht35Finish::Path::bridge}) {
        auto altered=path;
        altered.*field=!(altered.*field);
        reject("1",altered,full);
    }
    for (auto& step : steps) {
        for (auto field : {&Step::is_final_pass,&Step::save_anchor,&Step::workspace_entry,
                           &Step::cross_mixer,&Step::save_s0,&Step::save_sprev,&Step::apply_loop_cd}) {
            step.*field=!(step.*field);
            reject("1",path,full);
            step.*field=!(step.*field);
        }
        ++step.pass; reject("1",path,full); --step.pass;
        ++step.layer_idx; reject("1",path,full); --step.layer_idx;
    }
    steps.clear();
    reject("1",path,full,0);
}

// Model the production three-slot interleave. A slot's projection wait
// consumes exactly one existing signal. Preserve every causal state update
// and the last live output, including after an earlier nonterminal triple.
struct State {
    std::array<uint32_t,40> kv{}, recurrence{}, ple{};
    uint32_t output=0;
    bool operator==(const State&) const = default;
};

Ht35Finish simulate(State& state, const char* flag, bool last, const uint32_t (&rows)[3],
                    unsigned layers, bool shared, unsigned r) {
    std::vector<Step> steps;
    for (unsigned i=0; i<layers; ++i) steps.push_back({i});
    auto plan=Ht35Finish::plan(flag,path,steps,layers,rows,last);
    std::array<unsigned,3> next{}, pending{1,1,1};
    std::array<uint32_t,3> h{17,31,71};
    std::array<unsigned,40> causal{};
    auto a=[&](unsigned s,unsigned c) {
        check(pending[c]==1 && next[c]==s,"missing input");
        check(causal[s]++==c,"changed state order");
        state.ple[s]=state.ple[s]*11u+h[c];
        state.kv[s]=state.kv[s]*7u+state.ple[s];
        state.recurrence[s]=state.recurrence[s]*13u+state.kv[s];
        h[c]+=state.recurrence[s];
        pending[c]=2;
    };
    auto b=[&](unsigned s,unsigned c) {
        check(pending[c]==2,"missing output projection");
        pending[c]=0;
        ++next[c];
        if (plan.omit(s,c)) {
            check(s+1==layers && !(last && c==2),"removed a consumed output");
            plan.record(rows[c],shared && rows[c]>=1536,(rows[c]+r-1)/r);
            return;
        }
        h[c]=h[c]*37u+rows[c];
        if (s+1<layers) pending[c]=1;
    };
    a(0,0); a(0,1); b(0,0); a(0,2); b(0,1);
    for (unsigned s=1;s<layers;++s) {
        a(s,0); b(s-1,2); a(s,1); b(s,0); a(s,2); b(s,1);
    }
    b(layers-1,2);
    for (unsigned c=0;c<3;++c) check(!pending[c] && next[c]==layers,"unconsumed event");
    if (last) state.output=h[2];
    return plan;
}

void cases() {
    unsigned checks=0;
    for (unsigned layers : {1u,2u,40u}) for (bool shared : {false,true})
    for (unsigned r : {256u,512u}) for (bool last : {true,false})
    for (unsigned m2 : {1025u,1535u,1536u,1537u,2048u}) {
        uint32_t rows[3]={1536,1536,m2};
        State ref,test;
        const auto original=simulate(ref,nullptr,last,rows,layers,shared,r);
        auto plan=simulate(test,"1",last,rows,layers,shared,r);
        const unsigned count=last ? 2 : 3;
        check(original.chunks==0 && plan.chunks==count,"wrong terminal slot count");
        check(plan.moe_rows==3072+(last ? 0u : m2),"wrong omitted row count");
        const unsigned sh=shared ? 3072+(!last && m2>=1536 ? m2 : 0u) : 0;
        check(plan.shared_ane_rows==sh,"wrong shared plane count");
        check(plan.shared_calls==(shared ? 2+unsigned(!last && m2>=1536) : 0u),"wrong callback count");
        check(plan.shared_subblocks==(sh ? 2*(1536/r)+(sh>3072 ? (m2+r-1)/r : 0u) : 0u),
              "wrong sub-block count");
        check(test==ref,"hidden state or required output changed");
        check(!plan.omit(layers,0) && !plan.omit(layers-1,3),"invalid coordinates");
        if (!last) {
            simulate(ref,nullptr,true,full,layers,shared,r);
            simulate(test,"1",true,full,layers,shared,r);
            check(test==ref,"continuation changed");
        }
        ++checks;
    }
    std::printf("PASS HT35 final policy, %u synthetic schedules, no GPU or model\n",checks);
}
}

int main() {
    try { boundaries(); cases(); }
    catch (const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
    return 0;
}
