"""Exercise the actual native callbacks in a deterministic CPU-only fixture."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]

server = (root / "src/server/server.cpp").read_text()
forward = (root / "src/models/qwen4/qwen4_forward.mm").read_text()
policy = server[
    server.index("int night_first_size(") : server.index("int night_late_cut(")
]
span = forward[
    forward.index(
        "            const int max_sub = std::max(1, chunk / R);",
        forward.index("const float* Qwen4Model::forward("),
    ) : forward.index("            I.run_triple(tokens + done,")
]
cb = server[
    server.index(
        "                                    if (check_prefill_cancel()) return true;\n                                    const int pos = st.model.position();"
    ) : server.index(
        "                                    return branch != 0 || yield_now;"
    )
    + len("                                    return branch != 0 || yield_now;")
]
Path(sys.argv[1]).write_text(
    r"""
#include "lunamica_policy.h"
#include "snapshot_hold.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <atomic>
#include <chrono>
"""
    + policy
    + r"""
using SteadyClock = std::chrono::steady_clock;
struct Stats {int night_first_rows=0,night_used_rows=0,night_second_rows=0;};
struct Impl {bool prefill_cancel_fn=true;};
struct State {
    struct Model { int p; int position(){return p;} } model;
    std::atomic<int> night_short_waiting{0};
    std::atomic<int> urgent_requests{0};
};
bool night_enabled(const char*) {return false;}
int plan(int rem, int done, Stats* stats){
    constexpr int chunk=2048,R=256;
    Impl I;
"""
    + span
    + r"""
    assert(M0>0 && M1>0 && M2>0 && M0<=chunk && M1<=chunk && M2<=chunk);
    assert(M0+M1+M2==triple);
    return triple;
}
void test(int first,int base,int arrival,int cut,bool second,int history=0,bool urgent=false,int prefix=0,bool document=false,int wave=0){
    State st; Stats tail_stats{first,0,0};
    const int cur_pos=base,tail_len=document?12310:8287, document_chunk=2048;
    bool document_branch=false, wave_branch=false;
    const bool wave_lookup=wave>0;
    const bool late_history=history>0;
    const int history_cut=base+history;
    st.urgent_requests=urgent;
    const bool waiting=false,recent=true,fast=!prefix && !document,both=!prefix,use_late=!prefix,can_yield=true;
    int parked_branch=0,branch=0,queries=0;
    bool bad_second=false,yield_now=false,first_observed=false,cancel=false;
    auto fast_begin=SteadyClock::now();
    std::vector<int> prompt_ids(base+tail_len);
    std::vector<int> queued(wave?12310:0, wave==3?0:1);
    const std::vector<const std::vector<int>*> pending{&queued};
    const auto wave_admitted=[&]{
        return mi::distinct_document_wave(prompt_ids,pending,st.urgent_requests.load(),
            wave==2?0:1,st.night_short_waiting.load()>0,32768);
    };
    const int scheduled_end=base+(prefix ? prefix : tail_len-1);
    const int span_cut=0;
    auto check_prefill_cancel=[&](){return cancel;};
    auto night_late_cut=[&](State&,const std::vector<int>&,int,int){++queries;return cut?base+cut:0;};
    auto poll=[&]()->bool{
"""
    + cb
    + r"""
    };
    if(document){
        if(!cut){
            st.model.p=base+6144; assert(!poll() && !document_branch);
            st.model.p=base+8192; assert(!poll() && !document_branch);
        }
        st.model.p=base+10240;
        cancel=arrival==3;
        st.night_short_waiting=arrival==1;
        const bool stopped=poll();
        const bool expect=base==0 && !cut && (!urgent || wave==1) && arrival==0;
        assert(wave_branch==(urgent && wave==1 && expect));
        assert(!bad_second && !parked_branch);
        assert(document_branch==expect);
        assert(yield_now==(arrival==1));
        assert(branch==(cancel ? 0 : cut ? base+cut : expect ? 12160 : 0));
        assert(stopped==(cancel || yield_now || branch!=0));
        return;
    }
    if(prefix){
        st.night_short_waiting=1;
        st.model.p=scheduled_end-511;
        assert(!poll() && !yield_now && !queries);
        st.model.p=scheduled_end-512;
        assert(poll() && yield_now && !queries && !branch);
        return;
    }
    int one=plan(tail_len-1,0,&tail_stats);
    st.model.p=base+one; assert(one==first);
    st.night_short_waiting=arrival==1;
    bool stop=poll();
    assert(queries==1 && !bad_second);
    if(late_history && !second){
        const int expected=cut ? cut : (!arrival && !urgent && history>first ? history : 0);
        assert(branch==(expected ? base+expected : 0));
        assert(yield_now==(arrival==1) && stop==(expected!=0 || arrival==1));
        return;
    }
    if(!second || arrival==1 || cut<6656){
        assert(!parked_branch && !tail_stats.night_second_rows);
        assert(yield_now==(arrival==1));
        assert(stop==(cut>0 || arrival==1)); return;
    }
    assert(!stop && !yield_now && parked_branch==base+cut && !branch);
    int two=plan(tail_len-1-one,one,&tail_stats);
    assert(two+one==6144);
    st.model.p+=two; st.night_short_waiting=arrival==2;
    cancel=arrival==3;
    if(arrival==4) ++st.model.p;
    assert(poll() && queries==1);
    assert(bad_second==(arrival==4));
    if(cancel || bad_second){assert(!branch && !yield_now);return;}
    assert(branch==base+cut && !parked_branch && yield_now==(arrival==2));
    assert(plan(8192,6144,&tail_stats)==6144);
}
int main(){
    int cases=0;
    for(int base:{0,225}) for(int cut:{0,11900}) for(int arrival:{0,1,3}) for(bool urgent:{false,true})
        test(0,base,arrival,cut,false,0,urgent,0,true);
    std::puts("PASS 24 document callback cases, pending peer, short waiter, partial hit and cancellation");
    for(int wave:{1,2,3}) for(int base:{0,225}) for(int cut:{0,11900})
    for(int arrival:{0,1,3}) for(bool urgent:{false,true})
        test(0,base,arrival,cut,false,0,urgent,0,true,wave);
    std::puts("PASS 72 wave callback cases including shared, unclassified, short and cancelled");
    for(int base:{0,225}) test(0,base,1,0,false,0,false,7000);
    for(int first:{1536,1792,2048,2304,2560,3072})
    for(int base:{0,333,4096}) for(int arrival=0;arrival<5;++arrival)
    for(int cut:{0,6000,6144,6655,6656,8217}) for(bool enabled:{false,true}){
        test(first,base,arrival,cut,enabled);++cases;
    }
    assert(!night_second_span(3072,7168,7000));
    for(int history:{1536,2048,8000}) for(int cut:{0,6656})
    for(bool urgent:{false,true}) for(int arrival:{0,1})
        test(2048,333,arrival,cut,false,history,urgent);
    assert(!night_second_span(2048,8286,8286));
    std::printf("PASS %d actual callback/shape combinations, off, first/late/no short, cancellation, bad boundary, near branch, nonzero base, one search and one extra span\n",cases);
}
"""
)
