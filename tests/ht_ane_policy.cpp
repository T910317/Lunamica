// No Metal or model required. Verify the opt-in before starting the loader.
#include "ht_ane_policy.hpp"
#include "snapshot_hold.hpp"
#include <array>
#include <vector>
#include <cassert>
#include <cstdio>
#include <stdexcept>

namespace {
struct Entry {
    bool valid=true;
    int position=0, rope_delta=0, pin_priority=1;
    std::vector<int> tokens;
    std::vector<uint64_t> image_hashes;
    mi::SnapshotHold hold{};
    uint64_t transient=0, last_used_seq=0;
};
Entry make(int letter,int tail,int seq) {
    Entry e;
    e.tokens.assign(4,letter);
    e.tokens.insert(e.tokens.end(),tail,seq+10);
    e.position=int(e.tokens.size());
    e.last_used_seq=seq;
    return e;
}
void check_parents() {
    std::array<Entry,3> others{make(3,0,0),make(2,0,0),make(1,0,0)};
    auto current=make(4,0,0);
    std::vector<Entry> ring{make(1,3,1),make(2,2,2),make(2,3,3),
                            make(3,2,4),make(3,3,5),make(4,2,6)};
    auto choose=[&](int incoming=4,size_t target=0) {
        return mi::retain_one_parent(ring,target,current,others,make(incoming,3,7).tokens,0);
    };
    assert(choose()==1 && choose(1)==0 && choose(5)==0 && choose(4,1)==1);
    assert(choose(4,7)==7);
    auto original=ring;
    for (auto i : {0,1,2,3,4,5}) {
        ring=original;ring[i].hold.readers=1;
        assert(choose()==0);
        ring=original;ring[i].transient=742;
        assert(choose()==0);
    }
    ring=original; ring[1].pin_priority=2;
    assert(choose()!=1);
    ring=original; ring[1].valid=false;
    assert(choose()==0);
    ring=original; ring[0].image_hashes.push_back(1);
    assert(choose()==0);
    ring=original; ring[0].rope_delta=2;
    assert(choose()==0);
    ring=original; ring[0].pin_priority=2;
    assert(choose()==0);
    ring=original; ring[0].tokens[3]=9;
    assert(choose()==0);
    ring=original; ring[1]=make(3,3,1);ring[2]=make(3,3,2);
    ring[1].pin_priority=2;ring[2].pin_priority=2;
    ring[3].pin_priority=2;ring[4].pin_priority=2;
    // The incoming request covers the fourth document, so its old
    // reply may still be replaced unless it too has higher priority.
    assert(choose()==5);
    ring[5].pin_priority=2;
    assert(choose()==0);
    ring=original;others[2].valid=false;
    assert(choose()==0);
    std::printf("PASS family rotation, holds, pinned, changed identity and ordinary fallback\n");
}
} // namespace

int main() {
    {
        std::vector<int> current(8320,1), a(8320,2), b(8320,3), c(8320,4), d(8320,5);
        std::vector<const std::vector<int>*> q{&a,&b,&c};
        const auto pass=[&](int urgent=3,size_t docs=3,bool short_wait=false,int window=34304){
            return mi::distinct_document_wave(current,q,urgent,docs,short_wait,window);
        };
        assert(pass());
        assert(!pass(1) && !pass(4) && !pass(0) && !pass(-1));
        assert(!pass(3,2) && !pass(3,4) && !pass(3,3,true));
        assert(!pass(3,3,false,34303) && !pass(3,3,false,0));
        q.push_back(&d); assert(!pass(4,4)); q.pop_back();
        q.back()=nullptr; assert(!pass()); q.back()=&c;
        std::fill_n(c.begin(),256,3);
        assert(!pass()); c[255]=4; assert(pass());
        std::fill_n(c.begin(),256,1); assert(!pass()); c[0]=4; assert(pass());
        q.back()=&a; assert(!pass()); q.back()=&c;
        current.resize(8319); assert(!pass()); current.resize(8320);
        a.resize(8319); assert(!pass()); a.resize(8320);
        q.pop_back(); assert(pass(2,2)); q.pop_back(); assert(pass(1,1)); q.clear(); assert(!pass(0,0));
        // Opting into group admission must not change the ordinary waiting rule.
        assert(!mi::document_checkpoint(0,6144,16448,true,6144));
    }
    // Finish only a known long prefill, never start a short call here.
    for (auto setting : {static_cast<const char*>(nullptr), "", "0", "1", "2", "3", "03", " 2", "3 "}) {
        const int mode = setting && std::string(setting)=="2" ? 2 :
            setting && std::string(setting)=="3" ? 3 : 0;
        for (int delta : {0, 256, 3071, 3072, 3333, 4095, 4096, 4097, 5792}) {
            for (int cap : {-1, 0, 1, 24, 64, 65}) {
                for (int flags2=0; flags2<16; ++flags2) {
                    const int p=(flags2&1)?6144:0, lower=(flags2&2)?p:512, upper=lower+delta;
                    const int actual=mi::ane_continuation(setting,lower,upper,p,
                        (flags2&4)?upper:upper+1,cap,flags2&8);
                    assert(actual==(delta>=3072 && delta<=4096 && cap>=1 && cap<=64 && flags2==15 ? mode : 0));
                }
            }
        }
    }
    check_parents();
    using namespace q4m;
    const char* flags[] = {nullptr, "", "0", "on", "01", "10", " 1", "1"};
    int checked = 0;
    for (int n : {-1, 0, 1, 24, 25, 32, 256, 1024})
        assert(mi::allow_document_tail(n) == (n == 1 || n == 24));
    assert(mi::document_checkpoint(0, 6144, 12310, false, 6144) == 12160);
    assert(mi::document_checkpoint(0, 6144, 12310, true, 6144) == 0);
    assert(mi::document_checkpoint(0, 6144, 12310, false, 2048) == 0);
    assert(mi::document_checkpoint(1, 6144, 12310, false, 6144) == 0);
    assert(mi::document_pair_fits(12160, 12160, 65536));
    assert(!mi::document_pair_fits(12160, 12160, 16384));
    assert(mi::document_pair_fits(8192, 8192, 16896));
    assert(!mi::document_pair_fits(8192, 8192, 16895));
    assert(!mi::document_pair_fits(0, 8192, 16896));
    assert(!mi::document_pair_fits(INT32_MAX, INT32_MAX, INT32_MAX));
    // A requested depth is a cap. Check the context boundary, repeated
    // rotation, transient empty entries and fallback to the old pair path.
    assert(mi::document_slots(nullptr, "4") == 1);
    assert(mi::document_slots("0", "4") == 1);
    assert(mi::document_slots("1", nullptr) == 2);
    assert(mi::document_slots("1", "3") == 3);
    assert(mi::document_slots("1", "4") == 4);
    for (auto bad : {"", "0", "-3", "03", "5", "4a", "40", " 4"})
        assert(mi::document_slots("1", bad) == 2);
    for (int slots=1;slots<=4;++slots) {
        for (int budget=0;budget<=15;++budget) {
            auto q=mi::document_budget(slots, 6, budget, 65536, 12160);
            int depth=1;
            for (int i=0;i<4;++i) if (q.reserve(12160)) ++depth;
            assert(depth==std::min(slots,std::max(1,budget-6)));
        }
    }
    auto q = mi::document_budget(4,6,10,3*(12160+256),12160);
    assert(!q.reserve(0) && !q.reserve(-1));
    assert(q.reserve(12160) && q.reserve(12160) && !q.reserve(1));
    auto z = mi::document_budget(4,6,10,65536,12160);
    assert(!z.reserve(INT32_MAX) && z.reserve(12160));
    std::array<int,3> pool{20,30,40};
    int current=10;
    mi::promote_document(current,pool,1);
    assert(current==30 && pool[0]==10 && pool[1]==20 && pool[2]==40);
    mi::promote_document(current,pool,2);
    assert(current==40 && pool[0]==30 && pool[1]==10 && pool[2]==20);
    mi::promote_document(current,pool,0);
    assert(current==30 && pool[0]==40 && pool[1]==10 && pool[2]==20);
    // The optional second copy cannot take an ordinary slot, and remains
    // ineligible if it would compete with the edit path or pressure guard.
    for (auto flag : flags) {
        for (int bits = 0; bits < 16; ++bits) {
            for (size_t budget : {0u, 6u, 7u, 8u, 9u}) {
                const bool ok = mi::keep_document_pair(flag,bits&1,bits&2,bits&4,bits&8,6,budget);
                assert(ok == (flag && std::string(flag) == "1" && bits==7 && budget>=8));
            }
        }
    }
    for (auto flag : flags) {
        bool enabled = flag && std::string(flag) == "1";
        for (const auto& path : {"", "off", "none", "auto", "./packs"}) {
            bool explicit_path = std::string(path) == "./packs";
            for (int mask = 0; mask < 16; ++mask) {
                const auto format = (mask & 1) ? "i8" : "f16";
                int kv = (mask & 2) ? 8 : 16;
                bool pld = mask & 4;
                bool peft = !(mask & 8);
                bool accepted = false, rejected = false;
                try {
                    accepted = ht_ane_request(flag, path, format, kv, pld, peft);
                } catch (const std::runtime_error&) { rejected = true; }
                assert(accepted == (explicit_path && enabled && !mask));
                assert(rejected == (explicit_path && (!enabled || mask)));
                ++checked;
            }
        }
    }
    assert(!ht_ane_loadable(false, true, "f16", 256));
    assert(!ht_ane_loadable(true, false, "f16", 256));
    assert(!ht_ane_loadable(true, true, "i8", 256));
    assert(!ht_ane_loadable(true, true, "f16", 0));
    assert(!ht_ane_loadable(true, true, "f16", 96));
    assert(!ht_ane_loadable(true, true, "f16", 383));
    assert(ht_ane_loadable(true, true, "f16", 256));
    assert(ht_ane_loadable(true, true, "f16", 512));
    assert(!ht_ane_loadable(true, true, "f16", 528));
    std::printf("PASS %d mixed requests and 9 verified-pack guards\n",checked);
}
