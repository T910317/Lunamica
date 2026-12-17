// No Metal or model required. Verify the opt-in before starting the loader.
#include "ht_ane_policy.hpp"
#include "snapshot_hold.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <stdexcept>

int main() {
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
