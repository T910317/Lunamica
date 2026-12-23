// Retention model of the 6-slot RAM snapshot ring for a "one long chat + short
// interjections + an occasional long document" day. Slot choice uses the real
// code: mi::state_bank::select_capture_slot (src/core/state_bank.hpp) and
// mi::avoid_parked / retain_snapshot / tag_checkpoint / retire_checkpoint
// (src/core/snapshot_hold.hpp). The save sequence follows server.cpp:
//   end of turn            -> save_ram_snapshot(..., 1)          (server.cpp "RAM snapshot of the end-of-turn state")
//   system prefix          -> save_ram_snapshot(prefix, ..., 2)  ("night: incomplete system span" block)
//   yield checkpoint       -> save_ram_snapshot(state, ..., 2)   unless `temporary`
//                             (temporary needs LUNAMICA_TRANSIENT_YIELD && (backlog>8 || advance_mode))
// It is a model of retention only: no KV pages, no memory pressure, no model.
//
//   g++ -std=c++20 -O1 -Isrc/core tests/protocol/snapshot_ring_sim.cpp -o snapshot_ring_sim
//   ./snapshot_ring_sim [slots=6] [yields_per_document=2] [turns=60] [document_every=6] [short_every=2]
#include "snapshot_hold.hpp"
#include "state_bank.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct Slot {
    int owner = -1;      // conversation id; a snapshot is usable only by a prompt that extends it
    int position = 0;
    int pin_priority = 0;
    uint64_t last_used_seq = 0;
    mi::SnapshotHold hold{};
    uint64_t transient = 0;
    bool valid = false;
};

struct Bank {
    std::vector<Slot> ring;
    size_t max_slots;
    uint64_t seq = 0, yield_serial = 0;
    int live_owner = -1, live_pos = 0;

    // capture_ram_snapshot(), ordinary path.
    uint64_t save(int owner, int position, int pin, bool tag = false) {
        for (auto& s : ring) {
            if (s.valid && s.owner == owner && s.position == position) {
                mi::retain_snapshot(s, pin);
                s.last_used_seq = ++seq;
                return 0;
            }
        }
        const size_t candidate = mi::state_bank::select_capture_slot(ring, max_slots, [](const Slot& s) { return s.valid; });
        const size_t target = mi::avoid_parked(ring, candidate, pin);
        if (target == ring.size()) return 0;
        Slot& slot = ring[target];
        slot = Slot{};
        slot.owner = owner;
        slot.position = position;
        slot.pin_priority = pin;
        slot.last_used_seq = ++seq;
        slot.valid = true;
        return tag ? mi::tag_checkpoint(slot, yield_serial) : 0;
    }
    // restore_prefix_state(): live state first, else the longest stored prefix of this conversation.
    int restore(int owner, int length) {
        int best = (live_owner == owner && live_pos <= length) ? live_pos : 0;
        Slot* hit = nullptr;
        for (auto& s : ring)
            if (s.valid && s.owner == owner && s.position < length && s.position > best) { best = s.position; hit = &s; }
        if (hit) hit->last_used_seq = ++seq;
        return best;
    }
    void run(int owner, int length) { live_owner = owner; live_pos = length; }
    std::string dump() const {
        std::string out;
        for (const auto& s : ring) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s%d@%d/p%d ", s.valid ? "" : "!", s.owner, s.position, s.pin_priority);
            out += buf;
        }
        return out;
    }
};

struct Result { long reprefill = 0; int cold = 0, turns = 0; std::string last; };

// demote: retire every yield checkpoint once the owner has the model back
// (what LUNAMICA_TRANSIENT_YIELD does today only for backlog > 8 / advance mode).
static Result day(size_t slots, int yields, int turns, int doc_every, int short_every, bool demote) {
    Bank bank;
    bank.max_slots = slots;
    Result out;
    const int chat = 1, system_prefix = 1024;
    int chat_len = 3000, next_id = 100;
    for (int t = 1; t <= turns; ++t) {
        // --- one chat turn: +400 prompt tokens, +300 answer tokens
        const int prompt = chat_len + 400;
        const int from = bank.restore(chat, prompt);
        if (from < system_prefix) bank.save(chat, system_prefix, 2);
        const int redo = prompt - from;
        if (t > 1) { // the first turn is a cold start by definition
            out.reprefill += redo;
            ++out.turns;
            if (redo > 4096) ++out.cold;
        }
        chat_len = prompt + 300;
        bank.run(chat, chat_len);
        bank.save(chat, chat_len, 1);

        if (short_every && t % short_every == 0) { // an unrelated short request between turns
            const int id = next_id++;
            bank.run(id, 260);
            bank.save(id, 260, 1);
        }
        if (doc_every && t % doc_every == 0) { // a long document, interrupted `yields` times by short requests
            const int doc = next_id++;
            const int doc_len = 60000;
            for (int y = 1; y <= yields; ++y) {
                const int checkpoint = doc_len * y / (yields + 1) / 2048 * 2048;
                bank.run(doc, checkpoint);
                const uint64_t tag = bank.save(doc, checkpoint, 2, demote);
                const int guest = next_id++;
                bank.run(guest, 260);
                bank.save(guest, 260, 1); // the guest's end-of-turn snapshot
                bank.restore(doc, checkpoint + 1);
                bank.run(doc, checkpoint);
                if (demote) mi::retire_checkpoint(bank.ring, tag);
            }
            bank.run(doc, doc_len + 200);
            bank.save(doc, doc_len + 200, 1);
        }
    }
    out.last = bank.dump();
    return out;
}

int main(int argc, char** argv) {
    const size_t slots = argc > 1 ? size_t(std::atoi(argv[1])) : 6;
    const int yields = argc > 2 ? std::atoi(argv[2]) : 2;
    const int turns = argc > 3 ? std::atoi(argv[3]) : 60;
    const int doc_every = argc > 4 ? std::atoi(argv[4]) : 6;
    const int short_every = argc > 5 ? std::atoi(argv[5]) : 2;
    std::printf("slots=%zu yields_per_document=%d chat_turns=%d document_every=%d short_every=%d\n",
                slots, yields, turns, doc_every, short_every);
    for (int demote = 0; demote <= 1; ++demote) {
        const Result r = day(slots, yields, turns, doc_every, short_every, demote);
        std::printf("%-34s chat tokens re-read=%8ld  turns re-reading >4096 tokens=%2d of %d\n",
                    demote ? "yield checkpoints demoted to 0:" : "as shipped (yield stays pin 2):",
                    r.reprefill, r.cold, r.turns);
        std::printf("    ring at end (owner@position/pin): %s\n", r.last.c_str());
    }
    return 0;
}
