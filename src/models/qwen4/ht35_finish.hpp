#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4m {

// The ordinary text triple only reads h2's final row, and only on the last
// triple. Disabled for every path with another hidden-state consumer.
struct Ht35Finish {
    struct Path {
        bool mixed=false, text=false, dump=false, loop=false, edit=false;
        bool draft=false, spec=false, bridge=false;
    };

    template<class Steps>
    static Ht35Finish plan(const char* flag, Path p, const Steps& steps, size_t layers,
                           const uint32_t (&rows)[3], bool last) noexcept {
        if (!flag || std::strcmp(flag,"1") || !p.mixed || !p.text || p.dump || p.loop ||
            p.edit || p.draft || p.spec || p.bridge || !layers || steps.size()!=layers)
            return {};
        for (uint32_t m : rows) if (!m || m>2048) return {};
        // Exclude short server-selected boundaries and continuation triples.
        if (rows[0]+rows[1]+rows[2]<=4096) return {};
        for (size_t i=0; i<layers; ++i) {
            const auto& s=steps[i];
            if (s.layer_idx!=i || s.pass || !s.is_final_pass || s.save_anchor || s.workspace_entry ||
                s.cross_mixer || s.save_s0 || s.save_sprev || s.apply_loop_cd) return {};
        }
        Ht35Finish f;
        f.final_step=layers-1;
        f.unused=last ? 2u : 3u;
        return f;
    }

    bool omit(size_t step, unsigned slot) const noexcept {
        return slot<unused && step==final_step;
    }

    // Only record work actually bypassed. In the mixed GPU-only fallback
    // the shared FFN is also bypassed, but it has no Core ML sub-blocks.
    void record(uint32_t rows, bool shared_ane, uint32_t subs) noexcept {
        ++chunks;
        moe_rows+=rows;
        if (shared_ane) {
            shared_ane_rows+=rows;
            ++shared_calls;
            shared_subblocks+=subs;
        }
    }

    unsigned chunks=0, moe_rows=0, shared_ane_rows=0, shared_calls=0, shared_subblocks=0;

private:
    size_t final_step=0;
    unsigned unused=0;
};

} // namespace q4m
