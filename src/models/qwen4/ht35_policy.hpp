#pragma once
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace q4m {
// Immutable per loaded model. No prediction, re-routing or change to top-k.
struct Ht35Plan {
    bool census = false, split = false, cpu = false, sg = false;
    uint32_t rows = 0, min_rows = 1;
    uint32_t gain = 0;
    unsigned blocks() const { return rows > 512 ? rows/512 : 1; }
    std::vector<int> expert;
    bool eligible(uint32_t count) const { return count >= min_rows && count <= rows; }
    static bool valid_slots(const uint32_t* slots, unsigned n, unsigned tokens) {
        if (!slots || n>tokens || tokens>2048) return false;
        bool used[2048]={};
        for (unsigned j=0;j<n;++j) {
            const unsigned t=slots[j]/8;
            if (t>=tokens || used[t]) return false;
            used[t]=true;
        }
        return true;
    }
    // The two GPU work lists and the removed items must partition the
    // unmodified BM64 sort. Its shared expert has a separate table.
    static bool valid_work(const uint32_t* counts, const uint32_t* work, unsigned removed) {
        if (!counts || !work || removed>2048) return false;
        unsigned big=0,small=0;
        for (unsigned i=0;i<256;++i) {
            if (counts[i]>2048) return false;
            const unsigned tail=counts[i]%64;
            big+=counts[i]/64+unsigned(tail>32);
            small+=unsigned(tail && tail<=32);
        }
        const unsigned tail=removed%64;
        return work[0]==removed/64+unsigned(tail>32) && work[1]==unsigned(tail && tail<=32)
            && work[0]<=big && work[1]<=small && work[2]==big-work[0] && work[3]==small-work[1];
    }
    static Ht35Plan parse(std::string_view s, unsigned layers) {
        auto fail = [] { throw std::invalid_argument("HT35 expects census or {shadow,split}/rows/min/layer:expert[,...]"); };
        if (!layers || layers > 40 || s.size() > 128) fail();
        Ht35Plan p;
        p.expert.assign(layers, -1);
        if (s == "census") { p.census = true; return p; }
        const size_t at=s.find('@');
        if (at!=std::string_view::npos) {
            auto exp=s.substr(at+1);
            if (exp!="3" && exp!="5" && exp!="7") fail();
            p.gain=unsigned(exp.front()-'0');
            s=s.substr(0,at);
        }
        auto cut = [&](char delim) {
            auto i = s.find(delim);
            if (i == std::string_view::npos || !i || i+1 >= s.size()) fail();
            auto item = s.substr(0, i);
            s.remove_prefix(i+1);
            return item;
        };
        auto read = [&](std::string_view t) {
            unsigned n = 0;
            const auto r = std::from_chars(t.data(), t.data()+t.size(), n);
            if (r.ec != std::errc{} || r.ptr != t.data()+t.size()) fail();
            return n;
        };
        auto op = cut('/');
        p.sg = (op == "shadow-sg" || op == "split-sg");
        if (p.sg) op.remove_suffix(3);
        p.cpu = (op == "cpu");
        if (op != "shadow" && op != "split" && !p.cpu) fail();
        p.split = (op == "split");
        p.rows = read(cut('/'));
        p.min_rows = read(cut('/'));
        if (p.rows < 64 || p.rows > 2048 || (p.rows > 512 && p.rows % 512) || (p.rows % 16) || !p.min_rows || p.min_rows > p.rows) fail();
        for (int n=0; ; ++n) {
            auto layer = read(cut(':'));
            bool last = s.find(',') == std::string_view::npos;
            auto e = read(last ? s : cut(','));
            if (n >= 8 || layer >= layers || e >= 256 || p.expert[layer] >= 0) fail();
            p.expert[layer] = int(e);
            if (last) break;
        }
        return p;
    }
};
} // namespace q4m
