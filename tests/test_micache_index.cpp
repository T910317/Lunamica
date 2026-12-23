// Issue #11: the in-memory .micache index must restore exactly what the directory scan restores.
// Model-free: a fake Model reads the token ids back from the synthetic cache files.
// Builds on macOS with the project; on Linux add -Dst_mtimespec=st_mtim -Dst_ctimespec=st_ctim.

#include "micache_index.hpp"
#include "prefix_cache.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

class FakeModel final : public mi::Model {
public:
    FakeModel() {
        info_.arch = "fake";
        info_.num_layers = 2;
        info_.vocab_size = 64;
        info_.hidden_size = 8;
        info_.max_seq_len = 1 << 20;
    }
    const mi::ModelInfo& info() const override { return info_; }
    void reset() override {}
    int position() const override { return 0; }
    const float* forward(const int*, int, int*, mi::StepStats*) override { return nullptr; }
    int forward_greedy(int, mi::StepStats*) override { return 0; }
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        ++loads;
        std::ifstream ifs(path, std::ios::binary);
        mi::PrefixCacheHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        out_tokens.resize(hdr.pos);
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out_tokens.data()),
                                          static_cast<std::streamsize>(hdr.pos * sizeof(int))));
    }
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    int loads = 0;

private:
    mi::ModelInfo info_;
};

// MICACHE1: header, token ids, then state_bytes of state.
void write_cache(const fs::path& path, uint64_t model_hash, const std::vector<int>& toks, uint64_t state_bytes) {
    mi::PrefixCacheHeader hdr{};
    std::memcpy(hdr.magic, "MICACHE1", 8);
    hdr.model_hash = model_hash;
    hdr.pos = static_cast<uint32_t>(toks.size());
    hdr.state_bytes = state_bytes;
    const fs::path tmp = path.string() + ".w";
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(toks.data()), static_cast<std::streamsize>(toks.size() * sizeof(int)));
        std::vector<char> state(state_bytes, 'x');
        ofs.write(state.data(), static_cast<std::streamsize>(state.size()));
    }
    fs::rename(tmp, path);
}

bool FakeModel::save_state_to_file(const std::string& path, const std::vector<int>& tokens) {
    write_cache(path, mi::compute_model_hash(info_), tokens, 64 * 1024);
    return true;
}

// Let the index trust its listing: move the directory mtime well into the past.
void age_dir(const fs::path& dir) {
    fs::last_write_time(dir, fs::file_time_type::clock::now() - std::chrono::seconds(30));
}

struct Result {
    int n = 0;
    std::vector<int> toks;
};

Result restore(const mi::PrefixCacheManager& pc, FakeModel& m, const std::vector<int>& prompt) {
    Result r;
    r.n = pc.try_restore(m, prompt, r.toks);
    if (r.n == 0) r.toks.clear();
    return r;
}

} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("micache_index_test_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    FakeModel model;
    const uint64_t mh = mi::compute_model_hash(model.info());
    std::mt19937 rng(11);

    // A few shared conversation roots; each cache file is a prefix of one root.
    std::vector<std::vector<int>> roots(6);
    for (auto& r : roots) {
        r.resize(4096);
        for (auto& t : r) t = static_cast<int>(rng() % 50);
    }
    auto random_prefix = [&](size_t root, size_t lo, size_t hi) {
        std::uniform_int_distribution<size_t> d(lo, hi);
        return std::vector<int>(roots[root].begin(), roots[root].begin() + static_cast<long>(d(rng)));
    };

    for (int i = 0; i < 300; ++i) {
        auto toks = random_prefix(rng() % roots.size(), 2, 3000);
        if (i % 3 == 0) toks.back() ^= 1;  // diverges on the last token
        const uint64_t file_hash = (i % 17 == 0) ? mh + 1 : mh;  // some files belong to another model
        write_cache(dir / mi::token_prefix_filename(file_hash, toks), file_hash, toks, 64);
    }
    // No length hint in the name: always opened by the scan.
    write_cache(dir / "unhinted.micache", mh, random_prefix(0, 100, 900), 64);
    // Truncated state: must be skipped by both paths.
    {
        auto toks = random_prefix(1, 3500, 3600);
        write_cache(dir / mi::token_prefix_filename(mh, toks), mh, toks, 64);
        fs::resize_file(dir / mi::token_prefix_filename(mh, toks),
                        sizeof(mi::PrefixCacheHeader) + toks.size() * sizeof(int) + 10);
    }

    mi::PrefixCacheManager scan(dir.string(), 0);
    mi::PrefixCacheManager idx(dir.string(), 0);
    scan.set_index_enabled(false);
    idx.set_index_enabled(true);

    auto compare_all = [&](int rounds) {
        for (int q = 0; q < rounds; ++q) {
            auto prompt = random_prefix(rng() % roots.size(), 10, 4096);
            if (q % 5 == 0 && prompt.size() > 20) prompt[prompt.size() / 2] ^= 1;
            const Result a = restore(scan, model, prompt);
            const Result b = restore(idx, model, prompt);
            CHECK(a.n == b.n);
            CHECK(a.toks == b.toks);
        }
    };

    age_dir(dir);
    compare_all(200);
    const auto st1 = idx.index_stats();
    CHECK(st1.scans >= 1);
    CHECK(st1.reuses >= 150);  // try_restore touches file mtimes, not the directory
    std::printf("after 200 prompts: %llu scans, %llu reuses\n", static_cast<unsigned long long>(st1.scans),
                static_cast<unsigned long long>(st1.reuses));

    // Another process adds a file: a new name changes the directory mtime, so the index rescans.
    {
        auto toks = std::vector<int>(roots[2].begin(), roots[2].begin() + 3900);
        write_cache(dir / mi::token_prefix_filename(mh, toks), mh, toks, 64);
        auto prompt = std::vector<int>(roots[2].begin(), roots[2].begin() + 4000);
        const Result a = restore(scan, model, prompt);
        const Result b = restore(idx, model, prompt);
        CHECK(a.n == 3900);
        CHECK(b.n == 3900);
    }

    // A file is replaced under the same name with different tokens (new inode, same size).
    {
        auto toks = std::vector<int>(roots[3].begin(), roots[3].begin() + 2000);
        const fs::path p = dir / mi::token_prefix_filename(mh, toks);
        write_cache(p, mh, toks, 64);
        age_dir(dir);
        auto prompt = std::vector<int>(roots[3].begin(), roots[3].begin() + 2100);
        auto other = toks;
        other[5] ^= 1;
        CHECK(restore(idx, model, prompt).n >= 2000);  // probe recorded as a match
        write_cache(p, mh, other, 64);
        age_dir(dir);
        CHECK(restore(scan, model, prompt).n == restore(idx, model, prompt).n);
        // Back to matching tokens: the old "no match" probe must not hide it.
        write_cache(p, mh, toks, 64);
        age_dir(dir);
        CHECK(restore(scan, model, prompt).n == restore(idx, model, prompt).n);
        CHECK(restore(idx, model, prompt).n >= 2000);
    }

    // Files deleted behind the index's back.
    {
        int removed = 0;
        for (const auto& e : fs::directory_iterator(dir)) {
            if (removed < 40 && e.path().extension() == ".micache") {
                fs::remove(e.path());
                ++removed;
            }
        }
        age_dir(dir);
        compare_all(100);
    }

    // Restores interleaved with saves and LRU evictions through the indexed manager, as a server does.
    // Every save changes the directory, but only the files that are new since the last restore are looked up.
    {
        const fs::path d2 = dir.string() + "_saves";
        fs::remove_all(d2);
        fs::create_directories(d2);
        // About 64 KiB per file; the cap forces evictions once a few hundred files exist.
        mi::PrefixCacheManager saver(d2.string(), 24ull << 20);
        mi::PrefixCacheManager plain(d2.string(), 0);
        saver.set_index_enabled(true);
        plain.set_index_enabled(false);
        int hits = 0;
        for (int q = 0; q < 400; ++q) {
            auto prompt = random_prefix(rng() % roots.size(), 10, 4096);
            const Result a = restore(plain, model, prompt);
            const Result b = restore(saver, model, prompt);
            CHECK(a.n == b.n);
            CHECK(a.toks == b.toks);
            if (b.n > 0) ++hits;
            std::uniform_int_distribution<size_t> cut(2, prompt.size());
            saver.save(model, std::vector<int>(prompt.begin(), prompt.begin() + static_cast<long>(cut(rng))));
        }
        size_t n_files = 0;
        for (const auto& e : fs::directory_iterator(d2)) n_files += e.path().extension() == ".micache";
        const auto st = saver.index_stats();
        std::printf("save interleaved: %d/400 hits, %zu files left, %llu scans, %llu reuses, %llu lookups\n", hits,
                    n_files, static_cast<unsigned long long>(st.scans), static_cast<unsigned long long>(st.reuses),
                    static_cast<unsigned long long>(st.lookups));
        CHECK(hits > 0);
        CHECK(n_files < 400);   // evictions happened
        CHECK(st.lookups <= 400);  // at most one per save, not one per file on every restore
        fs::remove_all(d2);
    }

    // Another process changes the directory between two of this process's own saves, so one directory mtime
    // covers both. The index must still see what the other process did, now and after more own saves.
    {
        const fs::path d3 = dir.string() + "_shared";
        fs::remove_all(d3);
        fs::create_directories(d3);
        mi::PrefixCacheManager saver(d3.string(), 0);
        mi::PrefixCacheManager plain(d3.string(), 0);
        saver.set_index_enabled(true);
        plain.set_index_enabled(false);
        auto cut = [&](size_t root, long n) { return std::vector<int>(roots[root].begin(), roots[root].begin() + n); };
        auto file = [&](const std::vector<int>& toks) { return d3 / mi::token_prefix_filename(mh, toks); };
        auto same = [&](size_t root, int want) {
            const Result a = restore(plain, model, cut(root, 4000));
            const Result b = restore(saver, model, cut(root, 4000));
            CHECK(a.n == want);
            CHECK(b.n == want);
            CHECK(a.toks == b.toks);
        };
        for (long n = 100; n <= 1000; n += 100) saver.save(model, cut(0, n));
        same(0, 1000);

        // Added.
        write_cache(file(cut(1, 200)), mh, cut(1, 200), 64);
        saver.save(model, cut(0, 1100));
        same(1, 200);
        saver.save(model, cut(0, 1200));
        same(1, 200);
        same(0, 1200);

        // Replaced under the same name: first with tokens that do not match, then with the right ones again.
        auto other = cut(1, 200);
        other[5] ^= 1;
        write_cache(file(cut(1, 200)), mh, other, 64);
        saver.save(model, cut(0, 1300));
        same(1, 0);
        write_cache(file(cut(1, 200)), mh, cut(1, 200), 64);
        saver.save(model, cut(0, 1400));
        same(1, 200);

        // Deleted: the listing must not keep the entry.
        fs::remove(file(cut(1, 200)));
        saver.save(model, cut(0, 1500));
        same(1, 0);
        same(0, 1500);

        // A directory mtime in the future is never trusted, so changes still show up.
        const auto future = fs::file_time_type::clock::now() + std::chrono::hours(1);
        fs::last_write_time(d3, future);
        same(2, 0);
        write_cache(file(cut(2, 300)), mh, cut(2, 300), 64);
        fs::last_write_time(d3, future);
        same(2, 300);

        // Neither path follows a symlink.
        const fs::path elsewhere = dir.string() + "_target";
        write_cache(elsewhere, mh, cut(3, 400), 64);
        fs::create_symlink(elsewhere, file(cut(3, 400)));
        same(3, 0);
        fs::remove(elsewhere);
        fs::remove_all(d3);
    }

    // micache_prefix_hashes matches a direct hash of each prefix.
    {
        const auto& p = roots[0];
        auto hs = mi::micache_prefix_hashes(p, {0, 7, 7, 300, 4096, 5000});
        CHECK(hs.count(5000) == 0);
        for (uint32_t len : {0u, 7u, 300u, 4096u}) {
            CHECK(hs.count(len) == 1);
            CHECK(hs[len] == mi::micache_index_fnv1a(p.data(), len * sizeof(int)));
        }
    }

    // Rough timing on this machine; not a substitute for the Mac measurement.
    {
        age_dir(dir);
        std::vector<std::vector<int>> prompts;
        for (int q = 0; q < 200; ++q) prompts.push_back(random_prefix(rng() % roots.size(), 10, 4096));
        for (auto* pc : {&scan, &idx}) {
            const auto t0 = std::chrono::steady_clock::now();
            for (const auto& pr : prompts) restore(*pc, model, pr);
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            std::printf("%s: %.1f us per try_restore\n", pc == &scan ? "scan " : "index", us / 200.0);
        }
    }

    fs::remove_all(dir);
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_micache_index: ok\n");
    return 0;
}
