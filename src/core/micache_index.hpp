#pragma once

// In-memory index of a .micache directory (issue #11).
//
// PrefixCacheManager::try_restore used to list the whole cache directory and open every file
// shorter than the prompt on each request. This index keeps two things between requests:
//
//  1. The directory listing. It is reused while the directory's mtime is unchanged and the
//     listing was taken well after that mtime (the "racily clean" guard from git: a change in the
//     same timestamp tick as the scan cannot hide a file).
//  2. A probe per file: model hash, token count and a hash of the cached token ids, keyed by
//     file name and checked against the file's inode and size. A probe is only used to *skip* a
//     file that cannot match. A file the probe does not rule out is still opened and compared
//     token by token, so a stale probe can cost a cache miss but never restore a wrong prefix.
//
// Pure C++20 and POSIX, no Model or Metal, so it builds and is tested on Linux.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

inline uint64_t micache_index_fnv1a(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

class MicacheDirIndex {
public:
    struct File {
        std::filesystem::path path;
        std::string name;
        uint64_t size = 0;
        uint64_t ino = 0;
    };

    struct Probe {
        uint64_t size = 0;
        uint64_t ino = 0;
        uint64_t model_hash = 0;
        uint32_t pos = 0;
        uint64_t tok_hash = 0;
    };

    struct Stats {
        uint64_t scans = 0;      // directory listings actually taken
        uint64_t reuses = 0;     // listings served from memory
    };

    // Margin between the directory mtime and the scan time before a listing is trusted.
    static constexpr std::chrono::seconds kRacyMargin{2};

    // Regular, non-symlink "*.micache" files of at least min_size bytes.
    std::vector<File> list(const std::string& dir, uint64_t min_size) {
        std::error_code ec;
        const auto dir_mtime = std::filesystem::last_write_time(dir, ec);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ec && have_listing_ && !dirty_ && dir_ == dir && dir_mtime == dir_mtime_ &&
                scanned_at_ > dir_mtime_ && (scanned_at_ - dir_mtime_) >= kRacyMargin) {
                ++stats_.reuses;
                return filter(min_size);
            }
        }
        const auto scanned_at = std::filesystem::file_time_type::clock::now();
        std::vector<File> files;
        std::error_code iec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, iec)) {
            if (iec) break;
            if (entry.path().extension() != ".micache") continue;
            struct stat st{};
            if (::lstat(entry.path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            files.push_back(File{entry.path(), entry.path().filename().string(),
                                 static_cast<uint64_t>(st.st_size), static_cast<uint64_t>(st.st_ino)});
        }
        std::lock_guard<std::mutex> lk(mtx_);
        ++stats_.scans;
        files_ = std::move(files);
        dir_ = dir;
        dir_mtime_ = dir_mtime;
        scanned_at_ = scanned_at;
        // A failed mtime read or iteration error means the listing must not be reused.
        have_listing_ = !ec && !iec;
        dirty_ = false;
        // Forget probes of files that are gone.
        for (auto it = probes_.begin(); it != probes_.end();) {
            const bool present = std::any_of(files_.begin(), files_.end(),
                                             [&](const File& f) { return f.name == it->first; });
            it = present ? std::next(it) : probes_.erase(it);
        }
        return filter(min_size);
    }

    // Call after this process writes, renames or deletes a cache file.
    void invalidate() {
        std::lock_guard<std::mutex> lk(mtx_);
        dirty_ = true;
    }

    void record(const File& f, uint64_t model_hash, uint32_t pos, const int* tokens) {
        const uint64_t th = micache_index_fnv1a(tokens, static_cast<size_t>(pos) * sizeof(int));
        std::lock_guard<std::mutex> lk(mtx_);
        probes_[f.name] = Probe{f.size, f.ino, model_hash, pos, th};
    }

    // A copy of the probe for f, if one exists for the same inode and size.
    bool probe(const File& f, Probe& out) const {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = probes_.find(f.name);
        if (it == probes_.end() || it->second.size != f.size || it->second.ino != f.ino) return false;
        out = it->second;
        return true;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

private:
    std::vector<File> filter(uint64_t min_size) const {
        std::vector<File> out;
        out.reserve(files_.size());
        for (const auto& f : files_) {
            if (f.size >= min_size) out.push_back(f);
        }
        return out;
    }

    mutable std::mutex mtx_;
    std::string dir_;
    std::filesystem::file_time_type dir_mtime_{};
    std::filesystem::file_time_type scanned_at_{};
    bool have_listing_ = false;
    bool dirty_ = false;
    std::vector<File> files_;
    std::unordered_map<std::string, Probe> probes_;
    Stats stats_;
};

// Hashes of prompt[0:len) for every len in lens, in one pass over the prompt.
// Matches micache_index_fnv1a(prompt.data(), len * sizeof(int)).
inline std::unordered_map<uint32_t, uint64_t> micache_prefix_hashes(const std::vector<int>& prompt,
                                                                     std::vector<uint32_t> lens) {
    std::sort(lens.begin(), lens.end());
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
    std::unordered_map<uint32_t, uint64_t> out;
    uint64_t h = 14695981039346656037ull;
    size_t done = 0;
    for (uint32_t len : lens) {
        if (len > prompt.size()) break;
        h = micache_index_fnv1a(prompt.data() + done, (len - done) * sizeof(int), h);
        done = len;
        out[len] = h;
    }
    return out;
}

} // namespace mi
