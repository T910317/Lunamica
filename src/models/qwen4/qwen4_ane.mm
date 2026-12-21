// Qwen4 input projections on the Neural Engine. See qwen4_ane.hpp.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include "qwen4_ane.hpp"
#include "qwen4_async_projection.hpp"
#include "ht35_projection_deadline.hpp"

#include "ane_builder.hpp"
#include "ane_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace q4m {

struct AneProj::Impl {
    struct Call {
        id<MLFeatureProvider> prov = nil;
        MLPredictionOptions* opts = nil;
    };
    struct Pack {
        MLModel* model = nil;
        int in_plane = 0;
        int out_plane = 0;
        std::string label;
        Call calls[kSlots][8];
    };
    id<MTLDevice> dev = nil;
    std::vector<mi::AneIoPlane> planes; // [plane][slot][sub]
    std::vector<Pack> packs_in;  // [layer]
    std::vector<Pack> packs_sh;  // [layer] (empty if !has_sh_)
    std::vector<Pack> packs_out; // [layer] (empty if !has_out_)
    int n_subs = 2;
    id<MTLSharedEvent> gpu_ev[kSlots] = {}, ane_ev[kSlots] = {};
    MTLSharedEventListener* listener = nil;
    dispatch_queue_t queue = nil;
    std::mutex err_mtx;
    std::mutex ev_mtx;
    std::string err;
    std::atomic<int> in_flight{0};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> signal_failed{false};
    std::atomic<uint64_t> completed{0};

    // Each admitted model belongs to one queue. The event listener never waits
    // on these queues. The local policy is separate from routed experiments.
    using Clock = std::chrono::steady_clock;
    struct Worker {
        dispatch_queue_t queue = nil;
        std::atomic<unsigned> pending{0};
    } workers[kSlots];
    unsigned width = 0;
    bool dedicated = false;
    struct Counters {
        using Count = std::atomic<unsigned long long>;
        // submitted/queued count packs at the GPU-ready listener. queue_ns
        // includes all worker scheduling delays. Calls count sub-blocks.
        Count submitted{0}, subblocks{0}, queued{0}, queue_ns{0};
        Count calls{0}, succeeded{0}, failed{0}, skipped{0}, overlap{0}, peak{0}, active{0};
        Count service{0}, backing{0}, exceptions{0};
    } stats;
    std::atomic<bool> batch_failed{false};
    // A timeout must not let Metal consume an IOSurface still being written.
    // Only admission and handoff touch this lock. No prediction or event waits.
    std::mutex admission;
    bool writing[kSlots] = {};
    uint64_t deferred[kSlots] = {};
    struct LastSubmission {
        int layer = -1, kind = -1;
        uint64_t wait = 0;
        // Keep the most recent numeric record even if a submit threw and
        // the framework released its callback without invoking it.
        std::shared_ptr<AsyncProjection> progress;
        int worker = -1;
        int subs = 0;
    } last[kSlots]; // under admission; never own a callback or its buffers
    // Odd = entered synchronous call, even = returned or threw.
    // Read under admission so a later user of this slot cannot reset it.
    std::atomic<int> worker_step[kSlots] = {};
    Ht35ProjectionDeadline deadline;

    void report_slots(const char* prefix, const uint64_t* gpu_targets, const uint64_t* ane_targets) {
        for (int s = 0; s < kSlots; ++s) {
            LastSubmission record;
            int step = 0;
            bool writer;
            {
                std::unique_lock<std::mutex> lk(admission, std::try_to_lock);
                if (!lk) {
                    std::fprintf(stderr, "%s slot=%d admission_busy=1\n", prefix, s);
                    continue;
                }
                writer = writing[s];
                record = last[s];
                step = worker_step[s].load(std::memory_order_relaxed);
            }
            if (record.worker >= 0) {
                std::fprintf(stderr, "%s sync_slot=%d admitted=%llu subs=%d worker=%d started=%d returned=%d\n",
                             prefix, s, record.wait, record.subs, record.worker, (step + 1) / 2, step / 2);
            }
            const auto sub = record.progress ? record.progress->snapshot() : AsyncProjection::Snapshot{};
            // Events and callback masks can advance independently. The
            // admitted value identifies the generation, even during drain.
            @try {
                std::fprintf(stderr, "%s slot=%d writer=%d layer=%d kind=%d left=%d "
                             "admitted=%llu gpu=%llu/%llu ane=%llu/%llu\n",
                             prefix, s, int(writer), record.layer, record.kind, record.progress ? sub.left : (record.worker >= 0 ? record.subs - step / 2 : -1),
                             record.wait, gpu_ev[s].signaledValue, gpu_targets[s], ane_ev[s].signaledValue, ane_targets[s]);
            } @catch (NSException*) {
                std::fprintf(stderr, "%s slot=%d event_read_failed=1\n", prefix, s);
            }
            if (!record.progress) continue;
            std::fprintf(stderr, "%s async_slot=%d admitted=%llu subs=%d left=%d sealed=%u "
                         "started=%u returned=%u entered=%u validated=%u finished=%u skipped=%u duplicate=%u "
                         "service_error=%u backing_error=%u callback_error=%u submit_error=%u\n",
                         prefix, s, record.wait, sub.subs, sub.left, sub.sealed,
                         sub.started, sub.returned, sub.entered, sub.validated, sub.finished, sub.skipped, sub.duplicate,
                         sub.service_error, sub.backing_error, sub.callback_error, sub.submit_error);
        }
    }

    void configure_workers(bool verified_shared) {
        const char* n = std::getenv("LUNAMICA_HT35_PROJ_WORKERS");
        const char* route = std::getenv("LUNAMICA_HT35");
        if (n) {
            if (!route || !*route || n[0] < '1' || n[0] > '3' || n[1])
                throw std::invalid_argument("LUNAMICA_HT35_PROJ_WORKERS requires HT35 and 1, 2 or 3");
            width = unsigned(n[0] - '0');
            deadline.configure(width);
        } else {
            auto enabled = [](const char* key) {
                const char* value = std::getenv(key);
                return value && !std::strcmp(value, "1");
            };
            if (!verified_shared || route || !enabled("LUNAMICA_LOCAL") ||
                !enabled("LUNAMICA_MIXED_ANE") || !enabled("LUNAMICA_MIXED_ANE_SHARED")) return;
            // Bind each pack to a serial queue. Different slots still use distinct
            // IOSurfaces, and the GPU cannot consume a slot before its writer leaves.
            dedicated = true;
            width = 3;
            std::fprintf(stderr, "[local-ane] linear=serial shared=serial queues=%u\n", width);
        }
        for (unsigned i = 0; i < width; ++i) {
            workers[i].queue = dispatch_queue_create("lunamica.ht35.projection",
                dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
            if (!workers[i].queue) throw std::runtime_error("HT35 projection queue creation failed");
        }
    }

    void publish(int slot, uint64_t value, bool owner) {
        {
            std::lock_guard<std::mutex> lk(admission);
            if (writing[slot] && !owner) {
                deferred[slot] = std::max(value, deferred[slot]);
                return;
            }
            writing[slot] = false;
            value = std::max(value, deferred[slot]);
            deferred[slot] = 0;
        }
        raise(ane_ev[slot], value);
    }

    bool predict(Pack& pk, int slot, int sub) {
        const Call& c = pk.calls[slot][sub];
        void* want = plane(pk.out_plane, slot, sub).pixel_buffer;
        @autoreleasepool {
            @try {
                NSError* e = nil;
                id<MLFeatureProvider> provider = c.prov;
                MLPredictionOptions* options = c.opts;
#ifdef HT35_PROJECTION_TEST
                extern void projection_test_call(id<MLFeatureProvider> __strong&, MLPredictionOptions* __strong&);
                projection_test_call(provider, options);
#endif
                id<MLFeatureProvider> r = [pk.model predictionFromFeatures:provider options:options error:&e];
                if (!r || e) {
                    ++stats.service;
                    fail(pk.label + " pack: " + mi::ane_ns_err_str(e) + " (slot=" + std::to_string(slot) +
                         ", sub=" + std::to_string(sub) + ", code=" + std::to_string(e.code) + ")");
                } else if (!mi::same_backing_iosurface([r featureValueForName:@"y"].multiArrayValue.pixelBuffer, want)) {
                    ++stats.backing;
                    fail(pk.label + " pack: CoreML did not write into the output backing");
                } else return true;
            } @catch (NSException* ex) {
                ++stats.exceptions;
                fail(pk.label + " pack exception: " + mi::ane_ns_ex_str(ex));
            }
        }
        return false;
    }

    void run_pack(Pack& pk, int layer, PackKind kind, int slot, int n, uint64_t wait,
                  uint64_t signal, unsigned worker, Clock::time_point ready) {
        stats.queue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - ready).count();
        struct Completion {
            Impl& state;
            int slot, count;
            uint64_t signal;
            unsigned worker;
            bool owner = false;
            int started = 0;
            ~Completion() {
                state.stats.skipped += count - started;
                --state.workers[worker].pending;
                state.publish(slot, signal, owner);
                state.in_flight.fetch_sub(1, std::memory_order_acq_rel);
            }
        } completion{*this, slot, n, signal, worker};
        {
            std::lock_guard<std::mutex> lk(admission);
            if (cancelled.load() || batch_failed.load()) return;
            if (!writing[slot]) {
                completion.owner = writing[slot] = true;
                last[slot] = {layer, int(kind), wait, nullptr, int(worker), n};
                worker_step[slot].store(0, std::memory_order_relaxed);
            }
        }
        if (!completion.owner) {
            batch_failed.store(true);
            ++stats.overlap;
            fail("HT35 concurrent projections attempted on the same slot");
            return;
        }
        while (completion.started < n && !cancelled.load() && !batch_failed.load()) {
            const auto active = ++stats.active;
            auto peak = stats.peak.load();
            while (peak < active && !stats.peak.compare_exchange_weak(peak, active)) {}
            ++stats.calls;
            bool ok = false;
            const int sub = completion.started++;
            worker_step[slot].store(2 * sub + 1, std::memory_order_relaxed);
            try {
                ok = predict(pk, slot, sub);
            } catch (const std::exception& e) {
                ++stats.exceptions;
                fail(pk.label + " pack exception: " + e.what());
            } catch (...) {
                ++stats.exceptions;
                fail(pk.label + " pack: unexpected projection exception");
            }
            worker_step[slot].store(2 * sub + 2, std::memory_order_relaxed);
            --stats.active;
            if (!ok) {
                batch_failed.store(true);
                ++stats.failed;
                break;
            }
            ++stats.succeeded;
            completed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void report_workers() {
        if (!width || !stats.submitted.load()) return;
        if (dedicated && !std::getenv("MOMETAL_QWEN4_ANE_PROFILE")) {
            if (stats.failed.load() || stats.overlap.load())
                std::fprintf(stderr, "[local-ane] projection error on serial queue\n");
            return;
        }
        std::fprintf(stderr,
            "[ht35-proj] workers=%u submitted=%llu subblocks=%llu queued=%llu queue_us=%.3f "
            "calls=%llu completed=%llu retries=0 cancelled=%llu failed=%llu overlap=%llu peak=%llu "
            "service_failed=%llu backing_failed=%llu exceptions=%llu\n",
            width, stats.submitted.exchange(0), stats.subblocks.exchange(0), stats.queued.exchange(0),
            double(stats.queue_ns.exchange(0)) / 1000.0, stats.calls.exchange(0), stats.succeeded.exchange(0),
            stats.skipped.exchange(0), stats.failed.exchange(0), stats.overlap.exchange(0), stats.peak.exchange(0),
            stats.service.exchange(0), stats.backing.exchange(0), stats.exceptions.exchange(0));
    }

    mi::AneIoPlane& plane(int p, int slot, int sub) {
        return planes[(size_t(p) * kSlots + size_t(slot)) * size_t(n_subs) + size_t(sub)];
    }
    void fail(const std::string& e) {
        std::lock_guard<std::mutex> lk(err_mtx);
        if (err.empty()) err = e;
    }
    void raise(id<MTLSharedEvent> ev, uint64_t v) {
        if (!mi::monotonic_signal_shared_event(ev, v, ev_mtx) && !signal_failed.exchange(true))
            std::fprintf(stderr, "[qwen4] ANE shared event publication failed; reload required\n");
    }
    ~Impl() {
        for (auto& P : planes) mi::destroy_ane_io_plane(P);
    }
};

AneProj::AneProj(id<MTLDevice> dev, const std::string& dir, const std::string& fmt, const std::vector<bool>& is_attn,
                 const uint32_t channels[PLANES], int max_chunk, bool skip_bundle_check,
                 int dense_rows, uint32_t index_channels, bool shared)
    : impl_(std::make_shared<Impl>()) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& I = *impl_;
    I.dev = dev;
    I.configure_workers(dense_rows > 0 && shared);
    const int n_layers = static_cast<int>(is_attn.size());
    for (int p = 0; p < PLANES; ++p) channels_[p] = channels[p];

    // Inspect optional pack family (L<i>_sh) and detect actual OUT_ATTN channel count (with/without index_qk_proj).
    auto all_exist = [&](const char* suffix) {
        for (int L = 0; L < n_layers; ++L) {
            std::error_code fec;
            if (!std::filesystem::is_regular_file(dir + "/L" + std::to_string(L) + suffix + fmt + ".mlmodelc/model.mil", fec) || fec)
                return false;
        }
        return n_layers > 0;
    };
    // Do not discover an unverified _sh_ family in a mixed model directory.
    has_sh_ = (!dense_rows || shared) && channels_[OUT_D] > 0 && all_exist("_sh_");
    if (dense_rows && shared && !has_sh_)
        throw std::runtime_error("mixed ANE: missing verified f16 shared expert family");
    has_out_ = channels_[OUT_D] > 0 && channels_[IN_OUT] > 0 && all_exist("_out_");
    if (dense_rows && (!has_out_ || !skip_bundle_check || fmt != "f16"))
        throw std::runtime_error("mixed ANE: missing verified f16 output projection family");
    if (!has_sh_ && !has_out_) channels_[OUT_D] = 0;
    if (!has_out_) channels_[IN_OUT] = 0;

    for (int L = 0; L < n_layers; ++L) {
        if (is_attn[size_t(L)]) {
            int tmp_rows = 0;
            bool tmp_c4d = false;
            uint32_t oc = 0u;
            (void)mi::detect_mil_layout(dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc",
                                        tmp_rows, tmp_c4d, &oc);
            if (dense_rows && oc != channels_[OUT_ATTN] && oc != channels_[OUT_ATTN] + index_channels)
                throw std::runtime_error("mixed ANE: unexpected attention projection width");
            if (oc > 0u) channels_[OUT_ATTN] = oc;
            break;
        }
    }

    struct PackJob {
        std::string path;
        std::string label;
        Impl::Pack* dst = nullptr;
        int in_plane = 0;
        int out_plane = 0;
    };
    I.packs_in.resize(size_t(n_layers));
    if (has_sh_) I.packs_sh.resize(size_t(n_layers));
    if (has_out_) I.packs_out.resize(size_t(n_layers));
    std::vector<PackJob> jobs;
    jobs.reserve(size_t(n_layers) * (1u + (has_sh_ ? 1u : 0u) + (has_out_ ? 1u : 0u)));
    for (int L = 0; L < n_layers; ++L) {
        jobs.push_back({dir + "/L" + std::to_string(L) + "_in_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_in",
                        &I.packs_in[size_t(L)], IN_X, is_attn[size_t(L)] ? OUT_ATTN : OUT_GDN});
        if (has_sh_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_sh_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_sh",
                            &I.packs_sh[size_t(L)], IN_X, OUT_D});
        if (has_out_)
            jobs.push_back({dir + "/L" + std::to_string(L) + "_out_" + fmt + ".mlmodelc", "L" + std::to_string(L) + "_out",
                            &I.packs_out[size_t(L)], IN_OUT, OUT_D});
    }

    // Every bundle must match the integrity sum written when it was built unless already verified by verify_ane_linear_packs.
    if (!skip_bundle_check) {
        std::atomic<size_t> next_chk{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            th.emplace_back([&]() {
                for (size_t j; (j = next_chk.fetch_add(1)) < jobs.size();) {
                    std::string why;
                    if (!mi::ane_linear_bundle_check(jobs[j].path, &why)) {
                        I.fail(why);
                        return;
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        if (!I.err.empty()) throw std::runtime_error(I.err);
    }

    rows_ = 0;
    bool is_c4d = false;
    (void)mi::detect_mil_layout(dir + "/L0_in_" + fmt + ".mlmodelc", rows_, is_c4d);
    if (!is_c4d || rows_ < 16 || rows_ > 1024)
        throw std::runtime_error("ANE pack " + dir + "/L0_in_" + fmt + ".mlmodelc: cannot read its rows");
    if (dense_rows && rows_ != dense_rows)
        throw std::runtime_error("mixed ANE: pack row count mismatch");
    subs_ = std::max(1, (max_chunk + rows_ - 1) / rows_);
    if (subs_ > 8) throw std::runtime_error("ANE packs: too many sub-blocks per chunk");
    I.n_subs = subs_;

    // IO planes via shared mi::create_ane_io_plane (IOSurface-backed CVPixelBuffer + MLMultiArray + no-copy MTLBuffer).
    I.planes.resize(size_t(PLANES) * kSlots * size_t(subs_));
    for (int p = 0; p < PLANES; ++p) {
        if (channels_[p] == 0) continue;
        for (int s = 0; s < kSlots; ++s) {
            for (int b = 0; b < subs_; ++b) {
                mi::AneIoPlane& P = I.plane(p, s, b);
                P = mi::create_ane_io_plane(dev, rows_, static_cast<int>(channels_[p]),
                                            /*conv4d=*/true, /*want_texture=*/false, /*require_mtl_buffer=*/true);
                if (b == 0 && s == 0) stride_[p] = static_cast<uint32_t>(P.bytes_per_row / 2u);
                else if (stride_[p] != P.bytes_per_row / 2u) throw std::runtime_error("ANE packs: IOSurface row strides differ");
            }
        }
    }

    // Load all packs on up to 8 threads; each gets a provider and output backing per (slot, sub).
    {
        std::atomic<size_t> next{0};
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, jobs.size()));
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t t = 0; t < nw; ++t) {
            th.emplace_back([&, this]() {
                @autoreleasepool {
                    MLModelConfiguration* cfg = [MLModelConfiguration new];
                    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
                    for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                        const PackJob& jb = jobs[j];
                        NSError* e = nil;
                        MLModel* m = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:jb.path.c_str()]]
                                                       configuration:cfg error:&e];
                        if (m == nil) {
                            I.fail("cannot load " + jb.path + ": " + mi::ane_ns_err_str(e));
                            return;
                        }
                        Impl::Pack& pk = *jb.dst;
                        pk.model = m;
                        pk.in_plane = jb.in_plane;
                        pk.out_plane = jb.out_plane;
                        pk.label = jb.label;
                        for (int s = 0; s < kSlots; ++s) {
                            for (int b = 0; b < subs_; ++b) {
                                MLFeatureValue* fv = [MLFeatureValue featureValueWithMultiArray:(MLMultiArray*)I.plane(pk.in_plane, s, b).multi_array];
                                pk.calls[s][b].prov = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : fv} error:&e];
                                if (pk.calls[s][b].prov == nil) {
                                    I.fail("feature provider for " + jb.path + ": " + mi::ane_ns_err_str(e));
                                    return;
                                }
                                MLPredictionOptions* o = [MLPredictionOptions new];
                                o.outputBackings = @{@"y" : (MLMultiArray*)I.plane(pk.out_plane, s, b).multi_array};
                                pk.calls[s][b].opts = o;
                            }
                        }
                    }
                }
            });
        }
        for (auto& t : th) t.join();
    }
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);

    for (int s = 0; s < kSlots; ++s) {
        I.gpu_ev[s] = [dev newSharedEvent];
        I.ane_ev[s] = [dev newSharedEvent];
        if (!I.gpu_ev[s] || !I.ane_ev[s]) throw std::runtime_error("qwen4: cannot create shared events");
    }
    I.queue = dispatch_queue_create("mometal.qwen4.ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT,
                                                                                                    QOS_CLASS_USER_INTERACTIVE, 0));
    if (!I.queue) throw std::runtime_error("qwen4: cannot create ANE listener queue");
    I.listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:I.queue];
    if (!I.listener) throw std::runtime_error("qwen4: cannot create ANE listener");

    // Warm up every pack once in parallel across distinct (slot, sub) IOSurfaces so the ANE compiles and caches every
    // program and we verify CoreML writes directly into each IOSurface output backing.
    {
        const size_t max_w = static_cast<size_t>(kSlots * subs_);
        const size_t nw = std::max<size_t>(1, std::min({size_t(I.width && !I.dedicated ? I.width : 8), max_w, jobs.size()}));
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        th.reserve(nw);
        for (size_t w = 0; w < nw; ++w) {
            const int ws = static_cast<int>(w / size_t(subs_));
            const int wb = static_cast<int>(w % size_t(subs_));
            th.emplace_back([&, ws, wb]() {
                @autoreleasepool {
                    for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
                        Impl::Pack& pk = *jobs[j].dst;
                        NSError* e = nil;
                        id<MLFeatureProvider> r = [pk.model predictionFromFeatures:pk.calls[ws][wb].prov options:pk.calls[ws][wb].opts error:&e];
                        if (r == nil) {
                            I.fail("warm-up of pack " + pk.label + " failed: " + mi::ane_ns_err_str(e));
                            return;
                        }
                        MLMultiArray* got = [r featureValueForName:@"y"].multiArrayValue;
                        if (!mi::same_backing_iosurface(got.pixelBuffer, I.plane(pk.out_plane, ws, wb).pixel_buffer)) {
                            I.fail("CoreML did not write into the IOSurface output backing for " + pk.label);
                            return;
                        }
                    }
                }
            });
        }
        for (auto& t : th) t.join();
    }
    if (!I.err.empty()) throw std::runtime_error("ANE packs: " + I.err);
    load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

AneProj::~AneProj() {
    if (impl_ && impl_->in_flight.load() > 0) abandon();
}

id AneProj::buffer(Plane p, int slot, int sub) const { return impl_->plane(p, slot, sub).mtl_buffer; }
std::vector<id> AneProj::all_buffers() const {
    std::vector<id> out;
    for (const auto& P : impl_->planes)
        if (P.mtl_buffer != nil) out.push_back(P.mtl_buffer);
    return out;
}
id AneProj::gpu_event(int slot) const { return impl_->gpu_ev[slot]; }
id AneProj::ane_event(int slot) const { return impl_->ane_ev[slot]; }

dispatch_queue_t AneProj::routed_queue() const {
    return impl_->width && !impl_->dedicated ? impl_->workers[impl_->width-1].queue : nil;
}

uint64_t AneProj::completed() const { return impl_->completed.load(std::memory_order_relaxed); }
bool AneProj::usable() const {
    return !impl_->cancelled.load(std::memory_order_acquire) &&
           !impl_->signal_failed.load(std::memory_order_acquire);
}

void AneProj::report_stall(unsigned lanes, size_t index, size_t count) const {
    const auto& p = impl_;
    std::fprintf(stderr, "[qwen4-stall] lanes=%u cb=%zu/%zu outstanding=%d workers=%u signal_error=%d\n",
                 lanes, index, count, p->in_flight.load(), p->width, int(p->signal_failed.load()));
    p->report_slots("[qwen4-stall]", gpu_val_, ane_val_);
}

std::string AneProj::take_error() {
    impl_->report_workers();
    std::lock_guard<std::mutex> lk(impl_->err_mtx);
    std::string e;
    e.swap(impl_->err);
    if (impl_->dedicated && !e.empty()) e = "qwen4 projection failed";
    if (impl_->signal_failed.load(std::memory_order_acquire)) return "ANE event failed; reload required";
    return e;
}

void AneProj::release_waits() {
    // A timeout can wake Metal producers before abandon() begins. Close
    // admission first so their notifications cannot start new predictions
    // on the same per-slot IOSurfaces. Only a successful drain reopens it.
    impl_->deadline.cancel(impl_);
    for (int s = 0; s < kSlots; ++s) impl_->publish(s, ane_val_[s], false);
}

void AneProj::abandon() {
    // A late listener or callback owns a shared_ptr to Impl. Never restart
    // the drain budget on teardown or let late completion reopen this model.
    if (drain_failed_) return;
    Impl& I = *impl_;
    // Set cancelled BEFORE raising gpu_ev so queued listeners short-circuit instead of firing
    // concurrent CoreML predictions against the same per-slot IOSurfaces.
    I.deadline.cancel(impl_);
    for (int s = 0; s < kSlots; ++s) I.raise(I.gpu_ev[s], gpu_val_[s]);
#ifdef HT35_PROJECTION_TEST
    extern std::chrono::milliseconds projection_test_drain_budget();
    const auto deadline = std::chrono::steady_clock::now() + projection_test_drain_budget();
#else
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
#endif
    while (I.in_flight.load(std::memory_order_acquire) > 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const int remaining = I.in_flight.load(std::memory_order_acquire);
    drain_failed_ = remaining > 0;
    if (drain_failed_)
        std::fprintf(stderr, "[qwen4] ANE: %d pack runs still in flight after a failed prefill\n",
                     remaining);
    if (drain_failed_) {
        // gpu_ev was advanced by cancellation. Never mistake this second
        // snapshot for the original GPU progress at the command-buffer error.
        std::fprintf(stderr, "[qwen4-drain] outstanding=%d cancelled=1 signal_error=%d\n",
                     remaining, int(I.signal_failed.load()));
        I.report_slots("[qwen4-drain]", gpu_val_, ane_val_);
    }
    release_waits();
    const auto err = take_error();
    if (I.width && !err.empty())
        std::fprintf(stderr, "[qwen4-drain] projection_error=1 workers=%u\n", I.width);
    std::lock_guard<std::mutex> lk(I.admission);
    I.deadline.finish_locked(I, !drain_failed_);
}

void AneProj::ping() {
    Impl& I = *impl_;
    if (!usable() || I.packs_in.empty() || I.in_flight.load(std::memory_order_acquire) > 0) return;
    @autoreleasepool {
        Impl::Pack& pk = I.packs_in[0];
        NSError* e = nil;
        (void)[pk.model predictionFromFeatures:pk.calls[0][0].prov options:pk.calls[0][0].opts error:&e];
    }
}

void AneProj::submit(int layer, int slot, int n_subs, uint64_t wait, uint64_t signal, PackKind kind) {
    if (!usable()) throw std::runtime_error("qwen4: ANE did not drain; reload required");
    std::shared_ptr<Impl> I = impl_;
    auto& vec = (kind == PACK_IN) ? I->packs_in : ((kind == PACK_SH) ? I->packs_sh : I->packs_out);
    if (layer < 0 || size_t(layer) >= vec.size() || slot < 0 || slot >= kSlots || n_subs < 1 || n_subs > subs_)
        throw std::out_of_range("AneProj::submit: bad layer, kind, slot or sub-block count");
    Impl::Pack* pk = &vec[size_t(layer)];
    I->in_flight.fetch_add(1, std::memory_order_acq_rel);
    @try {
        [I->gpu_ev[slot] notifyListener:I->listener atValue:wait block:^(id<MTLSharedEvent>, uint64_t) {
            if (I->width) {
                const unsigned worker = (unsigned(layer) + unsigned(kind)) % I->width;
                const auto ready = Impl::Clock::now();
                ++I->stats.submitted;
                I->stats.subblocks += n_subs;
                if (I->workers[worker].pending.fetch_add(1)) ++I->stats.queued;
                dispatch_async(I->workers[worker].queue, ^{
                    I->run_pack(*pk, layer, kind, slot, n_subs, wait, signal, worker, ready);
                });
                return;
            }
            // Async sub-blocks share one slot lease through the final callback.
            // Never hold admission while submitting to Core ML or signalling Metal.
            bool owner = false, overlap = false;
            auto progress = std::make_shared<AsyncProjection>(n_subs);
            {
                std::lock_guard<std::mutex> lk(I->admission);
                if (!I->cancelled.load(std::memory_order_acquire) && !I->batch_failed.load()) {
                    if (I->writing[slot]) {
                        I->batch_failed.store(true);
                        overlap = true;
                    } else {
                        owner = I->writing[slot] = true;
                        I->last[slot] = {layer, int(kind), wait, progress};
                    }
                }
            }
            if (!owner) {
                if (overlap) I->fail("concurrent async projections attempted on the same slot");
                I->publish(slot, signal, false);
#ifdef HT35_PROJECTION_TEST
                extern void projection_test_skipped();
                projection_test_skipped();
#endif
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                return;
            }
            auto publish = [I, slot, signal]() {
                I->publish(slot, signal, true);
                I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
            };
            using Error = AsyncProjection::Error;
            auto fail = [I, progress, slot, layer, kind, wait](int sub, Error error) {
                progress->fail(sub, error);
                I->batch_failed.store(true, std::memory_order_release);
                // Neither the model error nor the exception reason belongs
                // in a diagnostic or in an error returned to a client.
                I->fail("ANE async projection failed (class=" + std::to_string(unsigned(error)) + ")");
                std::fprintf(stderr, "[qwen4-async] slot=%d layer=%d kind=%d admitted=%llu sub=%d class=%u\n",
                             slot, layer, int(kind), wait, sub, unsigned(error));
            };
            for (int b = 0; b < n_subs; ++b) {
                if (I->cancelled.load(std::memory_order_acquire) || I->batch_failed.load(std::memory_order_acquire)) {
                    progress->skip(b);
                    continue;
                }
                const Impl::Call& c = pk->calls[slot][b];
                void* want = I->plane(pk->out_plane, slot, b).pixel_buffer;
                progress->start(b);
                @try {
                    [pk->model predictionFromFeatures:c.prov options:c.opts completionHandler:^(id<MLFeatureProvider> r, NSError* e) {
                        // Ignore duplicates before touching model state, even
                        // if the slot has since admitted a different pack.
                        if (!progress->enter(b)) {
                            std::fprintf(stderr, "[qwen4-async] slot=%d admitted=%llu sub=%d duplicate=1\n",
                                         slot, wait, b);
                            return;
                        }
                        @try {
                            if (!r || e) fail(b, Error::Service);
                            else if (!mi::same_backing_iosurface([r featureValueForName:@"y"].multiArrayValue.pixelBuffer, want))
                                fail(b, Error::Backing);
                            else {
                                progress->validated(b);
                                I->completed.fetch_add(1, std::memory_order_relaxed);
#ifdef HT35_PROJECTION_TEST
                                extern void projection_test_callback();
                                projection_test_callback();
#endif
                            }
                        } @catch (...) {
                            fail(b, Error::Callback);
                        }
                        if (progress->finish(b)) publish();
                    }];
                    progress->returned(b);
                } @catch (...) {
                    // The framework may have accepted the work before it
                    // threw. Without its callback the lease stays closed,
                    // including across cancellation and drain expiry.
                    fail(b, Error::Submit);
                }
            }
            if (progress->seal()) publish();
        }];
    } @catch (NSException*) {
        I->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        std::fprintf(stderr, "[qwen4-schedule] slot=%d layer=%d kind=%d wait=%llu listener_error=1\n",
                     slot, layer, int(kind), wait);
        throw std::runtime_error("AneProj::submit notifyListener exception");
    }
}

}  // namespace q4m
