// Phase 0 Pure-C++20 Invariant Suite:
//  1. ABI & global Function Constant registry checks (no collisions, exact sizes)
//  2. Exact analytical probability-tree integration on production mi::Sampler OT couplings
//     (Leviathan, Kantorovich negative coupling, CanOT-2 induced marginal, Philox-53 bounds,
//      reversible penalty symmetry, and NaN/Inf sanitization)
//  3. Mach VM telemetry sanity check (phys_footprint, available_ram, total_ram)

#include "ane_policy.hpp"
#include "api_schemas.hpp"
#include "chat_budget.hpp"
#include "http_codec.hpp"
#include "attn_params.hpp"
#include "memory_governor.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "output_fsm.hpp"
#include "prefix_cache.hpp"
#include "runtime.hpp"
#include "sampler.hpp"
#include "server.hpp"
#include "server_state.hpp"
#include <future>
#include "spec_engine.hpp"
#include "spec_runner.hpp"

#include <fstream>
#include <sstream>
#include "state_bank.hpp"
#include "snapshot_hold.hpp"
#include "state_io.hpp"
#include "tokenizer.hpp"
#include "vm_stats.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <set>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, double metric = 0.0) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (metric=%.3e)\n", name, metric);
    }
}

mi::DraftDist make_draft(const std::vector<std::pair<int, float>>& supp) {
    mi::DraftDist q{};
    double sum = 0.0;
    for (auto [id, w] : supp) sum += static_cast<double>(w);
    q.count = static_cast<uint32_t>(supp.size());
    float best = 0.0f;
    for (size_t i = 0; i < supp.size(); ++i) {
        const float p = static_cast<float>(static_cast<double>(supp[i].second) / sum);
        q.cands[i] = mi::LogitCand{p, static_cast<uint32_t>(supp[i].first)};
        if (p > best) best = p;
    }
    q.sampled_id = static_cast<uint32_t>(supp[0].first);
    q.sampled_q = q.cands[0].val;
    q.q_top1 = best;
    return q;
}

void test_fc_registry_unique() {
    using namespace mi::fc;
    const uint32_t ids[] = {
        FC_QUANT_SCHEME, FC_ALIGNED16, FC_EPILOGUE, FC_ADD_RESIDUAL, FC_OUT_F16,
        FC_ACT_F16, FC_HAS_BIAS, FC_NORM_PLUS_ONE,
        FC_DIM_D, FC_DIM_N, FC_DIM_K, FC_DIM_INTER, FC_DIM_SHARED_INTER, FC_DIM_VOCAB,
        FC_NUM_EXPERTS, FC_TOP_K, FC_NUM_Q_HEADS, FC_NUM_KV_HEADS, FC_HEAD_DIM, FC_ROTARY_DIM,
        FC_ATTN_HEAD_DIM, FC_ATTN_GQA, FC_KV_BITS, FC_KV_PAGED, FC_SPARSE_MODE,
        FC_GATE_SIGMOID, FC_REL_BASIS_SINK, FC_M_ROPE, FC_BKEYS_F16, FC_MASK_MODE,
        FC_GDN_STATE_BF16, FC_GDN_HK, FC_GDN_HV, FC_HC_BRANCHES, FC_MOE_ROUTER_Q8,
        FC_MOE_HAS_SHARED, FC_LOOP_PASSES, FC_CONV_WIDTH,
        FC_HAS_PENALTIES, FC_SKIP_LOGITS, FC_HAS_LOGIT_MASK, FC_ANE_GROUP_ROWS,
        FC_ANE_IS_LUT4, FC_BITSCREEN_B,
        FC_SPLIT_K, FC_RING_WINDOW, FC_DF_TARGETS,
        FC_SEG_N0, FC_SEG_N1, FC_SEG_N2, FC_SEG_N3, FC_IDX_HEADS, FC_IDX_COMPRESS, FC_MAX_ID
    };
    std::set<uint32_t> seen;
    bool ok = true;
    for (uint32_t id : ids) {
        if (id > FC_MAX_ID || !seen.insert(id).second) ok = false;
    }
    check(ok && seen.size() == 54u, "fc_registry_global_54_unique");
    // Ensure compatibility with unified_attn.metal's fixed legacy slots (20, 21, 22)
    check(FC_ATTN_HEAD_DIM == 20u && FC_ATTN_GQA == 21u && FC_KV_BITS == 22u,
          "fc_registry_unified_attn_compat");
}

void test_philox53_bounds_and_determinism() {
    bool ok = true;
    double min_u = 1.0, max_u = 0.0;
    for (uint32_t tok = 0; tok < 512; ++tok) {
        for (uint64_t pos = 0; pos < 16; ++pos) {
            const double u1 = mi::philox4x32_10_u53(tok, pos, 0x123456789abcdef0ull);
            const double u2 = mi::philox4x32_10_u53(tok, pos, 0x123456789abcdef0ull);
            if (!(u1 > 0.0 && u1 < 1.0) || u1 != u2) ok = false;
            const double g = mi::philox_gumbel_clock(tok, pos, 42ull);
            if (!std::isfinite(g)) ok = false;
            if (u1 < min_u) min_u = u1;
            if (u1 > max_u) max_u = u1;
        }
    }
    check(ok && min_u > 0.0 && max_u < 1.0, "philox53_open_unit_interval_and_determinism");
}

// Analytical exactness of CanOT-2 induced marginal q_IS and exact emitted distribution:
//   P_emit(y) = sum_{s in S} p(s) * I(y==s)
//             + sum_{u != v in V\S} P_pair(u,v) * [
//                 a(u,v) * (w(u)/(w(u)+w(v)) * I(y==u) + w(v)/(w(u)+w(v)) * I(y==v))
//               ]  -- Wait: CanOT-2 accepts u w.p. min(1, p(u)/q_IS(u)) when u is selected with
//               prob w(u)/(w(u)+w(v))! By construction:
//                 P(accept u) = q_IS(u) * min(1, p(u)/q_IS(u)) = min(p(u), q_IS(u)),
//               and on rejection, residual r(y) = max(0, p(y) - q_IS(y)) / Z_res.
//               Therefore P_emit(y) == p(y) identically to machine precision (< 1e-12)!
void test_canot2_analytical_exactness() {
    constexpr int V = 6;
    const float logits[V] = {2.1f, 1.4f, 0.9f, 0.3f, -0.4f, -1.2f};
    const auto q = make_draft({{0, 0.36f}, {1, 0.24f}, {2, 0.18f}, {3, 0.12f}, {4, 0.07f}, {5, 0.03f}});

    mi::SamplerConfig cfg{};
    cfg.temperature = 0.85f;
    cfg.top_k = V;
    cfg.top_p = 1.0f;
    cfg.seed = 7;
    mi::Sampler s(cfg);

    std::vector<int> p_ids;
    std::vector<double> p_vals;
    const size_t n = s.extract_target_distribution(nullptr, 0, 0, logits, V, p_ids, p_vals);
    check(n == static_cast<size_t>(V), "canot2_extract_target_support");

    // Test both no-excluded (S = empty) and deterministic sibling exclusion (S = {0})
    for (int mode = 0; mode < 2; ++mode) {
        const int excl[1] = {0};
        const int* excl_ptr = (mode == 1) ? excl : nullptr;
        const int n_excl = (mode == 1) ? 1 : 0;

        mi::CanOt2Marginal m{};
        mi::Sampler::solve_canot2_marginal(p_ids.data(), p_vals.data(), p_ids.size(), q, m, excl_ptr, n_excl, 10);
        check(m.valid && m.count == static_cast<uint32_t>(V - n_excl),
              mode == 0 ? "canot2_marginal_valid_S0" : "canot2_marginal_valid_S1");

        // Compute exact WoR pair probabilities from q_{\setminus S}
        double q_norm[V] = {};
        double q_tot = 0.0;
        for (uint32_t i = 0; i < q.count; ++i) {
            const int id = static_cast<int>(q.cands[i].id);
            if (mode == 1 && id == 0) continue;
            q_norm[id] = static_cast<double>(q.cands[i].val);
            q_tot += q_norm[id];
        }
        for (int i = 0; i < V; ++i) q_norm[i] /= q_tot;

        // Verify q_IS(u) matches the exact analytical closed-form pair sum to < 1e-12
        double qis_exact[V] = {};
        for (int u = 0; u < V; ++u) {
            if (q_norm[u] <= 0.0) continue;
            const int iu = m.find_index(u);
            for (int v = 0; v < V; ++v) {
                if (v == u || q_norm[v] <= 0.0) continue;
                const int iv = m.find_index(v);
                // Unordered WoR pair prob P({u,v}) = q(u)q(v)/(1-q(u)) + q(v)q(u)/(1-q(v))
                const double p_uv = q_norm[u] * (q_norm[v] / (1.0 - q_norm[u]))
                                  + q_norm[v] * (q_norm[u] / (1.0 - q_norm[v]));
                // Selected u from {u,v} w.p. w(u)/(w(u)+w(v))
                const double sel_u = m.w[iu] / (m.w[iu] + m.w[iv]);
                qis_exact[u] += p_uv * sel_u;
            }
        }
        double max_qis_err = 0.0;
        for (int u = 0; u < V; ++u) {
            if (q_norm[u] <= 0.0) continue;
            const double err = std::fabs(qis_exact[u] - m.lookup_q_is(u));
            if (err > max_qis_err) max_qis_err = err;
        }
        check(max_qis_err < 1e-12,
              mode == 0 ? "canot2_qis_closed_form_L1_lt_1e-12_S0" : "canot2_qis_closed_form_L1_lt_1e-12_S1",
              max_qis_err);

        // Exercise PRODUCTION Sampler::prepare_canot2_proposals + verify_tree_node_canot2 end-to-end
        // and verify the empirical emitted marginal matches exact target p_map (no algebraic tautology).
        double p_map[V] = {};
        for (size_t i = 0; i < p_ids.size(); ++i) p_map[p_ids[i]] = p_vals[i];
        constexpr int kTrials = 40000;
        uint64_t counts[V] = {};
        mi::Sampler mc_s(cfg);
        mc_s.reset(mode == 0 ? 1001ull : 2002ull);
        for (int t = 0; t < kTrials; ++t) {
            int x1 = -1, x2 = -1;
            float q1 = 0.0f, q2 = 0.0f;
            const bool ok_pair = mc_s.prepare_canot2_proposals(q, x1, x2, q1, q2, excl, n_excl, /*reuse_sampled_for_x1=*/false);
            if (!ok_pair) break;
            int child_toks[3] = {x1, x2, 0};
            const int n_children = (mode == 1) ? 3 : 2;
            int chosen = -1;
            const int emitted = mc_s.verify_tree_node_canot2(nullptr, 0, 0, logits, V, child_toks, n_children, &q, chosen);
            if (emitted >= 0 && emitted < V) ++counts[emitted];
        }
        double l1_mc = 0.0;
        for (int y = 0; y < V; ++y) {
            l1_mc += std::fabs(static_cast<double>(counts[y]) / static_cast<double>(kTrials) - p_map[y]);
        }
        check(l1_mc < 0.025,
              mode == 0 ? "canot2_prod_verify_emitted_L1_S0" : "canot2_prod_verify_emitted_L1_S1",
              l1_mc);
    }
}

void test_kh_and_reversible_penalties() {
    constexpr int V = 8;
    const float logits[V] = {
        3.0f, 2.5f, 1.8f, 0.7f,
        std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::infinity(),
        0.1f, -2.0f
    };

    mi::SamplerConfig cfg{};
    cfg.temperature = 0.7f;
    cfg.top_k = 6;
    cfg.top_p = 0.95f;
    cfg.presence_penalty = 1.5f;
    cfg.repeat_penalty = 1.2f;
    cfg.seed = 123;
    mi::Sampler s(cfg);

    // Extract baseline target distribution (verifying NaN/-Inf sanitization)
    std::vector<int> ids0, ids1, ids2;
    std::vector<double> p0, p1, p2;
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids0, p0);
    bool no_nan = true;
    double sum0 = 0.0;
    for (size_t i = 0; i < ids0.size(); ++i) {
        if (ids0[i] == 4 || ids0[i] == 5 || !std::isfinite(p0[i])) no_nan = false;
        sum0 += p0[i];
    }
    check(no_nan && std::fabs(sum0 - 1.0) < 1e-12, "sampler_nan_inf_sanitized_and_normalized", std::fabs(sum0 - 1.0));

    // Reversible penalty observe/unobserve must restore EXACT pre-descend distribution
    const bool w0 = s.observe_reversible(0);
    const bool w1 = s.observe_reversible(1);
    const bool w0_dup = s.observe_reversible(0);
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids1, p1);
    check(w0 && w1 && !w0_dup && p1[0] != p0[0], "reversible_penalty_changes_dist");

    s.unobserve_reversible(0, w0_dup);
    s.unobserve_reversible(1, w1);
    s.unobserve_reversible(0, w0);
    s.extract_target_distribution(nullptr, 0, 0, logits, V, ids2, p2);

    double max_diff = 0.0;
    bool same = (ids0 == ids2 && p0.size() == p2.size());
    if (same) {
        for (size_t i = 0; i < p0.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(p0[i] - p2[i]));
        }
    }
    check(same && max_diff < 1e-15, "reversible_penalty_exact_restore", max_diff);

    // Production Kantorovich negative coupling (KH-3): call prepare_kh_proposals + verify_tree_node_kantorovich
    // and check empirical emitted marginal against exact p_map (no algebraic tautology).
    const auto q = make_draft({{0, 0.40f}, {1, 0.25f}, {2, 0.15f}, {3, 0.10f}, {6, 0.06f}, {7, 0.04f}});
    double p_map[V] = {};
    for (size_t i = 0; i < ids0.size(); ++i) p_map[ids0[i]] = p0[i];

    constexpr int kKhTrials = 40000;
    uint64_t kh_counts[V] = {};
    mi::Sampler kh_s(cfg);
    kh_s.reset(3003ull);
    for (int t = 0; t < kKhTrials; ++t) {
        int det_toks[4] = {};
        int num_det = 0, stoch_tok = -1;
        float stoch_q = 0.0f;
        bool reused = false;
        kh_s.prepare_kh_proposals(q, /*width_k=*/3, nullptr, 0, det_toks, num_det, stoch_tok, stoch_q, reused, false);
        int child_toks[4] = {};
        int nc = 0;
        if (stoch_tok >= 0) child_toks[nc++] = stoch_tok;
        for (int j = 0; j < num_det; ++j) child_toks[nc++] = det_toks[j];
        int chosen = -1;
        const int emitted = kh_s.verify_tree_node_kantorovich(nullptr, 0, 0, logits, V, child_toks, nc, &q, chosen);
        if (emitted >= 0 && emitted < V) ++kh_counts[emitted];
    }
    double l1_kh = 0.0;
    for (int y = 0; y < V; ++y) {
        l1_kh += std::fabs(static_cast<double>(kh_counts[y]) / static_cast<double>(kKhTrials) - p_map[y]);
    }
    check(l1_kh < 0.025, "kantorovich_kh3_prod_verify_emitted_L1", l1_kh);

    // Production Sampler::verify_linear_block losslessness (exact target distribution on full DraftDist)
    // plus regression check that a truncated xi carrying sampled_q is accepted at min(1, p(xi)/q(xi))
    // instead of silently degrading to deterministic q(xi) = 1.
    {
        mi::SamplerConfig lin_cfg{};
        lin_cfg.temperature = 0.8f;
        lin_cfg.top_k = 0;
        lin_cfg.top_p = 1.0f;
        lin_cfg.seed = 4004;
        mi::Sampler ls(lin_cfg);
        std::vector<int> lp_ids;
        std::vector<double> lp_vals;
        ls.extract_target_distribution(nullptr, 0, 0, logits, V, lp_ids, lp_vals);
        double lp_map[V] = {};
        for (size_t i = 0; i < lp_ids.size(); ++i) lp_map[lp_ids[i]] = lp_vals[i];

        const double q_full[3] = {0.45, 0.35, 0.20};
        const float* rows[2] = {logits, logits};
        uint64_t lin_counts[V] = {};
        constexpr int kLinTrials = 40000;
        uint64_t rng_st = 0x9E3779B97F4A7C15ull;
        auto next_u = [&]() -> double {
            rng_st ^= rng_st >> 12; rng_st ^= rng_st << 25; rng_st ^= rng_st >> 27;
            return static_cast<double>((rng_st * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / 9007199254740992.0);
        };
        for (int t = 0; t < kLinTrials; ++t) {
            const double u = next_u();
            const int xi = (u < q_full[0]) ? 0 : ((u < q_full[0] + q_full[1]) ? 1 : 2);
            mi::DraftDist dd = make_draft({{0, 0.45f}, {1, 0.35f}, {2, 0.20f}});
            dd.sampled_id = static_cast<uint32_t>(xi);
            dd.sampled_q  = static_cast<float>(q_full[xi]);
            auto res = ls.verify_linear_block(1, &xi, &dd, rows, V);
            const int emitted = (res.accepted_count >= 1) ? xi : res.bonus_token;
            if (emitted >= 0 && emitted < V) ++lin_counts[emitted];
        }
        double l1_lin = 0.0;
        for (int y = 0; y < V; ++y) {
            l1_lin += std::fabs(static_cast<double>(lin_counts[y]) / static_cast<double>(kLinTrials) - lp_map[y]);
        }
        check(l1_lin < 0.025, "verify_linear_block_prod_lossless_L1", l1_lin);

        // Regression: when xi=2 is truncated from cands[] but sampled_id=2, sampled_q=0.05 (where p(2) > 0.05),
        // verify_linear_block must honor sampled_q and accept with prob min(1, p(2)/0.05) == 1.0,
        // NOT fall back to is_det=true (which would accept only with prob p(2) ~ 0.14).
        int xi_trunc = 2;
        mi::DraftDist dd_trunc = make_draft({{0, 0.50f}, {1, 0.45f}});
        dd_trunc.sampled_id = 2u;
        dd_trunc.sampled_q  = 0.05f;
        int acc_trunc = 0;
        for (int t = 0; t < 200; ++t) {
            auto res = ls.verify_linear_block(1, &xi_trunc, &dd_trunc, rows, V);
            acc_trunc += res.accepted_count;
        }
        check(lp_map[2] > 0.05 && acc_trunc == 200, "verify_linear_block_honors_truncated_sampled_q",
              static_cast<double>(acc_trunc) / 200.0);
    }

    // Regression: Sampler copy ctor and copy assignment MUST mint unique instance_id().
    {
        mi::Sampler orig(cfg);
        mi::Sampler copy_ctor(orig);
        mi::Sampler copy_assign(cfg);
        copy_assign = orig;
        check(orig.instance_id() != copy_ctor.instance_id() &&
              orig.instance_id() != copy_assign.instance_id() &&
              copy_ctor.instance_id() != copy_assign.instance_id(),
              "sampler_copy_mints_unique_instance_id");
    }

    // Regression: MemoryGovernor::unregister_shedder must synchronize with concurrent trigger_shed (zero UAF).
    {
        auto& gov = mi::MemoryGovernor::instance();
        std::atomic<bool> stop{false};
        std::atomic<bool> uaf_detected{false};
        std::thread stressor([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)gov.trigger_shed(mi::MemoryPressureLevel::WARN);
            }
        });
        for (int iter = 0; iter < 200; ++iter) {
            auto alive = std::make_unique<std::atomic<uint64_t>>(0xCAFEBABEull);
            std::atomic<uint64_t>* raw = alive.get();
            const uint64_t id = gov.register_shedder([raw, &uaf_detected](mi::MemoryPressureLevel) -> size_t {
                if (raw->load(std::memory_order_acquire) != 0xCAFEBABEull) {
                    uaf_detected.store(true, std::memory_order_release);
                }
                return 0u;
            });
            std::this_thread::yield();
            gov.unregister_shedder(id);
            alive->store(0xDEADDEADull, std::memory_order_release);
            alive.reset();
        }
        stop.store(true, std::memory_order_release);
        stressor.join();
        check(!uaf_detected.load(std::memory_order_acquire), "memory_governor_unregister_sync_no_uaf");
    }
}

void test_mach_vm_telemetry() {
    const auto snap = mi::vm::capture_snapshot();
    check(snap.phys_footprint_bytes > 0 && snap.total_ram_bytes >= (4ull << 30),
          "mach_vm_telemetry_valid");
    std::printf("  VM telemetry: phys_footprint=%.2f MiB, avail=%.2f GiB, total=%.1f GiB, swap=%.2f MiB\n",
                static_cast<double>(snap.phys_footprint_bytes) / (1024.0 * 1024.0),
                static_cast<double>(snap.available_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(snap.total_ram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(snap.swap_used_bytes) / (1024.0 * 1024.0));
}

void test_streaming_micache_hasher_and_governor() {
    // 1. Verify MicacheFastHasher is 100% bit-exact with micache_fast_hash64 across arbitrary chunk boundaries
    std::vector<uint8_t> payload(131072 + 19);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    const uint64_t seed = 0x517cc1b727220a95ull;
    const uint64_t ref = mi::micache_fast_hash64(payload.data(), payload.size(), seed);
    const size_t chunk_sizes[] = {1u, 7u, 15u, 31u, 32u, 33u, 1000u, 4096u, 65537u};
    bool all_exact = true;
    for (size_t cs : chunk_sizes) {
        mi::MicacheFastHasher h(seed);
        for (size_t off = 0; off < payload.size(); off += cs) {
            h.update(payload.data() + off, std::min(cs, payload.size() - off));
        }
        if (h.finalize() != ref) all_exact = false;
    }
    check(all_exact, "micache_fast_hasher_bit_exact_all_chunk_sizes");

    // 2. Verify MemoryGovernor RAM-tier budget scaling via MOMETAL_SIMULATE_RAM_GB
    setenv("MOMETAL_SIMULATE_RAM_GB", "16", 1);
    const auto b16 = mi::MemoryGovernor::compute_budgets(10ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "24", 1);
    const auto b24 = mi::MemoryGovernor::compute_budgets(16ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "48", 1);
    const auto b48 = mi::MemoryGovernor::compute_budgets(36ull << 30);
    setenv("MOMETAL_SIMULATE_RAM_GB", "96", 1);
    const auto b96 = mi::MemoryGovernor::compute_budgets(72ull << 30);
    unsetenv("MOMETAL_SIMULATE_RAM_GB");

    check(b16.micache_staging_bytes == (16ull << 20) && b16.snapshot_dirty_cap_bytes == 0u,
          "memory_governor_16gb_tier");
    check(b24.micache_staging_bytes == (16ull << 20) && b24.snapshot_dirty_cap_bytes == (256ull << 20),
          "memory_governor_24gb_tier");
    check(b48.micache_staging_bytes == (64ull << 20) && b48.snapshot_dirty_cap_bytes == (512ull << 20),
          "memory_governor_48gb_tier");
    check(b96.micache_staging_bytes == (64ull << 20) && b96.snapshot_dirty_cap_bytes == (960ull << 20),
          "memory_governor_96gb_tier");

    // Verify shedder registration & trigger
    auto& gov = mi::MemoryGovernor::instance();
    bool shed_called = false;
    const uint64_t tok = gov.register_shedder([&](mi::MemoryPressureLevel) -> size_t {
        shed_called = true;
        return 4096u;
    });
    const size_t reclaimed = gov.trigger_shed(mi::MemoryPressureLevel::WARN);
    gov.unregister_shedder(tok);
    check(shed_called && reclaimed >= 4096u, "memory_governor_shedder_callback");
}

void test_state_bank_and_ane_policy() {
    {
        struct Entry {
            bool valid = true;
            int pin_priority = 2;
            uint64_t last_used_seq = 0;
            mi::SnapshotHold hold{};
            uint64_t transient = 0;
        };
        std::vector<Entry> ring(6);
        uint64_t serial = 0;
        for (size_t i = 0; i < ring.size(); ++i) ring[i].last_used_seq = i + 1;
        const auto victim = [&] {
            return mi::state_bank::select_capture_slot(ring, 6, [](const auto& s) { return s.valid; });
        };
        check(mi::document_checkpoint(0, 10240, 12310, false, 2048) == 12160, "document_seal_full_page");
        check(mi::document_checkpoint(0, 6144, 8320, false, 2048) == 8192, "document_minimum_prefix");
        check(!mi::document_checkpoint(0, 6144, 8319, false, 2048), "document_skip_short");
        check(!mi::document_checkpoint(0, 8192, 12310, true, 2048), "document_queued_peer");
        check(!mi::document_checkpoint(0, 4096, 12310, false, 2048), "document_skip_distant_tail");
        check(!mi::document_checkpoint(0, 12160, 12310, false, 2048), "document_strictly_after");
        check(!mi::document_checkpoint(1, 8192, 12310, false, 2048), "document_cold_only");
        check(!mi::document_checkpoint(0, 0, 12310, false, 2048), "document_committed_only");
        check(!mi::document_checkpoint(0, -1, INT_MAX, false, 2048), "document_negative");
        check(!mi::document_checkpoint(0, INT_MAX, INT_MIN, false, 2048), "document_invalid_length");
        check(!mi::document_checkpoint(0, 8192, 12310, false, 2048), "document_wait_another_chunk");
        check(!mi::document_checkpoint(0, 10240, 12310, false, 512), "document_small_gpu_wait");
        check(mi::document_checkpoint(0, 11776, 12310, false, 512) == 12160, "document_small_gpu_last");
        check(!mi::document_checkpoint(0, 10240, 12310, false, 0), "document_unsupported");
        check(!mi::document_checkpoint(0, 10240, 12310, true, 2048), "document_last_waiter");
        check(mi::edit_checkpoint(0, 8192, 14336, 14336, 14338, false), "edit_minimum_work_max_gap");
        check(!mi::edit_checkpoint(1, 8192, 14336, 14336, 14338, false), "edit_no_replay_credit");
        check(!mi::edit_checkpoint(0, 8192, 14337, 14337, 14339, false), "edit_only_natural_tail");
        check(!mi::edit_checkpoint(0, 8192, 8192, 8192, 9000, false), "edit_not_same_checkpoint");
        check(!mi::edit_checkpoint(0, 8192, 9000, 9000, 9002, true), "edit_skips_waiter");
        check(!mi::edit_checkpoint(0, 8192, 9000, 8999, 9002, false), "edit_skip_peer_branch");
        check(!mi::edit_checkpoint(0, 8192, 9000, 9000, 9001, false), "edit_keep_exact_repeat");
        check(!mi::edit_checkpoint(-1, INT_MAX, 10000, 10000, 12000, false), "edit_invalid_position");
        {
            std::vector<Entry> bank(6);
            check(!mi::edit_snapshot_room(bank, 6, 6, false), "edit_respects_six_slot_budget");
            check(mi::edit_snapshot_room(bank, 6, 7, false), "edit_separate_from_full_bank");
            check(!mi::edit_snapshot_room(bank, 6, 7, true), "edit_yields_to_pressure");
            bank[0].hold.readers = 1;
            check(!mi::edit_snapshot_room(bank, 6, 7, false), "edit_skips_held");
            bank[0].hold.readers = 0;
            bank[1].transient = 17;
            check(!mi::edit_snapshot_room(bank, 6, 7, false), "edit_skips_yield");

            struct Text {
                int position;
                std::vector<int> tokens;
                int rope_delta = 0;
                bool valid = true;
                uint64_t transient = 0;
                std::vector<uint64_t> image_hashes{};
            };
            const Text edit{3, {3, 7, 9}};
            check(!mi::edit_matches(edit, std::vector<int>{3, 7}, false), "edit_reject_short_guest");
            check(!mi::edit_matches(edit, edit.tokens, false), "edit_needs_suffix");
            check(!mi::edit_matches(edit, std::vector<int>{3, 7, 8, 1}, false), "edit_before_boundary");
            check(!mi::edit_matches(edit, std::vector<int>{3, 7, 9, 1}, true), "edit_not_with_images");
            check(mi::edit_matches(edit, std::vector<int>{3, 7, 9, 2}, false), "edit_at_boundary");
            std::vector<Text> items{{1, {3}}, {4, {3, 7, 9, 1}}, {3, {3, 7, 0}}};
            check(mi::edit_has_parent(items, edit), "edit_identical_prefix");
            items[1].tokens[2] = 2;
            check(!mi::edit_has_parent(items, edit), "edit_last_token_differs");
            items[1].tokens[2] = 9;
            items[1].rope_delta = 2;
            check(!mi::edit_has_parent(items, edit), "edit_rope_differs");
            items[1].rope_delta = 0;
            items[1].transient = 33;
            check(!mi::edit_has_parent(items, edit), "edit_no_transient_parent");
            items[1].transient = 0;
            items[1].image_hashes = {22};
            check(!mi::edit_has_parent(items, edit), "edit_no_image_parent");
            items[1].image_hashes.clear();
            items[1].valid = false;
            check(!mi::edit_has_parent(items, edit), "edit_no_stale_parent");
            items[1].valid = true;
            items[2] = edit;
            check(!mi::edit_has_parent(items, edit), "edit_replaced_by_normal_copy");
            std::vector<size_t> ids{1, 2, 0};
            mi::insert_edit_candidate(items, ids, 3);
            check(ids == std::vector<size_t>{1, 2, 3, 0}, "edit_longest_prefers_ordinary_tie");
            ids = {0};
            mi::insert_edit_candidate(items, ids, 3);
            check(ids == std::vector<size_t>{3, 0}, "edit_precedes_short_root");
            ids.clear();
            mi::insert_edit_candidate(items, ids, 3);
            check(ids == std::vector<size_t>{3}, "edit_can_be_only_match");
        }
        const auto tag = mi::tag_checkpoint(ring[5], serial);
        check(victim() == 0, "yield_live_keeps_priority");
        ring[5].last_used_seq = 8; // restore is an LRU touch
        check(mi::retire_checkpoint(ring, tag) && victim() == 5, "yield_retired_before_old_tool_root");
        mi::retain_snapshot(ring[5], 1);
        check(ring[5].pin_priority == 1 && victim() == 5, "yield_promote_ordinary");
        mi::retain_snapshot(ring[5], 2);
        check(ring[5].pin_priority == 2 && victim() == 0, "yield_promote_explicit");
        const auto renewed = mi::tag_checkpoint(ring[5], serial);
        mi::retain_snapshot(ring[5], 1);
        check(!mi::retire_checkpoint(ring, renewed) && victim() == 0, "yield_other_save_revokes_tag");
        const auto lost = mi::tag_checkpoint(ring[5], serial);
        ring[5].valid = false;
        check(!mi::retire_checkpoint(ring, lost) && victim() == 5, "yield_pressure_invalid_first");
    }
    // 1. 32-slab 1M-token RadixKvPool schedule invariants
    mi::RadixKvPool pool;
    for (uint32_t s = 0; s < mi::RadixKvPool::MAX_SLABS; ++s) {
        pool.register_slab(s, mi::RadixKvPool::SLAB_SCHEDULE[s]);
    }
    check(pool.num_slabs() == 32u, "radix_kv_32_slabs");
    check(pool.total_token_capacity() == 1048576u, "radix_kv_1M_capacity");
    check(pool.trim_trailing_empty_slabs(1u) == 1u, "radix_kv_trim_to_1_slab");

    // 2. AneHostPolicy MOMETAL_SIMULATE_SIP=1 negotiation
    const char* prev_sip = std::getenv("MOMETAL_SIMULATE_SIP");
    std::string saved_sip = prev_sip ? std::string(prev_sip) : std::string();
    ::setenv("MOMETAL_SIMULATE_SIP", "1", 1);
    const auto pol_sip = mi::probe_ane_host_policy();
    check(pol_sip.simulate_sip && pol_sip.sip_fs_enabled && !pol_sip.allow_ane_share,
          "ane_policy_simulate_sip_blocks_share");
    if (prev_sip) ::setenv("MOMETAL_SIMULATE_SIP", saved_sip.c_str(), 1);
    else ::unsetenv("MOMETAL_SIMULATE_SIP");
}

void test_phase3_spec_and_verify_arena() {
    // 1. SpecCapabilities Wide-DAG guardrail (strictly gated on supports_tree_gdn)
    constexpr auto cap38 = mi::spec::SpecCapabilities::qwen38(true, true);
    constexpr auto cap4  = mi::spec::SpecCapabilities::qwen4_moe(true, true);
    static_assert(cap38.supports_wide_dag(), "Qwen3.8 must support Wide-DAG");
    static_assert(!cap4.supports_wide_dag(), "Qwen4 MoE must NOT enable Wide-DAG");
    check(cap38.supports_wide_dag() && !cap4.supports_wide_dag(), "spec_wide_dag_guardrail");

    // 2. 31 KB SeenBitsetMirror incremental sync + reset on Sampler epoch change
    constexpr uint32_t V = 248320u;
    check(mi::spec::SeenBitsetMirror::byte_size_for(V) == 31040u, "seen_bitset_31kb_size");
    std::vector<uint32_t> words(mi::spec::SeenBitsetMirror::word_count_for(V), 0u);
    mi::SamplerConfig sc{};
    sc.temperature = 0.8f;
    sc.presence_penalty = 1.2f;
    sc.repeat_penalty = 1.1f;
    mi::Sampler sampler(sc);
    sampler.observe(5);
    sampler.observe(1023);
    sampler.observe(248319);
    mi::spec::SeenBitsetMirror mirror;
    mirror.sync(&sampler, words.data(), V);
    const bool bits_ok = ((words[0] >> 5u) & 1u) == 1u &&
                         ((words[1023u >> 5u] >> (1023u & 31u)) & 1u) == 1u &&
                         ((words[248319u >> 5u] >> (248319u & 31u)) & 1u) == 1u &&
                         mirror.set_count() == 3u;
    check(bits_ok, "seen_bitset_incremental_sync");
    sampler.reset(123);
    mirror.sync(&sampler, words.data(), V);
    bool cleared = (mirror.set_count() == 0u);
    for (uint32_t w : words) if (w != 0u) cleared = false;
    check(cleared, "seen_bitset_reset_on_epoch_change");

    // 3. Dimensionless DynHorizon monotonic horizon selection
    mi::spec::DynHorizon dh;
    dh.init_priors(40, 40, nullptr);
    const float hi_confs[7] = {0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
    const float lo_confs[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int k_hi = dh.choose_k(7, hi_confs);
    const int k_lo = dh.choose_k(7, lo_confs);
    check(k_hi > k_lo && k_lo == 1, "dyn_horizon_monotonic_k");

    // 4. VerifyArena steady-state pure-FP64 verify_linear_block with penalties & EOS cutoff
    const int vocab = 8;
    float row0[8] = {4.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float row1[8] = {0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float row2[8] = {0.0f, 0.0f, 6.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float* rows[3] = {row0, row1, row2};
    const int drafts[2] = {0, 1};
    mi::DraftDist dds[2]{};
    dds[0].count = 1; dds[0].cands[0] = {1.0f, 0u};
    dds[1].count = 1; dds[1].cands[0] = {1.0f, 1u};
    bool ok_arena = true;
    for (int iter = 0; iter < 8; ++iter) {
        sampler.reset(1000u + static_cast<uint64_t>(iter));
        const auto res = sampler.verify_linear_block(2, drafts, dds, rows, vocab, nullptr, nullptr, 0u, true, /*eos=*/7);
        if (res.accepted_count < 0 || res.accepted_count > 2 || res.bonus_token < 0 || res.bonus_token >= vocab) {
            ok_arena = false;
        }
    }
    check(ok_arena, "verify_arena_linear_block_steady_state");
}

void test_phase5_output_fsm_and_runtime_config() {
    // 1. OutputFsm incremental 1-byte streaming parity across <think>, <tool_call>, false starts, and flush
    const std::string stream_in =
        "Hello <thi world<think>step 1\nstep 2</think>Final <tool_call>{\"name\":\"ls\"}</tool_call> done!<to";
    mi::text::OutputFsm fsm;
    std::vector<mi::text::OutputEvent> evs;
    for (char c : stream_in) {
        fsm.feed(std::string_view(&c, 1), evs);
    }
    fsm.flush(evs);

    std::string text_all, think_all, tool_all;
    int tc_starts = 0, tc_ends = 0;
    for (const auto& e : evs) {
        switch (e.kind) {
            case mi::text::OutputEventKind::TEXT_DELTA:      text_all  += e.text; break;
            case mi::text::OutputEventKind::REASONING_DELTA: think_all += e.text; break;
            case mi::text::OutputEventKind::TOOL_CALL_START: ++tc_starts; break;
            case mi::text::OutputEventKind::TOOL_CALL_DELTA: tool_all  += e.text; break;
            case mi::text::OutputEventKind::TOOL_CALL_END:   ++tc_ends; break;
            case mi::text::OutputEventKind::STOP_HIT:        break;
        }
    }
    check(text_all == "Hello <thi worldFinal  done!<to", "output_fsm_text_1byte_exact");
    check(think_all == "step 1\nstep 2", "output_fsm_reasoning_1byte_exact");
    check(tool_all == "{\"name\":\"ls\"}" && tc_starts == 1 && tc_ends == 1, "output_fsm_tool_call_1byte_exact");

    // 2. Pure-C++20 runtime.hpp ModelLoadConfig defaults
    mi::ModelLoadConfig cfg{};
    check(cfg.max_seq_len == 8192 && cfg.kv_bits == 8 && cfg.enable_pld && cfg.enable_ane_share,
          "runtime_model_load_config_defaults");
}

void test_32slab_mask_invariant() {
    // 1. All 32 slabs (including slabs 16..31 past the old 16-slab boundary) round-trip cleanly.
    bool roundtrip_ok = true;
    for (uint32_t s = 0u; s < mi::RadixKvPool::MAX_SLABS; ++s) {
        const uint32_t packed = mi::RadixKvPool::pack_page_id(s, 77u + s);
        if (mi::RadixKvPool::unpack_slab(packed) != s ||
            mi::RadixKvPool::unpack_page_in_slab(packed) != 77u + s ||
            ((packed >> 16u) & 31u) != s) {
            roundtrip_ok = false;
        }
    }
    check(roundtrip_ok, "radix_kv_32slab_pack_unpack_all_32");

    // 2. Every offline Metal shader & remaining paged KV generator must mask slab indices with 31u / kv_slab_idx, never stale & 15u.
    const std::string shader_root = MOMETAL_SHADER_DIR;
    auto read_file_str = [](const std::string& path) {
        std::ifstream f(path);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    const std::string kv_codec_src = read_file_str(shader_root + "/core/kv_codec.h");
    check(kv_codec_src.find("MOMETAL_KV_MAX_SLABS = 32u") != std::string::npos &&
          kv_codec_src.find("MOMETAL_KV_SLAB_MASK = MOMETAL_KV_MAX_SLABS - 1u") != std::string::npos &&
          kv_codec_src.find("kv_slab_idx") != std::string::npos,
          "kv_codec_defines_32slab_mask");
    bool shaders_clean = true;
    for (const char* rel : {"qwen38.metal", "unified_attn.metal", "lfm3.metal", "tfc/tfc_qsa.metal", "tfc/tfc_q4dec.metal"}) {
        const std::string s = read_file_str(shader_root + "/" + rel);
        if (s.empty() || s.find(">> 16) & 15u") != std::string::npos ||
            s.find(">> 16u) & 15u") != std::string::npos ||
            s.find("kv_slab_idx") == std::string::npos) {
            std::fprintf(stderr, "  32-slab shader failure in %s\n", rel);
            shaders_clean = false;
        }
    }
    check(shaders_clean, "offline_shaders_use_canonical_32slab_kv_codec");
}

// A retained prefix and a candidate compete for the last physical page.
// Check actual pool metadata, not GPU buffer copying or recurrent state.
bool candidate_tail_recovery(int start) {
    mi::RadixKvPool pool;
    std::vector<uint32_t> saved, pressure;
    std::vector<mi::RadixKvPool::CowCopyOp> ops;
    auto first_slab = [](uint32_t slab, uint32_t) { return slab == 0; };
    std::vector<int> ids(start);
    for (int i = 0; i < start; ++i) ids[i] = 100 + i;
    if (!pool.ensure_writable_range(saved, 0, start, ops, first_slab)) return false;
    pool.commit_tokens(saved, 0, ids.data(), start);
    const auto original = pool.page(saved.back());
    const int fill = int(pool.free_pages() - 1) * 32;
    if (!pool.ensure_writable_range(pressure, 0, fill, ops, first_slab) || pool.free_pages() != 1) return false;
    auto intact = [&](uint32_t refs) {
        const auto& tail = pool.page(saved.back());
        return tail.block_tokens == original.block_tokens && tail.filled == original.filled &&
               tail.sealed == original.sealed && pool.radix_indexed_pages() == size_t(start / 32) &&
               std::all_of(saved.begin(), saved.end(), [&](uint32_t s) { return pool.page(s).refcnt == refs; });
    };
    auto branch = saved;
    pool.retain_pages(branch);
    const int remaining = 32 - start % 32;
    // Fail after reserving a COW destination (or a fresh page at the aligned boundary).
    if (pool.ensure_writable_range(branch, start, remaining + 1, ops, first_slab) ||
        !ops.empty() || branch != saved || pool.free_pages() != 1 || !intact(2)) return false;
    if (start % 32) {
        if (!pool.ensure_writable_range(branch, start, 1, ops, first_slab) ||
            ops.size() != 1 || ops.front().valid_tokens != uint32_t(start % 32) ||
            branch.back() == saved.back() || pool.free_pages() != 0) return false;
        pool.rollback_cow_ops(branch, ops);
        if (!ops.empty() || branch != saved || pool.free_pages() != 1 || !intact(2)) return false;
    }
    // Retry, complete the copy, seal a distinct continuation, then abandon it.
    if (!pool.ensure_writable_range(branch, start, remaining, ops, first_slab) ||
        ops.size() != size_t(start % 32 != 0) || pool.free_pages() != 0) return false;
    pool.finish_cow_ops(ops);
    ids.resize(start + remaining, 999);
    pool.commit_tokens(branch, start, ids.data() + start, remaining);
    std::vector<uint32_t> hit;
    if (pool.match_radix_prefix(ids.data(), ids.size(), hit) != branch.size() || hit != branch) return false;
    pool.release_pages(branch);
    if (!intact(1) || pool.free_pages() != 1 ||
        pool.match_radix_prefix(ids.data(), ids.size(), hit) != size_t(start / 32)) return false;
    pool.release_pages(saved);
    pool.release_pages(pressure);
    return pool.free_pages() == pool.total_pages() && pool.radix_indexed_pages() == 0;
}

void test_wave5a_state_radix_and_io() {
    check(candidate_tail_recovery(31), "candidate_tail_recovery_31");
    check(candidate_tail_recovery(32), "candidate_tail_recovery_32");
    check(candidate_tail_recovery(33), "candidate_tail_recovery_33");

    // 1. RadixKvPool collision-free 128-bit prefix index: commit, exact hit, context isolation, release unindex.
    {
        mi::RadixKvPool pool;
        auto alloc_ok = [](uint32_t, uint32_t) { return true; };
        std::vector<uint32_t> seq;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        check(pool.ensure_writable_range(seq, 0, 96, cows, alloc_ok), "radix_index_alloc_96");
        std::vector<int> toks(96);
        for (int i = 0; i < 96; ++i) toks[static_cast<size_t>(i)] = 1000 + i;
        pool.commit_tokens(seq, 0, toks.data(), 96, /*rope_delta=*/7, /*img_sig=*/0x1234ull);
        check(pool.radix_indexed_pages() == 3u, "radix_index_3_full_blocks");

        // Query with matching prefix + different 4th block -> must match 3 full blocks (3 pages = 96 tokens).
        std::vector<int> query = toks;
        for (int i = 0; i < 32; ++i) query.push_back(9999 - i);
        std::vector<uint32_t> matched;
        const size_t hit = pool.match_radix_prefix(query.data(), query.size(), matched, 7, 0x1234ull);
        check(hit == 3u && matched == seq, "radix_index_exact_prefix_hit");

        // Context isolation: different rope_delta or img_sig must NOT falsely match.
        std::vector<uint32_t> bad_ctx;
        check(pool.match_radix_prefix(query.data(), query.size(), bad_ctx, 8, 0x1234ull) == 0u &&
              pool.match_radix_prefix(query.data(), query.size(), bad_ctx, 7, 0x9999ull) == 0u,
              "radix_index_context_isolation");

        // Release pages -> radix index entries must be automatically removed.
        pool.release_pages(seq);
        std::vector<uint32_t> after_rel;
        check(pool.radix_indexed_pages() == 0u &&
              pool.match_radix_prefix(query.data(), query.size(), after_rel, 7, 0x1234ull) == 0u,
              "radix_index_unindex_on_release");
    }

    // HT33: reproduce a 192K document, a short interruption, and a tail replay
    // with real 32-token COW and a hard cap. No new slab or larger context.
    {
        mi::RadixKvPool pool;
        using Slots = std::vector<uint32_t>;
        constexpr uint32_t cap = 196608 / mi::RadixKvPool::PAGE_TOK;
        constexpr int edit_at = 190464, history_at = 196510;
        auto allow = [&](uint32_t, uint32_t count) { return pool.total_pages() + count <= cap; };
        Slots active, edit, history, repeat, guest;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        std::vector<int> ids(196608);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int((i * 79) % 7919);
        auto advance = [&](int start, int end, size_t expected) {
            const size_t demand = mi::state_bank::writable_page_demand(
                pool, active, size_t(start) / 32, (size_t(end) + 31) / 32);
            if (demand != expected || !pool.ensure_writable_range(active, start, end-start, cows, allow))
                return false;
            pool.finish_cow_ops(cows);
            pool.commit_tokens(active, start, ids.data()+start, end-start);
            return true;
        };
        auto keep = [&](Slots& copy) { copy = active; pool.retain_pages(copy); };
        check(advance(0, edit_at, 5952), "kv_edit_sealed");
        keep(edit);
        check(advance(edit_at, history_at, 189), "kv_history_after_edit");
        keep(history);
        check(advance(history_at, 196543, 2), "kv_one_cow_one_append");
        keep(repeat);
        check(!mi::state_bank::reclaimable_pages(pool, edit), "kv_side_has_no_exclusive_pages");
        check(mi::state_bank::reclaimable_pages(pool, history, &edit), "kv_history_partial_cow");
        check(advance(196543, 196544, 1) && pool.free_pages() == 0, "kv_final_cow_at_limit");
        check(mi::state_bank::reclaimable_pages(pool, repeat, &edit), "kv_repeat_frees_one_page");
        pool.release_pages(repeat);
        check(advance(196544, 196545, 1) && pool.free_pages() == 0, "kv_append_final_page");
        check(advance(196545, 196564, 0) && pool.free_pages() == 0, "kv_exclusive_tail_no_eviction");
        pool.release_pages(active);
        check(pool.free_pages() == 3 && advance(0, 40, 2), "kv_guest_fits_with_history");
        keep(guest);
        check(advance(40, 41, 1) && advance(41, 46, 0), "kv_guest_no_extra_page");
        pool.release_pages(guest);
        pool.release_pages(active);
        pool.release_pages(history);
        check(mi::state_bank::reclaimable_pages(pool, edit), "kv_last_owner_is_reclaimable");
        active = edit;
        pool.retain_pages(active);
        check(!mi::state_bank::reclaimable_pages(pool, active) &&
              mi::state_bank::reclaimable_pages(pool, active, &edit), "kv_discount_exact_borrowed_refs");
        check(advance(edit_at, 196544, 190), "kv_reuse_sealed_edit_path");
        check(mi::state_bank::writable_page_demand(pool, active, 0, 2) == 2, "kv_sealed_overlap_copies");
        pool.release_pages(active);
        pool.release_pages(edit);
        check(pool.total_pages() == cap && pool.live_pages() == 0 && pool.radix_indexed_pages() == 0,
              "kv_192k_reference_balance");
    }

    // HT21: real unaligned system split and resume, with a retained tail.
    // The second allocation runs without publishing an intermediate prefix.
    for (int start : {16384, 16637, 20733}) for (bool cancel : {false, true}) {
        mi::RadixKvPool pool;
        auto allow = [](uint32_t, uint32_t) { return true; };
        std::vector<uint32_t> seq;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        constexpr int end = 196287, window = 16384;
        std::vector<int> ids(end);
        for (int i = 0; i < end; ++i) ids[i] = i % 27001;
        check(pool.ensure_writable_range(seq, 0, start, cows, allow), "window_seed");
        pool.commit_tokens(seq, 0, ids.data(), start);
        auto kept = seq;
        pool.retain_pages(kept);
        check(pool.ensure_writable_range(seq, start, window, cows, allow), "window_initial");
        check(cows.size() == (start % 32 ? 1u : 0u), "window_shared_tail");
        pool.finish_cow_ops(cows);
        const auto initial = seq;
        if (!cancel) {
            auto deny = [](uint32_t, uint32_t) { return false; };
            check(!pool.ensure_writable_range(seq, start + window, end - start - window, cows, deny),
                  "window_failed_extension");
            check(seq == initial && cows.empty(), "window_rollback_initial");
            check(pool.ensure_writable_range(seq, start + window, end - start - window, cows, allow),
                  "window_continue");
            check(cows.empty() && std::equal(initial.begin(), initial.end(), seq.begin()),
                  "window_same_tail");
        }
        const int stop = cancel ? start + 4096 : end;
        pool.commit_tokens(seq, start, ids.data() + start, stop - start);
        std::vector<uint32_t> hit;
        check(pool.match_radix_prefix(ids.data(), ids.size(), hit) == size_t(stop / 32) &&
              std::equal(hit.begin(), hit.end(), seq.begin()), "window_radix_after_commit");
        check(pool.page(kept.back()).filled == (start % 32 ? start % 32 : 32), "window_kept_tail");
        pool.release_pages(seq);
        pool.release_pages(kept);
        check(pool.free_pages() == pool.total_pages(), "window_release_all");
    }

    // 2. RadixKvPool partial OOM rollback trims newly registered trailing empty slabs and calls trim_cb.
    {
        mi::RadixKvPool pool;
        const int slab0_toks = static_cast<int>(mi::RadixKvPool::SLAB_SCHEDULE[0] * mi::RadixKvPool::PAGE_TOK);
        const int slab1_toks = static_cast<int>(mi::RadixKvPool::SLAB_SCHEDULE[1] * mi::RadixKvPool::PAGE_TOK);
        // Allow slabs 0 and 1, fail slab 2!
        auto alloc_fail_on_2 = [](uint32_t s_idx, uint32_t) {
            return s_idx < 2u;
        };
        std::vector<uint32_t> seq;
        std::vector<mi::RadixKvPool::CowCopyOp> cows;
        check(pool.ensure_writable_range(seq, 0, slab0_toks, cows, alloc_fail_on_2), "radix_oom_seed_slab0");
        check(pool.num_slabs() == 1u, "radix_oom_starts_with_1_slab");

        uint32_t trim_min_keep = 999u;
        auto trim_cb = [&](uint32_t min_keep) {
            trim_min_keep = min_keep;
            (void)pool.trim_trailing_empty_slabs(min_keep);
        };
        // Requesting slab1_toks + 32 more tokens needs slabs 1 AND 2 -> slab 1 allocates, slab 2 fails -> rollback trims slab 1!
        const bool ok = pool.ensure_writable_range(seq, slab0_toks, slab1_toks + 32, cows, alloc_fail_on_2, trim_cb);
        check(!ok && pool.num_slabs() == 1u && trim_min_keep == 1u, "radix_oom_rollback_trims_trailing_slab");
    }

    // 3. MicacheStreamWriter single-pass sequential hashing matches MicacheMmapReader bit-for-bit with 0 preads.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_path = fs::temp_directory_path() /
            ("mometal_wave5a_io_" + std::to_string(::getpid()) + ".micache");
        std::error_code ec;
        fs::remove(tmp_path, ec);

        std::vector<int> tokens = {11, 22, 33, 44, 55, 66, 77, 88};
        std::vector<uint8_t> payload(65536u);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);

        mi::PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = 0xCAFEBABE12345678ull;
        hdr.pos = static_cast<uint32_t>(tokens.size());
        hdr.reserved = 0u;
        hdr.state_bytes = payload.size();
        const mi::MultimodalCacheMeta meta{0, 0u};
        const std::vector<uint64_t> imgs;
        mi::MicacheV3Ext v3_ext{};
        v3_ext.flags = mi::MICACHE_V3_FLAG_HAS_CHECKSUM;

        mi::state_io::MicacheStreamWriter writer;
        uint64_t v3_ext_off = 0, state_base_off = 0;
        bool wrote = writer.open(tmp_path.string(), /*tmp_seq=*/1u) &&
                     writer.write_v3_prefix(hdr, tokens, meta, imgs, v3_ext, v3_ext_off, state_base_off);
        // Write sequentially in 3 uneven chunks to verify in-flight streaming hasher.
        if (wrote) wrote = writer.pwrite_all(payload.data(), 10000u, state_base_off);
        if (wrote) wrote = writer.pwrite_all(payload.data() + 10000u, 25000u, state_base_off + 10000u);
        if (wrote) wrote = writer.pwrite_all(payload.data() + 35000u, payload.size() - 35000u, state_base_off + 35000u);
        const size_t seq_hashed = writer.sequentially_hashed_bytes();
        if (wrote) wrote = writer.finalize_and_rename(hdr, tokens, meta, imgs, v3_ext, v3_ext_off, state_base_off, payload.size());
        check(wrote && seq_hashed == payload.size(), "micache_stream_writer_single_pass_sequential_hash");

        mi::state_io::MicacheMmapReader reader;
        mi::state_io::ParsedMicacheFile pf{};
        const bool loaded = reader.open_and_parse(tmp_path.string(), hdr.model_hash, 1024u,
                                                  /*require_v3=*/true, /*allow_images=*/false, /*log_errors=*/false, pf);
        const bool payload_match = loaded && pf.is_v3 && pf.hdr.state_bytes == payload.size() &&
            std::memcmp(reader.data() + pf.data_off, payload.data(), payload.size()) == 0;
        check(payload_match, "micache_stream_writer_verified_by_mmap_reader");
        reader.reset();
        fs::remove(tmp_path, ec);
    }

    // 4. PrefixCacheManager canonical model_dir hashing: "dir" vs "dir/." produce identical hashes.
    {
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() /
            ("mometal_wave5a_model_" + std::to_string(::getpid()));
        std::error_code ec;
        fs::create_directories(tmp_dir, ec);
        mi::ModelInfo a{};
        a.arch = "qwen3.8";
        a.model_dir = tmp_dir.string();
        a.hidden_size = 5120;
        a.num_layers = 64;
        a.vocab_size = 248320;
        a.quant_desc = "q4_kv8";
        mi::ModelInfo b = a;
        b.model_dir = (tmp_dir / ".").string();
        check(mi::compute_model_hash(a) == mi::compute_model_hash(b), "prefix_cache_canonical_model_dir_hash");
        fs::remove_all(tmp_dir, ec);
    }

    // 5. state_bank::prefix_image_spans_match rejects splits inside an image span and validates exact span count.
    {
        const std::vector<int> toks = {1, 2, 99, 99, 99, 3, 99, 99, 4};
        check(!mi::state_bank::prefix_image_spans_match(toks, 4, 99, 1u), "state_bank_rejects_mid_image_split");
        check(mi::state_bank::prefix_image_spans_match(toks, 5, 99, 1u), "state_bank_accepts_complete_image_span");
        check(!mi::state_bank::prefix_image_spans_match(toks, 5, 99, 2u), "state_bank_rejects_wrong_image_count");
        check(mi::state_bank::prefix_image_spans_match(toks, 8, 99, 2u), "state_bank_accepts_two_image_spans");
    }

    // 6. Unified ANE format preference policy across M1-M3, M4+, and unknown arch.
    {
        check(mi::default_ane_format_for_arch("h13g") == "nf4" &&
              mi::default_ane_format_for_arch("h14g") == "nf4" &&
              mi::default_ane_format_for_arch("h15g") == "nf4" &&
              mi::default_ane_format_for_arch("") == "nf4" &&
              mi::default_ane_format_for_arch("h16g") == "hf4" &&
              mi::default_ane_format_for_arch("h17g") == "hf4",
              "ane_policy_unified_format_for_arch");
    }

    // 7. Shared SpecRunner: greedy verification + EOS truncation + SuffixStreamState continuation.
    {
        const int vt[5] = {10, 20, 30, 40, 50};
        const uint32_t am_full[5] = {20u, 30u, 40u, 50u, 60u};
        const std::vector<int> eos = {99};
        std::vector<int> out;
        auto r1 = mi::spec::verify_greedy_linear(4, vt, am_full, eos, out);
        check(r1.accepted == 4 && !r1.hit_eos && out == std::vector<int>({20, 30, 40, 50, 60}),
              "spec_runner_greedy_full_accept");

        const int vt_eos[4] = {10, 20, 99, 40};
        const uint32_t am_eos[4] = {20u, 99u, 40u, 50u};
        out.clear();
        auto r2 = mi::spec::verify_greedy_linear(3, vt_eos, am_eos, eos, out);
        check(r2.accepted == 1 && r2.hit_eos && out == std::vector<int>({20, 99}),
              "spec_runner_greedy_eos_stop");

        mi::spec::SuffixStreamState ss;
        const int cont[6] = {20, 30, 40, 50, 60, 70};
        ss.load(cont, 6);
        ss.expect_anchor = 10;
        int drafts[3] = {};
        check(ss.try_continue(10, 3, drafts) == 3 && drafts[0] == 20 && drafts[2] == 40,
              "spec_runner_suffix_stream_continue");
        ss.advance_after_round(true, 3, 3, false, 50, eos);
        check(ss.expect_anchor == 50 && ss.pos == 4 && ss.try_continue(50, 3, drafts) == 2 && drafts[0] == 60,
              "spec_runner_suffix_stream_advance");
    }

    // 8. Unified BitScreenHeadConfig kernel name selection across D=128..5120 and P=1..8.
    {
        check(mi::spec::BitScreenHeadConfig::score_kernel_name(128u, 1u) == "tfc_bs_score_p1_nsg2" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(2048u, 7u) == "tfc_bs_score_p7_nsg2" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(4096u, 8u) == "tfc_bs_score_p8_nsg4" &&
              mi::spec::BitScreenHeadConfig::score_kernel_name(5120u, 3u) == "tfc_bs_score_p3_nsg8",
              "bitscreen_score_kernel_name_mapping");
    }

    // 9. Unified Attention roofline split-KV selector invariants.
    {
        const uint32_t s_short = mi::blocks::choose_split_kv(32u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 32768u, 24u);
        const uint32_t s_long  = mi::blocks::choose_split_kv(8192u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 32768u, 24u);
        const uint32_t s_cap   = mi::blocks::choose_split_kv(8192u, 1u, 24u, 4u, 256u, 0u, 40u, 400.0, 72u, 24u);
        check(s_short == 1u && s_long > 1u && s_cap <= 3u, "attn_choose_split_kv_roofline_bounds");
    }
}

// Exercise the real stream writer/decoder without an inference backend. A forced
// call with plain text must stay private while the client can still detect progress.
void test_document_replacement() {
    struct Text {
        int position;
        std::vector<int> tokens;
        int rope_delta = 0;
        bool valid = true;
        uint64_t transient = 0;
        std::vector<uint64_t> image_hashes{};
        int pin_priority = 1;
        uint64_t last_used_seq = 0;
        mi::SnapshotHold hold{};
    };
    constexpr int length = 16320;
    constexpr int full = 4 * (length + 256);
    auto doc = [](int key) { return Text{length, std::vector<int>(length, key)}; };
    auto current = doc(1);
    std::array<Text, 3> previous{doc(2), doc(3), doc(4)};
    std::vector<Text> ring{current, previous[0], previous[1], previous[2]};
    for (auto& r : ring) {
        r.tokens.push_back(8);
        ++r.position;
    }
    auto edited = doc(3).tokens;
    edited[9000] = 9;
    const auto target = [&](int ctx = full, int budget = 10) {
        return mi::revised_document_slot(ring, current, previous, edited, 0,
                                         mi::document_budget(4, 6, budget, ctx, length));
    };
    check(target() == 2, "full_wave_prefers_edited_version_over_unrelated_lru");
    check(target(full-1) == -1 && target(full, 9) == -1, "edited_wave_cannot_expand_budget");
    auto query = edited;
    query.push_back(10);
    check(!mi::edit_matches(previous[1], query, false), "edit_hint_cannot_authorize_cache_hit");
    previous[0].valid = false;
    check(target() == -1, "partial_document_set_keeps_rotation");
    previous[0].valid = true;
    previous[2].image_hashes.push_back(1);
    check(target() == -1, "image_wave_keeps_rotation");
    previous[2].image_hashes.clear();
    previous[2].rope_delta = 1;
    check(target() == -1, "rope_wave_keeps_rotation");
    previous[2].rope_delta = 0;
    ring[3].transient = 1;
    check(target() == -1, "missing_parent_keeps_rotation");
    ring[3].transient = 0;
    edited[9000] = 3;
    check(target() == -1, "duplicate_wave_has_no_replacement");
    edited[4096] = 7;
    check(target() == -1, "early_divergence_keeps_rotation");
    edited[4096] = 3;
    edited[9000] = 9;
    previous[0] = doc(3);
    previous[0].tokens[10000] = 77;
    ring[1].tokens = previous[0].tokens;
    ring[1].tokens.push_back(8);
    check(target() == -1, "ambiguous_wave_keeps_rotation");
    ring[1].tokens = doc(2).tokens;
    ring[1].tokens.push_back(8);
    int correct = 0;
    std::array<int, 4> order{1, 2, 3, 4};
    do {
        std::array<int, 4> next{1, 2, 3, 4};
        do {
            current = doc(order[3]);
            for (size_t i = 0; i < 3; ++i) previous[i] = doc(order[2-i]);
            auto locate = [&](int id) {
                if (current.tokens.front() == id) return 0;
                for (int i = 0; i < 3; ++i) if (previous[i].tokens.front() == id) return i + 1;
                return -1;
            };
            for (auto key : next) {
                int slot = locate(key);
                if (key == 3) {
                    if (slot >= 0 && target() == slot) ++correct;
                    break;
                }
                if (slot > 0) mi::promote_document(current, previous, size_t(slot-1));
            }
        } while (std::next_permutation(next.begin(), next.end()));
    } while (std::next_permutation(order.begin(), order.end()));
    check(correct == 576, "edited_wave_all_cold_and_lookup_permutations", correct);

    // A->B->D->C, then two edits of C. Ordinary slots contain the
    // unique parents A, B, D and three parents of superseded C versions.
    auto parent = [](Text v, int seq) {
        v.tokens.push_back(seq);
        ++v.position;
        v.last_used_seq = seq;
        return v;
    };
    current = doc(3);
    previous = {doc(1), doc(2), doc(4)};
    auto first = current;
    first.tokens[9000] = 9;
    auto second = first;
    second.tokens[9000] = 10;
    ring = {parent(previous[0], 1), parent(previous[1], 2), parent(current, 3),
            parent(current, 4), parent(previous[2], 5), parent(first, 6)};
    auto incoming = parent(second, 7);
    mi::SupersededParents superseded{};
    auto choose = [&] {
        return mi::retain_one_parent(ring, 0, second, previous, incoming.tokens, 0, superseded);
    };
    check(choose() == 0, "unknown_parent_cannot_be_evicted_in_place_of_another");
    mi::remember_replaced_parents(superseded, ring, current);
    mi::remember_replaced_parents(superseded, ring, first);
    check(choose() == 2, "repeated_edit_reuses_parent_of_a_superseded_version");
    ring[2].last_used_seq = 13;
    check(choose() == 3, "access_invalidates_replacement_hint");
    ring[3].pin_priority = 2;
    check(choose() == 5, "priority_beats_replacement_hint");
    ring[5].hold.readers = 1;
    check(choose() == 0, "do_not_redirect_around_a_held_slot");
    ring[5].hold.readers = 0;
    ring[5].last_used_seq = 16;
    check(choose() == 0, "never_reinterpret_stale_slot_as_a_document");
}

void test_held_tool_stream(const mi::Tokenizer& tok) {
    class PlainText final : public mi::Model {
        mi::ModelInfo meta;
        std::array<float, 272> scores{};
        int pos = 0;
    public:
        int forwards = 0, restores = 0, clears = 0;
        enum class Fault { None, Drained, Stuck };
        Fault fault = Fault::None;
        bool retired = false, fail_cleanup = false;
        int fail_after = -1;  // throw once this many tokens have been decoded
        std::atomic<int>* observed_polls = nullptr;
        std::atomic<bool>* retire_while_queued = nullptr;
        bool reload_required() const noexcept override {
            if (observed_polls) observed_polls->fetch_add(1);
            return retire_while_queued ? retire_while_queued->load() : retired;
        }
        int restore_best_ram_snapshot(const std::vector<int>&, std::vector<int>&,
                                      const std::vector<uint64_t>&, std::vector<uint64_t>*) override {
            ++restores;
            return 0;
        }
        void clear_ram_snapshots() override {
            ++clears;
            if (fail_cleanup) throw std::runtime_error("synthetic cleanup detail");
        }
        int decoded = 0;
        bool slow = true;
        int open = -1, close_think = -1, starts = 0;
        int greedy_steps = 0;
        int draft_before = 0, draft_after = 0;
        bool draft = false, loop = false;
        bool reasoning = false;
        std::vector<int> script;
        size_t step = 0;
        PlainText() {
            meta.arch = "qwen4";
            meta.vocab_size = static_cast<int>(scores.size());
            meta.max_seq_len = 4096;
            meta.eos_token_ids = {257};
            scores['A'] = 50;
        }
        const mi::ModelInfo& info() const override { return meta; }
        void reset() override {
            pos = decoded = starts = greedy_steps = draft_before = draft_after = 0;
            step = 0;
        }
        bool has_mtp() const override { return draft; }
        void forward_mtp_greedy(int id, std::vector<int>& out, mi::StepStats* stats) override {
            if (starts || id == open) ++draft_after;
            else ++draft_before;
            out.push_back(forward_greedy(id, stats));
        }
        int position() const override { return pos; }
        const float* forward(const int* ids, int n, int* best, mi::StepStats*) override {
            ++forwards;
            if (fail_after >= 0 && decoded >= fail_after) {
                fail_after = -1;
                throw std::runtime_error("synthetic decode fault");
            }
            if (fault != Fault::None) {
                retired = fault == Fault::Stuck;
                fault = Fault::None;
                throw std::runtime_error("synthetic GPU timeout");
            }
            if (n == 1 && ids[0] == 'A') {
                ++decoded;
                if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            pos += n;
            // Model chooses prose unless the decoder actually fed the opening token.
            if (n == 1 && ids[0] == open) ++starts;
            int next = 'A';
            if (starts) next = step < script.size() ? script[step++] : 257;
            else if (reasoning && !loop && decoded == 1) next = close_think;
            scores.fill(0);
            scores[next] = 50;
            if (best) *best = next;
            return scores.data();
        }
        int forward_greedy(int id, mi::StepStats* stats) override {
            ++greedy_steps;
            int best = 0;
            forward(&id, 1, &best, stats);
            return best;
        }
    } stub;

    constexpr auto key = "LUNAMICA_QWEN4_TOOLS";
    const auto* flag = std::getenv(key);
    const std::string previous = flag ? flag : "";
    const bool had_flag = flag != nullptr;
    ::setenv(key, "1", 1);
    mi::ServerConfig cfg{};
    cfg.model_id = "stub-q4";
    cfg.enable_keep_warm = false;
    // The same waits with std::timed_mutex, the default, and with the arrival-ordered lock.
    constexpr auto order_key = "LUNAMICA_TURN_ORDER";
    const auto* order_flag = std::getenv(order_key);
    const std::string previous_order = order_flag ? order_flag : "";
    const bool had_order = order_flag != nullptr;
    for (const char* requested : {"", "0", "1"}) {
        if (*requested) ::setenv(order_key, requested, 1);
        else ::unsetenv(order_key);
        const bool ordered = std::strcmp(requested, "1") == 0;
        mi::server_detail::ServerState shared(stub, tok, cfg, cfg.model_id);
        check(shared.infer_mtx.arrival_order() == ordered,
              ordered ? "arrival_order_on_request" : "arrival_order_off_by_default");
        for (bool retire : {true, false}) {
            std::atomic<int> polls{0};
            std::atomic<bool> stopped{false};
            stub.observed_polls = &polls;
            stub.retire_while_queued = &stopped;
            std::unique_lock held(shared.infer_mtx);
            auto waiter = std::async(std::launch::async, [&] {
                return shared.wait_for_inference().owns_lock();
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (polls.load() < 3 && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const bool blocked = polls.load() >= 3 &&
                waiter.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout;
            stopped.store(retire);
            const auto status = waiter.wait_for(std::chrono::milliseconds(retire ? 2000 : 15));
            held.unlock(); // never leave a failed assertion waiting on a thread
            const auto acquired = waiter.get();
            stub.retire_while_queued = nullptr;
            stub.observed_polls = nullptr;
            if (retire) {
                check(blocked && status == std::future_status::ready && !acquired,
                      ordered ? "retirement_interrupts_queued_request_in_arrival_order"
                              : "retirement_interrupts_already_queued_request");
            } else {
                check(blocked && status == std::future_status::timeout && acquired,
                      ordered ? "healthy_request_waits_in_arrival_order"
                              : "healthy_request_waits_across_poll_intervals");
            }
        }
        check(shared.wait_for_inference().owns_lock(), "ordinary_model_lock_granted");
        {
            // The two try_lock users in server.cpp: they must fail while the model is busy and succeed when it is not.
            // They run on another thread: trying a std::timed_mutex that the caller already holds is undefined.
            const auto idle_work_gets_it = [&] {
                return std::async(std::launch::async, [&] {
                    return mi::server_detail::ServerState::InferenceLock(shared.infer_mtx, std::try_to_lock).owns_lock();
                }).get();
            };
            auto busy = shared.wait_for_inference();
            check(busy.owns_lock() && !idle_work_gets_it(), "idle_work_skips_a_busy_model");
            busy.unlock();
            check(idle_work_gets_it(), "idle_work_takes_a_free_model");
        }
    }
    if (had_order) ::setenv(order_key, previous_order.c_str(), 1);
    else ::unsetenv(order_key);
    {
        // The model lock goes to the oldest ticket in line, not to whoever the platform wakes first (issue 44).
        using mi::server_detail::TurnLock;
        using mi::server_detail::TurnMutex;
        const auto in_line = [](TurnMutex& mutex, size_t count) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (mutex.waiting() != count && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return mutex.waiting() == count;
        };
        {
            TurnMutex mutex;
            std::mutex order_mutex;
            std::vector<int> order;
            std::vector<TurnMutex::Ticket> tickets;
            for (int i = 0; i < 6; ++i) tickets.push_back(mutex.arrive());
            std::vector<std::thread> waiters;
            bool queued = true;
            {
                std::unique_lock held(mutex);
                // Start waiting youngest first, so that the order of the calls is the reverse of the tickets.
                for (int i = 5; i >= 0; --i) {
                    waiters.emplace_back([&, i] {
                        TurnLock lock(mutex, tickets[static_cast<size_t>(i)]);
                        lock.lock();
                        std::lock_guard<std::mutex> guard(order_mutex);
                        order.push_back(i);
                    });
                    queued = in_line(mutex, static_cast<size_t>(6 - i)) && queued;
                }
            }
            for (auto& waiter : waiters) waiter.join();
            check(queued && order == std::vector<int>({0, 1, 2, 3, 4, 5}), "model_lock_follows_arrival_order");
            check(mutex.waiting() == 0 && mutex.try_lock(), "model_lock_free_after_queue_drains");
            check(!mutex.try_lock(), "model_lock_try_lock_fails_while_held");
            mutex.unlock();
        }
        {
            // A request that met an invitation waits on a condition variable and then takes the lock back.
            // It must come back ahead of requests that arrived after it.
            TurnMutex mutex;
            std::condition_variable_any invitation_closed;
            bool invitation = true;  // guarded by mutex, like the night_* fields
            std::atomic<bool> sent_back{false};
            std::mutex order_mutex;
            std::vector<int> order;
            const auto note = [&](int who) {
                std::lock_guard<std::mutex> guard(order_mutex);
                order.push_back(who);
            };
            const auto early = mutex.arrive();
            std::thread early_request([&] {
                TurnLock lock(mutex, early);
                lock.lock();
                invitation_closed.wait(lock, [&] {
                    if (invitation) sent_back.store(true);
                    return !invitation;
                });
                note(0);
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (!sent_back.load() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            TurnLock owner(mutex, mutex.arrive());
            owner.lock();
            std::vector<std::thread> later;
            bool queued = sent_back.load();
            for (int i = 1; i <= 3; ++i) {
                const auto ticket = mutex.arrive();
                later.emplace_back([&, i, ticket] {
                    TurnLock lock(mutex, ticket);
                    lock.lock();
                    note(i);
                });
                queued = in_line(mutex, static_cast<size_t>(i)) && queued;
            }
            invitation = false;
            invitation_closed.notify_all();
            queued = in_line(mutex, 4) && queued;
            owner.unlock();
            early_request.join();
            for (auto& request : later) request.join();
            check(queued && order == std::vector<int>({0, 1, 2, 3}), "sent_back_request_keeps_its_place");
        }
        {
            // Checking for a retired engine must not cost a waiting request its place, and a request that
            // gives up must not block the ones behind it.
            TurnMutex mutex;
            std::mutex order_mutex;
            std::vector<int> order;
            std::atomic<int> polls{0};
            std::atomic<bool> give_up{false};
            const auto first = mutex.arrive();
            const auto second = mutex.arrive();
            const auto third = mutex.arrive();
            bool queued = true;
            bool abandoned = false;
            std::vector<std::thread> waiters;
            {
                std::unique_lock held(mutex);
                waiters.emplace_back([&] {
                    abandoned = !mutex.lock_unless(first, [&] { return give_up.load(); }, std::chrono::milliseconds(2));
                });
                queued = in_line(mutex, 1) && queued;
                waiters.emplace_back([&] {
                    mutex.lock(third);
                    std::lock_guard<std::mutex> guard(order_mutex);
                    order.push_back(3);
                    mutex.unlock();
                });
                queued = in_line(mutex, 2) && queued;
                waiters.emplace_back([&] {
                    const bool locked = mutex.lock_unless(second, [&] { return polls.fetch_add(1) < 0; },
                                                          std::chrono::milliseconds(2));
                    std::lock_guard<std::mutex> guard(order_mutex);
                    order.push_back(locked ? 2 : -2);
                    if (locked) mutex.unlock();
                });
                queued = in_line(mutex, 3) && queued;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
                while (polls.load() < 6 && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                give_up.store(true);
                queued = in_line(mutex, 2) && queued;
            }
            for (auto& waiter : waiters) waiter.join();
            check(queued && polls.load() >= 6 && order == std::vector<int>({2, 3}),
                  "polling_request_keeps_its_place");
            check(abandoned && mutex.waiting() == 0 && mutex.try_lock(), "abandoned_request_leaves_the_line");
            mutex.unlock();
        }
    }
    const std::string beat = ": keep-alive\n\n";
    const std::string done = "data: [DONE]\n\n";
    constexpr auto open_key = "LUNAMICA_TOOL_OPEN";
    const auto* saved = std::getenv(open_key);
    const std::string old_open = saved ? saved : "";
    const bool had_open = saved != nullptr;
    ::unsetenv(open_key);
    auto run = [&](bool forced, bool cancel, const std::string& custom = "",
                   const std::string& route = "/v1/chat/completions") {
        stub.reset();
        stub.slow = forced && custom.empty();
        int fd[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
            check(false, "tool_stream_socketpair");
            return std::string{};
        }
        const std::string body = !custom.empty() ? custom : std::string(R"({"model":"stub-q4","messages":[{"role":"user","content":"Hello"}],)")
            + R"("stream":true,"temperature":0,"reasoning_effort":"none","stream_options":{"include_usage":true},)"
            + R"("tools":[{"type":"function","function":{"name":"read"}}],)"
            + (forced ? R"("tool_choice":"required","max_tokens":17})" : R"("tool_choice":"none","max_tokens":3})");
        const auto request = route == "/health" ? std::string("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            : "POST " + route + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
        std::thread server([&] { mi::serve_single_http_connection(stub, tok, cfg, fd[0], false); });
        check(mi::server_detail::send_str(fd[1], request), "tool_stream_request_sent");
        if (!cancel) ::shutdown(fd[1], SHUT_WR);  // still entitled to the full reply
        std::string wire;
        char buf[2048];
        bool timed_out = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
        for (;;) {
            const auto n = mi::server_detail::recv_some_interruptible(fd[1], buf, sizeof(buf), deadline, timed_out);
            if (n <= 0) break;
            wire.append(buf, static_cast<size_t>(n));
            if (cancel && wire.find(beat) != std::string::npos) break;
        }
        ::close(fd[1]);
        server.join();
        check(!timed_out, "tool_stream_reply_within_deadline");
        return wire;
    };
    const auto held = run(true, false);
    const auto first = held.find("data: ");
    check(held.starts_with("HTTP/1.1 200") && held.find(beat) < first, "forced_stream_heartbeat_before_error_on_half_close");
    check(first != std::string::npos && held.find("data: {\"error\":") == first &&
          held.find("data: ", first + 1) == held.find(done) && held.ends_with(done) &&
          held.find("\"choices\"") == std::string::npos, "forced_stream_error_only_no_provisional_output");
    const auto cancelled = run(true, true);
    check(cancelled.find(beat) != std::string::npos && cancelled.find("data: ") == std::string::npos &&
          stub.decoded < 16, "forced_stream_close_aborts_early", stub.decoded);
    const auto retry = run(false, false);
    check(retry.find("\"content\":\"A\"") != std::string::npos && retry.ends_with(done) &&
          retry.find("\"error\"") == std::string::npos && retry.find("\"tool_calls\"") == std::string::npos &&
          retry.find("\"completion_tokens\":3") != std::string::npos,
          "stream_retry_after_cancel_has_only_own_content_and_usage");
    stub.open = tok.encode("<tool_call>", true).at(0);
    stub.close_think = tok.encode("</think>", true).at(0);
    stub.script = tok.encode("\n<function=read>\n</function>\n</tool_call>", true);
    auto request = [&](int limit, const std::string& choice, bool stream, bool reasoning, double temp) {
        stub.reasoning = reasoning;
        return run(true, false, std::string(R"({"messages":[{"role":"user","content":"Just say A."}],)")
            + R"("tools":[{"type":"function","function":{"name":"read"}}],"tool_choice":)" + choice
            + ",\"presence_penalty\":0,\"max_tokens\":" + std::to_string(limit) + ",\"temperature\":" + std::to_string(temp)
            + ",\"stream\":" + (stream ? "true" : "false")
            + ",\"reasoning_effort\":\"" + (reasoning ? "medium" : "none") + "\"}");
    };
    const std::string required = R"("required")";
    const std::string named = R"({"type":"function","function":{"name":"read"}})";
    check(request(3, required, false, false, 0).starts_with("HTTP/1.1 502") && !stub.starts, "opener_disabled");
    ::setenv(open_key, "1", 1);
    for (bool reasoning : {false, true}) {
        for (double temp : {0., .3}) {
            const auto wire = request(100, required, false, reasoning, temp);
            const auto count = stub.script.size() + (reasoning ? 3 : 1);
            check(wire.starts_with("HTTP/1.1 200") && stub.starts == 1 &&
                  wire.find("\"name\":\"read\"") != std::string::npos &&
                  wire.find("\"completion_tokens\":" + std::to_string(count)) != std::string::npos,
                  "forced_open_once_with_correct_usage");
            check((stub.greedy_steps > 0) == (temp == 0.), "forced_open_decode_path");
        }
    }
    stub.draft = true;
    const auto spec = request(100, required, false, true, 0);
    check(spec.starts_with("HTTP/1.1 200") && stub.starts == 1 && stub.draft_before == 0 && stub.draft_after > 0,
          "forced_open_no_speculation_across_reasoning_boundary");
    stub.draft = false;
    stub.loop = true;
    const auto loop = request(340, required, false, true, 0);
    check(loop.starts_with("HTTP/1.1 200") && stub.starts == 1 && stub.decoded >= 250,
          "forced_open_after_repetition_guard");
    stub.loop = false;
    for (int limit : {0, 1, 2, static_cast<int>(stub.script.size()) + 1}) {
        const auto wire = request(limit, named, true, false, 0);
        check(wire.ends_with(done) && wire.find("\"error\"") != std::string::npos &&
              wire.find("\"choices\"") == std::string::npos, "forced_open_short_no_tool_leak");
    }
    const auto named_ok = request(100, named, true, false, 0);
    check(named_ok.ends_with(done) && named_ok.find("\"name\":\"read\"") != std::string::npos &&
          stub.starts == 1, "named_open_retry");
    for (auto choice : {R"("none")", R"("auto")"}) {
        const auto wire = request(3, choice, false, false, 0);
        check(!stub.starts && wire.find("\"content\":\"AAA\"") != std::string::npos, "opener_preserves_nonforced");
    }
    stub.script = tok.encode("\n<function=other>\n</function>\n</tool_call>", true);
    check(request(100, named, false, false, 0).starts_with("HTTP/1.1 502") && stub.starts == 1,
          "opener_does_not_supply_or_rewrite_function_name");
    // A failed drain persists across reset and new connections. A tool request
    // must fail once, without replay or a second HTTP status inside the stream.
    const int before = stub.forwards, cleared = stub.clears;
    stub.fault = PlainText::Fault::Stuck;
    const std::string marker = "\"message\":\"reload_required";
    const auto failed = request(100, named, true, false, 0);
    const auto error = failed.find("data: {\"error\":");
    check(failed.starts_with("HTTP/1.1 200") && error != std::string::npos &&
          failed.find(marker) != std::string::npos && failed.find("synthetic GPU timeout") == std::string::npos &&
          failed.find("data: ", error + 1) == failed.find(done) && failed.find(done) == failed.size() - done.size() &&
          failed.find("HTTP/1.1", 1) == std::string::npos && failed.find("\"tool_calls\"") == std::string::npos &&
          stub.forwards == before + 1 && stub.clears == cleared + 1, "reload_single_stream_error_no_replay");
    const int probes = stub.restores;
    const auto health = run(false, false, "", "/health");
    check(health.starts_with("HTTP/1.1 503") && health.find("\"status\":\"reload_required\"") != std::string::npos,
          "reload_unhealthy_after_reset");
    for (auto route : {"/v1/chat/completions", "/v1/prewarm", "/v1/messages/prewarm"}) {
        auto wire = run(false, false, R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"stream":true})", route);
        check(wire.starts_with("HTTP/1.1 503") && wire.find(marker) != std::string::npos &&
              wire.find("data: ") == std::string::npos && stub.forwards == before + 1 && stub.restores == probes &&
              stub.clears == cleared + 1, "reload_reject_before_cache_and_forward");
    }
    const std::string short_body = R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":1})";
    for (auto route : {"/v1/chat/completions", "/v1/prewarm"}) {
        stub = PlainText{};
        stub.fault = PlainText::Fault::Stuck;
        stub.fail_cleanup = true;
        const auto wire = run(false, false, short_body, route);
        check(wire.starts_with("HTTP/1.1 503") && wire.find(marker) != std::string::npos &&
              wire.find("synthetic") == std::string::npos && stub.forwards == 1 && stub.clears == 1,
              "reload_first_http_fault_even_when_cleanup_throws");
    }
    stub = PlainText{};
    stub.fault = PlainText::Fault::Drained;
    const auto transient = run(false, false, short_body);
    check(transient.starts_with("HTTP/1.1 500") && transient.find(marker) == std::string::npos &&
          run(false, false, short_body).starts_with("HTTP/1.1 200"), "drained_error_allows_next_request");
    // A fault after the stream opened ends it with exactly one error event and no second HTTP status,
    // also when the cleanup that follows fails without retiring the engine.
    const std::string open_stream = R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"stream":true,"temperature":0})";
    for (bool cleanup_fails : {false, true}) {
        stub = PlainText{};
        stub.fail_after = 3;
        stub.fail_cleanup = cleanup_fails;
        const auto wire = run(false, false, open_stream);
        const auto delta = wire.rfind("\"content\":\"A\"");
        const auto fault = wire.find("data: {\"error\":");
        check(wire.starts_with("HTTP/1.1 200") && delta != std::string::npos && fault != std::string::npos &&
              delta < fault && wire.find("data: ", fault + 1) == wire.find(done) && wire.ends_with(done) &&
              wire.find("\"finish_reason\":\"") == std::string::npos &&
              wire.find("HTTP/1.1", 1) == std::string::npos && wire.find(marker) == std::string::npos,
              cleanup_fails ? "stream_fault_with_failed_cleanup_reports_one_error"
                            : "stream_fault_after_output_reports_one_error");
        const auto next = run(false, false, open_stream);
        check(next.find("\"finish_reason\":\"length\"") != std::string::npos && next.ends_with(done) &&
              next.find("\"error\"") == std::string::npos, "stream_fault_allows_next_request");

        stub = PlainText{};
        stub.fail_after = 3;
        stub.fail_cleanup = cleanup_fails;
        const auto messages = run(false, false,
            R"({"model":"stub-q4","messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"stream":true})", "/v1/messages");
        const auto text = messages.rfind("event: content_block_delta\n");
        const auto event = messages.find("event: error\n");
        check(messages.starts_with("HTTP/1.1 200") && text != std::string::npos && event != std::string::npos &&
              text < event && messages.find("event: ", event + 1) == std::string::npos &&
              messages.find("\"type\":\"error\"") != std::string::npos && messages.ends_with("}\n\n") &&
              messages.find("message_stop") == std::string::npos && messages.find("HTTP/1.1", 1) == std::string::npos,
              cleanup_fails ? "messages_stream_fault_with_failed_cleanup_reports_one_error"
                            : "messages_stream_fault_after_output_reports_one_error");
    }
    stub = PlainText{};
    stub.fault = PlainText::Fault::Drained;
    stub.fail_cleanup = true;
    check(run(false, false, short_body).starts_with("HTTP/1.1 503") &&
          run(false, false, short_body).starts_with("HTTP/1.1 200"), "failed_cleanup_before_headers_is_one_503");
    stub = PlainText{};
    if (had_open) ::setenv(open_key, old_open.c_str(), 1);
    else ::unsetenv(open_key);
    if (had_flag) ::setenv(key, previous.c_str(), 1);
    else ::unsetenv(key);
}

void test_wave8a_pure_cpp_text_and_fsm() {
    // 1. OutputFsm: 1-byte UTF-8 holdback, stop sequences (ignored in reasoning), post-think \n strip, Inkling2 modes.
    {
        mi::text::OutputFsmConfig cfg{};
        cfg.start_in_reasoning = true;
        cfg.parse_think_tags = true;
        cfg.parse_think_open = false;
        cfg.parse_tool_calls = true;
        cfg.strip_post_think_newlines = true;
        cfg.validate_utf8 = true;
        cfg.stop_sequences = {"\nObservation:", "END!"};
        mi::text::OutputFsm fsm(cfg);

        // Include "END!" inside reasoning (must NOT trigger stop), split 4-byte emoji 🎉 (\xF0\x9F\x8E\x89),
        // post-think newlines, and a stop sequence at the end.
        const std::string raw =
            "plan END! \xF0\x9F\x8E\x89</think>\n\nHi \xF0\x9F\x8E\x89!\nObservation: trailing";
        std::vector<mi::text::OutputEvent> evs;
        bool saw_partial_utf8 = false;
        for (char c : raw) {
            std::vector<mi::text::OutputEvent> step;
            fsm.feed(std::string_view(&c, 1), step);
            for (const auto& e : step) {
                if (e.text.find("\xEF\xBF\xBD") != std::string::npos) saw_partial_utf8 = true;
                evs.push_back(e);
            }
        }
        fsm.flush(evs);

        std::string reason, text, stopped_seq;
        for (const auto& e : evs) {
            if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) reason += e.text;
            else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) text += e.text;
            else if (e.kind == mi::text::OutputEventKind::STOP_HIT) stopped_seq = e.text;
        }
        check(!saw_partial_utf8 &&
              reason == "plan END! \xF0\x9F\x8E\x89" &&
              text == "Hi \xF0\x9F\x8E\x89!" &&
              fsm.stopped() &&
              stopped_seq == "\nObservation:",
              "output_fsm_utf8_stop_and_post_think_nl");

        // Truncated UTF-8 at EOF must flush U+FFFD cleanly.
        mi::text::OutputFsm utf8_eof;
        std::vector<mi::text::OutputEvent> e2;
        utf8_eof.feed(std::string_view("ok\xF0\x9F", 4), e2);
        const bool held = (e2.size() == 1 && e2[0].text == "ok");
        utf8_eof.flush(e2);
        std::string all2;
        for (const auto& e : e2) all2 += e.text;
        check(held && all2 == "ok\xEF\xBF\xBD", "output_fsm_truncated_utf8_flush_fffd");

        // Inkling2 explicit protocol transitions (no XML tag parsing).
        mi::text::OutputFsmConfig ink_cfg{};
        ink_cfg.start_in_reasoning = true;
        ink_cfg.parse_think_tags = false;
        ink_cfg.parse_think_open = false;
        ink_cfg.parse_tool_calls = false;
        ink_cfg.validate_utf8 = true;
        mi::text::OutputFsm ink(ink_cfg);
        std::vector<mi::text::OutputEvent> ie;
        ink.feed("r1</think>", ie);
        ink.enter_text(ie);
        ink.feed("t1", ie);
        ink.enter_tool_call(ie);
        ink.feed("{\"name\":\"f\"}", ie);
        ink.finish_tool_call(ie);
        ink.flush(ie);
        std::string ir, it, itc;
        int starts = 0, ends = 0;
        for (const auto& e : ie) {
            if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) ir += e.text;
            else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) it += e.text;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_START) ++starts;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) itc += e.text;
            else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_END) ++ends;
        }
        check(ir == "r1</think>" && it == "t1" && itc == "{\"name\":\"f\"}" && starts == 1 && ends == 1,
              "output_fsm_inkling2_explicit_transitions");
    }

    // 2. Pure-C++20 Tokenizer + Chat Template prefix cache non-collision ("IMG:64" vs image) + multi-system blocks.
    {
        namespace fs = std::filesystem;
        const std::string tmp_dir = (fs::temp_directory_path() /
            ("mometal_tok_inv_" + std::to_string(static_cast<unsigned long long>(getpid())))).string();
        struct DirCleanup {
            std::string path;
            ~DirCleanup() { std::error_code ec; fs::remove_all(path, ec); }
        } cleanup{tmp_dir};
        fs::create_directories(tmp_dir);

        // Build a complete 256-byte GPT-2 ByteLevel vocab + special tags + NFC normalizer.
        auto append_cp_u8 = [](std::string& s, uint32_t cp) {
            if (cp <= 0x7Fu) s.push_back(static_cast<char>(cp));
            else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        auto json_esc = [](const std::string& in) {
            std::string out = "\"";
            for (unsigned char c : in) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else out.push_back(static_cast<char>(c));
            }
            out += "\"";
            return out;
        };
        std::string vocab_json = "{";
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
            std::string sym;
            append_cp_u8(sym, cp);
            if (b > 0) vocab_json += ",";
            vocab_json += json_esc(sym) + ":" + std::to_string(b);
        }
        vocab_json += "}";

        const char* specials[] = {
            "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
            "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|message_system|>", "<|message_user|>", "<|message_model|>",
            "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_model_end_sampling|>"
        };
        std::string added_json = "[";
        int sp_id = 256;
        for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
            if (i > 0) added_json += ",";
            added_json += "{\"id\":" + std::to_string(sp_id++) + ",\"content\":\"" + specials[i] + "\",\"special\":true}";
        }
        added_json += "]";

        auto write_tok = [&](const std::string& regex_pat) {
            std::ofstream ofs(tmp_dir + "/tokenizer.json", std::ios::binary | std::ios::trunc);
            ofs << "{\"normalizer\":{\"type\":\"NFC\"},"
                << "\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":" << json_esc(regex_pat)
                << "},\"behavior\":\"Isolated\",\"invert\":false},"
                << "\"added_tokens\":" << added_json
                << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab_json << ",\"merges\":[]}}";
        };

        // 2a. Qwen35/Qwen4 native scanner round-trip: BOM + NFC + CJK + emoji + invalid UTF-8 bytes
        write_tok(R"raw((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)raw");
        mi::Tokenizer tok_q4;
        tok_q4.load(tmp_dir, "qwen4");
        {
            using namespace mi::server_detail;
            auto body = mi::parse_json(R"({"messages":[{"role":"user","content":"甲乙，測試"}],"max_tokens":17})");
            mi::ChatMessage m;
            m.role = "user";
            m.content = "甲乙，測試";
            const size_t n = tok_q4.encode_chat_template({m}, true, "none").size();
            auto count = qwen4_chat_budget(tok_q4, body, n + 17, "none");
            check(count.prompt == n && count.reserve == 17 && count.fits(), "budget_exact_boundary");
            check(!qwen4_chat_budget(tok_q4, body, n + 16, "none").fits(), "budget_preserves_output");
            check(!qwen4_chat_budget(tok_q4, body, n - 1, "none").fits(), "budget_no_wrap");
            auto req = mi::parse_json(R"({"messages":[{"role":"user","content":"甲乙，測試"}],"max_completion_tokens":13,"reasoning_effort":"high"})");
            count = qwen4_chat_budget(tok_q4, req, n + 100, "none");
            check(count.prompt == tok_q4.encode_chat_template({m}, true, "high").size() && count.reserve == 13, "budget_effort_and_alias");
            auto tools = mi::parse_json(R"({"messages":[{"role":"user","content":"甲"}],"max_tokens":16,"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})");
            check(qwen4_chat_budget(tok_q4, tools, 196608, "none", true).fits(), "budget_explicit_tools");
            bool unsupported = false;
            try { (void)qwen4_chat_budget(tok_q4, tools, 196608, "none", false); }
            catch (const std::invalid_argument&) { unsupported = true; }
            check(unsupported, "budget_required_tool_without_support");
            for (const char* field : {R"("max_tokens":0)", R"("max_tokens":true)", R"("max_tokens":-3)",
                                      R"("max_tokens":1.5)", R"("max_tokens":9,"max_completion_tokens":10)",
                                      R"("max_tokens":1,"lunamica_digits":2)", R"("max_tokens":1,"stop":false)",
                                      R"("stream":true)"}) {
                bool rejected = false;
                try {
                    auto bad = mi::parse_json(std::string(R"({"messages":[{"role":"user","content":"A"}],)") + field + "}");
                    (void)qwen4_chat_budget(tok_q4, bad, 196608, "none");
                } catch (const std::invalid_argument&) { rejected = true; }
                check(rejected, "budget_requires_one_explicit_positive_reserve");
            }
        }
        test_held_tool_stream(tok_q4);

        const std::string bom_and_utf8 = "\xEF\xBB\xBFHello's 123 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x8E\x89";
        check(tok_q4.decode(tok_q4.encode(bom_and_utf8, false), false) == bom_and_utf8,
              "pure_cpp_tokenizer_bom_utf8_roundtrip");

        // NFC: decomposed "e\xCC\x81" must encode identically to precomposed "\xC3\xA9"
        check(tok_q4.encode("cafe\xCC\x81", false) == tok_q4.encode("caf\xC3\xA9", false),
              "pure_cpp_tokenizer_nfc_equivalence");

        // Invalid UTF-8 bytes survive round-trip byte-for-byte
        const std::string bad_u8 = std::string("A\xFF\xFE", 3) + "B";
        check(tok_q4.decode(tok_q4.encode(bad_u8, false), false) == bad_u8,
              "pure_cpp_tokenizer_invalid_utf8_roundtrip");

        // 2b. Qwen4 prefix cache MUST NOT collide literal text "IMG:64" with a 64-token image!
        std::vector<mi::Tokenizer::PrefixCacheEntry> cache;
        uint64_t tick = 0;
        mi::ChatMessage msg_img;
        msg_img.role = "user";
        msg_img.parts.push_back(mi::ContentPart{true, "", 64, false});
        mi::ChatMessage msg_txt;
        msg_txt.role = "user";
        msg_txt.parts.push_back(mi::ContentPart{false, "IMG:64", 0, false});

        const auto ids_img_cached = tok_q4.encode_chat_template_cached(
            {msg_img}, true, "none", {}, nullptr, false, nullptr, {}, cache, tick, 4);
        const auto ids_txt_cached = tok_q4.encode_chat_template_cached(
            {msg_txt}, true, "none", {}, nullptr, false, nullptr, {}, cache, tick, 4);
        const auto ids_txt_plain = tok_q4.encode_chat_template({msg_txt}, true, "none");
        check(ids_img_cached != ids_txt_cached && ids_txt_cached == ids_txt_plain,
              "chat_template_qwen4_no_img_text_hash_collision");

        // 2c. Multi-system blocks (system + developer) across Qwen3.8 & Inkling2
        mi::Tokenizer tok_q38;
        tok_q38.load(tmp_dir, "qwen38");
        std::vector<mi::ChatMessage> multi_sys = {
            mi::ChatMessage{"system", "SysA", {}, {}, {}, {}, {}},
            mi::ChatMessage{"developer", "DevB", {}, {}, {}, {}, {}},
            mi::ChatMessage{"user", "Hi", {}, {}, {}, {}, {}},
        };
        const std::string q38_rendered = tok_q38.decode(tok_q38.encode_chat_template(multi_sys, true, "none"), false);
        check(q38_rendered.find("SysA") != std::string::npos && q38_rendered.find("DevB") != std::string::npos,
              "chat_template_qwen38_multi_system_and_developer");

        mi::Tokenizer tok_ink;
        tok_ink.load(tmp_dir, "inkling2");
        const std::string ink_rendered = tok_ink.decode(tok_ink.encode_chat_template(multi_sys, true, "none"), false);
        check(ink_rendered.find("<|message_system|><|content_text|>DevB") != std::string::npos,
              "chat_template_inkling2_developer_role_as_system");

        // 2d. Custom pure-C++20 std::regex fallback (non-standard ECMA pattern without \p{})
        write_tok(R"raw([A-Za-z]+|[0-9]+|\s+|[^A-Za-z0-9\s]+)raw");
        mi::Tokenizer tok_ecma;
        tok_ecma.load(tmp_dir, "qwen38");
        check(tok_ecma.decode(tok_ecma.encode("abc123! \xEF\xBB\xBFok", false), false) == "abc123! \xEF\xBB\xBFok",
              "pure_cpp_tokenizer_custom_ecma_regex_fallback");
    }
}

void test_qwen4_chat_prefix() {
    using namespace mi::server_detail;
    std::vector<mi::ChatMessage> turns(6);
    turns[0].role = "system";
    turns[1].role = "assistant";
    turns[2].role = "user";
    turns[3].role = "assistant";
    turns[4].role = turns[5].role = "user";
    check(chat_history_boundary(turns) == 3, "chat_prefix_before_multiple_user_inputs");
    turns[0].cache_breakpoint = true;
    check(chat_history_boundary(turns) == turns.size(), "chat_prefix_preserves_explicit_cache_control");
    turns[0].cache_breakpoint = false;
    turns[2].parts.emplace_back();
    check(chat_history_boundary(turns) == turns.size(), "chat_prefix_skips_structured_content");
    turns[2].parts.clear();
    turns[1].tool_calls.emplace_back();
    check(chat_history_boundary(turns) == turns.size(), "chat_prefix_skips_past_tool_calls");
    turns[1].tool_calls.clear();
    turns.resize(4);
    check(chat_history_boundary(turns) == turns.size(), "chat_prefix_skips_assistant_continuations");
    turns.erase(turns.begin()+1, turns.end());
    turns.emplace_back().role = "user";
    check(chat_history_boundary(turns) == turns.size(), "chat_prefix_requires_completed_history");
}

void test_dense_cache_markers() {
    using namespace mi::server_detail;
    std::vector<mi::ChatMessage> msgs;
    std::vector<PendingImageRef> images;
    std::vector<std::string> tools;
    std::vector<size_t> bp;
    std::string effort, error;
    bool system_first = false, suppress = false;
    const auto req = mi::parse_json(R"({"messages":[
        {"role":"user","content":[{"type":"text","text":"document","cache_control":{"type":"ephemeral"}},
                                    {"type":"text","text":"question"}]},
        {"role":"user","cache_control":{"type":"ephemeral"},
         "content":[{"type":"text","text":"another","cache_control":{"type":"ephemeral"}},
                    {"type":"text","text":"question"}]},
        {"role":"user","content":"plain"}]})");
    for (bool scoped : {false, true}) {
        bool ok = parse_openai_chat_payload(req, msgs, images, tools, bp, effort, system_first,
                                             suppress, error, false, "none", nullptr, scoped);
        check(ok && msgs.size() == 3 && msgs[0].parts.size() == 2 &&
              msgs[0].parts[0].cache_breakpoint && !msgs[0].parts[1].cache_breakpoint &&
              msgs[0].cache_breakpoint == !scoped && msgs[0].parts[0].text == "document" &&
              msgs[0].parts[1].text == "question" && msgs[1].cache_breakpoint &&
              !msgs[2].cache_breakpoint && msgs[2].content == "plain",
              scoped ? "dense_part_only_keeps_document_cut" : "legacy_part_also_pins_message");
    }
}

void test_qwen4_chat_tools() {
    using namespace mi::server_detail;
    std::vector<mi::ChatMessage> msgs;
    std::vector<PendingImageRef> images;
    std::vector<std::string> tools;
    std::vector<size_t> bp;
    std::string effort, error;
    bool system_first = false, suppress = false;
    const auto request = mi::parse_json(R"({"messages":[{"role":"user","content":"read A"}],
        "tool_choice":"auto","tools":[{"type":"function","function":{"name":"read"}}]})");
    Qwen4ToolPolicy policy;
    check(parse_openai_chat_payload(request, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy)
          && msgs.size() == 2 && msgs.front().role == "system" &&
          msgs.front().content.find("XML") != std::string::npos &&
          msgs.front().content.find("<tool_call>") == std::string::npos && msgs.back().content == "read A",
          "qwen4_auto_instructs_tool_call_preserving_user_input");
    const auto specific = mi::parse_json(R"({"messages":[{"role":"user","content":"read A"}],
        "tool_choice":{"type":"function","function":{"name":"read"}},
        "tools":[{"type":"function","function":{"name":"other"}},
                 {"type":"function","function":{"name":"read","parameters":{
                    "type":"object","required":["id"],"properties":{"id":{"type":"string"}},
                    "additionalProperties":false}}}]})");
    check(parse_openai_chat_payload(specific, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) && tools.size() == 1 && policy.required &&
          policy.accepts("read", R"({"id":"A"})") && !policy.accepts("other", "{}") &&
          !policy.accepts("read", "{}") && !policy.accepts("read", R"({"id":1})") &&
          !policy.accepts("read", R"({"id":"A","other":2})"),
          "named_tool_matches_selected_schema_only");
    const auto types = extract_tool_schemas(specific);
    auto allowed = [&](const std::string& block) {
        std::string name, args;
        return parse_qwen_tool_call(block, types, name, args, true) && policy.accepts(name, args);
    };
    check(allowed(" \n<function=read><parameter=id>A</parameter></function>\n") &&
          allowed(R"({"name":"read","arguments":{"id":"A"}})"), "complete_selected_call_xml_and_json");
    check(!allowed("<function=read><parameter=id>A</parameter></function>"
                   "<function=other><parameter=id>B</parameter></function>") &&
          !allowed("<function=read><parameter=id>A</parameter><parameter=id>B</parameter></function>") &&
          !allowed("<function=read><parameter=id>A</parameter>oops</function>") &&
          !allowed("example <function=read><parameter=id>A</parameter></function>"),
          "a_single_call_block_cannot_merge_multiple_xml_functions_or_parameters");
    check(!allowed(R"({"name":"other","arguments":{"note":"<function=read><parameter=id>B</parameter></function>"}})") &&
          !allowed(R"({"name":"other","name":"read","arguments":{"id":"A"}})") &&
          !allowed(R"({"name":"read","arguments":{"id":"B","id":"A"}})"),
          "json_content_must_not_become_an_unrelated_call");
    const ToolSchemaMap flags{{"query", {{"enabled", "boolean"}, {"label", "string"}}}};
    auto flags_match = [&](std::string_view input, const std::string& expected) {
        std::string name, args;
        std::string xml = "<function=query><parameter=enabled>" + std::string(input) +
                          "</parameter><parameter=label>False</parameter></function>";
        return parse_qwen_tool_call(xml, flags, name, args, true) && name == "query" && args == expected;
    };
    check(flags_match("True", R"({"enabled":true,"label":"False"})") &&
          flags_match("False", R"({"enabled":false,"label":"False"})") &&
          flags_match("true", R"({"enabled":true,"label":"False"})") &&
          flags_match("yes", R"({"enabled":"yes","label":"False"})"),
          "only_an_explicit_boolean_xml_parameter_normalizes_True_and_False");
    const auto booleans = mi::parse_json(R"({"messages":[{"role":"user","content":"list"}],
        "tools":[{"type":"function","function":{"name":"query","parameters":{
        "type":"object","properties":{"enabled":{"type":"boolean"}}}}}]})");
    check(parse_openai_chat_payload(booleans, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) && msgs.front().content.find("true or false") != std::string::npos,
          "boolean_schema_provides_xml_value_guidance");
    const auto forced = mi::parse_json(R"({"messages":[{"role":"user","content":"read A"}],
        "tool_choice":"required","tools":[{"type":"function","function":{"name":"read"}},
                                          {"type":"function","function":{"name":"list"}}]})");
    check(parse_openai_chat_payload(forced, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) && policy.required && tools.size() == 2 &&
          policy.accepts("read","{}") && policy.accepts("list","{}") && !policy.accepts("third","{}"),
          "required_keeps_all_declared_choices_including_no_arguments");
    const auto single = mi::parse_json(R"({"messages":[{"role":"user","content":"read A"}],
        "parallel_tool_calls":false,"tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"read"}}]})");
    check(parse_openai_chat_payload(single, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) &&
          policy.valid_finish(1, "tool_calls", "", false) && !policy.valid_finish(2, "tool_calls", "", false) &&
          !policy.valid_finish(1, "tool_calls", "", true) && !policy.valid_finish(1, "length", "", false) &&
          !policy.valid_finish(0, "stop", "already executed", false),
          "single_required_turn_rejects_empty_extra_or_truncated_blocks");
    check(!parse_openai_chat_payload(forced, msgs, images, tools, bp, effort, system_first, suppress, error),
          "legacy_required_remains_unsupported");
    check(!parse_openai_chat_payload(mi::parse_json(R"({"tool_choice":"required","tools":[]})"),
          msgs, images, tools, bp, effort, system_first, suppress, error, true, "none", &policy),
          "required_refuses_empty_tool_list");
    const auto disabled = mi::parse_json(R"({"messages":[{"role":"user","content":"hello"}],
        "tool_choice":"none","tools":[{"type":"function","function":{"name":"read"}}]})");
    check(parse_openai_chat_payload(disabled, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) && !policy.required && tools.empty() &&
          msgs.size() == 1 && suppress && !policy.accepts("read","{}"),
          "none_does_not_inject_instructions_or_leave_previous_selection");
    // Some clients send "parameters": null for a function without arguments. It means the same as leaving it out.
    const auto null_params = mi::parse_json(R"({"messages":[{"role":"user","content":"list"}],
        "tool_choice":"required","tools":[{"type":"function","function":{"name":"list","parameters":null}},
                                          {"name":"bare","parameters":null},
                                          {"type":"function","function":{"name":"read"}}]})");
    check(parse_openai_chat_payload(null_params, msgs, images, tools, bp, effort, system_first, suppress, error,
                                    false, "none", &policy) && tools.size() == 3 && policy.required &&
          policy.accepts("list", "{}") && !policy.accepts("list", R"({"id":"A"})") &&
          policy.accepts("bare", "{}") && !policy.accepts("bare", R"({"id":"A"})") &&
          policy.accepts("read", "{}") && !policy.accepts("read", R"({"id":"A"})"),
          "null_parameters_declare_a_function_without_arguments");
    bool rejects_other_types = true;
    for (const char* bad : {R"("object")", "[]", "0", "false"}) {
        const auto req = mi::parse_json(std::string(R"({"messages":[{"role":"user","content":"list"}],
            "tools":[{"type":"function","function":{"name":"list","parameters":)") + bad + "}}]}");
        error.clear();
        rejects_other_types = rejects_other_types &&
            !parse_openai_chat_payload(req, msgs, images, tools, bp, effort, system_first, suppress, error,
                                       false, "none", &policy) &&
            error == "Expected distinct named functions with object parameter schemas";
    }
    check(rejects_other_types, "parameters_of_another_type_remain_rejected");
}

void test_yielded_prefill_stream() {
    using namespace mi::server_detail;
    int fd[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fd)) {
        check(false, "yield_stream_socketpair");
        return;
    }
    int cap = 4096;
    check(::setsockopt(fd[0], SOL_SOCKET, SO_SNDBUF, &cap, sizeof(cap)) == 0, "yield_stream_buffer");
    check(::shutdown(fd[1], SHUT_WR) == 0, "yield_stream_peer_still_reads");
    AsyncSseWriter writer;
    writer.start(fd[0]);
    pollfd end{fd[1], POLLIN, 0};
    {
        ScopedPrefillHeartbeat inactive(writer, false);
        check(::poll(&end, 1, 280) == 0, "yield_stream_off_quiet");
    }
    const std::string ping = ": keep-alive\n\n";
    {
        ScopedPrefillHeartbeat active(writer, true);
        for (int i = 0; i < 2; ++i) {
            char msg[32] = {};
            const auto deadline = SteadyClock::now() + std::chrono::milliseconds(850);
            size_t used = 0;
            bool expired = false;
            while (used < ping.size()) {
                const auto n = recv_some_interruptible(fd[1], msg + used, ping.size() - used, deadline, expired);
                if (n <= 0) break;
                used += size_t(n);
            }
            check(!expired && std::string(msg, used) == ping, "yield_stream_owner_heartbeat");
        }
        check(writer.ok(), "yield_stream_fin_not_cancel");
    }
    {
        std::lock_guard<std::mutex> lk(writer.mtx);
        check(writer.idle_ping.count() == 0, "yield_stream_restore_off");
    }
    writer.set_parked(true);
    {
        ScopedPrefillHeartbeat active(writer, true);
        std::lock_guard<std::mutex> lk(writer.mtx);
        check(writer.idle_ping.count() == 200, "yield_stream_active_interval");
    }
    {
        std::lock_guard<std::mutex> lk(writer.mtx);
        check(writer.idle_ping.count() == 1000, "yield_stream_restore_parked_interval");
    }
    writer.set_parked(false);
    const std::string payload = "data: " + std::string(256 * 1024, 's') + "\n\n";
    check(writer.enqueue(payload), "yield_stream_payload_queued");
    {
        ScopedPrefillHeartbeat blocked(writer, true);
        std::this_thread::sleep_for(std::chrono::milliseconds(260));
        check(writer.ok(), "yield_stream_backpressure_survives");
    }
    const std::string done = "data: [DONE]\n\n";
    check(writer.enqueue(done), "yield_stream_completion_queued");
    std::string wire;
    std::thread reader([&] {
        char chunk[8192];
        for (ssize_t n; (n = ::read(fd[1], chunk, sizeof(chunk))) > 0;) wire.append(chunk, size_t(n));
    });
    writer.finish();
    ::close(fd[0]);
    reader.join();
    ::close(fd[1]);
    while (wire.starts_with(ping)) wire.erase(0, ping.size());
    check(writer.ok() && wire == payload + done, "yield_stream_resume_exactly_once");
}

// Peer grouping, and the rule that hands a silent connection's slot to a lighter peer.
void test_conn_ledger_hands_over_silent_slots() {
    namespace sd = mi::server_detail;
    auto v4 = [](uint32_t host_order_addr, uint16_t port) {
        sockaddr_in in4{};
        in4.sin_family = AF_INET;
        in4.sin_port = htons(port);
        in4.sin_addr.s_addr = htonl(host_order_addr);
        sockaddr_storage addr{};
        std::memcpy(&addr, &in4, sizeof(in4));
        return sd::peer_group_of(addr);
    };
    auto v6 = [](const std::array<uint8_t, 16>& bytes) {
        sockaddr_in6 in6{};
        in6.sin6_family = AF_INET6;
        std::memcpy(in6.sin6_addr.s6_addr, bytes.data(), bytes.size());
        sockaddr_storage addr{};
        std::memcpy(&addr, &in6, sizeof(in6));
        return sd::peer_group_of(addr);
    };
    // Addresses from the 198.51.100.0/24 documentation range.
    const sd::PeerGroup lan_a = v4(0xC6336414u, 50000);
    const sd::PeerGroup lan_b = v4(0xC6336415u, 50000);
    const sd::PeerGroup lan_c = v4(0xC6336416u, 50000);
    check(lan_a == v4(0xC6336414u, 50001) && !(lan_a == lan_b), "peer_group_ipv4_ignores_port");

    const std::array<uint8_t, 16> home{0x20, 0x01, 0x0d, 0xb8, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1};
    std::array<uint8_t, 16> same_prefix = home;
    same_prefix[15] = 9;
    std::array<uint8_t, 16> other_prefix = home;
    other_prefix[7] = 3;
    check(v6(home) == v6(same_prefix) && !(v6(home) == v6(other_prefix)), "peer_group_ipv6_by_64_bit_prefix");
    const std::array<uint8_t, 16> mapped{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 198, 51, 100, 20};
    check(v6(mapped) == lan_a, "peer_group_ipv4_mapped_matches_ipv4");
    sockaddr_storage local_socket{};
    local_socket.ss_family = AF_UNIX;
    check(sd::peer_group_of(local_socket) == sd::PeerGroup{}, "peer_group_other_family_is_shared");

    std::vector<int> given;
    auto record = [&](int fd) { given.push_back(fd); };
    {
        sd::ConnLedger ledger;
        const uint64_t a1 = ledger.add(lan_a, 101, /*awaiting_head=*/true);
        const uint64_t a2 = ledger.add(lan_a, 102, true);
        const uint64_t a3 = ledger.add(lan_a, 103, true);
        check(!ledger.make_room_for(lan_a, 32, record) && given.empty(), "conn_ledger_peer_never_displaces_itself");
        check(ledger.make_room_for(lan_b, 32, record) && given == std::vector<int>{101},
              "conn_ledger_lighter_peer_takes_oldest_silent_slot");
        check(!ledger.head_done(a1) && ledger.head_done(a2), "conn_ledger_worker_learns_its_slot_is_gone");

        // a2 has now sent a head, so a3 is the only silent connection. lan_a holds two slots, lan_b one.
        const uint64_t b1 = ledger.add(lan_b, 201, true);
        ledger.remove(a1);
        given.clear();
        check(ledger.make_room_for(lan_b, 32, record) && given == std::vector<int>{103},
              "conn_ledger_skips_connections_that_sent_a_head");

        // One slot each: neither peer gives one up.
        ledger.remove(a3);
        given.clear();
        check(!ledger.make_room_for(lan_a, 32, record) && !ledger.make_room_for(lan_b, 32, record) && given.empty(),
              "conn_ledger_equal_holders_keep_their_slots");
        ledger.remove(a2);
        ledger.remove(b1);
        check(ledger.held_by(lan_a) == 0 && ledger.held_by(lan_b) == 0, "conn_ledger_remove_returns_slots");
    }
    {
        sd::ConnLedger ledger;
        ledger.add(lan_c, 301, true); // the oldest silent connection, but its peer holds one slot
        ledger.add(lan_a, 111, true);
        ledger.add(lan_a, 112, true);
        given.clear();
        check(ledger.make_room_for(lan_b, 32, record) && given == std::vector<int>{111},
              "conn_ledger_heaviest_peer_gives_up_first");
        // One given-up connection is still waiting for its worker, which is the limit passed here.
        check(!ledger.make_room_for(lan_b, 1, record) && given.size() == 1, "conn_ledger_limits_waiting_handovers");
    }

    // A real descriptor: the hand-over wakes a reader that is waiting for a request head.
    {
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            check(false, "conn_ledger_socketpair");
            return;
        }
        sd::ConnLedger ledger;
        const uint64_t id = ledger.add(lan_a, fds[0], true);
        std::atomic<bool> returned{false};
        bool head_ok = true;
        bool kept_slot = true;
        std::thread reader([&] {
            std::string carry, method, path, err_msg;
            sd::RequestHeaders hdr;
            sd::HttpBodyState body_st;
            int err_status = 0;
            bool keep_alive = false;
            head_ok = sd::read_http_headers(fds[0], carry, method, path, hdr, body_st, err_status, err_msg, keep_alive);
            kept_slot = ledger.head_done(id);
            returned.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const bool made_room = ledger.make_room_for(lan_b, 32, [](int fd) {
            const char reply[] = "HTTP/1.1 503 Service Unavailable\r\n\r\n";
            (void)::send(fd, reply, sizeof(reply) - 1, 0);
            ::shutdown(fd, SHUT_RDWR);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!returned.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool woke = returned.load(std::memory_order_acquire);
        if (!woke) ::shutdown(fds[0], SHUT_RDWR);
        reader.join();
        char reply[64] = {};
        const ssize_t got = ::recv(fds[1], reply, sizeof(reply) - 1, 0);
        check(made_room && woke && !head_ok && !kept_slot && got > 0 &&
                  std::string_view(reply, static_cast<size_t>(std::max<ssize_t>(got, 0))).starts_with("HTTP/1.1 503"),
              "conn_ledger_handover_wakes_silent_reader");
        ledger.remove(id);
        ::close(fds[0]);
        ::close(fds[1]);
    }
}

void test_paused_decode_stream() {
    int fd[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fd)) {
        check(false, "paused_stream_socketpair");
        return;
    }
    mi::server_detail::AsyncSseWriter writer;
    writer.start(fd[0]);
    writer.set_parked(true);
    pollfd read_end{fd[1], POLLIN, 0};
    check(::poll(&read_end, 1, 3000) == 1, "paused_stream_heartbeat_arrives");
    writer.set_parked(false);
    check(writer.enqueue("data: [DONE]\n\n"), "paused_stream_resume");
    writer.finish();
    ::close(fd[0]);
    std::string wire;
    char chunk[128];
    for (ssize_t count; (count = ::read(fd[1], chunk, sizeof(chunk))) > 0;)
        wire.append(chunk, size_t(count));
    ::close(fd[1]);
    const std::string ping = ": keep-alive\n\n";
    check(wire.starts_with(ping), "paused_stream_comment_only");
    while (wire.starts_with(ping)) wire.erase(0, ping.size());
    check(wire == "data: [DONE]\n\n", "paused_stream_single_done");
}

// Polls `pred` for up to five seconds.
template <typename Pred>
bool budget_wait(Pred&& pred) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// Reads one request from a socket pair on its own thread, against a shared body budget. The result fields are
// valid once wait_done() returns true.
struct BudgetReader {
    int fds[2] = {-1, -1};
    std::thread th;
    std::atomic<bool> done{false};
    bool body_ok = false;
    int err_status = 0;
    std::string err_msg;
    std::string body;
    size_t reserved = 0;

    BudgetReader(std::atomic<size_t>& used, size_t limit) {
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
            done.store(true, std::memory_order_release);
            return;
        }
        th = std::thread([this, &used, limit] {
            namespace sd = mi::server_detail;
            std::string carry, method, path;
            sd::RequestHeaders hdr;
            sd::HttpBodyState state;
            bool keep_alive = false;
            if (sd::read_http_headers(fds[0], carry, method, path, hdr, state, err_status, err_msg, keep_alive)) {
                body_ok = sd::read_http_body(fds[0], state, body, carry, err_status, err_msg, &used, limit,
                                             &reserved);
            }
            done.store(true, std::memory_order_release);
        });
    }
    BudgetReader(const BudgetReader&) = delete;
    BudgetReader& operator=(const BudgetReader&) = delete;
    ~BudgetReader() {
        hang_up();
        if (th.joinable()) th.join();
        if (fds[0] >= 0) ::close(fds[0]);
    }

    void send(std::string_view bytes) {
        size_t off = 0;
        while (fds[1] >= 0 && off < bytes.size()) {
            const ssize_t w = ::send(fds[1], bytes.data() + off, bytes.size() - off, 0);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
    }
    void hang_up() {
        if (fds[1] >= 0) {
            ::close(fds[1]);
            fds[1] = -1;
        }
    }
    bool wait_done() {
        return budget_wait([this] { return done.load(std::memory_order_acquire); });
    }
};

// The shared body budget follows the bytes a request has delivered. A declared length alone claims nothing.
void test_body_budget_follows_delivered_bytes() {
    constexpr size_t kMiB = 1024u * 1024u;
    const std::string head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
    const std::string chunked_head = head + "Transfer-Encoding: chunked\r\n\r\n";
    auto load = [](const std::atomic<size_t>& counter) { return counter.load(std::memory_order_acquire); };

    // Two requests declare 64 MiB each and deliver two bytes. A third, small request still fits.
    {
        std::atomic<size_t> used{0};
        const size_t limit = 128 * kMiB;
        BudgetReader fixed(used, limit);
        BudgetReader chunked(used, limit);
        fixed.send(head + "Content-Length: 67108864\r\n\r\n{\"");
        chunked.send(chunked_head + "4000000\r\n{\"");
        budget_wait([&] { return load(used) >= 4; });
        check(load(used) == 4, "body_budget_counts_delivered_bytes", static_cast<double>(load(used)));

        const std::string small_body = R"({"model":"stub-ci"})";
        BudgetReader small_req(used, limit);
        small_req.send(head + "Content-Length: " + std::to_string(small_body.size()) + "\r\n\r\n" + small_body);
        check(small_req.wait_done() && small_req.body_ok && small_req.body == small_body &&
                  small_req.reserved == small_body.size(),
              "body_budget_small_request_fits_beside_idle_declarations");

        fixed.hang_up();
        chunked.hang_up();
        check(fixed.wait_done() && chunked.wait_done() && !fixed.body_ok && !chunked.body_ok &&
                  fixed.reserved == 2 && chunked.reserved == 2 && load(used) == 4 + small_body.size(),
              "body_budget_hangup_holds_delivered_bytes_only", static_cast<double>(load(used)));
    }

    // The limit holds as bytes arrive. A request that outgrows the remaining room ends with 503.
    {
        std::atomic<size_t> used{0};
        const size_t limit = 1000;
        const std::string declares_800 = head + "Content-Length: 800\r\n\r\n";
        BudgetReader slow(used, limit);
        slow.send(declares_800 + std::string(100, 'a'));
        budget_wait([&] { return load(used) >= 100; });
        BudgetReader fast(used, limit);
        fast.send(declares_800 + std::string(800, 'b'));
        check(fast.wait_done() && fast.body_ok && fast.reserved == 800 && load(used) == 900,
              "body_budget_second_request_uses_undelivered_room", static_cast<double>(load(used)));

        slow.send(std::string(700, 'a'));
        check(slow.wait_done() && !slow.body_ok && slow.err_status == 503 && slow.reserved >= 100 &&
                  slow.reserved <= 200 && load(used) == 800 + slow.reserved,
              "body_budget_rejects_growth_past_limit", static_cast<double>(load(used)));

        // A declared length that cannot fit is refused before its body is read.
        BudgetReader late(used, limit);
        late.send(head + "Content-Length: 300\r\n\r\n");
        check(late.wait_done() && !late.body_ok && late.err_status == 503 && late.reserved == 0,
              "body_budget_refuses_declared_length_without_room");
    }

    // Chunked bodies follow the same rule, chunk by chunk.
    {
        std::atomic<size_t> used{0};
        const size_t limit = 1000;
        {
            BudgetReader whole(used, limit);
            whole.send(chunked_head + "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
            check(whole.wait_done() && whole.body_ok && whole.body == "hello world" && whole.reserved == 11 &&
                      load(used) == 11,
                  "body_budget_chunked_counts_payload_bytes", static_cast<double>(load(used)));
        }
        used.store(0, std::memory_order_release);

        BudgetReader big(used, limit);
        big.send(chunked_head + "320\r\n" + std::string(100, 'c'));
        budget_wait([&] { return load(used) >= 100; });
        used.fetch_add(850, std::memory_order_acq_rel); // stands for another request's delivered bytes
        big.send(std::string(700, 'c'));
        check(big.wait_done() && !big.body_ok && big.err_status == 503 && big.reserved >= 100 &&
                  big.reserved <= 150 && load(used) == 850 + big.reserved,
              "body_budget_chunked_rejects_growth_past_limit", static_cast<double>(load(used)));

        BudgetReader refused(used, limit);
        refused.send(chunked_head + "c8\r\n");
        check(refused.wait_done() && !refused.body_ok && refused.err_status == 503 && refused.reserved == 0,
              "body_budget_refuses_chunk_without_room");
    }
}

void test_wave8b_pure_cpp_http_keepalive_and_tool_choice() {
    // Minimal CPU-only mock Model to exercise pure-C++20 server.cpp Keep-Alive & tool_choice on CI without Metal.
    class StubModel final : public mi::Model {
    public:
        StubModel() {
            info_.arch = "qwen38";
            info_.vocab_size = 32;
            info_.max_seq_len = 128;
            info_.eos_token_ids = {2};
            logits_.assign(32, -10.0f);
            logits_[2] = 10.0f; // immediately emit EOS
        }
        const mi::ModelInfo& info() const override { return info_; }
        void reset() override { pos_ = 0; }
        int position() const override { return pos_; }
        const float* forward(const int*, int n, int* out_argmax, mi::StepStats*) override {
            pos_ += n;
            if (out_argmax) *out_argmax = 2;
            return logits_.data();
        }
        int forward_greedy(int, mi::StepStats*) override {
            ++pos_;
            return 2;
        }
    private:
        mi::ModelInfo info_;
        std::vector<float> logits_;
        int pos_ = 0;
    };

    StubModel stub;
    mi::Tokenizer empty_tok;
    mi::ServerConfig cfg{};
    cfg.model_id = "stub-ci";
    cfg.enable_keep_warm = false;

    int fds[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "http_keepalive_socketpair");
    std::thread srv([&]() {
        mi::serve_single_http_connection(stub, empty_tok, cfg, fds[0], /*allow_keep_alive=*/true);
    });

    auto send_all = [&](const std::string& s) {
        size_t off = 0;
        while (off < s.size()) {
            ssize_t w = ::send(fds[1], s.data() + off, s.size() - off, 0);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
    };
    std::string rx;
    auto read_resp = [&]() -> std::string {
        while (rx.find("\r\n\r\n") == std::string::npos) {
            char tmp[2048];
            ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
            if (r <= 0) break;
            rx.append(tmp, static_cast<size_t>(r));
        }
        const size_t sep = rx.find("\r\n\r\n");
        if (sep == std::string::npos) return {};
        size_t cl = 0;
        const std::string h = rx.substr(0, sep);
        const size_t p = h.find("Content-Length:");
        if (p != std::string::npos) cl = static_cast<size_t>(std::strtoull(h.c_str() + p + 15, nullptr, 10));
        const size_t tot = sep + 4 + cl;
        while (rx.size() < tot) {
            char tmp[2048];
            ssize_t r = ::recv(fds[1], tmp, sizeof(tmp), 0);
            if (r <= 0) break;
            rx.append(tmp, static_cast<size_t>(r));
        }
        std::string one = rx.substr(0, std::min(tot, rx.size()));
        rx.erase(0, one.size());
        return one;
    };

    // 1. Sequential keep-alive /health -> /v1/models -> bad tool_choice (400 keeps conn alive!) -> Connection: close
    send_all("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const std::string r1 = read_resp();
    check(r1.find("HTTP/1.1 200 OK") == 0 && r1.find("Connection: keep-alive\r\n") != std::string::npos,
          "http_keepalive_req1_health");

    const std::string bad_tc = R"({"model":"stub-ci","tool_choice":"required","messages":[{"role":"user","content":"hi"}]})";
    send_all("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
             std::to_string(bad_tc.size()) + "\r\n\r\n" + bad_tc);
    const std::string r2 = read_resp();
    const std::string r3 = read_resp();
    check(r2.find("HTTP/1.1 200 OK") == 0 && r2.find("stub-ci") != std::string::npos,
          "http_keepalive_req2_pipelined_models");
    const auto model_list = mi::parse_json(r2.substr(r2.find("\r\n\r\n") + 4));
    const auto& model = model_list["data"][0];
    check(model["id"].as_string() == "stub-ci" && model["context_length"].as_int() == 128 &&
          model["max_model_len"].as_int() == 128,
          "models_reports_effective_runtime_limit_including_generation");
    check(r3.find("HTTP/1.1 400 Bad Request") == 0 && r3.find("Connection: keep-alive\r\n") != std::string::npos,
          "http_keepalive_req3_tool_choice_400_keeps_alive");

    send_all("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    const std::string r4 = read_resp();
    char eof = 0;
    const ssize_t rc = ::recv(fds[1], &eof, 1, 0);
    check(r4.find("HTTP/1.1 200 OK") == 0 && r4.find("Connection: close\r\n") != std::string::npos && rc == 0,
          "http_keepalive_req4_connection_close_eof");

    ::close(fds[1]);
    srv.join();
}

// An origin that any website can present ('*', or 'null' from a sandboxed frame or a file:// page) is
// only served together with an API key. Named and local origins keep working without one.
void test_public_cors_origin_requires_key() {
    class Idle final : public mi::Model {
        mi::ModelInfo info_;
        float logit_ = 0.0f;
    public:
        Idle() {
            info_.arch = "qwen38";
            info_.vocab_size = 1;
            info_.max_seq_len = 16;
            info_.eos_token_ids = {0};
        }
        const mi::ModelInfo& info() const override { return info_; }
        void reset() override {}
        int position() const override { return 0; }
        const float* forward(const int*, int, int* best, mi::StepStats*) override {
            if (best) *best = 0;
            return &logit_;
        }
        int forward_greedy(int, mi::StepStats*) override { return 0; }
    } stub;
    mi::Tokenizer tok;

    // Returns the reply to GET /health, or "refused" when the server rejects the configuration.
    auto health = [&](const std::string& cors_origin, const std::string& key, const std::string& headers) {
        mi::ServerConfig cfg{};
        cfg.enable_keep_warm = false;
        cfg.cors_origin = cors_origin;
        cfg.api_key = key;
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return std::string("socketpair");
        // Queue the request first, so nothing is written after a refusing server closes its end.
        const bool sent = mi::server_detail::send_str(
            fds[1], "GET /health HTTP/1.1\r\nHost: localhost\r\n" + headers + "Connection: close\r\n\r\n");
        ::shutdown(fds[1], SHUT_WR);
        bool refused = false;
        std::thread srv([&] {
            try {
                mi::serve_single_http_connection(stub, tok, cfg, fds[0], /*allow_keep_alive=*/false);
            } catch (const std::runtime_error&) {
                refused = true;
            }
        });
        std::string wire;
        char buf[1024];
        for (;;) {
            const ssize_t n = ::recv(fds[1], buf, sizeof(buf), 0);
            if (n <= 0) break;
            wire.append(buf, static_cast<size_t>(n));
        }
        ::close(fds[1]);
        srv.join();
        return (refused || !sent) ? std::string("refused") : wire;
    };
    const auto allows = [](const std::string& wire, const std::string& origin) {
        return wire.starts_with("HTTP/1.1 200") &&
               wire.find("Access-Control-Allow-Origin: " + origin + "\r\n") != std::string::npos;
    };
    const std::string null_origin = "Origin: null\r\n";
    const std::string other_site = "Origin: https://example.org\r\n";
    const std::string bearer = "Authorization: Bearer k\r\n";

    check(health("*", "", other_site) == "refused", "cors_wildcard_without_key_refused");
    check(health("null", "", null_origin) == "refused", "cors_null_without_key_refused");
    check(health(" null ", " ", null_origin) == "refused", "cors_padded_null_blank_key_refused");
    check(health("null", "k", null_origin).starts_with("HTTP/1.1 401"), "cors_null_with_key_still_needs_the_key");
    check(allows(health("null", "k", null_origin + bearer), "null"), "cors_null_with_key_served");
    check(allows(health("*", "k", other_site + bearer), "*"), "cors_wildcard_with_key_served");
    check(allows(health("https://app.example", "", "Origin: https://app.example\r\n"), "https://app.example"),
          "cors_named_origin_needs_no_key");
    check(health("", "", null_origin).starts_with("HTTP/1.1 403"), "cors_default_rejects_null_origin");
    check(health("", "", other_site).starts_with("HTTP/1.1 403"), "cors_default_rejects_other_site");
    check(health("https://app.example", "", other_site).starts_with("HTTP/1.1 403"), "cors_named_origin_rejects_other_site");
    check(allows(health("", "", "Origin: http://localhost:5173\r\n"), "http://localhost:5173"),
          "cors_default_allows_local_page");
}

void test_lfm3_chat_template_and_fsm() {
    // Pure-CPU synthetic LFM3 tokenizer matching LFM3-1.7B's added tokens + cl100k pre-tokenizer.
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() /
        ("mometal_lfm3_tok_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    // Build a minimal valid ByteLevel BPE tokenizer.json with all ASCII bytes + LFM3 added tokens.
    std::ostringstream vocab;
    vocab << "{";
    // Standard GPT-2/ByteLevel printable ASCII mapping (0x21..0x7E map to themselves; space 0x20 -> U+0120 "Ġ"; '\n' 0x0A -> U+010A "Ċ").
    int next_id = 0;
    auto add_vocab_entry = [&](const std::string& tok_json_escaped) {
        if (next_id > 0) vocab << ",";
        vocab << "\"" << tok_json_escaped << "\":" << next_id++;
    };
    for (int b = 0; b < 256; ++b) {
        if (b >= 33 && b <= 126) {
            std::string s;
            if (b == '"' || b == '\\') s.push_back('\\');
            s.push_back(static_cast<char>(b));
            add_vocab_entry(s);
        }
    }
    // Map remaining bytes (0..32, 127..255) to ByteLevel codepoints U+0100 + n (encoded as UTF-8 \u01XX).
    int n_extra = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            if (b > 126) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "\\u%04x", b);
                add_vocab_entry(buf);
            }
        } else {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "\\u%04x", 256 + n_extra++);
            add_vocab_entry(buf);
        }
    }
    vocab << "}";

    std::ofstream tf(tmp_dir / "tokenizer.json");
    tf << "{\n"
       << "  \"version\": \"1.0\",\n"
       << "  \"added_tokens\": [\n"
       << "    {\"id\": 124894, \"content\": \"<|startoftext|>\", \"special\": true},\n"
       << "    {\"id\": 124899, \"content\": \"<|im_start|>\", \"special\": true},\n"
       << "    {\"id\": 124900, \"content\": \"<|im_end|>\", \"special\": true},\n"
       << "    {\"id\": 124901, \"content\": \"<think>\", \"special\": false},\n"
       << "    {\"id\": 124902, \"content\": \"</think>\", \"special\": false},\n"
       << "    {\"id\": 125017, \"content\": \"<tools>\", \"special\": false},\n"
       << "    {\"id\": 125018, \"content\": \"</tools>\", \"special\": false},\n"
       << "    {\"id\": 125019, \"content\": \"<tool_call>\", \"special\": false},\n"
       << "    {\"id\": 125020, \"content\": \"</tool_call>\", \"special\": false},\n"
       << "    {\"id\": 125021, \"content\": \"<function=\", \"special\": false},\n"
       << "    {\"id\": 125022, \"content\": \"</function>\", \"special\": false},\n"
       << "    {\"id\": 125023, \"content\": \"<parameter=\", \"special\": false},\n"
       << "    {\"id\": 125024, \"content\": \"</parameter>\", \"special\": false},\n"
       << "    {\"id\": 125025, \"content\": \"<tool_response>\", \"special\": false},\n"
       << "    {\"id\": 125026, \"content\": \"</tool_response>\", \"special\": false}\n"
       << "  ],\n"
       << "  \"normalizer\": null,\n"
       << "  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false},\n"
       << "  \"model\": {\"type\": \"BPE\", \"vocab\": " << vocab.str() << ", \"merges\": []}\n"
       << "}\n";
    tf.close();

    mi::Tokenizer tok;
    tok.load(tmp_dir.string(), "lfm3");

    // 1. Single-turn prompt with thinking ON vs OFF + system + tool schema unwrapping.
    std::vector<mi::ChatMessage> msgs = {
        {"system", "  Be concise.  ", {}, {}, {}, {}, {}},
        {"user", "  Hi  ", {}, {}, {}, {}, {}},
    };
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"get_weather","description":"Weather","defer_loading":false,"parameters":{"type":"object"}}})",
        R"({"type":"function","defer_loading":true,"function":{"name":"hidden_tool"}})"
    };

    size_t sys_len = 0;
    const std::vector<int> ids_think = tok.encode_chat_template(msgs, true, "high", tools, &sys_len);
    const std::vector<int> ids_nothink = tok.encode_chat_template(msgs, true, "none", tools);

    check(!ids_think.empty() && ids_think.front() == 124894, "lfm3_chat_starts_with_bos");
    check(ids_think.back() == 124901, "lfm3_chat_thinking_on_ends_with_open_think");
    check(ids_nothink.size() == ids_think.size() + 1u &&
          ids_nothink[ids_nothink.size() - 2] == 124901 &&
          ids_nothink.back() == 124902,
          "lfm3_chat_thinking_off_ends_with_empty_think");
    check(sys_len > 1u && sys_len < ids_think.size(), "lfm3_chat_system_prefix_len");

    const std::string decoded = tok.decode(ids_think, /*skip_special=*/false);
    check(decoded.find("<|startoftext|><|im_start|>system\nBe concise.\n\n<tools>\n") == 0,
          "lfm3_chat_system_and_tools_header");
    check(decoded.find("\"name\": \"get_weather\"") != std::string::npos &&
          decoded.find("defer_loading") == std::string::npos &&
          decoded.find("hidden_tool") == std::string::npos,
          "lfm3_chat_tool_unwrap_and_defer_filter");
    check(decoded.find("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>") != std::string::npos,
          "lfm3_chat_user_and_gen_prompt");

    // 2. Multi-turn: assistant reasoning stripped before last user, preserved after last user,
    //    XML tool calls & merged tool responses, and cached == uncached prefix parity.
    mi::ChatMessage asst1;
    asst1.role = "assistant";
    asst1.reasoning_content = "secret old thought";
    asst1.content = "Checking.";
    asst1.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Paris","days":3})"});
    mi::ChatMessage tool1a;
    tool1a.role = "tool";
    tool1a.tool_call_id = "call_1";
    tool1a.content = "partA";
    mi::ChatMessage tool1b;
    tool1b.role = "tool";
    tool1b.tool_call_id = "call_1";
    tool1b.content = "partB";
    mi::ChatMessage asst2;
    asst2.role = "assistant";
    asst2.reasoning_content = "fresh thought";
    asst2.content = "Sunny.";

    std::vector<mi::ChatMessage> turn1 = {msgs[0], msgs[1], asst1, tool1a, tool1b, asst2};
    std::vector<mi::Tokenizer::PrefixCacheEntry> pcache;
    uint64_t ptick = 0;
    const std::vector<int> t1_cached = tok.encode_chat_template_cached(
        turn1, true, "high", tools, nullptr, false, nullptr, {}, pcache, ptick, 4);
    const std::vector<int> t1_plain = tok.encode_chat_template(turn1, true, "high", tools);
    check(t1_cached == t1_plain, "lfm3_chat_turn1_cached_parity");
    const std::string t1_str = tok.decode(t1_plain, false);
    check(t1_str.find("<think>secret old thought</think>Checking.<tool_call>\n<function=get_weather>\n"
                      "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
                      "</function>\n</tool_call><|im_end|>\n") != std::string::npos,
          "lfm3_chat_keep_thinking_and_tool_call_format");
    check(t1_str.find("<|im_start|>tool\n<tool_response>\npartA\npartB\n</tool_response><|im_end|>\n") != std::string::npos,
          "lfm3_chat_merged_same_id_tool_response");

    // Append a new user turn -> previous assistant thinking MUST be stripped, and cached == uncached!
    std::vector<mi::ChatMessage> turn2 = turn1;
    turn2.push_back({"user", "Thanks", {}, {}, {}, {}, {}});
    const std::vector<int> t2_cached = tok.encode_chat_template_cached(
        turn2, true, "high", tools, nullptr, false, nullptr, {}, pcache, ptick, 4);
    const std::vector<int> t2_plain = tok.encode_chat_template(turn2, true, "high", tools);
    check(t2_cached == t2_plain, "lfm3_chat_turn2_cached_parity_after_think_strip");
    const std::string t2_str = tok.decode(t2_plain, false);
    check(t2_str.find("secret old thought") == std::string::npos &&
          t2_str.find("fresh thought") == std::string::npos &&
          t2_str.find("<think></think>Sunny.<|im_end|>\n") != std::string::npos,
          "lfm3_chat_strips_historical_thinking_after_new_user");

    // 3. OutputFsm parses LFM3 reasoning + content + tool_call stream seamlessly.
    mi::text::OutputFsmConfig fcfg{};
    fcfg.start_in_reasoning = true;
    fcfg.parse_think_tags = true;
    fcfg.parse_think_open = false;
    fcfg.parse_tool_calls = true;
    fcfg.strip_post_think_newlines = true;
    mi::text::OutputFsm fsm(fcfg);
    std::vector<mi::text::OutputEvent> evs;
    fsm.feed("plan step</think>Hello!<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>", evs);
    fsm.flush(evs);
    std::string r_acc, c_acc, tc_acc;
    for (const auto& e : evs) {
        if (e.kind == mi::text::OutputEventKind::REASONING_DELTA) r_acc += e.text;
        else if (e.kind == mi::text::OutputEventKind::TEXT_DELTA) c_acc += e.text;
        else if (e.kind == mi::text::OutputEventKind::TOOL_CALL_DELTA) tc_acc += e.text;
    }
    check(r_acc == "plan step" && c_acc == "Hello!" && tc_acc.find("<function=get_weather>") != std::string::npos,
          "lfm3_output_fsm_reasoning_content_toolcall");

    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_qwen4_chat_prefix();
    test_document_replacement();
    test_dense_cache_markers();
    test_qwen4_chat_tools();
    test_fc_registry_unique();
    test_body_budget_follows_delivered_bytes();
    test_philox53_bounds_and_determinism();
    test_canot2_analytical_exactness();
    test_kh_and_reversible_penalties();
    test_conn_ledger_hands_over_silent_slots();
    test_mach_vm_telemetry();
    test_streaming_micache_hasher_and_governor();
    test_state_bank_and_ane_policy();
    test_phase3_spec_and_verify_arena();
    test_phase5_output_fsm_and_runtime_config();
    test_32slab_mask_invariant();
    test_wave5a_state_radix_and_io();
    test_wave8a_pure_cpp_text_and_fsm();
    test_paused_decode_stream();
    test_yielded_prefill_stream();
    test_wave8b_pure_cpp_http_keepalive_and_tool_choice();
    test_public_cors_origin_requires_key();
    test_lfm3_chat_template_and_fsm();
    std::printf("test_v2_invariants: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
