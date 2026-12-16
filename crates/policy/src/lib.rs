//! Lunamica decision functions. ABI v1 passes only integers. No ownership,
//! pointers, callbacks, tensor layout or clock source cross this boundary.

#[no_mangle]
pub extern "C" fn luna_short_v1(eligible: u8, prompt: u64, limit: i64) -> u8 {
    u8::from(eligible == 1 && prompt <= 512 && (1..=64).contains(&limit))
}

/// A separate, resumable class. Mode 1 is text, mode 2 a tool request.
/// Neither can take a permit reserved for an existing short request.
#[no_mangle]
pub extern "C" fn luna_interactive_v1(mode: u8, prompt: u64, limit: i64) -> u8 {
    u8::from(
        (1..=512).contains(&prompt)
            && match mode {
                1 => (65..=1500).contains(&limit),
                2 => (1..=384).contains(&limit),
                _ => false,
            },
    )
}

/// Tool scheduling: 0 normal, 1 potential prefill host, 2 resumable guest.
/// The host must also have a long uncached tail at the actual prefill site.
#[no_mangle]
pub extern "C" fn luna_tool_turn_v1(eligible: u8, thinking: u8, prompt: u64, limit: i64) -> u8 {
    if eligible != 1 || thinking > 1 || limit <= 0 {
        return 0;
    }
    if prompt >= 4096 {
        return 1;
    }
    if thinking == 0 && luna_interactive_v1(2, prompt, limit) == 1 {
        return 2;
    }
    0
}

/// Additional eligibility only. The v1 text, forced-tool and long host
/// boundaries stay unchanged. Any guest still shares the existing loan limits.
#[no_mangle]
pub extern "C" fn luna_auto_guest_v1(
    enabled: u8,
    eligible: u8,
    thinking: u8,
    required: u8,
    prompt: u64,
    limit: i64,
) -> u8 {
    u8::from(
        enabled == 1
            && eligible == 1
            && thinking == 0
            && required == 0
            && (513..=768).contains(&prompt)
            && (1..=384).contains(&limit),
    )
}

/// Under a timed loan, an automatic tool follow-up can reuse the exact input
/// even when its serialized tool history no longer matches generated tokens.
#[no_mangle]
pub extern "C" fn luna_prompt_only_v1(
    enabled: u8,
    timed: u8,
    extended: u8,
    stored: u8,
    plain: u8,
    clean: u8,
) -> u8 {
    u8::from([enabled, timed, extended, stored, plain, clean] == [1; 6])
}

/// Schedule the fresh prefix instead of a tail too small to offer a turn.
/// Leave at least one token before the final (logits-producing) token.
#[no_mangle]
pub extern "C" fn luna_tool_prefix_v1(eligible: u8, start: i32, cut: i32, total: i32) -> u8 {
    u8::from(
        eligible == 1
            && start >= 0
            && i64::from(cut) - i64::from(start) >= 4096
            && (2..4096).contains(&(i64::from(total) - i64::from(cut))),
    )
}

/// A cold borrowed tool may skip its implicit prefix only when another client
/// is waiting. Keep the last guest and any pre-existing N-1 replay cut intact.
#[no_mangle]
pub extern "C" fn luna_cold_guest_v1(
    eligible: u8,
    start: i32,
    cut: i32,
    total: i32,
    behind: i32,
) -> u8 {
    u8::from(
        eligible == 1
            && start == 0
            && behind > 0
            && (256..=512).contains(&total)
            && cut >= 128
            && (2..256).contains(&(i64::from(total) - i64::from(cut))),
    )
}

/// A long system prefix followed by a long tail shares one scheduling window.
#[no_mangle]
pub extern "C" fn luna_tool_span_v1(eligible: u8, start: i32, cut: i32, total: i32) -> u8 {
    u8::from(
        eligible == 1
            && start >= 0
            && i64::from(cut) - i64::from(start) >= 4096
            && i64::from(total) - i64::from(cut) >= 4096,
    )
}

/// Only a mixed batch gets the longer allowance. Stop admitting with
/// less than 400 ms left, and never grant more than one 2 s slice.
#[no_mangle]
pub extern "C" fn luna_loan_us_v1(used: i32, elapsed_us: i64) -> i64 {
    if (0..8).contains(&used) && (0..=4_100_000).contains(&elapsed_us) {
        (4_500_000 - elapsed_us).min(2_000_000)
    } else {
        0
    }
}

/// Only for extra resumable work in an already open, second mixed handoff.
/// Reserve 1.2 s before starting a guest. No extra wall time is allocated.
#[no_mangle]
pub extern "C" fn luna_spare_us_v1(initial: i32, fresh: i32, used: i32, elapsed_us: i64) -> i64 {
    if !(8..10).contains(&used)
        || initial <= used
        || fresh < 4096
        || !(0..=3_300_000).contains(&elapsed_us)
    {
        return 0;
    }
    (4_500_000 - elapsed_us).min(2_000_000)
}

/// The frozen mixed queue on a long tail earns two interactive turns
/// per additional 4096 committed rows. No credit for replayed or cached rows.
#[no_mangle]
pub extern "C" fn luna_backlog_us_v1(fresh: i32, used: i32, elapsed_us: i64, initial: i32) -> i64 {
    if used < 8 {
        return 0;
    }
    earned_us(fresh, used, elapsed_us, initial, 1_200_000)
}

/// A long mixed queue can exhaust the clock before all eight ordinary
/// starts. Spend earned time on a remaining start, never on an extra one.
#[no_mangle]
pub extern "C" fn luna_early_us_v1(fresh: i32, used: i32, elapsed_us: i64, initial: i32) -> i64 {
    if !(1..8).contains(&used) || luna_progress_us_v1(fresh, used, elapsed_us, 1) > 0 {
        return 0;
    }
    earned_us(fresh, used, elapsed_us, initial, 1_200_000)
}

/// Lower the minimum useful slice for the last eligible invitation only.
/// The caller must recheck the live queue and frozen ticket limit.
#[no_mangle]
pub extern "C" fn luna_last_us_v1(fresh: i32, used: i32, elapsed_us: i64, initial: i32) -> i64 {
    if !(8..16).contains(&used) || initial != used + 1 {
        return 0;
    }
    earned_us(fresh, used, elapsed_us, initial, 1_000_000)
}

fn earned_us(fresh: i32, used: i32, elapsed_us: i64, initial: i32, minimum: i64) -> i64 {
    if fresh < 8192 || used >= 16 || elapsed_us < 0 || initial <= 8 || initial <= used {
        return 0;
    }
    let bonus = (initial - 8).min(8).min(2 * (fresh / 4096 - 1));
    let remaining = 4_500_000 + i64::from(bonus) * 625_000 - elapsed_us;
    if used >= 8 + bonus || remaining < minimum {
        return 0;
    }
    remaining.min(2_000_000)
}

/// Permit a metered priority turn only when the original priority prefix
/// still accounts for every waiting short text. No new time allowance.
#[no_mangle]
pub extern "C" fn luna_timed_text_v1(
    initial: i32,
    priority: i32,
    left: i32,
    waiting: i32,
    live: i32,
    safe: i32,
) -> u8 {
    let used = i64::from(initial) - i64::from(left);
    u8::from(
        (8..16).contains(&used)
            && priority > 8
            && priority < initial
            && left == waiting
            && live > 0
            && live == safe
            && i64::from(priority) - used == i64::from(live),
    )
}

/// Reward committed work in this request's uninterrupted prefill tail. Keep the old
/// envelope up to 64 Ki tokens. Add at most four invitations and two seconds.
#[no_mangle]
pub extern "C" fn luna_progress_us_v1(fresh: i32, used: i32, elapsed_us: i64, mixed: u8) -> i64 {
    luna_burst_us_v1(fresh, used, elapsed_us, mixed, 0)
}

/// Only short text can use the frozen queue sample. Once an interactive
/// request appears, fall back to the original mixed budget. Never add the
/// long-context and burst allowances together.
#[no_mangle]
pub extern "C" fn luna_burst_us_v1(
    fresh: i32,
    used: i32,
    elapsed_us: i64,
    mixed: u8,
    initial: i32,
) -> i64 {
    if fresh < 0 || elapsed_us < 0 || mixed > 1 || initial < 0 {
        return 0;
    }
    let burst = if mixed == 0 {
        (initial - 8).clamp(0, 8).min(2 * (fresh / 2048))
    } else {
        0
    };
    let extra = (fresh / 32_768 - 1).clamp(0, 4);
    if !(0..8 + extra.max(burst)).contains(&used) {
        return 0;
    }
    let spent = elapsed_us - i64::from((2 * extra).max(burst)) * 250_000;
    if mixed == 1 {
        luna_loan_us_v1(0, spent.max(0))
    } else {
        i64::from(spent < 2_500_000) * 2_000_000
    }
}

/// Price only a metered interactive advance. Span excludes cached tokens.
/// Mode 1 brings forward up to two scheduled turns. Mode 2 also lets a
/// one-credit span fit a tenth start, never a longer cumulative deadline.
#[no_mangle]
pub extern "C" fn luna_advance_us_v1(
    fresh: i32,
    span: i32,
    used: i32,
    elapsed_us: i64,
    mode: u8,
) -> i64 {
    if !(1..=2).contains(&mode)
        || !(8..10).contains(&used)
        || elapsed_us < 0
        || fresh < 8192
        || i64::from(fresh) + 512 > i64::from(span)
    {
        return 0;
    }
    let levels = ((span - 512) / 32768 - 1).clamp(0, 2);
    if levels == 0 || (mode == 1 && used >= 8 + levels) {
        return 0;
    }
    let left = 4_500_000 + i64::from(levels) * 500_000 - elapsed_us;
    if left < 400_000 {
        return 0;
    }
    left.min(2_000_000)
}

/// Stop borrowing the model at the next committed token boundary. This
/// does not change the generation limit or the client's finish reason.
#[no_mangle]
pub extern "C" fn luna_park_v1(guest: u8, generated: i32, elapsed_us: i64) -> u8 {
    luna_park_v2(guest, generated, elapsed_us, 2_000_000)
}

#[no_mangle]
pub extern "C" fn luna_park_v2(guest: u8, generated: i32, elapsed_us: i64, loan_us: i64) -> u8 {
    u8::from(guest == 1 && generated > 0 && (generated >= 112 || elapsed_us >= loan_us))
}

/// Only called for the opt-in short3 experiment, once per saved prefix.
#[no_mangle]
pub extern "C" fn luna_short3_v1(waiting: i32) -> i32 {
    waiting.clamp(0, 3)
}

/// Permit at most two later checkpoints after an initial short handoff.
/// Require new long-request work before another handoff and leave a useful tail.
#[no_mangle]
pub extern "C" fn luna_recheck_v1(round: i32, prev: i32, pos: i32, end: i32, waiting: i32) -> u8 {
    u8::from(round <= 2 && luna_recheck8_v1(round, prev, pos, end, waiting) == 1)
}

/// Limit new invitations across the entire prefill, including failed handoffs.
#[no_mangle]
pub extern "C" fn luna_admit8_v1(used: i32, elapsed_us: i64) -> u8 {
    u8::from((0..8).contains(&used) && (0..2_500_000).contains(&elapsed_us))
}

#[no_mangle]
pub extern "C" fn luna_recheck8_v1(round: i32, prev: i32, pos: i32, end: i32, waiting: i32) -> u8 {
    u8::from(
        (1..8).contains(&round)
            && prev > 0
            && waiting > 0
            && i64::from(pos) - i64::from(prev) >= 2048
            && i64::from(end) - i64::from(pos) >= 512,
    )
}

/// Extra starts only. The first three retain the original scheduling policy.
#[no_mangle]
pub extern "C" fn luna_extra_short_v1(waiting: i32, served: i32, elapsed_ms: i64) -> u8 {
    u8::from((3..7).contains(&served) && served < waiting && (0..1500).contains(&elapsed_ms))
}

/// After the normal 1500 ms gate closes, let a second mixed round use
/// the rest of its original eight turns. The global clock still applies.
#[no_mangle]
pub extern "C" fn luna_drain_v1(
    eligible: u8,
    round: i32,
    prior: i32,
    waiting: i32,
    served: i32,
    elapsed_ms: i64,
) -> u8 {
    u8::from(
        eligible == 1
            && round == 2
            && (3..=4).contains(&prior)
            && (4..=8 - prior).contains(&waiting)
            && (3..waiting).contains(&served)
            && (1500..3000).contains(&elapsed_ms),
    )
}

/// The caller checks whether yielding is possible and parses the configured row count.
#[no_mangle]
pub extern "C" fn luna_first_v1(
    waiting: u8,
    prior: i32,
    current: i32,
    age_ms: i64,
    rows: i32,
) -> i32 {
    let recent = prior > 0 && prior.abs_diff(current) <= 512 && (0..10_000).contains(&age_ms);
    if (waiting == 1 || recent) && matches!(rows, 1536 | 1792 | 2048 | 2304 | 2560 | 3072) {
        rows
    } else {
        0
    }
}

/// All positions are relative to the same starting offset.
#[no_mangle]
pub extern "C" fn luna_second_v1(first: i32, end: i32, cut: i32) -> i32 {
    if (1536..=3072).contains(&first)
        && first % 256 == 0
        && end > first + 4096
        && (6656..end).contains(&cut)
    {
        6144 - first
    } else {
        0
    }
}

/// Cumulative observations for this request only. The backend clips each round
/// to 20ms before accumulation. Never reset the sampler when bypassing draft.
#[no_mangle]
pub extern "C" fn luna_bypass_v1(
    enabled: u8,
    remaining: i32,
    rounds: i32,
    drafted: i32,
    accepted: i32,
    produced: i32,
    clipped_us: i64,
) -> u8 {
    if enabled != 1
        || remaining < 32
        || !matches!(rounds, 8 | 16 | 24 | 32)
        || drafted < 8
        || !(0..=drafted).contains(&accepted)
        || produced <= 0
    {
        return 0;
    }
    let (rate, us, twice_yield) = if rounds == 8 {
        (35, 7500, 3)
    } else {
        (40, 6650, 4)
    };
    let produced = i64::from(produced);
    u8::from(
        100 * i64::from(accepted) <= rate * i64::from(drafted)
            && clipped_us >= us * produced
            && 2 * produced <= twice_yield * i64::from(rounds),
    )
}

/// Reasons returned by `luna_disk_v1`. Positive means write the prefix to SSD.
pub const DISK_SAVE: i32 = 1;
pub const DISK_OFF: i32 = 0;
pub const DISK_SHORT: i32 = -1;
pub const DISK_OVER_CAP: i32 = -2;
pub const DISK_WRITE_BUDGET: i32 = -3;
pub const DISK_LOW_FREE: i32 = -4;
pub const DISK_NOT_WORTH: i32 = -5;
pub const DISK_BAD_INPUT: i32 = -6;

/// Decides whether one prefix checkpoint may be written to SSD. The caller
/// measures sizes, free space and timings; this function only compares them.
/// `cap` limits one checkpoint and `budget` limits the current write window.
/// Zero disables either limit. `written` counts application bytes already
/// written in the window. `free` must cover the entire write plus the
/// `min_free` reserve, even when that reserve is zero. Costs are
/// estimates in microseconds: recomputing the prefix (`prefill_us`), writing
/// it once (`write_us`) and restoring it per hit (`read_us`). `reuse` is the
/// expected number of later hits. A refusal never touches the RAM path.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn luna_disk_v1(
    enabled: u8,
    tokens: u64,
    min_tokens: u64,
    bytes: u64,
    cap: u64,
    written: u64,
    budget: u64,
    free: u64,
    min_free: u64,
    reuse: u32,
    prefill_us: u64,
    write_us: u64,
    read_us: u64,
) -> i32 {
    if enabled != 1 {
        return DISK_OFF;
    }
    if tokens == 0 || bytes == 0 {
        return DISK_BAD_INPUT;
    }
    if tokens < min_tokens {
        return DISK_SHORT;
    }
    if cap > 0 && bytes > cap {
        return DISK_OVER_CAP;
    }
    if budget > 0 && u128::from(written) + u128::from(bytes) > u128::from(budget) {
        return DISK_WRITE_BUDGET;
    }
    if u128::from(free) < u128::from(bytes) + u128::from(min_free) {
        return DISK_LOW_FREE;
    }
    // Save only if the expected hits recover the write: reuse * (prefill - read) > write.
    let saved = u128::from(reuse) * u128::from(prefill_us.saturating_sub(read_us));
    if saved > u128::from(write_us) {
        DISK_SAVE
    } else {
        DISK_NOT_WORTH
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn advance_uses_only_the_uncached_tail_and_one_cumulative_clock() {
        for (fresh, span, turns, us, level, want) in [
            (8191, 68842, 8, 0, 1, 0),
            (8192, 66047, 8, 0, 1, 0),
            (8192, 66048, 8, 4600000, 1, 400000),
            (8192, 68842, 8, 4600001, 1, 0),
            (8192, 68842, 8, 0, 1, 2000000),
            (8192, 68842, 9, 4333777, 1, 0),
            (8192, 68842, 9, 4333777, 2, 666223),
            (8192, 68842, 9, 4600001, 2, 0),
            (8192, 98815, 9, 5100000, 2, 0),
            (8192, 98816, 9, 5100000, 1, 400000),
            (8192, 196287, 9, 5100001, 2, 0),
            (8192, 196287, 10, 0, 2, 0),
            (8192, 196287, 7, 0, 2, 0),
            (65536, 66047, 8, 0, 2, 0),
            (8192, 68842, 9, -1, 2, 0),
            (8192, 68842, 8, 0, 0, 0),
            (8192, 68842, 8, 0, 3, 0),
        ] {
            assert_eq!(luna_advance_us_v1(fresh, span, turns, us, level), want);
        }
    }

    #[test]
    fn second_mixed_round_can_finish_a_small_queue() {
        for (on, round, before, waiting, served, ms, want) in [
            (1, 2, 4, 4, 3, 1500, 1),
            (1, 2, 3, 5, 3, 2200, 1),
            (1, 2, 3, 5, 4, 2999, 1),
            (1, 2, 3, 4, 3, 3000, 0),
            (1, 2, 3, 4, 3, 1499, 0),
            (1, 2, 4, 5, 3, 1700, 0),
            (1, 2, 3, 4, 4, 1700, 0),
            (0, 2, 4, 4, 3, 1700, 0),
            (1, 1, 4, 4, 3, 1700, 0),
            (1, 3, 4, 4, 3, 1700, 0),
            (1, 2, i32::MAX, 4, 3, 1700, 0),
        ] {
            assert_eq!(luna_drain_v1(on, round, before, waiting, served, ms), want);
        }
    }

    #[test]
    fn initial_burst_only_earns_time_for_committed_rows() {
        // The ninth waiter can unlock one ticket, no matter how many arrive later.
        for (rows, used, elapsed, mixed, initial, expected) in [
            (2047, 8, 0, 1, 16, 0),
            (2048, 8, 0, 1, 8, 0),
            (2048, 8, 4_600_000, 1, 9, 0),
            (2048, 8, 2_749_999, 0, 9, 2_000_000),
            (2048, 8, 2_750_000, 0, 9, 0),
            (2048, 9, 2_999_999, 0, 16, 2_000_000),
            (2048, 10, 0, 0, 16, 0),
            (2048, 8, 4_600_001, 1, 9, 0),
            (4096, 9, 0, 1, 9, 0),
            (4096, 9, 5_100_000, 1, 10, 0),
            (4096, 8, 0, 1, 16, 0),
            (6144, 10, 3_999_999, 0, 15, 2_000_000),
            (6144, 10, 4_000_000, 0, 15, 0),
            (8192, 11, 6_100_000, 1, 16, 0),
            (8192, 15, 4_499_999, 0, 16, 2_000_000),
            (8192, 15, 4_500_000, 0, 16, 0),
            (8192, 16, 0, 0, i32::MAX, 0),
            (196288, 15, 4_499_999, 0, i32::MAX, 2_000_000),
            (196288, 11, 6_100_000, 1, 16, 400_000),
            (8192, 12, 0, 1, 16, 0),
            (98304, 10, 0, 1, 8, 0),
            (98304, 9, 5_100_000, 1, 8, 400_000),
            (196288, 12, 0, 1, i32::MAX, 0),
            (196288, 11, 6_100_001, 1, 16, 0),
            (i32::MAX, 0, 0, 1, i32::MIN, 0),
            (-1, 0, 0, 0, 12, 0),
            (2048, 4, 0, 2, 11, 0),
        ] {
            assert_eq!(
                luna_burst_us_v1(rows, used, elapsed, mixed, initial),
                expected
            );
        }
    }
    #[test]
    fn cold_guest_preserves_last_turn_and_replay_split() {
        assert_eq!(luna_cold_guest_v1(1, 0, 286, 343, 2), 1);
        assert_eq!(luna_cold_guest_v1(1, 0, 286, 343, 0), 0);
        assert_eq!(luna_cold_guest_v1(1, 1, 286, 343, 1), 0);
        assert_eq!(luna_cold_guest_v1(1, 0, 128, 383, 1), 1);
        assert_eq!(luna_cold_guest_v1(1, 0, 128, 384, 1), 0);
        assert_eq!(luna_cold_guest_v1(1, 0, 300, 512, 1), 1);
        assert_eq!(luna_cold_guest_v1(1, 0, 300, 513, 1), 0);
        assert_eq!(luna_cold_guest_v1(0, 0, 286, 343, 3), 0);
        assert_eq!(luna_cold_guest_v1(1, 0, 344, 343, 1), 0);
        assert_eq!(luna_cold_guest_v1(1, 0, 255, 256, 1), 0);
    }
    #[test]
    fn long_tool_suffix_uses_the_same_window() {
        assert_eq!(luna_tool_span_v1(1, 225, 16629, 20724), 0);
        assert_eq!(luna_tool_span_v1(1, 225, 16629, 20725), 1);
        assert_eq!(luna_tool_span_v1(1, 12534, 16629, 20725), 0);
        assert_eq!(luna_tool_span_v1(1, 12533, 16629, 20725), 1);
        assert_eq!(luna_tool_span_v1(1, 225, 16629, 196288), 1);
        assert_eq!(luna_tool_span_v1(0, 225, 16629, 196288), 0);
    }
    #[test]
    fn tool_prefix_edges() {
        assert_eq!(luna_tool_prefix_v1(1, 225, 16636, 16666), 1);
        assert_eq!(luna_tool_prefix_v1(1, 225, 4321, 4323), 1);
        assert_eq!(luna_tool_prefix_v1(1, 226, 4321, 4323), 0);
        assert_eq!(luna_tool_prefix_v1(1, 225, 4321, 4322), 0);
        assert_eq!(luna_tool_prefix_v1(1, 225, 4321, 8417), 0);
        assert_eq!(luna_tool_prefix_v1(1, i32::MIN, i32::MAX, 1), 0);
        assert_eq!(luna_tool_prefix_v1(0, 225, 16636, 16666), 0);
    }
    #[test]
    fn prompt_only_needs_all_six_conditions() {
        assert_eq!(luna_prompt_only_v1(1, 1, 1, 1, 1, 1), 1);
        for bad in [0, 2, 255] {
            assert_eq!(luna_prompt_only_v1(bad, 1, 1, 1, 1, 1), 0);
            assert_eq!(luna_prompt_only_v1(1, bad, 1, 1, 1, 1), 0);
            assert_eq!(luna_prompt_only_v1(1, 1, bad, 1, 1, 1), 0);
            assert_eq!(luna_prompt_only_v1(1, 1, 1, bad, 1, 1), 0);
            assert_eq!(luna_prompt_only_v1(1, 1, 1, 1, bad, 1), 0);
            assert_eq!(luna_prompt_only_v1(1, 1, 1, 1, 1, bad), 0);
        }
    }
    #[test]
    fn additional_auto_guests_are_opt_in_and_bounded() {
        for (enabled, eligible, thinking, required, prompt, limit, want) in [
            (1, 1, 0, 0, 512, 192, 0),
            (1, 1, 0, 0, 513, 1, 1),
            (1, 1, 0, 0, 568, 192, 1),
            (1, 1, 0, 0, 655, 192, 1),
            (1, 1, 0, 0, 768, 384, 1),
            (1, 1, 0, 0, 769, 192, 0),
            (1, 1, 0, 0, 4096, 192, 0),
            (1, 1, 0, 0, 568, 0, 0),
            (1, 1, 0, 0, 568, 385, 0),
            (0, 1, 0, 0, 568, 192, 0),
            (1, 0, 0, 0, 568, 192, 0),
            (1, 1, 1, 0, 568, 192, 0),
            (1, 1, 0, 1, 568, 192, 0),
        ] {
            assert_eq!(
                luna_auto_guest_v1(enabled, eligible, thinking, required, prompt, limit),
                want
            );
        }
    }

    #[test]
    fn tool_turn_boundaries() {
        // Off, long prefill host, or bounded interactive guest.
        for (eligible, thinking, prompt, limit, want) in [
            (0, 0, 512, 256, 0),
            (2, 0, 4096, 256, 0),
            (1, 2, 4096, 256, 0),
            (1, 0, 0, 256, 0),
            (1, 0, 512, 384, 2),
            (1, 0, 513, 384, 0),
            (1, 0, 512, 385, 0),
            (1, 1, 512, 100, 0),
            (1, 0, 4095, 256, 0),
            (1, 0, 4096, 256, 1),
            (1, 1, 4096, 512, 1),
            (1, 0, 4096, 0, 0),
            (1, 0, 196288, 256, 1),
        ] {
            assert_eq!(luna_tool_turn_v1(eligible, thinking, prompt, limit), want);
        }
    }
    #[test]
    fn interactive_boundaries() {
        for (mode, prompt, limit, want) in [
            (0, 40, 384, 0),
            (1, 0, 384, 0),
            (1, 42, 64, 0),
            (1, 42, 65, 1),
            (1, 512, 384, 1),
            (1, 66, 1500, 1),
            (1, 66, 1501, 0),
            (2, 359, 288, 1),
            (2, 512, 384, 1),
            (2, 384, 385, 0),
            (2, 513, 288, 0),
            (2, 1, 0, 0),
            (3, 256, 288, 0),
        ] {
            assert_eq!(luna_interactive_v1(mode, prompt, limit), want);
        }
    }
    #[test]
    fn admission_limits() {
        for (e, n, k, want) in [
            (1, 512, 64, 1),
            (0, 1, 1, 0),
            (1, 513, 1, 0),
            (1, 1, -1, 0),
            (1, 5, 0, 0),
            (1, 1, 65, 0),
            (1, u64::MAX, 1, 0),
        ] {
            assert_eq!(luna_short_v1(e, n, k), want);
        }
    }
    #[test]
    fn renew_only_from_fresh_long_prefill_rows() {
        for (fresh, used, elapsed, mixed, want) in [
            (65_535, 8, 0, 1, 0),
            (65_536, 8, 4_100_000, 1, 900_000),
            (65_536, 8, 4_600_000, 1, 400_000),
            (65_536, 8, 4_600_001, 1, 0),
            (65_536, 9, 0, 1, 0),
            (98_304, 9, 3_499_999, 0, 2_000_000),
            (98_304, 9, 3_500_000, 0, 0),
            (163_840, 11, 6_100_000, 1, 400_000),
            (i32::MAX, 12, 0, 1, 0),
            (i32::MAX, 11, 6_100_001, 1, 0),
            (i32::MAX, 11, 4_500_000, 0, 0),
            (-1, 0, 0, 0, 0),
            (0, -1, 0, 1, 0),
            (65_536, 0, -1, 1, 0),
            (65_536, 0, 0, 2, 0),
        ] {
            assert_eq!(luna_progress_us_v1(fresh, used, elapsed, mixed), want);
        }
    }
    #[test]
    fn timed_text_needs_the_original_mixed_tail() {
        // Starting queue, initial priority, remaining, live waiting, priority, resumable.
        for (n, p, left, queued, live, safe, expected) in [
            (16, 9, 8, 8, 1, 1, 1),
            (16, 15, 8, 8, 7, 7, 1),
            (16, 15, 2, 2, 1, 1, 1),
            (16, 9, 8, 8, 1, 0, 0),
            (16, 9, 8, 9, 2, 2, 0),
            (16, 9, 8, 8, 2, 2, 0),
            (16, 9, 9, 9, 2, 2, 0),
            (16, 8, 8, 8, 1, 1, 0),
            (16, 9, 7, 7, 0, 0, 0),
            (16, 16, 8, 8, 8, 8, 0),
            (9, 9, 1, 1, 1, 1, 0),
            (i32::MAX, 9, i32::MIN, 0, 1, 1, 0),
        ] {
            assert_eq!(luna_timed_text_v1(n, p, left, queued, live, safe), expected);
        }
    }

    #[test]
    fn earned_time_can_cover_an_early_interactive_turn() {
        for (fresh, used, elapsed, queue, expected) in [
            (8191, 7, 4_155_069, 16, 0),
            (8192, 7, 4_155_069, 16, 1_594_931),
            (8192, 7, 4_100_000, 16, 0),
            (8192, 7, 4_100_001, 16, 1_649_999),
            (8192, 0, 4_155_069, 16, 0),
            (8192, 8, 4_155_069, 16, 0),
            (8192, 6, 4_550_000, 16, 1_200_000),
            (8192, 6, 4_550_001, 16, 0),
            (12288, 6, 4_550_001, 16, 2_000_000),
            (12288, 6, 4_550_001, 9, 0),
            (65536, 7, 4_155_069, 16, 0),
            (20480, 1, 8_300_000, 16, 1_200_000),
            (20480, 1, 8_300_001, 16, 0),
            (20480, 7, 4_500_000, 8, 0),
            (20480, 7, -1, 16, 0),
            (i32::MAX, 7, i64::MAX, i32::MAX, 0),
        ] {
            assert_eq!(luna_early_us_v1(fresh, used, elapsed, queue), expected);
        }
    }

    #[test]
    fn last_loan_stays_within_the_same_clock() {
        for (fresh, used, elapsed, queue, grant) in [
            (20480, 15, 8_319_873, 16, 1_180_127),
            (20480, 15, 8_500_000, 16, 1_000_000),
            (20480, 15, 8_500_001, 16, 0),
            (20480, 15, 8_300_000, 16, 1_200_000),
            (20479, 15, 8_319_873, 16, 0),
            (20480, 14, 8_319_873, 16, 0),
            (20480, 15, 8_319_873, 17, 0),
            (8192, 8, 4_125_000, 9, 1_000_000),
            (8192, 8, 4_125_001, 9, 0),
            (8192, 7, 4_125_000, 8, 0),
            (20480, 15, -1, 16, 0),
            (20480, 15, i64::MAX, 16, 0),
            (20480, i32::MAX, 0, i32::MIN, 0),
        ] {
            assert_eq!(luna_last_us_v1(fresh, used, elapsed, queue), grant);
        }
    }

    #[test]
    fn long_mixed_credit_is_bounded_by_progress_and_the_first_sample() {
        for (fresh, used, elapsed, queue, want) in [
            (8191, 8, 0, 16, 0),
            (8192, 8, 3_600_000, 16, 2_000_000),
            (8192, 9, 4_550_000, 16, 1_200_000),
            (8192, 9, 4_550_001, 16, 0),
            (8192, 10, 0, 16, 0),
            (12288, 10, 5_000_000, 16, 2_000_000),
            (20480, 15, 8_300_000, 16, 1_200_000),
            (20480, 15, 8_300_001, 16, 0),
            (20480, 16, 0, i32::MAX, 0),
            (20480, 7, 0, 16, 0),
            (20480, 9, 0, 9, 0),
            (20480, 8, -1, 9, 0),
            (i32::MAX, 15, i64::MAX, 16, 0),
        ] {
            assert_eq!(luna_backlog_us_v1(fresh, used, elapsed, queue), want);
        }
    }

    #[test]
    fn spare_requires_original_queue_and_time_for_an_interactive_turn() {
        // Two invitations at most, without expanding the 4.5 second total.
        assert_eq!(luna_spare_us_v1(16, 4096, 8, 2_870_000), 1_630_000);
        assert_eq!(luna_spare_us_v1(10, 4096, 9, 3_300_000), 1_200_000);
        assert_eq!(luna_spare_us_v1(9, 4096, 8, 0), 2_000_000);
        for args in [
            (8, 4096, 8, 0),
            (9, 4096, 9, 0),
            (16, 4095, 8, 0),
            (16, 4096, 7, 0),
            (16, 4096, 10, 0),
            (16, 4096, 8, -1),
            (16, 4096, 8, 3_300_001),
            (i32::MAX, i32::MAX, 9, i64::MAX),
        ] {
            assert_eq!(luna_spare_us_v1(args.0, args.1, args.2, args.3), 0);
        }
    }

    #[test]
    fn loan_is_limited_by_the_remaining_mixed_budget() {
        for (used, elapsed, grant) in [
            (0, 0, 2_000_000),
            (4, 2_499_999, 2_000_000),
            (6, 2_950_000, 1_550_000),
            (7, 4_100_000, 400_000),
            (7, 4_100_001, 0),
            (8, 0, 0),
            (-1, 0, 0),
            (2, -1, 0),
            (1, i64::MAX, 0),
        ] {
            assert_eq!(luna_loan_us_v1(used, elapsed), grant);
        }
    }
    #[test]
    fn park_only_inside_a_live_invitation() {
        for (guest, tokens, elapsed, want) in [
            (0, 1500, 9_000_000, 0),
            (1, 111, 1_999_999, 0),
            (1, 112, 1, 1),
            (1, 1, 2_000_000, 1),
            (1, 0, 2_000_000, 0),
            (2, 112, 2_000_000, 0),
        ] {
            assert_eq!(luna_park_v1(guest, tokens, elapsed), want);
        }
        assert_eq!(luna_park_v2(1, 2, 400_000, 400_000), 1);
        assert_eq!(luna_park_v2(1, 2, 399_999, 400_000), 0);
    }
    #[test]
    fn extra_short_boundaries() {
        for (n, served, ms, want) in [
            (7, 3, 0, 1),
            (4, 3, 1499, 1),
            (8, 6, 1499, 1),
            (7, 7, 10, 0),
            (9, 7, 0, 0),
            (7, 3, 1500, 0),
            (7, 2, 0, 0),
            (3, 3, 0, 0),
            (7, 3, -1, 0),
            (i32::MIN, i32::MAX, i64::MAX, 0),
        ] {
            assert_eq!(luna_extra_short_v1(n, served, ms), want);
        }
    }
    #[test]
    fn short3_budget_bounds() {
        for (waiting, want) in [
            (i32::MIN, 0),
            (-1, 0),
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 3),
            (i32::MAX, 3),
        ] {
            assert_eq!(luna_short3_v1(waiting), want);
        }
    }
    #[test]
    fn recent_or_waiting() {
        assert_eq!(luna_first_v1(0, 1024, 1536, 9999, 2304), 2304);
        assert_eq!(luna_first_v1(0, 1024, 1536, 10000, 2304), 0);
        assert_eq!(luna_first_v1(0, 1024, 1537, 0, 2304), 0);
        assert_eq!(luna_first_v1(0, 0, 1, 0, 2304), 0);
        assert_eq!(luna_first_v1(1, 0, 1, -1, 2304), 2304);
        assert_eq!(luna_first_v1(1, 0, 1, 0, 2816), 0);
        assert_eq!(luna_first_v1(0, i32::MAX, i32::MIN, 0, 2304), 0);
    }
    #[test]
    fn branch_and_native_span() {
        assert_eq!(luna_second_v1(2304, 8286, 8217), 3840);
        assert_eq!(luna_second_v1(2304, 8286, 6655), 0);
        assert_eq!(luna_second_v1(2304, 8286, 6656), 3840);
        assert_eq!(luna_second_v1(2816, 6912, 6656), 0);
        assert_eq!(luna_second_v1(2816, 6913, 6656), 3328);
        assert_eq!(luna_second_v1(2304, 8286, 8286), 0);
        assert_eq!(luna_second_v1(i32::MAX, i32::MIN, 0), 0);
    }
    #[test]
    fn decode_limits() {
        assert_eq!(luna_bypass_v1(1, 32, 8, 12, 4, 12, 90000), 1);
        assert_eq!(luna_bypass_v1(1, 32, 8, 12, 4, 12, 89999), 0);
        assert_eq!(luna_bypass_v1(1, 32, 8, 11, 4, 12, 90000), 0);
        assert_eq!(luna_bypass_v1(1, 31, 8, 12, 4, 12, 90000), 0);
        assert_eq!(luna_bypass_v1(1, 32, 16, 40, 16, 32, 212800), 1);
        assert_eq!(luna_bypass_v1(0, 32, 16, 40, 16, 32, 212800), 0);
        assert_eq!(luna_bypass_v1(1, 32, 17, 40, 16, 33, 300000), 0);
    }
    #[derive(Clone, Copy)]
    struct Disk {
        enabled: u8,
        tokens: u64,
        min_tokens: u64,
        bytes: u64,
        cap: u64,
        written: u64,
        budget: u64,
        free: u64,
        min_free: u64,
        reuse: u32,
        prefill_us: u64,
        write_us: u64,
        read_us: u64,
    }
    impl Disk {
        fn run(self) -> i32 {
            luna_disk_v1(
                self.enabled,
                self.tokens,
                self.min_tokens,
                self.bytes,
                self.cap,
                self.written,
                self.budget,
                self.free,
                self.min_free,
                self.reuse,
                self.prefill_us,
                self.write_us,
                self.read_us,
            )
        }
    }
    const BASE: Disk = Disk {
        enabled: 1,
        tokens: 4096,
        min_tokens: 1024,
        bytes: 100,
        cap: 1000,
        written: 0,
        budget: 0,
        free: 10_000,
        min_free: 500,
        reuse: 2,
        prefill_us: 900,
        write_us: 1000,
        read_us: 300,
    };
    #[test]
    fn disk_limits() {
        assert_eq!(BASE.run(), DISK_SAVE); // 2 * (900 - 300) > 1000
        for enabled in [0, 2] {
            assert_eq!(Disk { enabled, ..BASE }.run(), DISK_OFF);
        }
        assert_eq!(Disk { tokens: 0, ..BASE }.run(), DISK_BAD_INPUT);
        assert_eq!(Disk { bytes: 0, ..BASE }.run(), DISK_BAD_INPUT);
        assert_eq!(
            Disk {
                tokens: 1023,
                ..BASE
            }
            .run(),
            DISK_SHORT
        );
        assert_eq!(
            Disk {
                tokens: 1024,
                ..BASE
            }
            .run(),
            DISK_SAVE
        );
        assert_eq!(
            Disk {
                bytes: 1001,
                ..BASE
            }
            .run(),
            DISK_OVER_CAP
        );
        assert_eq!(
            Disk {
                bytes: 1001,
                cap: 0,
                ..BASE
            }
            .run(),
            DISK_SAVE
        );
        let window = Disk {
            budget: 1000,
            ..BASE
        };
        assert_eq!(
            Disk {
                written: 900,
                ..window
            }
            .run(),
            DISK_SAVE
        );
        assert_eq!(
            Disk {
                written: 901,
                ..window
            }
            .run(),
            DISK_WRITE_BUDGET
        );
        assert_eq!(
            Disk {
                written: u64::MAX,
                ..window
            }
            .run(),
            DISK_WRITE_BUDGET
        );
        assert_eq!(Disk { free: 599, ..BASE }.run(), DISK_LOW_FREE);
        assert_eq!(Disk { free: 600, ..BASE }.run(), DISK_SAVE);
    }
    #[test]
    fn disk_free_space() {
        let no_reserve = Disk {
            min_free: 0,
            ..BASE
        };
        for free in [0, BASE.bytes - 1] {
            assert_eq!(Disk { free, ..no_reserve }.run(), DISK_LOW_FREE);
        }
        assert_eq!(
            Disk {
                free: BASE.bytes,
                ..no_reserve
            }
            .run(),
            DISK_SAVE
        );
        let full = Disk {
            bytes: u64::MAX,
            cap: u64::MAX,
            budget: u64::MAX,
            free: u64::MAX,
            ..no_reserve
        };
        assert_eq!(full.run(), DISK_SAVE);
        assert_eq!(
            Disk {
                min_free: 1,
                ..full
            }
            .run(),
            DISK_LOW_FREE
        );
        assert_eq!(Disk { written: 1, ..full }.run(), DISK_WRITE_BUDGET);
    }
    #[test]
    fn disk_break_even() {
        let slow_write = Disk {
            write_us: 1200,
            ..BASE
        };
        assert_eq!(slow_write.run(), DISK_NOT_WORTH); // a tie is not a win
        assert_eq!(
            Disk {
                reuse: 3,
                ..slow_write
            }
            .run(),
            DISK_SAVE
        );
        assert_eq!(Disk { reuse: 0, ..BASE }.run(), DISK_NOT_WORTH);
        assert_eq!(
            Disk {
                read_us: 900,
                ..BASE
            }
            .run(),
            DISK_NOT_WORTH
        );
        assert_eq!(
            Disk {
                read_us: u64::MAX,
                ..BASE
            }
            .run(),
            DISK_NOT_WORTH
        );
        let huge = Disk {
            reuse: u32::MAX,
            prefill_us: u64::MAX,
            write_us: u64::MAX,
            read_us: 0,
            ..BASE
        };
        assert_eq!(huge.run(), DISK_SAVE);
    }
}
