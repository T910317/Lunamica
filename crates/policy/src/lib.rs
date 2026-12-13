//! Lunamica decision functions. ABI v1 passes only integers. No ownership,
//! pointers, callbacks, tensor layout or clock source cross this boundary.

#[no_mangle]
pub extern "C" fn luna_short_v1(eligible: u8, prompt: u64, limit: i64) -> u8 {
    u8::from(eligible == 1 && prompt <= 512 && (1..=64).contains(&limit))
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

#[cfg(test)]
mod tests {
    use super::*;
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
}
