//! Lunamica decision functions. ABI v1 passes only integers. No ownership,
//! pointers, callbacks, tensor layout or clock source cross this boundary.

#[no_mangle]
pub extern "C" fn luna_short_v1(eligible: u8, prompt: u64, limit: i64) -> u8 {
    u8::from(eligible == 1 && prompt <= 512 && (1..=64).contains(&limit))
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
