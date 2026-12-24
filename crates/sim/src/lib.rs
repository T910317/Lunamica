//! Model-free replay of arrival traces against the Rust decision functions.
//!
//! The simulator mirrors the native control flow of `server.cpp` and
//! `qwen4_forward.mm` at the level of whole prefill spans: one model lock,
//! native triples of 6,144 rows, the single-handoff `v5b`/`dual8` profiles,
//! the plain `off` profile, and the `local` profile covering `lunamica local`'s
//! multi-handoff rounds, progress and backlog loans, interactive guests,
//! 112-token parking, and tool turns. Durations come from fixed prefill and
//! decode rates. The lock goes to waiters in arrival order, or in a seeded
//! arbitrary order to look for starvation. It checks scheduling, not model
//! speed, and is never a substitute for a measured run.

use lunamica_policy::{
    luna_admit8_v1, luna_advance_us_v1, luna_backlog_us_v1, luna_burst_us_v1, luna_drain_v1,
    luna_early_us_v1, luna_extra_short_v1, luna_first_v1, luna_interactive_v1, luna_last_us_v1,
    luna_loan_us_v1, luna_park_v2, luna_recheck8_v1, luna_second_v1, luna_short3_v1, luna_short_v1,
    luna_spare_us_v1, luna_timed_text_v1, luna_tool_turn_v1,
};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

/// One native ANE triple (3 x 2048 rows).
pub const TRIPLE: i64 = 6144;
/// Below this many remaining rows the backend runs a pair, not a triple.
pub const PAIR: i64 = 4096;
/// A long request only yields when its uncached tail is at least this long.
pub const MIN_YIELD_TAIL: i64 = 4096;
/// A yield needs at least this many rows left after the checkpoint.
pub const MIN_REMAINING: i64 = 512;
/// `MM_NIGHT_FAST_ROWS` as set by the CLI.
pub const FAST_ROWS: i32 = 2304;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    V5b,
    Dual8,
    Off,
    Local,
}

impl Profile {
    pub const ALL: [Profile; 4] = [Profile::V5b, Profile::Dual8, Profile::Off, Profile::Local];

    pub fn parse(name: &str) -> Option<Profile> {
        match name {
            "v5b" => Some(Profile::V5b),
            "dual8" => Some(Profile::Dual8),
            "off" => Some(Profile::Off),
            "local" => Some(Profile::Local),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Profile::V5b => "v5b",
            Profile::Dual8 => "dual8",
            Profile::Off => "off",
            Profile::Local => "local",
        }
    }
    /// SHARED, YIELD and BOTH follow the same switch in the CLI.
    fn research(self) -> bool {
        self != Profile::Off
    }
    /// FAST and SECOND.
    fn fast(self) -> bool {
        self == Profile::Dual8
    }
    /// `lunamica local` non-baseline scheduling flags.
    fn is_local(self) -> bool {
        self == Profile::Local
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub id: String,
    pub prompt: i64,
    pub limit: i64,
    /// Named shared prefix and its length in tokens.
    pub prefix: Option<(String, i64)>,
    /// Explicit common-prefix position for a queued peer of sufficient length.
    pub branch: Option<i64>,
    /// Tool requests can neither host nor receive a short handoff.
    pub tools: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Arrive(Request),
    Cancel(String),
    Evict(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub at_ms: f64,
    pub kind: Kind,
}

/// Parse a trace. One event per line, `#` starts a comment.
///
/// ```text
/// 0     arrive L1 prompt=16000 limit=256 prefix=doc:15000 branch=15000
/// 1200  arrive S1 prompt=200 limit=32
/// 1300  arrive T1 prompt=200 limit=32 tools
/// 3000  cancel L1
/// 5000  evict doc
/// ```
pub fn parse_trace(text: &str) -> Result<Vec<Event>, String> {
    let mut events = Vec::new();
    let mut seen = HashSet::new();
    let mut last = f64::NEG_INFINITY;
    for (n, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let err = |why: &str| format!("line {}: {why}", n + 1);
        let mut words = line.split_whitespace();
        let at_ms: f64 = words
            .next()
            .and_then(|w| w.parse().ok())
            .filter(|t: &f64| t.is_finite() && *t >= 0.0)
            .ok_or_else(|| err("expected a non-negative time in ms"))?;
        if at_ms < last {
            return Err(err("times must not decrease"));
        }
        last = at_ms;
        let verb = words.next().ok_or_else(|| err("missing event kind"))?;
        let name = words.next().ok_or_else(|| err("missing id"))?;
        let valid_name = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        };
        if !valid_name(name) {
            return Err(err("ids use letters, digits, _ and - only"));
        }
        let kind = match verb {
            "arrive" => {
                if !seen.insert(name) {
                    return Err(err("duplicate request id"));
                }
                let mut req = Request {
                    id: name.to_string(),
                    prompt: 0,
                    limit: 0,
                    prefix: None,
                    branch: None,
                    tools: false,
                };
                let mut limit = None;
                let mut fields = HashSet::new();
                for word in words.by_ref() {
                    let field = word.split_once('=').map_or(word, |(k, _)| k);
                    if !fields.insert(field) {
                        return Err(err(&format!("duplicate field {field}")));
                    }
                    let int = |v: &str| v.parse::<i64>().map_err(|_| err("expected an integer"));
                    match word.split_once('=') {
                        None if word == "tools" => req.tools = true,
                        Some(("prompt", v)) => req.prompt = int(v)?,
                        Some(("limit", v)) => limit = Some(int(v)?),
                        Some(("branch", v)) => req.branch = Some(int(v)?),
                        Some(("prefix", v)) => {
                            let (p, len) =
                                v.split_once(':').ok_or_else(|| err("prefix=NAME:LENGTH"))?;
                            if !valid_name(p) {
                                return Err(err("invalid prefix name"));
                            }
                            req.prefix = Some((p.to_string(), int(len)?));
                        }
                        _ => return Err(err(&format!("unknown field {word}"))),
                    }
                }
                // server.cpp parses limits as i64, rejects negatives and caps at INT_MAX.
                req.limit = limit
                    .ok_or_else(|| err("missing limit"))?
                    .min(i32::MAX.into());
                if req.limit < 0 {
                    return Err(err("limit must not be negative"));
                }
                if !(1..=i64::from(i32::MAX)).contains(&req.prompt) {
                    return Err(err("prompt must fit a positive 32-bit count"));
                }
                if let Some((_, len)) = &req.prefix {
                    if !(1..=req.prompt).contains(len) {
                        return Err(err("prefix length must be within the prompt"));
                    }
                }
                if let Some(b) = req.branch {
                    if !(1..req.prompt).contains(&b) {
                        return Err(err("branch must be inside the prompt"));
                    }
                }
                Kind::Arrive(req)
            }
            "cancel" => {
                if !seen.contains(name) {
                    return Err(err("cancel before arrival"));
                }
                Kind::Cancel(name.to_string())
            }
            "evict" => Kind::Evict(name.to_string()),
            _ => return Err(err("expected arrive, cancel or evict")),
        };
        if verb != "arrive" && words.next().is_some() {
            return Err(err("unexpected extra fields"));
        }
        events.push(Event { at_ms, kind });
    }
    Ok(events)
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub prefill_tok_per_ms: f64,
    pub decode_ms_per_tok: f64,
    /// `None` hands the lock over in arrival order. A seed picks any waiter,
    /// which `std::timed_mutex` allows. Different seeds explore different
    /// orders. They say nothing about how likely an order is.
    pub lock_seed: Option<u64>,
}

impl Default for Config {
    /// Roughly the measured 16K cold read and a conservative decode rate.
    fn default() -> Self {
        Config {
            prefill_tok_per_ms: 2.965,
            decode_ms_per_tok: 1000.0 / 60.0,
            lock_seed: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub id: String,
    pub short: bool,
    /// Resumable interactive guest under the `local` profile.
    pub interactive: bool,
    pub arrive: f64,
    pub start: Option<f64>,
    pub first_token: Option<f64>,
    pub end: Option<f64>,
    pub cancelled: bool,
    /// Ran as the guest of another request's handoff.
    pub guest: bool,
    pub cached: i64,
    /// Prefill positions (relative to the uncached start) where a checkpoint was checked.
    pub checkpoints: Vec<i64>,
    /// Cumulative time this request held the lock idle while guests ran.
    pub yielded_ms: f64,
    /// Time spent waiting to regain the lock after parking, or until cancelled while parked.
    pub parked_ms: Option<f64>,
    pub guests: Vec<String>,
}

impl Outcome {
    pub fn latency(&self) -> Option<f64> {
        self.end.map(|e| e - self.arrive)
    }
    pub fn ttft(&self) -> Option<f64> {
        self.first_token.map(|t| t - self.arrive)
    }
    /// Time spent queued, up to the first turn or a cancellation in the queue.
    pub fn wait(&self) -> Option<f64> {
        self.start.or(self.end).map(|t| t - self.arrive)
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub profile: Profile,
    pub lock_seed: Option<u64>,
    pub outcomes: Vec<Outcome>,
}

impl Report {
    pub fn get(&self, id: &str) -> &Outcome {
        self.outcomes
            .iter()
            .find(|o| o.id == id)
            .unwrap_or_else(|| panic!("no request {id}"))
    }
    fn finished(&self) -> impl Iterator<Item = &Outcome> {
        self.outcomes
            .iter()
            .filter(|o| !o.cancelled && o.end.is_some())
    }
    /// Slowest completed request, by arrival to last token.
    pub fn slowest(&self) -> Option<&Outcome> {
        self.finished()
            .max_by(|a, b| a.latency().unwrap().total_cmp(&b.latency().unwrap()))
    }
    /// Request that was queued longest before its first turn.
    pub fn longest_wait(&self) -> Option<&Outcome> {
        self.outcomes
            .iter()
            .filter(|o| o.wait().is_some())
            .max_by(|a, b| a.wait().unwrap().total_cmp(&b.wait().unwrap()))
    }
    /// Parked guest that waited longest to regain the lock after parking.
    pub fn longest_parked_wait(&self) -> Option<&Outcome> {
        self.outcomes
            .iter()
            .filter(|o| o.parked_ms.is_some())
            .max_by(|a, b| a.parked_ms.unwrap().total_cmp(&b.parked_ms.unwrap()))
    }
    /// Longest cumulative pause a request spent handing the lock to guests.
    pub fn most_yielded(&self) -> Option<&Outcome> {
        self.outcomes
            .iter()
            .filter(|o| o.yielded_ms > 0.0)
            .max_by(|a, b| a.yielded_ms.total_cmp(&b.yielded_ms))
    }
    /// Median time to first token of completed short requests.
    pub fn short_ttft_median(&self) -> Option<f64> {
        let mut v: Vec<f64> = self
            .finished()
            .filter(|o| o.short)
            .filter_map(Outcome::ttft)
            .collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        let m = v.len() / 2;
        Some(if v.len() % 2 == 1 {
            v[m]
        } else {
            v[m - 1] + (v[m] - v[m - 1]) / 2.0
        })
    }

    pub fn to_text(&self) -> String {
        let f = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.1}"));
        let mut s = format!("profile {}", self.profile.name());
        if let Some(seed) = self.lock_seed {
            let _ = write!(s, "  lock order: seed {seed}");
        }
        s.push('\n');
        let _ = writeln!(
            s,
            "{:<10} {:<5} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7}  checkpoints / note",
            "id", "kind", "arrive", "start", "ttft", "latency", "yielded", "cached"
        );
        for o in &self.outcomes {
            let mut note = o
                .checkpoints
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            if !o.guests.is_empty() {
                let _ = write!(note, " guest:{}", o.guests.join(","));
            }
            if o.guest {
                note.push_str(" ran-as-guest");
            }
            if let Some(p) = o.parked_ms {
                let _ = write!(note, " parked:{p:.1}ms");
            }
            if o.cancelled {
                note.push_str(" cancelled");
            }
            let _ = writeln!(
                s,
                "{:<10} {:<5} {:>9.1} {:>9} {:>9} {:>9} {:>9.1} {:>7}  {}",
                o.id,
                if o.short {
                    "short"
                } else if o.interactive {
                    "inter"
                } else {
                    "long"
                },
                o.arrive,
                f(o.start),
                f(o.ttft()),
                f(o.latency()),
                o.yielded_ms,
                o.cached,
                note.trim()
            );
        }
        if let Some(o) = self.slowest() {
            let _ = writeln!(s, "slowest {} {:.1} ms", o.id, o.latency().unwrap());
        }
        if let Some(o) = self.longest_wait() {
            let _ = writeln!(s, "longest wait {} {:.1} ms", o.id, o.wait().unwrap());
        }
        if let Some(o) = self.longest_parked_wait() {
            let _ = writeln!(
                s,
                "longest parked wait {} {:.1} ms",
                o.id,
                o.parked_ms.unwrap()
            );
        }
        if let Some(o) = self.most_yielded() {
            let _ = writeln!(s, "most yielded {} {:.1} ms", o.id, o.yielded_ms);
        }
        if let Some(m) = self.short_ttft_median() {
            let _ = writeln!(s, "short ttft median {m:.1} ms");
        }
        s
    }

    pub fn to_json(&self) -> String {
        let f = |v: Option<f64>| v.map_or("null".to_string(), |x| format!("{x:.3}"));
        let rows: Vec<String> = self
            .outcomes
            .iter()
            .map(|o| {
                format!(
                    "{{\"id\":\"{}\",\"short\":{},\"interactive\":{},\"arrive\":{:.3},\
                     \"start\":{},\"ttft\":{},\"latency\":{},\"yielded_ms\":{:.3},\
                     \"parked_ms\":{},\"cached\":{},\"checkpoints\":[{}],\"guests\":[{}],\
                     \"guest\":{},\"cancelled\":{}}}",
                    o.id,
                    o.short,
                    o.interactive,
                    o.arrive,
                    f(o.start),
                    f(o.ttft()),
                    f(o.latency()),
                    o.yielded_ms,
                    f(o.parked_ms),
                    o.cached,
                    o.checkpoints
                        .iter()
                        .map(i64::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                    o.guests
                        .iter()
                        .map(|g| format!("\"{g}\""))
                        .collect::<Vec<_>>()
                        .join(","),
                    o.guest,
                    o.cancelled
                )
            })
            .collect();
        format!(
            "{{\"profile\":\"{}\",\"lock_seed\":{},\"slowest\":{},\"longest_wait\":{},\
             \"longest_parked_wait\":{},\"longest_parked_wait_ms\":{},\"most_yielded\":{},\
             \"most_yielded_ms\":{},\"short_ttft_median\":{},\"requests\":[{}]}}",
            self.profile.name(),
            self.lock_seed
                .map_or("null".into(), |seed| seed.to_string()),
            self.slowest()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            self.longest_wait()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            self.longest_parked_wait()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            f(self.longest_parked_wait().and_then(|o| o.parked_ms)),
            self.most_yielded()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            f(self.most_yielded().map(|o| o.yielded_ms)),
            f(self.short_ttft_median()),
            rows.join(",")
        )
    }
}

fn to_us(ms: f64) -> i64 {
    if ms <= 0.0 {
        0
    } else {
        let us = (ms * 1000.0).round();
        if us >= i64::MAX as f64 {
            i64::MAX
        } else {
            us as i64
        }
    }
}

/// Mirror `ticket_matches` in `src/server/short_handoff.hpp`.
fn ticket_matches(
    interactive: bool,
    serial: u64,
    metered: bool,
    through: u64,
    interactive_through: u64,
) -> bool {
    if through != 0 {
        return metered && !interactive && serial != 0 && serial <= through;
    }
    if interactive_through != 0 {
        return metered && interactive && serial != 0 && serial <= interactive_through;
    }
    interactive == metered
}

fn spare_ready(remaining: i32, waiting: i32, priority: i32) -> bool {
    remaining > 0 && waiting == remaining && priority == 0
}

fn drain_ready(remaining: i32, waiting: i32, priority: i32) -> bool {
    (1..=2).contains(&remaining) && waiting == remaining && priority == 0
}

/// Mirror `ProgressWindow` in `src/server/short_handoff.hpp`.
#[derive(Clone, Copy, Debug, Default)]
struct ProgressWindow {
    base: i32,
    end: i32,
    initial: i32,
    backlog: i32,
    priority_initial: i32,
    through: u64,
    interactive_through: u64,
    last_loan: bool,
    advance_mode: u8,
}

impl ProgressWindow {
    fn advance(&self, pos: i32, used: i32, elapsed_us: i64, mixed: bool) -> i64 {
        if self.advance_mode == 0
            || !mixed
            || self.initial != 0
            || self.backlog != 0
            || self.base < 0
            || pos < self.base
            || pos > self.end
        {
            return 0;
        }
        luna_advance_us_v1(
            pos - self.base,
            self.end - self.base,
            used,
            elapsed_us,
            self.advance_mode,
        )
    }

    fn timed_text(&self, left: i32, waiting: i32, priority: i32, safe: i32) -> bool {
        self.through != 0
            && luna_timed_text_v1(
                self.backlog,
                self.priority_initial,
                left,
                waiting,
                priority,
                safe,
            ) == 1
    }

    fn ordinary(&self, pos: i32, used: i32, elapsed_us: i64, mixed: bool) -> i64 {
        if self.base < 0 || pos < self.base || pos > self.end {
            return 0;
        }
        luna_burst_us_v1(
            pos - self.base,
            used,
            elapsed_us,
            u8::from(mixed),
            self.initial,
        )
    }

    fn grant(&self, pos: i32, used: i32, elapsed_us: i64, mixed: bool) -> i64 {
        let normal = self.ordinary(pos, used, elapsed_us, mixed);
        if normal != 0
            || !mixed
            || self.backlog <= 8
            || self.initial != 0
            || self.base < 0
            || pos < self.base
            || pos > self.end
        {
            return normal;
        }
        if self.interactive_through != 0 && used < 8 {
            return luna_early_us_v1(pos - self.base, used, elapsed_us, self.backlog);
        }
        if self.last_loan
            && self.interactive_through != 0
            && (8..16).contains(&used)
            && self.backlog == used + 1
        {
            return luna_last_us_v1(pos - self.base, used, elapsed_us, self.backlog);
        }
        luna_backlog_us_v1(pos - self.base, used, elapsed_us, self.backlog)
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep_due(
        &self,
        prev: i32,
        pos: i32,
        used: i32,
        elapsed_us: i64,
        mixed: bool,
        waiting: i32,
        priority: i32,
    ) -> bool {
        (priority > 0 || waiting > 8)
            && i64::from(pos) - i64::from(prev) >= 2048
            && self.advance(pos, used, elapsed_us, mixed) != 0
            && self.ordinary(pos, used, elapsed_us, mixed) == 0
    }

    fn retry(
        &self,
        checkpoint: i32,
        resume: i32,
        saved_mixed: bool,
        offered: bool,
        used: i32,
    ) -> bool {
        let missed_advance = self.advance_mode != 0
            && self.initial == 0
            && self.backlog == 0
            && (8..10).contains(&used);
        (missed_advance
            || (self.backlog > 8 && (used >= 8 || (self.interactive_through != 0 && used > 0))))
            && saved_mixed
            && !offered
            && checkpoint == resume
    }

    #[allow(clippy::too_many_arguments)]
    fn recheck(
        &self,
        round: i32,
        used: i32,
        elapsed_us: i64,
        mixed: bool,
        prev: i32,
        pos: i32,
        waiting: i32,
        priority: i32,
        safe: i32,
    ) -> bool {
        round > 0
            && used >= round
            && prev > self.base
            && waiting > 0
            && i64::from(pos) - i64::from(prev) >= 2048
            && i64::from(self.end) - i64::from(pos) >= 512
            && (self.ordinary(pos, used, elapsed_us, mixed) > 0
                || (waiting <= 8
                    && priority == 0
                    && self.advance(pos, used, elapsed_us, mixed) > 0)
                || (self.backlog > used
                    && (spare_ready(self.backlog - used, waiting, priority)
                        || self.timed_text(self.backlog - used, waiting, priority, safe))
                    && self.grant(pos, used, elapsed_us, mixed) > 0))
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Ticket {
    pending: bool,
    interactive: bool,
    timed: bool,
    serial: u64,
}

#[derive(Clone, Copy, Debug)]
struct Parked {
    parked_at: f64,
    remaining_decode: i64,
}

#[derive(Clone, Copy, Debug)]
struct Turn {
    guest: bool,
    interactive: bool,
    loan_us: i64,
    started: f64,
}

impl Turn {
    fn ordinary() -> Self {
        Self {
            guest: false,
            interactive: false,
            loan_us: 0,
            started: 0.0,
        }
    }
    fn guest(interactive: bool, loan_us: i64, started: f64) -> Self {
        Self {
            guest: true,
            interactive,
            loan_us,
            started,
        }
    }
}

struct LocalYieldState {
    window: ProgressWindow,
    progress: bool,
    spare: bool,
    waiting_now: i32,
    yield_round: i32,
    attempts: i32,
    pause_us: i64,
    mixed_batch: bool,
    round_cutoff: u64,
    last_sweep: i32,
}

impl LocalYieldState {
    fn allowance(&self, pos: i32, total_us: i64) -> i64 {
        if self.progress {
            self.window
                .grant(pos, self.attempts, total_us, self.mixed_batch)
        } else if self.mixed_batch {
            luna_loan_us_v1(self.attempts, total_us)
        } else if luna_admit8_v1(self.attempts, total_us) == 1 {
            2_000_000
        } else {
            0
        }
    }
}

struct Sim<'a> {
    cfg: Config,
    profile: Profile,
    events: &'a [Event],
    next: usize,
    now: f64,
    reqs: Vec<Request>,
    out: Vec<Outcome>,
    index: HashMap<String, usize>,
    cancel_flag: Vec<bool>,
    queue: VecDeque<usize>,
    cache: HashMap<String, BTreeSet<i64>>,
    /// Size and time of the last saved shared branch (dual8 "recent").
    batch: Option<(i32, f64)>,
    /// Generator state when the lock may go to any waiter.
    order: Option<u64>,
    tool_role: Vec<u8>,
    tickets: Vec<Ticket>,
    parked: Vec<Option<Parked>>,
    next_serial: u64,
    /// `ProgressWindow::advance_mode`; 0 under `local` (`OLDEST_GUEST`/`ADVANCE_TURNS` off).
    advance_mode: u8,
}

/// Replay a parsed trace with known-good rates. Use [try_simulate] for CLI inputs.
pub fn simulate(events: &[Event], profile: Profile, cfg: Config) -> Report {
    try_simulate(events, profile, cfg).expect("invalid simulation clock")
}

/// Replay `seeds` lock orders, numbered from zero, and return the one in which
/// some request is queued longest. The lowest such seed wins a tie.
pub fn worst_order(
    events: &[Event],
    profile: Profile,
    cfg: Config,
    seeds: u64,
) -> Result<Report, String> {
    let wait = |r: &Report| r.longest_wait().and_then(Outcome::wait).unwrap_or(0.0);
    let mut worst: Option<Report> = None;
    for seed in 0..seeds {
        let lock_seed = Some(seed);
        let r = try_simulate(events, profile, Config { lock_seed, ..cfg })?;
        if worst.as_ref().map_or(true, |w| wait(&r) > wait(w)) {
            worst = Some(r);
        }
    }
    worst.ok_or("at least one seed is needed".into())
}

/// Replay a parsed trace and reject rates or timestamps that would corrupt the clock.
pub fn try_simulate(events: &[Event], profile: Profile, cfg: Config) -> Result<Report, String> {
    run_sim(events, profile, cfg, 0)
}

fn run_sim(
    events: &[Event],
    profile: Profile,
    cfg: Config,
    advance_mode: u8,
) -> Result<Report, String> {
    if [cfg.prefill_tok_per_ms, cfg.decode_ms_per_tok]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err("rates must give positive finite durations".into());
    }
    let mut sim = Sim {
        cfg,
        profile,
        events,
        next: 0,
        now: 0.0,
        reqs: Vec::new(),
        out: Vec::new(),
        index: HashMap::new(),
        cancel_flag: Vec::new(),
        queue: VecDeque::new(),
        cache: HashMap::new(),
        batch: None,
        order: cfg.lock_seed,
        tool_role: Vec::new(),
        tickets: Vec::new(),
        parked: Vec::new(),
        next_serial: 0,
        advance_mode,
    };
    sim.run()?;
    Ok(Report {
        profile,
        lock_seed: cfg.lock_seed,
        outcomes: sim.out,
    })
}

impl Sim<'_> {
    fn absorb(&mut self) {
        while let Some(ev) = self.events.get(self.next) {
            if ev.at_ms > self.now {
                break;
            }
            self.next += 1;
            match &ev.kind {
                Kind::Arrive(r) => {
                    let i = self.reqs.len();
                    self.index.insert(r.id.clone(), i);
                    self.reqs.push(r.clone());
                    self.cancel_flag.push(false);
                    let tool_role = if self.profile.is_local() && r.tools {
                        luna_tool_turn_v1(1, 0, r.prompt as u64, r.limit)
                    } else {
                        0
                    };
                    let priority = luna_short_v1(
                        u8::from(self.profile.research() && !r.tools),
                        r.prompt as u64,
                        r.limit,
                    ) == 1;
                    let resumable = self.profile.is_local()
                        && !priority
                        && (tool_role == 2
                            || (!r.tools && luna_interactive_v1(1, r.prompt as u64, r.limit) == 1));
                    let pending = priority || resumable;
                    let serial = if self.profile.is_local() && pending {
                        self.next_serial += 1;
                        self.next_serial
                    } else {
                        0
                    };
                    self.tool_role.push(tool_role);
                    self.tickets.push(Ticket {
                        pending,
                        interactive: resumable,
                        timed: self.profile.is_local() && priority,
                        serial,
                    });
                    self.parked.push(None);
                    self.out.push(Outcome {
                        id: r.id.clone(),
                        short: priority,
                        interactive: resumable,
                        arrive: ev.at_ms,
                        start: None,
                        first_token: None,
                        end: None,
                        cancelled: false,
                        guest: false,
                        cached: 0,
                        checkpoints: Vec::new(),
                        yielded_ms: 0.0,
                        parked_ms: None,
                        guests: Vec::new(),
                    });
                    self.queue.push_back(i);
                }
                Kind::Cancel(id) => {
                    let i = self.index[id];
                    if self.out[i].end.is_some() {
                        continue;
                    }
                    self.cancel_flag[i] = true;
                    if let Some(p) = self.queue.iter().position(|&q| q == i) {
                        self.queue.remove(p);
                        self.tickets[i].pending = false;
                        if let Some(parked) = self.parked[i].take() {
                            self.out[i].parked_ms = Some(ev.at_ms - parked.parked_at);
                        }
                        self.out[i].cancelled = true;
                        self.out[i].end = Some(ev.at_ms);
                    }
                }
                Kind::Evict(name) => {
                    self.cache.remove(name);
                }
            }
        }
    }

    fn advance(&mut self, ms: f64) -> Result<(), String> {
        let next = self.now + ms;
        if !next.is_finite() || (ms > 0.0 && next <= self.now) {
            return Err("simulation time exceeds the clock's range or resolution".into());
        }
        self.now = next;
        self.absorb();
        Ok(())
    }

    fn short_waiting(&self) -> i32 {
        self.queue
            .iter()
            .filter(|&&q| self.tickets[q].pending)
            .count() as i32
    }

    fn priority_waiting(&self) -> i32 {
        self.queue
            .iter()
            .filter(|&&q| self.tickets[q].pending && !self.tickets[q].interactive)
            .count() as i32
    }

    fn timed_waiting(&self) -> i32 {
        self.queue
            .iter()
            .filter(|&&q| {
                self.tickets[q].pending && !self.tickets[q].interactive && self.tickets[q].timed
            })
            .count() as i32
    }

    /// Mirror `TimedOrder::oldest_interactive` in `src/server/timed_order.hpp`.
    fn oldest_interactive(&self, cutoff: u64) -> u64 {
        let n = self.short_waiting();
        let min_n = if cutoff != 0 { 1 } else { 2 };
        if !(min_n..=8).contains(&n) || self.priority_waiting() != 0 {
            return 0;
        }
        let mut oldest = u64::MAX;
        for &q in &self.queue {
            let t = self.tickets[q];
            if !t.pending {
                continue;
            }
            if !t.interactive || t.serial == 0 {
                return 0;
            }
            oldest = oldest.min(t.serial);
        }
        if oldest == u64::MAX || (cutoff != 0 && oldest > cutoff) {
            0
        } else {
            oldest
        }
    }

    /// Choose who gets the lock among `n` waiters listed in arrival order.
    fn pick(&mut self, n: usize) -> usize {
        let Some(state) = &mut self.order else {
            return 0;
        };
        // SplitMix64. The modulo bias is irrelevant for so few waiters.
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }

    // An invitation admits any waiting short request, so the guest is the
    // first of them to get the lock.
    fn next_guest(&mut self) -> Option<usize> {
        let shorts: Vec<usize> = (0..self.queue.len())
            .filter(|&p| self.out[self.queue[p]].short)
            .collect();
        if shorts.is_empty() {
            return None;
        }
        let k = self.pick(shorts.len());
        Some(shorts[k])
    }

    fn next_matching_guest(
        &mut self,
        metered: bool,
        timed_through: u64,
        interactive_through: u64,
    ) -> Option<usize> {
        let matching: Vec<usize> = (0..self.queue.len())
            .filter(|&p| {
                let t = self.tickets[self.queue[p]];
                t.pending
                    && ticket_matches(
                        t.interactive,
                        t.serial,
                        metered,
                        timed_through,
                        interactive_through,
                    )
            })
            .collect();
        if matching.is_empty() {
            return None;
        }
        let k = self.pick(matching.len());
        Some(matching[k])
    }

    fn run(&mut self) -> Result<(), String> {
        loop {
            self.absorb();
            if !self.queue.is_empty() {
                let next = self.pick(self.queue.len());
                let i = self.queue.remove(next).unwrap();
                if self.parked[i].is_some() {
                    self.resume_parked(i)?;
                } else {
                    self.tickets[i].pending = false;
                    self.serve(i, Turn::ordinary())?;
                }
            } else if let Some(ev) = self.events.get(self.next) {
                self.now = self.now.max(ev.at_ms);
            } else {
                return Ok(());
            }
        }
    }

    fn stop(&mut self, i: usize) {
        self.out[i].cancelled = true;
        self.out[i].end = Some(self.now);
    }

    // A recurrent snapshot is reusable at its saved position only. Never
    // truncate a longer state to manufacture an unsaved, shorter hit.
    fn save(&mut self, i: usize, pos: i64) {
        if self.profile.research() {
            if let Some((name, len)) = &self.reqs[i].prefix {
                if pos <= *len {
                    self.cache.entry(name.clone()).or_default().insert(pos);
                }
            }
        }
    }

    // Mirror night_shared_cut using named tokens or an explicit branch hint.
    // The latter supplies the match length, not a fictitious queued request.
    fn shared_cut(&self, i: usize, start: i64) -> Option<i64> {
        let r = &self.reqs[i];
        if r.prompt - start < 512 || (r.branch.is_none() && r.prefix.is_none()) {
            return None;
        }
        let mut cuts = Vec::new();
        for &q in &self.queue {
            let peer = &self.reqs[q];
            if peer.prompt < 512 {
                continue;
            }
            let end = r.prompt.min(peer.prompt) - 1;
            let cut = if let Some(branch) = r.branch {
                if branch > end {
                    continue;
                }
                branch
            } else if let (Some((name, len)), Some((other, n))) = (&r.prefix, &peer.prefix) {
                if name != other {
                    continue;
                }
                end.min(*len).min(*n)
            } else {
                continue;
            };
            if cut - start >= 256 {
                cuts.push(cut);
            }
        }
        cuts.sort_unstable();
        let mut best = None;
        let mut work = 0;
        for (idx, &cut) in cuts.iter().enumerate() {
            let score = (cut - start) as u128 * (cuts.len() - idx) as u128;
            if score > work {
                work = score;
                best = Some(cut);
            }
        }
        best
    }

    // An ordinary forward has no policy callbacks but still checks for
    // cancellation between triples and when the server regains control.
    fn forward(&mut self, i: usize, mut pos: i64, end: i64) -> Result<bool, String> {
        while pos < end {
            let rows = TRIPLE.min(end - pos);
            self.advance(rows as f64 / self.cfg.prefill_tok_per_ms)?;
            pos += rows;
            if self.cancel_flag[i] {
                if pos >= 32 {
                    self.save(i, pos);
                }
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn finish_branch(&mut self, i: usize, pos: i64, cut: i64, end: i64) -> Result<bool, String> {
        if !self.forward(i, pos, cut)? {
            return Ok(false);
        }
        self.save(i, cut);
        self.forward(i, cut, end)
    }

    fn one_handoff_local(
        &mut self,
        i: usize,
        state: &mut LocalYieldState,
        checkpoint: i32,
        before_ms: f64,
        drain_left: i32,
        opened: &mut bool,
    ) -> Result<bool, String> {
        if self.short_waiting() == 0 {
            return Ok(false);
        }
        let elapsed_us = to_us(self.now - before_ms);
        let total_us = state.pause_us + elapsed_us;
        if self.short_waiting() > self.priority_waiting() {
            state.mixed_batch = true;
        }
        let mut loan_us = state.allowance(checkpoint, total_us);
        let mut advance_cutoff = 0;
        if loan_us == 0 && state.round_cutoff != 0 {
            loan_us = state
                .window
                .advance(checkpoint, state.attempts, total_us, state.mixed_batch);
            if loan_us != 0 {
                advance_cutoff = state.round_cutoff;
            }
        }
        let mut spare_left = 0;
        if loan_us != 0
            && state.window.backlog != 0
            && state
                .window
                .ordinary(checkpoint, state.attempts, total_us, state.mixed_batch)
                == 0
        {
            spare_left = state.window.backlog - state.attempts;
        }
        if loan_us == 0
            && state.spare
            && state.mixed_batch
            && state.yield_round == 2
            && drain_left == 0
        {
            loan_us = luna_spare_us_v1(
                state.waiting_now,
                checkpoint - state.window.base,
                state.attempts,
                total_us,
            );
            if loan_us != 0 {
                spare_left = state.waiting_now - state.attempts;
            }
        }
        if loan_us == 0 {
            return Ok(false);
        }
        state.attempts += 1;

        let mut timed_through = 0;
        let mut interactive_through = 0;
        let metered = if advance_cutoff != 0 {
            if state.window.advance_mode == 0 || drain_left != 0 || spare_left != 0 {
                state.attempts -= 1;
                return Ok(false);
            }
            interactive_through = self.oldest_interactive(advance_cutoff);
            if interactive_through == 0 {
                state.attempts -= 1;
                return Ok(false);
            }
            true
        } else if spare_left != 0 {
            let ready = self.short_waiting();
            let priority = self.priority_waiting();
            if !spare_ready(spare_left, ready, priority) {
                if !state
                    .window
                    .timed_text(spare_left, ready, priority, self.timed_waiting())
                {
                    if state.window.backlog != 0 {
                        state.attempts -= 1;
                    }
                    return Ok(false);
                }
                timed_through = state.window.through;
            }
            interactive_through = state.window.interactive_through;
            true
        } else if drain_left != 0 {
            if !drain_ready(drain_left, self.short_waiting(), self.priority_waiting()) {
                return Ok(false);
            }
            true
        } else {
            let interactive = self.priority_waiting() == 0;
            if interactive
                && state.window.advance_mode != 0
                && state.window.backlog == 0
                && state.window.initial == 0
            {
                interactive_through = self.oldest_interactive(0);
            }
            interactive
        };

        *opened = true;
        let Some(idx) = self.next_matching_guest(metered, timed_through, interactive_through)
        else {
            return Ok(false);
        };
        let g = self.queue.remove(idx).unwrap();
        self.tickets[g].pending = false;
        // Saving and lock wake-up take 0 ms here, so priced_at equals start.
        self.serve(g, Turn::guest(metered, loan_us, self.now))?;
        let guest_id = self.reqs[g].id.clone();
        self.out[i].guests.push(guest_id);
        Ok(true)
    }

    fn bounded_handoffs_local(
        &mut self,
        i: usize,
        state: &mut LocalYieldState,
        checkpoint: i32,
        before_ms: f64,
        opened: &mut bool,
    ) -> Result<(bool, bool), String> {
        let waiting = self.short_waiting();
        let round_start = self.now;
        let prior = state.attempts;
        let finish_mixed = !state.progress && state.yield_round == 2;
        let budget = luna_short3_v1(waiting);
        let mut served = 0;
        let mut aborted = false;
        while served < budget {
            if self.cancel_flag[i] {
                aborted = true;
                break;
            }
            if !self.one_handoff_local(i, state, checkpoint, before_ms, 0, opened)? {
                break;
            }
            served += 1;
        }
        if served >= 3 && !aborted {
            while served < waiting && served < 7 {
                let elapsed_ms = to_us(self.now - round_start) / 1000;
                let mut drain_left = 0;
                if luna_extra_short_v1(waiting, served, elapsed_ms) != 1 {
                    let can_drain = finish_mixed
                        && state.mixed_batch
                        && luna_drain_v1(1, state.yield_round, prior, waiting, served, elapsed_ms)
                            == 1;
                    if !can_drain
                        || !drain_ready(
                            waiting - served,
                            self.short_waiting(),
                            self.priority_waiting(),
                        )
                    {
                        break;
                    }
                    drain_left = waiting - served;
                }
                if self.cancel_flag[i] {
                    aborted = true;
                    break;
                }
                if !self.one_handoff_local(i, state, checkpoint, before_ms, drain_left, opened)? {
                    break;
                }
                served += 1;
            }
        }
        Ok((served > 0, aborted))
    }

    // Mirror the `lunamica local` non-baseline yield loop in `server.cpp`.
    fn tail_local(&mut self, i: usize, base: i64, late: bool) -> Result<bool, String> {
        let prompt = self.reqs[i].prompt;
        let end = prompt - 1;
        let can_yield = (!self.reqs[i].tools || self.tool_role[i] == 1)
            && !self.out[i].guest
            && prompt - base >= MIN_YIELD_TAIL;
        if !late && !can_yield {
            return self.forward(i, base, end);
        }

        let mut pos = base;
        let mut branch = None;
        let mut yield_now = false;
        while pos < end {
            let next = (pos + TRIPLE).min(end);
            if !self.forward(i, pos, next)? {
                return Ok(false);
            }
            pos = next;
            if pos == end {
                return Ok(true);
            }
            self.out[i].checkpoints.push(pos - base);
            if late && end - pos <= TRIPLE {
                branch = self.shared_cut(i, pos).filter(|&b| b < end);
            }
            yield_now = (branch.is_none() || late)
                && can_yield
                && pos > base
                && end - pos >= MIN_REMAINING
                && self.short_waiting() > 0;
            if branch.is_some() || yield_now {
                break;
            }
        }
        if !yield_now {
            if let Some(cut) = branch {
                return self.finish_branch(i, pos, cut, end);
            }
            return Ok(true);
        }

        let waiting_now = self.short_waiting();
        let first_priority = if waiting_now > 8 {
            self.priority_waiting()
        } else {
            0
        };
        let last_serial = self.next_serial;
        let safe_timed = last_serial != 0
            && first_priority > 8
            && first_priority < waiting_now
            && self.timed_waiting() == first_priority;
        let queue_through = if safe_timed { last_serial } else { 0 };
        let initial = if waiting_now > 8 && first_priority == waiting_now {
            waiting_now
        } else {
            0
        };
        let progress = prompt - base > 65536 + 512 || initial > 8;
        let backlog = if progress && initial == 0 && waiting_now > 8 {
            waiting_now
        } else {
            0
        };
        let window_advance =
            if progress && backlog == 0 && initial == 0 && (1..=8).contains(&waiting_now) {
                self.advance_mode
            } else {
                0
            };
        let mut state = LocalYieldState {
            window: ProgressWindow {
                base: base as i32,
                end: end as i32,
                initial,
                backlog,
                priority_initial: first_priority,
                through: if backlog != 0 { queue_through } else { 0 },
                interactive_through: if backlog != 0 { last_serial } else { 0 },
                last_loan: true,
                advance_mode: window_advance,
            },
            progress,
            spare: !progress && waiting_now > 8,
            waiting_now,
            yield_round: 0,
            attempts: 0,
            pause_us: 0,
            mixed_batch: false,
            round_cutoff: 0,
            last_sweep: base as i32,
        };

        while yield_now && !self.cancel_flag[i] {
            yield_now = false;
            state.yield_round += 1;
            let checkpoint = pos as i32;
            self.save(i, pos);
            let before_ms = self.now;
            let mut opened = false;
            let (handed, aborted) =
                self.bounded_handoffs_local(i, &mut state, checkpoint, before_ms, &mut opened)?;
            let round_pause_ms = self.now - before_ms;
            self.out[i].yielded_ms += round_pause_ms;
            state.pause_us += to_us(round_pause_ms);
            if aborted || self.cancel_flag[i] {
                return Ok(false);
            }
            if late && branch.is_none() {
                branch = self.shared_cut(i, pos).filter(|&b| b < end);
            }
            if let Some(cut) = branch {
                return self.finish_branch(i, pos, cut, end);
            }
            let skipped = state.window.retry(
                checkpoint,
                checkpoint,
                state.mixed_batch,
                opened,
                state.attempts,
            );
            if skipped {
                state.yield_round -= 1;
                state.window.advance_mode = 0;
            }
            let again = (handed || skipped)
                && if state.progress {
                    state.window.recheck(
                        state.yield_round,
                        state.attempts,
                        state.pause_us,
                        state.mixed_batch,
                        checkpoint,
                        end as i32 - 512,
                        (state.window.backlog - state.attempts).max(1),
                        0,
                        0,
                    )
                } else {
                    state.yield_round < 8 && state.allowance(checkpoint, state.pause_us) > 0
                };
            if !again {
                return self.forward(i, pos, end);
            }
            while pos < end {
                let next = (pos + TRIPLE).min(end);
                if !self.forward(i, pos, next)? {
                    return Ok(false);
                }
                pos = next;
                if pos == end {
                    return Ok(true);
                }
                self.out[i].checkpoints.push(pos - base);
                let queued = self.short_waiting();
                let pos_i32 = pos as i32;
                if state.window.advance_mode != 0 && queued > 0 {
                    let priority = self.priority_waiting();
                    if state.window.sweep_due(
                        checkpoint.max(state.last_sweep),
                        pos_i32,
                        state.attempts,
                        state.pause_us,
                        state.mixed_batch,
                        queued,
                        priority,
                    ) {
                        state.last_sweep = pos_i32;
                    }
                    let last = self.next_serial;
                    if state.window.recheck(
                        state.yield_round,
                        state.attempts,
                        state.pause_us,
                        state.mixed_batch,
                        checkpoint,
                        pos_i32,
                        queued,
                        priority,
                        0,
                    ) {
                        state.round_cutoff = last;
                        yield_now = true;
                        break;
                    }
                } else if state.progress {
                    let priority = if state.window.backlog != 0 {
                        self.priority_waiting()
                    } else {
                        0
                    };
                    let safe = if state.window.through != 0 {
                        self.timed_waiting()
                    } else {
                        0
                    };
                    if state.window.recheck(
                        state.yield_round,
                        state.attempts,
                        state.pause_us,
                        state.mixed_batch,
                        checkpoint,
                        pos_i32,
                        queued,
                        priority,
                        safe,
                    ) {
                        yield_now = true;
                        break;
                    }
                } else if luna_recheck8_v1(
                    state.yield_round,
                    checkpoint,
                    pos_i32,
                    end as i32,
                    queued,
                ) == 1
                {
                    yield_now = true;
                    break;
                }
            }
        }
        Ok(!self.cancel_flag[i])
    }

    // The tail excludes the final prompt row. A branch or a handoff ends the
    // policy callback. Subsequent forwards are cancellation-only.
    fn tail(&mut self, i: usize, base: i64, late: bool) -> Result<bool, String> {
        if self.profile.is_local() {
            return self.tail_local(i, base, late);
        }
        let prompt = self.reqs[i].prompt;
        let end = prompt - 1;
        let n = end - base;
        let can_yield = self.profile.research()
            && !self.reqs[i].tools
            && !self.out[i].guest
            && prompt - base >= MIN_YIELD_TAIL;
        if !late && !can_yield {
            return self.forward(i, base, end);
        }
        let fast = self.profile.fast() && can_yield && late;
        let first = if fast {
            let (prior, age) = self
                .batch
                .map_or((0, 0), |(size, at)| (size, (self.now - at) as i64));
            // urgent_requests includes every waiter. night_short_waiting is
            // consulted only for the actual invitation.
            i64::from(luna_first_v1(
                u8::from(!self.queue.is_empty()),
                prior,
                prompt as i32,
                age,
                FAST_ROWS,
            ))
        } else {
            0
        };

        let mut pos = base;
        let mut parked = None;
        let mut span = if first > 0 { first } else { TRIPLE };
        while pos < end {
            let next = (pos + span).min(end);
            if !self.forward(i, pos, next)? {
                return Ok(false);
            }
            pos = next;
            if pos == end {
                break;
            }
            let done = pos - base;
            self.out[i].checkpoints.push(done);
            let first_fast = done == first;
            let window = if first_fast && n <= 9216 {
                9216
            } else {
                TRIPLE
            };
            let mut branch = parked.take();
            if branch.is_none() && late && end - pos <= window {
                branch = self.shared_cut(i, pos).filter(|&b| b < end);
            }
            let guest = if can_yield && end - pos >= MIN_REMAINING {
                self.next_guest()
            } else {
                None
            };
            span = TRIPLE;
            if first_fast && guest.is_none() {
                if let Some(b) = branch {
                    let second = luna_second_v1(first as i32, n as i32, (b - base) as i32);
                    if second > 0 {
                        span = i64::from(second);
                        parked = Some(b);
                        continue;
                    }
                }
            }
            if let Some(idx) = guest {
                self.save(i, pos);
                let g = self.queue.remove(idx).unwrap();
                let t0 = self.now;
                self.serve(g, Turn::guest(false, 0, t0))?;
                self.out[i].yielded_ms = self.now - t0;
                self.out[i].guests.push(self.reqs[g].id.clone());
                if self.cancel_flag[i] {
                    // The live model belongs to the guest. Do not salvage it.
                    return Ok(false);
                }
                if branch.is_none() && late {
                    branch = self.shared_cut(i, pos).filter(|&b| b < end);
                }
            } else if branch.is_none() {
                continue;
            }
            if let Some(cut) = branch {
                if !self.forward(i, pos, cut)? {
                    return Ok(false);
                }
                self.save(i, cut);
                if fast {
                    // Native night_batch_size is the full prompt, timestamped
                    // when finish_branch saves the shared state.
                    self.batch = Some((prompt as i32, self.now));
                }
                pos = cut;
            }
            return self.forward(i, pos, end);
        }
        Ok(true)
    }

    fn decode_unmetered(&mut self, i: usize, steps: i64) -> Result<bool, String> {
        if steps <= 0 {
            return Ok(true);
        }
        let id = &self.reqs[i].id;
        let step = self.cfg.decode_ms_per_tok;
        let total = steps as f64 * step;
        let until = self.now + total;
        let cancel = self.events[self.next..]
            .iter()
            .take_while(|e| e.at_ms < until)
            .find_map(|e| match &e.kind {
                Kind::Cancel(c) if c == id => Some(e.at_ms),
                _ => None,
            });
        if let Some(at) = cancel {
            // Search on the absolute clock. Subtracting the start before
            // dividing can round a boundary up by one whole decode step.
            let (mut lo, mut hi) = (1, steps);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if self.now + mid as f64 * step < at {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            self.advance(lo as f64 * step)?;
            self.stop(i);
            return Ok(false);
        }
        self.advance(total)?;
        Ok(true)
    }

    fn decode_metered_guest(
        &mut self,
        i: usize,
        limit: i64,
        loan_us: i64,
        started: f64,
    ) -> Result<(), String> {
        let decode_start = self.now;
        let step = self.cfg.decode_ms_per_tok;
        let id = self.reqs[i].id.clone();
        let mut gen_count: i64 = 1;
        while gen_count < limit {
            if self.cancel_flag[i] {
                self.stop(i);
                return Ok(());
            }
            let elapsed_us = to_us(self.now - started);
            if luna_park_v2(1, gen_count as i32, elapsed_us, loan_us) == 1 {
                self.parked[i] = Some(Parked {
                    parked_at: self.now,
                    remaining_decode: limit - gen_count,
                });
                self.queue.push_back(i);
                return Ok(());
            }
            let target = decode_start + gen_count as f64 * step;
            if target <= self.now {
                return Err("simulation time exceeds the clock's range or resolution".into());
            }
            let cancel_mid_step = self.events[self.next..]
                .iter()
                .take_while(|e| e.at_ms < target)
                .any(|e| matches!(&e.kind, Kind::Cancel(c) if *c == id));
            self.advance(target - self.now)?;
            gen_count += 1;
            if cancel_mid_step {
                self.stop(i);
                return Ok(());
            }
        }
        if self.cancel_flag[i] {
            self.stop(i);
            return Ok(());
        }
        self.out[i].end = Some(self.now);
        Ok(())
    }

    fn resume_parked(&mut self, i: usize) -> Result<(), String> {
        let parked = self.parked[i].take().expect("parked state missing");
        self.out[i].parked_ms = Some(self.now - parked.parked_at);
        if self.cancel_flag[i] {
            self.stop(i);
            return Ok(());
        }
        if self.decode_unmetered(i, parked.remaining_decode)? {
            self.out[i].end = Some(self.now);
        }
        Ok(())
    }

    fn serve(&mut self, i: usize, turn: Turn) -> Result<(), String> {
        self.out[i].start = Some(self.now);
        self.out[i].guest = turn.guest;
        let req = self.reqs[i].clone();
        let mut base = req
            .prefix
            .as_ref()
            .and_then(|(name, len)| {
                self.cache
                    .get(name)?
                    .range(..=(*len).min(req.prompt - 1))
                    .next_back()
                    .copied()
            })
            .unwrap_or(0);
        self.out[i].cached = base;
        let late = self.profile.research() && req.prompt - 1 - base >= TRIPLE + 256;
        if self.profile.research() && !late {
            if let Some(cut) = self.shared_cut(i, base) {
                if !self.forward(i, base, cut)? {
                    self.stop(i);
                    return Ok(());
                }
                self.save(i, cut);
                base = cut;
            }
        }
        let split = req.prompt - base >= 256;
        if split {
            if !self.tail(i, base, late)? {
                self.stop(i);
                return Ok(());
            }
            base = req.prompt - 1;
            self.save(i, base);
        }
        self.advance((req.prompt - base) as f64 / self.cfg.prefill_tok_per_ms)?;
        if !split && req.prompt >= 32 {
            self.save(i, req.prompt);
        }
        if self.cancel_flag[i] {
            self.stop(i);
            return Ok(());
        }
        // The final prefill logits supply the first token. Only subsequent
        // tokens run a decode step, with disconnect checks between steps.
        if req.limit > 0 {
            self.out[i].first_token = Some(self.now);
        }
        if req.limit > 1 {
            if turn.interactive {
                self.decode_metered_guest(i, req.limit, turn.loan_us, turn.started)?;
                return Ok(());
            }
            if !self.decode_unmetered(i, req.limit - 1)? {
                return Ok(());
            }
        }
        self.out[i].end = Some(self.now);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-6;

    fn run(trace: &str, p: Profile) -> Report {
        simulate(&parse_trace(trace).unwrap(), p, Config::default())
    }
    fn ms(tokens: i64) -> f64 {
        tokens as f64 / Config::default().prefill_tok_per_ms
    }

    // One row or generated token per millisecond makes every boundary exact.
    fn timed(trace: &str, p: Profile) -> Report {
        simulate(
            &parse_trace(trace).unwrap(),
            p,
            Config {
                prefill_tok_per_ms: 1.0,
                decode_ms_per_tok: 1.0,
                ..Config::default()
            },
        )
    }

    #[test]
    fn prefill_already_supplies_token_one() {
        let r = timed("0 arrive z prompt=5 limit=0\n0 arrive a prompt=10 limit=1\n0 arrive b prompt=10 limit=3", Profile::V5b);
        assert_eq!(r.get("z").first_token, None);
        assert_eq!(r.get("z").end, Some(5.0));
        assert_eq!(r.get("a").first_token, Some(15.0));
        assert_eq!(r.get("a").end, Some(15.0));
        assert_eq!(r.get("b").end, Some(27.0));
    }

    #[test]
    fn tools_host_never_invites_and_fast_requires_a_late_tail() {
        let t = "0 arrive L prompt=16000 limit=1 tools\n1 arrive S prompt=1 limit=1";
        for p in [Profile::V5b, Profile::Dual8, Profile::Off] {
            let r = timed(t, p);
            assert_eq!(r.get("S").start, Some(16000.0));
            assert!(!r.get("S").guest);
        }
        let local = timed(t, Profile::Local);
        assert_eq!(local.get("S").start, Some(6144.0));
        assert!(local.get("S").guest);
        for (prompt, first) in [(6400, 6144), (6401, 2304)] {
            let t = format!("0 arrive L prompt={prompt} limit=1\n0 arrive S prompt=1 limit=1");
            let r = timed(&t, Profile::Dual8);
            assert_eq!(r.get("L").checkpoints, vec![first]);
            assert_eq!(r.get("S").guest, prompt == 6401);
        }
    }

    #[test]
    fn any_pending_request_can_trigger_fast_but_only_a_short_can_run() {
        let r=timed("0 arrive L prompt=8287 limit=1\n0 arrive P prompt=513 limit=1 tools\n100 arrive S prompt=1 limit=1",Profile::Dual8);
        assert_eq!(r.get("L").checkpoints, vec![2304]);
        assert_eq!(r.get("L").guests, vec!["S"]);
        assert_eq!(r.get("P").start, Some(8288.0));
    }

    #[test]
    fn cancellation_checks_the_end_of_a_split_tail_before_the_last_token() {
        for (prompt, at, expected) in [
            (255, 123, 255),
            (256, 123, 255),
            (256, 255, 255),
            (256, 256, 256),
            (7000, 6145, 6999),
        ] {
            let t = format!("0 arrive L prompt={prompt} limit=1\n{at} cancel L");
            let r = timed(&t, Profile::V5b);
            assert_eq!(r.get("L").end, Some(expected as f64));
            assert!(r.get("L").cancelled && r.get("L").first_token.is_none());
        }
    }

    #[test]
    fn after_handoff_only_cancellation_remains() {
        let r=timed("0 arrive L prompt=20000 limit=1\n1 arrive S prompt=10 limit=1\n2 arrive T prompt=10 limit=1\n7000 cancel L",Profile::V5b);
        assert_eq!(r.get("L").guests, vec!["S"]);
        assert_eq!(r.get("L").checkpoints, vec![6144]);
        assert_eq!(r.get("L").end, Some(12298.0));
        assert_eq!(r.get("T").start, Some(12298.0));
    }

    #[test]
    fn no_phantom_batch_from_a_cut_with_no_peer_or_outside_the_window() {
        for (prompt, branch) in [(8287, 8217), (8287, 8286), (8287, 6144), (16000, 8200)] {
            let t=format!("0 arrive P prompt={prompt} limit=1 branch={branch}\n{prompt} arrive L prompt={prompt} limit=1");
            let r = timed(&t, Profile::Dual8);
            assert_eq!(r.get("L").checkpoints[0], 6144);
        }
    }

    #[test]
    fn recent_batch_expires_from_save_not_prefill_completion() {
        for (age, first) in [(9999, 2304), (10000, 6144)] {
            let t=format!("0 arrive A prompt=8287 limit=1 branch=7000\n1 arrive B prompt=8287 limit=1\n{} arrive C prompt=8287 limit=1",7000+age);
            let r = timed(&t, Profile::Dual8);
            assert_eq!(r.get("C").checkpoints[0], first);
        }
    }

    #[test]
    fn late_cut_honors_the_second_check_window() {
        for (n, branch, expected) in [
            (9217, 7000, vec![2304, 6144]),
            (9218, 7000, vec![2304, 8448]),
            (8287, 6655, vec![2304]),
            (8287, 6656, vec![2304, 6144]),
        ] {
            let t = format!(
                "0 arrive L prompt={n} limit=1 branch={branch}\n0 arrive P prompt={n} limit=1"
            );
            let r = timed(&t, Profile::Dual8);
            assert_eq!(r.get("L").checkpoints, expected);
        }
    }

    #[test]
    fn cached_offsets_are_relative_and_a_parked_cut_survives_the_peer_leaving() {
        for (branch, guest) in [(7654, false), (7655, true)] {
            let t = format!(
                "0 arrive seed prompt=1000 limit=1 prefix=d:1000\n\
                1001 arrive L prompt=9286 limit=1 prefix=d:999 branch={branch}\n\
                1001 arrive P prompt=9500 limit=1\n3500 cancel P\n5000 arrive S prompt=1 limit=1"
            );
            let r = timed(&t, Profile::Dual8);
            assert_eq!(r.get("L").cached, 999);
            assert_eq!(r.get("S").guest, guest);
            if guest {
                assert_eq!(r.get("S").start, Some(1001.0 + 6144.0));
            }
        }
    }

    #[test]
    fn cancelled_second_check_does_not_invite_or_update_the_batch() {
        let t = "0 arrive L prompt=8287 limit=1 branch=7000\n0 arrive P prompt=8287 limit=1\n\
            3000 arrive S prompt=1 limit=1\n4000 cancel L\n4100 cancel S";
        let r = timed(t, Profile::Dual8);
        assert_eq!(r.get("L").checkpoints, vec![2304]);
        assert_eq!(r.get("L").end, Some(6144.0));
        assert!(!r.get("S").guest);
        assert_eq!(r.get("P").checkpoints, vec![6144]);
    }

    #[test]
    fn handoff_rechecks_a_new_shared_prefix_and_uses_only_the_saved_rows() {
        let r = timed(
            "0 arrive A prompt=16000 limit=1 prefix=d:15000\n1 arrive S prompt=10 limit=1\n\
            6148 arrive B prompt=16000 limit=1 prefix=d:15000",
            Profile::V5b,
        );
        assert_eq!(r.get("A").guests, vec!["S"]);
        assert_eq!(r.get("B").cached, 15000);
        // If a peer covers fewer tokens, the shorter declaration bounds the cut.
        let r=timed("0 arrive A prompt=16000 limit=1 prefix=d:15000\n1 arrive S prompt=10 limit=1\n\
            6148 arrive B prompt=16000 limit=1 prefix=d:12000\n6150 arrive C prompt=16000 limit=1 prefix=d:15000",Profile::V5b);
        assert_eq!(r.get("B").cached, 12000);
        assert_eq!(r.get("C").cached, 12000);
    }

    #[test]
    fn cache_records_real_saved_positions_and_eviction_does_not_resurrect_them() {
        let t="0 arrive A prompt=8287 limit=1 prefix=doc:7000\n1 arrive B prompt=8287 limit=1 prefix=doc:7000";
        assert_eq!(timed(t, Profile::V5b).get("B").cached, 7000);
        assert_eq!(
            timed(&format!("{t}\n7100 evict doc"), Profile::V5b)
                .get("B")
                .cached,
            0
        );
        assert_eq!(
            timed(&format!("{t}\n7100 cancel A"), Profile::V5b)
                .get("B")
                .cached,
            7000
        );
        let r=timed("0 arrive A prompt=9000 limit=1 prefix=doc:9000\n9001 arrive B prompt=9000 limit=1 prefix=doc:8000",Profile::V5b);
        assert_eq!(r.get("B").cached, 0);
    }

    #[test]
    fn queued_reader_can_reuse_cancelled_prefill_checkpoint() {
        let r=timed("0 arrive A prompt=16000 limit=1 prefix=d:15000\n10 arrive B prompt=16000 limit=1 prefix=d:15000\n3000 cancel A",Profile::V5b);
        assert_eq!(r.get("A").end, Some(6144.0));
        assert_eq!(r.get("B").cached, 6144);
    }

    #[test]
    fn one_handoff_per_long_prefill() {
        // Two short questions behind one long prompt: only the first gets the
        // handoff, the second waits for the whole long request.
        let t = "0 arrive L prompt=20000 limit=16\n100 arrive S1 prompt=200 limit=8\n100 arrive S2 prompt=200 limit=8";
        let r = run(t, Profile::V5b);
        assert_eq!(r.get("L").guests, vec!["S1"]);
        assert!(r.get("S1").guest);
        assert!((r.get("S1").start.unwrap() - ms(6144)).abs() < EPS);
        assert_eq!(r.get("L").checkpoints, vec![6144]);
        assert!((r.get("S2").start.unwrap() - r.get("L").end.unwrap()).abs() < EPS);
        assert_eq!(r.slowest().unwrap().id, "S2");
    }

    #[test]
    fn off_profile_is_plain_fifo() {
        let t = "0 arrive L prompt=20000 limit=16\n100 arrive S1 prompt=200 limit=8";
        let r = run(t, Profile::Off);
        assert!(r.get("L").guests.is_empty() && !r.get("S1").short);
        assert!((r.get("S1").start.unwrap() - r.get("L").end.unwrap()).abs() < EPS);
    }

    #[test]
    fn no_yield_when_too_little_remains() {
        // Tail 6600 -> segment 6599, 455 rows left after the triple.
        let r = run(
            "0 arrive L prompt=6600 limit=4\n10 arrive S prompt=10 limit=4",
            Profile::V5b,
        );
        assert!(r.get("L").guests.is_empty());
        assert_eq!(r.get("L").checkpoints, vec![6144]);
        // Tail 7000 leaves 855, enough for a handoff.
        let r = run(
            "0 arrive L prompt=7000 limit=4\n10 arrive S prompt=10 limit=4",
            Profile::V5b,
        );
        assert_eq!(r.get("L").guests, vec!["S"]);
    }

    #[test]
    fn short_tail_never_yields() {
        let r = run(
            "0 arrive L prompt=4095 limit=4\n1 arrive S prompt=10 limit=4",
            Profile::V5b,
        );
        assert!(r.get("L").checkpoints.is_empty() && r.get("L").guests.is_empty());
    }

    #[test]
    fn admission_edges_follow_policy() {
        // Tools, a limit of 65 or 72 and a 513-token prompt are not short.
        let t = "0 arrive L prompt=20000 limit=4\n1 arrive A prompt=10 limit=4 tools\n\
                 2 arrive B prompt=10 limit=72\n3 arrive C prompt=513 limit=4\n\
                 4 arrive D prompt=512 limit=64";
        let r = run(t, Profile::V5b);
        let short: Vec<bool> = ["A", "B", "C", "D"].map(|id| r.get(id).short).to_vec();
        assert_eq!(short, vec![false, false, false, true]);
        assert_eq!(r.get("L").guests, vec!["D"]);
        // The non-short requests keep FIFO order behind L.
        assert!(r.get("A").start < r.get("B").start && r.get("B").start < r.get("C").start);
    }

    #[test]
    fn cancel_while_queued_never_starts() {
        let r = run(
            "0 arrive L prompt=10000 limit=4\n5 arrive X prompt=10000 limit=4\n6 cancel X",
            Profile::V5b,
        );
        let x = r.get("X");
        assert!(x.cancelled && x.start.is_none() && x.end == Some(6.0));
    }

    #[test]
    fn cancel_during_guest_stops_long_after_handoff() {
        let t = "0 arrive L prompt=20000 limit=4\n1 arrive S prompt=100 limit=64\n2100 cancel L";
        let r = run(t, Profile::V5b);
        let (l, s) = (r.get("L"), r.get("S"));
        assert!(s.start.unwrap() < 2100.0 && s.end.unwrap() > 2100.0);
        assert!(l.cancelled && l.first_token.is_none());
        assert!((l.end.unwrap() - s.end.unwrap()).abs() < EPS);
    }

    #[test]
    fn fractional_cancellation_does_not_charge_an_extra_step() {
        let cfg = Config {
            prefill_tok_per_ms: 1.0,
            decode_ms_per_tok: 0.1,
            ..Config::default()
        };
        for (at, expected) in [("1.1", 1.1), ("1.10001", 1.2)] {
            let t = format!("0 arrive A prompt=1 limit=10\n{at} cancel A");
            let r = simulate(&parse_trace(&t).unwrap(), Profile::Off, cfg);
            assert_eq!(r.get("A").end, Some(expected));
        }
    }

    #[test]
    fn cancel_during_decode_stops_at_the_next_step_boundary() {
        let r = run(
            "0 arrive L prompt=100 limit=1000\n1000 cancel L",
            Profile::V5b,
        );
        assert!(r.get("L").cancelled);
        let expected = ms(100) + 58.0 * Config::default().decode_ms_per_tok;
        assert!((r.get("L").end.unwrap() - expected).abs() < EPS);
        for at in ["100.5", "101"] {
            let t = format!(
                "0 arrive A prompt=100 limit=5\n1 arrive B prompt=10 limit=1\n{at} cancel A"
            );
            let r = timed(&t, Profile::V5b);
            assert_eq!(r.get("A").end, Some(101.0));
            assert_eq!(r.get("B").start, Some(101.0));
        }
    }

    #[test]
    fn eviction_forces_full_prefill() {
        let shared = "0 arrive A prompt=16000 limit=4 prefix=doc:15000\n\
                      100 arrive B prompt=16000 limit=4 prefix=doc:15000";
        let r = run(shared, Profile::V5b);
        assert_eq!(r.get("B").cached, 15000);
        let evicted = format!("{shared}\n101 evict doc");
        let r2 = run(&evicted, Profile::V5b);
        // Evicted after B queued but before A finished saving: A re-inserts it.
        assert_eq!(r2.get("B").cached, 15000);
        let late = "0 arrive A prompt=16000 limit=4 prefix=doc:15000\n\
                    9000 evict doc\n9000 arrive B prompt=16000 limit=4 prefix=doc:15000";
        let r3 = run(late, Profile::V5b);
        assert_eq!(r3.get("B").cached, 0);
        assert!((r3.get("B").ttft().unwrap() - ms(16000)).abs() < EPS);
        // off never shares.
        assert_eq!(run(shared, Profile::Off).get("B").cached, 0);
    }

    #[test]
    fn dual8_first_checkpoint_when_short_waits() {
        let t = "0 arrive W prompt=50 limit=4\n1 arrive L prompt=20000 limit=4\n\
                 2 arrive S prompt=100 limit=4";
        let v = run(t, Profile::V5b);
        let d = run(t, Profile::Dual8);
        assert_eq!(v.get("L").checkpoints, vec![6144]);
        assert_eq!(d.get("L").checkpoints, vec![2304]);
        assert!(d.get("S").ttft() < v.get("S").ttft());
        // Without a waiting short or a recent batch dual8 keeps native triples.
        let alone = run("0 arrive L prompt=20000 limit=4", Profile::Dual8);
        assert_eq!(alone.get("L").checkpoints, vec![6144, 12288, 18432]);
    }

    #[test]
    fn dual8_second_checkpoint_after_recent_batch() {
        // P saves a branch, L arrives within 10 s with a similar length, so
        // `recent` selects 2304 rows and the branch adds a stop at 6144.
        let t = "0 arrive P prompt=8287 limit=1 branch=8217\n\
                 100 arrive L prompt=8287 limit=1 branch=8217";
        let r = run(t, Profile::Dual8);
        // Recent affects the first span only. The second needs a waiting peer.
        assert_eq!(r.get("L").checkpoints, vec![2304]);
        let r = run(
            &format!("{t}\n2900 arrive Peer prompt=8287 limit=1"),
            Profile::Dual8,
        );
        assert_eq!(r.get("L").checkpoints, vec![2304, 6144]);
        // A short at the first checkpoint takes the handoff instead.
        // P finishes at about 2.8 s, so S waits for L and not for P.
        let t2 = "0 arrive P prompt=8287 limit=1 branch=8217\n\
                  100 arrive L prompt=8287 limit=1 branch=8217\n\
                  2900 arrive S prompt=10 limit=1";
        let r2 = run(t2, Profile::Dual8);
        assert_eq!(r2.get("L").checkpoints, vec![2304]);
        assert_eq!(r2.get("L").guests, vec!["S"]);
    }

    #[test]
    fn steady_short_stream_cannot_starve_long() {
        let mut t = String::from("0 arrive L prompt=30000 limit=8\n");
        for k in 0..100 {
            let _ = writeln!(t, "{} arrive S{k} prompt=64 limit=8", 10 + k * 50);
        }
        let r = run(&t, Profile::V5b);
        let l = r.get("L");
        assert_eq!(l.guests.len(), 1);
        let pure = ms(30000) + 7.0 * Config::default().decode_ms_per_tok;
        assert!((l.latency().unwrap() - pure - l.yielded_ms).abs() < EPS);
        assert!(r.outcomes.iter().all(|o| o.end.is_some()));
    }

    #[test]
    fn trace_errors() {
        for bad in [
            "5 arrive A prompt=1 limit=1\n4 arrive B prompt=1 limit=1",
            "0 arrive A prompt=1 limit=1\n0 arrive A prompt=1 limit=1",
            "0 cancel A",
            "0 arrive A prompt=0 limit=1",
            "0 arrive A prompt=2147483648 limit=1",
            "0 arrive A prompt=10 limit=-1",
            "0 arrive A prompt=10 prompt=11 limit=1",
            "0 arrive A prompt=10 limit=1 limit=2",
            "0 arrive A prompt=10 limit=1 tools tools",
            "0 arrive A prompt=10 limit=1 prefix=:3",
            "0 arrive A prompt=10 limit=1 prefix=doc!:3",
            "0 arrive A prompt=10 limit=1 prefix=a:3 prefix=b:4",
            "0 arrive A prompt=10 limit=1 branch=3 branch=4",
            "0 arrive A prompt=10",
            "0 arrive A prompt=10 limit=1 prefix=doc:11",
            "0 arrive A prompt=10 limit=1 branch=10",
            "0 arrive A prompt=10 limit=1 colour=red",
            "-1 arrive A prompt=1 limit=1",
            "0 arrive a\"b prompt=1 limit=1",
            "0 evict doc extra",
        ] {
            assert!(parse_trace(bad).is_err(), "{bad}");
        }
        assert_eq!(parse_trace("# only a comment\n\n").unwrap(), vec![]);
    }

    #[test]
    fn invalid_clocks_do_not_reach_json() {
        let events = parse_trace("0 arrive A prompt=3 limit=3").unwrap();
        for v in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            let bad = Config {
                decode_ms_per_tok: v,
                ..Config::default()
            };
            assert!(try_simulate(&events, Profile::V5b, bad).is_err());
        }
        let events = parse_trace("1e300 arrive A prompt=1 limit=1").unwrap();
        assert!(try_simulate(&events, Profile::V5b, Config::default()).is_err());
    }

    // One long request, then a short one every 600 ms that needs about 578 ms.
    fn steady() -> Vec<Event> {
        let shorts: String = (0..30)
            .map(|i| format!("{} arrive s{i} prompt=180 limit=32\n", 800 + 600 * i))
            .collect();
        parse_trace(&format!("0 arrive L prompt=16000 limit=256\n{shorts}")).unwrap()
    }
    fn seeded(events: &[Event], p: Profile, seed: u64) -> Report {
        let lock_seed = Some(seed);
        let cfg = Config {
            lock_seed,
            ..Config::default()
        };
        simulate(events, p, cfg)
    }

    #[test]
    fn a_seed_reorders_waiters_and_repeats() {
        let events = steady();
        let fifo = simulate(&events, Profile::Off, Config::default());
        let starts = |r: &Report| r.outcomes.iter().map(|o| o.start).collect::<Vec<_>>();
        let sorted = |r: &Report| starts(r).windows(2).all(|w| w[0] <= w[1]);
        assert!(fifo.lock_seed.is_none() && sorted(&fifo));
        let a = seeded(&events, Profile::Off, 7);
        assert_eq!(a.outcomes, seeded(&events, Profile::Off, 7).outcomes);
        assert!(!sorted(&a));
        assert_ne!(a.outcomes, seeded(&events, Profile::Off, 8).outcomes);
        assert!(a.to_text().starts_with("profile off  lock order: seed 7\n"));
        assert!(a.to_json().contains("\"lock_seed\":7,"));
        assert!(fifo.to_json().contains("\"lock_seed\":null,"));
    }

    #[test]
    fn every_order_serves_each_request_once() {
        let events = steady();
        for p in Profile::ALL {
            let work = |r: &Report| {
                let spans = r.outcomes.iter().map(|o| {
                    assert!(o.start.unwrap() >= o.arrive && !o.cancelled);
                    o.end.unwrap() - o.start.unwrap() - o.yielded_ms - o.parked_ms.unwrap_or(0.0)
                });
                spans.sum::<f64>()
            };
            let fifo = work(&simulate(&events, p, Config::default()));
            let expected_guests = if p == Profile::Local {
                5
            } else {
                usize::from(p.research())
            };
            for seed in 0..50 {
                let r = seeded(&events, p, seed);
                assert!((work(&r) - fifo).abs() < EPS, "{p:?} seed {seed}");
                let guests: usize = r.outcomes.iter().map(|o| o.guests.len()).sum();
                assert_eq!(guests, expected_guests, "{p:?} seed {seed}");
                assert_eq!(guests, r.outcomes.iter().filter(|o| o.guest).count());
            }
        }
    }

    #[test]
    fn unordered_lock_can_starve_a_waiter() {
        let events = steady();
        for p in Profile::ALL {
            let wait = |r: &Report| r.longest_wait().unwrap().wait().unwrap();
            let fifo = simulate(&events, p, Config::default());
            let worst = worst_order(&events, p, Config::default(), 200).unwrap();
            assert!(wait(&worst) > 1.8 * wait(&fifo), "{p:?}");
            let seed = worst.lock_seed.unwrap();
            assert_eq!(seeded(&events, p, seed).outcomes, worst.outcomes);
            assert!((0..200).all(|s| wait(&seeded(&events, p, s)) <= wait(&worst)));
        }
        assert!(worst_order(&events, Profile::Off, Config::default(), 0).is_err());
    }

    #[test]
    fn queue_wait_ends_at_a_cancellation() {
        let r = run(
            "0 arrive A prompt=9000 limit=1\n1 arrive B prompt=10 limit=1\n101 cancel B",
            Profile::Off,
        );
        assert_eq!(r.get("B").wait(), Some(100.0));
        assert_eq!(r.longest_wait().unwrap().id, "B");
    }

    #[test]
    fn json_is_well_formed_enough() {
        let r = run(
            "0 arrive L prompt=20000 limit=4\n1 arrive S prompt=10 limit=4",
            Profile::V5b,
        );
        let j = r.to_json();
        assert!(j.starts_with("{\"profile\":\"v5b\"") && j.ends_with("]}"));
        assert!(j.contains("\"guests\":[\"S\"]"));
        assert!(r.to_text().contains("slowest"));
    }

    #[test]
    fn local_short3_and_extra_short_serve_multiple_at_one_cut() {
        let fast = timed(
            "0 arrive L prompt=16000 limit=1\n\
             1 arrive s0 prompt=10 limit=1\n\
             1 arrive s1 prompt=10 limit=1\n\
             1 arrive s2 prompt=10 limit=1\n\
             1 arrive s3 prompt=10 limit=1\n\
             1 arrive s4 prompt=10 limit=1",
            Profile::Local,
        );
        assert_eq!(fast.get("L").guests, vec!["s0", "s1", "s2", "s3", "s4"]);
        // Round 1 serves all five shorts, but admit8 stays armed so 12288 is still polled.
        assert_eq!(fast.get("L").checkpoints, vec![6144, 12288]);
        assert_eq!(fast.get("L").yielded_ms, 50.0);

        // Five 500 ms shorts: round 1 stops at 1500 ms after 3, round 2 takes the last 2.
        let slow = timed(
            "0 arrive L prompt=16000 limit=1\n\
             1 arrive s0 prompt=500 limit=1\n\
             1 arrive s1 prompt=500 limit=1\n\
             1 arrive s2 prompt=500 limit=1\n\
             1 arrive s3 prompt=500 limit=1\n\
             1 arrive s4 prompt=500 limit=1",
            Profile::Local,
        );
        assert_eq!(slow.get("L").guests, vec!["s0", "s1", "s2", "s3", "s4"]);
        assert_eq!(slow.get("L").checkpoints, vec![6144, 12288]);
        assert_eq!(slow.get("L").yielded_ms, 2500.0);
        assert_eq!(slow.most_yielded().unwrap().id, "L");
        assert!(slow.to_text().contains("most yielded L 2500.0 ms"));
        assert!(slow.to_json().contains("\"most_yielded_ms\":2500.000"));
    }

    #[test]
    fn local_interactive_guest_parks_at_112_tokens_and_resumes_after_host() {
        let r = timed(
            "0 arrive L prompt=16000 limit=1\n1 arrive I prompt=100 limit=200",
            Profile::Local,
        );
        let (l, i) = (r.get("L"), r.get("I"));
        assert!(i.interactive && !i.short && i.guest);
        assert_eq!(i.start, Some(6144.0));
        assert_eq!(i.first_token, Some(6244.0));
        assert_eq!(i.parked_ms, Some(9856.0));
        assert_eq!(l.end, Some(16211.0));
        assert_eq!(i.end, Some(16299.0));
        assert_eq!(r.longest_parked_wait().unwrap().id, "I");
        assert!(r.to_text().contains("inter"));
        assert!(r.to_text().contains("longest parked wait I 9856.0 ms"));
        assert!(r.to_json().contains("\"longest_parked_wait\":\"I\""));
        assert!(r.to_json().contains("\"longest_parked_wait_ms\":9856.000"));
        assert!(r.to_json().contains("\"parked_ms\":9856.000"));

        let no_park = timed(
            "0 arrive L prompt=16000 limit=1\n1 arrive I prompt=100 limit=112",
            Profile::Local,
        );
        assert_eq!(no_park.get("I").parked_ms, None);
        assert!(no_park.longest_parked_wait().is_none());

        // Slow decode hits the 2 s loan deadline at gen_count = 39 (100 + 38 * 50 = 2000 ms).
        let slow_cfg = Config {
            prefill_tok_per_ms: 1.0,
            decode_ms_per_tok: 50.0,
            ..Config::default()
        };
        let events =
            parse_trace("0 arrive L prompt=16000 limit=1\n1 arrive I prompt=100 limit=100")
                .unwrap();
        let slow = simulate(&events, Profile::Local, slow_cfg);
        assert_eq!(slow.get("I").parked_ms, Some(9856.0));
        assert_eq!(slow.get("L").end, Some(18000.0));
        assert_eq!(slow.get("I").end, Some(21050.0));
    }

    #[test]
    fn local_priority_runs_before_interactive_and_never_parks_on_ordinary_offer() {
        let r = timed(
            "0 arrive L prompt=16000 limit=1\n\
             1 arrive I prompt=100 limit=200\n\
             2 arrive P prompt=100 limit=64",
            Profile::Local,
        );
        assert_eq!(r.get("L").guests, vec!["P", "I"]);
        assert_eq!(r.get("P").parked_ms, None);
        assert!(r.get("I").parked_ms.is_some());
    }

    #[test]
    fn local_tool_turn_host_and_guest() {
        let r = timed(
            "0 arrive T_host prompt=7000 limit=1 tools\n\
             1 arrive P prompt=10 limit=1\n\
             1 arrive T_guest prompt=100 limit=200 tools\n\
             1 arrive T_big_limit prompt=100 limit=385 tools\n\
             1 arrive T_big_prompt prompt=513 limit=100 tools",
            Profile::Local,
        );
        assert_eq!(r.get("T_host").guests, vec!["P", "T_guest"]);
        assert!(r.get("T_guest").interactive && r.get("T_guest").parked_ms.is_some());
        assert!(!r.get("T_big_limit").interactive && !r.get("T_big_limit").guest);
        assert!(!r.get("T_big_prompt").interactive && !r.get("T_big_prompt").guest);
    }

    #[test]
    fn local_mixed_drain_and_mixed_spare() {
        // 3 priority (500 ms) + 5 interactive (500 ms to park): round 1 serves 3,
        // round 2 uses MIXED_DRAIN to finish all 5 interactive guests within 8 starts.
        let drain = timed(
            "0 arrive L prompt=20000 limit=1\n\
             1 arrive p0 prompt=500 limit=1\n\
             1 arrive p1 prompt=500 limit=1\n\
             1 arrive p2 prompt=500 limit=1\n\
             1 arrive i0 prompt=389 limit=200\n\
             1 arrive i1 prompt=389 limit=200\n\
             1 arrive i2 prompt=389 limit=200\n\
             1 arrive i3 prompt=389 limit=200\n\
             1 arrive i4 prompt=389 limit=200",
            Profile::Local,
        );
        assert_eq!(drain.get("L").guests.len(), 8);
        assert_eq!(drain.get("L").checkpoints, vec![6144, 12288]);
        assert_eq!(drain.get("L").yielded_ms, 4000.0);
        for id in ["i0", "i1", "i2", "i3", "i4"] {
            assert!(drain.get(id).parked_ms.is_some(), "{id}");
        }

        // 4 priority (300 ms) + 5 interactive (300 ms to park): round 1 serves 5,
        // round 2 uses MIXED_SPARE to admit the 9th interactive guest.
        let spare = timed(
            "0 arrive L prompt=20000 limit=1\n\
             1 arrive p0 prompt=300 limit=1\n\
             1 arrive p1 prompt=300 limit=1\n\
             1 arrive p2 prompt=300 limit=1\n\
             1 arrive p3 prompt=300 limit=1\n\
             1 arrive i0 prompt=189 limit=200\n\
             1 arrive i1 prompt=189 limit=200\n\
             1 arrive i2 prompt=189 limit=200\n\
             1 arrive i3 prompt=189 limit=200\n\
             1 arrive i4 prompt=189 limit=200",
            Profile::Local,
        );
        assert_eq!(spare.get("L").guests.len(), 9);
        assert_eq!(spare.get("L").checkpoints, vec![6144, 12288]);
        assert_eq!(spare.get("L").yielded_ms, 2700.0);
        for id in ["i0", "i1", "i2", "i3", "i4"] {
            assert!(spare.get(id).parked_ms.is_some(), "{id}");
        }
    }

    #[test]
    fn local_progress_burst_and_backlog_with_timed_text_and_last_loan() {
        let mut burst_trace = String::from("0 arrive L prompt=20000 limit=1\n");
        for k in 0..10 {
            let _ = writeln!(burst_trace, "1 arrive p{k} prompt=100 limit=1");
        }
        let burst = timed(&burst_trace, Profile::Local);
        assert_eq!(burst.get("L").guests.len(), 10);
        assert_eq!(burst.get("L").yielded_ms, 1000.0);

        // 80K tail mixed backlog: 9 priority (520 ms) + 1 interactive (500 ms to park).
        // Round 3 uses timed_text for p8 (pause 4.16 s -> 4.68 s); round 4 uses last_loan for i0
        // (1.07 s left, below backlog's 1.2 s floor).
        let mut backlog_trace = String::from("0 arrive L prompt=80000 limit=1\n");
        for k in 0..9 {
            let _ = writeln!(backlog_trace, "1 arrive p{k} prompt=500 limit=21");
        }
        backlog_trace.push_str("1 arrive i0 prompt=389 limit=200\n");
        let backlog = timed(&backlog_trace, Profile::Local);
        assert_eq!(backlog.get("L").guests.len(), 10);
        assert_eq!(backlog.get("L").yielded_ms, 5180.0);
        assert!(backlog.get("i0").guest && backlog.get("i0").parked_ms.is_some());

        // A late interactive arrival exceeds interactive_through and blocks the spare permit.
        let mut late_trace = backlog_trace;
        late_trace.push_str("24000 arrive i_late prompt=100 limit=200\n");
        let late = timed(&late_trace, Profile::Local);
        assert_eq!(late.get("L").guests.len(), 9);
        assert!(!late.get("i0").guest && !late.get("i_late").guest);
    }

    #[test]
    fn local_parked_guest_cancelled_while_waiting_records_parked_wait() {
        let r = timed(
            "0 arrive L prompt=16000 limit=1\n\
             1 arrive I prompt=100 limit=200\n\
             7000 cancel I",
            Profile::Local,
        );
        let i = r.get("I");
        assert!(i.cancelled && i.guest);
        assert_eq!(i.parked_ms, Some(645.0));
        assert_eq!(i.end, Some(7000.0));
        assert_eq!(r.longest_parked_wait().unwrap().id, "I");
    }

    #[test]
    fn progress_window_advance_and_ticket_matches() {
        assert!(ticket_matches(true, 99, true, 0, 99));
        assert!(!ticket_matches(true, 100, true, 0, 99));
        assert!(!ticket_matches(true, 0, true, 0, 99));
        assert!(!ticket_matches(false, 98, true, 0, 99));
        assert!(!ticket_matches(true, 98, true, 98, 99));
        assert!(ticket_matches(false, 98, true, 98, 99));
        assert!(ticket_matches(true, 100, true, 0, 0));
        assert!(ticket_matches(false, 88, false, 0, 0));

        let mut p = ProgressWindow {
            base: 253,
            end: 196287,
            ..ProgressWindow::default()
        };
        assert_eq!(p.advance(8445, 8, 0, true), 0);
        p.advance_mode = 1;
        assert!(!p.recheck(3, 8, 0, true, 6397, 8444, 1, 0, 0));
        assert!(p.recheck(3, 8, 0, true, 6397, 8445, 1, 0, 0));
        assert!(!p.recheck(3, 8, 0, true, 6397, 8445, 1, 1, 0));
        assert!(p.sweep_due(6397, 8445, 8, 3_830_018, true, 3, 1));
        assert!(p.sweep_due(6397, 8445, 8, 3_830_018, true, 9, 0));
        assert!(!p.sweep_due(6397, 8445, 8, 3_830_018, true, 8, 0));
        assert_eq!(p.advance(8445, 9, 5_100_000, true), 400_000);
        assert_eq!(p.advance(8445, 9, 5_100_001, true), 0);
        assert!(p.retry(8445, 8445, true, false, 8));
        assert!(!p.retry(8445, 8445, true, true, 8));

        p.end = 68842;
        assert_eq!(p.advance(8445, 9, 4_333_777, true), 0);
        p.advance_mode = 2;
        assert_eq!(p.advance(8445, 9, 4_333_777, true), 666_223);

        let mut trace = String::from("0 arrive L prompt=70000 limit=1\n");
        for k in 0..8 {
            let _ = writeln!(trace, "1 arrive i{k} prompt=389 limit=200");
        }
        trace.push_str("6700 arrive i8 prompt=389 limit=200\n");
        let events = parse_trace(&trace).unwrap();
        let cfg = Config {
            prefill_tok_per_ms: 1.0,
            decode_ms_per_tok: 1.0,
            ..Config::default()
        };
        let off = run_sim(&events, Profile::Local, cfg, 0).unwrap();
        let adv = run_sim(&events, Profile::Local, cfg, 1).unwrap();
        assert_eq!(off.get("i8").start, Some(71584.0));
        assert_eq!(adv.get("i8").start, Some(22432.0));
        assert_eq!(adv.get("L").checkpoints, vec![6144, 12288, 18432]);
    }
}
