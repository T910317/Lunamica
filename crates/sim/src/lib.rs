//! Model-free replay of arrival traces against the Rust decision functions.
//!
//! The simulator mirrors the native control flow of `server.cpp` and
//! `qwen4_forward.mm` at the level of whole prefill spans: one model lock,
//! native triples of 6,144 rows, a single short-request handoff per long
//! prefill and the optional dual8 checkpoints. Durations come from fixed
//! prefill and decode rates. The lock goes to waiters in arrival order, or in
//! a seeded arbitrary order to look for starvation. It checks scheduling, not
//! model speed, and is never a substitute for a measured run.

use lunamica_policy::{luna_first_v1, luna_second_v1, luna_short_v1};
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
}

impl Profile {
    pub const ALL: [Profile; 3] = [Profile::V5b, Profile::Dual8, Profile::Off];

    pub fn parse(name: &str) -> Option<Profile> {
        match name {
            "v5b" => Some(Profile::V5b),
            "dual8" => Some(Profile::Dual8),
            "off" => Some(Profile::Off),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Profile::V5b => "v5b",
            Profile::Dual8 => "dual8",
            Profile::Off => "off",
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
    /// Time this request held the lock idle while a guest ran.
    pub yielded_ms: f64,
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
    /// Longest pause a request spent handing the lock to a guest.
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
            if o.cancelled {
                note.push_str(" cancelled");
            }
            let _ = writeln!(
                s,
                "{:<10} {:<5} {:>9.1} {:>9} {:>9} {:>9} {:>9.1} {:>7}  {}",
                o.id,
                if o.short { "short" } else { "long" },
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
                    "{{\"id\":\"{}\",\"short\":{},\"arrive\":{:.3},\"start\":{},\"ttft\":{},\
                     \"latency\":{},\"yielded_ms\":{:.3},\"cached\":{},\"checkpoints\":[{}],\
                     \"guests\":[{}],\"guest\":{},\"cancelled\":{}}}",
                    o.id,
                    o.short,
                    o.arrive,
                    f(o.start),
                    f(o.ttft()),
                    f(o.latency()),
                    o.yielded_ms,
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
            "{{\"profile\":\"{}\",\"lock_seed\":{},\"slowest\":{},\"longest_wait\":{},\"most_yielded\":{},\
             \"short_ttft_median\":{},\"requests\":[{}]}}",
            self.profile.name(),
            self.lock_seed
                .map_or("null".into(), |seed| seed.to_string()),
            self.slowest()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            self.longest_wait()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            self.most_yielded()
                .map_or("null".into(), |o| format!("\"{}\"", o.id)),
            f(self.short_ttft_median()),
            rows.join(",")
        )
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
                    self.out.push(Outcome {
                        id: r.id.clone(),
                        short: false,
                        arrive: ev.at_ms,
                        start: None,
                        first_token: None,
                        end: None,
                        cancelled: false,
                        guest: false,
                        cached: 0,
                        checkpoints: Vec::new(),
                        yielded_ms: 0.0,
                        guests: Vec::new(),
                    });
                    self.out[i].short = self.is_short(i);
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

    fn is_short(&self, i: usize) -> bool {
        let r = &self.reqs[i];
        let eligible = u8::from(self.profile.research() && !r.tools);
        luna_short_v1(eligible, r.prompt as u64, r.limit) == 1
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

    fn run(&mut self) -> Result<(), String> {
        loop {
            self.absorb();
            if !self.queue.is_empty() {
                let next = self.pick(self.queue.len());
                let i = self.queue.remove(next).unwrap();
                self.serve(i, false)?;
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

    // The tail excludes the final prompt row. A branch or a handoff ends the
    // policy callback. Subsequent forwards are cancellation-only.
    fn tail(&mut self, i: usize, base: i64, late: bool) -> Result<bool, String> {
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
                self.serve(g, true)?;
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

    fn serve(&mut self, i: usize, guest: bool) -> Result<(), String> {
        self.out[i].start = Some(self.now);
        self.out[i].guest = guest;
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
            let step = self.cfg.decode_ms_per_tok;
            let total = (req.limit - 1) as f64 * step;
            let until = self.now + total;
            let cancel = self.events[self.next..]
                .iter()
                .take_while(|e| e.at_ms < until)
                .find_map(|e| match &e.kind {
                    Kind::Cancel(id) if *id == req.id => Some(e.at_ms),
                    _ => None,
                });
            if let Some(at) = cancel {
                // Search on the absolute clock. Subtracting the start before
                // dividing can round a boundary up by one whole decode step.
                let (mut lo, mut hi) = (1, req.limit - 1);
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
                return Ok(());
            }
            self.advance(total)?;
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
        for p in Profile::ALL {
            let r = timed(t, p);
            assert_eq!(r.get("S").start, Some(16000.0));
            assert!(!r.get("S").guest);
        }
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
                    o.end.unwrap() - o.start.unwrap() - o.yielded_ms
                });
                spans.sum::<f64>()
            };
            let fifo = work(&simulate(&events, p, Config::default()));
            for seed in 0..50 {
                let r = seeded(&events, p, seed);
                assert!((work(&r) - fifo).abs() < EPS, "{p:?} seed {seed}");
                let guests: usize = r.outcomes.iter().map(|o| o.guests.len()).sum();
                assert_eq!(guests, usize::from(p.research()));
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
}
