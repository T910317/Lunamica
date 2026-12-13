//! Model-free replay of arrival traces against the Rust decision functions.
//!
//! The simulator mirrors the native control flow of `server.cpp` and
//! `qwen4_forward.mm` at the level of whole prefill spans: one model lock,
//! native triples of 6,144 rows, a single short-request handoff per long
//! prefill and the optional dual8 checkpoints. Durations come from fixed
//! prefill and decode rates. It checks scheduling order and starvation, not
//! model speed, and is never a substitute for a measured run.

use lunamica_policy::{luna_first_v1, luna_second_v1, luna_short_v1};
use std::collections::{HashMap, VecDeque};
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
    /// Absolute position of a shared branch, used by the dual8 second checkpoint.
    pub branch: Option<i64>,
    /// Requests with tools never qualify for the short handoff.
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
    let mut seen: HashMap<String, f64> = HashMap::new();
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
        if !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(err("ids use letters, digits, _ and - only"));
        }
        let kind = match verb {
            "arrive" => {
                if seen.contains_key(name) {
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
                for word in words.by_ref() {
                    let int = |v: &str| v.parse::<i64>().map_err(|_| err("expected an integer"));
                    match word.split_once('=') {
                        None if word == "tools" => req.tools = true,
                        Some(("prompt", v)) => req.prompt = int(v)?,
                        Some(("limit", v)) => limit = Some(int(v)?),
                        Some(("branch", v)) => req.branch = Some(int(v)?),
                        Some(("prefix", v)) => {
                            let (p, len) =
                                v.split_once(':').ok_or_else(|| err("prefix=NAME:LENGTH"))?;
                            req.prefix = Some((p.to_string(), int(len)?));
                        }
                        _ => return Err(err(&format!("unknown field {word}"))),
                    }
                }
                req.limit = limit.ok_or_else(|| err("missing limit"))?;
                if req.prompt < 1 {
                    return Err(err("prompt must be at least 1"));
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
                seen.insert(name.to_string(), at_ms);
                Kind::Arrive(req)
            }
            "cancel" => {
                if !seen.contains_key(name) {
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
}

impl Default for Config {
    /// Roughly the measured 16K cold read and a conservative decode rate.
    fn default() -> Self {
        Config {
            prefill_tok_per_ms: 2.965,
            decode_ms_per_tok: 1000.0 / 60.0,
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
}

#[derive(Clone, Debug)]
pub struct Report {
    pub profile: Profile,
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
            (v[m - 1] + v[m]) / 2.0
        })
    }

    pub fn to_text(&self) -> String {
        let f = |v: Option<f64>| v.map_or("-".to_string(), |x| format!("{x:.1}"));
        let mut s = format!("profile {}\n", self.profile.name());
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
            "{{\"profile\":\"{}\",\"slowest\":{},\"most_yielded\":{},\"short_ttft_median\":{},\"requests\":[{}]}}",
            self.profile.name(),
            self.slowest()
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
    cache: HashMap<String, i64>,
    /// Size and time of the last saved shared branch (dual8 "recent").
    batch: Option<(i32, f64)>,
}

/// Replay `events` under one profile.
pub fn simulate(events: &[Event], profile: Profile, cfg: Config) -> Report {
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
    };
    sim.run();
    Report {
        profile,
        outcomes: sim.out,
    }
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

    fn advance(&mut self, ms: f64) {
        self.now += ms;
        self.absorb();
    }

    fn is_short(&self, i: usize) -> bool {
        let r = &self.reqs[i];
        let eligible = u8::from(self.profile.research() && !r.tools);
        luna_short_v1(eligible, r.prompt as u64, r.limit) == 1
    }

    fn first_short_waiting(&self) -> Option<usize> {
        self.queue.iter().position(|&q| self.out[q].short)
    }

    fn run(&mut self) {
        loop {
            self.absorb();
            if let Some(i) = self.queue.pop_front() {
                self.serve(i, false);
            } else if let Some(ev) = self.events.get(self.next) {
                self.now = self.now.max(ev.at_ms);
            } else {
                break;
            }
        }
    }

    fn stop(&mut self, i: usize) {
        self.out[i].cancelled = true;
        self.out[i].end = Some(self.now);
    }

    fn serve(&mut self, i: usize, guest: bool) {
        self.out[i].start = Some(self.now);
        self.out[i].guest = guest;
        let req = self.reqs[i].clone();
        let mut cur_pos = 0;
        if self.profile.research() {
            if let Some((name, len)) = &req.prefix {
                if let Some(&have) = self.cache.get(name) {
                    // The state bank restores at most N-1 tokens.
                    cur_pos = (*len).min(have).min(req.prompt - 1);
                }
            }
        }
        self.out[i].cached = cur_pos;
        let rate = self.cfg.prefill_tok_per_ms;
        let tail = req.prompt - cur_pos;
        // [cur_pos, N-1) is one segment, the final token follows separately.
        let n = tail - 1;
        let can_yield = self.profile.research() && !guest && tail >= MIN_YIELD_TAIL;
        let fast = self.profile.fast() && can_yield;
        let mut first = 0;
        if fast {
            let waiting = u8::from(self.first_short_waiting().is_some());
            let (prior, age) = self
                .batch
                .map_or((0, 0), |(size, at)| (size, (self.now - at) as i64));
            first = i64::from(luna_first_v1(
                waiting,
                prior,
                req.prompt as i32,
                age,
                FAST_ROWS,
            ));
        }
        let (mut done, mut used, mut second) = (0, 0, 0);
        let mut handed = false;
        while done < n {
            let rem = n - done;
            let mut span = rem;
            if rem > PAIR {
                span = rem.min(TRIPLE);
                if done == 0 && first > 0 && first < span {
                    span = first;
                    used = first;
                } else if done > 0 && done == used && second > 0 && second < span {
                    span = second;
                }
            }
            self.advance(span as f64 / rate);
            done += span;
            if done >= n {
                break;
            }
            if self.cancel_flag[i] {
                return self.stop(i);
            }
            if handed {
                // After a handoff only the ordinary cancellation check remains.
                continue;
            }
            self.out[i].checkpoints.push(done);
            let short = self.first_short_waiting();
            let yield_now = can_yield && n - done >= MIN_REMAINING && short.is_some();
            if fast && done == used && !yield_now {
                if let Some(b) = req.branch {
                    second = i64::from(luna_second_v1(used as i32, n as i32, (b - cur_pos) as i32));
                }
            }
            if yield_now {
                let g = self.queue.remove(short.unwrap()).unwrap();
                handed = true;
                let t0 = self.now;
                self.serve(g, true);
                self.out[i].yielded_ms += self.now - t0;
                let gid = self.reqs[g].id.clone();
                self.out[i].guests.push(gid);
                self.absorb();
                if self.cancel_flag[i] {
                    return self.stop(i);
                }
            }
        }
        self.advance(1.0 / rate);
        if self.cancel_flag[i] {
            return self.stop(i);
        }
        self.out[i].first_token = Some(self.now);
        if self.profile.research() {
            if let Some((name, len)) = &req.prefix {
                let e = self.cache.entry(name.clone()).or_insert(0);
                *e = (*e).max(*len);
            }
        }
        if fast && req.branch.is_some() {
            self.batch = Some((req.prompt as i32, self.now));
        }
        let mut until = self.now + req.limit.max(0) as f64 * self.cfg.decode_ms_per_tok;
        let cancel_at = self.events[self.next..].iter().find_map(|e| match &e.kind {
            Kind::Cancel(id) if *id == req.id && e.at_ms < until => Some(e.at_ms),
            _ => None,
        });
        if let Some(at) = cancel_at {
            until = at;
        }
        self.advance(until - self.now);
        if cancel_at.is_some() {
            return self.stop(i);
        }
        self.out[i].end = Some(self.now);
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
    fn cancel_during_decode_truncates() {
        let r = run(
            "0 arrive L prompt=100 limit=1000\n1000 cancel L",
            Profile::V5b,
        );
        assert!(r.get("L").cancelled && r.get("L").end == Some(1000.0));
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
        let pure = ms(30000) + 8.0 * Config::default().decode_ms_per_tok;
        assert!(l.latency().unwrap() - pure <= l.yielded_ms + EPS);
        assert!(r.outcomes.iter().all(|o| o.end.is_some()));
    }

    #[test]
    fn trace_errors() {
        for bad in [
            "5 arrive A prompt=1 limit=1\n4 arrive B prompt=1 limit=1",
            "0 arrive A prompt=1 limit=1\n0 arrive A prompt=1 limit=1",
            "0 cancel A",
            "0 arrive A prompt=0 limit=1",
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
