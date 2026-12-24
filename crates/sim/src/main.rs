//! Replay an arrival trace against the scheduling decisions without a model.
use lunamica_sim::{parse_trace, try_simulate, worst_order, Config, Profile};
use std::{env, fs, process::ExitCode};

const HELP: &str = "lunamica-sim — model-free scheduling replay
  lunamica-sim TRACE [--profile v5b|dual8|off|local|all] [--prefill-tps N] [--decode-tps N]
               [--seed N | --seeds N] [--json]

Times are synthetic: fixed prefill and decode rates, one model lock. Waiters get the lock
in arrival order. --seed N lets any waiter have it next, in an order fixed by N. --seeds N
tries seeds 0 to N-1 and reports the one in which a request is queued longest.
local replays lunamica local's multi-handoff, loan, interactive-guest, parking and tool turns.
Use it for ordering, handoff and starvation counter-examples, never as a speed result.";

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let (mut path, mut profiles, mut cfg, mut json) =
        (None, Profile::ALL.to_vec(), Config::default(), false);
    let mut seeds = None;
    while let Some(a) = args.next() {
        let mut num = |what: &str| -> Result<f64, String> {
            args.next()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or(format!("{what} expects a positive number"))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--json" => json = true,
            "--prefill-tps" => cfg.prefill_tok_per_ms = num("--prefill-tps")? / 1000.0,
            "--decode-tps" => cfg.decode_ms_per_tok = 1000.0 / num("--decode-tps")?,
            "--seed" | "--seeds" => {
                if seeds.is_some() || cfg.lock_seed.is_some() {
                    return Err("use one of --seed and --seeds, once".into());
                }
                let n = args
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .ok_or(format!("{a} expects a whole number"))?;
                match a.as_str() {
                    "--seed" => cfg.lock_seed = Some(n),
                    _ if n == 0 => return Err("--seeds expects at least 1".into()),
                    _ => seeds = Some(n),
                }
            }
            "--profile" => {
                profiles = match args.next().as_deref() {
                    Some("all") => Profile::ALL.to_vec(),
                    Some(p) => {
                        vec![Profile::parse(p).ok_or("expected v5b, dual8, off, local or all")?]
                    }
                    None => return Err("--profile expects a value".into()),
                }
            }
            _ if path.is_none() && !a.starts_with('-') => path = Some(a),
            _ => return Err(format!("unexpected argument {a}\n{HELP}")),
        }
    }
    let path = path.ok_or(HELP)?;
    let text = fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let events = parse_trace(&text).map_err(|e| format!("{path}: {e}"))?;
    for p in profiles {
        let r = match seeds {
            Some(n) => worst_order(&events, p, cfg, n)?,
            None => try_simulate(&events, p, cfg)?,
        };
        if json {
            println!("{}", r.to_json());
        } else {
            println!("{}", r.to_text());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lunamica-sim: {e}");
            ExitCode::FAILURE
        }
    }
}
