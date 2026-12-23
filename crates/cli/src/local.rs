//! The Finder app and terminal share a single local-only launch policy.
#[path = "ht35.rs"]
mod ht35;
use super::{configure, Profile};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fs,
    io::{self, ErrorKind},
    net::TcpListener,
    os::unix::fs::DirBuilderExt,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::Command,
};

const HELP: &str = "lunamica local --model DIR [--adapter PEFT_DIR] [--mode gpu|ane|baseline]
                [--context 32768|65536|131072|196608] [--port 8089] [--documents]
                [--ht35 census|shadow/128/32/0:7|split/128/32/0:7]
                [--ht35-down-tg 64|128|256] [--ht35-tail] [--ht35-wide] [--ht35-skip-unused]
                [--ht35-proj-workers 1|2|3] [--turn-order]
--ht35-tail specializes small GPU tiles. --ht35-wide specializes BM64 GPU work.
Both require mixed weights and the original adapter.
--ht35-skip-unused omits only unused terminal FFNs during eligible text
prefill. It requires --mode ane without --ht35 routing.
--ht35-proj-workers sets a shared Core ML queue limit and requires --ht35.
Specify it when selecting more than one routed layer. Start with 1.
With bounded workers, an isolated CLI server that cannot drain an already
cancelled prediction for 30 seconds will stop with exit code 124.
--ht35 requires --mode ane. Modes: shadow, cpu (shadow only), split.\nAdd -sg to shadow or split for an explicit sigmoid graph.
Format: mode/rows/min/layer:expert[,layer:expert][@gain].
Rows: 64..512 by 16 or 1024/1536/2048. Optional power-of-two gain exponent: 3,5,7.
--documents enables up to four in-memory checkpoints for single-turn lookups.
--turn-order serves waiting requests in arrival order. It removes very long
waits under heavy load, but most short requests wait longer. Default: off.
Qwen4 MoE MLX affine g64, loopback only. Default: GPU, 32K, KV16.
Original 4-bit: GPU or baseline, omit --adapter. Mixed 6/8-bit: optional
compatible lm_head PEFT (tested with v3.2), required for ANE.
No model download or external service.";

fn invalid(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Gpu,
    Ane,
    Baseline,
}

#[derive(Debug)]
struct Local {
    model: PathBuf,
    adapter: Option<PathBuf>,
    mode: Mode,
    context: u32,
    port: u16,
    documents: bool,
    ht35: Option<String>,
    down: Option<String>,
    tail: bool,
    wide: bool,
    skip_unused: bool,
    workers: Option<String>,
    turn_order: bool,
}

impl Local {
    fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<Self> {
        let mut values = BTreeMap::new();
        let mut documents = false;
        let mut tail = false;
        let mut wide = false;
        let mut skip_unused = false;
        let mut turn_order = false;
        while let Some(flag) = args.next() {
            let key = flag.to_str().ok_or_else(|| invalid(HELP))?;
            if key == "--ht35-tail" && !tail {
                tail = true;
                continue;
            }
            if key == "--ht35-wide" && !wide {
                wide = true;
                continue;
            }
            if key == "--ht35-skip-unused" && !skip_unused {
                skip_unused = true;
                continue;
            }
            if key == "--turn-order" && !turn_order {
                turn_order = true;
                continue;
            }
            if key == "--documents" && !documents {
                documents = true;
                continue;
            }
            if !matches!(
                key,
                "--model"
                    | "--adapter"
                    | "--mode"
                    | "--port"
                    | "--context"
                    | "--ht35"
                    | "--ht35-down-tg"
                    | "--ht35-proj-workers"
            ) {
                return Err(invalid(HELP));
            }
            let value = args
                .next()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| invalid(HELP))?;
            if values.insert(flag, value).is_some() {
                return Err(invalid("請勿重複指定參數"));
            }
        }
        let get = |k: &str| values.get(std::ffi::OsStr::new(k));
        let text = |k: &str| {
            get(k)
                .map(|v| v.to_str().ok_or_else(|| invalid(HELP)))
                .transpose()
        };
        let model = PathBuf::from(get("--model").ok_or_else(|| invalid(HELP))?);
        let adapter = get("--adapter").map(PathBuf::from);
        let mode = match text("--mode")?.unwrap_or("gpu") {
            "gpu" => Mode::Gpu,
            "ane" => Mode::Ane,
            "baseline" => Mode::Baseline,
            _ => return Err(invalid(HELP)),
        };
        if mode == Mode::Baseline && documents {
            return Err(invalid("純 GPU 基準已關閉文件快照，請移除 --documents。"));
        }
        if mode == Mode::Baseline && turn_order {
            return Err(invalid(
                "純 GPU 基準沿用原本的排隊方式，請移除 --turn-order。",
            ));
        }
        if mode == Mode::Ane && adapter.is_none() {
            return Err(invalid(
                "使用 NPU 需要 6/8-bit 模型和輸出層補丁，請選擇補丁或改用 GPU。",
            ));
        }
        let down = text("--ht35-down-tg")?.map(str::to_owned);
        if down
            .as_deref()
            .is_some_and(|s| mode == Mode::Baseline || !matches!(s, "64" | "128" | "256"))
        {
            return Err(invalid("請選擇 64、128 或 256，基準模式不開啟這項實驗。"));
        }
        let ht35 = text("--ht35")?.map(str::to_owned);
        if let Some(plan) = &ht35 {
            if mode != Mode::Ane || !ht35::valid(plan) {
                return Err(invalid(
                    "HT35 需要 --mode ane，請核對模式、容量、門檻與專家編號。",
                ));
            }
        }
        if (tail || wide) && (mode == Mode::Baseline || adapter.is_none()) {
            return Err(invalid("HT35 尾段需要混合精度權重和補丁，基準模式不啟用。"));
        }
        if skip_unused && (mode != Mode::Ane || ht35.is_some()) {
            return Err(invalid(
                "--ht35-skip-unused 僅供原有 ANE 長文預填使用，無法搭配 --ht35。",
            ));
        }
        let workers = text("--ht35-proj-workers")?.map(str::to_owned);
        if workers
            .as_deref()
            .is_some_and(|n| ht35.is_none() || !matches!(n, "1" | "2" | "3"))
        {
            return Err(invalid("請搭配 --ht35 並指定 1 至 3 條投影佇列。"));
        }
        if workers.is_none() && ht35.as_deref().is_some_and(|s| s.contains(',')) {
            return Err(invalid(
                "多層專家實驗請明確限制 Core ML 佇列，建議先用 --ht35-proj-workers 1。",
            ));
        }
        let context = match text("--context")?.unwrap_or("32768") {
            "32768" => 32768,
            "65536" => 65536,
            "131072" => 131072,
            "196608" => 196608,
            _ => return Err(invalid(HELP)),
        };
        let port = text("--port")?
            .unwrap_or("8089")
            .parse::<u16>()
            .ok()
            .filter(|&v| v >= 1024)
            .ok_or_else(|| invalid("連接埠必須為 1024 到 65535。"))?;
        Ok(Self {
            model,
            adapter,
            mode,
            context,
            port,
            documents,
            ht35,
            down,
            tail,
            wide,
            skip_unused,
            workers,
            turn_order,
        })
    }

    fn validate(&mut self) -> io::Result<()> {
        if !self.model.join("config.json").is_file()
            || !self.model.join("tokenizer.json").is_file()
            || !fs::read_dir(&self.model)?.flatten().any(|e| {
                let path = e.path();
                path.extension().is_some_and(|s| s == "safetensors") && path.is_file()
            })
        {
            return Err(invalid(
                "請選擇含 config.json、tokenizer.json 及 safetensors 權重的本機模型資料夾。",
            ));
        }
        self.model = self.model.canonicalize()?;
        if let Some(dir) = &mut self.adapter {
            if !dir.join("adapter_config.json").is_file()
                || !dir.join("adapter_model.safetensors").is_file()
            {
                return Err(invalid(
                    "請選擇含 adapter_config.json 和 adapter_model.safetensors 的 PEFT 資料夾。",
                ));
            }
            *dir = dir.canonicalize()?;
        }
        Ok(())
    }

    fn configure(&self, cmd: &mut Command, home: &Path) {
        // Do not inherit research flags, drafts, paths or an unrelated output adapter.
        cmd.env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
            .env("HOME", home)
            .env("TMPDIR", env::temp_dir())
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("LUNAMICA_LOCAL", "1")
            .env("LUNAMICA_QWEN4_TOOLS", "1")
            .env("LUNAMICA_TOOL_OPEN", "1")
            .env("LUNAMICA_REQUIRE_REPLY_ROOM", "1")
            .env("MOMETAL_NO_BINARCHIVE", "1")
            .env("MOMETAL_NO_TILE_CACHE", "1");
        if self.tail {
            cmd.env("LUNAMICA_HT35_TAIL", "1");
        }
        if self.wide {
            cmd.env("LUNAMICA_HT35_WIDE", "1");
        }
        if self.skip_unused {
            cmd.env("LUNAMICA_HT35_FINAL", "1");
        }
        if self.turn_order {
            cmd.env("LUNAMICA_TURN_ORDER", "1");
        }
        if let Some(w) = &self.workers {
            cmd.env("LUNAMICA_HT35_PROJ_WORKERS", w);
        }
        if let Some(tg) = &self.down {
            cmd.env("LUNAMICA_HT35_DOWN_TG", tg);
        }
        let baseline = self.mode == Mode::Baseline;
        configure(cmd, if baseline { Profile::Off } else { Profile::V5b });
        if !baseline {
            for name in [
                "BURST",
                "CHAT_PREFIX",
                "COLD_GUEST",
                "EARLY_CREDIT",
                "EDIT_PREFIX",
                "EXTRA_SHORT",
                "FAST_DECODE",
                "FAST_GDN",
                "FAST_HC",
                "FAST_HC_VEC",
                "FAST_HEAD",
                "FAST_MOE",
                "HC_TILE",
                "HOLD_PARKED",
                "INTERACTIVE",
                "KV_WINDOW",
                "LAST_LOAN",
                "LATE_SHORT8",
                "LONG_QUEUE",
                "MIXED_DRAIN",
                "MIXED_SPARE",
                "MIXED_TILE",
                "PROGRESS_YIELD",
                "PRUNE_CANCELLED",
                "Q8_PREFILL",
                "Q8_REG",
                "REPEAT_YIELD",
                "SHORT3",
                "TIMED_TEXT",
                "TOOL_PREFIX",
                "TOOL_SPAN",
                "TOOL_YIELD",
                "TRANSIENT_YIELD",
                "YIELD_PING",
            ] {
                cmd.env(format!("LUNAMICA_{name}"), "1");
            }
        }
        if self.documents {
            cmd.env("LUNAMICA_DOCUMENT_TAIL", "1")
                .env("LUNAMICA_DOCUMENT_PAIR", "1")
                .env("LUNAMICA_DOCUMENT_PARENTS", "1")
                .env("LUNAMICA_DOCUMENT_SLOTS", "4")
                .env("LUNAMICA_DOCUMENT_WAVE", "1");
            if self.mode == Mode::Ane {
                cmd.env("LUNAMICA_ANE_CONTINUATION", "3");
            }
        }
        if let Some(dir) = &self.adapter {
            cmd.env("LUNAMICA_OUTPUT_PEFT", dir);
        }
        cmd.arg("serve").arg(&self.model).args([
            "--model-name",
            "lunamica-qwen4",
            "--no-ane-share",
        ]);
        if self.mode == Mode::Ane {
            if let Some(plan) = &self.ht35 {
                cmd.env("LUNAMICA_HT35", plan);
            }
            // A stable directory per canonical path. The backend separately checks
            // the model fingerprint, layout, pack slots and digests before reuse.
            let id = self
                .model
                .as_os_str()
                .as_encoded_bytes()
                .iter()
                .fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ *b as u64).wrapping_mul(0x100000001b3)
                });
            let cache = home
                .join("Library/Caches/Lunamica")
                .join(format!("f16-256-{id:016x}"));
            cmd.env("LUNAMICA_MIXED_ANE", "1")
                .env("LUNAMICA_LOCAL_ANE_PID", std::process::id().to_string())
                .env("LUNAMICA_MIXED_ANE_SHARED", "1")
                .env("LUNAMICA_MIXED_ANE_LONG", "1")
                .arg("--ane-models")
                .arg(cache)
                .args(["--ane-tag", "f16", "--ane-rows", "256"]);
        } else {
            cmd.args(["--ane-models", "off"]);
        }
        cmd.args([
            "--no-loop",
            "--no-dflash",
            "--mtp",
            "off",
            "--no-pld",
            "--kv-bits",
            "16",
            "--effort",
            "none",
            "--no-keep-warm",
            "--max-seq",
        ])
        .arg(self.context.to_string())
        .args(["--host", "127.0.0.1", "--port"])
        .arg(self.port.to_string());
    }
}

fn supervise(cmd: &mut Command, workers: bool, parent: Option<OsString>) {
    if let Some(parent) = parent {
        cmd.env("LUNAMICA_APP_PARENT", parent);
    } else if workers {
        // exec preserves the PID. This opt-in belongs to one isolated
        // worker process only, never to the app or an embedded library.
        cmd.env("LUNAMICA_HT35_LOCAL_DEADLINE", "1").env(
            "LUNAMICA_HT35_LOCAL_DEADLINE_PID",
            std::process::id().to_string(),
        );
    }
}

pub(super) fn run(args: &[OsString]) -> io::Result<()> {
    if matches!(args, [s] if s == "--help" || s == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let mut local = Local::parse(args.iter().cloned())?;
    local.validate()?;
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_dir())
        .ok_or_else(|| invalid("找不到使用者家目錄。"))?;
    // macOS can return the path used for exec, including an external symlink.
    // Resolve it before locating either sibling in the movable app.
    let executable = env::current_exe()?.canonicalize()?;
    let mut cmd = Command::new(executable.with_file_name("mometal"));
    local.configure(&mut cmd, &home);
    // The GUI gives us its PID. The backend verifies direct parentage before
    // loading the model and watches that exact process for abnormal exit.
    supervise(
        &mut cmd,
        local.workers.is_some(),
        env::var_os("LUNAMICA_APP_PARENT"),
    );
    // Fail before allocating GPU memory. The server owns the definitive bind.
    let _port = TcpListener::bind(("127.0.0.1", local.port))
        .map_err(|_| invalid("本機連接埠已被使用，請選擇另一個連接埠。"))?;
    if local.mode == Mode::Ane {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(home.join("Library/Caches/Lunamica"))?;
    }
    if let Some(shaders) = executable
        .parent()
        .filter(|p| p.ends_with("MacOS"))
        .and_then(Path::parent)
        .map(|p| p.join("Resources/shaders"))
        .filter(|p| p.is_dir())
    {
        cmd.env("MOMETAL_SHADER_OVERRIDE_DIR", shaders);
    }
    // exec keeps a single PID throughout build, inference and shutdown.
    Err(cmd.exec())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(options: &[&str]) -> io::Result<Local> {
        Local::parse(options.iter().map(OsString::from))
    }
    fn options(input: &[&str]) -> (Vec<String>, BTreeMap<String, String>) {
        let mut cmd = Command::new("mometal");
        cmd.env("LUNAMICA_HT35_TAIL", "1")
            .env("LUNAMICA_LOCAL_ANE_PID", "inherited")
            .env("LUNAMICA_HT35_WIDE", "1")
            .env("LUNAMICA_HT35_FINAL", "1")
            .env("LUNAMICA_HT35_PROJ_WORKERS", "2")
            .env("LUNAMICA_HT35_DOWN_TG", "stale")
            .env("LUNAMICA_HT35", "stale")
            .env("LUNAMICA_MIXED_ANE", "stale")
            .env("LUNAMICA_OUTPUT_PEFT", "other");
        read(input)
            .unwrap()
            .configure(&mut cmd, Path::new("/test-user"));
        let args = cmd
            .get_args()
            .map(|s| s.to_str().unwrap().to_owned())
            .collect();
        let vars = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_str().unwrap().to_owned(),
                    v.unwrap().to_str().unwrap().to_owned(),
                )
            })
            .collect();
        (args, vars)
    }
    #[test]
    fn local_ane_watch_belongs_to_the_exec_process_only() {
        for mode in ["gpu", "baseline", "ane"] {
            let (_, env) = options(&["--model", "x", "--adapter", "b", "--mode", mode]);
            let pid = (mode == "ane").then(|| std::process::id().to_string());
            assert_eq!(env.get("LUNAMICA_LOCAL_ANE_PID"), pid.as_ref());
        }
    }
    #[test]
    fn opt_in_projection_limits_and_exact_tail() {
        let basic = ["--model", "x", "--adapter", "b", "--mode", "ane"];
        let mut conf = basic.to_vec();
        let (_, env) = options(&basic);
        assert!(!env.contains_key("LUNAMICA_HT35_WIDE"));
        conf.push("--ht35-wide");
        let (_, env) = options(&conf);
        assert_eq!(env["LUNAMICA_HT35_WIDE"], "1");
        assert!(!env.contains_key("LUNAMICA_HT35_TAIL"));
        conf.push("--ht35-wide");
        assert!(read(&conf).is_err());
        assert!(read(&["--model", "x", "--ht35-wide"]).is_err());
        let mut conf = basic.to_vec();
        let (_, v) = options(&conf);
        assert!(
            !v.contains_key("LUNAMICA_HT35_TAIL") && !v.contains_key("LUNAMICA_HT35_PROJ_WORKERS")
        );
        conf.push("--ht35-tail");
        let (_, v) = options(&conf);
        assert_eq!(v["LUNAMICA_HT35_TAIL"], "1");
        conf.extend(["--ht35-proj-workers", "2"]);
        assert!(read(&conf).is_err());
        conf.extend(["--ht35", "split/2048/128/6:35"]);
        let (_, v) = options(&conf);
        assert_eq!(v["LUNAMICA_HT35_PROJ_WORKERS"], "2");
        conf[8] = "4";
        assert!(read(&conf).is_err());
        assert!(read(&["--model", "x", "--mode", "baseline", "--ht35-tail"]).is_err());
        assert!(read(&["--model", "x", "--ht35-tail"]).is_err());
        assert!(read(&[
            "--model",
            "x",
            "--adapter",
            "p",
            "--ht35-tail",
            "--ht35-tail"
        ])
        .is_err());
    }

    #[test]
    fn never_implicitly_omit_terminal_ffns() {
        let base = ["--model", "x", "--adapter", "b", "--mode", "ane"];
        assert!(!options(&base).1.contains_key("LUNAMICA_HT35_FINAL"));
        let mut args = base.to_vec();
        args.push("--ht35-skip-unused");
        assert_eq!(options(&args).1["LUNAMICA_HT35_FINAL"], "1");
        args.extend(["--ht35", "census"]);
        assert!(read(&args).is_err());
        args.truncate(7);
        args[5] = "gpu";
        assert!(read(&args).is_err());
    }

    #[test]
    fn stop_policy_is_local_worker_only() {
        for (workers, app) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut cmd = Command::new("mometal");
            cmd.env("LUNAMICA_HT35_LOCAL_DEADLINE", "1")
                .env("LUNAMICA_HT35_LOCAL_DEADLINE_PID", "123");
            read(&["--model", "x"])
                .unwrap()
                .configure(&mut cmd, Path::new("/test-user"));
            supervise(&mut cmd, workers, app.then(|| OsString::from("47")));
            let env: BTreeMap<_, _> = cmd
                .get_envs()
                .map(|(k, v)| (k.to_str().unwrap(), v.unwrap().to_str().unwrap()))
                .collect();
            assert_eq!(env.contains_key("LUNAMICA_APP_PARENT"), app);
            assert_eq!(
                env.contains_key("LUNAMICA_HT35_LOCAL_DEADLINE"),
                workers && !app
            );
            if workers && !app {
                assert_eq!(env["LUNAMICA_HT35_LOCAL_DEADLINE"], "1");
                assert_eq!(
                    env["LUNAMICA_HT35_LOCAL_DEADLINE_PID"],
                    std::process::id().to_string()
                );
            } else {
                assert!(!env.contains_key("LUNAMICA_HT35_LOCAL_DEADLINE_PID"));
            }
        }
    }

    #[test]
    fn several_routed_packs_require_explicit_bounded_execution() {
        for plan in ["shadow/256/32/0:104,8:67", "split/512/32/14:128,0:30"] {
            let base = [
                "--model",
                "x",
                "--adapter",
                "b",
                "--mode",
                "ane",
                "--ht35",
                plan,
            ];
            assert!(read(&base).is_err());
            for width in ["1", "2", "3"] {
                let mut args = base.to_vec();
                args.extend(["--ht35-proj-workers", width]);
                let (_, values) = options(&args);
                assert_eq!(values["LUNAMICA_HT35_PROJ_WORKERS"], width);
            }
        }
    }

    #[test]
    fn decode_geometry_is_opt_in() {
        let (_, v) = options(&["--model", "x", "--ht35-down-tg", "256"]);
        assert_eq!(v["LUNAMICA_HT35_DOWN_TG"], "256");
        let (_, v) = options(&["--model", "x"]);
        assert!(!v.contains_key("LUNAMICA_HT35_DOWN_TG"));
        for t in ["-1", "32", "192", "512"] {
            assert!(read(&["--model", "x", "--ht35-down-tg", t]).is_err());
        }
        assert!(read(&[
            "--model",
            "x",
            "--ht35-down-tg",
            "128",
            "--mode",
            "baseline"
        ])
        .is_err());
    }
    #[test]
    fn ht35_requires_explicit_ane_and_valid_routes() {
        let flags = [
            "--model",
            "x",
            "--adapter",
            "a",
            "--mode",
            "ane",
            "--ht35",
            "split/128/32/3:41",
        ];
        let (_, vars) = options(&flags);
        assert_eq!(vars["LUNAMICA_HT35"], "split/128/32/3:41");
        assert!(read(&["--model", "x", "--ht35", "census"]).is_err());
        for spec in [
            "",
            "split/32/2/2:3",
            "split/128/0/3:4",
            "split/128/1/1:256",
            "shadow/128/1/1:3,1:6",
            "split/128/1/40:0",
            "split/128/1/1:1,",
        ] {
            let mut args = flags;
            args[7] = spec;
            assert!(read(&args).is_err(), "{spec}");
        }
        let mut args = flags;
        args[7] = "census";
        assert!(read(&args).is_ok());
        let (_, off) = options(&flags[..6]);
        assert!(!off.contains_key("LUNAMICA_HT35"));
    }
    #[test]
    fn local_only() {
        let (a, e) = options(&["--model", "/資料 夾/6bit"]);
        assert_eq!(a[1], "/資料 夾/6bit");
        assert!(a.ends_with(&[
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "8089".into()
        ]));
        assert!(a.windows(2).any(|w| w == ["--max-seq", "32768"]));
        assert!(!e.contains_key("LUNAMICA_MIXED_ANE") && !e.contains_key("LUNAMICA_OUTPUT_PEFT"));
        assert_eq!(e["LUNAMICA_QWEN4_TOOLS"], "1");
        assert_eq!(e["LUNAMICA_TOOL_OPEN"], "1");
        assert_eq!(e["LUNAMICA_INTERACTIVE"], "1");
        assert!(a.windows(2).any(|w| w == ["--ane-models", "off"]));
    }
    #[test]
    fn fail_closed() {
        for flags in [
            &[][..],
            &["--model"],
            &["--model", "x", "--mode", "ane"],
            &["--model", "x", "--host", "0.0.0.0"],
            &["--model", "x", "--port", "80"],
            &["--model", "x", "--port", "65536"],
            &["--model", "x", "--context", "1024"],
            &["--model", "x", "--mode", "auto"],
            &["--model", "x", "--documents", "--documents"],
            &["--model", "x", "--mode", "baseline", "--documents"],
            &["--model", "x", "--model", "y"],
            &["--model", "x", "--adapter", ""],
        ] {
            assert!(read(flags).is_err(), "{flags:?}");
        }
    }
    #[test]
    fn four_documents_are_explicit() {
        let (_, default) = options(&["--model", "x"]);
        assert!(!default.contains_key("LUNAMICA_DOCUMENT_WAVE"));
        for mode in ["gpu", "ane"] {
            let (_, e) = options(&[
                "--documents",
                "--model",
                "x",
                "--mode",
                mode,
                "--adapter",
                "/adapter",
            ]);
            assert_eq!(e["LUNAMICA_DOCUMENT_SLOTS"], "4");
            for key in ["TAIL", "PAIR", "PARENTS", "WAVE"] {
                assert_eq!(e[&format!("LUNAMICA_DOCUMENT_{key}")], "1");
            }
            assert_eq!(
                e.get("LUNAMICA_ANE_CONTINUATION").map(String::as_str),
                if mode == "ane" { Some("3") } else { None }
            );
        }
    }

    #[test]
    fn arrival_order_is_explicit() {
        for mode in ["gpu", "ane"] {
            let base = ["--model", "x", "--adapter", "b", "--mode", mode];
            let (_, env) = options(&base);
            assert!(!env.contains_key("LUNAMICA_TURN_ORDER"));
            let mut asked = base.to_vec();
            asked.push("--turn-order");
            let (_, env) = options(&asked);
            assert_eq!(env["LUNAMICA_TURN_ORDER"], "1");
            asked.push("--turn-order");
            assert!(read(&asked).is_err());
        }
        assert!(read(&["--model", "x", "--mode", "baseline", "--turn-order"]).is_err());
    }

    #[test]
    fn rollback_keeps_precision_and_correction() {
        for mode in ["ane", "baseline"] {
            let (a, e) = options(&[
                "--model",
                "x",
                "--adapter",
                "/修正",
                "--mode",
                mode,
                "--context",
                "196608",
            ]);
            assert_eq!(e["LUNAMICA_OUTPUT_PEFT"], "/修正");
            assert!(a.windows(2).any(|w| w == ["--kv-bits", "16"]));
            assert_eq!(e.contains_key("LUNAMICA_MIXED_ANE"), mode == "ane");
            assert_eq!(e.contains_key("LUNAMICA_FAST_HEAD"), mode == "ane");
            assert_eq!(e["MM_NIGHT_SHARED"], if mode == "ane" { "1" } else { "0" });
        }
    }
}
