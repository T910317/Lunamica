//! Launch the adjacent backend with a deterministic policy profile.
mod local;
use std::{
    env,
    ffi::OsString,
    io,
    os::unix::process::CommandExt,
    process::{Command, ExitCode},
};

const HELP: &str = "Lunamica — Apple Silicon research runtime
  lunamica [--profile v5b|dual8|off] serve MODEL [OPTIONS]
  lunamica [--profile v5b|dual8|off] <mometal command> [OPTIONS]
  lunamica inspect MODEL  (metadata only, local_candidate is a preliminary match)
  lunamica local --help  (Qwen4 MoE only, GPU or experimental NPU)
  lunamica --version

v5b (default) uses shared prefixes, short-request handoff and adaptive speculation.
dual8 additionally enables the two experimental queue checkpoints.
off disables the research features. Use the adjacent mometal for raw controls.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    V5b,
    Dual8,
    Off,
}
fn parse(mut args: impl Iterator<Item = OsString>) -> io::Result<(Profile, Vec<OsString>)> {
    let mut profile = Profile::V5b;
    let mut first = args.next();
    if first.as_deref() == Some("--profile".as_ref()) {
        profile = match args.next().as_deref().and_then(|s| s.to_str()) {
            Some("v5b") => Profile::V5b,
            Some("dual8") => Profile::Dual8,
            Some("off") => Profile::Off,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected v5b, dual8 or off",
                ))
            }
        };
        first = args.next();
    }
    Ok((profile, first.into_iter().chain(args).collect()))
}
fn configure(cmd: &mut Command, profile: Profile) {
    for key in [
        "SHARED", "LATE", "AUTO", "YIELD", "BOTH", "REPLAY", "ANCHOR", "FAST", "SECOND",
    ] {
        let on = match key {
            "REPLAY" | "ANCHOR" => false,
            "FAST" | "SECOND" => profile == Profile::Dual8,
            _ => profile != Profile::Off,
        };
        cmd.env(format!("MM_NIGHT_{key}"), if on { "1" } else { "0" });
    }
    cmd.env("MM_NIGHT_FAST_ROWS", "2304");
}
fn run() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if matches!(args.first(), Some(s) if s == "local") {
        return local::run(&args[1..]);
    }
    let (profile, args) = parse(args.into_iter())?;
    match args.first().and_then(|s| s.to_str()) {
        Some("--version" | "-V") => {
            println!("Lunamica {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("--help" | "-h") | None => {
            println!("{HELP}");
            return Ok(());
        }
        _ => {}
    }
    let mut cmd = Command::new(
        env::current_exe()?
            .canonicalize()?
            .with_file_name("mometal"),
    );
    configure(&mut cmd, profile);
    Err(cmd.args(args).exec())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("lunamica: {e}");
            ExitCode::FAILURE
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flags_and_args() {
        for (name, p, shared, fast) in [
            ("off", Profile::Off, "0", "0"),
            ("dual8", Profile::Dual8, "1", "1"),
            ("v5b", Profile::V5b, "1", "0"),
        ] {
            let (profile, args) = parse(
                ["--profile", name, "serve", "model dir"]
                    .into_iter()
                    .map(OsString::from),
            )
            .unwrap();
            assert_eq!(profile, p);
            assert_eq!(args, vec!["serve", "model dir"]);
            let mut cmd = Command::new("backend");
            configure(&mut cmd, p);
            let vars: std::collections::HashMap<_, _> = cmd
                .get_envs()
                .map(|(k, v)| (k.to_str().unwrap(), v.unwrap().to_str().unwrap()))
                .collect();
            assert_eq!(vars["MM_NIGHT_SHARED"], shared);
            assert_eq!(vars["MM_NIGHT_FAST"], fast);
            assert_eq!(vars["MM_NIGHT_SECOND"], fast);
        }
        assert!(parse(["--profile", "bogus"].into_iter().map(OsString::from)).is_err());
    }
}
