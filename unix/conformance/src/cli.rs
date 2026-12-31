//! Command-line argument parsing for the conformance runner.

use std::path::PathBuf;

use crate::model::{Arch, ShaderLanguage, Subtest, Variant};

/// Parsed invocation options.
#[derive(Debug)]
pub struct Config {
    /// `--update-baseline`: record a fresh baseline instead of diffing.
    pub update: bool,
    /// `--wine`: the Wine loader to spawn the test binary with.
    pub wine: PathBuf,
    /// `--wineserver`: the `wineserver` of the install `--wine` comes from.
    ///
    /// Optional, and used for one thing: a subtest that runs out of its budget
    /// has the server of its prefix sampled beside it. Without it that sample
    /// says no server was named instead of holding the server's stacks.
    pub wineserver: Option<PathBuf>,
    /// `--exe`: the `d3d9_test.exe` to run.
    pub exe: PathBuf,
    /// `--exe8`: the `d3d8_test.exe` to run beside it, on the unscaled i686 leg.
    ///
    /// `None` runs no `d3d8-*` subtest; `d3d8.dll` is built for i686 alone.
    pub exe8: Option<PathBuf>,
    /// `--tests-wine-version <version>`: the Wine version `exe` was built from.
    ///
    /// The baseline's `# Wine:` header records the version of the tests, not of
    /// the Wine that runs them: one build of the tests runs under every Wine,
    /// and their `file:line` sites move with their version. `None` when the
    /// caller cannot tell, which skips the comparison and keeps the header on a
    /// re-record.
    pub tests_wine_version: Option<String>,
    /// `--tests-release <tag>`: the Mach9 release whose tests the caller pins.
    ///
    /// Named in the message a gating run stops with when the tests' version
    /// differs from the baseline's header; it decides nothing.
    pub tests_release: Option<String>,
    /// `--arch`: the arch of the test binary `exe`, i.e. the label results record under.
    pub arch: Arch,
    /// `--variant`: which configuration the run is measured under.
    ///
    /// `native` (the default) runs against the device's own capabilities;
    /// `scale` runs at a reduced `render.scale` and records under a separate
    /// baseline leg.
    pub variant: Variant,
    /// `--shader-language <msl|air>`: the `shader.language` the subtests run under.
    ///
    /// `None` leaves the layer's default. The run compares with the entries of
    /// its leg either way, and a re-record takes no language, so that the
    /// baseline always holds what the default reads.
    pub shader_language: Option<ShaderLanguage>,
    /// `--assets`: the directory holding `baseline.txt` / `CONFORMANCE.md`.
    ///
    /// `None` means "use the crate directory" (resolved by the caller).
    pub assets: Option<PathBuf>,
    /// `--only <subtest>`: restrict the run to one subtest (`None` = every one the leg runs).
    pub only: Option<Subtest>,
    /// `--repeat <N>`: run each selected subtest N times.
    ///
    /// Prints a flap report instead of diffing. `1` (the default) keeps the
    /// normal gate.
    pub repeat: u32,
    /// `--log <filter>`: the `RUST_LOG` the test processes run under.
    ///
    /// `off` (the default) for a gating run, whose measurement is the counts.
    /// A repeat run raises it so the process's log file says what the layer
    /// did before a process ended without its summary.
    pub log: String,
}

impl Config {
    /// Whether this run diffs against the baseline, and so has to run its tests.
    ///
    /// A re-record takes any tests and a repeat run diffs nothing, so neither
    /// holds the tests' version against the baseline's header.
    #[must_use]
    pub const fn is_gating_run(&self) -> bool {
        !self.update && self.repeat == 1
    }
}

/// Parse CLI args (excluding `argv[0]`).
///
/// Recognised flags: `--update-baseline`, `--wine <path>`, `--wineserver
/// <path>`, `--exe <path>`, `--exe8 <path>`, `--tests-wine-version <version>`, `--tests-release
/// <tag>`, `--arch <arch>`, `--variant <native|scale>`, `--shader-language <msl|air>`,
/// `--assets <dir>`, `--only <subtest>`, `--repeat <N>`, `--log <filter>`.
/// `--wine`, `--exe` and `--arch` are mandatory: the runner resolves no paths of
/// its own, so the caller (the Makefile) owns every Wine location. One
/// invocation runs one test binary, which is what lets a 32-bit and a 64-bit CI
/// job be two independent processes. `--variant` defaults to `native` and
/// `--assets` to the crate directory. `--only`/`--repeat>1` are mutually exclusive with
/// `--update-baseline` (a filtered re-baseline would drop the unselected
/// subtests from `baseline.txt`), and so is `--shader-language`.
///
/// # Errors
///
/// Returns a message on an unknown flag, a flag missing or mis-parsing its
/// value, a missing mandatory flag, or a filter or a shader language combined
/// with `--update-baseline`.
pub fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Config, String> {
    let mut update = false;
    let mut wine: Option<PathBuf> = None;
    let mut wineserver: Option<PathBuf> = None;
    let mut exe: Option<PathBuf> = None;
    let mut exe8: Option<PathBuf> = None;
    let mut tests_wine_version: Option<String> = None;
    let mut tests_release: Option<String> = None;
    let mut arch: Option<Arch> = None;
    let mut variant = Variant::Native;
    let mut shader_language: Option<ShaderLanguage> = None;
    let mut assets: Option<PathBuf> = None;
    let mut only: Option<Subtest> = None;
    let mut repeat: u32 = 1;
    let mut log = "off".to_owned();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--update-baseline" => update = true,
            "--wine" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--wine needs a path".to_owned())?;
                wine = Some(PathBuf::from(value));
            }
            "--wineserver" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--wineserver needs a path".to_owned())?;
                wineserver = Some(PathBuf::from(value));
            }
            "--exe" => {
                let value = args.next().ok_or_else(|| "--exe needs a path".to_owned())?;
                exe = Some(PathBuf::from(value));
            }
            "--exe8" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--exe8 needs a path".to_owned())?;
                exe8 = Some(PathBuf::from(value));
            }
            "--tests-wine-version" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--tests-wine-version needs a version".to_owned())?;
                tests_wine_version = Some(value);
            }
            "--tests-release" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--tests-release needs a release tag".to_owned())?;
                tests_release = Some(value);
            }
            "--arch" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--arch needs an arch".to_owned())?;
                arch = Some(value.parse::<Arch>()?);
            }
            "--variant" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--variant needs native|scale".to_owned())?;
                variant = value.parse::<Variant>()?;
            }
            "--shader-language" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--shader-language needs msl|air".to_owned())?;
                shader_language = Some(value.parse::<ShaderLanguage>()?);
            }
            "--assets" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--assets needs a path".to_owned())?;
                assets = Some(PathBuf::from(value));
            }
            "--only" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--only needs a subtest".to_owned())?;
                only = Some(value.parse::<Subtest>()?);
            }
            "--repeat" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--repeat needs a count".to_owned())?;
                repeat = value
                    .parse::<u32>()
                    .map_err(|_| format!("--repeat not an integer: {value:?}"))?;
                if repeat == 0 {
                    return Err("--repeat must be >= 1".to_owned());
                }
            }
            "--log" => {
                log = args
                    .next()
                    .ok_or_else(|| "--log needs a RUST_LOG filter".to_owned())?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if update && (only.is_some() || repeat > 1) {
        return Err("--update-baseline cannot be combined with --only/--repeat \
             (a filtered re-baseline would drop the unselected entries)"
            .to_owned());
    }
    if update && shader_language.is_some() {
        return Err(
            "--update-baseline cannot be combined with --shader-language \
             (the baseline holds what the default language reads)"
                .to_owned(),
        );
    }
    let wine = wine.ok_or_else(|| "missing --wine <path to the wine loader>".to_owned())?;
    let exe = exe.ok_or_else(|| "missing --exe <path to d3d9_test.exe>".to_owned())?;
    let arch = arch.ok_or_else(|| "missing --arch <i686|x86_64>".to_owned())?;
    Ok(Config {
        update,
        wine,
        wineserver,
        exe,
        exe8,
        tests_wine_version,
        tests_release,
        arch,
        variant,
        shader_language,
        assets,
        only,
        repeat,
        log,
    })
}

#[cfg(test)]
mod tests;
