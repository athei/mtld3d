//! Data model for the conformance baseline plus its text (de)serializer.
//!
//! The on-disk `baseline.txt` is the single source of truth for *which* Wine
//! `d3d9_test.exe` and `d3d8_test.exe` assertions fail (per `file:line`, with
//! a hit count) and how often. *Why* a site fails (its classification)
//! lives with the rationale prose in CONFORMANCE.md and is loaded by
//! [`crate::triage`]; keeping the two concerns in separate files means the
//! machine can freely rewrite counts on a re-baseline without ever touching
//! human prose. The format is deliberately a hand-parsed, diff-friendly text
//! file; [`Baseline::to_text`] gives the exact shape.

use std::{
    collections::BTreeMap,
    fmt::{self, Write as _},
    str::FromStr,
};

/// The test binaries the suite runs, in baseline-output order.
///
/// Each is named after its test binary and runs against one build under the
/// arm64 Wine. `I686` is the i386 binary against the i686 build, run through
/// the Wine's x86 translator, which moves counts of its own. `X86_64` is the
/// `x86_64` binary against the ARM64X build, which the arm64 Wine loads into
/// an x64 process.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Arch {
    I686,
    X86_64,
}

/// Which configuration the run was measured under, in baseline-output order.
///
/// `Native` runs against the device's own capabilities; `Scale` rasterizes
/// every frame at 75% of the resolution D3D9 reports and lets `MetalFX`
/// resolve it back up, so the suite reads the resample a reduced
/// `render.scale` rides.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Variant {
    Native,
    Scale,
}

/// The language a run builds the shaders in, `shader.language` of `mtld3d.conf`.
///
/// It is not part of a [`Leg`]: the language must not change a result, so a
/// run in either one compares with the same baseline entries.
#[derive(PartialEq, Eq, Debug)]
pub enum ShaderLanguage {
    Msl,
    Air,
}

/// One runner process's identity: architecture and configuration.
///
/// The baseline is keyed by leg and subtest, so a measurement at the reduced
/// render scale never overwrites the native one for the same architecture.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Leg {
    pub arch: Arch,
    pub variant: Variant,
}

/// The subtests, in baseline-output order.
///
/// The four of `d3d9_test.exe` come first, then the three of `d3d8_test.exe`.
/// The `d3d8_test.exe` ones run on the unscaled i686 leg alone
/// ([`Leg::runs`]), and only when the caller hands that binary in.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Subtest {
    Device,
    Visual,
    Stateblock,
    D3d9Ex,
    D3d8Device,
    D3d8Visual,
    D3d8Stateblock,
}

/// A single failing assertion location, e.g. `device.c:792`.
///
/// `file` keeps its source extension (`device.c`); `line` is the source line.
/// A `d3d8_test.exe` site's file carries the `d3d8/` prefix
/// (`d3d8/device.c`), since its sources share their names with
/// `d3d9_test.exe`'s.
/// `(file, line)` is the stable identity of a Wine test failure — the message
/// text varies with runtime values, the location does not.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub struct Site {
    pub file: String,
    pub line: u32,
}

/// The recorded baseline for one `(leg, subtest)`.
///
/// The crash bit plus every failing site's hit count. Counts only — the
/// classification for a site lives in CONFORMANCE.md's per-cluster section
/// (see [`crate::triage`]), so each datum has exactly one authoritative home:
/// machine-recorded counts here, human-assigned classes with their rationale
/// prose there.
#[derive(PartialEq, Eq, Debug, Default)]
pub struct SubtestBaseline {
    pub crash: bool,
    pub sites: BTreeMap<Site, u32>,
}

/// The full checked-in baseline.
///
/// The Wine version it was taken against plus one [`SubtestBaseline`] per
/// `(leg, subtest)`.
#[derive(PartialEq, Eq, Debug, Default)]
pub struct Baseline {
    pub wine_version: String,
    pub entries: BTreeMap<(Leg, Subtest), SubtestBaseline>,
}

/// A fresh run's result for one `(leg, subtest)`.
///
/// The crash bit plus the per-site hit counts, before any classification is
/// assigned.
#[derive(PartialEq, Eq, Debug, Default)]
pub struct SubtestResult {
    pub crash: bool,
    pub sites: BTreeMap<Site, u32>,
    /// First Rust panic surfaced in the captured output.
    ///
    /// Formatted `panicked at <file>:<line> — <message>`, or `None` if the
    /// crash was not a panic.
    ///
    /// A panic on a worker thread aborts the whole `d3d9_test.exe` process,
    /// and our crash handler then prints a *misleading* `FATAL: SIGSEGV in
    /// wine` banner on top of the abort — so without lifting the panic line
    /// out of the noise the gate would report only an opaque "subtest
    /// crashed". Carrying the panic location turns a flaky abort into a
    /// pinpointed `file:line`.
    pub panic: Option<String>,
    /// Per-site count of assertions Wine itself wrapped in its `flaky` macro.
    ///
    /// Printed as `<file>.c:<line>: Test marked flaky: …`. These are kept
    /// *separate* from `sites` — they never gate (the upstream test author
    /// already declared them non-deterministic) — but recording them gives the
    /// repeat-mode flap report visibility into upstream-flagged jitter
    /// alongside our own.
    pub flaky_marked: BTreeMap<Site, u32>,
    /// Per-site count of assertions inside a Wine `todo` block.
    ///
    /// Printed as `Test marked todo:` — expected-to-fail-on-Wine markers. Like
    /// `flaky_marked`, kept out of `sites` and non-gating; recorded only for
    /// report visibility.
    pub todo_marked: BTreeMap<Site, u32>,
    /// Assertions bypassed by a recognized upstream skip, with the full skip line as evidence.
    pub skipped: BTreeMap<Site, String>,
}

impl SubtestResult {
    /// The result with `prefix` before the file of every site it names.
    ///
    /// A `d3d8_test.exe` subtest's sites take `d3d8/` ([`Subtest::site_prefix`])
    /// so they never meet `d3d9_test.exe`'s, whose sources share their names.
    #[must_use]
    pub fn with_site_prefix(self, prefix: &str) -> Self {
        if prefix.is_empty() {
            return self;
        }
        let prefixed = |site: Site| Site {
            file: format!("{prefix}{}", site.file),
            line: site.line,
        };
        Self {
            crash: self.crash,
            sites: self
                .sites
                .into_iter()
                .map(|(s, n)| (prefixed(s), n))
                .collect(),
            panic: self.panic,
            flaky_marked: self
                .flaky_marked
                .into_iter()
                .map(|(s, n)| (prefixed(s), n))
                .collect(),
            todo_marked: self
                .todo_marked
                .into_iter()
                .map(|(s, n)| (prefixed(s), n))
                .collect(),
            skipped: self
                .skipped
                .into_iter()
                .map(|(s, why)| (prefixed(s), why))
                .collect(),
        }
    }

    /// Evidence that an absent assertion was skipped in a completed subtest.
    ///
    /// A crash cannot excuse a missing failure, and an observed failure takes
    /// precedence over a skip marker in the same output.
    #[must_use]
    pub fn skipped_reason(&self, site: &Site) -> Option<&str> {
        if self.crash || self.sites.contains_key(site) {
            return None;
        }
        self.skipped.get(site).map(String::as_str)
    }
}

impl Variant {
    /// The `MTLD3D_CONFIG` entries the variant adds to the runner's pinned set.
    ///
    /// Empty for `Native`. `Scale` sets the one `render.scale` the
    /// end-to-end suite's scaled leg runs at, so the two legs read the same
    /// frame shape.
    #[must_use]
    pub const fn config_entries(self) -> &'static str {
        match self {
            Self::Native => "",
            Self::Scale => ";render.scale=0.75",
        }
    }
}

impl Leg {
    /// Every leg, in baseline-output order: every variant of each architecture.
    pub const ALL: [Self; 4] = [
        Self {
            arch: Arch::I686,
            variant: Variant::Native,
        },
        Self {
            arch: Arch::I686,
            variant: Variant::Scale,
        },
        Self {
            arch: Arch::X86_64,
            variant: Variant::Native,
        },
        Self {
            arch: Arch::X86_64,
            variant: Variant::Scale,
        },
    ];

    /// Whether the leg runs `subtest`.
    ///
    /// Every leg runs the d3d9 subtests. Only the unscaled i686 leg runs the
    /// `d3d8-*` ones: `d3d8.dll` is built for i686 alone, and it draws through
    /// the D3D9 device, whose own scaled leg already covers the scaled
    /// coordinate space.
    #[must_use]
    pub const fn runs(self, subtest: Subtest) -> bool {
        !subtest.is_d3d8() || matches!((self.arch, self.variant), (Arch::I686, Variant::Native))
    }
}

impl Subtest {
    /// Every subtest, in baseline-output order.
    pub const ALL: [Self; 7] = [
        Self::Device,
        Self::Visual,
        Self::Stateblock,
        Self::D3d9Ex,
        Self::D3d8Device,
        Self::D3d8Visual,
        Self::D3d8Stateblock,
    ];

    /// The argument passed to the test binary to select this subtest.
    #[must_use]
    pub const fn arg(self) -> &'static str {
        match self {
            Self::Device | Self::D3d8Device => "device",
            Self::Visual | Self::D3d8Visual => "visual",
            Self::Stateblock | Self::D3d8Stateblock => "stateblock",
            Self::D3d9Ex => "d3d9ex",
        }
    }

    /// Whether the subtest is one of `d3d8_test.exe`'s.
    #[must_use]
    pub const fn is_d3d8(self) -> bool {
        matches!(
            self,
            Self::D3d8Device | Self::D3d8Visual | Self::D3d8Stateblock
        )
    }

    /// The name the baseline and the reports give the subtest.
    ///
    /// Its argument, with `d3d8-` before a `d3d8_test.exe` one's.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::D3d8Device => "d3d8-device",
            Self::D3d8Visual => "d3d8-visual",
            Self::D3d8Stateblock => "d3d8-stateblock",
            _ => self.arg(),
        }
    }

    /// What goes before the file of each of the subtest's sites: `d3d8/` for a `d3d8_test.exe` one.
    #[must_use]
    pub const fn site_prefix(self) -> &'static str {
        if self.is_d3d8() { "d3d8/" } else { "" }
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::I686 => "i686",
            Self::X86_64 => "x86_64",
        })
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Native => "native",
            Self::Scale => "scale",
        })
    }
}

impl fmt::Display for ShaderLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Msl => "msl",
            Self::Air => "air",
        })
    }
}

/// `x86_64` for the native leg, `x86_64+scale` for the scaled one.
///
/// The native form is the bare architecture, so the common leg needs no suffix.
impl fmt::Display for Leg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.arch)?;
        if self.variant != Variant::Native {
            write!(f, "+{}", self.variant)?;
        }
        Ok(())
    }
}

impl fmt::Display for Subtest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl fmt::Display for Site {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.file, self.line)
    }
}

impl FromStr for Arch {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "i686" => Ok(Self::I686),
            "x86_64" => Ok(Self::X86_64),
            other => Err(format!("unknown arch {other:?}")),
        }
    }
}

impl FromStr for Variant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "native" => Ok(Self::Native),
            "scale" => Ok(Self::Scale),
            other => Err(format!("unknown variant {other:?}")),
        }
    }
}

impl FromStr for ShaderLanguage {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "msl" => Ok(Self::Msl),
            "air" => Ok(Self::Air),
            other => Err(format!("unknown shader language {other:?}")),
        }
    }
}

impl FromStr for Leg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (arch, variant) = match s.split_once('+') {
            Some((arch, variant)) => (arch.parse::<Arch>()?, variant.parse::<Variant>()?),
            None => (s.parse::<Arch>()?, Variant::Native),
        };
        Ok(Self { arch, variant })
    }
}

impl FromStr for Subtest {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "device" => Ok(Self::Device),
            "visual" => Ok(Self::Visual),
            "stateblock" => Ok(Self::Stateblock),
            "d3d9ex" => Ok(Self::D3d9Ex),
            "d3d8-device" => Ok(Self::D3d8Device),
            "d3d8-visual" => Ok(Self::D3d8Visual),
            "d3d8-stateblock" => Ok(Self::D3d8Stateblock),
            other => Err(format!("unknown subtest {other:?}")),
        }
    }
}

impl Baseline {
    /// Serialize to the on-disk text format.
    ///
    /// Output is deterministic: the `BTreeMap`s iterate in `Leg`/`Subtest`
    /// declaration order and sites sort by `(file, line)`, so re-serializing an
    /// unchanged model is byte-identical.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str("# mtld3d d3d9 conformance baseline — per-site failure counts.\n");
        let _ = writeln!(out, "# Wine: {}", self.wine_version);
        out.push_str(
            "# Regenerate with 'make conformance-baseline'. Classifications + triage prose\n",
        );
        out.push_str(
            "# live in CONFORMANCE.md ('Per-cluster classification'); a runner unit test\n",
        );
        out.push_str("# keeps the two files covering the same sites.\n");
        out.push_str("# Format: \"[leg/subtest] crash=<0|1>\" header, then indented\n");
        out.push_str("#         \"  <file>.c:<line> count=<n>\". A leg of the form\n");
        out.push_str("#         \"<arch>+scale\" is the run at render.scale = 0.75.\n");
        out.push('\n');
        for (&(leg, subtest), sub) in &self.entries {
            let _ = writeln!(out, "[{leg}/{subtest}] crash={}", u8::from(sub.crash));
            for (site, count) in &sub.sites {
                let _ = writeln!(out, "  {site} count={count}");
            }
        }
        out
    }

    /// Parse the on-disk text format.
    ///
    /// # Errors
    ///
    /// Returns a `baseline:<line>: …` message on a malformed header, a site line
    /// before any header, an unparseable leg/subtest/count, or a line that is
    /// neither a comment, a header, nor an indented site.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut baseline = Self::default();
        let mut current: Option<(Leg, Subtest)> = None;
        for (idx, raw) in text.lines().enumerate() {
            let lineno = idx + 1;
            if raw.trim().is_empty() {
                continue;
            }
            if let Some(rest) = raw.strip_prefix('#') {
                if let Some(ver) = rest.trim_start().strip_prefix("Wine:") {
                    ver.trim().clone_into(&mut baseline.wine_version);
                }
                continue;
            }
            if raw.starts_with('[') {
                let (key, sub) =
                    parse_header(raw).map_err(|e| format!("baseline:{lineno}: {e}"))?;
                baseline.entries.insert(key, sub);
                current = Some(key);
                continue;
            }
            if raw.starts_with([' ', '\t']) {
                let key = current
                    .ok_or_else(|| format!("baseline:{lineno}: site line before any header"))?;
                let (site, entry) =
                    parse_site(raw.trim()).map_err(|e| format!("baseline:{lineno}: {e}"))?;
                baseline
                    .entries
                    .get_mut(&key)
                    .expect("current key was inserted when the header was parsed")
                    .sites
                    .insert(site, entry);
                continue;
            }
            return Err(format!("baseline:{lineno}: unexpected line {raw:?}"));
        }
        Ok(baseline)
    }
}

fn parse_header(line: &str) -> Result<((Leg, Subtest), SubtestBaseline), String> {
    let close = line
        .find(']')
        .ok_or_else(|| format!("malformed header (no ']'): {line:?}"))?;
    let inside = &line[1..close];
    let (leg_str, subtest_str) = inside
        .split_once('/')
        .ok_or_else(|| format!("malformed header (no '/'): {line:?}"))?;
    let leg = leg_str.parse::<Leg>()?;
    let subtest = subtest_str.parse::<Subtest>()?;
    let crash_tok = line[close + 1..].trim();
    let crash = match crash_tok.strip_prefix("crash=") {
        Some("0") => false,
        Some("1") => true,
        _ => return Err(format!("malformed header (expected 'crash=0|1'): {line:?}")),
    };
    Ok((
        (leg, subtest),
        SubtestBaseline {
            crash,
            sites: BTreeMap::new(),
        },
    ))
}

fn parse_site(line: &str) -> Result<(Site, u32), String> {
    let mut toks = line.split_whitespace();
    let loc = toks
        .next()
        .ok_or_else(|| format!("empty site line: {line:?}"))?;
    let count_tok = toks
        .next()
        .ok_or_else(|| format!("site line missing count: {line:?}"))?;
    if let Some(extra) = toks.next() {
        return Err(format!(
            "unexpected trailing token {extra:?} (classes moved to CONFORMANCE.md): {line:?}"
        ));
    }
    let (file, line_str) = loc
        .rsplit_once(':')
        .ok_or_else(|| format!("site location missing ':': {loc:?}"))?;
    let line_no = line_str
        .parse::<u32>()
        .map_err(|_| format!("site line number not an integer: {line_str:?}"))?;
    let count = count_tok
        .strip_prefix("count=")
        .ok_or_else(|| format!("expected 'count=<n>': {count_tok:?}"))?
        .parse::<u32>()
        .map_err(|_| format!("count not an integer: {count_tok:?}"))?;
    Ok((
        Site {
            file: file.to_owned(),
            line: line_no,
        },
        count,
    ))
}

#[cfg(test)]
mod tests;
