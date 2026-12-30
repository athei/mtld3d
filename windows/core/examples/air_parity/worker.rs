//! A process that builds pipelines on request, with a Metal shader cache of its own.
//!
//! Metal keeps compiled shaders in a cache per application, named by the
//! bundle identifier, and a tool without a bundle shares one with every
//! other. A [`Worker`] is a copy of this program in a bundle whose identifier
//! no process had before, so its first build of a shader is a cold one. A
//! second worker with the same identifier finds the cache of the first.
//!
//! The two processes speak in lines: a request names files, the answer holds
//! nanoseconds. The worker reads the files before it starts the clock.

use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::Instant,
};

use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLRenderPipelineDescriptor};
use rustc_hash::FxHashMap;

use super::{
    metal::{self, ALL_ATTRIBUTES, Format, Layout, Source},
    scene,
};

/// The argument that makes this program the other end of a [`Worker`].
pub const MODE: &str = "worker";
/// The stage of a request that only makes the worker build the partner.
const NO_STAGE: &str = "-";

/// What a worker builds a pipeline from.
pub struct Request<'a> {
    /// The stage that is timed: MSL source or a metallib, by its extension.
    pub stage: &'a Path,
    /// The metallib of the other stage.
    pub partner: &'a Path,
    pub is_vertex: bool,
    pub colors: usize,
}

/// Milliseconds of one build.
pub struct Built {
    /// From the bytes or the source to the function.
    pub library: f64,
    pub pipeline: f64,
}

/// The process and the pipes to it.
pub struct Worker {
    child: Child,
    requests: ChildStdin,
    answers: BufReader<ChildStdout>,
}

impl Worker {
    /// Start a worker in a bundle of this identifier under `work`.
    pub fn start(work: &Path, identifier: &str) -> io::Result<Self> {
        let bundle = bundle(work, identifier);
        let folder = bundle.join("Contents/MacOS");
        fs::create_dir_all(&folder)?;
        let program = folder.join(MODE);
        fs::copy(std::env::current_exe()?, &program)?;
        fs::write(
            bundle.join("Contents/Info.plist"),
            format!(
                "<?xml version=\"1.0\"?><plist version=\"1.0\"><dict>\
                 <key>CFBundleIdentifier</key><string>{identifier}</string>\
                 <key>CFBundleExecutable</key><string>{MODE}</string>\
                 <key>CFBundlePackageType</key><string>APPL</string></dict></plist>"
            ),
        )?;
        let mut child = Command::new(program)
            .arg(MODE)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let missing = || io::Error::other("the worker has no pipes");
        Ok(Self {
            requests: child.stdin.take().ok_or_else(missing)?,
            answers: BufReader::new(child.stdout.take().ok_or_else(missing)?),
            child,
        })
    }

    /// Have the worker build the other stage of a request, so that it is no part of its time.
    pub fn meet(&mut self, request: &Request<'_>) -> Result<(), String> {
        self.ask(request, Path::new(NO_STAGE)).map(drop)
    }

    /// Have the worker build a pipeline and wait for its times.
    pub fn build(&mut self, request: &Request<'_>) -> Result<Built, String> {
        self.ask(request, request.stage)
    }

    fn ask(&mut self, request: &Request<'_>, stage: &Path) -> Result<Built, String> {
        let kind = if request.is_vertex { "vs" } else { "ps" };
        writeln!(
            self.requests,
            "{kind}\t{}\t{}\t{}",
            request.colors,
            stage.display(),
            request.partner.display()
        )
        .map_err(|error| error.to_string())?;
        let mut answer = String::new();
        self.answers
            .read_line(&mut answer)
            .map_err(|error| error.to_string())?;
        let answer = answer.trim_end();
        let times = answer.split_once('\t').and_then(|(library, pipeline)| {
            Some(Built {
                library: library.parse().ok()?,
                pipeline: pipeline.parse().ok()?,
            })
        });
        times.ok_or_else(|| format!("the worker answered {answer:?}"))
    }

    /// Let the process end, which writes its cache out.
    pub fn stop(self) -> io::Result<()> {
        let Self {
            mut child,
            requests,
            answers,
        } = self;
        drop(requests);
        let status = child.wait()?;
        drop(answers);
        if status.success() {
            Ok(())
        } else {
            Err(io::Error::other(format!("the worker ended with {status}")))
        }
    }
}

fn bundle(work: &Path, identifier: &str) -> PathBuf {
    work.join(format!("{identifier}.app"))
}

/// Where Metal keeps the cache of an identifier.
pub fn cache_folder(identifier: &str) -> io::Result<PathBuf> {
    let output = Command::new("getconf")
        .arg("DARWIN_USER_CACHE_DIR")
        .output()?;
    let folder = String::from_utf8_lossy(&output.stdout);
    let folder = Path::new(folder.trim());
    if !folder.is_absolute() {
        return Err(io::Error::other("getconf names no cache directory"));
    }
    Ok(folder.join(identifier))
}

/// Remove the bundle of an identifier and the cache Metal made for it.
pub fn remove(work: &Path, identifier: &str) -> io::Result<()> {
    fs::remove_dir_all(bundle(work, identifier))?;
    let cache = cache_folder(identifier)?;
    if cache.exists() {
        fs::remove_dir_all(cache)?;
    }
    Ok(())
}

/// Answer the requests on standard input until it ends.
pub fn serve() -> Result<(), String> {
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
    let set_stage = metal::loader()?;
    let plain_vertex = Source::Msl(scene::feeding_vertex_stage(PLAIN_VARYINGS, 1));
    let plain_pixel = |colors| Source::Msl(scene::plain_pixel_stage(colors));
    let build = |descriptor: &MTLRenderPipelineDescriptor| {
        device
            .newRenderPipelineStateWithDescriptor_error(descriptor)
            .map_err(|error| error.to_string())
    };
    // The first pipeline starts Metal's compilers, which no request should pay for.
    let descriptor = MTLRenderPipelineDescriptor::new();
    set_stage(&descriptor, true, &plain_vertex)?;
    set_stage(&descriptor, false, &plain_pixel(1))?;
    metal::describe_pipeline(&descriptor, layout(false, 1));
    build(&descriptor)?;
    let mut partners = FxHashMap::default();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|error| error.to_string())?;
        let mut parts = line.split('\t');
        let mut next = || parts.next().ok_or("a short request");
        let is_vertex = next()? == "vs";
        let colors = next()?.parse().map_err(|_| "the colours are no number")?;
        let (stage, partner) = (next()?, next()?);
        if !partners.contains_key(partner) {
            let known = MTLRenderPipelineDescriptor::new();
            set_stage(&known, !is_vertex, &read(partner)?)?;
            let other = if is_vertex {
                &plain_vertex
            } else {
                &plain_pixel(colors)
            };
            set_stage(&known, is_vertex, other)?;
            metal::describe_pipeline(&known, layout(is_vertex, colors));
            build(&known)?;
            partners.insert(partner.to_owned(), known);
        }
        if stage == NO_STAGE {
            println!("0\t0");
            continue;
        }
        let source = read(stage)?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        let known = &partners[partner];
        if is_vertex {
            descriptor.setFragmentFunction(known.fragmentFunction().as_deref());
        } else {
            descriptor.setVertexFunction(known.vertexFunction().as_deref());
        }
        metal::describe_pipeline(&descriptor, layout(is_vertex, colors));
        let start = Instant::now();
        set_stage(&descriptor, is_vertex, &source)?;
        let library = Instant::now();
        let pipeline = build(&descriptor)?;
        let end = Instant::now();
        drop(pipeline);
        let [library, pipeline] =
            [library - start, end - library].map(|time| time.as_secs_f64() * 1e3);
        println!("{library}\t{pipeline}");
    }
    Ok(())
}

/// The varyings of a vertex stage that no request holds.
const PLAIN_VARYINGS: &str = "struct Varyings {
    float4 position [[position]];
    float point_size [[point_size]];
    float fog_z;
};";

const fn layout(is_vertex: bool, colors: usize) -> Layout {
    Layout {
        attributes: if is_vertex { ALL_ATTRIBUTES } else { 0 },
        colors,
        format: Format::Game,
    }
}

fn read(path: &str) -> Result<Source, String> {
    let at = |error: io::Error| format!("{path}: {error}");
    if Path::new(path)
        .extension()
        .is_some_and(|kind| kind == "metal")
    {
        fs::read_to_string(path).map(Source::Msl).map_err(at)
    } else {
        fs::read(path).map(Source::Air).map_err(at)
    }
}
