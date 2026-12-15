//! Visible probe that measures the opt-in present clock (`present.clock`), one case per process.
//!
//! `clock_measure.exe <case>` runs one case and `--list` prints the names.
//! A case creates a visible device under its own `present.clock` entry,
//! presents for a warm-up and then for its measured span, and writes three
//! files into the directory `log.dir` names, beside the layer's own log:
//! `meta.txt` (the case, the rate its fullscreen `Reset` asked for as
//! `mode Some(<hz>)`, which a `--modeset` run holds the display's rate to,
//! the warm-up and measured `Present` counts, and each
//! event with the measured `Present` it came before), `returns-us.txt` (the
//! last warm-up `Present`'s return, `0`, then each measured `Present`'s
//! return, in µs from it) and `parts-us.txt` (per measured `Present`: the
//! time from the previous return to the call, the call itself, and its
//! return). `make clock-measure` runs it and
//! `scripts/clock-measure.py` reads those files with the layer's
//! `mtld3d::unix::present` trace; `docs/BUILDING.md` says how to read the
//! numbers.

use std::{
    fmt::Write as _,
    path::Path,
    time::{Duration, Instant},
};

use mtld3d_tests::{
    Harness, HarnessConfig, RhwVertex, config_value,
    os::{HarnessWin32, screen_size, set_window_pos, show_window},
};
use mtld3d_types::{
    D3D_OK, D3DBLEND_INVSRCALPHA, D3DBLEND_SRCALPHA, D3DCULL_NONE, D3DFMT_X8R8G8B8, D3DFVF_DIFFUSE,
    D3DFVF_XYZRHW, D3DPRESENT_INTERVAL_IMMEDIATE, D3DPRESENT_INTERVAL_ONE, D3DPRESENT_INTERVAL_TWO,
    D3DPRESENT_PARAMETERS, D3DPT_TRIANGLELIST, D3DRS_ALPHABLENDENABLE, D3DRS_CULLMODE,
    D3DRS_DESTBLEND, D3DRS_LIGHTING, D3DRS_SRCBLEND, D3DRS_ZENABLE, D3DSWAPEFFECT_DISCARD,
};

/// How long a case presents before its measured span starts.
///
/// The clock's first seconds hold the window's attach, the fullscreen mode
/// change and the first drawables, none of which a steady rate shows.
const WARM: Duration = Duration::from_secs(15);

/// How long the probe waits for the layer to log the last measured frames' screen times.
const LOG_DRAIN: Duration = Duration::from_secs(10);

/// Where a windowed case puts its window, clear of the menu bar.
const WINDOW_ORIGIN: (i32, i32) = (64, 64);

/// Blended full-screen layers per frame of the GPU-heavy case.
///
/// Enough to hold the GPU for most of a 60 Hz frame on an M-series GPU at
/// the panel's full resolution, so a late frame is the GPU's and not the
/// clock's.
const HEAVY_LAYERS: u32 = 384;

/// A measured span of one minute, the span of most cases.
const MINUTE: Duration = Duration::from_mins(1);

/// What a case does to the device or its window while it measures.
enum Event {
    /// Nothing: a steady rate for the whole span.
    None,
    /// Hide the window at the first second of the measured span and show it at the second.
    Hide(u64, u64),
    /// Reset to `IMMEDIATE` at the first second of the measured span, back to `ONE` at the second.
    ResetImmediate(u64, u64),
    /// Resize the window at the first second of the measured span and again at the second.
    Resize(u64, u64),
    /// Draw this many blended full-screen layers in every frame.
    Heavy(u32),
}

/// One measurement: the clock, the mode, the interval, the event and the measured span.
struct Case {
    /// The name `make clock-measure CLOCK_CASES='...'` selects the case by.
    name: &'static str,
    /// The configuration entries of the case's interface, its `present.clock` among them.
    entries: &'static str,
    /// The refresh rate the fullscreen `Reset` asks for, `0` the mode's own; `None` is windowed.
    fullscreen_hz: Option<u32>,
    /// `D3DPRESENT_PARAMETERS.PresentationInterval`.
    interval: u32,
    /// What happens while the case measures.
    event: Event,
    /// How long the case measures after its warm-up.
    measure: Duration,
}

/// Every case, by the name `make clock-measure` selects it with.
///
/// A name is the mode (`full`, `window`), the event or the span (`long`),
/// and the clock's rate with its decimal point as `_`.
///
/// The fixed-rate cases (`full50_*`, `full59_*`, `full60_*`) name after
/// `full` the whole refresh rate their `Reset` asks for, the field D3D9 takes
/// it in: Wine lists a panel's 59.94 Hz mode as 59 Hz. Each mode has a clock
/// at its rate and one about a thousandth below and above it. They measure a
/// fixed-rate display under real mode sets (`CLOCK_MODESET=1`); an emulated
/// mode-set lists each size at 60 Hz and the display's own rate only and
/// leaves the panel at its own rate.
const CASES: [Case; 29] = [
    full("full_50hz", "present.clock=50", 60),
    full("full_59_94hz", "present.clock=59.94", 60),
    full("full_60hz", "present.clock=60", 60),
    full("full_119_98hz", "present.clock=119.98218", 0),
    full("full_119_88hz", "present.clock=119.88", 0),
    full("full_120hz", "present.clock=120", 0),
    full("full_120_12hz", "present.clock=120.12", 0),
    full("full_144hz", "present.clock=144", 0),
    full("full_240hz", "present.clock=240", 0),
    full("full50_49_95hz", "present.clock=49.95", 50),
    full("full50_50hz", "present.clock=50", 50),
    full("full50_50_05hz", "present.clock=50.05", 50),
    full("full59_59_88hz", "present.clock=59.88", 59),
    full("full59_59_94hz", "present.clock=59.94", 59),
    full("full59_60hz", "present.clock=60", 59),
    full("full60_59_94hz", "present.clock=59.94", 60),
    full("full60_60hz", "present.clock=60", 60),
    full("full60_60_06hz", "present.clock=60.06", 60),
    windowed("window_50hz", "present.clock=50", Event::None, MINUTE),
    windowed("window_59_94hz", "present.clock=59.94", Event::None, MINUTE),
    windowed(
        "window_119_98hz",
        "present.clock=119.98218",
        Event::None,
        MINUTE,
    ),
    windowed("window_240hz", "present.clock=240", Event::None, MINUTE),
    Case {
        measure: Duration::from_mins(3),
        ..full("long_120hz", "present.clock=120", 0)
    },
    Case {
        interval: D3DPRESENT_INTERVAL_IMMEDIATE,
        ..windowed(
            "immediate_50hz",
            "present.clock=50",
            Event::None,
            Duration::from_secs(20),
        )
    },
    Case {
        interval: D3DPRESENT_INTERVAL_TWO,
        ..full("two_59_94hz", "present.clock=59.94", 60)
    },
    windowed("hide_50hz", "present.clock=50", Event::Hide(20, 35), MINUTE),
    windowed(
        "reset_50hz",
        "present.clock=50",
        Event::ResetImmediate(20, 30),
        Duration::from_secs(40),
    ),
    windowed(
        "resize_50hz",
        "present.clock=50",
        Event::Resize(20, 30),
        Duration::from_secs(40),
    ),
    Case {
        event: Event::Heavy(HEAVY_LAYERS),
        ..full("heavy_59_94hz", "present.clock=59.94", 60)
    },
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--list" => {
            for case in &CASES {
                println!("{}", case.name);
            }
        }
        [name] => {
            let Some(case) = CASES.iter().find(|case| case.name == name) else {
                eprintln!("clock_measure: no case {name:?}; `--list` names them");
                std::process::exit(2);
            };
            run(case);
        }
        _ => {
            eprintln!("usage: clock_measure.exe <case> | --list");
            std::process::exit(2);
        }
    }
}

/// A fullscreen case at `hz` (`0` for the mode's own rate), steady for a minute.
const fn full(name: &'static str, entries: &'static str, hz: u32) -> Case {
    Case {
        name,
        entries,
        fullscreen_hz: Some(hz),
        interval: D3DPRESENT_INTERVAL_ONE,
        event: Event::None,
        measure: MINUTE,
    }
}

/// A windowed case under `INTERVAL_ONE`.
const fn windowed(
    name: &'static str,
    entries: &'static str,
    event: Event,
    measure: Duration,
) -> Case {
    Case {
        name,
        entries,
        fullscreen_hz: None,
        interval: D3DPRESENT_INTERVAL_ONE,
        event,
        measure,
    }
}

/// Run `case` and write its files into the directory `log.dir` names.
fn run(case: &Case) {
    let out = config_value("log.dir")
        .filter(|dir| !dir.is_empty())
        .expect("log.dir names the directory the case writes into; `make clock-measure` sets it");
    let out = Path::new(&out);
    let h = Harness::create(&HarnessConfig {
        visible: true,
        config_entries: case.entries,
        presentation_interval: if case.fullscreen_hz.is_some() {
            D3DPRESENT_INTERVAL_ONE
        } else {
            case.interval
        },
        ..HarnessConfig::default()
    });
    let (x, y) = WINDOW_ORIGIN;
    set_window_pos(h.hwnd(), x, y, 640, 480);
    h.make_topmost();
    let (sw, sh) = screen_size();
    if case.fullscreen_hz.is_some() {
        let mut pp = params(case, &h, case.interval);
        assert_eq!(h.reset_params(&mut pp), D3D_OK, "fullscreen Reset");
    }
    let layers = match case.event {
        Event::Heavy(n) => {
            setup_blend(&h);
            n
        }
        _ => 0,
    };
    let to_f = |v: u32| f32::from(u16::try_from(v).expect("screen dimensions fit u16"));
    let size = if case.fullscreen_hz.is_some() {
        (to_f(sw), to_f(sh))
    } else {
        (640.0, 480.0)
    };
    let foreground = h.foreground();
    let mut frame = 0_u32;
    let mut present = |h: &Harness, layers: u32| {
        frame = frame.wrapping_add(1);
        let color = 0xFF00_0000
            | ((frame.wrapping_mul(7) & 0xFF) << 16)
            | ((frame.wrapping_mul(3) & 0xFF) << 8)
            | (frame & 0xFF);
        assert_eq!(h.clear_target(color), D3D_OK);
        assert_eq!(h.begin_scene(), D3D_OK);
        for i in 0..layers {
            let quad = full_quad(
                size,
                0x2000_0000 | (i.wrapping_mul(0x0001_0307) & 0x00FF_FFFF),
            );
            assert_eq!(h.draw_primitive_up(D3DPT_TRIANGLELIST, 2, &quad), D3D_OK);
        }
        assert_eq!(h.end_scene(), D3D_OK);
        let call = Instant::now();
        assert_eq!(h.present(), D3D_OK);
        call.elapsed()
    };
    let mut returns: Vec<f64> = Vec::with_capacity(32_000);
    let mut events = String::new();
    let mut parts = String::with_capacity(32_000 * 32);
    let mut warm = 0_usize;
    let warm_start = Instant::now();
    let mut start = warm_start;
    while warm_start.elapsed() < WARM {
        h.pump();
        present(&h, layers);
        start = Instant::now();
        warm += 1;
    }
    let mut step = 0_u8;
    returns.push(0.0);
    while start.elapsed() < case.measure {
        h.pump();
        let second = start.elapsed().as_secs();
        let at = returns.len();
        if let Some(what) = event_step(case, &h, second, &mut step) {
            let _ = writeln!(events, "{what} at present {at}");
        }
        let pumped = start.elapsed().as_secs_f64() * 1e6;
        let call = present(&h, layers);
        let now = start.elapsed().as_secs_f64() * 1e6;
        let _ = writeln!(
            parts,
            "{at} {:.1} {:.1} {now:.1}",
            pumped - returns[at - 1],
            call.as_secs_f64() * 1e6,
        );
        returns.push(now);
    }
    let measured = returns.len() - 1;
    let deadline = Instant::now() + LOG_DRAIN;
    while presented_lines(out) + 8 < warm + measured && Instant::now() < deadline {
        h.pump();
        std::thread::sleep(Duration::from_millis(100));
    }
    std::thread::sleep(Duration::from_millis(500));
    let mut meta = String::new();
    let _ = writeln!(
        meta,
        "case {} entries '{}' mode {:?} interval {:#x} {sw}x{sh} foreground {foreground} \
         warm {warm} measured {measured} layers {layers}",
        case.name, case.entries, case.fullscreen_hz, case.interval,
    );
    meta.push_str(&events);
    std::fs::write(out.join("meta.txt"), meta).expect("write meta.txt");
    let mut text = String::with_capacity(returns.len() * 12);
    for r in &returns {
        let _ = writeln!(text, "{r:.1}");
    }
    std::fs::write(out.join("returns-us.txt"), text).expect("write returns-us.txt");
    std::fs::write(out.join("parts-us.txt"), parts).expect("write parts-us.txt");
}

/// Take the next step of `case`'s event when its second has come, and say what it did.
///
/// `step` counts the steps taken: an event has two, at its first second and
/// at its second.
fn event_step(case: &Case, h: &Harness, second: u64, step: &mut u8) -> Option<String> {
    let (first, then) = match case.event {
        Event::Hide(a, b) | Event::ResetImmediate(a, b) | Event::Resize(a, b) => (a, b),
        Event::None | Event::Heavy(_) => return None,
    };
    let due = match *step {
        0 => second >= first,
        1 => second >= then,
        _ => false,
    };
    if !due {
        return None;
    }
    let second_step = *step == 1;
    *step += 1;
    let (x, y) = WINDOW_ORIGIN;
    Some(match case.event {
        Event::Hide(..) => {
            show_window(h.hwnd(), second_step);
            if second_step {
                h.make_topmost();
                "show".to_owned()
            } else {
                "hide".to_owned()
            }
        }
        Event::ResetImmediate(..) => {
            let interval = if second_step {
                D3DPRESENT_INTERVAL_ONE
            } else {
                D3DPRESENT_INTERVAL_IMMEDIATE
            };
            let mut pp = params(case, h, interval);
            let hr = h.reset_params(&mut pp);
            let name = if second_step { "one" } else { "immediate" };
            format!("reset {name} hr {hr:#x}")
        }
        Event::Resize(..) => {
            let (w, ht) = if second_step { (480, 360) } else { (960, 720) };
            set_window_pos(h.hwnd(), x, y, w, ht);
            format!("resize {w}x{ht}")
        }
        Event::None | Event::Heavy(_) => return None,
    })
}

/// The present parameters of `case` with `interval`: fullscreen at the screen's size, or 640x480.
fn params(case: &Case, h: &Harness, interval: u32) -> D3DPRESENT_PARAMETERS {
    let (width, height, windowed, hz) = case.fullscreen_hz.map_or((640, 480, 1, 0), |hz| {
        let (w, ht) = screen_size();
        (w, ht, 0, hz)
    });
    D3DPRESENT_PARAMETERS {
        back_buffer_width: width,
        back_buffer_height: height,
        back_buffer_format: D3DFMT_X8R8G8B8,
        back_buffer_count: 1,
        multi_sample_type: 0,
        multi_sample_quality: 0,
        swap_effect: D3DSWAPEFFECT_DISCARD,
        device_window: h.hwnd(),
        windowed,
        enable_auto_depth_stencil: 0,
        auto_depth_stencil_format: 0,
        flags: 0,
        full_screen_refresh_rate_in_hz: hz,
        presentation_interval: interval,
    }
}

/// Alpha blending over a pre-transformed, unlit, depth-free colour quad.
fn setup_blend(h: &Harness) {
    assert_eq!(h.set_fvf(D3DFVF_XYZRHW | D3DFVF_DIFFUSE), D3D_OK);
    for (state, value) in [
        (D3DRS_ZENABLE, 0),
        (D3DRS_LIGHTING, 0),
        (D3DRS_CULLMODE, D3DCULL_NONE),
        (D3DRS_ALPHABLENDENABLE, 1),
        (D3DRS_SRCBLEND, D3DBLEND_SRCALPHA),
        (D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA),
    ] {
        assert_eq!(h.set_render_state(state, value), D3D_OK);
    }
}

/// Two triangles covering `(width, height)` in `color`.
fn full_quad((width, height): (f32, f32), color: u32) -> [RhwVertex; 6] {
    let v = |x: f32, y: f32| RhwVertex {
        x,
        y,
        z: 0.5,
        rhw: 1.0,
        color,
    };
    [
        v(0.0, 0.0),
        v(width, 0.0),
        v(0.0, height),
        v(width, 0.0),
        v(width, height),
        v(0.0, height),
    ]
}

/// How many `presented:` lines the layer has logged so far into `dir`.
fn presented_lines(dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "log"))
        .filter_map(|path| std::fs::read_to_string(path).ok())
        .map(|text| text.matches("presented: seq=").count())
        .sum()
}
