//! Built-in per-application configuration profiles.
//!
//! A few games need an option set no user should have to discover: an adapter
//! identity their engine branches on, a capability they must not be told about,
//! an era-driver behaviour their renderer was written against. A profile carries
//! those values for the executables of one game, its launcher included where
//! the launcher loads D3D9 too, so the game runs correctly out of the box.
//!
//! A profile is the weakest configuration layer. `mtld3d.conf` and the
//! environment variables all beat it key by key, so a user can take one option
//! back without losing the rest of the profile.
//!
//! A profile is keyed by the executable's name and by facts about the process
//! that only the game carries, not by a path, so it follows the game wherever
//! it is installed and cannot catch an unrelated program that happens to share
//! a file name. A profile lists one or more identities, and any one of them
//! proves the process is the game. An identity is a set of pins that must all
//! hold: fields of the version resource the vendor linked into the image, the
//! Steam app id Steam sets in the environment of every game it starts, or, for
//! an image with neither, the image's link stamp and size, which name one
//! exact build.
//!
//! Pure logic: the PE side supplies the executable's name, the raw
//! `VS_VERSIONINFO` blob, the `SteamAppId` variable and the image's
//! `TimeDateStamp` and `SizeOfImage`, so everything here is host-testable.

use core::fmt;

use log::info;

use super::LOG_TARGET;

/// The profiles mtld3d ships.
///
/// Every entry lists at least one identity and every identity at least one
/// pin: a version-resource field, a Steam app id, or, for an image with
/// neither, its link stamp and size. So a rule can never fire on a same-named
/// program from someone else.
static PROFILES: &[AppProfile] = &[
    // Counter-Strike: Global Offensive, the legacy build.
    //
    // With Apple's vendor id the game stops at start-up with its CSM error,
    // and with NVIDIA's it fails to initialise NVAPI; with AMD's it starts.
    //
    // Loading a map, it writes through the pointer a `Lock` of a static
    // write-only buffer returned after it has called `Unlock`. The layer
    // frees that buffer's CPU copy at `Unlock`, so the write lands in freed
    // memory and the process dies. `buffer.drawTimeUpload` keeps the copy and
    // uploads it at the draw, so the late writes reach the GPU too.
    //
    // `csgo.exe` carries no version resource, so the entry is pinned on the
    // Steam app id. The legacy build is its own app, 4465480, and the
    // `steam_appid.txt` it ships names 730, so either id can reach the game.
    // 730 is also Counter-Strike 2's app, whose executable is `cs2.exe`,
    // which the name pin leaves out.
    AppProfile {
        name: "csgo",
        exes: &["csgo.exe"],
        identities: &[&[Pin::SteamApp(4_465_480)], &[Pin::SteamApp(730)]],
        settings: "adapter.spoof=amd;buffer.drawTimeUpload=true",
    },
    // Dungeon Siege II.
    //
    // Its `system_detail.gas` sets graphics defaults by the adapter's vendor
    // id. Apple's falls to the unknown vendor, which turns on simple
    // rendering, turns shaders and shadows off and marks the machine as below
    // the minimum specification. NVIDIA's section does the reverse.
    //
    // The game is pinned on its version resource. The configuration tool's
    // strings have not been read, so the Steam app id covers it.
    AppProfile {
        name: "dungeon-siege-2",
        exes: &["DungeonSiege2.exe", "DS2VideoConfig.exe"],
        identities: &[
            &[
                Pin::Company("Gas Powered Games"),
                Pin::Product("Dungeon Siege II"),
            ],
            &[Pin::SteamApp(39_200)],
        ],
        settings: "adapter.spoof=nvidia",
    },
    // Fallout 3.
    //
    // Its renderer turns "3.0 Lighting" on only for an adapter whose `Driver`
    // string starts with `ati` or `nv`, and only when
    // `PS20Caps.NumInstructionSlots` is above 255; the game counts the slots
    // as 96 when `PS20Caps.NumTemps` is under 32. The layer reports 512 and
    // 32, so a caps change past either threshold turns the flag off again.
    // The game creates its type 0x1d shader properties whether the flag is on
    // or not, and the shader lookup for that type returns null while it is
    // off, which the game dereferences: New Game crashes without an `ati` or
    // `nv` prefix.
    //
    // Either prefix sets the flag, and each runs a multi-GPU probe. The `ati`
    // one calls `AtiQueryMgpuCount` in the `atimgpud.dll` the game ships, so
    // it always runs. The `nv` one goes through NVAPI (`nvapi_QueryInterface`
    // in `nvapi.dll`) and has no effect when the DLL is absent, so the
    // identity is NVIDIA's. With it the game also probes the `ATOC` format
    // and, when transparency multisampling is on, draws its alpha-tested
    // geometry with alpha-to-coverage instead, which the layer implements.
    //
    // `Fallout3.exe` exits into `FalloutLauncher.exe` whenever the
    // `sD3DDevice` that `FalloutPrefs.ini` holds differs from adapter 0's
    // `Description`, and the launcher writes that key from its own D3D9
    // adapter, so both executables need the same identity or each sends the
    // player back to the other.
    AppProfile {
        name: "fallout3",
        exes: &["Fallout3.exe", "FalloutLauncher.exe"],
        identities: &[&[
            Pin::Company("Bethesda Softworks"),
            Pin::Product("Fallout 3"),
        ]],
        settings: "adapter.spoof=nvidia",
    },
    // Fallout: New Vegas.
    //
    // New Game crashes after the intro video unless the adapter reports an
    // NVIDIA identity. The launcher gets the same identity on the assumption
    // that New Vegas keeps the `sD3DDevice` check the `fallout3` entry
    // describes, so neither executable sends the player back to the other.
    AppProfile {
        name: "falloutnv",
        exes: &["FalloutNV.exe", "FalloutNVLauncher.exe"],
        identities: &[&[
            Pin::Company("Bethesda Softworks"),
            Pin::Product("New Vegas"),
        ]],
        settings: "adapter.spoof=nvidia",
    },
    // Grand Theft Auto IV.
    //
    // Its renderer branches on the reported adapter vendor, and the ATI
    // identity is the one whose paths it completes; the NVIDIA identity stalls
    // in the game's own identifier parsing. It also picks a mixed DF24 plus
    // INTZ depth path when the DF fourccs are advertised, which no hardware of
    // its era offered together, so the depth formats stay hidden. It keeps
    // `query.flushImmediate` off: its occlusion culling reads the counts its
    // FLUSH polls return, and an immediate answer reports every pending query
    // as fully visible. And its late alpha, sky and glow passes z-test one
    // INTZ depth texture against scene depth rendered into a same-size
    // sibling, which only works where equal-size depth surfaces share one
    // allocation.
    AppProfile {
        name: "gta-iv",
        exes: &["GTAIV.exe"],
        identities: &[&[
            Pin::Company("Rockstar Games"),
            Pin::Product("Grand Theft Auto IV"),
        ]],
        settings: "adapter.spoof=amd;caps.dfFormats=false;depth.aliasSameSize=true",
    },
    // Halo 2.
    //
    // It locks a window of its shared world index buffer and writes past the
    // size that lock announced. A `Staged` buffer uploads only the announced
    // range, so the world draws index into zero-filled storage and draw
    // nothing.
    AppProfile {
        name: "halo2",
        exes: &["halo2.exe"],
        identities: &[&[
            Pin::Company("Microsoft Corporation"),
            Pin::Product("Halo 2 for Windows Vista"),
            Pin::OriginalFilename("Halo2.exe"),
        ]],
        settings: "buffer.ignoreLockBounds=true",
    },
    // Left 4 Dead.
    //
    // It writes static vertex data through the pointer a `Lock` of a static
    // write-only buffer returned after it has called `Unlock`. The layer
    // frees that buffer's CPU copy at `Unlock`, so the late writes never
    // reach the GPU, and static props draw black wherever the flashlight
    // does not light them. `buffer.drawTimeUpload` keeps the copy and
    // uploads it at the draw, so the late writes reach the GPU too.
    //
    // With Apple's vendor id the helicopter's spotlight beam draws as an
    // opaque black cone; with AMD's it draws as a translucent beam, so the
    // game takes another rendering path for an adapter it does not know.
    //
    // `left4dead.exe` carries no version resource, so the entry is pinned on
    // the Steam app id.
    AppProfile {
        name: "left4dead",
        exes: &["left4dead.exe"],
        identities: &[&[Pin::SteamApp(500)]],
        settings: "adapter.spoof=amd;buffer.drawTimeUpload=true",
    },
    // The Elder Scrolls IV: Oblivion.
    //
    // Its renderer takes its shader level from the prefix of the adapter's
    // `Driver` string. Without an `ati` or `nv` prefix it stays on the basic
    // 2.0 level whatever the caps say, and the Video menu greys Shadow
    // Filtering and Shadows on Grass below the level `nv` reaches. The prefix
    // needs the caps as well: `nv` reaches that level only when
    // `PS20Caps.NumInstructionSlots` is above 96, and the game counts the
    // slots as 96 when `PS20Caps.NumTemps` is under 32. The layer reports 512
    // and 32, so a caps change past either threshold greys both options again.
    //
    // The identity is NVIDIA's because `nv` is the only prefix that keeps
    // refraction under multisampling, which this profile therefore turns on.
    // Each identity runs a multi-GPU probe. The `nv` one calls `NvCplGetDataInt`
    // in `NVCPL.dll` and has no effect when the DLL is absent. The `ati` one
    // calls `AtiQueryMgpuCount`, which goes through `ExtEscape`, in the
    // `ATIMGPUD.dll` the game ships, so it always runs.
    AppProfile {
        name: "oblivion",
        exes: &["Oblivion.exe"],
        identities: &[&[
            Pin::Company("Bethesda Softworks"),
            Pin::Product("TES4: Oblivion"),
        ]],
        settings: "adapter.spoof=nvidia",
    },
    // POSTAL 2.
    //
    // Every area it loads brings fixed-function state it has not drawn with
    // before, and each new combination is a shader library and a pipeline of
    // its own. Under `shader.asyncCompile` a draw whose build is still running
    // is left out of its frame when everything it draws into is rebuilt every
    // frame. The game draws into the back buffer under the discard swap effect
    // and clears depth and stencil whole every frame, so every such draw is
    // left out, and surfaces flicker or drop out for a moment in each new
    // area. With the option off the frame waits for the build instead: a short
    // stutter the first time an area needs new shaders, and no surface goes
    // missing.
    //
    // The GOG release of patch 5100 carries no version resource and does not
    // run under Steam, so it is pinned on its image's link stamp and size. The
    // Steam release is pinned on its app id.
    AppProfile {
        name: "postal2",
        exes: &["Postal2.exe"],
        identities: &[
            &[Pin::SteamApp(223_470)],
            &[Pin::Image {
                stamp: 0x643F_FE0D,
                size: 0x5_F000,
            }],
        ],
        settings: "shader.asyncCompile=false",
    },
    // World of Warcraft, the 1.12 and 3.3.5 clients alike.
    //
    // Both poll `GetData(D3DGETDATA_FLUSH)` after every loading-screen upload
    // batch but never read the count, and skipping the spec-correct wait was
    // measured to save seconds per load. This profile assumes the polls do not
    // gate reuse of CPU-writable dynamic storage. Metal cannot track a CPU
    // write through `D3DLOCK_NOOVERWRITE` into pages a queued draw still
    // reads. The sun and moon lens flares read their queries without FLUSH and
    // still get the real counts.
    //
    // `gxFixLag` ("Reduce Input Lag", on by default) polls an EVENT query every
    // frame to keep the CPU from running ahead of the GPU. Answering it from
    // GPU retirement serialises CPU and GPU work and costs at least a third of
    // the frame rate, while the encoder and submit threads already bound how
    // far ahead the CPU can get. As with FLUSH, this profile assumes the polls
    // do not gate reuse of CPU-writable dynamic storage, which an early answer
    // cannot fence.
    //
    // The 1.12 client fills its resolution dropdown from `EnumDisplaySettingsA`,
    // not `EnumAdapterModes`: it keeps every mode of at least 640x480 at 16
    // bits or more, sorts them, and lists each size of at least 800x600 and
    // an aspect of at least 1.248 once, whatever its depths and refresh rates.
    // The dropdown holds 32 buttons (40 on Turtle WoW's interface), and
    // opening Video Options with more sizes than that fails with a Lua error.
    // Wine's emulated mode list runs to forty-odd sizes, so the profile offers
    // at most 32; the refresh rates of each kept size do not add buttons.
    AppProfile {
        name: "wow",
        exes: &["WoW.exe"],
        identities: &[&[
            Pin::Company("Blizzard Entertainment"),
            Pin::Product("World of Warcraft"),
        ]],
        settings: "query.flushImmediate=true;query.eventImmediate=true;display.maxResolutions=32",
    },
];

/// One built-in profile: what it matches, and the options it sets.
///
/// The options are held in `MTLD3D_CONFIG` syntax rather than as typed fields,
/// so a profile flows through the same per-entry decode as a user's file and
/// every present and future key is available to one without new code.
pub struct AppProfile {
    name: &'static str,
    /// The game's executables that get the settings.
    exes: &'static [&'static str],
    /// Any one identity proves the process belongs to the game.
    identities: &'static [&'static [Pin]],
    settings: &'static str,
}

impl AppProfile {
    /// The profile's name, as the log prints it.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The profile's options, semicolon-separated `key=value` entries.
    #[must_use]
    pub const fn settings(&self) -> &'static str {
        self.settings
    }

    /// The identity that proves `id` is this profile's game, if one does.
    ///
    /// The executable name has to equal one of the profile's names,
    /// case-insensitively, and then one identity has to hold: every pin in it
    /// holds. An empty identity never holds. The identities hold for every
    /// listed executable alike.
    fn matches(&self, id: &AppIdentity) -> Option<&'static [Pin]> {
        if !self.exes.iter().any(|exe| id.exe.eq_ignore_ascii_case(exe)) {
            return None;
        }
        self.identities
            .iter()
            .copied()
            .find(|pins| !pins.is_empty() && pins.iter().all(|pin| pin.holds(id)))
    }
}

/// One fact about the process; every pin of an identity must hold.
enum Pin {
    /// A case-insensitive substring of the version resource's `CompanyName`.
    Company(&'static str),
    /// A case-insensitive substring of the version resource's `ProductName`.
    Product(&'static str),
    /// A case-insensitive substring of the version resource's `OriginalFilename`.
    OriginalFilename(&'static str),
    /// The Steam app id the process was started under.
    SteamApp(u32),
    /// The image's `TimeDateStamp` and `SizeOfImage`, which name one exact build.
    ///
    /// The last resort, for an image with no version strings and no Steam app
    /// id: it matches that one build and no other.
    Image { stamp: u32, size: u32 },
}

impl Pin {
    /// Whether this fact is true of `id`.
    ///
    /// A version field is a substring test, so `Rockstar Games` also matches a
    /// `CompanyName` of `Rockstar Games, Inc.`.
    fn holds(&self, id: &AppIdentity) -> bool {
        match self {
            Self::Company(want) => contains_ignore_case(&id.company, want),
            Self::Product(want) => contains_ignore_case(&id.product, want),
            Self::OriginalFilename(want) => contains_ignore_case(&id.original_filename, want),
            Self::SteamApp(app) => id.steam_app == Some(*app),
            Self::Image { stamp, size } => id.image == Some((*stamp, *size)),
        }
    }
}

impl fmt::Display for Pin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Company(want) => write!(f, "company {want:?}"),
            Self::Product(want) => write!(f, "product {want:?}"),
            Self::OriginalFilename(want) => write!(f, "original filename {want:?}"),
            Self::SteamApp(app) => write!(f, "steam app {app}"),
            Self::Image { stamp, size } => write!(f, "image {}", image_text(*stamp, *size)),
        }
    }
}

/// Who the running application is.
///
/// The executable's file name, the three `VS_VERSIONINFO` strings a vendor
/// sets at link time, the Steam app id the process was started under, and the
/// image's link stamp and size. The version strings are empty when the image
/// carries no version resource.
pub struct AppIdentity {
    exe: String,
    company: String,
    product: String,
    original_filename: String,
    steam_app: Option<u32>,
    /// `TimeDateStamp` and `SizeOfImage` of the main image, `None` when unread.
    image: Option<(u32, u32)>,
}

impl AppIdentity {
    /// Build an identity from the executable's name, version resource, Steam app id and image.
    ///
    /// `version_blob` is the raw `RT_VERSION` resource as UTF-16 units, or
    /// `None` for an image that has none. `steam_app_id_var` is the value of
    /// the `SteamAppId` environment variable, or `None` when it is unset. A
    /// value that is empty, 0, or anything but decimal digits that fit a `u32`
    /// carries no id (`steam_app_id`). `image` is the main image's
    /// `TimeDateStamp` and `SizeOfImage`, or `None` where there is no PE header
    /// to read or its stamp or size is zero.
    #[must_use]
    pub fn new(
        exe: String,
        version_blob: Option<&[u16]>,
        steam_app_id_var: Option<&str>,
        image: Option<(u32, u32)>,
    ) -> Self {
        let runs = version_blob.map_or_default(utf16_runs);
        Self {
            exe,
            company: value_after(&runs, "CompanyName"),
            product: value_after(&runs, "ProductName"),
            original_filename: value_after(&runs, "OriginalFilename"),
            steam_app: steam_app_id_var.and_then(steam_app_id),
            image,
        }
    }
}

/// The built-in profile for this application, if it has one.
///
/// Logs the outcome either way: which profile took effect, the identity that
/// proved it and the options it sets, or that none did. Both answers are the
/// first thing to establish when a game behaves differently than its options
/// say it should. A miss also logs every fact a pin can test, so a new profile
/// can be keyed from a user's log.
#[must_use]
pub fn lookup(id: &AppIdentity) -> Option<&'static AppProfile> {
    let found = PROFILES
        .iter()
        .find_map(|p| p.matches(id).map(|pins| (p, pins)));
    let Some((profile, pins)) = found else {
        let steam_app = id
            .steam_app
            .map_or_else(|| "none".to_owned(), |app| app.to_string());
        let image = id.image.map_or_else(
            || "none".to_owned(),
            |(stamp, size)| image_text(stamp, size),
        );
        info!(
            target: LOG_TARGET,
            "app profile: none for {} (company {:?}, product {:?}, original filename {:?}, \
             steam app {steam_app}, image {image})",
            id.exe, id.company, id.product, id.original_filename
        );
        return None;
    };
    let held = pins
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    info!(
        target: LOG_TARGET,
        "app profile: {} matched {} by {held}: {}",
        profile.name, id.exe, profile.settings
    );
    Some(profile)
}

/// The built-in profile called `name`, whatever application it matches.
///
/// For a caller that runs a profile's options without being its
/// application, such as a benchmark that must follow what the profile sets.
#[must_use]
pub fn builtin(name: &str) -> Option<&'static AppProfile> {
    PROFILES.iter().find(|p| p.name == name)
}

/// The Steam app id a `SteamAppId` value names.
///
/// A value that is empty, 0, or anything but decimal digits that fit a `u32`
/// is no app id: Steam's own processes carry the variable empty.
fn steam_app_id(digits: &str) -> Option<u32> {
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok().filter(|&id| id != 0)
}

/// Whether `actual` contains `want`, case-insensitively.
fn contains_ignore_case(actual: &str, want: &str) -> bool {
    actual
        .to_ascii_lowercase()
        .contains(&want.to_ascii_lowercase())
}

/// An image's link stamp and size as the log prints them and a pin names them.
fn image_text(stamp: u32, size: u32) -> String {
    format!("stamp {stamp:#010x} size {size:#x}")
}

/// The value a `VS_VERSIONINFO` string entry carries under `key`.
///
/// A `String` entry stores a NUL-terminated key immediately followed, after
/// padding, by its value, so the value is the run after the key's. The key is
/// matched as a run *suffix* because each entry starts with three header words
/// (`wLength`, `wValueLength`, `wType`) that sit right against the key text and
/// decode as part of that run; the value that follows has no such header and so
/// is a clean run.
fn value_after(runs: &[String], key: &str) -> String {
    runs.iter()
        .position(|run| run.ends_with(key))
        .and_then(|i| runs.get(i + 1))
        .cloned()
        .unwrap_or_default()
}

/// Split a UTF-16 buffer into its NUL-separated runs, dropping empty ones.
///
/// Decoding is lossy: the blob is vendor data, and one bad unit in an unrelated
/// entry must not cost us the fields we came for.
fn utf16_runs(blob: &[u16]) -> Vec<String> {
    blob.split(|&unit| unit == 0)
        .filter(|run| !run.is_empty())
        .map(String::from_utf16_lossy)
        .collect()
}

#[cfg(test)]
mod tests;
