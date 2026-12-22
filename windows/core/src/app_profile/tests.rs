use super::{AppIdentity, AppProfile, PROFILES, Pin, builtin, lookup, steam_app_id};
use crate::config::{AdapterSpoof, CursorScale, parse};

/// The three fields read out of the shipped `GTAIV.exe`.
const GTA_IV: [(&str, &str); 3] = [
    ("CompanyName", "Rockstar Games"),
    ("ProductName", "Grand Theft Auto IV"),
    ("OriginalFilename", "GTAIV.exe"),
];

/// The three fields read out of the shipped `Oblivion.exe`.
const OBLIVION: [(&str, &str); 3] = [
    ("CompanyName", "Bethesda Softworks"),
    ("ProductName", "TES4: Oblivion"),
    ("OriginalFilename", "Oblivion.exe"),
];

/// The string table of the shipped `Fallout3.exe`.
const FALLOUT3: [(&str, &str); 7] = [
    ("CompanyName", "Bethesda Softworks"),
    ("FileDescription", "Fallout3"),
    ("FileVersion", "1.7.0.3"),
    ("InternalName", "Fallout3"),
    ("OriginalFilename", "Fallout3.exe"),
    ("ProductName", "Fallout 3"),
    ("ProductVersion", "1.7.0.3"),
];

/// The string table of the shipped `FalloutLauncher.exe`.
const FALLOUT3_LAUNCHER: [(&str, &str); 7] = [
    ("CompanyName", "Bethesda Softworks"),
    ("FileDescription", "Fallout 3 Launcher"),
    ("FileVersion", "1.1.12.000"),
    ("InternalName", "Fallout3Launcher"),
    ("OriginalFilename", "FalloutLauncher.exe"),
    ("ProductName", "Fallout 3 Launcher"),
    ("ProductVersion", "1.1.12.000"),
];

/// The three fields read out of the shipped `FalloutNV.exe`.
const FALLOUTNV: [(&str, &str); 3] = [
    ("CompanyName", "Bethesda Softworks"),
    ("ProductName", "Fallout: New Vegas"),
    ("OriginalFilename", "FalloutNV.exe"),
];

/// The three fields read out of the shipped `FalloutNVLauncher.exe`.
const FALLOUTNV_LAUNCHER: [(&str, &str); 3] = [
    ("CompanyName", "Bethesda Softworks, Obsidian Entertainment"),
    ("ProductName", "Fallout New Vegas Launcher"),
    ("OriginalFilename", "FalloutNVLauncher.exe"),
];

/// The three fields `DungeonSiege2.exe` carries.
const DUNGEON_SIEGE_2: [(&str, &str); 3] = [
    ("CompanyName", "Gas Powered Games"),
    ("ProductName", "Gas Powered Games Dungeon Siege II"),
    ("OriginalFilename", "DungeonSiege2"),
];

/// Encode string entries the way a real `VS_VERSIONINFO` holds them.
///
/// Each entry is preceded by its three header words (`wLength`,
/// `wValueLength`, `wType`), which sit directly against the key text with no
/// separator, so the key decodes as part of that run. Reproducing that here is
/// the point of the fixture: a decoder that looks for an exact `CompanyName`
/// run finds nothing in a real image.
fn blob(entries: &[(&str, &str)]) -> Vec<u16> {
    let mut out = Vec::new();
    for (key, value) in entries {
        out.extend_from_slice(&[0x0040, 0x000f, 0x0001]);
        out.extend(key.encode_utf16());
        out.push(0);
        out.extend(value.encode_utf16());
        out.push(0);
    }
    out
}

/// An identity from a name and a version resource, started outside Steam.
fn identity(exe: &str, version_blob: Option<&[u16]>) -> AppIdentity {
    AppIdentity::new(exe.to_owned(), version_blob, None, None)
}

/// An identity from a name and a `SteamAppId` value, with no version resource.
fn steam(exe: &str, app: &str) -> AppIdentity {
    AppIdentity::new(exe.to_owned(), None, Some(app), None)
}

/// The process that carries exactly `pins` under the executable name `exe`.
///
/// Version pins become string entries of a version resource, a Steam pin the
/// `SteamAppId` value and an image pin the image's stamp and size, so nothing
/// the pins do not name is set. A later Steam or image pin replaces an earlier
/// one, as a process carries only one of each.
fn process<'a>(exe: &str, pins: impl IntoIterator<Item = &'a Pin>) -> AppIdentity {
    let mut entries = Vec::new();
    let mut app = None;
    let mut image = None;
    for pin in pins {
        match pin {
            Pin::Company(value) => entries.push(("CompanyName", *value)),
            Pin::Product(value) => entries.push(("ProductName", *value)),
            Pin::OriginalFilename(value) => entries.push(("OriginalFilename", *value)),
            Pin::SteamApp(id) => app = Some(id.to_string()),
            Pin::Image { stamp, size } => image = Some((*stamp, *size)),
        }
    }
    let version = (!entries.is_empty()).then(|| blob(&entries));
    AppIdentity::new(exe.to_owned(), version.as_deref(), app.as_deref(), image)
}

/// The pins of an identity as the match line prints them.
fn describe<'a>(pins: impl IntoIterator<Item = &'a Pin>) -> String {
    pins.into_iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Whether a pin narrows the processes it holds for.
///
/// An empty string is a substring of every field, no process carries Steam
/// app id 0, and the image reader reports no pair with a zero stamp or size.
const fn pin_proves_something(pin: &Pin) -> bool {
    match pin {
        Pin::Company(value) | Pin::Product(value) | Pin::OriginalFilename(value) => {
            !value.is_empty()
        }
        Pin::SteamApp(id) => *id != 0,
        Pin::Image { stamp, size } => *stamp != 0 && *size != 0,
    }
}

#[test]
fn the_version_fields_decode_past_the_entry_headers() {
    let id = identity("GTAIV.exe", Some(&blob(&GTA_IV)));
    assert_eq!(id.company, "Rockstar Games");
    assert_eq!(id.product, "Grand Theft Auto IV");
    assert_eq!(id.original_filename, "GTAIV.exe");
}

#[test]
fn an_image_without_a_version_resource_has_empty_fields() {
    let id = identity("GTAIV.exe", None);
    assert_eq!(id.company, "");
    assert_eq!(id.product, "");
    assert_eq!(id.original_filename, "");
}

#[test]
fn a_steam_app_id_is_decimal_digits_that_name_an_app() {
    for value in [
        "",
        "0",
        "00",
        " 730",
        "730 ",
        "+730",
        "-1",
        "abc",
        "7a30",
        "4294967296",
    ] {
        assert_eq!(steam_app_id(value), None, "{value:?}");
    }
    assert_eq!(steam_app_id("730"), Some(730));
    assert_eq!(steam_app_id("4465480"), Some(4_465_480));
    assert_eq!(steam_app_id("4294967295"), Some(u32::MAX));
    let id = AppIdentity::new("csgo.exe".to_owned(), None, Some("4465480"), None);
    assert_eq!(id.steam_app, Some(4_465_480));
    let unset = AppIdentity::new("csgo.exe".to_owned(), None, None, None);
    assert_eq!(unset.steam_app, None);
}

#[test]
fn the_csgo_profile_matches_the_legacy_build_under_either_app_id() {
    for exe in ["csgo.exe", "CSGO.EXE"] {
        for app in ["4465480", "730"] {
            let id = AppIdentity::new(exe.to_owned(), None, Some(app), None);
            assert_eq!(
                lookup(&id).map(AppProfile::name),
                Some("csgo"),
                "{exe} under {app}"
            );
        }
    }
}

#[test]
fn the_csgo_profile_needs_its_app_id_and_its_executable() {
    for app in [None, Some(""), Some("0"), Some("440"), Some("abc")] {
        let id = AppIdentity::new("csgo.exe".to_owned(), None, app, None);
        assert!(lookup(&id).is_none(), "{app:?}");
    }
    // Counter-Strike 2 shares the 730 app id.
    let cs2 = AppIdentity::new("cs2.exe".to_owned(), None, Some("730"), None);
    assert!(lookup(&cs2).is_none());
    // Another executable started under the legacy build's id keeps the stock
    // identity too.
    let steam = AppIdentity::new("steam.exe".to_owned(), None, Some("4465480"), None);
    assert!(lookup(&steam).is_none());
}

#[test]
fn the_csgo_profile_resolves_to_the_options_it_names() {
    let id = AppIdentity::new("csgo.exe".to_owned(), None, Some("4465480"), None);
    let profile = lookup(&id).expect("the csgo profile matches");
    let stock = parse(None, "", &[], None);
    assert_eq!(stock.adapter_spoof, AdapterSpoof::None);
    assert!(!stock.buffer_draw_time_upload);
    // A typo in the settings string would keep Apple's vendor id, which the
    // game refuses at start-up, or free the buffer copies it writes after
    // `Unlock`, which ends the process at the first map.
    let cfg = parse(Some(profile), "", &[], None);
    assert_eq!(cfg.adapter_spoof, AdapterSpoof::Amd);
    assert!(cfg.buffer_draw_time_upload);
}

#[test]
fn the_left4dead_profile_resolves_from_its_app_id_to_the_options_it_names() {
    for exe in ["left4dead.exe", "LEFT4DEAD.EXE"] {
        let id = AppIdentity::new(exe.to_owned(), None, Some("500"), None);
        let profile = lookup(&id).expect("the left4dead profile matches");
        assert_eq!(profile.name(), "left4dead", "{exe}");
        // A typo in the settings string would keep Apple's vendor id, which
        // draws the helicopter's beam black, or free the buffer copies the
        // game writes after `Unlock`, which draws static props black.
        let cfg = parse(Some(profile), "", &[], None);
        assert_eq!(cfg.adapter_spoof, AdapterSpoof::Amd, "{exe}");
        assert!(cfg.buffer_draw_time_upload, "{exe}");
    }
}

#[test]
fn the_left4dead_profile_needs_its_app_id_and_its_executable() {
    for app in [None, Some(""), Some("0"), Some("550"), Some("abc")] {
        let id = AppIdentity::new("left4dead.exe".to_owned(), None, app, None);
        assert!(lookup(&id).is_none(), "{app:?}");
    }
    // Another executable started under the game's id keeps the stock identity.
    let steam = AppIdentity::new("steam.exe".to_owned(), None, Some("500"), None);
    assert!(lookup(&steam).is_none());
}

#[test]
fn the_dungeon_siege_2_profile_matches_the_game_by_its_version_resource() {
    assert_eq!(parse(None, "", &[], None).adapter_spoof, AdapterSpoof::None);
    for exe in ["DungeonSiege2.exe", "DUNGEONSIEGE2.EXE"] {
        let id = identity(exe, Some(&blob(&DUNGEON_SIEGE_2)));
        let profile = lookup(&id).expect("the dungeon-siege-2 profile matches");
        assert_eq!(profile.name(), "dungeon-siege-2", "{exe}");
        // A typo in the settings string would keep Apple's vendor id, for
        // which the game turns its shaders and shadows off.
        assert_eq!(
            parse(Some(profile), "", &[], None).adapter_spoof,
            AdapterSpoof::Nvidia,
            "{exe}"
        );
    }
    // A same-named binary from anyone else must not pick it up.
    let impostor = identity("DungeonSiege2.exe", None);
    assert!(lookup(&impostor).is_none());
}

#[test]
fn the_dungeon_siege_2_profile_matches_both_executables_under_its_app_id() {
    for exe in [
        "DungeonSiege2.exe",
        "DS2VideoConfig.exe",
        "ds2videoconfig.exe",
    ] {
        let id = AppIdentity::new(exe.to_owned(), None, Some("39200"), None);
        assert_eq!(
            lookup(&id).map(AppProfile::name),
            Some("dungeon-siege-2"),
            "{exe}"
        );
        for app in [None, Some(""), Some("0"), Some("39190")] {
            let other = AppIdentity::new(exe.to_owned(), None, app, None);
            assert!(lookup(&other).is_none(), "{exe}: {app:?}");
        }
    }
    // Another executable started under the game's id keeps the stock identity.
    let steam = AppIdentity::new("steam.exe".to_owned(), None, Some("39200"), None);
    assert!(lookup(&steam).is_none());
}

#[test]
fn a_version_pinned_profile_ignores_the_steam_app_id() {
    for app in [None, Some("4465480"), Some("730"), Some("12210")] {
        let id = AppIdentity::new("GTAIV.exe".to_owned(), Some(&blob(&GTA_IV)), app, None);
        assert_eq!(lookup(&id).map(AppProfile::name), Some("gta-iv"), "{app:?}");
    }
}

#[test]
fn the_gta_iv_profile_matches_the_real_binarys_resource() {
    let id = identity("GTAIV.exe", Some(&blob(&GTA_IV)));
    assert_eq!(lookup(&id).map(AppProfile::name), Some("gta-iv"));
    // The name is matched case-insensitively: a launcher may spell it either way.
    let shouting = identity("gtaiv.exe", Some(&blob(&GTA_IV)));
    assert_eq!(lookup(&shouting).map(AppProfile::name), Some("gta-iv"));
}

#[test]
fn the_oblivion_profile_matches_the_real_binarys_resource() {
    let id = identity("Oblivion.exe", Some(&blob(&OBLIVION)));
    assert_eq!(lookup(&id).map(AppProfile::name), Some("oblivion"));
    // The name is matched case-insensitively: a launcher may spell it either way.
    let shouting = identity("OBLIVION.EXE", Some(&blob(&OBLIVION)));
    assert_eq!(lookup(&shouting).map(AppProfile::name), Some("oblivion"));
    // A same-named binary from anyone else must not pick it up.
    let impostor = identity("Oblivion.exe", None);
    assert!(lookup(&impostor).is_none());
}

#[test]
fn the_oblivion_profile_needs_both_its_company_and_its_product() {
    for (company, product) in [
        ("Somebody Else", "TES4: Oblivion"),
        ("Bethesda Softworks", "Somebody Else's Game"),
    ] {
        let other = blob(&[("CompanyName", company), ("ProductName", product)]);
        let id = identity("Oblivion.exe", Some(&other));
        assert!(lookup(&id).is_none(), "{company}, {product}");
    }
}

#[test]
fn the_fallout3_profile_matches_the_game_and_its_launcher() {
    assert_eq!(parse(None, "", &[], None).adapter_spoof, AdapterSpoof::None);
    for (exe, fields) in [
        ("Fallout3.exe", &FALLOUT3),
        ("FalloutLauncher.exe", &FALLOUT3_LAUNCHER),
        // The name is matched case-insensitively: a launcher may spell it either way.
        ("FALLOUT3.EXE", &FALLOUT3),
        ("FALLOUTLAUNCHER.EXE", &FALLOUT3_LAUNCHER),
    ] {
        let id = identity(exe, Some(&blob(fields)));
        let profile = lookup(&id).expect("the fallout3 profile matches");
        assert_eq!(profile.name(), "fallout3", "{exe}");
        // A typo in the settings string would keep the stock `Driver` string,
        // and New Game would crash.
        assert_eq!(
            parse(Some(profile), "", &[], None).adapter_spoof,
            AdapterSpoof::Nvidia,
            "{exe}"
        );
    }
    // A same-named binary from anyone else must not pick it up.
    let impostor = identity("Fallout3.exe", None);
    assert!(lookup(&impostor).is_none());
}

#[test]
fn the_fallout3_profile_needs_both_its_company_and_its_product() {
    for exe in ["Fallout3.exe", "FalloutLauncher.exe"] {
        for (company, product) in [
            ("Somebody Else", "Fallout 3"),
            ("Bethesda Softworks", "Somebody Else's Game"),
        ] {
            let other = blob(&[("CompanyName", company), ("ProductName", product)]);
            let id = identity(exe, Some(&other));
            assert!(lookup(&id).is_none(), "{exe}: {company}, {product}");
        }
    }
}

#[test]
fn the_fallout3_profile_leaves_other_bethesda_tools_alone() {
    // Only the two listed names match: an editor carrying the game's own
    // strings keeps the stock identity.
    let id = identity("GECK.exe", Some(&blob(&FALLOUT3)));
    assert!(lookup(&id).is_none());
}

#[test]
fn the_falloutnv_profile_matches_the_game_and_its_launcher() {
    assert_eq!(parse(None, "", &[], None).adapter_spoof, AdapterSpoof::None);
    for (exe, fields) in [
        ("FalloutNV.exe", &FALLOUTNV),
        ("FalloutNVLauncher.exe", &FALLOUTNV_LAUNCHER),
        // The name is matched case-insensitively: a launcher may spell it either way.
        ("FALLOUTNV.EXE", &FALLOUTNV),
        ("FALLOUTNVLAUNCHER.EXE", &FALLOUTNV_LAUNCHER),
    ] {
        let id = identity(exe, Some(&blob(fields)));
        let profile = lookup(&id).expect("the falloutnv profile matches");
        assert_eq!(profile.name(), "falloutnv", "{exe}");
        // A typo in the settings string would keep the stock `Driver` string,
        // and New Game would crash.
        assert_eq!(
            parse(Some(profile), "", &[], None).adapter_spoof,
            AdapterSpoof::Nvidia,
            "{exe}"
        );
    }
    // A same-named binary from anyone else must not pick it up.
    for exe in ["FalloutNV.exe", "FalloutNVLauncher.exe"] {
        let impostor = identity(exe, None);
        assert!(lookup(&impostor).is_none(), "{exe}");
    }
}

#[test]
fn the_falloutnv_profile_needs_both_its_company_and_its_product() {
    for exe in ["FalloutNV.exe", "FalloutNVLauncher.exe"] {
        for (company, product) in [
            ("Somebody Else", "Fallout: New Vegas"),
            ("Bethesda Softworks", "Somebody Else's Game"),
        ] {
            let other = blob(&[("CompanyName", company), ("ProductName", product)]);
            let id = identity(exe, Some(&other));
            assert!(lookup(&id).is_none(), "{exe}: {company}, {product}");
        }
    }
}

#[test]
fn the_falloutnv_profile_leaves_other_bethesda_tools_alone() {
    // Only the two listed names match: an editor carrying the game's own
    // strings keeps the stock identity.
    let id = identity("GECK.exe", Some(&blob(&FALLOUTNV)));
    assert!(lookup(&id).is_none());
}

#[test]
fn the_wow_profile_matches_both_clients_and_keeps_the_immediate_answers() {
    for version in ["Version 1.12", "Version 3.3"] {
        let blob = blob(&[
            ("CompanyName", "Blizzard Entertainment"),
            ("ProductName", "World of Warcraft"),
            ("ProductVersion", version),
        ]);
        let id = identity("WoW.exe", Some(&blob));
        let profile = lookup(&id).expect("the wow profile matches");
        assert_eq!(profile.name(), "wow");
        let stock = parse(None, "", &[], None);
        assert!(!stock.query_flush_immediate);
        assert!(!stock.query_event_immediate);
        assert_eq!(stock.max_resolutions, 0);
        let profiled = parse(Some(profile), "", &[], None);
        assert!(profiled.query_flush_immediate);
        assert!(profiled.query_event_immediate);
        // The resolution dropdown holds 32 buttons, one per size.
        assert_eq!(profiled.max_resolutions, 32);
    }
    let nameless = identity("WoW.exe", None);
    assert!(lookup(&nameless).is_none());
}

#[test]
fn a_pinned_field_is_a_substring_test() {
    let suffixed = blob(&[
        ("CompanyName", "Rockstar Games, Inc."),
        ("ProductName", "Grand Theft Auto IV Complete Edition"),
    ]);
    let id = identity("GTAIV.exe", Some(&suffixed));
    assert_eq!(lookup(&id).map(AppProfile::name), Some("gta-iv"));
}

#[test]
fn an_unrelated_program_of_the_same_name_is_left_alone() {
    let nameless = identity("GTAIV.exe", None);
    assert!(lookup(&nameless).is_none());
    let other = blob(&[
        ("CompanyName", "Somebody Else"),
        ("ProductName", "Grand Theft Auto IV"),
    ]);
    let id = identity("GTAIV.exe", Some(&other));
    assert!(lookup(&id).is_none());
}

#[test]
fn an_unprofiled_game_resolves_to_nothing() {
    let id = identity(
        "Morrowind.exe",
        Some(&blob(&[("CompanyName", "Bethesda Softworks")])),
    );
    assert!(lookup(&id).is_none());
}

#[test]
fn every_profile_is_uniquely_named_and_pins_more_than_its_executable() {
    for profile in PROFILES {
        assert!(!profile.name.is_empty(), "a profile has no name");
        assert!(!profile.exes.is_empty(), "{} has no exe", profile.name);
        assert!(
            profile.exes.iter().all(|exe| !exe.is_empty()),
            "{} lists an empty exe",
            profile.name
        );
        assert!(
            !profile.identities.is_empty(),
            "{} has no identity, so it can never match",
            profile.name
        );
        for pins in profile.identities {
            assert!(
                !pins.is_empty(),
                "{} has an empty identity, which never matches",
                profile.name
            );
            for pin in *pins {
                assert!(pin_proves_something(pin), "{} pins {pin}", profile.name);
            }
        }
    }
    let mut names: Vec<&str> = PROFILES.iter().map(|p| p.name).collect();
    names.sort_unstable();
    let count = names.len();
    names.dedup();
    assert_eq!(names.len(), count, "duplicate profile name");
}

#[test]
fn no_two_profiles_can_match_the_same_application() {
    // A Steam app id and an image pair sit outside the version resource, so a
    // process can carry one beside any version strings. Each identity is
    // therefore also tried with every such pin any profile names, so a
    // version-pinned profile and an app-id-pinned one for the same executable
    // cannot both match a process that carries both pins.
    let outside: Vec<&Pin> = PROFILES
        .iter()
        .flat_map(|p| p.identities.iter().copied().flatten())
        .filter(|pin| matches!(pin, Pin::SteamApp(_) | Pin::Image { .. }))
        .collect();
    for (i, profile) in PROFILES.iter().enumerate() {
        for pins in profile.identities {
            for exe in profile.exes {
                // The widest process this identity accepts: its own pins,
                // nothing else.
                let own = process(exe, pins.iter());
                assert!(
                    profile.matches(&own).is_some(),
                    "{} does not match its own identity {} under {exe}",
                    profile.name,
                    describe(pins.iter())
                );
                for extra in &outside {
                    let id = process(exe, pins.iter().chain([*extra]));
                    if profile.matches(&id).is_none() {
                        // A second app id or image replaced the identity's
                        // own: not this identity's process.
                        continue;
                    }
                    for (j, other) in PROFILES.iter().enumerate() {
                        assert!(
                            i == j || other.matches(&id).is_none(),
                            "{} and {} both match {exe} carrying {} and {extra}",
                            profile.name,
                            other.name,
                            describe(pins.iter())
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn every_identity_misses_with_any_one_of_its_pins_removed() {
    for profile in PROFILES {
        for pins in profile.identities {
            for removed in 0..pins.len() {
                let rest = || {
                    pins.iter()
                        .enumerate()
                        .filter(move |&(k, _)| k != removed)
                        .map(|(_, pin)| pin)
                };
                for exe in profile.exes {
                    let id = process(exe, rest());
                    assert!(
                        profile.matches(&id).is_none(),
                        "{} matches {exe} carrying only {}",
                        profile.name,
                        describe(rest())
                    );
                }
            }
        }
    }
}

#[test]
fn every_ported_profile_resolves_from_the_evidence_it_did_before() {
    let wow = blob(&[
        ("CompanyName", "Blizzard Entertainment"),
        ("ProductName", "World of Warcraft"),
    ]);
    let halo2 = blob(&[
        ("CompanyName", "Microsoft Corporation"),
        ("ProductName", "Halo 2 for Windows Vista"),
        ("OriginalFilename", "Halo2.exe"),
    ]);
    let cases = [
        ("csgo", steam("csgo.exe", "4465480")),
        ("csgo", steam("csgo.exe", "730")),
        ("left4dead", steam("left4dead.exe", "500")),
        ("fallout3", identity("Fallout3.exe", Some(&blob(&FALLOUT3)))),
        (
            "fallout3",
            identity("FalloutLauncher.exe", Some(&blob(&FALLOUT3_LAUNCHER))),
        ),
        (
            "falloutnv",
            identity("FalloutNV.exe", Some(&blob(&FALLOUTNV))),
        ),
        (
            "falloutnv",
            identity("FalloutNVLauncher.exe", Some(&blob(&FALLOUTNV_LAUNCHER))),
        ),
        ("gta-iv", identity("GTAIV.exe", Some(&blob(&GTA_IV)))),
        ("oblivion", identity("Oblivion.exe", Some(&blob(&OBLIVION)))),
        ("wow", identity("WoW.exe", Some(&wow))),
        ("halo2", identity("halo2.exe", Some(&halo2))),
    ];
    for (name, id) in &cases {
        assert_eq!(lookup(id).map(AppProfile::name), Some(*name), "{}", id.exe);
    }
}

/// The GOG release of POSTAL 2, patch 5100: its `TimeDateStamp` and `SizeOfImage`.
const POSTAL2_GOG_5100: (u32, u32) = (0x643F_FE0D, 0x5_F000);

#[test]
fn the_postal2_profile_matches_the_steam_release_and_the_gog_patch_5100_build() {
    assert!(parse(None, "", &[], None).shader_async_compile);
    for exe in ["Postal2.exe", "POSTAL2.EXE"] {
        // Neither carries version strings.
        for id in [
            AppIdentity::new(exe.to_owned(), None, Some("223470"), None),
            AppIdentity::new(exe.to_owned(), None, None, Some(POSTAL2_GOG_5100)),
        ] {
            let profile = lookup(&id).expect("the postal2 profile matches");
            assert_eq!(profile.name(), "postal2", "{exe}");
            // A typo in the settings string would keep the default, under
            // which surfaces drop out while their shaders build.
            assert!(
                !parse(Some(profile), "", &[], None).shader_async_compile,
                "{exe}"
            );
        }
    }
}

#[test]
fn the_postal2_profile_needs_its_app_id_or_its_exact_image() {
    let (stamp, size) = POSTAL2_GOG_5100;
    for app in [None, Some(""), Some("0"), Some("223471")] {
        for image in [
            None,
            Some((stamp + 1, size)),
            Some((stamp - 1, size)),
            Some((stamp, size + 1)),
            Some((stamp, size - 1)),
        ] {
            let id = AppIdentity::new("Postal2.exe".to_owned(), None, app, image);
            assert!(lookup(&id).is_none(), "{app:?} {image:x?}");
        }
    }
    // Another executable of the game's install, or Steam itself, keeps the
    // defaults under either identity.
    for exe in ["UCC.exe", "steam.exe"] {
        let by_app = AppIdentity::new(exe.to_owned(), None, Some("223470"), None);
        assert!(lookup(&by_app).is_none(), "{exe}");
        let by_image = AppIdentity::new(exe.to_owned(), None, None, Some(POSTAL2_GOG_5100));
        assert!(lookup(&by_image).is_none(), "{exe}");
    }
}

#[test]
fn a_profile_with_two_identities_matches_either_and_not_a_mix_of_them() {
    let two = AppProfile {
        name: "two",
        exes: &["two.exe"],
        identities: &[
            &[Pin::Company("Vendor"), Pin::Product("Game")],
            &[Pin::SteamApp(7), Pin::Image { stamp: 1, size: 2 }],
        ],
        settings: "",
    };
    for pins in two.identities {
        let id = process("two.exe", pins.iter());
        assert!(two.matches(&id).is_some(), "{}", describe(pins.iter()));
    }
    for mix in [
        [&Pin::Company("Vendor"), &Pin::SteamApp(7)],
        [&Pin::Product("Game"), &Pin::Image { stamp: 1, size: 2 }],
    ] {
        let id = process("two.exe", mix);
        assert!(two.matches(&id).is_none(), "{}", describe(mix));
    }
}

#[test]
fn an_empty_identity_never_matches() {
    let empty = AppProfile {
        name: "empty",
        exes: &["empty.exe"],
        identities: &[&[]],
        settings: "",
    };
    let blob = blob(&[("CompanyName", "Vendor"), ("ProductName", "Game")]);
    for id in [
        identity("empty.exe", None),
        identity("empty.exe", Some(&blob)),
        AppIdentity::new("empty.exe".to_owned(), None, Some("7"), Some((1, 2))),
    ] {
        assert!(empty.matches(&id).is_none());
    }
    let none = AppProfile {
        identities: &[],
        ..empty
    };
    assert!(none.matches(&identity("empty.exe", None)).is_none());
}

#[test]
fn the_halo_2_profile_matches_and_stops_trusting_the_lock_bounds() {
    let blob = blob(&[
        ("CompanyName", "Microsoft Corporation"),
        ("ProductName", "Halo 2 for Windows Vista"),
        ("OriginalFilename", "Halo2.exe"),
    ]);
    let id = identity("halo2.exe", Some(&blob));
    let profile = lookup(&id).expect("the halo2 profile matches");
    assert_eq!(profile.name(), "halo2");
    // The whole point of the entry: the default trusts the announced range and
    // this title writes past it, so a typo here would render a black world.
    assert!(!parse(None, "", &[], None).buffer_ignore_lock_bounds);
    assert!(parse(Some(profile), "", &[], None).buffer_ignore_lock_bounds);
    // A same-named binary from anyone else must not pick it up.
    let impostor = identity("halo2.exe", None);
    assert!(lookup(&impostor).is_none());
}

#[test]
fn the_gta_iv_profile_resolves_to_the_options_it_names() {
    let id = identity("GTAIV.exe", Some(&blob(&GTA_IV)));
    let profile = lookup(&id).expect("the profile matches its own fixture");
    let cfg = parse(Some(profile), "", &[], None);
    // A typo in a profile's settings string would leave every default in place,
    // so these four assertions are what pins the key spellings.
    assert_eq!(cfg.adapter_spoof, AdapterSpoof::Amd);
    assert!(!cfg.df_formats);
    assert!(!cfg.query_flush_immediate);
    assert!(cfg.depth_alias_same_size);
}

#[test]
fn the_oblivion_profile_resolves_to_the_nvidia_identity() {
    let id = identity("Oblivion.exe", Some(&blob(&OBLIVION)));
    let profile = lookup(&id).expect("the profile matches its own fixture");
    // A typo in the settings string would keep the stock `Driver` string, and
    // the game would stay at the level that greys its two shadow options.
    assert_eq!(parse(None, "", &[], None).adapter_spoof, AdapterSpoof::None);
    assert_eq!(
        parse(Some(profile), "", &[], None).adapter_spoof,
        AdapterSpoof::Nvidia
    );
}

/// A profile that sets two unrelated options, for the precedence cases.
const PROBE: AppProfile = AppProfile {
    name: "probe",
    exes: &["probe.exe"],
    identities: &[&[Pin::Company("Probe")]],
    settings: "cursor.scale=4;present.maxFps=30",
};

#[test]
fn a_profile_beats_the_defaults() {
    let cfg = parse(Some(&PROBE), "", &[], None);
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(4));
    assert_eq!(cfg.present_max_fps, 30);
}

#[test]
fn the_file_beats_a_profile_key_by_key() {
    let cfg = parse(Some(&PROBE), "cursor.scale = 2\n", &[], None);
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(2));
    // The key the file said nothing about keeps the profile's value.
    assert_eq!(cfg.present_max_fps, 30);
}

#[test]
fn the_env_beats_both() {
    let cfg = parse(
        Some(&PROBE),
        "cursor.scale = 2\n",
        &[],
        Some("cursor.scale=8;present.maxFps=0"),
    );
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(8));
    assert_eq!(cfg.present_max_fps, 0);
}

#[test]
fn a_variable_beats_a_profile_key_by_key() {
    let variables = [("MTLD3D_CONFIG_CURSOR_SCALE".to_owned(), "2".to_owned())];
    let cfg = parse(Some(&PROBE), "", &variables, None);
    assert_eq!(cfg.cursor_scale, CursorScale::Fixed(2));
    assert_eq!(cfg.present_max_fps, 30);
}

#[test]
fn a_malformed_profile_entry_does_not_derail_the_rest() {
    let broken = AppProfile {
        settings: "bogusKey=whatever;no equals sign;present.maxFps=45",
        ..PROBE
    };
    let cfg = parse(Some(&broken), "", &[], None);
    assert_eq!(cfg.present_max_fps, 45);
}

#[test]
fn a_builtin_profile_is_found_by_name_alone() {
    let wow = builtin("wow").expect("the wow profile ships");
    assert_eq!(wow.name(), "wow");
    assert!(wow.settings().contains("query.eventImmediate=true"));
    assert!(
        builtin("WoW.exe").is_none(),
        "an executable name is not a profile name"
    );
}
