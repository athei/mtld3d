//! The [`Mtld3dConfig`] an `IDirect3D9` resolves at `Direct3DCreate9`.
//!
//! Four lookups feed it. The built-in [`AppProfile`] for this application, if
//! it has one, comes from the executable's name, the version resource and the
//! link stamp and size of the image the loader mapped, and the `SteamAppId`
//! variable of the process's Windows environment. The optional `mtld3d.conf` is
//! `std::env::current_exe()` -> strip basename -> join `mtld3d.conf`; a missing
//! file is fine. An environment variable per option, `MTLD3D_CONFIG_<KEY>`,
//! beats both, and the `MTLD3D_CONFIG` variable, when set, beats all three.
//! See `mtld3d.conf` at the repo root for the user-facing sample with
//! documented keys and defaults.
//!
//! Resolved at the top of `Direct3DCreate9`, once per interface, so option
//! resolution and the per-key info log fire before the interface answers
//! anything; the interface owns the result and hands it to each device it
//! creates.

use std::path::PathBuf;

use log::info;
use mtld3d_core::{
    app_profile::{AppIdentity, AppProfile},
    config::{Mtld3dConfig, VARIABLE_PREFIX, log_options, parse},
};

use crate::LOG_TARGET;

/// Resolve the configuration for a new `IDirect3D9`.
///
/// Reads the profile, the file and the environment afresh each time, so a
/// process that creates several interfaces gives each the options in force
/// when it was created.
pub fn load() -> Mtld3dConfig {
    let cfg = resolve();
    log_options(&cfg);
    cfg
}

/// The profile, the file and the environment, combined.
pub fn resolve() -> Mtld3dConfig {
    let env_override = std::env::var("MTLD3D_CONFIG")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let profile = app_profile();
    let file_src = read_conf_file();
    let variables = option_variables();
    if let Some(env) = &env_override {
        info!(target: LOG_TARGET, "mtld3d.conf: applying MTLD3D_CONFIG overrides: {env}");
    }
    parse(
        profile,
        file_src.as_deref().unwrap_or(""),
        &variables,
        env_override.as_deref(),
    )
}

/// The `MTLD3D_CONFIG_<KEY>` variables that hold a value, sorted by name.
///
/// A name or value that is not Unicode is taken lossily, so the parser warns
/// about it like about any other it does not know.
fn option_variables() -> Vec<(String, String)> {
    let mut variables: Vec<(String, String)> = std::env::vars_os()
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.to_string_lossy().into_owned(),
            )
        })
        .filter(|(name, value)| name.starts_with(VARIABLE_PREFIX) && !value.trim().is_empty())
        .collect();
    variables.sort_unstable();
    for (name, value) in &variables {
        info!(target: LOG_TARGET, "mtld3d.conf: applying {name}={value}");
    }
    variables
}

/// The built-in profile for the executable this library was loaded into.
fn app_profile() -> Option<&'static AppProfile> {
    let exe = std::env::current_exe().ok()?;
    let name = exe.file_name()?.to_string_lossy().into_owned();
    let blob = crate::platform::main_image_version_blob();
    let steam_app = std::env::var("SteamAppId").ok();
    mtld3d_core::app_profile::lookup(&AppIdentity::new(
        name,
        blob.as_deref(),
        steam_app.as_deref(),
        crate::platform::main_image_stamp(),
    ))
}

fn read_conf_file() -> Option<String> {
    let Some(path) = conf_path() else {
        info!(
            target: LOG_TARGET,
            "mtld3d.conf: current_exe() unavailable — using defaults"
        );
        return None;
    };
    match std::fs::read_to_string(&path) {
        Ok(src) => {
            info!(target: LOG_TARGET, "mtld3d.conf: loaded from {}", path.display());
            Some(src)
        }
        Err(e) => {
            info!(
                target: LOG_TARGET,
                "mtld3d.conf: not loaded from {} ({e}) — using defaults",
                path.display()
            );
            None
        }
    }
}

fn conf_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let parent = exe.parent()?;
    Some(parent.join("mtld3d.conf"))
}
