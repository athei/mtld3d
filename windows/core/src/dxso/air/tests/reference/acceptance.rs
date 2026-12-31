//! Whether the devices of Microsoft take the random shaders.
//!
//! A shader they refuse is one no game has, and it is not drawn, so its seed
//! would pass without a look at it.

use super::{
    super::scene::Devices,
    generator::{self, Profile},
};

/// Seeds per profile, many more than the tests draw.
const SEEDS: u64 = 1_000;

#[test]
fn the_devices_take_the_random_shaders() {
    let devices = Devices::new();
    let mut refused = Vec::new();
    for profile in Profile::ALL {
        for seed in 0..SEEDS {
            let program = if profile.is_vertex() {
                generator::vertex(profile, seed).program
            } else {
                generator::pixel(profile, seed).program
            };
            let result = devices.accept_shader(profile.is_vertex(), &program.tokens());
            if let Err(reason) = result {
                refused.push(format!("{profile:?} {seed}: {reason}"));
            }
        }
    }
    let count = refused.len();
    refused.truncate(10);
    assert!(refused.is_empty(), "{count} refused: {refused:#?}");
}
