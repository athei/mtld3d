//! A rate in micro-hertz, the unit `present.clock` crosses the boundary in.
//!
//! The clock is a decimal rate (`59.94`, `119.98218`) held in a `u32` at six
//! decimal places: 1000 Hz, the highest rate the config takes, is 10^9 and
//! fits. [`hz`] prints as the decimal the user wrote, `60` for a whole rate,
//! so log lines take it as it is.

/// Micro-hertz in one hertz.
pub const MICRO_HZ_PER_HZ: u32 = 1_000_000;

/// `micro_hz` in hertz.
#[must_use]
pub fn hz(micro_hz: u32) -> f64 {
    f64::from(micro_hz) / f64::from(MICRO_HZ_PER_HZ)
}

#[cfg(test)]
mod tests;
