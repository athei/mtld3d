//! The rate in hertz is the decimal the user wrote, and prints as it.

use super::hz;

#[test]
fn the_rate_in_hertz_prints_as_the_decimal_written() {
    for (micro_hz, printed) in [
        (0, "0"),
        (60_000_000, "60"),
        (1_000_000_000, "1000"),
        (59_940_000, "59.94"),
        (119_982_180, "119.98218"),
        (50_000_001, "50.000001"),
        (500_000, "0.5"),
    ] {
        assert_eq!(hz(micro_hz).to_string(), printed);
    }
    assert_eq!(hz(59_940_000).to_bits(), 59.94_f64.to_bits());
}
