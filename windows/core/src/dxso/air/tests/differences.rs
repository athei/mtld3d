//! What AIR computes otherwise than the MSL emitter on purpose, written into MSL.
//!
//! `examples/air_parity.rs` includes this file too, so its twins and those
//! of the tests are the same.

/// The MSL of a shader of model 1 with its last colour limited to 0 to 1.
pub fn limit_last_color(source: &str) -> String {
    let (body, end) = source
        .split_once("oC0 = r[0];")
        .expect("the colour of model 1");
    format!("{body}oC0 = saturate(r[0]);{end}")
}

/// The MSL of a fixed-function stage with the limits and the luminance of AIR.
///
/// The result of every texture stage is limited to 0 to 1, and the luminance
/// of a bump stage leaves the alpha alone.
pub fn change_stages(source: &str) -> String {
    let lines = source.lines().map(|line| {
        if let Some((texel, luminance)) = line.split_once(" *= ") {
            return format!("{texel}.rgb *= {luminance}\n");
        }
        let assigned = ["    current = ", "    temp = "]
            .into_iter()
            .find_map(|register| Some((register, line.strip_prefix(register)?)));
        assigned
            .and_then(|(register, value)| Some((register, value.strip_suffix(';')?)))
            .map_or_else(
                || format!("{line}\n"),
                |(register, value)| format!("{register}saturate({value});\n"),
            )
    });
    lines.collect()
}
