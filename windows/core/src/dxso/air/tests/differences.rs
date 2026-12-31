//! What AIR computes otherwise than the MSL emitter on purpose, written into MSL.
//!
//! `examples/air_parity.rs` includes this file too, so its twins and those
//! of the tests are the same.

use std::fmt::Debug;

/// The MSL of a shader of model 1 with its last colour limited to 0 to 1.
pub fn limit_last_color(source: &str) -> String {
    let (body, end) = source
        .split_once("oC0 = r[0];")
        .expect("the colour of model 1");
    format!("{body}oC0 = saturate(r[0]);{end}")
}

/// The MSL of a vertex shader of model 1 with the four results of `logp`.
///
/// MSL writes `log` alike, so the opcodes of the shader tell the two apart.
pub fn split_logarithms(source: &str, opcodes: impl Iterator<Item = impl Debug>) -> String {
    const LOGARITHM: &str = "float4(mtld3d_log(";
    const HEAD: &str = "using namespace metal;\n";
    const FUNCTION: &str = "
float4 split_logarithm(float size) {
    int bits = as_type<int>(size);
    float mantissa = as_type<float>((bits & 0x7FFFFF) | 0x3F800000);
    return (bits >> 23) == 0 ? float4(-1e19, 1.0, -1e19, 1.0)
        : float4((bits >> 23) - 127, mantissa, log2(size), 1.0);
}
";
    let (head, body) = source.split_once(HEAD).expect("the head of an MSL source");
    let mut parts = body.split(LOGARITHM);
    let mut result = format!("{head}{HEAD}{FUNCTION}{}", parts.next().unwrap_or_default());
    let logarithms = opcodes
        .map(|opcode| format!("{opcode:?}"))
        .filter(|name| name.starts_with("Log"));
    for (part, name) in parts.zip(logarithms) {
        result += if name == "LogP" {
            "float4(split_logarithm("
        } else {
            LOGARITHM
        };
        result += part;
    }
    result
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
