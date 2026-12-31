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

/// The MSL of a vertex shader of model 1 with the rules AIR takes from D3D9.
///
/// - `logp` has four results. MSL writes `log` alike, so the opcodes of the
///   shader tell the two apart.
/// - The power of the whole part in `expp` is exact, where `exp2` can be a last
///   bit off.
pub fn change_vertices_of_model_one(
    source: &str,
    opcodes: impl Iterator<Item = impl Debug>,
) -> String {
    const LOGARITHM: &str = "float4(mtld3d_log(";
    const HEAD: &str = "using namespace metal;\n";
    const POWER: &str = "float4(exp2(floor(";
    const EXACT_POWER: &str = "float4(power_of_whole(floor(";
    const FUNCTIONS: &str = "
float power_of_whole(float whole) {
    return as_type<float>((int(clamp(whole, -127.0, 128.0)) + 127) << 23);
}
float4 split_logarithm(float size) {
    int bits = as_type<int>(size);
    float mantissa = as_type<float>((bits & 0x7FFFFF) | 0x3F800000);
    return (bits >> 23) == 0 ? float4(-1e19, 1.0, -1e19, 1.0)
        : float4((bits >> 23) - 127, mantissa, log2(size), 1.0);
}
";
    let (head, body) = source.split_once(HEAD).expect("the head of an MSL source");
    let body = body.replace(POWER, EXACT_POWER);
    let mut parts = body.split(LOGARITHM);
    let mut result = format!(
        "{head}{HEAD}{FUNCTIONS}{}",
        parts.next().unwrap_or_default()
    );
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

/// The MSL of a fixed-function vertex stage with the rules AIR takes from D3D9.
///
/// - The light of a long normal has no limit but that of the sum.
/// - A light reaches a vertex exactly at the end of its range. MSL compares a
///   root that can be a last bit too long.
/// - The alpha of a lit specular colour is that of its material.
/// - A matrix leaves the normal as it is where its determinant is zero, not near it.
/// - A sphere map has two lanes, and its centre for a reflection along the view axis.
/// - A far reflection, which `is_far` asks for, starts from the view axis.
/// - A result the stage does not set is zero. MSL leaves it undefined, and what
///   it holds then depends on the GPU.
///
/// A line the MSL emitter writes in another way stays as it is, and the
/// stages then differ.
pub fn change_vertices(source: &str, is_far: bool) -> String {
    const SPECULAR: &str = "    out.color1 = saturate(specAccum * ";
    const REFLECTED: &str = "float3 E_tci = normalize(posEye);";
    const MAP: &str = " = float4(R_tci.xy / m_tci + 0.5, 0.0, 0.0);";
    let mut result = String::new();
    let mut map = None;
    for line in source.lines() {
        let trimmed = line.trim_start();
        if let Some(name) = trimmed.strip_suffix(MAP) {
            map = Some(name);
        }
        let material = line.strip_prefix(SPECULAR);
        if line == "    Varyings out;" {
            result += "    Varyings out = {};";
        } else if let Some(material) = material.and_then(|rest| rest.strip_suffix(");")) {
            let color = ["specAccum.rgb * ", material, ".rgb, ", material, ".a"].concat();
            result.extend(["    out.color1 = saturate(float4(", &color, "));"]);
        } else if trimmed == "float ndotl = clamp(dot(n, L), 0.0, 1.0);" {
            result += "float ndotl = max(dot(n, L), 0.0);";
        } else if trimmed == "atten *= step(dist, atten_k.w);" {
            result += "float range_k = min(atten_k.w, 1.8446743e19);";
            result += " atten *= dot(toL, toL) <= range_k * abs(range_k) ? 1.0 : 0.0;";
        } else if trimmed == "float3 n = (abs(nwvdet) > 1e-12)" {
            result += "float3 n = (nwvdet != 0.0)";
        } else if trimmed.starts_with(": float3(dot(float3(vs_c[0].x") {
            result += ": in.v1.xyz;";
        } else if trimmed.starts_with("float m_tci = ") {
            result += line;
            result += " m_tci = max(m_tci, 1e-15);";
        } else if is_far && trimmed == REFLECTED {
            result += "float3 E_tci = float3(0.0, 0.0, 1.0);";
        } else if let Some(name) = map {
            result += &line
                .replace(&format!("{name}[3] = 1.0;"), &format!("{name}[2] = 1.0;"))
                .replace(
                    &format!("float4({name}.xyz, {name}.z)"),
                    &format!("float4({name}.xyz, {name}.y)"),
                );
        } else {
            result += line;
        }
        result.push('\n');
    }
    result
}
