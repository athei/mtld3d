//! What the fixed-function pixel pipeline of D3D9 returns for a pixel.
//!
//! The rules come from the D3D9 documentation of the texture stage states,
//! and where it is silent from what hardware does. Two rules are the
//! renderer's own: the sum with the specular colour is limited before fog
//! blends it, and a texture that is not bound reads as zero where an
//! operation needs it without naming it as an argument.

use mtld3d_types::{
    D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE,
    D3DTA_SELECTMASK, D3DTA_SPECULAR, D3DTA_TEMP, D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_ADD,
    D3DTOP_ADDSIGNED, D3DTOP_ADDSIGNED2X, D3DTOP_ADDSMOOTH, D3DTOP_BLENDCURRENTALPHA,
    D3DTOP_BLENDDIFFUSEALPHA, D3DTOP_BLENDFACTORALPHA, D3DTOP_BLENDTEXTUREALPHA,
    D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_BUMPENVMAP, D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_DISABLE,
    D3DTOP_DOTPRODUCT3, D3DTOP_LERP, D3DTOP_MODULATE, D3DTOP_MODULATE2X, D3DTOP_MODULATE4X,
    D3DTOP_MODULATEALPHA_ADDCOLOR, D3DTOP_MODULATECOLOR_ADDALPHA, D3DTOP_MODULATEINVALPHA_ADDCOLOR,
    D3DTOP_MODULATEINVCOLOR_ADDALPHA, D3DTOP_MULTIPLYADD, D3DTOP_SELECTARG1, D3DTOP_SELECTARG2,
    D3DTOP_SUBTRACT,
};

use super::{
    super::{
        super::image::Image,
        epilogue::{encoded, fog_at, fogged, passes},
        number::{Number, Row, Truth, ZERO_ROW, dot, each, row, xyz},
        textures::{Level, Reading, Slot},
    },
    vertex::{Fog, STAGES, color},
};

/// `D3DTSS_COLOROP` or `D3DTSS_ALPHAOP` with the arguments 0, 1 and 2.
#[derive(Debug)]
pub struct Operation {
    pub op: u32,
    pub arguments: [u32; 3],
}

impl Operation {
    /// The arguments the operation reads.
    pub fn read(&self) -> impl Iterator<Item = u32> {
        let reads = match self.op {
            D3DTOP_SELECTARG1 => [false, true, false],
            D3DTOP_SELECTARG2 => [false, false, true],
            D3DTOP_MULTIPLYADD | D3DTOP_LERP => [true; 3],
            _ => [false, true, true],
        };
        let arguments = self.arguments.into_iter().zip(reads);
        arguments.filter_map(|(argument, is_read)| is_read.then_some(argument))
    }
}

/// How the texture of a stage is read.
// Clone, Copy: two bytes, picked from a list of the kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Texture {
    Flat,
    /// As [`Self::Flat`], with numbers from minus two to two.
    Signed,
    Cube,
    Volume,
    /// A depth texture that compares the third coordinate with its texel.
    Shadow,
    /// A depth texture that gives its texel in every lane, or in red alone.
    Depth {
        is_red: bool,
    },
    /// Fetch4: a lane of four texels of [`Self::Flat`], the last or the first.
    Four {
        is_alpha: bool,
    },
}

impl Texture {
    pub const fn image(self) -> Image {
        match self {
            Self::Flat | Self::Four { .. } => Image::Varied,
            Self::Signed => Image::Signed,
            Self::Cube => Image::Cube,
            Self::Volume => Image::Volume,
            Self::Shadow | Self::Depth { .. } => Image::Depth,
        }
    }

    /// What a stage gets of it at the top level.
    fn look_up(self, [x, y, z]: [Number; 3]) -> Row {
        let slot = Slot {
            image: self.image(),
            reading: match self {
                Self::Flat | Self::Signed | Self::Cube | Self::Volume => Reading::Color,
                Self::Shadow => Reading::Compare,
                Self::Depth { is_red: false } => Reading::Depth,
                Self::Depth { is_red: true } => Reading::RedDepth,
                Self::Four { is_alpha } => Reading::Four {
                    lane: if is_alpha { 3 } else { 0 },
                },
            },
            offset: [0.0; 2],
            bias: 0.0,
            gradient_scale: 1.0,
            level_bias: 0.0,
            finest: 0.0,
            is_projected: false,
            has_bias_table: false,
        };
        slot.sample([x, y, z, Number::ZERO], &Level::Explicit(Number::ZERO))
    }
}

bitflags::bitflags! {
    #[derive(Debug)]
    pub struct StageFlags: u8 {
        /// `D3DTSS_RESULTARG` is `D3DTA_TEMP`.
        const TEMPORARY = 1 << 0;
        /// `D3DTTFF_PROJECTED`.
        const PROJECTED = 1 << 1;
    }
}

#[derive(Debug)]
pub struct Stage {
    pub color: Operation,
    pub alpha: Operation,
    pub flags: StageFlags,
    /// `D3DTSS_CONSTANT`.
    pub constant: u32,
    pub texture: Option<Texture>,
    /// `D3DTSS_BUMPENVMAT00`, `01`, `10` and `11`.
    pub bump: [f32; 4],
    /// `D3DTSS_BUMPENVLSCALE` and `D3DTSS_BUMPENVLOFFSET`.
    pub luminance: [f32; 2],
}

impl Stage {
    /// Whether the stage moves the coordinate of the next one and has no colour.
    pub const fn is_bump(&self) -> bool {
        matches!(
            self.color.op,
            D3DTOP_BUMPENVMAP | D3DTOP_BUMPENVMAPLUMINANCE
        )
    }
}

/// Fog as the pixel sees it.
#[derive(Debug)]
pub struct PixelFog {
    pub color: u32,
    /// Fog of the pixel's own depth, with the bias of that depth; else the vertex has the factor.
    pub table: Option<(Fog, f32)>,
    /// Whether the depth is `w`, as it is with a perspective projection.
    pub reads_w: bool,
}

bitflags::bitflags! {
    /// The states of the end of the pipeline that are on or off.
    #[derive(Debug)]
    pub struct Flags: u8 {
        /// `D3DRS_SPECULARENABLE`.
        const ADDS_SPECULAR = 1 << 0;
        /// `D3DRS_SRGBWRITEENABLE`.
        const SRGB = 1 << 1;
    }
}

#[derive(Debug)]
pub struct State {
    pub stages: [Stage; STAGES],
    /// `D3DRS_TEXTUREFACTOR`.
    pub factor: u32,
    pub flags: Flags,
    /// `D3DRS_ALPHAFUNC` and `D3DRS_ALPHAREF`, where `D3DRS_ALPHATESTENABLE` is on.
    pub alpha_test: Option<(u32, u8)>,
    pub fog: Option<PixelFog>,
}

/// What a pixel gets from the vertices.
pub struct Pixel {
    pub colors: [Row; 2],
    pub coordinates: [Row; STAGES],
    pub fog: Number,
    pub depth: Number,
    pub w: Number,
}

struct Registers {
    colors: [Row; 2],
    current: Row,
    temporary: Row,
    factor: Row,
    constant: Row,
    /// `None` for a stage without a texture.
    texel: Option<Row>,
}

/// The colour of a pixel and whether the alpha test keeps it.
pub fn run(state: &State, pixel: &Pixel) -> (Truth, Row) {
    let mut registers = Registers {
        colors: pixel.colors,
        current: pixel.colors[0],
        temporary: [Number::ZERO; 4],
        factor: color(state.factor),
        constant: [Number::ZERO; 4],
        texel: None,
    };
    let mut displacing: Option<&Stage> = None;
    for (index, stage) in state.stages.iter().enumerate() {
        if stage.color.op == D3DTOP_DISABLE {
            break;
        }
        let previous = registers.texel.unwrap_or(ZERO_ROW);
        registers.texel = stage.texture.map(|texture| {
            let coordinate = pixel.coordinates[index];
            sample(stage, texture, coordinate, displacing, previous)
        });
        // The text is silent about a missing texture. Both of Microsoft's devices
        // end the stages where the colour names one, as at D3DTOP_DISABLE.
        if names_missing(&stage.color, &registers) {
            break;
        }
        if stage.is_bump() {
            // Of two in a row both devices let only the first displace. One
            // without a texture has nothing to displace with and does not count.
            let is_second = displacing.is_some_and(|before| before.texture.is_some());
            displacing = (!is_second).then_some(stage);
            continue;
        }
        displacing = None;
        registers.constant = color(stage.constant);
        combine(stage, &mut registers);
    }
    finish(state, pixel, registers.current)
}

fn finish(state: &State, pixel: &Pixel, mut result: Row) -> (Truth, Row) {
    if state.flags.contains(Flags::ADDS_SPECULAR) {
        for lane in 0..3 {
            result[lane] = (result[lane] + pixel.colors[1][lane]).saturate();
        }
    }
    let is_kept = state
        .alpha_test
        .map_or(Truth::Yes, |(function, reference)| {
            passes(function, result[3], (f32::from(reference) / 255.0).into())
        });
    if let Some(fog) = &state.fog {
        let factor = match &fog.table {
            None => pixel.fog.saturate(),
            Some((table, bias)) => {
                let depth = if fog.reads_w {
                    pixel.w
                } else {
                    pixel.depth + (*bias).into()
                };
                fog_at(table.mode, table.range(), depth)
            }
        };
        result = fogged(result, color(fog.color), factor);
    }
    if state.flags.contains(Flags::SRGB) {
        result = encoded(result);
    }
    (is_kept, result)
}

/// `weight` of the first number and the rest of the second.
fn blend(first: Number, second: Number, weight: Number) -> Number {
    first * weight + second * (Number::ONE - weight)
}

/// Write the results of both operations, which read the registers from before the stage.
fn combine(stage: &Stage, registers: &mut Registers) {
    let color = operate(&stage.color, registers);
    let own = if stage.flags.contains(StageFlags::TEMPORARY) {
        registers.temporary
    } else {
        registers.current
    };
    let alpha = match stage.alpha.op {
        // A dot product of the colours writes the alpha too, whatever its operation.
        _ if stage.color.op == D3DTOP_DOTPRODUCT3 => color[3],
        D3DTOP_DISABLE => own[3],
        _ => operate(&stage.alpha, registers)[3],
    };
    // The text only recommends to limit what a stage hands on. Both of
    // Microsoft's devices do it for every operation, but not for a texel that is read.
    let result = [color[0], color[1], color[2], alpha].map(Number::saturate);
    if stage.flags.contains(StageFlags::TEMPORARY) {
        registers.temporary = result;
    } else {
        registers.current = result;
    }
}

/// Whether an operation reads an argument that names a texture the stage does not have.
fn names_missing(operation: &Operation, registers: &Registers) -> bool {
    let names = |argument: u32| argument & D3DTA_SELECTMASK == D3DTA_TEXTURE;
    registers.texel.is_none() && operation.read().any(names)
}

fn argument(argument: u32, registers: &Registers) -> Row {
    let mut value = match argument & D3DTA_SELECTMASK {
        D3DTA_DIFFUSE => registers.colors[0],
        D3DTA_CURRENT => registers.current,
        D3DTA_TEXTURE => registers.texel.unwrap_or(ZERO_ROW),
        D3DTA_TFACTOR => registers.factor,
        D3DTA_SPECULAR => registers.colors[1],
        D3DTA_TEMP => registers.temporary,
        D3DTA_CONSTANT => registers.constant,
        other => unreachable!("no argument {other}"),
    };
    if argument & D3DTA_COMPLEMENT != 0 {
        value = value.map(|lane| Number::ONE - lane);
    }
    if argument & D3DTA_ALPHAREPLICATE != 0 {
        value = [value[3]; 4];
    }
    value
}

/// The result of an operation in every lane, before its limit.
fn operate(operation: &Operation, registers: &Registers) -> Row {
    // The devices differ about an alpha of a missing texture. The project keeps what it had.
    if names_missing(operation, registers) {
        return registers.current;
    }
    let [third, first, second] = operation.arguments.map(|own| argument(own, registers));
    let texel = registers.texel.unwrap_or(ZERO_ROW);
    let [half, one, two, four] = [0.5, 1.0, 2.0, 4.0].map(Number::exact);
    let alpha = first[3];
    let lanes = |lane: &dyn Fn(Number, Number) -> Number| each(first, second, lane);
    let mixed = |weight: Number| each(first, second, |a, b| blend(a, b, weight));
    match operation.op {
        D3DTOP_SELECTARG1 => first,
        D3DTOP_SELECTARG2 => second,
        D3DTOP_MODULATE => lanes(&|a, b| a * b),
        D3DTOP_MODULATE2X => lanes(&|a, b| a * b * two),
        D3DTOP_MODULATE4X => lanes(&|a, b| a * b * four),
        D3DTOP_ADD => lanes(&|a, b| a + b),
        D3DTOP_SUBTRACT => lanes(&|a, b| a - b),
        D3DTOP_ADDSIGNED => lanes(&|a, b| a + b - half),
        D3DTOP_ADDSIGNED2X => lanes(&|a, b| (a + b - half) * two),
        D3DTOP_ADDSMOOTH => lanes(&|a, b| a + b * (one - a)),
        D3DTOP_BLENDDIFFUSEALPHA => mixed(registers.colors[0][3]),
        D3DTOP_BLENDTEXTUREALPHA => mixed(texel[3]),
        D3DTOP_BLENDFACTORALPHA => mixed(registers.factor[3]),
        D3DTOP_BLENDCURRENTALPHA => mixed(registers.current[3]),
        D3DTOP_BLENDTEXTUREALPHAPM => lanes(&|a, b| a + b * (one - texel[3])),
        D3DTOP_MODULATEALPHA_ADDCOLOR => lanes(&|a, b| a + alpha * b),
        D3DTOP_MODULATECOLOR_ADDALPHA => lanes(&|a, b| a * b + alpha),
        D3DTOP_MODULATEINVALPHA_ADDCOLOR => lanes(&|a, b| (one - alpha) * b + a),
        D3DTOP_MODULATEINVCOLOR_ADDALPHA => lanes(&|a, b| (one - a) * b + alpha),
        D3DTOP_DOTPRODUCT3 => {
            let [first, second] = [first, second].map(|color| xyz(color).map(|lane| lane - half));
            [dot(first, second) * four; 4]
        }
        D3DTOP_MULTIPLYADD => std::array::from_fn(|lane| third[lane] + first[lane] * second[lane]),
        D3DTOP_LERP => std::array::from_fn(|lane| blend(first[lane], second[lane], third[lane])),
        other => unreachable!("no operation {other}"),
    }
}

/// The texel of a stage, moved and scaled by the bump stage in front of it.
fn sample(
    stage: &Stage,
    texture: Texture,
    coordinate: Row,
    displacing: Option<&Stage>,
    displacement: Row,
) -> Row {
    let [mut x, mut y, mut z, w] = coordinate;
    // The coordinate of a cube is a direction, which no division changes.
    if stage.flags.contains(StageFlags::PROJECTED) && texture != Texture::Cube {
        match w.is_zero() {
            Truth::Yes => [x, y, z] = [Number::ZERO; 3],
            Truth::No => [x, y, z] = [x / w, y / w, z / w],
            Truth::Open => return [Number::UNKNOWN; 4],
        }
    }
    let Some(bump) = displacing else {
        return texture.look_up([x, y, z]);
    };
    let [m00, m01, m10, m11] = row(bump.bump);
    let [right, down, luminance, _] = displacement;
    // The displacement is not divided.
    x = x + m00 * right + m10 * down;
    y = y + m01 * right + m11 * down;
    let texel = texture.look_up([x, y, z]);
    if bump.color.op != D3DTOP_BUMPENVMAPLUMINANCE {
        return texel;
    }
    let [scale, offset] = bump.luminance.map(Number::from);
    let factor = (luminance * scale + offset).saturate();
    // The text scales the colour. Both of Microsoft's devices leave alpha alone.
    let [red, green, blue, alpha] = texel;
    [red * factor, green * factor, blue * factor, alpha]
}
