//! The vertex stage: its signature and its outputs.

use super::{
    super::{
        super::{
            FfVsKey, MAX_LINKED_INPUTS,
            ff::{FF_PASSTHROUGH_ATTR_BASE, MAX_BLENDED_MATRICES, SUPPLIED_FOG},
            ir::DeclUsage,
            link::Semantic,
        },
        AirError, Argument, FunctionBuilder, Intrinsic, Stage, Value,
        linkage::{COLOR, FIXED, FOG, POINT_SIZE, POSITION, TEXCOORD, fixed_member},
        parts::{Lanes, load_row},
        vertex_stage::{End, Results},
    },
    vector::{Vector, split},
};
use crate::vs_draw::MAX_CLIP_PLANES;

/// Texture stages of the pipeline, and coordinate sets of a vertex.
pub const STAGES: usize = 8;

/// The vertex attribute of each input.
const PASSTHROUGH_INPUTS: u8 = FF_PASSTHROUGH_ATTR_BASE.to_le_bytes()[0];
const POSITION_INPUT: u8 = 0;
const NORMAL_INPUT: u8 = 1;
const COLOR_INPUTS: [u8; 2] = [2, 3];
const COORDINATE_INPUTS: u8 = 4;
const WEIGHT_INPUT: u8 = 12;
const INDEX_INPUT: u8 = 13;
const POINT_SIZE_INPUT: u8 = 14;

/// The attributes the vertex has, as `float4`s.
pub struct Attributes {
    pub position: Value,
    pub normal: Option<Value>,
    pub colors: [Option<Value>; 2],
    pub coordinates: [Option<Value>; STAGES],
    pub weights: Option<Value>,
    pub indices: Option<Value>,
    pub point_size: Option<Value>,
    passthrough: [Option<Value>; MAX_LINKED_INPUTS],
}

/// A vertex stage under construction.
pub struct Vertex<'a> {
    pub builder: &'a mut FunctionBuilder,
    /// The canonical key: it names nothing the stage does not read.
    pub key: &'a FfVsKey,
    pub attributes: Attributes,
    pub end: End,
    /// The normal in eye space, after its first use.
    pub normal: Option<Vector>,
}

/// Build the vertex stage of a key.
///
/// The state code builds none of the keys this refuses, and the reader of the
/// shader cache drops a record with one.
pub fn lower(builder: &mut FunctionBuilder, key: &FfVsKey) -> Result<(), AirError> {
    if usize::from(key.clip_plane_count) > MAX_CLIP_PLANES {
        return Err(AirError::Unsupported("more than six clip planes"));
    }
    if key.vertex_blend_count > MAX_BLENDED_MATRICES {
        return Err(AirError::Unsupported("more than four blended matrices"));
    }
    let key = &key.canonical();
    builder.begin(Stage::Vertex);
    builder.allow_non_finite();
    let attributes = Attributes::declare(builder, key);
    let end = End::declare(builder);
    let zero = builder.f32(0.0);
    let mut stage = Vertex {
        builder,
        key,
        attributes,
        end,
        normal: None,
    };
    let mut places = [[zero; 4]; FIXED + MAX_LINKED_INPUTS];
    let coordinates = usize::from(key.tex_coord_count).min(STAGES);
    let mut eye = [zero; 4];
    if key.has_rhw() {
        places[POSITION] = stage.screen_position();
        places[COLOR..][..2].copy_from_slice(&stage.vertex_colors());
        for (index, place) in places[TEXCOORD..][..coordinates].iter_mut().enumerate() {
            *place = stage.screen_coordinate(index);
        }
    } else {
        eye = stage.eye_position();
        places[POSITION] = stage.clip_position(&eye);
        places[COLOR..][..2].copy_from_slice(&stage.colors(&eye));
        for (index, place) in places[TEXCOORD..][..coordinates].iter_mut().enumerate() {
            *place = stage.coordinate(index, &eye);
        }
    }
    places[FOG] = stage.fog(&eye)?;
    places[POINT_SIZE][0] = stage.point_size(&eye);

    let mut extras = [Semantic::new(DeclUsage::Position, 0); MAX_LINKED_INPUTS];
    let extras = stage.pass_through(&mut places, &mut extras)?;
    let clip_position = if key.clip_plane_count == 0 {
        eye
    } else {
        stage.end.world_position(stage.builder, &eye)
    };
    let results = Results {
        places: &mut places,
        extras,
        clip_position,
        clip_plane_count: key.clip_plane_count,
        is_pretransformed: key.has_rhw(),
    };
    stage.end.finish(stage.builder, results);
    Ok(())
}

impl Attributes {
    /// Add the attributes the draw feeds; the backward pass drops the ones nothing reads.
    fn declare(builder: &mut FunctionBuilder, key: &FfVsKey) -> Self {
        let mut attribute =
            |is_fed: bool, index| is_fed.then(|| builder.argument(Argument::Attribute(index)));
        let is_blended = key.vertex_blend_count > 0;
        let normal = attribute(key.has_normal(), NORMAL_INPUT);
        let [diffuse, specular] = COLOR_INPUTS;
        let colors = [
            attribute(key.has_color0(), diffuse),
            attribute(key.has_color1(), specular),
        ];
        let mut coordinates = [None; STAGES];
        for (index, coordinate) in (0..).zip(&mut coordinates) {
            *coordinate = attribute(index < key.input_tex_coord_count, COORDINATE_INPUTS + index);
        }
        let has_weights = is_blended && key.declared_weights_count > 0;
        let weights = attribute(has_weights, WEIGHT_INPUT);
        let indices = attribute(is_blended && key.declared_indices(), INDEX_INPUT);
        let point_size = attribute(key.has_psize(), POINT_SIZE_INPUT);
        let mut passthrough = [None; MAX_LINKED_INPUTS];
        let codes = key.passthrough.iter().take_while(|&&code| code != 0);
        for ((index, input), _) in (PASSTHROUGH_INPUTS..).zip(&mut passthrough).zip(codes) {
            *input = attribute(true, index);
        }
        Self {
            position: builder.argument(Argument::Attribute(POSITION_INPUT)),
            normal,
            colors,
            coordinates,
            weights,
            indices,
            point_size,
            passthrough,
        }
    }
}

impl Vertex<'_> {
    /// Row `index` of the constants.
    pub fn row(&mut self, index: u16) -> Value {
        load_row(self.builder, self.end.float, index)
    }

    /// The first three lanes of a row of the constants.
    pub fn vector_row(&mut self, index: u16) -> Vector {
        let row = self.row(index);
        [0, 1, 2].map(|lane| self.builder.extract(row, lane))
    }

    /// The colours of the vertex: white and black where it has none.
    ///
    /// An interpolated colour of the pipeline lies between zero and one,
    /// which a vertex with colours of `float`s can exceed.
    pub fn vertex_colors(&mut self) -> [Lanes; 2] {
        let mut result = [1.0, 0.0].map(|value| [self.builder.f32(value); 4]);
        for (result, color) in result.iter_mut().zip(self.attributes.colors) {
            if let Some(color) = color {
                *result = split(self.builder, color)
                    .map(|lane| self.builder.call(Intrinsic::Saturate, &[lane]));
            }
        }
        result
    }

    /// Write the elements a pixel shader reads by semantic where it finds them.
    ///
    /// The ones without a fixed member follow those, and their semantics are
    /// the result. The fog member keeps the factor the specular alpha gives.
    fn pass_through<'e>(
        &mut self,
        places: &mut [Lanes],
        extras: &'e mut [Semantic; MAX_LINKED_INPUTS],
    ) -> Result<&'e [Semantic], AirError> {
        let mut count = 0;
        for (&code, value) in self.key.passthrough.iter().zip(self.attributes.passthrough) {
            let Some(value) = value else {
                break;
            };
            let semantic = Semantic::from_code(code);
            let member = match fixed_member(semantic) {
                Some(FOG) if u32::from(self.key.fog_mode) == SUPPLIED_FOG => continue,
                Some(member) => member,
                None if extras[..count].contains(&semantic) => {
                    return Err(AirError::Unsupported("an element passed on twice"));
                }
                None => {
                    extras[count] = semantic;
                    count += 1;
                    FIXED + count - 1
                }
            };
            places[member] = split(self.builder, value);
        }
        Ok(&extras[..count])
    }
}
