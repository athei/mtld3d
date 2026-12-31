//! The pixel stage: the cascade of texture stages and the samples they read.

use mtld3d_types::{D3DTOP_BUMPENVMAPLUMINANCE, D3DTOP_DISABLE};

use super::{
    super::{
        super::{FfPsKey, VariantKey, is_bump_env_op},
        AirError, Argument, Buffer, FunctionBuilder, Intrinsic, Stage, TextureKind, Value,
        linkage::{COLOR, TEXCOORD},
        parts::Lanes,
        pixel_stage::{End, Results, Varyings},
        sampling::{self, Samplers, Tables},
    },
    stages::Unlimited,
    vector::split,
};

/// A pixel stage under construction.
pub struct Pixel<'a> {
    pub builder: &'a mut FunctionBuilder,
    /// The canonical key: a stage has a texture only where something reads its sample.
    key: &'a FfPsKey,
    variant: VariantKey,
    varyings: Varyings,
    /// The rows of the constants: the texture factor, then the constant of each stage.
    pub float: Value,
    samplers: Samplers,
    /// The bump matrices, where a stage displaces or scales the next sample.
    bump: Option<Value>,
    pub registers: Registers,
    /// The arguments of the next stage that can be outside the range of a colour.
    pub unlimited: Unlimited,
}

/// What the operations of a texture stage read.
pub struct Registers {
    /// The interpolated diffuse and specular colour.
    pub colors: [Lanes; 2],
    pub current: Lanes,
    pub temp: Lanes,
    /// The sample of the stage, white without a texture.
    pub texel: Lanes,
}

/// A stage that changes the sample of the next one instead of a register.
struct Bump {
    stage: u16,
    /// Its own sample, whose first lanes displace the coordinate.
    texel: Option<Lanes>,
    /// Whether the third lane of the sample scales the next one.
    has_luminance: bool,
}

/// Build the pixel stage of a key for a variant.
pub fn lower(
    builder: &mut FunctionBuilder,
    key: &FfPsKey,
    variant: VariantKey,
) -> Result<(), AirError> {
    let key = &key.canonical();
    builder.begin(Stage::Pixel);
    let mut varyings = Varyings::declare(builder, variant, 0);
    varyings.place_sprite(builder, variant);
    let end = End::declare(builder, variant);
    let tables = Tables::declare(builder, variant);
    let has_bump = key.stages.iter().any(|stage| {
        let op = u32::from(stage.color_op);
        is_bump_env_op(op) && (stage.has_texture() || op == D3DTOP_BUMPENVMAPLUMINANCE)
    });
    let bump = has_bump.then(|| builder.argument(Argument::Buffer(Buffer::BumpEnv)));
    let slots = sampling::declare(builder, key.sampled_stage_mask(), |slot| {
        sampling::bound(variant, slot)
    });
    let colors = [0, 1].map(|index| split(builder, varyings.members[COLOR + index]));
    let [zero, one] = [0.0, 1.0].map(|value| builder.f32(value));
    let mut pixel = Pixel {
        builder,
        key,
        variant,
        varyings,
        float: end.float,
        samplers: Samplers { slots, tables },
        bump,
        registers: Registers {
            colors,
            current: colors[0],
            temp: [zero; 4],
            texel: [one; 4],
        },
        unlimited: Unlimited::of(variant),
    };
    pixel.cascade()?;
    let Pixel {
        varyings,
        registers,
        unlimited,
        ..
    } = pixel;
    let mut color = registers.current;
    if unlimited.has_current() {
        // The canonical key drops a stage that selects the current register, limit and all.
        color = color.map(|lane| builder.saturate(lane));
    }
    if key.specular_add {
        for (lane, specular) in color[..3].iter_mut().zip(registers.colors[1]) {
            let sum = builder.fadd(*lane, specular);
            *lane = builder.call(Intrinsic::Saturate, &[sum]);
        }
    }
    let results = Results {
        colors: &mut [color],
        written: 1,
        depth: None,
    };
    end.finish(builder, variant, &varyings, results);
    Ok(())
}

impl Pixel<'_> {
    /// Run the stages up to the first one without a colour operation.
    fn cascade(&mut self) -> Result<(), AirError> {
        let one = self.builder.f32(1.0);
        let mut bump = None;
        for (index, stage) in (0_u16..).zip(&self.key.stages) {
            let op = u32::from(stage.color_op);
            if op == D3DTOP_DISABLE {
                break;
            }
            let previous = bump.take();
            let texel = if stage.has_texture() {
                Some(self.sample(index, previous)?)
            } else {
                None
            };
            if is_bump_env_op(op) {
                bump = Some(Bump {
                    stage: index,
                    texel,
                    has_luminance: op == D3DTOP_BUMPENVMAPLUMINANCE,
                });
                continue;
            }
            self.registers.texel = texel.unwrap_or([one; 4]);
            self.combine(index, *stage);
        }
        Ok(())
    }

    /// The sample of a stage, displaced and scaled by the bump stage before it.
    ///
    /// The division of a projected coordinate comes before the displacement.
    /// A cube has no projected coordinate. The luminance leaves the alpha
    /// alone, as Microsoft's rasterizers do.
    fn sample(&mut self, index: u16, bump: Option<Bump>) -> Result<Lanes, AirError> {
        let slot = usize::from(index);
        let mut coordinate = split(self.builder, self.varyings.members[TEXCOORD + slot]);
        let (kind, _) = sampling::bound(self.variant, index.to_le_bytes()[0]);
        let is_projected = self.key.tt_projected_mask & (1 << index) != 0;
        if is_projected && !matches!(kind, TextureKind::Cube) {
            coordinate = sampling::project(self.builder, coordinate);
        }
        let bump = bump.zip(self.bump);
        if let Some((
            Bump {
                stage,
                texel: Some(texel),
                ..
            },
            table,
        )) = &bump
        {
            let [x, y, ..] = coordinate;
            let moved = sampling::bump(self.builder, *table, *stage, [x, y], *texel);
            coordinate[..2].copy_from_slice(&moved);
        }
        let texel = self
            .samplers
            .look_up(self.builder, index, &coordinate, 0b1111)?;
        let Some((bump, table)) = bump.filter(|(bump, _)| bump.has_luminance) else {
            return Ok(texel);
        };
        let zero = self.builder.f32(0.0);
        let own = bump.texel.map_or(zero, |[_, _, own, _]| own);
        let factor = sampling::luminance(self.builder, table, bump.stage, own);
        let factor = self.builder.call(Intrinsic::Saturate, &[factor]);
        let [red, green, blue, alpha] = texel;
        let [red, green, blue] = [red, green, blue].map(|lane| self.builder.fmul(lane, factor));
        Ok([red, green, blue, alpha])
    }
}
