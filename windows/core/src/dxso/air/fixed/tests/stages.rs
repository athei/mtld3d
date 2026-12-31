//! The operations of the texture stages, their arguments, registers and order.

use mtld3d_types::{
    D3DTA_ALPHAREPLICATE, D3DTA_COMPLEMENT, D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_DIFFUSE,
    D3DTA_SPECULAR, D3DTA_TEMP, D3DTA_TEXTURE, D3DTA_TFACTOR, D3DTOP_ADD, D3DTOP_ADDSIGNED,
    D3DTOP_ADDSIGNED2X, D3DTOP_ADDSMOOTH, D3DTOP_BLENDCURRENTALPHA, D3DTOP_BLENDDIFFUSEALPHA,
    D3DTOP_BLENDFACTORALPHA, D3DTOP_BLENDTEXTUREALPHA, D3DTOP_BLENDTEXTUREALPHAPM, D3DTOP_DISABLE,
    D3DTOP_DOTPRODUCT3, D3DTOP_LERP, D3DTOP_MODULATE, D3DTOP_MODULATE2X, D3DTOP_MODULATE4X,
    D3DTOP_MODULATEALPHA_ADDCOLOR, D3DTOP_MODULATECOLOR_ADDALPHA, D3DTOP_MODULATEINVALPHA_ADDCOLOR,
    D3DTOP_MODULATEINVCOLOR_ADDALPHA, D3DTOP_MULTIPLYADD, D3DTOP_PREMODULATE, D3DTOP_SELECTARG1,
    D3DTOP_SELECTARG2, D3DTOP_SUBTRACT,
};

use super::{super::super::tests::disassembly::Module, *};

/// What the registers hold at the start of every test.
const DIFFUSE: [f32; 4] = [0.1875, 0.375, 0.625, 0.25];
const SPECULAR: [f32; 4] = [0.75, 0.25, 0.5, 0.5];
const FACTOR: [f32; 4] = [0.25, 0.5, 0.125, 0.75];
/// The constant of stage 0 and of every later one.
const CONSTANTS: [[f32; 4]; 2] = [[0.0625, 0.1875, 0.3125, 0.125], [0.5, 0.75, 0.25, 0.25]];

/// The key byte of an operation or an argument.
pub fn byte(value: u32) -> u8 {
    u8::try_from(value).expect("a byte of the key")
}

/// A stage without a texture that writes the current register.
///
/// The arguments are in the order of the state: the first, the second and
/// the third factor.
pub fn stage(op: u32, arguments: [u32; 3], alpha_op: u32, alpha: [u32; 3]) -> FfStage {
    let mut stage = FfStage {
        color_op: byte(op),
        color_arg1: byte(arguments[0]),
        color_arg2: byte(arguments[1]),
        alpha_op: byte(alpha_op),
        alpha_arg1: byte(alpha[0]),
        alpha_arg2: byte(alpha[1]),
        flags: FfStageFlags::empty(),
    };
    if matches!(op, D3DTOP_MULTIPLYADD | D3DTOP_LERP) {
        stage.set_color_arg0(byte(arguments[2]));
    }
    if matches!(alpha_op, D3DTOP_MULTIPLYADD | D3DTOP_LERP) {
        stage.set_alpha_arg0(byte(alpha[2]));
    }
    stage
}

/// A stage that puts one argument into the current register.
pub fn select(argument: u32) -> FfStage {
    let arguments = [argument, D3DTA_CURRENT, D3DTA_CURRENT];
    stage(D3DTOP_SELECTARG1, arguments, D3DTOP_SELECTARG1, arguments)
}

/// The same stage with a texture bound.
pub fn textured(mut stage: FfStage) -> FfStage {
    stage.flags |= FfStageFlags::HAS_TEXTURE;
    stage
}

/// The registers above. Stage 0 reads the texel at (2, 1) and stage 1 the one at (1, 1).
pub fn inputs() -> Inputs {
    let mut inputs = Inputs::new(1);
    inputs.set_coordinate(0, [2.5 / 8.0, 1.5 / 4.0, 0.0, 1.0]);
    inputs.set_color(0, DIFFUSE);
    inputs.set_color(1, SPECULAR);
    inputs.set(0, FACTOR);
    inputs.set(1, CONSTANTS[0]);
    for stage in 1..8 {
        inputs.set(1 + stage, CONSTANTS[1]);
    }
    inputs
}

fn drawn(name: &str, key: &FfPsKey) -> Option<[f32; 4]> {
    color(name, key, VariantKey::default(), &inputs())
}

/// Every operation, for both channels.
///
/// The first argument is (0.75, 0.25, 0.5, 0.5), the second
/// (0.5, 0.75, 0.25, 0.25) and the third factor (0.25, 0.5, 0.125, 0.75).
/// The alpha of the diffuse colour is 0.25, of the texture factor 0.75 and of
/// the current register 0.125, so each blend has a factor of its own.
#[test]
fn each_operation_has_its_equation() {
    let texel = Image::varied_texel([1, 1], 0)[3];
    let rest = 1.0 - texel;
    let arguments = [(0.75, 0.5), (0.25, 0.75), (0.5, 0.25), (0.5, 0.25)];
    let blended = arguments.map(|(a, b)| products([(a, texel), (b, rest)]));
    let premultiplied = arguments.map(|(a, b)| products([(a, 1.0), (b, rest)]).min(1.0));
    let cases = [
        (D3DTOP_SELECTARG1, [0.75, 0.25, 0.5, 0.5]),
        (D3DTOP_SELECTARG2, [0.5, 0.75, 0.25, 0.25]),
        (D3DTOP_MODULATE, [0.375, 0.1875, 0.125, 0.125]),
        (D3DTOP_MODULATE2X, [0.75, 0.375, 0.25, 0.25]),
        (D3DTOP_MODULATE4X, [1.0, 0.75, 0.5, 0.5]),
        (D3DTOP_ADD, [1.0, 1.0, 0.75, 0.75]),
        (D3DTOP_ADDSIGNED, [0.75, 0.5, 0.25, 0.25]),
        (D3DTOP_ADDSIGNED2X, [1.0, 1.0, 0.5, 0.5]),
        (D3DTOP_SUBTRACT, [0.25, 0.0, 0.25, 0.25]),
        (D3DTOP_ADDSMOOTH, [0.875, 0.8125, 0.625, 0.625]),
        (D3DTOP_BLENDDIFFUSEALPHA, [0.5625, 0.625, 0.3125, 0.3125]),
        (D3DTOP_BLENDTEXTUREALPHA, blended),
        (D3DTOP_BLENDFACTORALPHA, [0.6875, 0.375, 0.4375, 0.4375]),
        (D3DTOP_BLENDTEXTUREALPHAPM, premultiplied),
        (
            D3DTOP_BLENDCURRENTALPHA,
            [0.53125, 0.6875, 0.28125, 0.28125],
        ),
        (D3DTOP_PREMODULATE, [0.75, 0.25, 0.5, 0.5]),
        (D3DTOP_MODULATEALPHA_ADDCOLOR, [1.0, 0.625, 0.625, 0.625]),
        (D3DTOP_MODULATECOLOR_ADDALPHA, [0.875, 0.6875, 0.625, 0.625]),
        (D3DTOP_MODULATEINVALPHA_ADDCOLOR, [1.0, 0.625, 0.625, 0.625]),
        (D3DTOP_MODULATEINVCOLOR_ADDALPHA, [0.625, 1.0, 0.625, 0.625]),
        (D3DTOP_MULTIPLYADD, [0.625, 0.6875, 0.25, 0.875]),
        (D3DTOP_LERP, [0.5625, 0.5, 0.28125, 0.4375]),
    ];
    let arguments = [D3DTA_SPECULAR, D3DTA_CONSTANT, D3DTA_TFACTOR];
    for (op, expected) in cases {
        let first = select(D3DTA_CONSTANT);
        let second = textured(stage(op, arguments, op, arguments));
        let name = format!("operation {op}");
        let Some(color) = drawn(&name, &cascade([first, second])) else {
            return;
        };
        assert_close(&name, color, expected);
    }
}

/// Every stage limits its result to 0 to 1, which a texel of a float format can leave.
///
/// The texel itself has no limit: -2 times -2 is one, and so is one minus -2.
#[test]
fn each_result_is_limited_and_the_texel_is_not() {
    let mut inputs = inputs();
    inputs.image = Image::Signed;
    let texel = Image::signed_texel([2, 1], 0);
    let lanes = |compute: &dyn Fn(usize) -> f32| [0, 1, 2, 3].map(compute);
    let limited = |compute: &dyn Fn(usize) -> f32| lanes(&|lane| compute(lane).clamp(0.0, 1.0));
    let blend = |weight: &dyn Fn(usize) -> f32, first: [f32; 4], second: [f32; 4]| {
        limited(&|lane| {
            let weight = weight(lane);
            products([(first[lane], weight), (second[lane], 1.0 - weight)])
        })
    };
    assert!(texel.iter().any(|&lane| lane > 1.0) && texel.iter().any(|&lane| lane < 0.0));
    let same = |op, arguments| textured(stage(op, arguments, op, arguments));
    let selected = same(D3DTOP_SELECTARG1, [D3DTA_TEXTURE; 3]);
    let first = limited(&|lane| texel[lane]);
    let mut to_temp = selected;
    to_temp.set_result(FfStageResult::Temp);
    for (name, stages, expected) in [
        ("texel", vec![selected], first),
        (
            "other argument",
            vec![same(D3DTOP_SELECTARG2, [D3DTA_DIFFUSE, D3DTA_TEXTURE, 0])],
            first,
        ),
        (
            "texel by diffuse",
            vec![same(D3DTOP_MODULATE, [D3DTA_TEXTURE, D3DTA_DIFFUSE, 0])],
            limited(&|lane| texel[lane] * DIFFUSE[lane]),
        ),
        (
            "square",
            vec![same(D3DTOP_MODULATE, [D3DTA_TEXTURE; 3])],
            limited(&|lane| texel[lane] * texel[lane]),
        ),
        (
            "complement",
            vec![same(
                D3DTOP_SELECTARG1,
                [D3DTA_TEXTURE | D3DTA_COMPLEMENT, 0, 0],
            )],
            limited(&|lane| 1.0 - texel[lane]),
        ),
        (
            "two stages",
            vec![
                selected,
                stage(
                    D3DTOP_SUBTRACT,
                    [D3DTA_CURRENT, D3DTA_TFACTOR, 0],
                    D3DTOP_SUBTRACT,
                    [D3DTA_CURRENT, D3DTA_TFACTOR, 0],
                ),
            ],
            limited(&|lane| first[lane] - FACTOR[lane]),
        ),
        (
            "temporary register",
            vec![
                to_temp,
                stage(
                    D3DTOP_SUBTRACT,
                    [D3DTA_TEMP, D3DTA_TFACTOR, 0],
                    D3DTOP_SUBTRACT,
                    [D3DTA_TEMP, D3DTA_TFACTOR, 0],
                ),
            ],
            limited(&|lane| first[lane] - FACTOR[lane]),
        ),
        (
            "blend by the texel",
            vec![same(
                D3DTOP_BLENDTEXTUREALPHA,
                [D3DTA_DIFFUSE, D3DTA_SPECULAR, 0],
            )],
            blend(&|_| texel[3], DIFFUSE, SPECULAR),
        ),
        (
            "blend of the texel",
            vec![same(
                D3DTOP_BLENDDIFFUSEALPHA,
                [D3DTA_TEXTURE, D3DTA_SPECULAR, 0],
            )],
            blend(&|_| DIFFUSE[3], texel, SPECULAR),
        ),
        (
            "diffuse by texel",
            vec![same(D3DTOP_MODULATE, [D3DTA_DIFFUSE, D3DTA_TEXTURE, 0])],
            limited(&|lane| texel[lane] * DIFFUSE[lane]),
        ),
        (
            "blend with the texel",
            vec![same(
                D3DTOP_BLENDDIFFUSEALPHA,
                [D3DTA_SPECULAR, D3DTA_TEXTURE, 0],
            )],
            blend(&|_| DIFFUSE[3], SPECULAR, texel),
        ),
        (
            "interpolation from the texel",
            vec![same(
                D3DTOP_LERP,
                [D3DTA_TEXTURE, D3DTA_SPECULAR, D3DTA_DIFFUSE],
            )],
            blend(&|lane| DIFFUSE[lane], texel, SPECULAR),
        ),
        (
            "interpolation by the texel",
            vec![same(
                D3DTOP_LERP,
                [D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TEXTURE],
            )],
            blend(&|lane| texel[lane], DIFFUSE, SPECULAR),
        ),
    ] {
        let mut key = cascade([]);
        key.stages[..stages.len()].copy_from_slice(&stages);
        let Some(color) = color(name, &key, VariantKey::default(), &inputs) else {
            return;
        };
        assert_close(name, color, expected);
    }
}

/// Only what can leave the range from 0 to 1 is limited, once per lane.
#[test]
fn nothing_is_limited_twice() {
    let same = |op, arguments| stage(op, arguments, op, arguments);
    let by_diffuse = [D3DTA_TEXTURE, D3DTA_DIFFUSE, 0];
    let by_current = [D3DTA_TEXTURE, D3DTA_CURRENT, 0];
    let texel_by_diffuse = textured(same(D3DTOP_MODULATE, by_diffuse));
    for (name, stages, limits) in [
        (
            "constants",
            vec![same(D3DTOP_MODULATE, [D3DTA_TFACTOR, D3DTA_DIFFUSE, 0])],
            0,
        ),
        ("texel by diffuse", vec![texel_by_diffuse], 4),
        (
            "missing texture by diffuse",
            vec![same(D3DTOP_MODULATE, by_diffuse)],
            0,
        ),
        (
            "blend by a missing texture",
            vec![same(
                D3DTOP_BLENDTEXTUREALPHA,
                [D3DTA_DIFFUSE, D3DTA_SPECULAR, 0],
            )],
            0,
        ),
        (
            "two textures",
            vec![
                texel_by_diffuse,
                textured(same(D3DTOP_MODULATE, by_current)),
            ],
            8,
        ),
        (
            "doubled",
            vec![textured(same(D3DTOP_MODULATE2X, by_diffuse))],
            4,
        ),
        (
            "blend of constants",
            vec![same(
                D3DTOP_BLENDDIFFUSEALPHA,
                [D3DTA_TFACTOR, D3DTA_SPECULAR, 0],
            )],
            0,
        ),
    ] {
        let mut key = cascade([]);
        key.stages[..stages.len()].copy_from_slice(&stages);
        let mut emitter = Emitter::new();
        let stage = emitter.fixed_pixel(&key, VariantKey::default());
        let module = Module::new(stage.expect("a stage").bytes());
        let body = module.body();
        let calls = body.iter().filter(|line| line.contains("saturate"));
        assert_eq!(calls.count(), limits, "{name}");
    }
}

/// An alpha that scales or adds to the colours comes after the modifiers of its argument.
#[test]
fn the_alpha_of_an_argument_has_its_modifiers() {
    let arguments = [
        D3DTA_DIFFUSE | D3DTA_COMPLEMENT,
        D3DTA_SPECULAR,
        D3DTA_CURRENT,
    ];
    let current = [D3DTA_CURRENT; 3];
    // The complement of the diffuse colour is (0.8125, 0.625, 0.375, 0.75).
    for (op, expected) in [
        (D3DTOP_MODULATEALPHA_ADDCOLOR, [1.0, 0.8125, 0.75, 0.25]),
        (D3DTOP_MODULATECOLOR_ADDALPHA, [1.0, 0.90625, 0.9375, 0.25]),
    ] {
        let key = cascade([stage(op, arguments, D3DTOP_SELECTARG1, current)]);
        let name = format!("complement, operation {op}");
        let Some(color) = drawn(&name, &key) else {
            return;
        };
        assert_close(&name, color, expected);
    }
}

/// The dot product of two directions stored as colours fills every lane, limited.
///
/// `4 * sum((a - 0.5) * (b - 0.5))` over the three colours; the alpha
/// operation writes nothing.
#[test]
fn a_dot_product_writes_every_lane() {
    let mut inputs = inputs();
    for (specular, factor, expected) in [
        ([0.75, 0.75, 0.5, 0.0], [0.75, 1.0, 0.0, 0.0], 0.75),
        ([0.75, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0], 0.0),
        ([1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0], 1.0),
    ] {
        inputs.set_color(1, specular);
        inputs.set(0, factor);
        for alpha_op in [D3DTOP_SELECTARG1, D3DTOP_DISABLE] {
            let arguments = [D3DTA_SPECULAR, D3DTA_TFACTOR, D3DTA_CURRENT];
            let key = cascade([stage(D3DTOP_DOTPRODUCT3, arguments, alpha_op, arguments)]);
            let name = format!("{specular:?} {factor:?} alpha {alpha_op}");
            let Some(color) = color(&name, &key, VariantKey::default(), &inputs) else {
                return;
            };
            assert_close(&name, color, [expected; 4]);
        }
    }
}

/// As the operation of the alpha it reads the colours of its arguments, with their modifiers.
///
/// `4 * (-0.25 * -0.25)`: the complement of the specular colour is
/// (0.25, 0.75, 0.5).
#[test]
fn a_dot_product_of_the_alpha_reads_the_colors() {
    let arguments = [
        D3DTA_SPECULAR | D3DTA_COMPLEMENT,
        D3DTA_TFACTOR,
        D3DTA_CURRENT,
    ];
    let current = [D3DTA_CURRENT; 3];
    let key = cascade([stage(
        D3DTOP_SELECTARG1,
        current,
        D3DTOP_DOTPRODUCT3,
        arguments,
    )]);
    let Some(color) = drawn("alpha", &key) else {
        return;
    };
    assert_close("alpha", color, [DIFFUSE[0], DIFFUSE[1], DIFFUSE[2], 0.25]);
}

/// Each source an argument can name, with each modifier, in each place.
///
/// The alpha is replicated before the complement. The third factor counts
/// alone in a multiplication with a black constant.
#[test]
fn each_argument_has_its_source_and_modifiers() {
    let texel = Image::varied_texel([1, 1], 0);
    let temp = [0.375, 0.875, 0.125, 0.625];
    let current = Image::varied_texel([2, 1], 0);
    let sources = [
        (D3DTA_DIFFUSE, DIFFUSE),
        (D3DTA_CURRENT, current),
        (D3DTA_TEXTURE, texel),
        (D3DTA_TFACTOR, FACTOR),
        (D3DTA_SPECULAR, SPECULAR),
        (D3DTA_TEMP, [0.0; 4]),
        (D3DTA_CONSTANT, temp),
    ];
    let mut inputs = inputs();
    inputs.set(2, temp);
    for (source, value) in sources {
        for modifier in 0..4 {
            let mut expected = value;
            let mut argument = source;
            if modifier & 1 != 0 {
                argument |= D3DTA_ALPHAREPLICATE;
                expected = [value[3]; 4];
            }
            if modifier & 2 != 0 {
                argument |= D3DTA_COMPLEMENT;
                expected = expected.map(|lane| 1.0 - lane);
            }
            let black = D3DTA_TEMP;
            for (op, arguments) in [
                (D3DTOP_SELECTARG1, [argument, black, black]),
                (D3DTOP_SELECTARG2, [black, argument, black]),
                (D3DTOP_ADD, [black, argument, black]),
                (D3DTOP_MULTIPLYADD, [black, black, argument]),
            ] {
                let first = textured(select(D3DTA_TEXTURE));
                let second = textured(stage(op, arguments, op, arguments));
                let name = format!("argument {argument:#x} of operation {op}");
                let key = cascade([first, second]);
                let Some(color) = color(&name, &key, VariantKey::default(), &inputs) else {
                    return;
                };
                assert_close(&name, color, expected);
            }
        }
    }
}

/// Every stage has a constant of its own, and all of them count up to the eighth.
#[test]
fn eight_stages_add_their_own_constants() {
    let mut inputs = inputs();
    inputs.set_color(0, [0.0, 0.0, 0.0, 0.5]);
    for stage in 0..8_u8 {
        let value = f32::from(stage + 1) / 64.0;
        inputs.set(1 + usize::from(stage), [value, value / 2.0, 0.0, 0.0625]);
    }
    let arguments = [D3DTA_CONSTANT, D3DTA_CURRENT, D3DTA_CURRENT];
    let add = stage(D3DTOP_ADD, arguments, D3DTOP_ADD, arguments);
    let mut key = cascade([add; 8]);
    for (count, sum) in [(8, 36.0), (5, 15.0), (1, 1.0), (0, 0.0)] {
        if count < 8 {
            // The stages after the end count no more.
            key.stages[count].color_op = byte(D3DTOP_DISABLE);
        }
        let name = format!("{count} stages");
        let Some(color) = color(&name, &key, VariantKey::default(), &inputs) else {
            return;
        };
        let alpha = f32::from(u8::try_from(count).expect("at most eight")) / 16.0 + 0.5;
        assert_close(&name, color, [sum / 64.0, sum / 128.0, 0.0, alpha.min(1.0)]);
    }
}

/// A result in the temporary register leaves the current one, and both channels go there.
#[test]
fn a_stage_writes_the_register_it_names() {
    let mut keep = select(D3DTA_SPECULAR);
    keep.set_result(FfStageResult::Temp);
    let arguments = [D3DTA_TEMP, D3DTA_CURRENT, D3DTA_CURRENT];
    let add = stage(D3DTOP_ADD, arguments, D3DTOP_SELECTARG1, arguments);
    let Some(color) = drawn("temp", &cascade([keep, add])) else {
        return;
    };
    assert_close("temp", color, [0.9375, 0.625, 1.0, 0.5]);

    // A temporary register at the end of the cascade is not the result.
    let Some(color) = drawn("last", &cascade([select(D3DTA_TFACTOR), keep])) else {
        return;
    };
    assert_close("last", color, FACTOR);

    // Without an alpha operation the register keeps its own alpha, which starts at zero.
    keep.alpha_op = byte(D3DTOP_DISABLE);
    let Some(color) = drawn("kept", &cascade([keep, select(D3DTA_TEMP)])) else {
        return;
    };
    assert_close("kept", color, [SPECULAR[0], SPECULAR[1], SPECULAR[2], 0.0]);
}

/// Both channels of a stage read the register from before the stage.
#[test]
fn a_stage_reads_its_register_before_it_writes() {
    let color_arguments = [D3DTA_TFACTOR, D3DTA_CURRENT, D3DTA_CURRENT];
    let replicated = D3DTA_CURRENT;
    let alpha_arguments = [replicated, D3DTA_CONSTANT, D3DTA_CURRENT];
    let mut both = stage(
        D3DTOP_MODULATE,
        color_arguments,
        D3DTOP_ADD,
        alpha_arguments,
    );
    let Some(color) = drawn("current", &cascade([both])) else {
        return;
    };
    let expected = [0.1875 * 0.25, 0.375 * 0.5, 0.625 * 0.125, 0.25 + 0.125];
    assert_close("current", color, expected);

    // Without an alpha operation the alpha of the register stays.
    both.alpha_op = byte(D3DTOP_DISABLE);
    let Some(color) = drawn("no alpha operation", &cascade([both])) else {
        return;
    };
    let [red, green, blue, _] = expected;
    assert_close("no alpha operation", color, [red, green, blue, 0.25]);
}

/// The two channels have their own operations and arguments.
#[test]
fn the_channels_are_apart() {
    let split = stage(
        D3DTOP_LERP,
        [D3DTA_SPECULAR, D3DTA_DIFFUSE, D3DTA_TFACTOR],
        D3DTOP_MULTIPLYADD,
        [
            D3DTA_TFACTOR,
            D3DTA_SPECULAR | D3DTA_COMPLEMENT,
            D3DTA_DIFFUSE | D3DTA_COMPLEMENT,
        ],
    );
    let Some(color) = drawn("channels", &cascade([split])) else {
        return;
    };
    let expected = [
        products([(0.25, 0.75), (0.75, 0.1875)]),
        products([(0.5, 0.25), (0.5, 0.375)]),
        products([(0.125, 0.5), (0.875, 0.625)]),
        1.0,
    ];
    assert_close("channels", color, expected);
}

/// The blends by the alpha of a texture take it as zero where the stage has none.
#[test]
fn a_blend_by_a_missing_texture_leaves_the_second_argument() {
    let arguments = [D3DTA_SPECULAR, D3DTA_DIFFUSE, D3DTA_CURRENT];
    for (op, expected) in [
        (D3DTOP_BLENDTEXTUREALPHA, DIFFUSE),
        (D3DTOP_BLENDTEXTUREALPHAPM, [0.9375, 0.625, 1.0, 0.75]),
    ] {
        let name = format!("missing, operation {op}");
        let key = cascade([stage(op, arguments, op, arguments)]);
        let Some(color) = drawn(&name, &key) else {
            return;
        };
        assert_close(&name, color, expected);
    }
}

/// The current register is the result where a colour operation names a missing texture.
///
/// The alpha operation of that stage and the stage behind it do not run.
#[test]
fn a_missing_texture_ends_the_cascade() {
    let arguments = [D3DTA_TEXTURE, D3DTA_SPECULAR, D3DTA_CURRENT];
    let modulate = stage(D3DTOP_MODULATE, arguments, D3DTOP_SELECTARG2, arguments);
    let stages = [select(D3DTA_TFACTOR), modulate, select(D3DTA_SPECULAR)];
    let Some(color) = drawn("missing", &cascade(stages)) else {
        return;
    };
    assert_close("missing", color, FACTOR);
}

/// A missing texture in the alpha operation alone ends nothing.
#[test]
fn a_missing_texture_of_an_alpha_selects_the_current_one() {
    let named = [D3DTA_TEXTURE, D3DTA_SPECULAR, D3DTA_CURRENT];
    let specular = [D3DTA_SPECULAR; 3];
    let alpha = stage(D3DTOP_SELECTARG1, specular, D3DTOP_MODULATE, named);
    let double = [D3DTA_CURRENT; 3];
    let add = stage(D3DTOP_SELECTARG1, double, D3DTOP_ADD, double);
    let Some(color) = drawn("alpha", &cascade([select(D3DTA_TFACTOR), alpha, add])) else {
        return;
    };
    let Some(expected) = drawn("specular", &cascade([select(D3DTA_SPECULAR)])) else {
        return;
    };
    assert_close("alpha", color, [expected[0], expected[1], expected[2], 1.0]);
}
