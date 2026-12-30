//! What a variant adds after the shader.

use mtld3d_shared::mtl::PS_ALPHA_REF_SLOT;

use super::{
    program::{ADD, MOV, MUL, ODEPTH, VPOS, r},
    *,
};
use crate::dxso::{VariantFlags, air::tests::disassembly::Module};

/// `ps_2_0` that returns its first colour input.
fn colored() -> Program {
    Program::pixel(2)
        .declare(DeclUsage::Position, 0, v(0).all())
        .op(MOV, oc(0).all(), &[v(0).read()])
}

fn flagged(flags: VariantFlags) -> VariantKey {
    VariantKey {
        flags,
        ..VariantKey::default()
    }
}

/// The pixels both shaders draw, equal, where a draw may end every pixel.
fn draw(name: &str, program: &Program, variant: VariantKey, inputs: &Inputs) -> Option<Pixels> {
    let comparison = scene::compare_pixel(&mut Emitter::new(), &program.parse(), variant, inputs);
    let comparison = comparison.unwrap_or_else(|error| panic!("{name}: {error:?}"))?;
    let result = comparison.agreement();
    assert_eq!(
        (result.different, result.not_finite),
        (0, 0),
        "{name}: {:?}",
        result.examples
    );
    Some(comparison.air)
}

fn is_drawn(targets: &Pixels) -> bool {
    targets[0][0][3] > -50.0
}

#[test]
fn the_alpha_test_compares_with_the_reference() {
    let mut inputs = Inputs::new(1);
    let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    let passes = [
        (0, [true, true, true]),
        (1, [false, false, false]),
        (2, [true, false, false]),
        (3, [false, true, false]),
        (4, [true, true, false]),
        (5, [false, false, true]),
        (6, [true, false, true]),
        (7, [false, true, true]),
        (8, [true, true, true]),
        (9, [true, true, true]),
    ];
    for (alpha_func, expected) in passes {
        for (alpha, expected) in [0.25, 0.5, 0.75].into_iter().zip(expected) {
            inputs.alpha_reference = 0.5;
            inputs.set(0, [0.1, 0.2, 0.3, alpha]);
            let variant = VariantKey {
                alpha_func,
                ..VariantKey::default()
            };
            let name = format!("alpha function {alpha_func} of {alpha}");
            let Some(targets) = draw(&name, &program, variant, &inputs) else {
                return;
            };
            assert_eq!(is_drawn(&targets), expected, "{name}");
        }
    }
}

#[test]
fn fog_blends_the_first_colour() {
    let mut variants = vec![(
        "vertex fog",
        VariantKey {
            fog_mode: 1,
            ..VariantKey::default()
        },
    )];
    for flags in [VariantFlags::empty(), VariantFlags::FOG_SOURCE_W] {
        for (name, fog_table_mode) in [("exp", 1), ("exp2", 2), ("linear", 3)] {
            let variant = VariantKey {
                fog_table_mode,
                flags,
                ..VariantKey::default()
            };
            variants.push((name, variant));
        }
    }
    for (name, variant) in variants {
        for seed in 1..4 {
            if draw(name, &colored(), variant, &Inputs::new(seed)).is_none() {
                return;
            }
        }
    }
}

/// Linear fog whose start and end are equal is a step.
#[test]
fn linear_fog_without_a_range_is_a_step() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.5; 4]);
    let variant = VariantKey {
        fog_table_mode: 3,
        ..VariantKey::default()
    };
    let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    for (end, expected) in [(100.0, 0.5), (-100.0, 0.25)] {
        inputs.fog = [[0.25; 4], [end, end, 0.0, 0.0]];
        let Some(targets) = draw("step", &program, variant, &inputs) else {
            return;
        };
        assert_close("step", targets[0][0], [expected, expected, expected, 0.5]);
    }
    let first_varying = 4;
    inputs.attributes[first_varying] = 0.5;
    inputs.fog = [[0.25; 4], [0.5, 0.5, 0.0, 0.0]];
    let variant = VariantKey {
        flags: VariantFlags::POINT_SPRITE,
        ..variant
    };
    let Some(targets) = draw("the step itself", &program, variant, &inputs) else {
        return;
    };
    assert_close("the step itself", targets[0][0], [0.25, 0.25, 0.25, 0.5]);
}

/// The step does not come from the division, which has no defined result without a range.
///
/// This GPU clamps its infinities and its NaN to the values of the step, so
/// no draw tells the two apart; the module does.
#[test]
fn linear_fog_asks_whether_it_has_a_range() {
    let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    let program = program.parse();
    for (fog_table_mode, is_asked) in [(1, false), (2, false), (3, true)] {
        let variant = VariantKey {
            fog_table_mode,
            ..VariantKey::default()
        };
        let mut emitter = Emitter::new();
        let module = emitter.pixel(&program, variant).expect("AIR");
        let body = Module::new(module.bytes()).body();
        let compared = body.iter().find(|line| line.contains(" oeq "));
        let is_used = compared.is_some_and(|line| {
            let (condition, _) = line.split_once(" = ").expect("a comparison has a result");
            let condition = format!(" {condition}, ");
            let mut choices = body.iter().filter(|line| line.contains(" select "));
            choices.any(|line| line.contains(&condition))
        });
        assert_eq!(is_used, is_asked, "table fog {fog_table_mode}: {body:#?}");
    }
}

/// Without the alpha test the renderer binds no reference.
#[test]
fn only_an_alpha_test_reads_the_reference() {
    let slot = format!("!\"air.location_index\", i32 {PS_ALPHA_REF_SLOT},");
    let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    let program = program.parse();
    for (alpha_func, is_read) in [(0, false), (8, false), (2, true), (7, true)] {
        let variant = VariantKey {
            alpha_func,
            ..VariantKey::default()
        };
        let mut emitter = Emitter::new();
        let module = emitter.pixel(&program, variant).expect("AIR");
        let module = Module::new(module.bytes());
        let signature = module.signature("air.fragment");
        let has_reference = signature.iter().any(|node| node.contains(&slot));
        assert_eq!(has_reference, is_read, "alpha function {alpha_func}");
    }
}

/// The alpha test sees the alpha of the shader and fog leaves it alone.
#[test]
fn the_features_work_together() {
    let variant = VariantKey {
        alpha_func: 5,
        fog_table_mode: 1,
        color_out_mask: 0b0010_0011,
        flags: VariantFlags::SRGB_WRITE | VariantFlags::FLAT_SHADE | VariantFlags::FOG_SOURCE_W,
        ..VariantKey::default()
    };
    let program = colored().op(ADD, oc(1).all(), &[v(1).read(), c(0).read()]);
    for seed in 1..8 {
        if draw("all", &program, variant, &Inputs::new(seed)).is_none() {
            return;
        }
    }
}

#[test]
fn flat_shading_takes_the_colour_of_one_vertex() {
    let program = colored().op(MOV, oc(1).all(), &[v(1).read()]);
    let variant = VariantKey {
        color_out_mask: 0b11,
        ..flagged(VariantFlags::FLAT_SHADE)
    };
    let Some(targets) = draw("flat", &program, variant, &Inputs::new(2)) else {
        return;
    };
    for target in &targets[..2] {
        let mut colors: Vec<_> = target.iter().map(|pixel| pixel.map(f32::to_bits)).collect();
        colors.sort_unstable();
        colors.dedup();
        assert_eq!(colors.len(), 2, "one colour per triangle");
    }
}

#[test]
fn srgb_write_encodes_the_colours_with_a_target_for_it() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.5, 0.002, -0.5, 0.5]);
    let program =
        Program::pixel(3)
            .op(MOV, oc(0).all(), &[c(0).read()])
            .op(MOV, oc(1).all(), &[c(0).read()]);
    let variant = VariantKey {
        color_out_mask: 0b0010_0011,
        ..flagged(VariantFlags::SRGB_WRITE)
    };
    let Some(targets) = draw("sRGB", &program, variant, &inputs) else {
        return;
    };
    assert_close("encoded", targets[0][0], [0.735_357, 0.025_84, -6.46, 0.5]);
    assert_close("linear", targets[1][0], [0.5, 0.002, -0.5, 0.5]);
}

#[test]
fn a_point_sprite_has_its_position_as_coordinates() {
    let program = (0..4)
        .fold(Program::pixel(3), |program, index| {
            let coordinate = [0, 3, 7, 8][index as usize];
            program.declare(DeclUsage::Texcoord, coordinate, v(index).all())
        })
        .op(MOV, oc(0).all(), &[v(0).read()])
        .op(ADD, oc(1).all(), &[v(1).read(), v(2).read()])
        .op(MOV, oc(2).all(), &[v(3).read()]);
    let variant = VariantKey {
        color_out_mask: 0b111,
        ..flagged(VariantFlags::POINT_SPRITE)
    };
    let Some(targets) = draw("sprite", &program, variant, &Inputs::new(3)) else {
        return;
    };
    let corner = 0.5 / 16.0;
    assert_close("corner", targets[0][0], [corner, corner, 0.0, 0.0]);
    let corner = 2.0 * corner;
    assert_close("sum", targets[1][0], [corner, corner, 0.0, 0.0]);
}

#[test]
fn the_scale_of_vpos_gives_whole_logical_pixels() {
    let program = Program::pixel(3)
        .declare_raster(VPOS)
        .op(MOV, oc(0).all(), &[VPOS.read()]);
    let variant = flagged(VariantFlags::VPOS_SCALE);
    let Some(targets) = draw("vPos", &program, variant, &Inputs::new(1)) else {
        return;
    };
    let [x, y, ..] = targets[0][16 * 2 + 3];
    assert!(is_close(x, 5.0) && is_close(y, 5.0), "{x}, {y}");
}

#[test]
fn the_sample_mask_covers_the_samples_it_names() {
    let program = Program::pixel(3).op(MOV, oc(0).all(), &[c(0).read()]);
    for (sample_mask, expected) in [(0b01, true), (0b10, false), (0xFF, true)] {
        let variant = VariantKey {
            sample_mask,
            ..flagged(VariantFlags::SAMPLE_MASK)
        };
        let Some(targets) = draw("mask", &program, variant, &Inputs::new(1)) else {
            return;
        };
        assert_eq!(is_drawn(&targets), expected, "mask {sample_mask}");
    }
}

#[test]
fn a_shader_writes_the_depth_only_where_there_is_one() {
    let mut inputs = Inputs::new(1);
    inputs.set(0, [0.625, 0.125, 0.25, 0.5]);
    let program = Program::pixel(3)
        .op(MOV, oc(0).all(), &[c(0).read()])
        .op(MUL, r(0).all(), &[c(0).read(), c(0).read()])
        .op(MOV, ODEPTH.write(1), &[c(0).read()]);
    let Some(targets) = draw("depth", &program, VariantKey::default(), &inputs) else {
        return;
    };
    assert!(is_close(targets[4][0][0], 0.625), "{:?}", targets[4][0]);
    let variant = flagged(VariantFlags::NO_DEPTH_ATTACHMENT);
    let Some(targets) = draw("no depth", &program, variant, &inputs) else {
        return;
    };
    assert!(!is_close(targets[4][0][0], 0.625), "{:?}", targets[4][0]);
}

/// A colour the pass has no target for is dropped, and a target without a colour keeps its pixels.
#[test]
fn colours_go_to_the_targets_of_the_pass() {
    let program = (0..4).fold(Program::pixel(3), |program, index| {
        program.op(MOV, oc(index).all(), &[c(index).read()])
    });
    for color_out_mask in [0, 0b0001, 0b1001, 0b0110, 0b1111] {
        let variant = VariantKey {
            color_out_mask,
            ..VariantKey::default()
        };
        let Some(targets) = draw("targets", &program, variant, &Inputs::new(1)) else {
            return;
        };
        for (index, target) in targets[..4].iter().enumerate() {
            let is_written = target[0][3] > -50.0;
            let expected = index == 0 || color_out_mask & (1 << index) != 0;
            assert_eq!(
                is_written, expected,
                "mask {color_out_mask}, target {index}"
            );
        }
    }
}
