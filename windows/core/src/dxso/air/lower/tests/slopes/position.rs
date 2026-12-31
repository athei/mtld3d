//! Derivatives of `vPos`, `vFace` and registers that are no input.

use super::{super::program::VFACE, *};

/// The variant of a target of another size than the application asked for.
fn scaled() -> VariantKey {
    VariantKey {
        flags: VariantFlags::VPOS_SCALE,
        ..targets()
    }
}

/// In a scaled target `vPos` grows by zero, one or two, and nothing is known ahead of the shader.
#[test]
fn the_position_in_a_scaled_target_has_no_constant_slope() {
    let start = || start().declare_raster(VPOS);
    let place = VPOS.swizzle([0, 1, 1, 0]);
    for (opcode, is_row) in [(DSX, true), (DSY, false)] {
        let program = shader(start(), UNEVEN[0].1, opcode, place);
        assert_eq!(gradients(&program, targets()), 0, "without a scale");
        assert!(gradients(&program, scaled()) > 0, "with a scale");

        let program = everywhere(start(), opcode, place).parse();
        let result = scene::compare_pixel(&mut Emitter::new(), &program, scaled(), &inputs(1));
        let pixels = result.expect("AIR").air;
        for at in 0..WIDTH * WIDTH {
            let corner = [at % WIDTH, at / WIDTH].map(|place| place / QUAD * QUAD);
            let [rows, columns] = differences(&pixels[1], corner);
            let expected = if is_row { rows[0] } else { columns[0] };
            assert_close("scaled", pixels[0][at], expected);
        }
    }
}

/// A triangle has one face, so `vFace` has no slope, and it is not taken for `vPos`.
#[test]
fn the_face_has_no_slope() {
    let start = || start().declare_raster(VPOS).declare_raster(VFACE);
    for opcode in [DSX, DSY] {
        let program = shader(start(), UNEVEN[0].1, opcode, VFACE.lane(0));
        assert!(gradients(&program, targets()) > 0, "taken ahead");
        let program = shader(start(), EVEN[1].1, opcode, VFACE.read()).parse();
        let pixels = draw("vFace", &program, &inputs(1));
        for (result, flag) in pixels[0].iter().zip(&pixels[2]) {
            assert_close("ran", *flag, [1.0; 4]);
            assert_close("vFace", *result, [0.0; 4]);
        }
    }
}

/// `t7` is the last coordinate of model 2. A number past it is not the colour behind the file.
#[test]
fn a_coordinate_past_t7_is_not_a_color() {
    let around: Around =
        |p, body| body(p.bare(IFC | LESS, &[a(0).lane(0), a(0).lane(1)])).bare(ENDIF, &[]);
    for (index, is_known) in [(7, true), (8, false), (9, false)] {
        let start = Program::pixel(2).sampler(0, TextureType::Texture2D);
        let program = shader(start, around, TEXLD, a(index).read());
        assert_eq!(gradients(&program, targets()) > 0, is_known, "t{index}");
    }
}

/// The derivatives ahead of the shader leave out a register without a declaration.
///
/// The instruction itself refuses the input, and reads `vPos` as zero.
#[test]
fn a_register_without_a_declaration_has_no_slope() {
    let program = shader(start(), UNEVEN[0].1, DSX, v(5).read()).parse();
    let refused = Emitter::new().pixel(&program, targets()).map(drop);
    let cause = AirError::Unsupported("an input without a declaration");
    assert_eq!(refused.err(), Some(cause));

    let program = shader(start(), UNEVEN[0].1, DSX, VPOS.read()).parse();
    let pixels = scene::draw_pixel(&mut Emitter::new(), &program, targets(), &inputs(1));
    let pixels = pixels.expect("AIR");
    let results = pixels[0].iter().zip(&pixels[2]);
    let mut ran = 0;
    for (result, _) in results.filter(|(_, flag)| flag[0] > 0.5) {
        assert_close("vPos", *result, [0.0; 4]);
        ran += 1;
    }
    assert!(ran > 20, "{ran} pixels");
}
