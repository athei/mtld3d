//! The slopes and levels of the pixels whose neighbours a `texkill` ended.

use super::{
    program::{ADD, DSX, DSY, ENDIF, FRC, IFC, LESS, MOV, MUL, Reg, TEXKILL, TEXLD, VPOS, r, s},
    *,
};
use crate::dxso::{TextureType, VariantFlags, air::tests::image::CLEAR};

/// Instructions to add to a shader.
type Code = fn(Program) -> Program;

/// Code that ends some pixels of a quad.
const KILLS: [(&str, Code); 3] = [
    ("an input", |program| {
        let sum = [v(1).lane(0), c(4).lane(0)];
        program
            .op(ADD, r(5).all(), &sum)
            .op(TEXKILL, r(5).all(), &[])
    }),
    ("a checkerboard", |program| {
        checkerboard(program).op(TEXKILL, r(5).all(), &[])
    }),
    ("a block", |program| {
        checkerboard(program)
            .bare(IFC | LESS, &[r(5).lane(0), c(4).lane(2)])
            .op(TEXKILL, r(5).all(), &[])
            .bare(ENDIF, &[])
    }),
];

/// A quarter or its negative in `r5`, by the place of the pixel.
fn checkerboard(program: Program) -> Program {
    program
        .op(ADD, r(5).all(), &[VPOS.lane(0), VPOS.lane(1)])
        .op(MUL, r(5).all(), &[r(5).read(), c(4).lane(1)])
        .op(FRC, r(5).all(), &[r(5).read()])
        .op(ADD, r(5).all(), &[r(5).read(), c(4).lane(3)])
}

/// A pixel that `texkill` ends goes on for its quad.
///
/// Each instruction runs ahead of the `texkill` in the twin. The inputs are at
/// the centre and, with several samples, also at a covered place, where Metal
/// itself gives another slope behind a discard for an input it has at the
/// centroid. The coordinate of the dependent sample is small enough that its
/// slope lies between the levels of the texture, and a wrong one shows.
#[test]
fn a_texkill_changes_no_slope_behind_it() {
    let start = |usage| {
        Program::pixel(3)
            .declare(usage, 0, v(1).all())
            .declare_raster(VPOS)
            .sampler(0, TextureType::Texture2D)
            .define(4, [-0.3, 0.5, 0.0, -0.25])
    };
    let texel = |to: Reg, from: Reg| {
        move |program: Program| program.op(TEXLD, to.all(), &[from.read(), s(0).read()])
    };
    let slope = |opcode| move |program: Program| program.op(opcode, r(0).all(), &[v(1).read()]);
    let computed = |program: Program| {
        let program = program.op(MUL, r(1).all(), &[v(1).read(), v(1).read()]);
        program.op(DSX, r(0).all(), &[r(1).read()])
    };
    let dependent = |program| {
        let program = texel(r(1), v(1))(program)
            .define(5, [0.25; 4])
            .op(ADD, r(1).all(), &[r(1).read(), v(1).read()])
            .op(MUL, r(1).all(), &[r(1).read(), c(5).read()]);
        texel(r(0), r(1))(program)
    };
    let codes: [(&str, &dyn Fn(Program) -> Program); 5] = [
        ("dsx", &slope(DSX)),
        ("dsy", &slope(DSY)),
        ("dsx of a square", &computed),
        ("texld", &texel(r(0), v(1))),
        ("dependent texld", &dependent),
    ];
    let several = VariantKey {
        flags: VariantFlags::MULTISAMPLED,
        ..VariantKey::default()
    };
    let targets: [(DeclUsage, &[&str], (VariantKey, usize)); 3] = [
        (DeclUsage::Texcoord, &[], (VariantKey::default(), 1)),
        (DeclUsage::Texcoord, &[], (several, 4)),
        (DeclUsage::Color, &["color0"], (several, 4)),
    ];
    for (usage, covered, key) in targets {
        for (name, code) in &codes {
            for (kill, end) in &KILLS {
                let show = |program: Program| program.op(MOV, oc(0).all(), &[r(0).read()]).parse();
                let behind = show(code(end(start(usage))));
                let ahead = show(end(code(start(usage))));
                let programs = [&behind, &ahead];
                let drawn = scene::draw_centroids(&mut Emitter::new(), programs, covered, key);
                let Some([behind, ahead]) = drawn.expect("AIR") else {
                    return;
                };
                let name = format!("{name} behind {kill}, {usage:?} at {} samples", key.1);
                let mut count = 0;
                for (&behind, &ahead) in behind.iter().zip(&ahead) {
                    assert_close(&name, behind, ahead);
                    count += usize::from(ahead[0].to_bits() != CLEAR.to_bits());
                }
                assert!(count > 20, "{name}: {count} samples drawn");
            }
        }
    }
}
