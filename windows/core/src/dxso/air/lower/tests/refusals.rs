//! Shaders without a translation, and bytecode no compiler writes.

use super::{
    program::{
        ADD, AL, DSX, DSY, MOV, MOVA, MUL, ODEPTH, P0, SETP, TEXKILL, TEXLD, a, int, o, od, r,
        raster, s,
    },
    scene::Random,
    *,
};
use crate::dxso::{TextureType, VariantFlags, parse};

const IF: u32 = 40;
const IFC: u32 = 41;
const ELSE: u32 = 42;
const ENDIF: u32 = 43;
const LOOP: u32 = 27;
const ENDLOOP: u32 = 29;
const REP: u32 = 38;
const ENDREP: u32 = 39;
const BREAK: u32 = 44;
const BREAKC: u32 = 45;
const BREAKP: u32 = 96;
const CALL: u32 = 25;
const CALLNZ: u32 = 26;
const LABEL: u32 = 30;
const RET: u32 = 28;
const BEM: u32 = 89;

fn refusal(program: &Program) -> Option<AirError> {
    let mut emitter = Emitter::new();
    let program = program.parse();
    let (mask, planes, kinds) = PLAIN;
    if program.shader_type == crate::dxso::ShaderType::Vertex {
        emitter.vertex(&program, mask, planes, kinds).err()
    } else {
        emitter.pixel(&program, VariantKey::default()).err()
    }
}

#[test]
fn a_shader_without_a_translation_names_the_cause() {
    let pixel = || Program::pixel(3);
    let vertex = || Program::vertex(3);
    let zero = c(0).read();
    let boolean = [program::boolean(0).read()];
    let cases = [
        (Program::pixel(1), "shader model 1"),
        (
            Program::vertex(1).op(MOV, r(0).all(), &[zero]),
            "shader model 1",
        ),
        (pixel().bare(IF, &boolean), "flow control: if"),
        (
            pixel().bare(IFC | (1 << 16), &[zero, zero]),
            "flow control: ifc",
        ),
        (pixel().bare(ELSE, &[]), "flow control: else"),
        (pixel().bare(ENDIF, &[]), "flow control: endif"),
        (
            pixel().bare(LOOP, &[AL.read(), int(0).read()]),
            "flow control: loop",
        ),
        (pixel().bare(ENDLOOP, &[]), "flow control: endloop"),
        (pixel().bare(REP, &[int(0).read()]), "flow control: rep"),
        (pixel().bare(ENDREP, &[]), "flow control: endrep"),
        (pixel().bare(BREAK, &[]), "flow control: break"),
        (
            pixel().bare(BREAKC | (1 << 16), &[zero, zero]),
            "flow control: breakc",
        ),
        (pixel().bare(BREAKP, &[P0.read()]), "flow control: breakp"),
        (pixel().bare(CALL, &[zero]), "flow control: call"),
        (pixel().bare(CALLNZ, &[zero, zero]), "flow control: callnz"),
        (
            pixel().bare(RET, &[]).bare(LABEL, &[zero]).bare(RET, &[]),
            "subroutines",
        ),
        (
            pixel().op(BEM, r(0).all(), &[zero, zero]),
            "an opcode of shader model 1",
        ),
        (
            pixel().op(ADD, r(0).all(), &[zero]),
            "an instruction without an operand",
        ),
        (
            pixel().op(MOV, r(32).all(), &[zero]),
            "a temporary past r31",
        ),
        (
            pixel().op(MOV, r(0).all(), &[r(99).read()]),
            "a temporary past r31",
        ),
        (
            pixel().op(MOV, oc(4).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (
            pixel().op(MOV, c(4).all(), &[zero]),
            "a register a pixel shader cannot write",
        ),
        (
            pixel().op(MOV, r(0).all(), &[o(0).read()]),
            "a register a pixel shader cannot read",
        ),
        (
            pixel().op(MOV, r(0).all(), &[v(5).read()]),
            "an input without a declaration",
        ),
        (
            vertex().op(MOV, r(0).all(), &[v(0).read()]),
            "an input without a declaration",
        ),
        (
            pixel().declare(DeclUsage::Texcoord, 0, v(16).all()),
            "an input past v15",
        ),
        (
            vertex().declare(DeclUsage::Texcoord, 0, v(99).all()),
            "an input past v15",
        ),
        (
            vertex().declare(DeclUsage::Texcoord, 0, o(16).all()),
            "an output past register 15",
        ),
        (
            vertex().op(MOV, c(0).all(), &[zero]),
            "a register a vertex shader cannot write",
        ),
        (
            Program::vertex(2).op(MOV, od(2).all(), &[zero]),
            "a register a vertex shader cannot write",
        ),
        (
            vertex().op(MOV, r(0).all(), &[o(0).read()]),
            "a register a vertex shader cannot read",
        ),
        (
            vertex().op(TEXKILL, r(0).all(), &[]),
            "texkill in a vertex shader",
        ),
        (
            vertex().op(DSX, r(0).all(), &[zero]),
            "a derivative in a vertex shader",
        ),
        (
            vertex().op(DSY, r(0).all(), &[zero]),
            "a derivative in a vertex shader",
        ),
        (
            vertex().op(MOVA, r(0).all(), &[zero]),
            "mova to another register than a0",
        ),
        (
            pixel().op(MOV, r(0).all(), &[int(16).read()]),
            "an integer or boolean constant past register 15",
        ),
        (
            pixel().op(MOV, r(0).all(), &[v(0).relative(a(0), 0)]),
            "relative addressing outside the float constants",
        ),
        (
            vertex().op(MOV, r(0).all(), &[c(0).relative(r(0), 0)]),
            "relative addressing by neither a0 nor aL",
        ),
        (
            pixel().op(TEXLD, r(0).all(), &[zero, s(0).read()]),
            "a sampler without a declaration",
        ),
        (
            pixel().sampler(16, TextureType::Texture2D),
            "a sampler past s15",
        ),
    ];
    for (program, reason) in cases {
        assert_eq!(refusal(&program), Some(AirError::Unsupported(reason)));
    }
}

#[test]
fn a_shader_needs_the_stage_it_is_for_and_a_draw_metal_can_do() {
    let mut emitter = Emitter::new();
    let pixel = Program::pixel(3).parse();
    let vertex = Program::vertex(3).parse();
    let kinds = VsSamplerKinds::default();
    let refused = |result: Result<_, AirError>| result.err();
    assert_eq!(
        refused(emitter.vertex(&pixel, 0, 0, kinds).map(drop)),
        Some(AirError::Unsupported("a pixel shader as vertex stage"))
    );
    assert_eq!(
        refused(emitter.pixel(&vertex, VariantKey::default()).map(drop)),
        Some(AirError::Unsupported("a vertex shader as pixel stage"))
    );
    assert_eq!(
        refused(emitter.vertex(&vertex, 0, 7, kinds).map(drop)),
        Some(AirError::Unsupported("more than six clip planes"))
    );
    let program = Program::pixel(3)
        .sampler(0, TextureType::TextureCube)
        .op(TEXLD, r(0).all(), &[c(0).read(), s(0).read()])
        .parse();
    let variant = VariantKey {
        cube_sampler_mask: 1,
        fetch4_mask: 1,
        ..VariantKey::default()
    };
    assert_eq!(
        refused(emitter.pixel(&program, variant).map(drop)),
        Some(AirError::Unsupported("fetch4 on a cube or a volume"))
    );
}

/// An emitter that refused a shader still translates the next one.
#[test]
fn a_refusal_leaves_the_emitter_usable() {
    let good = Program::pixel(3)
        .op(MOV, oc(0).all(), &[c(0).read()])
        .parse();
    let bad = Program::pixel(3)
        .op(MOV, r(0).all(), &[c(1).read()])
        .bare(IF, &[program::boolean(0).read()])
        .parse();
    let variant = VariantKey::default();
    let expected = Emitter::new()
        .pixel(&good, variant)
        .expect("AIR")
        .bytes()
        .to_vec();
    let mut emitter = Emitter::new();
    assert!(emitter.pixel(&bad, variant).is_err());
    assert_eq!(
        emitter.pixel(&good, variant).expect("AIR").bytes(),
        expected
    );
}

#[test]
fn a_shader_past_the_size_limit_is_an_error() {
    let mut program = Program::pixel(3);
    for _ in 0..30_000 {
        program = program.op(ADD, r(0).all(), &[r(0).swizzle([1, 2, 3, 0]), c(1).read()]);
        program = program.op(MUL, r(0).all(), &[r(0).read(), r(0).swizzle([3, 0, 1, 2])]);
    }
    assert_eq!(refusal(&program), Some(AirError::TooLarge));
}

/// Damaged tokens give a module or an error, whatever they say.
#[test]
fn damaged_bytecode_does_not_panic() {
    let shaders = [
        pixel_with_inputs()
            .sampler(1, TextureType::Texture2D)
            .define(3, [0.0, 1.0, f32::INFINITY, f32::NAN])
            .op(SETP | (1 << 16), P0.all(), &[c(0).read(), v(0).read()])
            .op_if(P0.read(), MOV, r(0).all(), &[c(3).read()])
            .op(TEXLD, r(1).all(), &[v(1).read(), s(1).read()])
            .op(TEXKILL, r(1).all(), &[])
            .op(program::M4X4, r(2).all(), &[r(1).read(), c(2).read()])
            .op(MOV, ODEPTH.write(1), &[r(2).read()])
            .op(MUL, oc(0).all(), &[r(2).read(), r(1).read()]),
        Program::vertex(3)
            .declare(DeclUsage::Position, 0, o(0).all())
            .declare(DeclUsage::Fog, 0, o(1).write(1))
            .declare(DeclUsage::Normal, 0, o(1).write(6))
            .declare(DeclUsage::Position, 0, v(0).all())
            .define(5, [1.0; 4])
            .op(MOVA, a(0).all(), &[v(0).read()])
            .op(MOV, o(0).all(), &[c(4).relative(a(0), 0)])
            .op(program::NRM, o(1).all(), &[v(0).read()]),
        Program::vertex(2)
            .declare(DeclUsage::Position, 0, v(0).all())
            .op(MOV, raster(0).all(), &[v(0).read()])
            .op(program::LIT, od(0).all(), &[v(0).read()]),
    ];
    let mut random = Random::new(11);
    let mut emitter = Emitter::new();
    let mut modules = 0;
    for tokens in shaders.map(|shader| shader.tokens()) {
        for round in 0..20_000 {
            emitter.set_zero_products(round % 2 == 0);
            let mut damaged = tokens.clone();
            for _ in 0..=random.below(3) {
                let at = 1 + random.below(tokens.len() - 1);
                damaged[at] ^= 1 << random.below(32);
            }
            let Ok(program) = parse(&damaged) else {
                continue;
            };
            let mask = |random: &mut Random| u16::try_from(random.below(1 << 16)).expect("16 bits");
            let byte = |random: &mut Random| u8::try_from(random.below(256)).expect("8 bits");
            let variant = VariantKey {
                alpha_func: byte(&mut random) % 12,
                fog_mode: byte(&mut random) % 3,
                fog_table_mode: byte(&mut random) % 6,
                linked_input_mask: byte(&mut random),
                depth_sampler_mask: mask(&mut random),
                depth_fetch_mask: mask(&mut random),
                fetch4_mask: mask(&mut random),
                color_out_mask: byte(&mut random),
                flags: VariantFlags::from_bits_retain(byte(&mut random)),
                ..VariantKey::default()
            };
            let kinds = VsSamplerKinds::default();
            let planes = byte(&mut random) % 9;
            let provided = mask(&mut random);
            modules += usize::from(emitter.pixel(&program, variant).is_ok());
            modules += usize::from(emitter.vertex(&program, provided, planes, kinds).is_ok());
        }
    }
    assert!(modules > 10_000, "only {modules} modules");
}
