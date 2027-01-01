//! Whole modules, built by Metal or read back.

use super::{
    apple,
    disassembly::Module,
    metal::{self, Source, Targets},
    reader,
};
use crate::dxso::{
    DeclUsage, VariantKey,
    air::{
        AirError, Argument, Buffer, Emitter, FloatCompare, FunctionBuilder, IntCompare, Intrinsic,
        Lod, MAX_SIZE, Output, Stage, TextureKind, Ty, Value,
    },
    emit_ps_programmable, emit_vs_programmable,
    link::Semantic,
    parse,
};

/// `vs_2_0`: `dcl_position v0; mov oPos, v0; mov oD0, v0`.
const VERTEX_SHADER: [u32; 11] = [
    0xFFFE_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_0001,
    0xC00F_0000,
    0x90E4_0000,
    0x0200_0001,
    0xD00F_0000,
    0x90E4_0000,
    0x0000_FFFF,
];

/// `ps_2_0`: `dcl v0; mov oC0, v0`.
const PIXEL_SHADER: [u32; 8] = [
    0xFFFF_0200,
    0x0200_001F,
    0x8000_0000,
    0x900F_0000,
    0x0200_0001,
    0x800F_0800,
    0x90E4_0000,
    0x0000_FFFF,
];

/// The varyings every vertex stage writes and every pixel stage declares, in order.
pub fn fixed_varyings() -> impl Iterator<Item = Semantic> {
    std::iter::once(Semantic::new(DeclUsage::Position, 1))
        .chain((0..16).map(|index| Semantic::new(DeclUsage::Texcoord, index)))
        .chain((0..2).map(|index| Semantic::new(DeclUsage::Color, index)))
        .chain(std::iter::once(Semantic::new(DeclUsage::Fog, 0)))
}

/// Add the arguments every pixel stage has; returns the first colour.
pub fn fixed_pixel_arguments(builder: &mut FunctionBuilder) -> Value {
    let mut color = builder.argument(Argument::Position);
    for semantic in fixed_varyings() {
        let value = builder.argument(Argument::Varying(semantic));
        if semantic == Semantic::new(DeclUsage::Color, 0) {
            color = value;
        }
    }
    builder.argument(Argument::FogZ);
    color
}

/// Set the outputs every vertex stage has, all of them from attribute 0.
pub fn fixed_vertex_outputs(builder: &mut FunctionBuilder, position: Value) {
    let zero = builder.f32(0.0);
    let one = builder.f32(1.0);
    builder.output(Output::Position, position);
    for semantic in fixed_varyings() {
        builder.output(Output::Varying(semantic), position);
    }
    builder.output(Output::FogZ, zero);
    builder.output(Output::PointSize, one);
}

/// A vertex stage that writes attribute 0 to every varying of these tests.
pub fn vertex(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    fixed_vertex_outputs(builder, position);
    for semantic in extra_varyings() {
        builder.output(Output::Varying(semantic), position);
    }
    builder.ret();
    emitter.finish().expect("vertex module").bytes().to_vec()
}

/// A pixel stage that returns the first colour.
fn pixel(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(builder);
    builder.output(Output::Color(0), color);
    builder.ret();
    emitter.finish().expect("pixel module").bytes().to_vec()
}

/// The arguments of a pixel function that can call every intrinsic.
struct Inputs {
    /// Four unknown `float`s.
    floats: [Value; 4],
    /// An unknown `i32`.
    int: Value,
    /// The 2D, cube, volume and depth textures.
    textures: [Value; 4],
    sampler: Value,
    /// A varying the body interpolates.
    pulled: Value,
}

impl Inputs {
    fn declare(builder: &mut FunctionBuilder) -> Self {
        let color = fixed_pixel_arguments(builder);
        let bits = builder.argument(Argument::Buffer(Buffer::PsBool));
        let kinds = [
            TextureKind::Color2d,
            TextureKind::Cube,
            TextureKind::Volume,
            TextureKind::Depth2d,
        ];
        let mut slot = 0;
        let textures = kinds.map(|kind| {
            slot += 1;
            builder.argument(Argument::Texture(kind, slot - 1))
        });
        Self {
            floats: [0, 1, 2, 3].map(|lane| builder.extract(color, lane)),
            int: builder.load(bits),
            textures,
            sampler: builder.argument(Argument::Sampler(0)),
            pulled: builder.argument(Argument::PulledVarying(extra_varyings()[0])),
        }
    }

    /// Call `intrinsic` and return a `float` that depends on the result.
    fn call(&self, builder: &mut FunctionBuilder, intrinsic: Intrinsic) -> Value {
        let [x, y, z, w] = self.floats;
        let [flat, cube, volume, depth] = self.textures;
        let sampler = self.sampler;
        let uv = builder.vector(&[x, y]);
        let uvw = builder.vector(&[x, y, z]);
        let lod = |is_gradient, slope| {
            if is_gradient {
                Lod::Gradient(slope, slope)
            } else {
                Lod::Implicit
            }
        };
        let texel = match intrinsic {
            Intrinsic::Saturate
            | Intrinsic::Abs
            | Intrinsic::Sqrt
            | Intrinsic::ReciprocalSqrt
            | Intrinsic::Exp2
            | Intrinsic::PreciseExp
            | Intrinsic::Fract
            | Intrinsic::Log2
            | Intrinsic::Round
            | Intrinsic::RoundEven
            | Intrinsic::Floor
            | Intrinsic::Sin
            | Intrinsic::Cos
            | Intrinsic::Sign
            | Intrinsic::Dfdx
            | Intrinsic::Dfdy => return builder.call(intrinsic, &[x]),
            Intrinsic::Max | Intrinsic::Min | Intrinsic::Pow => {
                return builder.call(intrinsic, &[x, y]);
            }
            Intrinsic::Fma | Intrinsic::Mix | Intrinsic::Clamp | Intrinsic::MulAdd => {
                return builder.call(intrinsic, &[x, y, z]);
            }
            Intrinsic::Dot2 => return builder.call(intrinsic, &[uv, uv]),
            Intrinsic::Dot3 => return builder.call(intrinsic, &[uvw, uvw]),
            Intrinsic::Dot4 => {
                let vector = builder.vector(&[w, z, y, x]);
                return builder.call(intrinsic, &[vector, vector]);
            }
            Intrinsic::FloatFromUint | Intrinsic::FloatFromInt => {
                return builder.call(intrinsic, &[self.int]);
            }
            Intrinsic::SampleCount => {
                let zero = builder.i32(0);
                let count = builder.call(intrinsic, &[zero]);
                return int_as_float(builder, count);
            }
            Intrinsic::InterpolateCenter | Intrinsic::InterpolateCentroid => {
                builder.call(intrinsic, &[self.pulled])
            }
            Intrinsic::IntFromFloat | Intrinsic::ClampInt => {
                let int = if intrinsic == Intrinsic::ClampInt {
                    let [low, high] = [0, 255].map(|bound| builder.i32(bound));
                    builder.call(intrinsic, &[self.int, low, high])
                } else {
                    builder.call(intrinsic, &[x])
                };
                return int_as_float(builder, int);
            }
            Intrinsic::Any3 | Intrinsic::Any4 => {
                let zero = builder.f32(0.0);
                let below = [x, y, z, w].map(|lane| builder.fcmp(FloatCompare::Less, lane, zero));
                let len = if intrinsic == Intrinsic::Any3 { 3 } else { 4 };
                let vector = builder.vector(&below[..len]);
                let any = builder.call(intrinsic, &[vector]);
                return builder.select(any, x, y);
            }
            Intrinsic::Discard => {
                builder.discard();
                return x;
            }
            Intrinsic::Sample2d | Intrinsic::Gradient2d => {
                let lod = lod(intrinsic == Intrinsic::Gradient2d, uv);
                builder.sample(flat, sampler, uv, &lod)
            }
            Intrinsic::SampleCube | Intrinsic::GradientCube => {
                let lod = lod(intrinsic == Intrinsic::GradientCube, uvw);
                builder.sample(cube, sampler, uvw, &lod)
            }
            Intrinsic::Sample3d | Intrinsic::Gradient3d => {
                let lod = lod(intrinsic == Intrinsic::Gradient3d, uvw);
                builder.sample(volume, sampler, uvw, &lod)
            }
            Intrinsic::SampleDepth | Intrinsic::GradientDepth => {
                let lod = lod(intrinsic == Intrinsic::GradientDepth, uv);
                return builder.sample_depth(depth, sampler, uv, None, &lod);
            }
            Intrinsic::CompareDepth | Intrinsic::CompareGradientDepth => {
                let lod = lod(intrinsic == Intrinsic::CompareGradientDepth, uv);
                return builder.sample_depth(depth, sampler, uv, Some(z), &lod);
            }
            Intrinsic::Gather2d => builder.gather(flat, sampler, uv, 1),
            Intrinsic::GatherDepth => builder.gather(depth, sampler, uv, 0),
            Intrinsic::Width2d
            | Intrinsic::Height2d
            | Intrinsic::WidthDepth
            | Intrinsic::HeightDepth => {
                let is_depth = matches!(intrinsic, Intrinsic::WidthDepth | Intrinsic::HeightDepth);
                let is_width = matches!(intrinsic, Intrinsic::Width2d | Intrinsic::WidthDepth);
                let [width, height] = builder.texture_size(if is_depth { depth } else { flat });
                return int_as_float(builder, if is_width { width } else { height });
            }
        };
        builder.extract(texel, 1)
    }
}

/// A `float` that depends on an `i32`, without another intrinsic.
fn int_as_float(builder: &mut FunctionBuilder, int: Value) -> Value {
    let zero = builder.i32(0);
    let is_zero = builder.icmp(IntCompare::Equal, int, zero);
    let [yes, no] = [1.0, 0.25].map(|value| builder.f32(value));
    builder.select(is_zero, yes, no)
}

/// Return `value` in every lane of the first colour and finish the module.
fn return_float(emitter: &mut Emitter, value: Value) -> Vec<u8> {
    let builder = &mut emitter.builder;
    let color = builder.vector(&[value; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    let metallib = emitter.finish().expect("pixel module");
    metallib.bytes().to_vec()
}

#[test]
fn metal_accepts_every_intrinsic() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    for &intrinsic in Intrinsic::ALL {
        let builder = emitter.begin(Stage::Pixel);
        let inputs = Inputs::declare(builder);
        let value = inputs.call(builder, intrinsic);
        let pixel = return_float(&mut emitter, value);
        let functions = reader::functions(&reader::read(&pixel));
        assert_eq!(functions.len(), 2, "{intrinsic:?}: {functions:?}");
        build_pixel(&vertex, &pixel);
    }
}

/// Build a pixel module with one colour on top of the minimal vertex module.
fn build_pixel(vertex: &[u8], pixel: &[u8]) {
    metal::build(
        &Source::Air(vertex),
        &Source::Air(pixel),
        &Targets {
            attributes: 1,
            colors: 1,
        },
    );
}

#[test]
fn metal_accepts_every_level_of_detail() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    let builder = emitter.begin(Stage::Pixel);
    let inputs = Inputs::declare(builder);
    let [x, y, z, w] = inputs.floats;
    let [flat, cube, volume, depth] = inputs.textures;
    let uv = builder.vector(&[x, y]);
    let uvw = builder.vector(&[x, y, z]);
    let mut sum = x;
    for lod in [Lod::Bias(w), Lod::Level(w)] {
        for (texture, coordinate) in [(flat, uv), (cube, uvw), (volume, uvw)] {
            let texel = builder.sample(texture, inputs.sampler, coordinate, &lod);
            let lane = builder.extract(texel, 2);
            sum = builder.fadd(sum, lane);
        }
        for reference in [None, Some(z)] {
            let lane = builder.sample_depth(depth, inputs.sampler, uv, reference, &lod);
            sum = builder.fadd(sum, lane);
        }
    }
    build_pixel(&vertex, &return_float(&mut emitter, sum));
}

/// Record codes of a load and a call.
const LOAD: u64 = 20;
const CALL: u64 = 34;

#[test]
fn a_module_holds_only_what_its_result_and_effects_need() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let inputs = Inputs::declare(builder);
    let buffer = builder.argument(Argument::Buffer(Buffer::PsFloat));
    let row = builder.i64(5);
    let mut read = |lane| {
        let address = builder.element(buffer, &[row]);
        let row = builder.load(address);
        builder.extract(row, lane)
    };
    let [first, second] = [read(0), read(1)];
    inputs.call(builder, Intrinsic::Sample2d);
    inputs.call(builder, Intrinsic::Discard);
    let sum = builder.fadd(first, second);
    let root = builder.call(Intrinsic::ReciprocalSqrt, &[sum]);
    let records = reader::read(&return_float(&mut emitter, root));

    assert_eq!(reader::count(&records, LOAD), 1);
    assert_eq!(reader::count(&records, CALL), 2);
    assert_eq!(
        reader::functions(&records),
        ["mtld3d_ps", "air.fast_rsqrt.f32", "air.discard_fragment"]
    );
}

#[test]
fn metal_accepts_buffers_blocks_and_loops() {
    let mut emitter = Emitter::new();

    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    let rows = builder.argument(Argument::Buffer(Buffer::VsFloat));
    let fixup = builder.argument(Argument::Buffer(Buffer::PosFixup));
    let draw = builder.argument(Argument::Buffer(Buffer::VsDraw));
    let ints = builder.argument(Argument::Buffer(Buffer::VsInt));
    let bits = builder.argument(Argument::Buffer(Buffer::VsBool));
    let lods = builder.argument(Argument::Buffer(Buffer::VsLod));
    let zero = builder.i64(0);
    let [one, two, four] = [1, 2, 4].map(|value| builder.i32(value));
    let mut sum = {
        let address = builder.element(fixup, &[zero, four]);
        builder.load(address)
    };
    let row = builder.i64(3);
    let floats = [
        builder.element(draw, &[zero, one]),
        builder.element(draw, &[zero, two, row]),
        builder.element(lods, &[row]),
    ];
    for address in floats {
        let vector = builder.load(address);
        let lane = builder.extract(vector, 1);
        sum = builder.fadd(sum, lane);
    }
    // A relative constant row, bounded and offset as the shader file asks.
    let address = builder.element(ints, &[row]);
    let int = builder.load(address);
    let int = builder.extract(int, 2);
    let int = builder.add(int, four);
    let low = builder.i32(0);
    let high = builder.i32(255);
    let int = builder.call(Intrinsic::ClampInt, &[int, low, high]);
    let index = builder.sign_extend(int);
    let address = builder.element(rows, &[index]);
    let vector = builder.load(address);
    let lane = builder.extract(vector, 3);
    let bits = builder.load(bits);
    let bit = builder.shift_right(bits, four);
    let bit = builder.and(bit, one);
    let bit = builder.icmp(IntCompare::NotEqual, bit, low);
    let sum = builder.select(bit, sum, lane);
    let parts = [0, 1, 2].map(|lane| builder.extract(position, lane));
    let moved = builder.vector(&[parts[0], parts[1], parts[2], sum]);
    fixed_vertex_outputs(builder, moved);
    builder.allow_non_finite();
    builder.ret();
    let metallib = emitter.finish().expect("vertex module");
    let vertex = metallib.bytes().to_vec();

    let builder = emitter.begin(Stage::Pixel);
    let inputs = Inputs::declare(builder);
    let [x, y, z, w] = inputs.floats;
    let entry = builder.current_block();
    let body = builder.block(entry);
    let after = builder.block(body);
    let kill = builder.block(after);
    let end = builder.block(after);
    builder.br(body);

    builder.start_block(body);
    let sum = builder.phi(Ty::F32, 2);
    let round = builder.phi(Ty::I32, 2);
    let next_sum = builder.call(Intrinsic::Fma, &[sum, y, z]);
    let one = builder.i32(1);
    let next_round = builder.add(round, one);
    let zero = builder.i32(0);
    let limit = builder.i32(12);
    let done = builder.icmp(IntCompare::Equal, next_round, limit);
    for (phi, first, next) in [(sum, x, next_sum), (round, zero, next_round)] {
        builder.set_source(phi, 0, first, entry);
        builder.set_source(phi, 1, next, body);
    }
    builder.br_if(done, after, body);

    builder.start_block(after);
    let keep = builder.fcmp(FloatCompare::GreaterEqual, next_sum, w);
    let fails = builder.not(keep);
    let never = builder.bool(false);
    let fails = builder.xor(fails, never);
    builder.br_if(fails, kill, end);

    builder.start_block(kill);
    builder.discard();
    builder.br(end);

    builder.start_block(end);
    let negative = builder.fneg(next_sum);
    let quotient = builder.fdiv(negative, w);
    let pixel = return_float(&mut emitter, quotient);
    build_pixel(&vertex, &pixel);
}

/// Record codes of a comparison and a select.
const COMPARE: u64 = 28;
const SELECT: u64 = 29;

/// Name the first values again after `between` others and return the module.
fn distant_operands(emitter: &mut Emitter, between: u32) -> Vec<u8> {
    let builder = emitter.begin(Stage::Pixel);
    let inputs = Inputs::declare(builder);
    let [x, y, z, w] = inputs.floats;
    let mut sum = x;
    for step in 0..between {
        sum = if step % 2 == 0 {
            builder.fmul(sum, y)
        } else {
            builder.fadd(sum, z)
        };
    }
    let below = builder.fcmp(FloatCompare::Less, x, y);
    let chosen = builder.select(below, z, w);
    let power = builder.call(Intrinsic::Pow, &[y, chosen]);
    let flat = inputs.textures[0];
    let uv = builder.vector(&[x, y]);
    let texel = builder.sample(flat, inputs.sampler, uv, &Lod::Implicit);
    let lane = builder.extract(texel, 3);
    let product = builder.fmul(power, lane);
    let sum = builder.fadd(sum, product);
    return_float(emitter, sum)
}

#[test]
fn an_operand_can_be_as_far_away_as_the_size_limit_allows() {
    let mut emitter = Emitter::new();
    let far = 250_000;
    let bytes = distant_operands(&mut emitter, far);
    let records = reader::read(&bytes);
    let operands = |code| {
        let mut found = records
            .iter()
            .filter(|record| record.block == 12 && record.code == code);
        let record = found.next().expect("the instruction");
        assert!(found.next().is_none());
        &record.operands
    };
    let far = u64::from(far);
    // `x`, `y`, `z` and `w` are consecutive values.
    let compare = operands(COMPARE);
    assert!(compare[0] > far);
    assert_eq!(compare[1], compare[0] - 1);
    let select = operands(SELECT);
    assert_eq!(select[..3], [compare[0] - 1, compare[0] - 2, 1]);
    assert_eq!(reader::count(&records, CALL), 2);
}

#[test]
fn instructions_read_back_as_written() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let position = builder.argument(Argument::Position);
    let rows = builder.argument(Argument::Buffer(Buffer::PsFloat));
    let texels = builder.argument(Argument::Buffer(Buffer::Subtexel));
    let ints = builder.argument(Argument::Buffer(Buffer::PsInt));
    let bits = builder.argument(Argument::Buffer(Buffer::PsBool));
    let texture = builder.argument(Argument::Texture(TextureKind::Color2d, 0));
    let sampler = builder.argument(Argument::Sampler(0));
    let x = builder.extract(position, 0);
    let y = builder.extract(position, 1);
    let sum = builder.fadd(x, y);
    let difference = builder.fsub(sum, y);
    let product = builder.fmul(difference, x);
    let quotient = builder.fdiv(product, y);
    let negative = builder.fneg(quotient);
    let ordered = builder.fcmp(FloatCompare::Less, negative, x);
    let unordered = builder.fcmp(FloatCompare::UnorderedLess, x, y);
    let both = builder.and(ordered, unordered);
    let chosen = builder.select(both, x, negative);
    let ints = builder.load(ints);
    let int = builder.extract(ints, 2);
    let word = builder.load(bits);
    let int = builder.add(int, word);
    let four = builder.i32(4);
    let shifted = builder.shift_right(int, four);
    let is_four = builder.icmp(IntCompare::NotEqual, shifted, four);
    let int = builder.select(is_four, int, shifted);
    let index = builder.sign_extend(int);
    let address = builder.element(rows, &[index]);
    let row = builder.load(address);
    let address = builder.element(texels, &[index]);
    let slope = builder.load(address);
    let coordinate = builder.vector(&[chosen, x]);
    let texel = builder.sample(
        texture,
        sampler,
        coordinate,
        &Lod::Gradient(slope, coordinate),
    );
    builder.output(Output::Color(0), texel);
    builder.output(Output::Color(1), row);
    builder.ret();
    let bytes = emitter.finish().expect("pixel module").bytes().to_vec();
    assert_eq!(
        Module::new(&bytes).body(),
        [
            "%7 = extractelement %0, 0",
            "%8 = extractelement %0, 1",
            "%9 = fadd nnan ninf nsz arcp afn %7, %8",
            "%10 = fsub nnan ninf nsz arcp afn %9, %8",
            "%11 = fmul nnan ninf nsz arcp afn %7, %10",
            "%12 = fdiv nnan ninf nsz arcp afn %11, %8",
            "%13 = fneg nnan ninf nsz arcp afn %12",
            "%14 = fcmp nnan ninf nsz arcp afn olt %13, %7",
            "%15 = fcmp nnan ninf nsz arcp afn ult %7, %8",
            "%16 = and %14, %15",
            "%17 = select nsz arcp afn %16, %7, %13",
            "%18 = load <4 x i32>, %3, align 16",
            "%19 = extractelement %18, 2",
            "%20 = load i32, %4, align 4",
            "%21 = add nsw %19, %20",
            "%22 = lshr %21, 4",
            "%23 = icmp ne %22, 4",
            "%24 = select %23, %21, %22",
            "%25 = sext %24 to i64",
            "%26 = getelementptr inbounds <4 x float>, %1, %25",
            "%27 = load <4 x float>, %26, align 16",
            "%28 = getelementptr inbounds <2 x float>, %2, %25",
            "%29 = load <2 x float>, %28, align 8",
            "%30 = insertelement poison, %17, 0",
            "%31 = insertelement %30, %7, 1",
            "%32 = tail call @air.sample_texture_2d_grad.v4f32(nocapture readonly %5, \
             nocapture readonly %6, %31, %29, %31, 0.0, true, zeroinitializer, 0) \
             #argmemonly nounwind readonly willreturn",
            "%33 = extractvalue %32, 0",
            "%34 = insertvalue undef, %33, 0",
            "%35 = insertvalue %34, %27, 1",
            "ret %35",
        ]
    );
}

/// Neither direction has the flags of fast arithmetic, as with Apple's compiler.
///
/// The bits nothing uses are left out.
#[test]
fn bits_are_read_with_a_cast() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let position = builder.argument(Argument::Position);
    let [x, y] = [0, 1].map(|lane| builder.extract(position, lane));
    builder.bitcast(y);
    let bits = builder.bitcast(x);
    let one = builder.i32(1);
    let next = builder.add(bits, one);
    let next = builder.bitcast(next);
    let body = Module::new(&return_float(&mut emitter, next)).body();
    assert_eq!(
        body[..4],
        [
            "%1 = extractelement %0, 0",
            "%2 = bitcast %1 to i32",
            "%3 = add nsw %2, 1",
            "%4 = bitcast %3 to float",
        ]
    );
}

/// The operand after the sampler is the format, which only a depth texture has.
#[test]
fn a_depth_sample_reads_as_apples() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let position = builder.argument(Argument::Position);
    let texture = builder.argument(Argument::Texture(TextureKind::Depth2d, 0));
    let sampler = builder.argument(Argument::Sampler(0));
    let [x, y, z, w] = [0, 1, 2, 3].map(|lane| builder.extract(position, lane));
    let coordinate = builder.vector(&[x, y]);
    let level = Lod::Level(w);
    let depth = builder.sample_depth(texture, sampler, coordinate, None, &level);
    let compared = builder.sample_depth(texture, sampler, coordinate, Some(z), &level);
    let sum = builder.fadd(depth, compared);
    let module = Module::new(&return_float(&mut emitter, sum));
    let body = module.body();
    let calls: Vec<_> = body.iter().filter(|line| line.contains("call")).collect();
    assert_eq!(
        calls,
        [
            "%9 = tail call @air.sample_depth_2d.f32(nocapture readonly %1, \
             nocapture readonly %2, 1, %8, true, zeroinitializer, true, %6, 0.0, 0) \
             #argmemonly convergent nounwind readonly willreturn",
            "%11 = tail call @air.sample_compare_depth_2d.f32(nocapture readonly %1, \
             nocapture readonly %2, 1, %8, %5, true, zeroinitializer, true, %6, 0.0, 0) \
             #argmemonly convergent nounwind readonly willreturn",
        ]
    );
}

#[test]
fn a_warm_emitter_keeps_its_buffers() {
    let mut emitter = Emitter::new();
    let first = distant_operands(&mut emitter, 5000);
    let room = |emitter: &Emitter| {
        (
            emitter.numbers.as_ptr(),
            emitter.out.as_ptr(),
            emitter.builder.insts().as_ptr(),
            emitter.builder.operands().as_ptr(),
        )
    };
    let before = room(&emitter);
    distant_operands(&mut emitter, 10);
    assert!(distant_operands(&mut emitter, 5000) == first);
    assert_eq!(room(&emitter), before);
}

#[test]
fn a_function_past_the_size_limit_is_refused() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(builder);
    let mut value = builder.extract(color, 0);
    for _ in 0..MAX_SIZE {
        value = builder.fmul(value, value);
    }
    let color = builder.vector(&[value; 4]);
    builder.output(Output::Color(0), color);
    builder.ret();
    assert_eq!(emitter.finish().err(), Some(AirError::TooLarge));

    let builder = emitter.begin(Stage::Pixel);
    builder.phi(Ty::F32, 1 << 17);
    assert!(builder.insts().len() < 100);
    assert_eq!(emitter.finish().err(), Some(AirError::TooLarge));
}

#[test]
fn metal_accepts_minimal_stages() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    let pixel = pixel(&mut emitter);
    let vertex_msl = emit_vs_programmable(&parse(&VERTEX_SHADER).expect("vertex shader"))
        .expect("vertex source");
    let pixel_msl = emit_ps_programmable(
        &parse(&PIXEL_SHADER).expect("pixel shader"),
        VariantKey::default(),
    )
    .expect("pixel source");

    let targets = Targets {
        attributes: 1,
        colors: 1,
    };
    for (vertex, pixel) in [
        (Source::Air(&vertex), Source::Air(&pixel)),
        (Source::Air(&vertex), Source::Msl(&pixel_msl)),
        (Source::Msl(&vertex_msl), Source::Air(&pixel)),
    ] {
        metal::build(&vertex, &pixel, &targets);
    }
}

/// Varyings only some shaders have.
fn extra_varyings() -> [Semantic; 2] {
    [
        Semantic::new(DeclUsage::Normal, 0),
        Semantic::new(DeclUsage::BlendWeight, 15),
    ]
}

/// The textures and samplers of a stage with one of each kind.
fn textures(builder: &mut FunctionBuilder) {
    let kinds = [
        TextureKind::Color2d,
        TextureKind::Cube,
        TextureKind::Volume,
        TextureKind::Depth2d,
    ];
    for (slot, kind) in (0..).zip(kinds) {
        builder.argument(Argument::Texture(kind, slot));
        builder.argument(Argument::Sampler(slot));
    }
}

/// A vertex stage with every argument and output.
fn full_vertex(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    for location in 1..16 {
        builder.argument(Argument::Attribute(location));
    }
    for buffer in [
        Buffer::VsFloat,
        Buffer::PosFixup,
        Buffer::VsDraw,
        Buffer::VsInt,
        Buffer::VsBool,
        Buffer::VsLod,
    ] {
        builder.argument(Argument::Buffer(buffer));
    }
    textures(builder);
    builder.argument(Argument::VertexNumber);
    builder.argument(Argument::Buffer(Buffer::VsRows));
    fixed_vertex_outputs(builder, position);
    for semantic in extra_varyings() {
        builder.output(Output::Varying(semantic), position);
    }
    let one = builder.f32(1.0);
    let distances = builder.clip_distance_array(&[one; 6]);
    builder.output(Output::ClipDistances, distances);
    builder.ret();
    emitter.finish().expect("vertex module").bytes().to_vec()
}

/// A pixel stage with every argument and output.
fn full_pixel(emitter: &mut Emitter) -> Vec<u8> {
    let builder = emitter.begin(Stage::Pixel);
    let color = fixed_pixel_arguments(builder);
    let [normal, weight] = extra_varyings();
    let normal = builder.argument(Argument::PulledVarying(normal));
    let weight = builder.argument(Argument::FlatVarying(weight));
    builder.argument(Argument::PointCoord);
    for buffer in [
        Buffer::PsFloat,
        Buffer::AlphaRef,
        Buffer::Fog,
        Buffer::BumpEnv,
        Buffer::LodBias,
        Buffer::Subtexel,
        Buffer::PsDraw,
        Buffer::PsInt,
        Buffer::PsBool,
    ] {
        builder.argument(Argument::Buffer(buffer));
    }
    textures(builder);
    builder.argument(Argument::Texture(TextureKind::Color2d, 15));
    builder.argument(Argument::Sampler(15));
    builder.argument(Argument::FrontFacing);
    builder.argument(Argument::CoveredSamples);
    let normal = builder.call(Intrinsic::InterpolateCenter, &[normal]);
    let half = builder.f32(0.5);
    let blend = builder.vector(&[half, half, half, half]);
    for (slot, value) in (0..).zip([color, normal, weight, blend]) {
        builder.output(Output::Color(slot), value);
    }
    builder.output(Output::Depth, half);
    let mask = builder.i32(-1);
    builder.output(Output::SampleMask, mask);
    builder.ret();
    emitter.finish().expect("pixel module").bytes().to_vec()
}

#[test]
fn metal_accepts_every_argument_and_output() {
    let mut emitter = Emitter::new();
    let vertex = full_vertex(&mut emitter);
    let pixel = full_pixel(&mut emitter);
    metal::build(
        &Source::Air(&vertex),
        &Source::Air(&pixel),
        &Targets {
            attributes: 0xFFFF,
            colors: 4,
        },
    );
}

#[test]
fn the_settings_and_the_signature_read_as_apples() {
    let mut emitter = Emitter::new();
    let vertex = Module::new(&full_vertex(&mut emitter));
    let pixel = Module::new(&full_pixel(&mut emitter));
    assert_eq!(vertex.signature("air.vertex"), apple::VERTEX);
    assert_eq!(pixel.signature("air.fragment"), apple::PIXEL);
    for module in [vertex, pixel] {
        let lists = [
            "llvm.module.flags",
            "air.compile_options",
            "air.version",
            "air.language_version",
        ];
        let settings: Vec<_> = lists
            .iter()
            .flat_map(|list| {
                let nodes = module.named(list).into_iter();
                nodes.map(move |node| format!("{list} = {node}"))
            })
            .collect();
        assert_eq!(settings, apple::SETTINGS);
    }
}

#[test]
fn the_clip_distances_have_the_length_the_stage_asked_for() {
    let mut emitter = Emitter::new();
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    let distances = [0, 1, 2].map(|lane| builder.extract(position, lane));
    let distances = builder.clip_distance_array(&distances);
    builder.output(Output::Position, position);
    builder.output(Output::ClipDistances, distances);
    builder.ret();
    let bytes = emitter.finish().expect("vertex module").bytes().to_vec();
    let module = Module::new(&bytes);
    let expected = r#"!{!"air.clip_distance", !"air.clip_distance_array_size", i32 3, !"air.arg_type_name", !"float"}"#;
    assert_eq!(module.signature("air.vertex")[1], expected);
    let declaration = module.declaration(&module.functions()[0]);
    assert!(declaration.contains("[3 x float]"), "{declaration}");
    let body = module.body();
    let inserts = [
        "%4 = insertvalue poison, %1, 0",
        "%5 = insertvalue %4, %2, 1",
        "%6 = insertvalue %5, %3, 2",
        "%7 = insertvalue undef, %0, 0",
    ];
    assert_eq!(&body[body.len() - 6..][..4], inserts);
}

/// The parameters of the entry function with their attributes.
fn parameters(metallib: &[u8]) -> String {
    let module = Module::new(metallib);
    let declaration = module.declaration(&module.functions()[0]);
    let (_, parameters) = declaration.split_once("s(").expect("parameters");
    parameters.to_owned()
}

#[test]
fn buffers_and_samplers_have_apples_parameter_attributes() {
    let mut emitter = Emitter::new();
    let vertex = [
        r#"<4 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias""#,
        r#"%struct.PosFixup addrspace(2)* nocapture readonly align 4 dereferenceable(20) "air-buffer-no-alias""#,
        r#"%struct.VsDraw addrspace(2)* nocapture readonly align 16 dereferenceable(192) "air-buffer-no-alias""#,
        r#"<4 x i32> addrspace(2)* nocapture readonly "air-buffer-no-alias""#,
        r#"i32 addrspace(2)* nocapture readonly align 4 dereferenceable(4) "air-buffer-no-alias""#,
        r#"<2 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias""#,
        "%struct._texture_2d_t addrspace(1)*",
        "%struct._sampler_t addrspace(2)* nocapture readonly",
        "%struct._texture_cube_t addrspace(1)*",
    ];
    let expected = format!("{}{}", "<4 x float>, ".repeat(16), vertex.join(", "));
    let found = parameters(&full_vertex(&mut emitter));
    assert!(found.starts_with(&expected), "{found}");
    let pixel = [
        "<2 x float>",
        r#"<4 x float> addrspace(2)* nocapture readonly "air-buffer-no-alias""#,
        r#"float addrspace(2)* nocapture readonly align 4 dereferenceable(4) "air-buffer-no-alias""#,
    ];
    let found = parameters(&full_pixel(&mut emitter));
    assert!(found.contains(&pixel.join(", ")), "{found}");
    let draw = r#"%struct.PsDraw addrspace(2)* nocapture readonly align 16 dereferenceable(16) "air-buffer-no-alias""#;
    assert!(found.contains(draw), "{found}");
}

#[test]
fn every_intrinsic_is_declared_and_called_as_apple_does() {
    let mut emitter = Emitter::new();
    let mut seen = Vec::new();
    for class in apple::CLASSES {
        for &(intrinsic, declaration) in class.members {
            let builder = emitter.begin(Stage::Pixel);
            let inputs = Inputs::declare(builder);
            let value = inputs.call(builder, intrinsic);
            let module = Module::new(&return_float(&mut emitter, value));
            let [_, function] = module.functions() else {
                panic!("{intrinsic:?} is the only callee");
            };
            assert_eq!(module.declaration(function), declaration);
            assert_eq!(module.function_attributes(function), class.declared);

            let name = format!("@{}(", function.name);
            let body = module.body();
            let call = body.iter().find(|line| line.contains(&name));
            let call = call.expect("a call");
            let (head, arguments) = call.split_once(&name).expect("a call");
            let flags = head.split_once("tail call").expect("a tail call").1;
            assert_eq!(flags.trim(), class.flags, "{call}");
            let attributes = arguments.split_once(" #").map_or("", |(_, set)| set);
            assert_eq!(attributes, class.called, "{call}");
            let of_parameters = |text: &str| text.matches("nocapture readonly").count();
            assert_eq!(of_parameters(call), of_parameters(declaration), "{call}");
            seen.push(intrinsic);
        }
    }
    seen.sort_unstable_by_key(|&intrinsic| intrinsic as u8);
    assert_eq!(seen, Intrinsic::ALL);
}

#[test]
fn the_entry_function_has_the_attributes_of_what_it_does() {
    let mut emitter = Emitter::new();
    let cases = [
        (Intrinsic::ReciprocalSqrt, true, apple::PURE),
        (Intrinsic::ReciprocalSqrt, false, apple::PURE_NON_FINITE),
        (Intrinsic::Sample2d, true, apple::SAMPLING),
        (Intrinsic::Dfdx, true, apple::CONVERGENT),
        // Apple drops `convergent` for these, which a stage may keep.
        (Intrinsic::Gradient2d, true, apple::SAMPLING),
        (Intrinsic::Width2d, true, apple::SAMPLING),
        (Intrinsic::InterpolateCenter, true, apple::SAMPLING),
        (Intrinsic::Discard, true, apple::CONVERGENT),
    ];
    for (intrinsic, is_finite, expected) in cases {
        let builder = emitter.begin(Stage::Pixel);
        let inputs = Inputs::declare(builder);
        let value = inputs.call(builder, intrinsic);
        if !is_finite {
            builder.allow_non_finite();
        }
        let module = Module::new(&return_float(&mut emitter, value));
        let attributes = module.function_attributes(&module.functions()[0]);
        assert_eq!(attributes, expected, "{intrinsic:?}");
    }
}

#[test]
fn metal_accepts_a_stage_with_one_or_no_output() {
    let mut emitter = Emitter::new();
    let vertex = vertex(&mut emitter);
    let targets = Targets {
        attributes: 1,
        colors: 0,
    };

    let builder = emitter.begin(Stage::Pixel);
    fixed_pixel_arguments(builder);
    builder.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    metal::build(&Source::Air(&vertex), &Source::Air(&pixel), &targets);

    let builder = emitter.begin(Stage::Pixel);
    fixed_pixel_arguments(builder);
    let depth = builder.f32(0.5);
    builder.output(Output::Depth, depth);
    builder.ret();
    let pixel = emitter.finish().expect("pixel module").bytes().to_vec();
    metal::build(&Source::Air(&vertex), &Source::Air(&pixel), &targets);
}

/// The `HASH` tag of a vertex module and the hash its caller gets.
///
/// The module declares `attributes` attributes and writes `depth` to `fog_z`.
fn vertex_tag(emitter: &mut Emitter, attributes: u8, depth: f32) -> ([u8; 32], u128) {
    let builder = emitter.begin(Stage::Vertex);
    let position = builder.argument(Argument::Attribute(0));
    for location in 1..attributes {
        builder.argument(Argument::Attribute(location));
    }
    let depth = builder.f32(depth);
    builder.output(Output::Position, position);
    builder.output(Output::FogZ, depth);
    builder.ret();
    let metallib = emitter.finish().expect("vertex module");
    let bytes = metallib.bytes();
    let tag = bytes
        .windows(4)
        .position(|name| name == b"HASH")
        .expect("hash tag");
    let tag = bytes[tag + 6..][..32].try_into().expect("32 bytes");
    (tag, metallib.hash())
}

#[test]
fn the_hash_tag_tells_modules_apart() {
    let mut emitter = Emitter::new();
    let first = vertex_tag(&mut emitter, 1, 0.5);
    let other_body = vertex_tag(&mut emitter, 1, 0.25);
    let other_attributes = vertex_tag(&mut emitter, 2, 0.5);
    assert_ne!(first, other_body);
    assert_ne!(first, other_attributes);
    assert_eq!(first, vertex_tag(&mut emitter, 1, 0.5));
    let (tag, hash) = first;
    assert_eq!(tag[..16], hash.to_le_bytes());
    assert_eq!(tag[16..], hash.to_le_bytes());
}

#[test]
fn an_emission_depends_on_its_input_alone() {
    let mut emitter = Emitter::new();
    let first = [vertex(&mut emitter), pixel(&mut emitter)];
    let again = [vertex(&mut emitter), pixel(&mut emitter)];
    assert_eq!(first, again);
    // A function that sets everything a function can leave behind.
    full_vertex(&mut emitter);
    let builder = emitter.begin(Stage::Pixel);
    let inputs = Inputs::declare(builder);
    builder.allow_non_finite();
    let entry = builder.current_block();
    let end = builder.block(entry);
    builder.br(end);
    builder.start_block(end);
    let value = builder.phi(Ty::F32, 1);
    builder.set_source(value, 0, inputs.floats[0], entry);
    return_float(&mut emitter, value);
    let last = [pixel(&mut emitter), vertex(&mut emitter)];
    assert_eq!([&first[1], &first[0]], [&last[0], &last[1]]);
    assert_eq!(first[0], vertex(&mut Emitter::new()));
}
