//! The computations of the table, handed to Metal without the workaround.
//!
//! Each function draws the computation and one that gives the same in a way
//! Metal gets right, and says where they differ. It is MSL where that shows
//! the fault. Apple's front end removes some faults before the compiler of the
//! driver sees them; for those it is AIR, with the operand hidden from
//! [`FunctionBuilder`], which would not emit it.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::{
    super::{
        super::{
            Argument, BlockId, Buffer, Emitter, FloatCompare, FunctionBuilder, IntCompare,
            Intrinsic, Lod, Output, Stage, TextureKind, Ty, Value,
        },
        image::{Image, VERTEX_BYTES, bytes},
        metal::{self, Bound, Draw, Source, Targets},
        modules::fixed_pixel_arguments,
        scene::Varyings,
        values::return_values,
    },
    DRAWS, Inputs, Lanes, SIDE, rows, scene,
};
use crate::dxso::{DeclUsage, PS_ENTRY, VS_ENTRY, link::Semantic};

/// The rows Metal is asked for, by their names.
///
/// `slt-sge` and `if-size` are not here: no draw ever got them wrong, but the
/// lowering avoids them with the rest. Another row asks for the same fault as
/// `unused-loop-uploaded`, `slope-unwritten`, `slope-copied` and the other
/// samples.
const FAULTS: [(&str, Fault); 16] = [
    ("max", max),
    ("min", min),
    ("abs-attribute", attribute_size),
    ("abs-texel", texel_size),
    ("cmp-texel", chosen_texel_size),
    ("difference", texel_difference),
    ("switch-in-loop", switch_in_loop),
    ("compiler-crash", crashing_loop),
    ("table-walk-loop", table_walk),
    ("table-walk-rep", table_walk),
    ("unused-loop", unused_loop),
    ("pow", power_of_zero),
    ("slope-uploaded", slope_of_a_constant),
    ("slope-computed", slope_of_a_sum),
    ("sample-uploaded", sample_at_a_constant),
    ("sample-computed", sample_at_a_sum),
];

/// Asks Metal for a computation without the workaround; `Err` says what is wrong.
type Fault = fn() -> Result<(), String>;

/// A triangle around the target, or the first vertex as a point that covers it.
const COVER: &str = "
    struct Covering { float4 position [[position]]; float size [[point_size]]; };
    vertex Covering VERTEX(uint id [[vertex_id]], constant float *is_point [[buffer(1)]]) {
        float2 corner = float2(id == 1 ? 3 : -1, id == 2 ? 3 : -1);
        return { float4(*is_point > 0 ? 0 : corner, 0, 1), 16 };
    }";

/// The start of every source.
const HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// `source` with the names of the entry points.
fn msl(source: &str) -> String {
    let source = source
        .replace("VERTEX", VS_ENTRY)
        .replace("PIXEL", PS_ENTRY);
    format!("{HEADER}{source}")
}

/// The first target of a draw of pixels that read a table, a range and a signed texture.
fn shade(pixel: &Source<'_>, is_point: bool, [table, range]: [&[u8]; 2]) -> Vec<Lanes> {
    let bound = |slot, bytes: &[u8]| Bound {
        slot,
        bytes: bytes.to_vec(),
        offset: 0,
    };
    let vertices = if is_point { 1 } else { 3 };
    let call = Draw {
        size: SIDE,
        vertex: vec![
            bound(0, &vec![0; vertices * VERTEX_BYTES]),
            bound(1, &bytes(&[f32::from(u8::from(is_point))])),
        ],
        // The slots of the constants of a pixel shader, whatever the source reads.
        pixel: vec![bound(15, table), bound(11, range), bound(12, &[0xFF; 4])],
        textures: vec![Image::Signed],
        points: is_point,
        tile: None,
    };
    let targets = Targets {
        attributes: 0,
        colors: 4,
    };
    let vertex = msl(COVER);
    metal::draw(&Source::Msl(&vertex), pixel, &targets, &call).swap_remove(0)
}

/// Draw both several times and say where the first differs from the second.
fn compare(draw: impl Fn(bool) -> Vec<Lanes>) -> Result<(), String> {
    let right = draw(false);
    for _ in 0..DRAWS {
        let drawn = draw(true);
        let pairs = drawn.iter().zip(&right);
        let mut differing = pairs.filter(|(drawn, right)| {
            let lanes = drawn.iter().zip(*right);
            lanes
                .into_iter()
                .any(|(drawn, right)| drawn.to_bits() != right.to_bits())
        });
        if let Some((drawn, right)) = differing.next() {
            let count = 1 + differing.count();
            return Err(format!("{count} differ, {drawn:?} is not {right:?}"));
        }
    }
    Ok(())
}

/// Compare two bodies of a pixel function; `x` is a signed texel, `y` and `z` are choices.
fn compare_texels(faulty: &str, right: &str) -> Result<(), String> {
    compare(|is_faulty| {
        let body = if is_faulty { faulty } else { right };
        let source = format!(
            "struct Out {{ float4 c [[color(0)]]; }};
            fragment Out PIXEL(float4 position [[position]],
                               texture2d<float> image [[texture(0)]],
                               sampler nearest [[sampler(0)]]) {{
                float4 x = image.sample(nearest, position.xy / 16);
                float4 y = position.xyxy, z = -y;
                return {{ {body} }};
            }}"
        );
        shade(&Source::Msl(&msl(&source)), false, [&[0; 16]; 2])
    })
}

fn texel_size() -> Result<(), String> {
    compare_texels("select(z, y, x == abs(x))", "select(z, y, x >= 0)")
}

fn chosen_texel_size() -> Result<(), String> {
    compare_texels(
        "select(z, y, x == select(x, -x, x < 0))",
        "select(z, y, x >= 0)",
    )
}

fn texel_difference() -> Result<(), String> {
    compare_texels("select(z, y, x - abs(x) == 0)", "select(z, y, x >= 0)")
}

fn power_of_zero() -> Result<(), String> {
    compare_texels("float4(pow(abs(x) * 0, -0.0f))", "float4(1)")
}

/// A vertex function that returns two coordinates, where `x` to `w` are attributes 1 to 4.
fn vertex_source(first: &str) -> String {
    let source = format!(
        "struct In {{
            float4 position [[attribute(0)]];
            float4 x [[attribute(1)]];
            float4 y [[attribute(2)]];
            float4 z [[attribute(3)]];
            float4 w [[attribute(4)]];
        }};
        struct Varyings {{
            float4 position [[position]];
            float point_size [[point_size]];
            float4 texcoord0;
            float4 texcoord1;
}};
        vertex Varyings VERTEX(In in [[stage_in]]) {{
            float4 x = in.x, y = in.y, z = in.z, w = in.w;
            return {{ in.position, 8, {first}, w.wxzw }};
        }}"
    );
    msl(&source)
}

/// The first coordinate of every vertex of a stage with the varyings of [`vertex_source`].
fn shade_vertices(vertex: &Source<'_>) -> Vec<Lanes> {
    let varyings = Varyings::of_two_coordinates();
    scene::coordinates_of(vertex, &varyings, &Inputs::points(1), 1).swap_remove(0)
}

fn attribute_size() -> Result<(), String> {
    compare(|is_faulty| {
        let holds = if is_faulty { "abs(x) > x" } else { "x < 0" };
        let source = vertex_source(&format!("select(z, y, {holds})"));
        shade_vertices(&Source::Msl(&source))
    })
}

fn max() -> Result<(), String> {
    extreme(Intrinsic::Max)
}

fn min() -> Result<(), String> {
    extreme(Intrinsic::Min)
}

/// A zero that Metal knows and the builder does not: no bit is in both masks.
fn masked(b: &mut FunctionBuilder, int: Value) -> Value {
    let [one, two] = [1, 2].map(|mask| b.i32(mask));
    let bit = b.and(int, one);
    b.and(bit, two)
}

/// `max` or `min` of an attribute and its negative, with the lanes of the row in the table.
fn extreme(intrinsic: Intrinsic) -> Result<(), String> {
    compare(|is_faulty| {
        let mut emitter = Emitter::new();
        let b = emitter.begin(Stage::Vertex);
        let [position, value] = [0, 1].map(|at| b.argument(Argument::Attribute(at)));
        let lanes = [0, 1, 2, 3].map(|lane| b.extract(value, lane));
        let [zero, size] = [0.0, 8.0].map(|number| b.f32(number));
        let [_, y, z, w] = if is_faulty {
            let depth = b.extract(position, 2);
            let depth = b.call(Intrinsic::IntFromFloat, &[depth]);
            let nothing = masked(b, depth);
            let none = b.i32(0);
            let is_nothing = b.icmp(IntCompare::Equal, nothing, none);
            lanes.map(|lane| b.select(is_nothing, lane, zero))
        } else {
            lanes
        };
        let others = [y, y, z, w];
        let results = [0, 1, 2, 3].map(|at| {
            let negative = b.fneg(others[at]);
            b.call(intrinsic, &[lanes[at], negative])
        });
        let result = b.vector(&results);
        b.output(Output::Position, position);
        b.output(
            Output::Varying(Semantic::new(DeclUsage::Texcoord, 0)),
            result,
        );
        let other = b.argument(Argument::Attribute(4));
        let other = [3, 0, 2, 3].map(|lane| b.extract(other, lane));
        let other = b.vector(&other);
        b.output(
            Output::Varying(Semantic::new(DeclUsage::Texcoord, 1)),
            other,
        );
        b.output(Output::PointSize, size);
        b.ret();
        let module = emitter.finish().expect("a vertex module");
        shade_vertices(&Source::Air(module.bytes()))
    })
}

/// A body of a pixel function over a table and a range, for ranges a loop runs through.
fn compare_tables(
    faulty: &str,
    right: &str,
    tables: &[(Vec<f32>, [i32; 4])],
) -> Result<(), String> {
    tables.iter().try_for_each(|(table, range)| {
        compare(|is_faulty| {
            let body = if is_faulty { faulty } else { right };
            let source = format!(
                "fragment float4 PIXEL(float4 position [[position]],
                                       constant float4 *table [[buffer(15)]],
                                       constant int4 &range [[buffer(11)]],
                                       texture2d<float> image [[texture(0)]],
                                       sampler smp [[sampler(0)]]) {{ {body} }}"
            );
            let range: Vec<_> = range
                .iter()
                .flat_map(|number| number.to_le_bytes())
                .collect();
            shade(&Source::Msl(&msl(&source)), false, [&bytes(table), &range])
        })
    })
}

fn switch_in_loop() -> Result<(), String> {
    let pick = "(i == 1 || i == 3 || i == 5 ? float4(1000) : table[i])";
    let faulty = format!(
        "float4 result = 0;
        int i = range.x;
        for (int n = 0; n < range.z; ++n) {{ result = float(i) + {pick}; i += range.y; }}
        return result;"
    );
    let right = format!("int i = range.x + (range.z - 1) * range.y; return float(i) + {pick};");
    let table: Vec<_> = (0..40_u8).map(f32::from).collect();
    let ranges = [[2, 2, 2, 0], [0, 1, 3, 0], [2, 1, 5, 0], [8, -1, 3, 0]];
    let tables = ranges.map(|range| (table.clone(), range));
    compare_tables(&faulty, &right, &tables)
}

/// A pixel body with `value` for the pixels in a branch that splits quads.
fn in_a_branch(value: &str) -> String {
    format!(
        "float2 place = position.xy / 16;
        float4 result = exp2(table[0].xxxx);
        if (place.x < place.y) {{
            if (place.x < 0.25) discard_fragment();
            result = {value};
        }}
        return result;"
    )
}

/// Compare the slope of what is the same in every pixel with zero.
fn compare_slope(constant: &str) -> Result<(), String> {
    let table = vec![3.0, 3.0, 3.0, 3.0, 1.0, 2.0, 3.0, 4.0];
    let slope = format!("dfdx({constant})");
    let [faulty, right] = [slope.as_str(), "float4(0)"].map(in_a_branch);
    compare_tables(&faulty, &right, &[(table, [0; 4])])
}

/// Compare a sample at what is the same in every pixel with one of the finest level.
fn compare_sample(constant: &str) -> Result<(), String> {
    let table = vec![3.0, 3.0, 3.0, 3.0, 0.3125, 0.625, 0.0, 0.0];
    let [faulty, right] = ["", ", level(0)"]
        .map(|level| in_a_branch(&format!("image.sample(smp, ({constant}).xy{level})")));
    compare_tables(&faulty, &right, &[(table, [0; 4])])
}

/// The number in the second row, as a sum with another.
const SUM: &str = "table[1] + table[0].x - 3";

fn slope_of_a_constant() -> Result<(), String> {
    compare_slope("table[1]")
}

fn slope_of_a_sum() -> Result<(), String> {
    compare_slope(SUM)
}

fn sample_at_a_constant() -> Result<(), String> {
    compare_sample("table[1]")
}

fn sample_at_a_sum() -> Result<(), String> {
    compare_sample(SUM)
}

fn table_walk() -> Result<(), String> {
    let round = "{
            int4 a = int4(table[x]), b = int4(table[z]), c = int4(table[w]);
            p = n <= a.x;
            y = n <= a.y ? b.y : 0;
            z = p ? b.z : 0;
            x = c.x;
            w = c.w;
        }";
    let state = "int x = 0, y = 0, z = 0, w = 0; bool p = false;";
    let result = "return float4((p ? 0 : position.x) + float(y));";
    let faulty = format!("{state} for (int n = 0; n < 3; ++n) {round} {result}");
    let rounds = [0, 1, 2]
        .map(|n| format!("{{ int n = {n}; {round} }}"))
        .concat();
    let right = format!("{state} {rounds} {result}");
    let tables = [
        [2, 0, 1, 2, 2, 3, 0, 1, 1, 0, 3, 1, 1, 2, 2, 2],
        [0, 1, 0, 3, 3, 3, 0, 0, 1, 1, 1, 2, 0, 2, 0, 2_u8],
    ];
    let tables = tables.map(|table| (table.map(f32::from).to_vec(), [0; 4]));
    compare_tables(&faulty, &right, &tables)
}

/// Start the block of a round, whose phi counts the rounds before it.
fn start_rounds(b: &mut FunctionBuilder, body: BlockId) -> Value {
    let before = b.current_block();
    let zero = b.i32(0);
    b.start_block(body);
    let round = b.phi(Ty::I32, 2);
    b.set_source(round, 0, zero, before);
    round
}

/// Start a loop that has a first round in any case.
fn start_loop(b: &mut FunctionBuilder) -> (BlockId, Value) {
    let body = b.block(b.current_block());
    b.br(body);
    (body, start_rounds(b, body))
}

fn unused_loop() -> Result<(), String> {
    compare(|is_faulty| {
        let mut emitter = Emitter::new();
        let b = emitter.begin(Stage::Pixel);
        let color = fixed_pixel_arguments(b);
        let place = b.argument(Argument::PointCoord);
        let image = b.argument(Argument::Texture(TextureKind::Color2d, 0));
        let sampler = b.argument(Argument::Sampler(0));
        let zero = b.f32(0.0);
        let along = b.extract(place, 0);
        let is_outside = b.fcmp(FloatCompare::Less, along, zero);
        let entry = b.current_block();
        let [outside, first] = [(); 2].map(|()| b.block(entry));
        b.br_if(is_outside, outside, first);
        b.start_block(outside);
        b.discard();
        b.br(first);
        b.start_block(first);
        let texel = b.sample(image, sampler, place, &Lod::Implicit);
        let texel = b.extract(texel, 0);
        let [again, joined] = [(); 2].map(|()| b.block(first));
        b.br_if(is_outside, again, joined);
        b.start_block(again);
        let other = b.sample(image, sampler, place, &Lod::Level(zero));
        let other = b.extract(other, 0);
        b.br(joined);
        b.start_block(joined);
        let result = b.phi(Ty::F32, 2);
        b.set_source(result, 0, texel, first);
        b.set_source(result, 1, other, again);
        let mut results = vec![result];
        if is_faulty {
            let color = b.extract(color, 0);
            let stops = b.fcmp(FloatCompare::Greater, color, zero);
            let (body, round) = start_loop(b);
            let [more, done] = [(); 2].map(|()| b.block(body));
            b.br_if(stops, done, more);
            b.start_block(more);
            let [one, two] = [1, 2].map(|number| b.i32(number));
            let next = b.add(round, one);
            b.set_source(round, 1, next, more);
            let goes_on = b.icmp(IntCompare::NotEqual, next, two);
            b.br_back(goes_on, body, done);
            b.start_block(done);
            let count = b.phi(Ty::I32, 2);
            b.set_source(count, 0, round, body);
            b.set_source(count, 1, next, more);
            let nothing = masked(b, count);
            let nothing = b.call(Intrinsic::FloatFromInt, &[nothing]);
            results[0] = b.fadd(result, nothing);
        }
        return_values(b, &results);
        let module = emitter.finish().expect("a pixel module");
        shade(&Source::Air(module.bytes()), true, [&[0; 16]; 2])
    })
}

/// A phi of `values`, one from each of `blocks`.
fn join(b: &mut FunctionBuilder, ty: Ty, values: &[Value], blocks: &[BlockId]) -> Value {
    let sources = u32::try_from(values.len()).expect("a short list");
    let phi = b.phi(ty, sources);
    for (at, (&value, &block)) in (0..).zip(values.iter().zip(blocks)) {
        b.set_source(phi, at, value, block);
    }
    phi
}

/// Two loops of uploaded counts over constants; the second breaks where no round changes it.
fn crashing_pixel() -> Vec<u8> {
    let mut emitter = Emitter::new();
    let b = emitter.begin(Stage::Pixel);
    fixed_pixel_arguments(b);
    let buffers = [Buffer::PsFloat, Buffer::PsInt, Buffer::PsBool];
    let [rows, ints, bits] = buffers.map(|buffer| b.argument(Argument::Buffer(buffer)));
    let lanes = |b: &mut FunctionBuilder, from: Value, row: u32| {
        let row = b.i64(row);
        let row = b.element(from, &[row]);
        let row = b.load(row);
        [0, 1, 2, 3].map(|lane| b.extract(row, lane))
    };
    let count = |b: &mut FunctionBuilder, row: u32| {
        let [count, ..] = lanes(b, ints, row);
        let [least, most] = [0, 255].map(|number| b.i32(number));
        b.call(Intrinsic::ClampInt, &[count, least, most])
    };
    let zero = b.f32(0.0);
    let [none, one] = [0, 1].map(|number| b.i32(number));
    let [no, yes] = [false, true].map(|value| b.bool(value));
    let [.., third, fourth] = lanes(b, rows, 9);
    let bits = b.load(bits);
    let is_on = b.icmp(IntCompare::NotEqual, bits, none);
    let entry = b.current_block();
    let [outer, end] = [(); 2].map(|()| b.block(entry));
    b.br_if(is_on, outer, end);

    b.start_block(outer);
    let rounds = count(b, 5);
    let has_rounds = b.icmp(IntCompare::NotEqual, rounds, none);
    let [first, second] = [(); 2].map(|()| b.block(outer));
    b.br_if(has_rounds, first, second);
    let round = start_rounds(b, first);
    let next = b.add(round, one);
    b.set_source(round, 1, next, first);
    let nothing = masked(b, next);
    let nothing = b.call(Intrinsic::FloatFromInt, &[nothing]);
    let goes_on = b.icmp(IntCompare::NotEqual, rounds, next);
    b.br_back(goes_on, first, second);
    b.start_block(second);
    let either = [outer, first];
    let limit = join(b, Ty::F32, &[third, nothing], &either);
    let holds = join(b, Ty::I1, &[no, yes], &either);
    let rounds = count(b, 14);

    let (body, round) = start_loop(b);
    let carried = b.phi(Ty::F32, 2);
    b.set_source(carried, 0, fourth, second);
    let keeps = b.phi(Ty::I1, 2);
    b.set_source(keeps, 0, holds, second);
    let [inside, other, done] = [(); 3].map(|()| b.block(body));
    b.br_if(keeps, inside, other);
    b.start_block(inside);
    let stops = b.fcmp(FloatCompare::LessEqual, limit, zero);
    let more = b.block(inside);
    b.br_if(stops, done, more);
    b.start_block(more);
    let next = b.add(round, one);
    b.set_source(round, 1, next, more);
    b.set_source(carried, 1, zero, more);
    b.set_source(keeps, 1, keeps, more);
    let goes_on = b.icmp(IntCompare::NotEqual, rounds, next);
    b.br_back(goes_on, body, done);
    b.start_block(other);
    let [_, _, lane, _] = lanes(b, rows, 5);
    let is_less = b.fcmp(FloatCompare::Less, lane, zero);
    b.br(done);
    b.start_block(done);
    let exits = [inside, other, more];
    let last = join(b, Ty::F32, &[carried, carried, zero], &exits);
    let is_less = join(b, Ty::I1, &[no, is_less, no], &exits);
    let keeps = join(b, Ty::I1, &[keeps, yes, keeps], &exits);
    b.br(end);

    b.start_block(end);
    let ends = [done, entry];
    let last = join(b, Ty::F32, &[last, fourth], &ends);
    let [is_less, keeps] = [is_less, keeps].map(|holds| join(b, Ty::I1, &[holds, no], &ends));
    let [_, _, lane, _] = lanes(b, rows, 1);
    let results = [b.select(is_less, lane, zero), b.select(keeps, zero, last)];
    return_values(b, &results);
    emitter.finish().expect("a pixel module").bytes().to_vec()
}

/// Builds the pipeline without a draw: Metal's compiler does not survive the module.
fn crashing_loop() -> Result<(), String> {
    let pixel = crashing_pixel();
    let vertex = msl(COVER);
    let targets = Targets {
        attributes: 0,
        colors: 4,
    };
    let build = || metal::build(&Source::Msl(&vertex), &Source::Air(&pixel), &targets);
    catch_unwind(AssertUnwindSafe(build)).map_err(|_| "the pipeline does not build".to_owned())
}

/// Prints a line per row and the number of them; see the top of the table.
#[test]
#[ignore = "its result depends on macOS and the GPU"]
fn metal_has_its_faults() {
    let rows = rows();
    for (name, fault) in FAULTS {
        assert!(rows.iter().any(|row| row.name == name), "no row {name}");
        match fault() {
            Ok(()) => println!("VERDICT {name}: fixed"),
            Err(what) => println!("VERDICT {name}: FAULT ({what})"),
        }
    }
    println!("VERDICTS {}", FAULTS.len());
}
