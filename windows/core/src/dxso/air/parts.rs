//! Short runs of records that every lowering uses.

use super::{FunctionBuilder, Value};

/// The four lanes of a register.
pub type Lanes = [Value; 4];

/// The first three lanes of a mask.
pub const XYZ: u8 = 0b0111;

/// The lanes `mask` names.
pub fn lanes(mask: u8) -> impl Iterator<Item = u8> {
    (0..4).filter(move |lane| mask & (1 << lane) != 0)
}

/// Four zeros.
pub fn zero_vector(builder: &mut FunctionBuilder) -> Value {
    let zero = builder.f32(0.0);
    builder.vector(&[zero; 4])
}

/// Row `index` of a buffer of rows.
pub fn load_row(builder: &mut FunctionBuilder, buffer: Value, index: u16) -> Value {
    let index = builder.i64(index.into());
    let address = builder.element(buffer, &[index]);
    builder.load(address)
}

/// The value of a struct's member.
pub fn member(builder: &mut FunctionBuilder, pointer: Value, member: i32) -> Value {
    let first = builder.i64(0);
    let member = builder.i32(member);
    let address = builder.element(pointer, &[first, member]);
    builder.load(address)
}

/// Row `row` of a struct's member that is an array of rows.
pub fn member_row(builder: &mut FunctionBuilder, pointer: Value, member: i32, row: u32) -> Value {
    let indices = [builder.i64(0), builder.i32(member), builder.i64(row)];
    let address = builder.element(pointer, &indices);
    builder.load(address)
}

/// End the fragment where `condition` holds.
pub fn discard_where(builder: &mut FunctionBuilder, condition: Value) {
    let entry = builder.current_block();
    let [kill, end] = [builder.block(entry), builder.block(entry)];
    builder.br_if(condition, kill, end);
    builder.start_block(kill);
    builder.discard();
    builder.br(end);
    builder.start_block(end);
}
