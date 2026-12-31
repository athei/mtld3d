//! Operations and arguments D3D9 does not define, which a key can hold.

use mtld3d_types::{
    D3DTA_COMPLEMENT, D3DTA_CURRENT, D3DTA_DIFFUSE, D3DTA_SPECULAR, D3DTA_TFACTOR, D3DTOP_LERP,
    D3DTOP_SELECTARG1,
};

use super::{
    stages::{inputs, stage},
    *,
};

/// The first number past the operations, and the first past the arguments.
const UNKNOWN_OPERATION: u32 = D3DTOP_LERP + 1;
const UNKNOWN_ARGUMENT: u32 = 7;

#[test]
fn an_unknown_operation_selects_its_first_argument() {
    let arguments = [D3DTA_SPECULAR, D3DTA_TFACTOR, D3DTA_DIFFUSE];
    let named = cascade([stage(
        D3DTOP_SELECTARG1,
        arguments,
        D3DTOP_SELECTARG1,
        arguments,
    )]);
    let expected = color("selects", &named, VariantKey::default(), &inputs());
    for op in [UNKNOWN_OPERATION, 200] {
        let key = cascade([stage(op, arguments, op, arguments)]);
        let name = format!("operation {op}");
        let color = color(&name, &key, VariantKey::default(), &inputs());
        assert_close(&name, color, expected);
    }
}

#[test]
fn an_unknown_argument_reads_white() {
    for (argument, expected) in [
        (UNKNOWN_ARGUMENT, 1.0),
        (15, 1.0),
        (UNKNOWN_ARGUMENT | D3DTA_COMPLEMENT, 0.0),
    ] {
        let arguments = [argument, D3DTA_CURRENT, D3DTA_CURRENT];
        let key = cascade([stage(
            D3DTOP_SELECTARG1,
            arguments,
            D3DTOP_SELECTARG1,
            arguments,
        )]);
        let name = format!("argument {argument:#x}");
        let color = color(&name, &key, VariantKey::default(), &inputs());
        assert_close(&name, color, [expected; 4]);
    }
}
