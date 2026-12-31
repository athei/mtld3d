//! Derivatives in a loop around another one.

use super::*;

/// A `break` ends the innermost loop alone, so all pixels go on in the one around it.
#[test]
fn a_break_of_an_inner_loop_does_not_split_the_outer_one() {
    let outer: [(&str, Around); 2] = [
        ("before the inner loop", |p, body| {
            body(p.bare(REP, &[int(3).read()]))
                .bare(REP, &[int(3).read()])
                .bare(BREAKC | LESS, &VARYING)
                .bare(ENDREP, &[])
                .bare(ENDREP, &[])
        }),
        ("behind the inner loop", |p, body| {
            let p = p.bare(REP, &[int(3).read()]).bare(REP, &[int(3).read()]);
            let p = p.bare(BREAKC | LESS, &VARYING).bare(ENDREP, &[]);
            body(p).bare(ENDREP, &[])
        }),
    ];
    let whole = everywhere(start(), TEXLD, v(1).read());
    for (name, around) in outer {
        let program = shader(start(), around, TEXLD, v(1).read());
        assert_eq!(gradients(&program, targets()), 0, "{name}");
        check(name, [&program, &whole], SAMPLE, false);
    }
    let inside: Around = |p, body| {
        let p = p.bare(REP, &[int(3).read()]).bare(REP, &[int(3).read()]);
        body(p.bare(BREAKC | LESS, &VARYING))
            .bare(ENDREP, &[])
            .bare(ENDREP, &[])
    };
    let program = shader(start(), inside, TEXLD, v(1).read());
    assert!(gradients(&program, targets()) > 0, "in the inner loop");
}
