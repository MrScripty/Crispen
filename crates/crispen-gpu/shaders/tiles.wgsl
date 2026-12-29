// What shaders for graphics cards with units that multiply matrices have in common.
// `ALL_TOGETHER` is how many invocations such a card has work together. If it has only some
// of them do so, each group of them does the same.
//
// The units take sixteen rows and columns at a time, and are much faster than memory. So
// each group of invocations works out four times as many both ways, and uses everything
// that it reads four times. Arrays of matrices are far slower than single ones, which is
// why there are none.
//
// Places and distances are in groups of four numbers. Matrices have to
// start at an even one.

@group(0) @binding(1) var<storage, read> W: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<f16>>;

alias A16 = coop_mat16x16<f16, A>;
alias B16 = coop_mat16x16<f16, B>;
alias Sum = coop_mat16x16<f32, C>;

// Rows that are worked out, and groups in each.
const ROWS: u32 = 64u;
const WIDTH: u32 = ROWS / 4u;

var<workgroup> done: array<vec4<f32>, ROWS * WIDTH>;

// Sixteen rows of what is worked out.
struct Sixteen {
    a: Sum,
    b: Sum,
    c: Sum,
    d: Sum,
}

fn add(s: Sixteen, rows: A16, a: B16, b: B16, c: B16, d: B16) -> Sixteen {
    return Sixteen(
        coopMultiplyAdd(rows, a, s.a),
        coopMultiplyAdd(rows, b, s.b),
        coopMultiplyAdd(rows, c, s.c),
        coopMultiplyAdd(rows, d, s.d));
}

fn keep(s: Sixteen, row: u32) {
    let at = row * WIDTH;
    coopStoreT(s.a, &done[at], WIDTH);
    coopStoreT(s.b, &done[at + 4u], WIDTH);
    coopStoreT(s.c, &done[at + 8u], WIDTH);
    coopStoreT(s.d, &done[at + 12u], WIDTH);
}

