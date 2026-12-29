// Layers of neural networks for graphics cards with units that multiply matrices. They do
// the same as those in `layers.wgsl`.
// `ALL_TOGETHER` is how many invocations such a card has work together. If it has only some
// of them do so, each group of them does the same.
//
// The units take sixteen rows and columns at a time, and are much faster than memory. So
// each group of invocations works out four times as many both ways, and uses everything
// that it reads four times. Arrays of matrices are far slower than single ones, which is
// why there are none.
//
// Places and distances are in groups of four numbers, as in `layers.wgsl`. Matrices have to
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

// Weights lie row by row, with a row for every channel that goes in.
@compute @workgroup_size(ALL_TOGETHER)
fn wide_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let tokens = S.size.x * S.size.y;
    let from_groups = S.groups_in;
    let to_groups = S.groups_out;
    let row = id.x * ROWS;
    let column = id.y * WIDTH;
    // Behind the last channels, the last ones are taken again. Behind the last tokens is
    // something else, which is not used.
    let last = to_groups - 4u;
    let rows_at = S.src + row * from_groups;
    let weights = S.weights * 4u;
    var first_rows = Sixteen();
    var second_rows = Sixteen();
    var third_rows = Sixteen();
    var fourth_rows = Sixteen();
    for (var g = 0u; g < from_groups; g += 4u) {
        let first_in = coopLoadT<A16>(&V[rows_at + g], from_groups);
        let second_in = coopLoadT<A16>(&V[rows_at + g + 16u * from_groups], from_groups);
        let third_in = coopLoadT<A16>(&V[rows_at + g + 32u * from_groups], from_groups);
        let fourth_in = coopLoadT<A16>(&V[rows_at + g + 48u * from_groups], from_groups);
        let a = coopLoadT<B16>(&W[weights + column + g * 4u * to_groups], to_groups);
        let b = coopLoadT<B16>(&W[weights + min(column + 4u, last) + g * 4u * to_groups], to_groups);
        let c = coopLoadT<B16>(&W[weights + min(column + 8u, last) + g * 4u * to_groups], to_groups);
        let d = coopLoadT<B16>(&W[weights + min(column + 12u, last) + g * 4u * to_groups], to_groups);
        first_rows = add(first_rows, first_in, a, b, c, d);
        second_rows = add(second_rows, second_in, a, b, c, d);
        third_rows = add(third_rows, third_in, a, b, c, d);
        fourth_rows = add(fourth_rows, fourth_in, a, b, c, d);
    }
    keep(first_rows, 0u);
    keep(second_rows, 16u);
    keep(third_rows, 32u);
    keep(fourth_rows, 48u);
    workgroupBarrier();
    for (var n = i; n < ROWS * WIDTH; n += ALL_TOGETHER) {
        let token = row + n / WIDTH;
        let group = column + n % WIDTH;
        if token >= tokens || group >= to_groups { continue; }
        let at = token * to_groups + group;
        var o = done[n] + vec4<f32>(W[S.offsets + group]);
        if S.special == 1u { o = bend(o); }
        if S.special == 2u { o = max(o, vec4<f32>(0.0)); }
        if S.plus != NOTHING { o += vec4<f32>(V[S.plus + at]); }
        V[S.dst + at] = vec4<f16>(o);
    }
}

// Attention to very many keys, see `weigh` in `layers.wgsl`. From one token to the next it
// is `groups_in` groups.
const PART: u32 = 1024u;

fn keys_here() -> u32 {
    let whole = S.size.x * S.size.y;
    if S.offsets == NOTHING { return whole; }
    let grids = vec2<u32>(vec2<f32>(V[S.offsets].xy));
    return select(select(0u, grids.y, S.count == grids.x), whole, S.count < grids.x);
}

var<workgroup> known: vec4<u32>;

// The same for all that work together, who may then take different ways because of it.
fn keys_for_all(i: u32) -> u32 {
    if i == 0u { known = vec4<u32>(keys_here()); }
    return workgroupUniformLoad(&known).x;
}

// How well queries fit keys. The fits of a query are a row.
@compute @workgroup_size(ALL_TOGETHER)
fn fit_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let there = id.y * ROWS < keys_for_all(i);
    let end = select(0u, HEAD, there);
    let queries = S.size.x * S.size.y;
    let next = S.groups_in;
    let queries_at = S.src + id.x * ROWS * next;
    let keys_at = S.plus + (S.count * queries + id.y * ROWS) * next;
    var first_rows = Sixteen();
    var second_rows = Sixteen();
    var third_rows = Sixteen();
    var fourth_rows = Sixteen();
    for (var g = 0u; g < end; g += 4u) {
        let first_in = coopLoadT<A16>(&V[queries_at + g], next);
        let second_in = coopLoadT<A16>(&V[queries_at + g + 16u * next], next);
        let third_in = coopLoadT<A16>(&V[queries_at + g + 32u * next], next);
        let fourth_in = coopLoadT<A16>(&V[queries_at + g + 48u * next], next);
        let a = coopLoad<B16>(&V[keys_at + g], next);
        let b = coopLoad<B16>(&V[keys_at + g + 16u * next], next);
        let c = coopLoad<B16>(&V[keys_at + g + 32u * next], next);
        let d = coopLoad<B16>(&V[keys_at + g + 48u * next], next);
        first_rows = add(first_rows, first_in, a, b, c, d);
        second_rows = add(second_rows, second_in, a, b, c, d);
        third_rows = add(third_rows, third_in, a, b, c, d);
        fourth_rows = add(fourth_rows, fourth_in, a, b, c, d);
    }
    keep(first_rows, 0u);
    keep(second_rows, 16u);
    keep(third_rows, 32u);
    keep(fourth_rows, 48u);
    workgroupBarrier();
    let to = S.head + id.x * ROWS * (queries / 4u) + id.y * WIDTH;
    for (var n = i; n < ROWS * WIDTH && there; n += ALL_TOGETHER) {
        V[to + n / WIDTH * (queries / 4u) + n % WIDTH] = vec4<f16>(done[n] * SCALE);
    }
}

// Means of the values of the keys in one part, by the shares that `share_keys` made of the
// fits. Here `plus` is where the values are.
@compute @workgroup_size(ALL_TOGETHER)
fn mix_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let queries = S.size.x * S.size.y;
    let first = id.z * PART;
    let end = min(keys_for_all(i), first + PART);
    let next = S.groups_in;
    let row = queries / 4u;
    let column = id.y * WIDTH;
    let shares_at = S.head + id.x * ROWS * row;
    let values_at = S.plus + S.count * queries * next;
    var first_rows = Sixteen();
    var second_rows = Sixteen();
    var third_rows = Sixteen();
    var fourth_rows = Sixteen();
    for (var k = first; k < end; k += 16u) {
        let first_in = coopLoadT<A16>(&V[shares_at + k / 4u], row);
        let second_in = coopLoadT<A16>(&V[shares_at + k / 4u + 16u * row], row);
        let third_in = coopLoadT<A16>(&V[shares_at + k / 4u + 32u * row], row);
        let fourth_in = coopLoadT<A16>(&V[shares_at + k / 4u + 48u * row], row);
        let a = coopLoadT<B16>(&V[values_at + column + k * next], next);
        let b = coopLoadT<B16>(&V[values_at + min(column + 4u, HEAD - 4u) + k * next], next);
        let c = coopLoadT<B16>(&V[values_at + min(column + 8u, HEAD - 4u) + k * next], next);
        let d = coopLoadT<B16>(&V[values_at + min(column + 12u, HEAD - 4u) + k * next], next);
        first_rows = add(first_rows, first_in, a, b, c, d);
        second_rows = add(second_rows, second_in, a, b, c, d);
        third_rows = add(third_rows, third_in, a, b, c, d);
        fourth_rows = add(fourth_rows, fourth_in, a, b, c, d);
    }
    keep(first_rows, 0u);
    keep(second_rows, 16u);
    keep(third_rows, 32u);
    keep(fourth_rows, 48u);
    workgroupBarrier();
    let part = S.count * (queries / PART) + id.z;
    let to = S.scores + (part * queries + id.x * ROWS) * HEAD;
    for (var n = i; n < ROWS * WIDTH; n += ALL_TOGETHER) {
        let group = column + n % WIDTH;
        if group < HEAD { V[to + n / WIDTH * HEAD + group] = vec4<f16>(done[n]); }
    }
}
