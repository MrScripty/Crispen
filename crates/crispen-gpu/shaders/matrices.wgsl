// Layers of neural networks for graphics cards with units that multiply matrices, see
// `tiles.wgsl`. They do the same as those in `layers.wgsl`.

// `S.groups_in` and `S.groups_out`. Matrices are read and written far faster when the
// compiler knows how far their rows are apart, so there is a pipeline for every size.
override FROM: u32 = 4u;
override TO: u32 = 4u;

// Weights lie row by row, with a row for every channel that goes in.
@compute @workgroup_size(ALL_TOGETHER)
fn wide_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let tokens = S.size.x * S.size.y;
    let from_groups = FROM;
    let to_groups = TO;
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
// Queries, which are as many as the keys of a grid, and groups in a row of fits.
const QUERIES: u32 = 64u * 64u;
const FITS: u32 = QUERIES / 4u;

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

// What follows takes as many rows at a time again, adds up in half precision, which is what
// is kept anyway, and lets the units write it down. All of that is faster here, where
// most of the time goes into reading.
alias Short = coop_mat16x16<f16, C>;

const MANY_ROWS: u32 = 2u * ROWS;

struct ShortSixteen {
    a: Short,
    b: Short,
    c: Short,
    d: Short,
}

fn add_short(s: ShortSixteen, rows: A16, a: B16, b: B16, c: B16, d: B16) -> ShortSixteen {
    return ShortSixteen(
        coopMultiplyAdd(rows, a, s.a),
        coopMultiplyAdd(rows, b, s.b),
        coopMultiplyAdd(rows, c, s.c),
        coopMultiplyAdd(rows, d, s.d));
}

// `places` are those of the four matrices, and `next` is from one row to the next.
fn write(s: ShortSixteen, places: vec4<u32>, next: u32) {
    // The shader compiler wants places by themselves.
    let a = places.x;
    let b = places.y;
    let c = places.z;
    let d = places.w;
    coopStoreT(s.a, &V[a], next);
    coopStoreT(s.b, &V[b], next);
    coopStoreT(s.c, &V[c], next);
    coopStoreT(s.d, &V[d], next);
}

// How well queries fit keys, before `SCALE`. The fits of a query are a row.
@compute @workgroup_size(ALL_TOGETHER)
fn fit_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    // Where there are no keys, nobody looks at the fits.
    let end = select(0u, HEAD, id.y * ROWS < keys_for_all(i));
    let next = FROM;
    let queries_at = S.src + id.x * MANY_ROWS * next;
    let keys_at = S.plus + (S.count * QUERIES + id.y * ROWS) * next;
    var s0 = ShortSixteen();
    var s1 = ShortSixteen();
    var s2 = ShortSixteen();
    var s3 = ShortSixteen();
    var s4 = ShortSixteen();
    var s5 = ShortSixteen();
    var s6 = ShortSixteen();
    var s7 = ShortSixteen();
    for (var g = 0u; g < end; g += 4u) {
        let q0 = coopLoadT<A16>(&V[queries_at + g], next);
        let q1 = coopLoadT<A16>(&V[queries_at + g + 16u * next], next);
        let q2 = coopLoadT<A16>(&V[queries_at + g + 32u * next], next);
        let q3 = coopLoadT<A16>(&V[queries_at + g + 48u * next], next);
        let q4 = coopLoadT<A16>(&V[queries_at + g + 64u * next], next);
        let q5 = coopLoadT<A16>(&V[queries_at + g + 80u * next], next);
        let q6 = coopLoadT<A16>(&V[queries_at + g + 96u * next], next);
        let q7 = coopLoadT<A16>(&V[queries_at + g + 112u * next], next);
        let a = coopLoad<B16>(&V[keys_at + g], next);
        let b = coopLoad<B16>(&V[keys_at + g + 16u * next], next);
        let c = coopLoad<B16>(&V[keys_at + g + 32u * next], next);
        let d = coopLoad<B16>(&V[keys_at + g + 48u * next], next);
        s0 = add_short(s0, q0, a, b, c, d);
        s1 = add_short(s1, q1, a, b, c, d);
        s2 = add_short(s2, q2, a, b, c, d);
        s3 = add_short(s3, q3, a, b, c, d);
        s4 = add_short(s4, q4, a, b, c, d);
        s5 = add_short(s5, q5, a, b, c, d);
        s6 = add_short(s6, q6, a, b, c, d);
        s7 = add_short(s7, q7, a, b, c, d);
    }
    let row = FITS;
    let to = S.head + id.x * MANY_ROWS * row + id.y * WIDTH + vec4<u32>(0u, 4u, 8u, 12u);
    write(s0, to, row);
    write(s1, to + 16u * row, row);
    write(s2, to + 32u * row, row);
    write(s3, to + 48u * row, row);
    write(s4, to + 64u * row, row);
    write(s5, to + 80u * row, row);
    write(s6, to + 96u * row, row);
    write(s7, to + 112u * row, row);
}

// Means of the values of the keys in one part, by the shares that `share_keys` made of the
// fits. Here `plus` is where the values are.
@compute @workgroup_size(ALL_TOGETHER)
fn mix_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let first = id.z * PART;
    let end = min(keys_for_all(i), first + PART);
    let next = FROM;
    let row = FITS;
    // Behind the last channels, the last ones are taken again.
    let columns = min(id.y * WIDTH + vec4<u32>(0u, 4u, 8u, 12u), vec4<u32>(HEAD - 4u));
    let shares_at = S.head + id.x * MANY_ROWS * row;
    let values_at = S.plus + S.count * QUERIES * next + columns;
    var s0 = ShortSixteen();
    var s1 = ShortSixteen();
    var s2 = ShortSixteen();
    var s3 = ShortSixteen();
    var s4 = ShortSixteen();
    var s5 = ShortSixteen();
    var s6 = ShortSixteen();
    var s7 = ShortSixteen();
    for (var k = first; k < end; k += 16u) {
        let q0 = coopLoadT<A16>(&V[shares_at + k / 4u], row);
        let q1 = coopLoadT<A16>(&V[shares_at + k / 4u + 16u * row], row);
        let q2 = coopLoadT<A16>(&V[shares_at + k / 4u + 32u * row], row);
        let q3 = coopLoadT<A16>(&V[shares_at + k / 4u + 48u * row], row);
        let q4 = coopLoadT<A16>(&V[shares_at + k / 4u + 64u * row], row);
        let q5 = coopLoadT<A16>(&V[shares_at + k / 4u + 80u * row], row);
        let q6 = coopLoadT<A16>(&V[shares_at + k / 4u + 96u * row], row);
        let q7 = coopLoadT<A16>(&V[shares_at + k / 4u + 112u * row], row);
        let a = coopLoadT<B16>(&V[values_at.x + k * next], next);
        let b = coopLoadT<B16>(&V[values_at.y + k * next], next);
        let c = coopLoadT<B16>(&V[values_at.z + k * next], next);
        let d = coopLoadT<B16>(&V[values_at.w + k * next], next);
        s0 = add_short(s0, q0, a, b, c, d);
        s1 = add_short(s1, q1, a, b, c, d);
        s2 = add_short(s2, q2, a, b, c, d);
        s3 = add_short(s3, q3, a, b, c, d);
        s4 = add_short(s4, q4, a, b, c, d);
        s5 = add_short(s5, q5, a, b, c, d);
        s6 = add_short(s6, q6, a, b, c, d);
        s7 = add_short(s7, q7, a, b, c, d);
    }
    let part = S.count * (QUERIES / PART) + id.z;
    let to = S.scores + (part * QUERIES + id.x * MANY_ROWS) * HEAD + columns;
    write(s0, to, HEAD);
    write(s1, to + 16u * HEAD, HEAD);
    write(s2, to + 32u * HEAD, HEAD);
    write(s3, to + 48u * HEAD, HEAD);
    write(s4, to + 64u * HEAD, HEAD);
    write(s5, to + 80u * HEAD, HEAD);
    write(s6, to + 96u * HEAD, HEAD);
    write(s7, to + 112u * HEAD, HEAD);
}

var<workgroup> short: array<vec4<f16>, ROWS * WIDTH>;

fn keep_short(s: ShortSixteen, row: u32) {
    let at = row * WIDTH;
    coopStoreT(s.a, &short[at], WIDTH);
    coopStoreT(s.b, &short[at + 4u], WIDTH);
    coopStoreT(s.c, &short[at + 8u], WIDTH);
    coopStoreT(s.d, &short[at + 12u], WIDTH);
}

// The same as `wide_linear`, faster and a little less exact.
@compute @workgroup_size(ALL_TOGETHER)
fn short_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let tokens = S.size.x * S.size.y;
    let from_groups = FROM;
    let to_groups = TO;
    let row = id.x * ROWS;
    let column = id.y * WIDTH;
    // Behind the last channels, the last ones are taken again. Behind the last tokens is
    // something else, which is not used.
    let last = to_groups - 4u;
    let rows_at = S.src + row * from_groups;
    let weights = S.weights * 4u;
    var first_rows = ShortSixteen();
    var second_rows = ShortSixteen();
    var third_rows = ShortSixteen();
    var fourth_rows = ShortSixteen();
    for (var g = 0u; g < from_groups; g += 4u) {
        let first_in = coopLoadT<A16>(&V[rows_at + g], from_groups);
        let second_in = coopLoadT<A16>(&V[rows_at + g + 16u * from_groups], from_groups);
        let third_in = coopLoadT<A16>(&V[rows_at + g + 32u * from_groups], from_groups);
        let fourth_in = coopLoadT<A16>(&V[rows_at + g + 48u * from_groups], from_groups);
        let a = coopLoadT<B16>(&W[weights + column + g * 4u * to_groups], to_groups);
        let b = coopLoadT<B16>(&W[weights + min(column + 4u, last) + g * 4u * to_groups], to_groups);
        let c = coopLoadT<B16>(&W[weights + min(column + 8u, last) + g * 4u * to_groups], to_groups);
        let d = coopLoadT<B16>(&W[weights + min(column + 12u, last) + g * 4u * to_groups], to_groups);
        first_rows = add_short(first_rows, first_in, a, b, c, d);
        second_rows = add_short(second_rows, second_in, a, b, c, d);
        third_rows = add_short(third_rows, third_in, a, b, c, d);
        fourth_rows = add_short(fourth_rows, fourth_in, a, b, c, d);
    }
    keep_short(first_rows, 0u);
    keep_short(second_rows, 16u);
    keep_short(third_rows, 32u);
    keep_short(fourth_rows, 48u);
    workgroupBarrier();
    for (var n = i; n < ROWS * WIDTH; n += ALL_TOGETHER) {
        let token = row + n / WIDTH;
        let group = column + n % WIDTH;
        if token >= tokens || group >= to_groups { continue; }
        let at = token * to_groups + group;
        var o = vec4<f32>(short[n]) + vec4<f32>(W[S.offsets + group]);
        if S.special == 1u { o = bend(o); }
        if S.special == 2u { o = max(o, vec4<f32>(0.0)); }
        if S.plus != NOTHING { o += vec4<f32>(V[S.plus + at]); }
        V[S.dst + at] = vec4<f16>(o);
    }
}
