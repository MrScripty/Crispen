// The layers with the most weights for graphics cards with units that multiply matrices, see
// `tiles.wgsl`. Each group of invocations works out 64 channels of 16×8 pixels.
// Weights lie row by row for one position in the kernel after the other, with a row for
// every channel that goes in.
// Adding up in half precision changes results by about 0.0001, and takes a fifth less time.

alias Half = coop_mat16x16<f16, C>;

const PIXELS: u32 = 128u;
var<workgroup> results: array<vec4<f16>, PIXELS * WIDTH>;

// Sixty-four channels of sixteen pixels.
struct Row {
    a: Half,
    b: Half,
    c: Half,
    d: Half,
}

fn add_row(s: Row, rows: A16, a: B16, b: B16, c: B16, d: B16) -> Row {
    return Row(
        coopMultiplyAdd(rows, a, s.a),
        coopMultiplyAdd(rows, b, s.b),
        coopMultiplyAdd(rows, c, s.c),
        coopMultiplyAdd(rows, d, s.d));
}

fn keep_row(s: Row, row: u32) {
    let at = row * WIDTH;
    coopStoreT(s.a, &results[at], WIDTH);
    coopStoreT(s.b, &results[at + 4u], WIDTH);
    coopStoreT(s.c, &results[at + 8u], WIDTH);
    coopStoreT(s.d, &results[at + 12u], WIDTH);
}

// 3×3 weights.
@compute @workgroup_size(ALL_TOGETHER)
fn same_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 8u);
    let column = id.z * WIDTH;
    let next = GROUPS_IN * 4u * GROUPS_OUT;
    let weights = L.first_weight * 4u + column;
    // The pixel to the upper left, which may lie in the border.
    let above = L.src + place(L.size, GROUPS_IN, corner, 0u) - (L.size.x + 3u) * GROUPS_IN;
    let below = (L.size.x + 2u) * GROUPS_IN;
    var sum_0 = Row();
    var sum_1 = Row();
    var sum_2 = Row();
    var sum_3 = Row();
    var sum_4 = Row();
    var sum_5 = Row();
    var sum_6 = Row();
    var sum_7 = Row();
    for (var dx = 0u; dx < 3u; dx++) {
        for (var g = 0u; g < GROUPS_IN; g += 4u) {
            let at = above + dx * GROUPS_IN + g;
            let row_0 = coopLoadT<A16>(&V[at], GROUPS_IN);
            let row_1 = coopLoadT<A16>(&V[at + 1u * below], GROUPS_IN);
            let row_2 = coopLoadT<A16>(&V[at + 2u * below], GROUPS_IN);
            let row_3 = coopLoadT<A16>(&V[at + 3u * below], GROUPS_IN);
            let row_4 = coopLoadT<A16>(&V[at + 4u * below], GROUPS_IN);
            let row_5 = coopLoadT<A16>(&V[at + 5u * below], GROUPS_IN);
            let row_6 = coopLoadT<A16>(&V[at + 6u * below], GROUPS_IN);
            let row_7 = coopLoadT<A16>(&V[at + 7u * below], GROUPS_IN);
            let row_8 = coopLoadT<A16>(&V[at + 8u * below], GROUPS_IN);
            let row_9 = coopLoadT<A16>(&V[at + 9u * below], GROUPS_IN);
            let w = weights + dx * next + g * 4u * GROUPS_OUT;
            let a0 = coopLoadT<B16>(&W[w], GROUPS_OUT);
            let b0 = coopLoadT<B16>(&W[w + 4u], GROUPS_OUT);
            let c0 = coopLoadT<B16>(&W[w + 8u], GROUPS_OUT);
            let d0 = coopLoadT<B16>(&W[w + 12u], GROUPS_OUT);
            sum_0 = add_row(sum_0, row_0, a0, b0, c0, d0);
            sum_1 = add_row(sum_1, row_1, a0, b0, c0, d0);
            sum_2 = add_row(sum_2, row_2, a0, b0, c0, d0);
            sum_3 = add_row(sum_3, row_3, a0, b0, c0, d0);
            sum_4 = add_row(sum_4, row_4, a0, b0, c0, d0);
            sum_5 = add_row(sum_5, row_5, a0, b0, c0, d0);
            sum_6 = add_row(sum_6, row_6, a0, b0, c0, d0);
            sum_7 = add_row(sum_7, row_7, a0, b0, c0, d0);
            let a1 = coopLoadT<B16>(&W[w + 3u * next], GROUPS_OUT);
            let b1 = coopLoadT<B16>(&W[w + 3u * next + 4u], GROUPS_OUT);
            let c1 = coopLoadT<B16>(&W[w + 3u * next + 8u], GROUPS_OUT);
            let d1 = coopLoadT<B16>(&W[w + 3u * next + 12u], GROUPS_OUT);
            sum_0 = add_row(sum_0, row_1, a1, b1, c1, d1);
            sum_1 = add_row(sum_1, row_2, a1, b1, c1, d1);
            sum_2 = add_row(sum_2, row_3, a1, b1, c1, d1);
            sum_3 = add_row(sum_3, row_4, a1, b1, c1, d1);
            sum_4 = add_row(sum_4, row_5, a1, b1, c1, d1);
            sum_5 = add_row(sum_5, row_6, a1, b1, c1, d1);
            sum_6 = add_row(sum_6, row_7, a1, b1, c1, d1);
            sum_7 = add_row(sum_7, row_8, a1, b1, c1, d1);
            let a2 = coopLoadT<B16>(&W[w + 6u * next], GROUPS_OUT);
            let b2 = coopLoadT<B16>(&W[w + 6u * next + 4u], GROUPS_OUT);
            let c2 = coopLoadT<B16>(&W[w + 6u * next + 8u], GROUPS_OUT);
            let d2 = coopLoadT<B16>(&W[w + 6u * next + 12u], GROUPS_OUT);
            sum_0 = add_row(sum_0, row_2, a2, b2, c2, d2);
            sum_1 = add_row(sum_1, row_3, a2, b2, c2, d2);
            sum_2 = add_row(sum_2, row_4, a2, b2, c2, d2);
            sum_3 = add_row(sum_3, row_5, a2, b2, c2, d2);
            sum_4 = add_row(sum_4, row_6, a2, b2, c2, d2);
            sum_5 = add_row(sum_5, row_7, a2, b2, c2, d2);
            sum_6 = add_row(sum_6, row_8, a2, b2, c2, d2);
            sum_7 = add_row(sum_7, row_9, a2, b2, c2, d2);
        }
    }
    keep_row(sum_0, 0u);
    keep_row(sum_1, 16u);
    keep_row(sum_2, 32u);
    keep_row(sum_3, 48u);
    keep_row(sum_4, 64u);
    keep_row(sum_5, 80u);
    keep_row(sum_6, 96u);
    keep_row(sum_7, 112u);
    workgroupBarrier();
    finish(corner, 1u, column, i, WIDTH);
}

// The same for results with 32 channels.
@compute @workgroup_size(ALL_TOGETHER)
fn same_in_flat_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 8u);
    let column = id.z * HALF_WIDTH;
    let next = GROUPS_IN * 4u * GROUPS_OUT;
    let weights = L.first_weight * 4u + column;
    // The pixel to the upper left, which may lie in the border.
    let above = L.src + place(L.size, GROUPS_IN, corner, 0u) - (L.size.x + 3u) * GROUPS_IN;
    let below = (L.size.x + 2u) * GROUPS_IN;
    var sum_0 = Two();
    var sum_1 = Two();
    var sum_2 = Two();
    var sum_3 = Two();
    var sum_4 = Two();
    var sum_5 = Two();
    var sum_6 = Two();
    var sum_7 = Two();
    for (var dx = 0u; dx < 3u; dx++) {
        for (var g = 0u; g < GROUPS_IN; g += 4u) {
            let at = above + dx * GROUPS_IN + g;
            let row_0 = coopLoadT<A16>(&V[at], GROUPS_IN);
            let row_1 = coopLoadT<A16>(&V[at + 1u * below], GROUPS_IN);
            let row_2 = coopLoadT<A16>(&V[at + 2u * below], GROUPS_IN);
            let row_3 = coopLoadT<A16>(&V[at + 3u * below], GROUPS_IN);
            let row_4 = coopLoadT<A16>(&V[at + 4u * below], GROUPS_IN);
            let row_5 = coopLoadT<A16>(&V[at + 5u * below], GROUPS_IN);
            let row_6 = coopLoadT<A16>(&V[at + 6u * below], GROUPS_IN);
            let row_7 = coopLoadT<A16>(&V[at + 7u * below], GROUPS_IN);
            let row_8 = coopLoadT<A16>(&V[at + 8u * below], GROUPS_IN);
            let row_9 = coopLoadT<A16>(&V[at + 9u * below], GROUPS_IN);
            let w = weights + dx * next + g * 4u * GROUPS_OUT;
            let a0 = coopLoadT<B16>(&W[w], GROUPS_OUT);
            let b0 = coopLoadT<B16>(&W[w + 4u], GROUPS_OUT);
            sum_0 = add_two(sum_0, row_0, a0, b0);
            sum_1 = add_two(sum_1, row_1, a0, b0);
            sum_2 = add_two(sum_2, row_2, a0, b0);
            sum_3 = add_two(sum_3, row_3, a0, b0);
            sum_4 = add_two(sum_4, row_4, a0, b0);
            sum_5 = add_two(sum_5, row_5, a0, b0);
            sum_6 = add_two(sum_6, row_6, a0, b0);
            sum_7 = add_two(sum_7, row_7, a0, b0);
            let a1 = coopLoadT<B16>(&W[w + 3u * next], GROUPS_OUT);
            let b1 = coopLoadT<B16>(&W[w + 3u * next + 4u], GROUPS_OUT);
            sum_0 = add_two(sum_0, row_1, a1, b1);
            sum_1 = add_two(sum_1, row_2, a1, b1);
            sum_2 = add_two(sum_2, row_3, a1, b1);
            sum_3 = add_two(sum_3, row_4, a1, b1);
            sum_4 = add_two(sum_4, row_5, a1, b1);
            sum_5 = add_two(sum_5, row_6, a1, b1);
            sum_6 = add_two(sum_6, row_7, a1, b1);
            sum_7 = add_two(sum_7, row_8, a1, b1);
            let a2 = coopLoadT<B16>(&W[w + 6u * next], GROUPS_OUT);
            let b2 = coopLoadT<B16>(&W[w + 6u * next + 4u], GROUPS_OUT);
            sum_0 = add_two(sum_0, row_2, a2, b2);
            sum_1 = add_two(sum_1, row_3, a2, b2);
            sum_2 = add_two(sum_2, row_4, a2, b2);
            sum_3 = add_two(sum_3, row_5, a2, b2);
            sum_4 = add_two(sum_4, row_6, a2, b2);
            sum_5 = add_two(sum_5, row_7, a2, b2);
            sum_6 = add_two(sum_6, row_8, a2, b2);
            sum_7 = add_two(sum_7, row_9, a2, b2);
        }
    }
    keep_two(sum_0, 0u);
    keep_two(sum_1, 16u);
    keep_two(sum_2, 32u);
    keep_two(sum_3, 48u);
    keep_two(sum_4, 64u);
    keep_two(sum_5, 80u);
    keep_two(sum_6, 96u);
    keep_two(sum_7, 112u);
    workgroupBarrier();
    finish(corner, 1u, column, i, HALF_WIDTH);
}

const HALF_WIDTH: u32 = WIDTH / 2u;

struct Two {
    a: Half,
    b: Half,
}

fn add_two(s: Two, rows: A16, a: B16, b: B16) -> Two {
    return Two(coopMultiplyAdd(rows, a, s.a), coopMultiplyAdd(rows, b, s.b));
}

fn keep_two(s: Two, row: u32) {
    let at = row * HALF_WIDTH;
    coopStoreT(s.a, &results[at], HALF_WIDTH);
    coopStoreT(s.b, &results[at + 4u], HALF_WIDTH);
}

// 2×2 weights, to half the size.
@compute @workgroup_size(ALL_TOGETHER)
fn shrink_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 8u);
    let column = id.z * WIDTH;
    let weights = L.first_weight * 4u + column;
    let whole = L.size * 2u;
    let below = (whole.x + 2u) * GROUPS_IN * 2u;
    var sum_0 = Row();
    var sum_1 = Row();
    var sum_2 = Row();
    var sum_3 = Row();
    var sum_4 = Row();
    var sum_5 = Row();
    var sum_6 = Row();
    var sum_7 = Row();
    for (var tap = 0u; tap < 4u; tap++) {
        let start = L.src + place(whole, GROUPS_IN, corner * 2u + vec2<u32>(tap % 2u, tap / 2u), 0u);
        for (var g = 0u; g < GROUPS_IN; g += 4u) {
            let at = start + g;
            let row_0 = coopLoadT<A16>(&V[at], GROUPS_IN * 2u);
            let row_1 = coopLoadT<A16>(&V[at + 1u * below], GROUPS_IN * 2u);
            let row_2 = coopLoadT<A16>(&V[at + 2u * below], GROUPS_IN * 2u);
            let row_3 = coopLoadT<A16>(&V[at + 3u * below], GROUPS_IN * 2u);
            let row_4 = coopLoadT<A16>(&V[at + 4u * below], GROUPS_IN * 2u);
            let row_5 = coopLoadT<A16>(&V[at + 5u * below], GROUPS_IN * 2u);
            let row_6 = coopLoadT<A16>(&V[at + 6u * below], GROUPS_IN * 2u);
            let row_7 = coopLoadT<A16>(&V[at + 7u * below], GROUPS_IN * 2u);
            let w = weights + (tap * GROUPS_IN + g) * 4u * GROUPS_OUT;
            let a = coopLoadT<B16>(&W[w], GROUPS_OUT);
            let b = coopLoadT<B16>(&W[w + 4u], GROUPS_OUT);
            let c = coopLoadT<B16>(&W[w + 8u], GROUPS_OUT);
            let d = coopLoadT<B16>(&W[w + 12u], GROUPS_OUT);
            sum_0 = add_row(sum_0, row_0, a, b, c, d);
            sum_1 = add_row(sum_1, row_1, a, b, c, d);
            sum_2 = add_row(sum_2, row_2, a, b, c, d);
            sum_3 = add_row(sum_3, row_3, a, b, c, d);
            sum_4 = add_row(sum_4, row_4, a, b, c, d);
            sum_5 = add_row(sum_5, row_5, a, b, c, d);
            sum_6 = add_row(sum_6, row_6, a, b, c, d);
            sum_7 = add_row(sum_7, row_7, a, b, c, d);
        }
    }
    keep_row(sum_0, 0u);
    keep_row(sum_1, 16u);
    keep_row(sum_2, 32u);
    keep_row(sum_3, 48u);
    keep_row(sum_4, 64u);
    keep_row(sum_5, 80u);
    keep_row(sum_6, 96u);
    keep_row(sum_7, 112u);
    workgroupBarrier();
    finish(corner, 1u, column, i, WIDTH);
}

// 2×2 weights, to twice the size. Four groups go over the same pixels, and each works out
// one of the four that come from each.
@compute @workgroup_size(ALL_TOGETHER)
fn enlarge_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 8u);
    let tap = id.z % 4u;
    let column = id.z / 4u * WIDTH;
    let weights = L.first_weight * 4u + column + tap * GROUPS_IN * 4u * GROUPS_OUT;
    let half = L.size / 2u;
    let below = (half.x + 2u) * GROUPS_IN;
    let start = L.src + place(half, GROUPS_IN, corner, 0u);
    var sum_0 = Row();
    var sum_1 = Row();
    var sum_2 = Row();
    var sum_3 = Row();
    var sum_4 = Row();
    var sum_5 = Row();
    var sum_6 = Row();
    var sum_7 = Row();
    for (var g = 0u; g < GROUPS_IN; g += 4u) {
        let at = start + g;
        let row_0 = coopLoadT<A16>(&V[at], GROUPS_IN);
        let row_1 = coopLoadT<A16>(&V[at + 1u * below], GROUPS_IN);
        let row_2 = coopLoadT<A16>(&V[at + 2u * below], GROUPS_IN);
        let row_3 = coopLoadT<A16>(&V[at + 3u * below], GROUPS_IN);
        let row_4 = coopLoadT<A16>(&V[at + 4u * below], GROUPS_IN);
        let row_5 = coopLoadT<A16>(&V[at + 5u * below], GROUPS_IN);
        let row_6 = coopLoadT<A16>(&V[at + 6u * below], GROUPS_IN);
        let row_7 = coopLoadT<A16>(&V[at + 7u * below], GROUPS_IN);
        let w = weights + g * 4u * GROUPS_OUT;
        let a = coopLoadT<B16>(&W[w], GROUPS_OUT);
        let b = coopLoadT<B16>(&W[w + 4u], GROUPS_OUT);
        let c = coopLoadT<B16>(&W[w + 8u], GROUPS_OUT);
        let d = coopLoadT<B16>(&W[w + 12u], GROUPS_OUT);
        sum_0 = add_row(sum_0, row_0, a, b, c, d);
        sum_1 = add_row(sum_1, row_1, a, b, c, d);
        sum_2 = add_row(sum_2, row_2, a, b, c, d);
        sum_3 = add_row(sum_3, row_3, a, b, c, d);
        sum_4 = add_row(sum_4, row_4, a, b, c, d);
        sum_5 = add_row(sum_5, row_5, a, b, c, d);
        sum_6 = add_row(sum_6, row_6, a, b, c, d);
        sum_7 = add_row(sum_7, row_7, a, b, c, d);
    }
    keep_row(sum_0, 0u);
    keep_row(sum_1, 16u);
    keep_row(sum_2, 32u);
    keep_row(sum_3, 48u);
    keep_row(sum_4, 64u);
    keep_row(sum_5, 80u);
    keep_row(sum_6, 96u);
    keep_row(sum_7, 112u);
    workgroupBarrier();
    finish(corner * 2u + vec2<u32>(tap % 2u, tap / 2u), 2u, column, i, WIDTH);
}

// Stores the results for pixels that are so far apart. They may hang over the right or
// lower edge.
fn finish(corner: vec2<u32>, apart: u32, column: u32, i: u32, width: u32) {
    for (var n = i; n < PIXELS * width; n += ALL_TOGETHER) {
        let row = n / width;
        let pixel = corner + vec2<u32>(row % 16u, row / 16u) * apart;
        if any(pixel >= L.size) { continue; }
        let at = place(L.size, GROUPS_OUT, pixel, column + n % width);
        var o = vec4<f32>(results[n]);
        if L.offsets != NOTHING { o += vec4<f32>(W[L.offsets * 4u + column + n % width]); }
        if L.plus != NOTHING { o += vec4<f32>(V[L.plus + at]); }
        if L.cut != 0u { o = max(o, vec4<f32>(0.0)); }
        V[L.dst + at] = vec4<f16>(o);
    }
}
