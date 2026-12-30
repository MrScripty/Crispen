// The layers with the most weights for graphics cards with units that multiply matrices, see
// `tiles.wgsl`. Each group of invocations works out 64 channels of 16×4 pixels.
// Weights lie row by row for one position in the kernel after the other, with a row for
// every channel that goes in.

// 3×3 weights.
@compute @workgroup_size(ALL_TOGETHER)
fn same_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 4u);
    let column = id.z * WIDTH;
    let next = L.groups_in * 4u * L.groups_out;
    let weights = L.first_weight * 4u + column;
    // The pixel to the upper left, which may lie in the border.
    let above = L.src + place(L.size, L.groups_in, corner, 0u) - (L.size.x + 3u) * L.groups_in;
    let below = (L.size.x + 2u) * L.groups_in;
    var first = Sixteen();
    var second = Sixteen();
    var third = Sixteen();
    var fourth = Sixteen();
    for (var dx = 0u; dx < 3u; dx++) {
        for (var g = 0u; g < L.groups_in; g += 4u) {
            let at = above + dx * L.groups_in + g;
            let row_0 = coopLoadT<A16>(&V[at], L.groups_in);
            let row_1 = coopLoadT<A16>(&V[at + 1u * below], L.groups_in);
            let row_2 = coopLoadT<A16>(&V[at + 2u * below], L.groups_in);
            let row_3 = coopLoadT<A16>(&V[at + 3u * below], L.groups_in);
            let row_4 = coopLoadT<A16>(&V[at + 4u * below], L.groups_in);
            let row_5 = coopLoadT<A16>(&V[at + 5u * below], L.groups_in);
            var w = weights + dx * next + g * 4u * L.groups_out;
            let a0 = coopLoadT<B16>(&W[w], L.groups_out);
            let b0 = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            let c0 = coopLoadT<B16>(&W[w + 8u], L.groups_out);
            let d0 = coopLoadT<B16>(&W[w + 12u], L.groups_out);
            first = add(first, row_0, a0, b0, c0, d0);
            second = add(second, row_1, a0, b0, c0, d0);
            third = add(third, row_2, a0, b0, c0, d0);
            fourth = add(fourth, row_3, a0, b0, c0, d0);
            w += 3u * next;
            let a1 = coopLoadT<B16>(&W[w], L.groups_out);
            let b1 = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            let c1 = coopLoadT<B16>(&W[w + 8u], L.groups_out);
            let d1 = coopLoadT<B16>(&W[w + 12u], L.groups_out);
            first = add(first, row_1, a1, b1, c1, d1);
            second = add(second, row_2, a1, b1, c1, d1);
            third = add(third, row_3, a1, b1, c1, d1);
            fourth = add(fourth, row_4, a1, b1, c1, d1);
            w += 3u * next;
            let a2 = coopLoadT<B16>(&W[w], L.groups_out);
            let b2 = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            let c2 = coopLoadT<B16>(&W[w + 8u], L.groups_out);
            let d2 = coopLoadT<B16>(&W[w + 12u], L.groups_out);
            first = add(first, row_2, a2, b2, c2, d2);
            second = add(second, row_3, a2, b2, c2, d2);
            third = add(third, row_4, a2, b2, c2, d2);
            fourth = add(fourth, row_5, a2, b2, c2, d2);
        }
    }
    keep(first, 0u);
    keep(second, 16u);
    keep(third, 32u);
    keep(fourth, 48u);
    workgroupBarrier();
    finish(corner, column, i, WIDTH);
}

// The same for results with fewer channels: 32 of them for 16×8 pixels.
@compute @workgroup_size(ALL_TOGETHER)
fn same_in_flat_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 8u);
    let column = id.z * HALF_WIDTH;
    let next = L.groups_in * 4u * L.groups_out;
    let weights = L.first_weight * 4u + column;
    let above = L.src + place(L.size, L.groups_in, corner, 0u) - (L.size.x + 3u) * L.groups_in;
    let below = (L.size.x + 2u) * L.groups_in;
    var sum_0 = Two();
    var sum_1 = Two();
    var sum_2 = Two();
    var sum_3 = Two();
    var sum_4 = Two();
    var sum_5 = Two();
    var sum_6 = Two();
    var sum_7 = Two();
    for (var dx = 0u; dx < 3u; dx++) {
        for (var g = 0u; g < L.groups_in; g += 4u) {
            let at = above + dx * L.groups_in + g;
            let row_0 = coopLoadT<A16>(&V[at], L.groups_in);
            let row_1 = coopLoadT<A16>(&V[at + 1u * below], L.groups_in);
            let row_2 = coopLoadT<A16>(&V[at + 2u * below], L.groups_in);
            let row_3 = coopLoadT<A16>(&V[at + 3u * below], L.groups_in);
            let row_4 = coopLoadT<A16>(&V[at + 4u * below], L.groups_in);
            let row_5 = coopLoadT<A16>(&V[at + 5u * below], L.groups_in);
            let row_6 = coopLoadT<A16>(&V[at + 6u * below], L.groups_in);
            let row_7 = coopLoadT<A16>(&V[at + 7u * below], L.groups_in);
            let row_8 = coopLoadT<A16>(&V[at + 8u * below], L.groups_in);
            let row_9 = coopLoadT<A16>(&V[at + 9u * below], L.groups_in);
            let w = weights + dx * next + g * 4u * L.groups_out;
            let a0 = coopLoadT<B16>(&W[w], L.groups_out);
            let b0 = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            sum_0 = add_two(sum_0, row_0, a0, b0);
            sum_1 = add_two(sum_1, row_1, a0, b0);
            sum_2 = add_two(sum_2, row_2, a0, b0);
            sum_3 = add_two(sum_3, row_3, a0, b0);
            sum_4 = add_two(sum_4, row_4, a0, b0);
            sum_5 = add_two(sum_5, row_5, a0, b0);
            sum_6 = add_two(sum_6, row_6, a0, b0);
            sum_7 = add_two(sum_7, row_7, a0, b0);
            let a1 = coopLoadT<B16>(&W[w + 3u * next], L.groups_out);
            let b1 = coopLoadT<B16>(&W[w + 3u * next + 4u], L.groups_out);
            sum_0 = add_two(sum_0, row_1, a1, b1);
            sum_1 = add_two(sum_1, row_2, a1, b1);
            sum_2 = add_two(sum_2, row_3, a1, b1);
            sum_3 = add_two(sum_3, row_4, a1, b1);
            sum_4 = add_two(sum_4, row_5, a1, b1);
            sum_5 = add_two(sum_5, row_6, a1, b1);
            sum_6 = add_two(sum_6, row_7, a1, b1);
            sum_7 = add_two(sum_7, row_8, a1, b1);
            let a2 = coopLoadT<B16>(&W[w + 6u * next], L.groups_out);
            let b2 = coopLoadT<B16>(&W[w + 6u * next + 4u], L.groups_out);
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
    finish(corner, column, i, HALF_WIDTH);
}

const HALF_WIDTH: u32 = WIDTH / 2u;

struct Two {
    a: Sum,
    b: Sum,
}

fn add_two(s: Two, rows: A16, a: B16, b: B16) -> Two {
    return Two(coopMultiplyAdd(rows, a, s.a), coopMultiplyAdd(rows, b, s.b));
}

fn keep_two(s: Two, row: u32) {
    let at = row * HALF_WIDTH;
    coopStoreT(s.a, &done[at], HALF_WIDTH);
    coopStoreT(s.b, &done[at + 4u], HALF_WIDTH);
}

// 2×2 weights, to half the size.
@compute @workgroup_size(ALL_TOGETHER)
fn shrink_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 4u);
    let column = id.z * WIDTH;
    let weights = L.first_weight * 4u + column;
    let whole = L.size * 2u;
    let below = (whole.x + 2u) * L.groups_in;
    // From one result to the next.
    let next = L.groups_in * 2u;
    var first = Sixteen();
    var second = Sixteen();
    var third = Sixteen();
    var fourth = Sixteen();
    for (var tap = 0u; tap < 4u; tap++) {
        let start = L.src + place(whole, L.groups_in, corner * 2u + vec2<u32>(tap % 2u, tap / 2u), 0u);
        for (var g = 0u; g < L.groups_in; g += 4u) {
            let at = start + g;
            let row_0 = coopLoadT<A16>(&V[at], next);
            let row_1 = coopLoadT<A16>(&V[at + 2u * below], next);
            let row_2 = coopLoadT<A16>(&V[at + 4u * below], next);
            let row_3 = coopLoadT<A16>(&V[at + 6u * below], next);
            let w = weights + (tap * L.groups_in + g) * 4u * L.groups_out;
            let a = coopLoadT<B16>(&W[w], L.groups_out);
            let b = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            let c = coopLoadT<B16>(&W[w + 8u], L.groups_out);
            let d = coopLoadT<B16>(&W[w + 12u], L.groups_out);
            first = add(first, row_0, a, b, c, d);
            second = add(second, row_1, a, b, c, d);
            third = add(third, row_2, a, b, c, d);
            fourth = add(fourth, row_3, a, b, c, d);
        }
    }
    keep(first, 0u);
    keep(second, 16u);
    keep(third, 32u);
    keep(fourth, 48u);
    workgroupBarrier();
    finish(corner, column, i, WIDTH);
}

// 3×3 weights, to half the size.
@compute @workgroup_size(ALL_TOGETHER)
fn shrink_wide_in_tiles(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let corner = id.xy * vec2<u32>(16u, 4u);
    let column = id.z * WIDTH;
    let weights = L.first_weight * 4u + column;
    let whole = L.size * 2u;
    let below = (whole.x + 2u) * L.groups_in;
    // From one result to the next.
    let next = L.groups_in * 2u;
    var first = Sixteen();
    var second = Sixteen();
    var third = Sixteen();
    var fourth = Sixteen();
    // The pixels to the left and above may lie in the border.
    for (var tap = 0u; tap < 9u; tap++) {
        let start = L.src + place(whole, L.groups_in, corner * 2u + vec2<u32>(tap % 3u, tap / 3u) - 1u, 0u);
        for (var g = 0u; g < L.groups_in; g += 4u) {
            let at = start + g;
            let row_0 = coopLoadT<A16>(&V[at], next);
            let row_1 = coopLoadT<A16>(&V[at + 2u * below], next);
            let row_2 = coopLoadT<A16>(&V[at + 4u * below], next);
            let row_3 = coopLoadT<A16>(&V[at + 6u * below], next);
            let w = weights + (tap * L.groups_in + g) * 4u * L.groups_out;
            let a = coopLoadT<B16>(&W[w], L.groups_out);
            let b = coopLoadT<B16>(&W[w + 4u], L.groups_out);
            let c = coopLoadT<B16>(&W[w + 8u], L.groups_out);
            let d = coopLoadT<B16>(&W[w + 12u], L.groups_out);
            first = add(first, row_0, a, b, c, d);
            second = add(second, row_1, a, b, c, d);
            third = add(third, row_2, a, b, c, d);
            fourth = add(fourth, row_3, a, b, c, d);
        }
    }
    keep(first, 0u);
    keep(second, 16u);
    keep(third, 32u);
    keep(fourth, 48u);
    workgroupBarrier();
    finish(corner, column, i, WIDTH);
}

// Stores what is `done`. Pixels may hang over the right or lower edge.
fn finish(corner: vec2<u32>, column: u32, i: u32, width: u32) {
    for (var n = i; n < ROWS * WIDTH; n += ALL_TOGETHER) {
        let row = n / width;
        let pixel = corner + vec2<u32>(row % 16u, row / 16u);
        if any(pixel >= L.size) { continue; }
        let at = place(L.size, L.groups_out, pixel, column + n % width);
        var o = done[n];
        if L.offsets != NOTHING { o += vec4<f32>(W[L.offsets * 4u + column + n % width]); }
        if L.plus != NOTHING { o += vec4<f32>(V[L.plus + at]); }
        if L.cut != 0u { o = max(o, vec4<f32>(0.0)); }
        V[L.dst + at] = vec4<f16>(o);
    }
}
