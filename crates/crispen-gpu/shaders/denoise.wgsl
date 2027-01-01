// The layers of networks for noise reduction, see `denoise_layer.wgsl`. Weights are blocks that take one group to
// another, ordered by output group, input group and position in the kernel.
// `F` is put before this file: f16 where the graphics card has it, or f32.

@group(0) @binding(1) var<storage, read> W: array<mat4x4<F>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<F>>;

fn finish(id: vec3<u32>, v: vec4<F>) {
    let i = place(L.size, GROUPS_OUT, id.xy, id.z);
    var o = v;
    if L.offsets != NOTHING { o += W[L.offsets + id.z / 4u][id.z % 4u]; }
    if L.plus != NOTHING { o += V[L.plus + i]; }
    if L.cut != 0u { o = max(o, vec4<F>(0.0)); }
    V[L.dst + i] = o;
}

// Part of the input; what lies outside counts as 0. Without a branch, which would
// make the whole network take 1.2 times as long.
fn input(p: vec2<i32>, group: u32) -> vec4<F> {
    // Places left of or above the picture become very large numbers.
    let q = vec2<u32>(p);
    let inside = all(q < L.size);
    let i = select(0u, L.src + place(L.size, GROUPS_IN, q, group), inside);
    return V[i] * select(F(0.0), F(1.0), inside);
}

// 3×3 weights.
@compute @workgroup_size(8, 8)
fn same(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    var sum = vec4<F>(0.0);
    var w = L.first_weight + id.z * GROUPS_IN * 9u;
    for (var g = 0u; g < GROUPS_IN; g++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                sum += W[w] * input(vec2<i32>(id.xy) + vec2<i32>(i, j), g);
                w++;
            }
        }
    }
    finish(id, sum);
}

// `same_in_blocks`, which does the same for more results at once, is written by
// `denoise.rs`.
fn finish_inside(id: vec3<u32>, v: vec4<F>) {
    if all(id.xy < L.size) { finish(id, v); }
}

// The same for the finished picture, whose smooth areas would show the steps of
// half precision: added up in full precision, and stored as a value and the
// rest that it leaves out.
@compute @workgroup_size(8, 8)
fn last(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    var sum = vec4<f32>(0.0);
    var w = L.first_weight;
    for (var g = 0u; g < GROUPS_IN; g++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let v = vec4<f32>(input(vec2<i32>(id.xy) + vec2<i32>(i, j), g));
                sum += in_full(W[w], v);
                w++;
            }
        }
    }
    store_last(id.xy, sum);
}

fn in_full(w: mat4x4<F>, v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(w[0]) * v.x + vec4<f32>(w[1]) * v.y + vec4<f32>(w[2]) * v.z + vec4<f32>(w[3]) * v.w;
}

fn store_last(at: vec2<u32>, sum: vec4<f32>) {
    let i = L.dst + (at.y * L.size.x + at.x) * 2u;
    let value = vec4<F>(sum);
    V[i] = value;
    V[i + 1u] = vec4<F>(sum - vec4<f32>(value));
}

// 2×2 weights, to half the size.
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let whole = L.size * 2u;
    let at = id.xy * 2u;
    var sum = vec4<F>(0.0);
    var w = L.first_weight + id.z * GROUPS_IN * 4u;
    for (var g = 0u; g < GROUPS_IN; g++) {
        let i = L.src + place(whole, GROUPS_IN, at, g);
        let right = L.src + place(whole, GROUPS_IN, at + vec2<u32>(1u, 0u), g) - i;
        let below = L.src + place(whole, GROUPS_IN, at + vec2<u32>(0u, 1u), g) - i;
        sum += W[w] * V[i] + W[w + 1u] * V[i + right];
        sum += W[w + 2u] * V[i + below] + W[w + 3u] * V[i + below + right];
        w += 4u;
    }
    finish(id, sum);
}

// Layers with little to work out: for matrix units, where the channels of a pixel lie next
// to each other, one invocation makes them all, and writes each piece of memory once.
fn first_group(id: vec3<u32>) -> u32 { return select(id.z, 0u, FOR_UNITS); }
fn past_group(id: vec3<u32>) -> u32 { return select(id.z + 1u, GROUPS_OUT, FOR_UNITS); }

// 2×2 weights, to twice the size.
@compute @workgroup_size(8, 8)
fn enlarge(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let half = L.size / 2u;
    let corner = (id.y & 1u) * 2u + (id.x & 1u);
    for (var z = first_group(id); z < past_group(id); z++) {
        var w = L.first_weight + z * GROUPS_IN * 4u + corner;
        var sum = vec4<F>(0.0);
        for (var g = 0u; g < GROUPS_IN; g++) {
            sum += W[w] * V[L.src + place(half, GROUPS_IN, id.xy / 2u, g)];
            w += 4u;
        }
        finish(vec3<u32>(id.xy, z), sum);
    }
}

// 2×2 weights, to twice the size, for the finished picture: see `last`. Works out four
// pixels at once.
@compute @workgroup_size(8, 8)
fn last_enlarge(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = L.size / 2u;
    if any(id.xy >= half) { return; }
    var offset = vec4<f32>(0.0);
    if L.offsets != NOTHING { offset = vec4<f32>(W[L.offsets][0]); }
    var a = offset;
    var b = offset;
    var c = offset;
    var d = offset;
    var w = L.first_weight;
    for (var g = 0u; g < GROUPS_IN; g++) {
        let v = vec4<f32>(V[L.src + place(half, GROUPS_IN, id.xy, g)]);
        a += in_full(W[w], v);
        b += in_full(W[w + 1u], v);
        c += in_full(W[w + 2u], v);
        d += in_full(W[w + 3u], v);
        w += 4u;
    }
    let at = id.xy * 2u;
    store_last(at, a);
    store_last(at + vec2<u32>(1u, 0u), b);
    store_last(at + vec2<u32>(0u, 1u), c);
    store_last(at + vec2<u32>(1u, 1u), d);
}

// No weights: only what `finish` does.
@compute @workgroup_size(8, 8)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    for (var z = first_group(id); z < past_group(id); z++) {
        finish(vec3<u32>(id.xy, z), V[L.src + place(L.size, GROUPS_OUT, id.xy, z)]);
    }
}
