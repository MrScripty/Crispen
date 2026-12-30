// The layers of networks for noise reduction, see `denoise_layer.wgsl`. Weights are blocks that take one group to
// another, ordered by output group, input group and position in the kernel.
// `F` is put before this file: f16 where the graphics card has it, or f32.

@group(0) @binding(1) var<storage, read> W: array<mat4x4<F>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<F>>;

fn finish(id: vec3<u32>, v: vec4<F>) {
    let i = place(L.size, L.groups_out, id.xy, id.z);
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
    let i = select(0u, L.src + place(L.size, L.groups_in, q, group), inside);
    return V[i] * select(F(0.0), F(1.0), inside);
}

// 3×3 weights.
@compute @workgroup_size(8, 8)
fn same(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    var sum = vec4<F>(0.0);
    var w = L.first_weight + id.z * L.groups_in * 9u;
    for (var g = 0u; g < L.groups_in; g++) {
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
    for (var g = 0u; g < L.groups_in; g++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let v = vec4<f32>(input(vec2<i32>(id.xy) + vec2<i32>(i, j), g));
                sum += vec4<f32>(W[w][0]) * v.x + vec4<f32>(W[w][1]) * v.y;
                sum += vec4<f32>(W[w][2]) * v.z + vec4<f32>(W[w][3]) * v.w;
                w++;
            }
        }
    }
    let i = L.dst + (id.y * L.size.x + id.x) * 2u;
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
    var w = L.first_weight + id.z * L.groups_in * 4u;
    for (var g = 0u; g < L.groups_in; g++) {
        let i = L.src + place(whole, L.groups_in, at, g);
        let right = L.src + place(whole, L.groups_in, at + vec2<u32>(1u, 0u), g) - i;
        let below = L.src + place(whole, L.groups_in, at + vec2<u32>(0u, 1u), g) - i;
        sum += W[w] * V[i] + W[w + 1u] * V[i + right];
        sum += W[w + 2u] * V[i + below] + W[w + 3u] * V[i + below + right];
        w += 4u;
    }
    finish(id, sum);
}

// Layers with little to work out: for matrix units, where the channels of a pixel lie next
// to each other, one invocation makes them all, and writes each piece of memory once.
fn first_group(id: vec3<u32>) -> u32 { return select(id.z, 0u, FOR_UNITS); }
fn past_group(id: vec3<u32>) -> u32 { return select(id.z + 1u, L.groups_out, FOR_UNITS); }

// 2×2 weights, to twice the size.
@compute @workgroup_size(8, 8)
fn enlarge(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let half = L.size / 2u;
    let corner = (id.y & 1u) * 2u + (id.x & 1u);
    for (var z = first_group(id); z < past_group(id); z++) {
        var w = L.first_weight + z * L.groups_in * 4u + corner;
        var sum = vec4<F>(0.0);
        for (var g = 0u; g < L.groups_in; g++) {
            sum += W[w] * V[L.src + place(half, L.groups_in, id.xy / 2u, g)];
            w += 4u;
        }
        finish(vec3<u32>(id.xy, z), sum);
    }
}

// 3×3 weights for a part of the results, that see only the part of the input that is
// theirs.
@compute @workgroup_size(8, 8)
fn apart(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let each = L.groups_out / L.groups_in;
    let at = vec2<i32>(id.xy);
    for (var z = first_group(id); z < past_group(id);) {
        let g = z / each;
        let a = input(at + vec2<i32>(-1, -1), g);
        let b = input(at + vec2<i32>(0, -1), g);
        let c = input(at + vec2<i32>(1, -1), g);
        let d = input(at + vec2<i32>(-1, 0), g);
        let e = input(at, g);
        let f = input(at + vec2<i32>(1, 0), g);
        let h = input(at + vec2<i32>(-1, 1), g);
        let i = input(at + vec2<i32>(0, 1), g);
        let j = input(at + vec2<i32>(1, 1), g);
        for (; z < past_group(id) && z / each == g; z++) {
            let w = L.first_weight + z * 9u;
            var sum = W[w] * a + W[w + 1u] * b + W[w + 2u] * c;
            sum += W[w + 3u] * d + W[w + 4u] * e + W[w + 5u] * f;
            sum += W[w + 6u] * h + W[w + 7u] * i + W[w + 8u] * j;
            finish(vec3<u32>(id.xy, z), sum);
        }
    }
}

// 3×3 weights, to half the size.
@compute @workgroup_size(8, 8)
fn shrink_wide(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let whole = L.size * 2u;
    var sum = vec4<F>(0.0);
    var w = L.first_weight + id.z * L.groups_in * 9u;
    for (var g = 0u; g < L.groups_in; g++) {
        for (var tap = 0u; tap < 9u; tap++) {
            // Places left of or above the picture become very large numbers.
            let at = id.xy * 2u + vec2<u32>(tap % 3u, tap / 3u) - 1u;
            if all(at < whole) { sum += W[w + tap] * V[L.src + place(whole, L.groups_in, at, g)]; }
        }
        w += 9u;
    }
    finish(id, sum);
}

// No weights: each quarter of the channels belongs to one of four pixels.
@compute @workgroup_size(8, 8)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let corner = (id.y & 1u) * 2u + (id.x & 1u);
    for (var z = first_group(id); z < past_group(id); z++) {
        let g = corner * L.groups_out + z;
        finish(vec3<u32>(id.xy, z), V[L.src + place(L.size / 2u, L.groups_in, id.xy / 2u, g)]);
    }
}

// No weights: only what `finish` does.
@compute @workgroup_size(8, 8)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    for (var z = first_group(id); z < past_group(id); z++) {
        finish(vec3<u32>(id.xy, z), V[L.src + place(L.size, L.groups_out, id.xy, z)]);
    }
}
