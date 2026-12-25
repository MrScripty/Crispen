// The layers of DRUNet: convolutions without offsets, followed by an optional
// addition and cut at zero. Channels come in groups of four, and a picture's
// groups lie one after the other. Weights are blocks that take one group to
// another, ordered by output group, input group and position in the kernel.
// `F` is put before this file: f16 where the graphics card has it, or f32.

struct Layer {
    // Size of the result.
    size: vec2<u32>,
    groups_in: u32,
    first_weight: u32,
    src: u32,
    dst: u32,
    // Where to find what is added, or NOTHING.
    plus: u32,
    cut: u32,
}

const NOTHING: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> L: Layer;
@group(0) @binding(1) var<storage, read> W: array<mat4x4<F>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<F>>;

fn finish(id: vec3<u32>, v: vec4<F>) {
    let i = (id.z * L.size.y + id.y) * L.size.x + id.x;
    var o = v;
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
    let i = select(0u, L.src + (group * L.size.y + q.y) * L.size.x + q.x, inside);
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
    let width = L.size.x * 2u;
    var sum = vec4<F>(0.0);
    var w = L.first_weight + id.z * L.groups_in * 4u;
    for (var g = 0u; g < L.groups_in; g++) {
        let i = L.src + (g * L.size.y * 2u + id.y * 2u) * width + id.x * 2u;
        sum += W[w] * V[i] + W[w + 1u] * V[i + 1u];
        sum += W[w + 2u] * V[i + width] + W[w + 3u] * V[i + width + 1u];
        w += 4u;
    }
    finish(id, sum);
}

// 2×2 weights, to twice the size.
@compute @workgroup_size(8, 8)
fn enlarge(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    let half = L.size / 2u;
    let corner = (id.y & 1u) * 2u + (id.x & 1u);
    var w = L.first_weight + id.z * L.groups_in * 4u + corner;
    var sum = vec4<F>(0.0);
    for (var g = 0u; g < L.groups_in; g++) {
        sum += W[w] * V[L.src + (g * half.y + id.y / 2u) * half.x + id.x / 2u];
        w += 4u;
    }
    finish(id, sum);
}

// No weights: only what `finish` does.
@compute @workgroup_size(8, 8)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= L.size) { return; }
    finish(id, V[L.src + (id.z * L.size.y + id.y) * L.size.x + id.x]);
}
