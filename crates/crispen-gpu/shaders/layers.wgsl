// Layers of neural networks that study pictures. A grid of tokens lies row by row,
// and the channels of each token come in groups of four. Weights are blocks that
// take one group to another, ordered by output group, input group and place.
// Put before this file are `F`, which is f16 where the graphics card has it or f32,
// `HEAD`, the groups of channels in a head, and `SCALE`, 1 / sqrt(channels in a head).

struct Step {
    // Grid of the result, and of what goes in.
    size: vec2<u32>,
    before: vec2<u32>,
    groups_in: u32,
    groups_out: u32,
    // First block of weights, and first vector of what is added to the result.
    weights: u32,
    offsets: u32,
    src: u32,
    dst: u32,
    // Where to find what else is added, or NOTHING.
    plus: u32,
    // Linear: bend the result. Attention: queries are the largest of 2×2, or
    // which head it is. Conv: cut off what is negative, 1 before and 2 after.
    special: u32,
    heads: u32,
    // Attention: sides of the squares that queries and keys share, or how many
    // keys count. Layers with places: the step between them, and their side.
    queries: u32,
    keys: u32,
    // Attention over the whole grid: where scores are kept.
    scores: u32,
}

const NOTHING: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> S: Step;
@group(0) @binding(1) var<storage, read> W: array<mat4x4<F>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<F>>;

fn constant(i: u32) -> vec4<F> { return W[i / 4u][i % 4u]; }

// Weights of the picture around every few pixels, and what the network knows about
// places. `heads` pixels hang over the edge.
@compute @workgroup_size(8, 8)
fn patches(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    var sum = vec4<f32>(0.0);
    var w = S.weights + id.z * S.keys * S.keys;
    for (var j = 0u; j < S.keys; j++) {
        for (var i = 0u; i < S.keys; i++) {
            let p = id.xy * S.queries + vec2<u32>(i, j) - S.heads;
            // Places before the start wrap around to very large ones.
            if all(p < S.before) { sum += vec4<f32>(W[w] * V[S.src + p.y * S.before.x + p.x]); }
            w++;
        }
    }
    let i = (id.y * S.size.x + id.x) * S.groups_out + id.z;
    V[S.dst + i] = vec4<F>(sum + vec4<f32>(constant(S.offsets + id.z)) + vec4<f32>(constant(S.plus + i)));
}

// Bring each token to the same average and spread. A larger grid is filled up
// with zeros.
@compute @workgroup_size(8, 8)
fn norm(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) { return; }
    let n = S.groups_in;
    let dst = S.dst + (id.y * S.size.x + id.x) * n;
    if any(id.xy >= S.before) {
        for (var i = 0u; i < n; i++) { V[dst + i] = vec4<F>(0.0); }
        return;
    }
    let src = S.src + (id.y * S.before.x + id.x) * n;
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < n; i++) { sum += vec4<f32>(V[src + i]); }
    let mean = dot(sum, vec4<f32>(0.25)) / f32(n);
    var squares = 0.0;
    for (var i = 0u; i < n; i++) {
        let d = vec4<f32>(V[src + i]) - mean;
        squares += dot(d, d);
    }
    let rate = inverseSqrt(squares / f32(4u * n) + 1e-6);
    for (var i = 0u; i < n; i++) {
        let v = (vec4<f32>(V[src + i]) - mean) * rate;
        V[dst + i] = vec4<F>(v * vec4<f32>(constant(S.weights * 4u + i)) + vec4<f32>(constant(S.offsets + i)));
    }
}

// x times the normal distribution up to x (Abramowitz and Stegun 7.1.26).
fn bend(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let tail = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign(x) * (1.0 - tail * exp(-z * z));
    return x * 0.5 * (1.0 + erf);
}

fn finish(i: u32, group: u32, v: vec4<F>) {
    var o = vec4<f32>(v) + vec4<f32>(constant(S.offsets + group));
    if S.special != 0u { o = bend(o); }
    if S.plus != NOTHING { o += vec4<f32>(V[S.plus + i]); }
    V[S.dst + i] = vec4<F>(o);
}

// Four tokens at once, since reading weights takes the most time.
@compute @workgroup_size(8, 8)
fn linear(@builtin(global_invocation_id) id: vec3<u32>) {
    let tokens = S.size.x * S.size.y;
    let t = id.x * 4u;
    if t >= tokens || id.y >= S.groups_out { return; }
    let n = S.groups_in;
    let w = S.weights + id.y * n;
    let src = S.src + t * n;
    var a = vec4<F>(0.0);
    var b = vec4<F>(0.0);
    var c = vec4<F>(0.0);
    var d = vec4<F>(0.0);
    for (var i = 0u; i < n; i++) {
        let m = W[w + i];
        a += m * V[src + i];
        b += m * V[src + n + i];
        c += m * V[src + 2u * n + i];
        d += m * V[src + 3u * n + i];
    }
    let dst = t * S.groups_out + id.y;
    finish(dst, id.y, a);
    finish(dst + S.groups_out, id.y, b);
    finish(dst + 2u * S.groups_out, id.y, c);
    finish(dst + 3u * S.groups_out, id.y, d);
}

// The largest of 2×2.
@compute @workgroup_size(8, 8)
fn pool(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_out;
    let i = S.src + (id.y * 2u * S.before.x + id.x * 2u) * n + id.z;
    let row = S.before.x * n;
    V[S.dst + (id.y * S.size.x + id.x) * n + id.z] = max(max(V[i], V[i + n]), max(V[i + row], V[i + row + n]));
}

var<private> query: array<vec4<F>, HEAD>;
var<private> share: array<f32, 196>;
var<private> found: array<vec4<f32>, HEAD>;

// Every token looks at those in the same square. Tokens hold queries, keys and
// values, each for all heads.
@compute @workgroup_size(8, 8)
fn attend(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.heads { return; }
    let all = S.heads * HEAD;
    let head = id.z * HEAD;
    if S.special != 0u {
        let i = S.src + (id.y * 2u * S.before.x + id.x * 2u) * 3u * all + head;
        let row = S.before.x * 3u * all;
        for (var c = 0u; c < HEAD; c++) {
            let j = i + c;
            query[c] = max(max(V[j], V[j + 3u * all]), max(V[j + row], V[j + row + 3u * all]));
        }
    } else {
        let i = S.src + (id.y * S.before.x + id.x) * 3u * all + head;
        for (var c = 0u; c < HEAD; c++) { query[c] = V[i + c]; }
    }
    let corner = id.xy / S.queries * S.keys;
    let n = S.keys * S.keys;
    var most = -1e30;
    for (var k = 0u; k < n; k++) {
        let at = corner + vec2<u32>(k % S.keys, k / S.keys);
        let i = S.src + ((at.y * S.before.x + at.x) * 3u + 1u) * all + head;
        var sum = 0.0;
        for (var c = 0u; c < HEAD; c++) { sum += f32(dot(query[c], V[i + c])); }
        share[k] = sum * SCALE;
        most = max(most, share[k]);
    }
    for (var c = 0u; c < HEAD; c++) { found[c] = vec4<f32>(0.0); }
    var total = 0.0;
    for (var k = 0u; k < n; k++) {
        let s = exp(share[k] - most);
        total += s;
        let at = corner + vec2<u32>(k % S.keys, k / S.keys);
        let i = S.src + ((at.y * S.before.x + at.x) * 3u + 2u) * all + head;
        for (var c = 0u; c < HEAD; c++) { found[c] += vec4<f32>(V[i + c]) * s; }
    }
    let dst = S.dst + (id.y * S.size.x + id.x) * all + head;
    for (var c = 0u; c < HEAD; c++) { V[dst + c] = vec4<F>(found[c] / total); }
}

// The same over the whole grid, one head after the other in three steps. Scores
// lie in blocks of four queries by four keys.
@compute @workgroup_size(8, 8)
fn score(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = S.before.x * S.before.y / 4u;
    if any(id.xy >= vec2<u32>(n)) { return; }
    let all = S.heads * HEAD;
    let token = 3u * all;
    let q = S.src + id.y * 4u * token + S.special * HEAD;
    let k = S.src + id.x * 4u * token + all + S.special * HEAD;
    var sum = mat4x4<f32>();
    for (var c = 0u; c < HEAD; c++) {
        let keys = mat4x4<F>(V[k + c], V[k + token + c], V[k + 2u * token + c], V[k + 3u * token + c]);
        sum[0] += vec4<f32>(V[q + c] * keys);
        sum[1] += vec4<f32>(V[q + token + c] * keys);
        sum[2] += vec4<f32>(V[q + 2u * token + c] * keys);
        sum[3] += vec4<f32>(V[q + 3u * token + c] * keys);
    }
    let dst = S.scores + (id.y * n + id.x) * 4u;
    for (var i = 0u; i < 4u; i++) { V[dst + i] = vec4<F>(sum[i] * SCALE); }
}

fn scored(at: u32, k: u32) -> vec4<f32> {
    let left = vec4<u32>(k * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(S.keys);
    return select(vec4<f32>(-1e30), vec4<f32>(V[at + k * 4u]), left);
}

// Turn the scores of a query into shares that add up to 1.
@compute @workgroup_size(64)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = S.before.x * S.before.y / 4u;
    if id.x >= n * 4u { return; }
    let first = S.scores + (id.x / 4u) * n * 4u + id.x % 4u;
    var most = vec4<f32>(-1e30);
    for (var k = 0u; k < n; k++) { most = max(most, scored(first, k)); }
    let top = max(max(most.x, most.y), max(most.z, most.w));
    var total = 0.0;
    for (var k = 0u; k < n; k++) {
        total += dot(exp(scored(first, k) - top), vec4<f32>(1.0));
    }
    // Kept large, since half precision has few digits for small numbers.
    for (var k = 0u; k < n; k++) {
        V[first + k * 4u] = vec4<F>(exp(scored(first, k) - top) * (256.0 / total));
    }
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = S.before.x * S.before.y / 4u;
    if id.x >= n || id.y >= HEAD { return; }
    let all = S.heads * HEAD;
    let token = 3u * all;
    let v = S.src + 2u * all + S.special * HEAD + id.y;
    let s = S.scores + id.x * n * 4u;
    var sum = mat4x4<f32>();
    for (var k = 0u; k < n; k++) {
        let i = v + k * 4u * token;
        let values = mat4x4<F>(V[i], V[i + token], V[i + 2u * token], V[i + 3u * token]);
        for (var r = 0u; r < 4u; r++) { sum[r] += vec4<f32>(values * V[s + k * 4u + r]); }
    }
    let dst = S.dst + id.x * 4u * all + S.special * HEAD + id.y;
    for (var r = 0u; r < 4u; r++) { V[dst + r * all] = vec4<F>(sum[r] / 256.0); }
}

// Add a grid of half the size, and an offset.
@compute @workgroup_size(8, 8)
fn join(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_out;
    let i = S.dst + (id.y * S.size.x + id.x) * n + id.z;
    V[i] += V[S.src + (id.y / 2u * S.before.x + id.x / 2u) * n + id.z] + constant(S.offsets + id.z);
}

// 3×3 weights around every place, or every second one.
@compute @workgroup_size(8, 8)
fn conv(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_in;
    var sum = vec4<F>(0.0);
    for (var tap = 0u; tap < 9u; tap++) {
        let p = id.xy * S.queries + vec2<u32>(tap % 3u, tap / 3u) - 1u;
        if any(p >= S.before) { continue; }
        let src = S.src + (p.y * S.before.x + p.x) * n;
        var w = S.weights + id.z * n * 9u + tap;
        for (var i = 0u; i < n; i++) {
            var v = V[src + i];
            if S.special == 1u { v = max(v, vec4<F>(0.0)); }
            sum += W[w] * v;
            w += 9u;
        }
    }
    let i = (id.y * S.size.x + id.x) * S.groups_out + id.z;
    var o = vec4<f32>(sum) + vec4<f32>(constant(S.offsets + id.z));
    if S.special == 2u { o = max(o, vec4<f32>(0.0)); }
    if S.plus != NOTHING { o += vec4<f32>(V[S.plus + i]); }
    V[S.dst + i] = vec4<F>(o);
}

// Every place becomes a square of several.
@compute @workgroup_size(8, 8)
fn enlarge(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_in;
    let p = id.xy / S.keys;
    let place = id.xy % S.keys;
    let src = S.src + (p.y * S.before.x + p.x) * n;
    let w = S.weights + id.z * n * S.keys * S.keys + place.y * S.keys + place.x;
    var sum = vec4<F>(0.0);
    for (var i = 0u; i < n; i++) { sum += W[w + i * S.keys * S.keys] * V[src + i]; }
    let dst = S.dst + (id.y * S.size.x + id.x) * S.groups_out + id.z;
    V[dst] = sum + constant(S.offsets + id.z);
}

// Another size, with the corners in the same places.
@compute @workgroup_size(8, 8)
fn stretch(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_out;
    let p = vec2<f32>(id.xy) * vec2<f32>(S.before - 1u) / vec2<f32>(S.size - 1u);
    let a = min(vec2<u32>(p), S.before - 1u);
    let b = min(a + 1u, S.before - 1u);
    let t = p - vec2<f32>(a);
    let up = S.src + a.y * S.before.x * n + id.z;
    let low = S.src + b.y * S.before.x * n + id.z;
    let upper = mix(vec4<f32>(V[up + a.x * n]), vec4<f32>(V[up + b.x * n]), t.x);
    let lower = mix(vec4<f32>(V[low + a.x * n]), vec4<f32>(V[low + b.x * n]), t.x);
    V[S.dst + (id.y * S.size.x + id.x) * n + id.z] = vec4<F>(mix(upper, lower, t.y));
}
