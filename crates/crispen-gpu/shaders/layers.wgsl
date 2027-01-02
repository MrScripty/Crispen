// Layers of neural networks that study pictures. A grid of tokens lies row by row,
// and the channels of each token come in groups of four. Weights are blocks that
// take one group to another, ordered by output group, input group and place.
// Put before this file are `F`, which is f16 where the graphics card has it or f32,
// `HEAD`, the groups of channels in a head, and `SCALE`, 1 / sqrt(channels in a head).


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

fn finish(i: u32, group: u32, v: vec4<F>) {
    var o = vec4<f32>(v) + vec4<f32>(constant(S.offsets + group));
    if S.special == 1u { o = bend(o); }
    if S.special == 2u { o = max(o, vec4<f32>(0.0)); }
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

// Attention: every token looks at those in the same rectangle, which may be the whole
// grid. Tokens hold queries, keys and values, each for all heads. Queries and keys are
// worked on in fours, which lie row by row in each rectangle.
struct Asking {
    // Rows and columns of the queries in a rectangle, and how many fours they are.
    side: vec2<u32>,
    fours: u32,
    // How many fours there are in all rectangles.
    all: u32,
}

fn asking() -> Asking {
    let side = vec2<u32>(S.queries, S.keys) / (1u + S.special);
    let fours = (side.x * side.y + 3u) / 4u;
    return Asking(side, fours, S.before.x / S.queries * (S.before.y / S.keys) * fours);
}

fn corner(rectangle: u32, side: vec2<u32>) -> vec2<u32> {
    let across = S.before.x / S.queries;
    return vec2<u32>(rectangle % across, rectangle / across) * side;
}

// Where four tokens of a rectangle of keys start. If there are fewer, the last repeats.
fn four_keys(rectangle: u32, four: u32) -> vec4<u32> {
    let base = corner(rectangle, vec2<u32>(S.queries, S.keys));
    let n = min(four * 4u + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(S.count - 1u));
    let at = (base.y + n / S.queries) * S.before.x + base.x + n % S.queries;
    return S.src + at * 3u * S.heads * HEAD;
}

// Group `c` of a query, or the largest of 2×2.
fn query(at: vec2<u32>, c: u32) -> vec4<F> {
    let token = 3u * S.heads * HEAD;
    if S.special == 0u { return V[S.src + (at.y * S.before.x + at.x) * token + c]; }
    let i = S.src + (at.y * S.before.x + at.x) * 2u * token + c;
    let row = S.before.x * token;
    return max(max(V[i], V[i + token]), max(V[i + row], V[i + row + token]));
}

// How well each of four queries fits four keys.
@compute @workgroup_size(8, 8)
fn score(@builtin(global_invocation_id) id: vec3<u32>) {
    let ask = asking();
    let fours = (S.count + 3u) / 4u;
    if id.x >= fours || id.y >= ask.all || id.z >= S.together { return; }
    let rectangle = id.y / ask.fours;
    let head = (S.head + id.z) * HEAD;
    let n = min(id.y % ask.fours * 4u + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(ask.side.x * ask.side.y - 1u));
    let base = corner(rectangle, ask.side);
    let x = base.x + n % ask.side.x;
    let y = base.y + n / ask.side.x;
    let k = four_keys(rectangle, id.x) + S.heads * HEAD + head;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var c = vec4<f32>(0.0);
    var d = vec4<f32>(0.0);
    for (var g = 0u; g < HEAD; g++) {
        let keys = mat4x4<F>(V[k.x + g], V[k.y + g], V[k.z + g], V[k.w + g]);
        a += vec4<f32>(query(vec2<u32>(x.x, y.x), head + g) * keys);
        b += vec4<f32>(query(vec2<u32>(x.y, y.y), head + g) * keys);
        c += vec4<f32>(query(vec2<u32>(x.z, y.z), head + g) * keys);
        d += vec4<f32>(query(vec2<u32>(x.w, y.w), head + g) * keys);
    }
    let dst = S.scores + ((id.z * ask.all + id.y) * fours + id.x) * 4u;
    V[dst] = vec4<F>(a * SCALE);
    V[dst + 1u] = vec4<F>(b * SCALE);
    V[dst + 2u] = vec4<F>(c * SCALE);
    V[dst + 3u] = vec4<F>(d * SCALE);
}

// Turns the scores of a query into shares and adds up the values, two groups of them.
// Shares are relative to a score near the largest so far. When a much larger one
// appears, what was found is scaled down.
struct Found {
    high: f32,
    total: f32,
    one: vec4<f32>,
    two: vec4<f32>,
}

fn add(f: Found, scores: vec4<f32>, one: mat4x4<f32>, two: mat4x4<f32>) -> Found {
    var o = f;
    let top = max(max(scores.x, scores.y), max(scores.z, scores.w));
    if top > o.high + 16.0 {
        let less = exp(max(o.high - top, -80.0));
        o = Found(top, o.total * less, o.one * less, o.two * less);
    }
    let share = exp(max(scores - o.high, vec4<f32>(-80.0)));
    o.total += dot(share, vec4<f32>(1.0));
    o.one += one * share;
    o.two += two * share;
    return o;
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let ask = asking();
    let fours = (S.count + 3u) / 4u;
    if id.x >= ask.all || id.y * 2u >= HEAD || id.z >= S.together { return; }
    let rectangle = id.x / ask.fours;
    let group = (S.head + id.z) * HEAD + id.y * 2u;
    let s = S.scores + (id.z * ask.all + id.x) * fours * 4u;
    let nothing = Found(-1e30, 0.0, vec4<f32>(0.0), vec4<f32>(0.0));
    var a = nothing;
    var b = nothing;
    var c = nothing;
    var d = nothing;
    for (var k = 0u; k < fours; k++) {
        let v = four_keys(rectangle, k) + 2u * S.heads * HEAD + group;
        let one = mat4x4<f32>(vec4<f32>(V[v.x]), vec4<f32>(V[v.y]), vec4<f32>(V[v.z]), vec4<f32>(V[v.w]));
        let two = mat4x4<f32>(vec4<f32>(V[v.x + 1u]), vec4<f32>(V[v.y + 1u]), vec4<f32>(V[v.z + 1u]), vec4<f32>(V[v.w + 1u]));
        // The last keys may be fewer than four.
        let none = select(vec4<f32>(0.0), vec4<f32>(-1e30), k * 4u + vec4<u32>(0u, 1u, 2u, 3u) >= vec4<u32>(S.count));
        let i = s + k * 4u;
        a = add(a, vec4<f32>(V[i]) + none, one, two);
        b = add(b, vec4<f32>(V[i + 1u]) + none, one, two);
        c = add(c, vec4<f32>(V[i + 2u]) + none, one, two);
        d = add(d, vec4<f32>(V[i + 3u]) + none, one, two);
    }
    let first = id.x % ask.fours * 4u;
    let base = corner(rectangle, ask.side);
    put(a, base, ask.side, first, group);
    put(b, base, ask.side, first + 1u, group);
    put(c, base, ask.side, first + 2u, group);
    put(d, base, ask.side, first + 3u, group);
}

fn put(f: Found, base: vec2<u32>, side: vec2<u32>, n: u32, group: u32) {
    let at = base + vec2<u32>(n % side.x, n / side.x);
    if n >= side.x * side.y || any(at >= S.size) { return; }
    let dst = S.dst + (at.y * S.size.x + at.x) * S.heads * HEAD + group;
    V[dst] = vec4<F>(f.one / f.total);
    V[dst + 1u] = vec4<F>(f.two / f.total);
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

// Add up values and numbers that never change, either of which may be missing.
@compute @workgroup_size(8, 8)
fn sum(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let i = (id.y * S.size.x + id.x) * S.groups_out + id.z;
    var o = vec4<f32>(V[S.src + i]);
    if S.plus != NOTHING { o += vec4<f32>(V[S.plus + i]); }
    if S.offsets != NOTHING { o += vec4<f32>(constant(S.offsets + i)); }
    if S.special != 0u { o = bend(o); }
    V[S.dst + i] = vec4<F>(o);
}

// Attention from one thing to another: queries lie at `src`, keys at `plus` and values at
// `scores`. `offsets` is where the number of keys is kept, or NOTHING if it is `count`.
// What a query found in some of the keys, relative to `high`:
const MOST_GROUPS: u32 = 8u;
var<private> found: array<vec4<f32>, MOST_GROUPS>;
var<private> high: f32;
var<private> total: f32;

fn key_count() -> u32 {
    if S.offsets == NOTHING { return S.count; }
    return min(S.count, u32(V[S.offsets].x));
}

// Makes room for shares of a score.
fn raise(score: f32) {
    if score <= high + 16.0 { return; }
    let less = exp(max(high - score, -80.0));
    total *= less;
    for (var c = 0u; c < S.groups_in; c++) { found[c] *= less; }
    high = score;
}

fn look(query: u32, head: u32, first: u32, end: u32) {
    let n = S.groups_in;
    let all = S.heads * n;
    let q = S.src + query * all + head * n;
    let scale = inverseSqrt(f32(4u * n));
    for (var c = 0u; c < n; c++) { found[c] = vec4<f32>(0.0); }
    high = -1e30;
    total = 0.0;
    for (var k = first; k < end; k++) {
        let place = k * all + head * n;
        var score = 0.0;
        for (var c = 0u; c < n; c++) {
            score += dot(vec4<f32>(V[q + c]), vec4<f32>(V[S.plus + place + c]));
        }
        score *= scale;
        raise(score);
        let share = exp(max(score - high, -80.0));
        total += share;
        for (var c = 0u; c < n; c++) { found[c] += share * vec4<f32>(V[S.scores + place + c]); }
    }
}

fn put_found(query: u32, head: u32) {
    let dst = S.dst + (query * S.heads + head) * S.groups_in;
    for (var c = 0u; c < S.groups_in; c++) { V[dst + c] = vec4<F>(found[c] / total); }
}

@compute @workgroup_size(8, 8)
fn few_keys(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= S.size.x * S.size.y || id.y >= S.heads { return; }
    look(id.x, id.y, 0u, key_count());
    put_found(id.x, id.y);
}

var<workgroup> parts: array<array<vec4<f32>, MOST_GROUPS>, 64>;
// The scores that they are relative to, and the sums of the shares.
var<workgroup> sums: array<vec2<f32>, 64>;

// 64 invocations share the keys of a query.
@compute @workgroup_size(64)
fn many_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let count = key_count();
    let each = (count + 63u) / 64u;
    look(id.x, id.y, min(i * each, count), min((i + 1u) * each, count));
    parts[i] = found;
    sums[i] = vec2<f32>(high, total);
    workgroupBarrier();
    if i != 0u { return; }
    for (var p = 1u; p < 64u; p++) {
        let s = sums[p];
        if s.y == 0.0 { continue; }
        raise(s.x);
        let share = exp(max(s.x - high, -80.0));
        total += s.y * share;
        for (var c = 0u; c < S.groups_in; c++) { found[c] += share * parts[p][c]; }
    }
    put_found(id.x, id.y);
}

// How well each place fits what four outlines look for. The numbers for outline i are
// token i of the i-th four at `plus`.
@compute @workgroup_size(8, 8)
fn compare(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) { return; }
    let n = S.groups_in;
    let i = id.y * S.size.x + id.x;
    var fit = vec4<f32>(0.0);
    for (var o = 0u; o < 4u; o++) {
        for (var c = 0u; c < n; c++) {
            fit[o] += dot(vec4<f32>(V[S.src + i * n + c]), vec4<f32>(V[S.plus + o * 5u * n + c]));
        }
    }
    V[S.dst + i] = vec4<F>(fit);
}

// Attention with a single wide head to very many keys, one grid of them after the other.
// The place `offsets` holds how many whole grids of keys there are, and how many single
// ones after them; NOTHING means one grid. Counts are whole fours. First comes how well
// queries fit the keys of grid `count`, in squares of eight by eight.
// Each grid is divided into parts, whose findings are kept by themselves: the means of
// what queries found, and the logarithms of their weights.
const PARTS: u32 = 4u;

fn grids(at: u32) -> vec2<u32> { return vec2<u32>(vec2<f32>(V[at].xy)); }

fn keys_here() -> u32 {
    let whole = S.size.x * S.size.y;
    if S.offsets == NOTHING { return whole; }
    let g = grids(S.offsets);
    return select(select(0u, g.y, S.count == g.x), whole, S.count < g.x);
}

// Logarithms of how many keys each of four stands for, which `list` tells if there is one
// grid after the other.
fn stands_for(key: u32) -> vec4<f32> {
    if S.offsets == NOTHING { return vec4<f32>(0.0); }
    let l = S.list + key;
    return vec4<f32>(vec4<F>(V[l].w, V[l + 1u].w, V[l + 2u].w, V[l + 3u].w));
}

fn four(at: u32) -> mat4x4<F> {
    return mat4x4<F>(V[at], V[at + HEAD], V[at + 2u * HEAD], V[at + 3u * HEAD]);
}

fn more(sum: mat4x4<f32>, m: mat4x4<F>) -> mat4x4<f32> {
    return mat4x4<f32>(sum[0] + vec4<f32>(m[0]), sum[1] + vec4<f32>(m[1]), sum[2] + vec4<f32>(m[2]), sum[3] + vec4<f32>(m[3]));
}

@compute @workgroup_size(8, 8)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    let queries = S.size.x * S.size.y;
    if id.x * 8u >= queries || id.y * 8u >= keys_here() { return; }
    let q = S.src + id.x * 8u * HEAD;
    let k = S.plus + (S.count * queries + id.y * 8u) * HEAD;
    var a = mat4x4<f32>();
    var b = mat4x4<f32>();
    var c = mat4x4<f32>();
    var d = mat4x4<f32>();
    for (var g = 0u; g < HEAD; g++) {
        let q1 = four(q + g);
        let q2 = four(q + 4u * HEAD + g);
        let k1 = transpose(four(k + g));
        let k2 = transpose(four(k + 4u * HEAD + g));
        a = more(a, k1 * q1);
        b = more(b, k2 * q1);
        c = more(c, k1 * q2);
        d = more(d, k2 * q2);
    }
    if id.y * 8u + 4u >= keys_here() {
        // Only the first four are there.
        let never = vec4<f32>(-9e5);
        b = mat4x4<f32>(never, never, never, never);
        d = b;
    }
    let dst = S.head + (id.x * (queries / 8u) + id.y) * 16u;
    let first = S.count * queries + id.y * 8u;
    let more_1 = stands_for(first);
    let more_2 = stands_for(first + 4u);
    for (var n = 0u; n < 4u; n++) {
        V[dst + n] = vec4<F>(a[n] * SCALE + more_1);
        V[dst + 4u + n] = vec4<F>(b[n] * SCALE + more_2);
        V[dst + 8u + n] = vec4<F>(c[n] * SCALE + more_1);
        V[dst + 12u + n] = vec4<F>(d[n] * SCALE + more_2);
    }
}

// What four queries found: groups of channels by columns of queries.
struct Gained {
    // The score near the largest so far that weights are relative to.
    high: vec4<f32>,
    weight: vec4<f32>,
    one: mat4x4<f32>,
    two: mat4x4<f32>,
}

fn gain(before: Gained, scores: mat4x4<f32>, one: mat4x4<f32>, two: mat4x4<f32>) -> Gained {
    var o = before;
    let t = transpose(scores);
    let top = max(max(t[0], t[1]), max(t[2], t[3]));
    let up = top > o.high + 16.0;
    if any(up) {
        let less = select(vec4<f32>(1.0), exp(max(o.high - top, vec4<f32>(-80.0))), up);
        o.high = select(o.high, top, up);
        o.weight *= less;
        o.one = mat4x4<f32>(o.one[0] * less.x, o.one[1] * less.y, o.one[2] * less.z, o.one[3] * less.w);
        o.two = mat4x4<f32>(o.two[0] * less.x, o.two[1] * less.y, o.two[2] * less.z, o.two[3] * less.w);
    }
    let low = vec4<f32>(-80.0);
    let w = mat4x4<f32>(
        exp(max(scores[0] - o.high.x, low)),
        exp(max(scores[1] - o.high.y, low)),
        exp(max(scores[2] - o.high.z, low)),
        exp(max(scores[3] - o.high.w, low)));
    o.weight += vec4<f32>(1.0) * w;
    o.one += one * w;
    o.two += two * w;
    return o;
}

fn single(m: mat4x4<F>) -> mat4x4<f32> { return more(mat4x4<f32>(), m); }

fn scores_at(at: u32) -> mat4x4<f32> {
    return mat4x4<f32>(vec4<f32>(V[at]), vec4<f32>(V[at + 1u]), vec4<f32>(V[at + 2u]), vec4<f32>(V[at + 3u]));
}

// What a query found in a part, and the logarithm of its weight there.
fn mean_at(query: u32, part: u32) -> u32 {
    return S.scores + (part * S.size.x * S.size.y + query) * HEAD;
}
fn weight_at(query: u32, part: u32) -> u32 {
    let queries = S.size.x * S.size.y;
    return S.scores + S.together * queries * HEAD + part * queries + query;
}

// Half precision holds it in two parts.
fn keep_weight(query: u32, part: u32, weight: f32) {
    V[weight_at(query, part)] = vec4<F>(vec4<f32>(floor(weight), fract(weight), 0.0, 0.0));
}

fn keep_gained(first: u32, part: u32, group: u32, g: Gained) {
    for (var n = 0u; n < 4u; n++) {
        let found = max(g.weight[n], 1e-30);
        let at = mean_at(first + n, part) + group;
        V[at] = vec4<F>(g.one[n] / found);
        V[at + 1u] = vec4<F>(g.two[n] / found);
        if group == 0u {
            keep_weight(first + n, part, select(-60000.0, g.high[n] + log(found), g.weight[n] > 0.0));
        }
    }
}

// Two groups of channels of eight queries, from one part of the grid. Here `plus` is where
// the values are.
@compute @workgroup_size(8, 8)
fn collect(@builtin(global_invocation_id) id: vec3<u32>) {
    let queries = S.size.x * S.size.y;
    if id.x * 8u >= queries || id.y >= HEAD / 2u || id.z >= PARTS { return; }
    let eights = (keys_here() + 7u) / 8u;
    let each = queries / PARTS / 8u;
    let group = id.y * 2u;
    let nothing = Gained(vec4<f32>(-1e30), vec4<f32>(0.0), mat4x4<f32>(), mat4x4<f32>());
    var a = nothing;
    var b = nothing;
    for (var k = min(id.z * each, eights); k < min((id.z + 1u) * each, eights); k++) {
        let s = S.head + (id.x * (queries / 8u) + k) * 16u;
        let v = S.plus + (S.count * queries + k * 8u) * HEAD + group;
        let one = single(four(v));
        let two = single(four(v + 1u));
        let three = single(four(v + 4u * HEAD));
        let last = single(four(v + 4u * HEAD + 1u));
        a = gain(a, scores_at(s), one, two);
        a = gain(a, scores_at(s + 4u), three, last);
        b = gain(b, scores_at(s + 8u), one, two);
        b = gain(b, scores_at(s + 12u), three, last);
    }
    let part = S.count * PARTS + id.z;
    keep_gained(id.x * 8u, part, group, a);
    keep_gained(id.x * 8u + 4u, part, group, b);
}

// Turns how well a query fits the keys of one part into shares, for `mix_keys`. Fits lie
// row by row.
const KEYS_EACH: u32 = 1024u / 64u;
var<workgroup> tops: array<f32, 64>;

@compute @workgroup_size(64)
fn share_keys(@builtin(workgroup_id) id: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let queries = S.size.x * S.size.y;
    let first = S.head + (id.x * queries + id.y * 1024u) / 4u + i * (KEYS_EACH / 4u);
    // Keys that are there, of those that are looked at here.
    let here = i32(keys_here()) - i32(id.y * 1024u + i * KEYS_EACH);
    let key = S.count * queries + id.y * 1024u + i * KEYS_EACH;
    var fits: array<vec4<f32>, KEYS_EACH / 4u>;
    var top = -1e30;
    for (var k = 0u; k < KEYS_EACH / 4u; k++) {
        let none = vec4<i32>(0, 1, 2, 3) + i32(k * 4u) >= vec4<i32>(here);
        fits[k] = vec4<f32>(V[first + k]) * SCALE + stands_for(key + k * 4u);
        let v = select(fits[k], vec4<f32>(-1e30), none);
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    tops[i] = top;
    workgroupBarrier();
    var high = -1e30;
    for (var n = 0u; n < 64u; n++) { high = max(high, tops[n]); }
    var shares: array<vec4<f32>, KEYS_EACH / 4u>;
    var sum = 0.0;
    for (var k = 0u; k < KEYS_EACH / 4u; k++) {
        let none = vec4<i32>(0, 1, 2, 3) + i32(k * 4u) >= vec4<i32>(here);
        let v = exp(max(fits[k] - high, vec4<f32>(-80.0)));
        shares[k] = select(v, vec4<f32>(0.0), none);
        sum += dot(shares[k], vec4<f32>(1.0));
    }
    workgroupBarrier();
    tops[i] = sum;
    workgroupBarrier();
    var total = 0.0;
    for (var n = 0u; n < 64u; n++) { total += tops[n]; }
    let rate = 1.0 / max(total, 1e-30);
    for (var k = 0u; k < KEYS_EACH / 4u; k++) { V[first + k] = vec4<F>(shares[k] * rate); }
    if i == 0u {
        keep_weight(id.x, S.count * PARTS + id.y, select(-60000.0, high + log(total), total > 0.0));
    }
}

// How many of the parts have keys.
fn parts_here() -> u32 {
    if S.offsets == NOTHING { return S.together; }
    let g = grids(S.offsets);
    let each = S.size.x * S.size.y / PARTS;
    return min(S.together, g.x * PARTS + (g.y + each - 1u) / each);
}

// Joins what was found in all `together` parts.
@compute @workgroup_size(8, 8)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= S.size.x * S.size.y || id.y >= HEAD { return; }
    let parts = parts_here();
    var whole = -60000.0;
    for (var p = 0u; p < parts; p++) { whole = max(whole, f32(V[weight_at(id.x, p)].x)); }
    var sum = vec4<f32>(0.0);
    var weights = 0.0;
    for (var p = 0u; p < parts; p++) {
        let w = vec2<f32>(V[weight_at(id.x, p)].xy);
        let weight = exp(max(w.x - whole, -80.0) + w.y);
        weights += weight;
        sum += weight * vec4<f32>(V[mean_at(id.x, p) + id.y]);
    }
    V[S.dst + id.x * S.groups_out + id.y] = vec4<F>(sum / weights);
}

// Turn pairs of channels by angles that depend on the place, which `weights` lists as
// cosines and sines for one grid of `keys` tokens. With a list, it tells the places, and
// tokens behind it stay.
@compute @workgroup_size(8, 8)
fn turn(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= S.size.x * S.size.y || id.y >= S.groups_out { return; }
    var at = id.x;
    if S.offsets != NOTHING {
        if id.x >= listed() { return; }
        at = place_in_list(id.x) % S.keys;
    }
    let i = S.dst + id.x * S.groups_out + id.y;
    let a = vec4<f32>(constant(S.weights * 4u + at * S.groups_out + id.y));
    let v = vec4<f32>(V[i]);
    V[i] = vec4<F>(vec4<f32>(v.xz * a.xz - v.yw * a.yw, v.yw * a.xz + v.xz * a.yw).xzyw);
}

// How many tokens `list` has, and which each of them is among all grids: it holds columns,
// rows and grids, which are small enough for half precision.
fn listed() -> u32 {
    let n = vec2<u32>(vec2<f32>(V[S.offsets].zw));
    return n.x * 1024u + n.y;
}
fn place_in_list(i: u32) -> u32 {
    let l = vec3<u32>(vec3<f32>(V[S.list + i].xyz));
    return (l.z * S.before.y + l.y) * S.before.x + l.x;
}

// Brings the tokens of `list` together at `dst`, and at `scores` with what belongs to their
// grid, which lies at `plus`, and to their place in it, which is among the weights.
@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= listed() || id.y >= S.groups_out { return; }
    let source = place_in_list(id.x);
    let to = id.x * S.groups_out + id.y;
    let v = V[S.src + source * S.groups_out + id.y];
    V[S.dst + to] = v;
    let grid = source / S.keys;
    let own = vec4<f32>(V[S.plus + grid * S.groups_out + id.y]);
    let there = vec4<f32>(constant(S.weights + source % S.keys * S.groups_out + id.y));
    V[S.scores + to] = vec4<F>(vec4<f32>(v) + own + there);
}

// Add to every token what belongs to its grid, which lies at `plus` for one grid of `keys`
// tokens after the other. `weights` lists what else is added for its place in the grid,
// or is NOTHING. Tokens behind the whole grids stay.
@compute @workgroup_size(8, 8)
fn place(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= S.size.x * S.size.y || id.y >= S.groups_out { return; }
    let grid = id.x / S.keys;
    if S.offsets != NOTHING && grid >= grids(S.offsets).x { return; }
    let i = id.x * S.groups_out + id.y;
    var v = vec4<f32>(V[S.src + i]) + vec4<f32>(V[S.plus + grid * S.groups_out + id.y]);
    if S.weights != NOTHING {
        v += vec4<f32>(constant(S.weights + id.x % S.keys * S.groups_out + id.y));
    }
    V[S.dst + i] = vec4<F>(v);
}

// An outline at the size of the picture, as it is written down: from -10 beside the object
// to 10 on it. If there is something at `plus`, the user gave it, and it has sharp edges.
@compute @workgroup_size(8, 8)
fn write_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) { return; }
    let last = vec2<f32>(S.before - 1u);
    let at = clamp((vec2<f32>(id.xy) + 0.5) * vec2<f32>(S.before) / vec2<f32>(S.size) - 0.5, vec2<f32>(0.0), last);
    let a = vec2<u32>(at);
    let b = min(a + 1u, S.before - 1u);
    let t = at - vec2<f32>(a);
    let upper = mix(outline_at(a.x, a.y), outline_at(b.x, a.y), t.x);
    let lower = mix(outline_at(a.x, b.y), outline_at(b.x, b.y), t.x);
    let v = mix(upper, lower, t.y);
    let share = select(1.0 / (1.0 + exp(-v)), select(0.0, 1.0, v > 0.0), V[S.plus].x > 0.0);
    V[S.dst + id.y * S.size.x + id.x] = vec4<F>(vec4<f32>((2.0 * share - 1.0) * 10.0, 0.0, 0.0, 0.0));
}

fn outline_at(x: u32, y: u32) -> f32 {
    let i = y * S.before.x + x;
    return f32(V[S.src + i / 4u][i % 4u]);
}

// 7×7 weights around every place, for each channel by itself.
@compute @workgroup_size(8, 8)
fn around_each(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= S.size) || id.z >= S.groups_out { return; }
    let n = S.groups_out;
    var sum = vec4<f32>(0.0);
    for (var tap = 0u; tap < 49u; tap++) {
        let p = id.xy + vec2<u32>(tap % 7u, tap / 7u) - 3u;
        if any(p >= S.size) { continue; }
        sum += vec4<f32>(constant(S.weights * 4u + id.z * 49u + tap)) * vec4<f32>(V[S.src + (p.y * S.size.x + p.x) * n + id.z]);
    }
    V[S.dst + (id.y * S.size.x + id.x) * n + id.z] = vec4<F>(sum + vec4<f32>(constant(S.offsets + id.z)));
}
