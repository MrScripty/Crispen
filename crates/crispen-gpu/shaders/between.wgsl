// Around the network that finds the picture between two others, see `between.rs`. `F` is f16
// where the graphics card has it, or f32. `place` comes from `denoise_place.wgsl`.

struct Work {
    // What is written in this step, and the whole pictures.
    size: vec2<u32>,
    whole: vec2<u32>,
    // Where the network finds what goes in, and leaves its result.
    input: u32,
    output: u32,
    // How far the picture lies from the first one, which is 0, to the last one.
    moment: f32,
    // How many times larger this is than the movement that is known so far.
    scale: f32,
    // The values are light, and not the codes of a display or a camera.
    light: u32,
    // They end at black and white.
    limited: u32,
    // Sides of the cells that each have one movement at the start, and how many cells around
    // one help to find it.
    cell: u32,
    around: u32,
    // Shifts that are compared, to each side, and how far apart they are.
    reach: u32,
    stride: f32,
    // Where the network finds how well they fit.
    costs: u32,
    rest: u32,
}

@group(0) @binding(0) var<uniform> E: Work;
@group(0) @binding(1) var first: texture_2d<f32>;
@group(0) @binding(2) var last: texture_2d<f32>;
// Where each pixel was in the first picture and will be in the last, in pixels from here.
@group(0) @binding(3) var moved: texture_2d<f32>;
// Which of them shows it better.
@group(0) @binding(4) var choice: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> V: array<vec4<F>>;
@group(0) @binding(6) var result: texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var chosen: texture_storage_2d<r32float, write>;
// How much the pictures differ for each cell and shift, and for how much of it that is known.
@group(0) @binding(8) var<storage, read_write> fits: array<vec2<f32>>;

fn sample(t: texture_2d<f32>, at: vec2<f32>) -> vec4<f32> {
    let end = vec2<i32>(textureDimensions(t)) - 1;
    let p = clamp(at, vec2<f32>(0.5), vec2<f32>(end) + 0.5) - 0.5;
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let j = min(i + 1, end);
    let above = mix(textureLoad(t, i, 0), textureLoad(t, vec2<i32>(j.x, i.y), 0), f.x);
    let below = mix(textureLoad(t, vec2<i32>(i.x, j.y), 0), textureLoad(t, j, 0), f.x);
    return mix(above, below, f.y);
}

fn curve(t: f32) -> vec4<f32> {
    return vec4<f32>(
        ((-0.5 * t + 1.0) * t - 0.5) * t,
        (1.5 * t - 2.5) * t * t + 1.0,
        ((-1.5 * t + 2.0) * t + 0.5) * t,
        (0.5 * t - 0.5) * t * t,
    );
}

// The same through smooth curves, which keep more detail, within the values around.
fn sharp(t: texture_2d<f32>, at: vec2<f32>) -> vec4<f32> {
    let end = vec2<i32>(textureDimensions(t)) - 1;
    let p = clamp(at - 0.5, vec2<f32>(0.0), vec2<f32>(end));
    let i = vec2<i32>(floor(p));
    let x = curve(p.x - floor(p.x));
    let y = curve(p.y - floor(p.y));
    var sum = vec4<f32>(0.0);
    var low = vec4<f32>(1e30);
    var high = vec4<f32>(-1e30);
    for (var k = 0; k < 16; k++) {
        let c = textureLoad(t, clamp(i + vec2<i32>(k % 4, k / 4) - 1, vec2<i32>(0), end), 0);
        sum += c * x[k % 4] * y[k / 4];
        low = min(low, c);
        high = max(high, c);
    }
    return clamp(sum, low, high);
}

fn seen(c: vec3<f32>) -> vec3<f32> {
    if E.light == 0u { return clamp(c, vec3<f32>(0.0), vec3<f32>(1.1)); }
    return min(log2(max(c, vec3<f32>(0.0)) * 64.0 + 1.0) / 9.0, vec3<f32>(1.1));
}

// The pictures as the network sees them. Beyond the edge they go on with its color.
@compute @workgroup_size(8, 8)
fn take(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    let n = u32(E.scale);
    var sum = vec3<f32>(0.0);
    for (var y = 0u; y < n; y++) {
        for (var x = 0u; x < n; x++) {
            sum += seen(textureLoad(first, min(id.xy * n + vec2<u32>(x, y), E.whole - 1u), 0).rgb);
        }
    }
    textureStore(result, id.xy, vec4<f32>(sum / f32(n * n), 1.0));
}

@compute @workgroup_size(8, 8)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    let p = id.xy * 2u;
    let sum = textureLoad(first, p, 0) + textureLoad(first, p + vec2<u32>(1u, 0u), 0)
        + textureLoad(first, p + vec2<u32>(0u, 1u), 0) + textureLoad(first, p + vec2<u32>(1u, 1u), 0);
    textureStore(result, id.xy, sum * 0.25);
}

fn shift(n: u32) -> vec2<f32> {
    let side = 2u * E.reach + 1u;
    return (vec2<f32>(f32(n % side), f32(n / side)) - f32(E.reach)) * E.stride;
}

fn inside(p: vec2<f32>, size: vec2<f32>) -> bool {
    return all(p >= vec2<f32>(0.0)) && all(p <= size);
}

// How much the pictures differ for a cell that went this way, and for how much of it that is
// known.
fn difference(cell: vec2<u32>, way: vec4<f32>) -> vec2<f32> {
    let size = vec2<f32>(E.size * E.cell);
    var sum = vec2<f32>(0.0);
    for (var k = 0u; k < E.cell * E.cell; k++) {
        let p = vec2<f32>(cell * E.cell + vec2<u32>(k % E.cell, k / E.cell)) + 0.5;
        let back = p + way.xy;
        let ahead = p + way.zw;
        if inside(back, size) && inside(ahead, size) {
            let off = abs(sample(first, back).rgb - sample(last, ahead).rgb);
            sum += vec2<f32>(dot(off, vec3<f32>(1.0 / 3.0)), 1.0);
        }
    }
    return sum / f32(E.cell * E.cell);
}

// A shift to where nothing is known has to be better than a bad one.
fn cost(sum: vec2<f32>) -> f32 {
    return (sum.x + 0.0125) / (sum.y + 0.05);
}

// The start needs no learning: for each cell, try how well every shift fits.
@compute @workgroup_size(8, 8)
fn search(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    var known = vec4<f32>(0.0);
    if E.scale > 0.0 { known = textureLoad(moved, id.xy, 0) * E.scale; }
    let side = 2u * E.reach + 1u;
    let all = side * side;
    for (var n = 0u; n < all; n++) {
        let d = shift(n);
        let way = known + vec4<f32>(-d * E.moment, d * (1.0 - E.moment));
        fits[(id.y * E.size.x + id.x) * all + n] = difference(id.xy, way);
    }
}

// Take the shift that fits best, also for the cells around. Without a reason to go far,
// things stay.
@compute @workgroup_size(8, 8)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    let side = 2u * E.reach + 1u;
    let all = side * side;
    let around = i32(E.around);
    let wide = f32((2 * around + 1) * (2 * around + 1));
    var least = 1e9;
    var best = vec2<f32>(0.0);
    for (var n = 0u; n < all; n++) {
        var sum = vec2<f32>(0.0);
        for (var y = -around; y <= around; y++) {
            for (var x = -around; x <= around; x++) {
                let p = vec2<i32>(id.xy) + vec2<i32>(x, y);
                let c = vec2<u32>(clamp(p, vec2<i32>(0), vec2<i32>(E.size) - 1));
                sum += fits[(c.y * E.size.x + c.x) * all + n];
            }
        }
        sum /= wide;
        let d = shift(n);
        let now = cost(sum) + 1e-3 * length(d);
        if now < least {
            least = now;
            best = d;
        }
    }
    var known = vec4<f32>(0.0);
    if E.scale > 0.0 { known = textureLoad(moved, id.xy, 0); }
    let cell = f32(E.cell);
    textureStore(result, id.xy, known + vec4<f32>(-best * E.moment, best * (1.0 - E.moment)) / cell);
}

// A cell on its own may have taken a repeating pattern for the next one. Each takes the
// movement, of its own and those around, that is nearest to all the others.
@compute @workgroup_size(8, 8)
fn agree(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    var all: array<vec4<f32>, 9>;
    for (var i = 0; i < 9; i++) {
        let p = vec2<i32>(id.xy) + vec2<i32>(i % 3, i / 3) - 1;
        all[i] = textureLoad(moved, clamp(p, vec2<i32>(0), vec2<i32>(E.size) - 1), 0);
    }
    var least = 1e9;
    var best = all[4];
    for (var i = 0; i < 9; i++) {
        var sum = 0.0;
        for (var k = 0; k < 9; k++) {
            sum += distance(all[i].zw - all[i].xy, all[k].zw - all[k].xy);
        }
        if sum < least {
            least = sum;
            best = all[i];
        }
    }
    textureStore(result, id.xy, best);
}

// Of a near and a far way, the far one has to fit better. Otherwise patterns that repeat,
// such as a fence, could jump.
@compute @workgroup_size(8, 8)
fn prefer(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    var near = vec2<f32>(0.0);
    var far = vec2<f32>(0.0);
    for (var i = 0; i < 9; i++) {
        let p = vec2<i32>(id.xy) + vec2<i32>(i % 3, i / 3) - 1;
        let c = clamp(p, vec2<i32>(0), vec2<i32>(E.size) - 1);
        near += difference(vec2<u32>(c), textureLoad(moved, c, 0) * E.scale);
        far += difference(vec2<u32>(c), textureLoad(choice, c, 0) * E.scale);
    }
    var best = textureLoad(moved, id.xy, 0);
    if cost(far / 9.0) < cost(near / 9.0) * 0.9 { best = textureLoad(choice, id.xy, 0); }
    textureStore(result, id.xy, best);
}

// What the network reads: 20 numbers for each of four pixels, which lie next to each other.
@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = E.size / 2u;
    if any(id.xy >= half) { return; }
    let groups = 20u;
    var all: array<vec4<f32>, 20>;
    for (var k = 0u; k < 4u; k++) {
        let p = id.xy * 2u + vec2<u32>(k & 1u, k >> 1u);
        let a = textureLoad(first, p, 0).rgb;
        let c = textureLoad(last, p, 0).rgb;
        for (var i = 0; i < 3; i++) {
            all[i][k] = a[i];
            all[i + 3][k] = c[i];
        }
        let at = vec2<f32>(p) + 0.5;
        let v = sample(moved, at / E.scale) * E.scale;
        let b = sample(first, at + v.xy);
        let d = sample(last, at + v.zw);
        for (var i = 0; i < 3; i++) {
            all[i + 6][k] = b[i];
            all[i + 9][k] = d[i];
        }
        all[12][k] = E.moment;
        for (var i = 0; i < 4; i++) { all[i + 13][k] = v[i] / 8.0; }
        all[17][k] = sample(choice, at / E.scale).x;
    }
    for (var g = 0u; g < groups; g++) {
        V[E.input + place(half, groups, id.xy, g)] = vec4<F>(all[g]);
    }
}

// How much both pictures differ around each four by four pixels, if things there moved by
// so much more from the first to the last than is known so far.
@compute @workgroup_size(8, 8)
fn compare(@builtin(global_invocation_id) id: vec3<u32>) {
    let cells = E.size / 4u;
    if any(id.xy >= cells) { return; }
    var at: array<vec2<f32>, 4>;
    var v: array<vec4<f32>, 4>;
    for (var k = 0u; k < 4u; k++) {
        at[k] = vec2<f32>(id.xy * 4u + vec2<u32>(k & 1u, k >> 1u) * 2u) + 1.0;
        for (var i = 0u; i < 4u; i++) {
            let p = at[k] - 0.5 + vec2<f32>(f32(i & 1u), f32(i >> 1u));
            v[k] += sample(moved, p / E.scale) * E.scale * 0.25;
        }
    }
    let side = 2u * E.reach + 1u;
    let all = side * side;
    // Matrix units take sixteen numbers at once.
    let groups = (all + 15u) / 16u * 4u;
    for (var g = 0u; g < groups; g++) {
        var cost = vec4<f32>(0.0);
        for (var i = 0u; i < 4u; i++) {
            let n = g * 4u + i;
            if n >= all { break; }
            let d = shift(n);
            var sum = vec3<f32>(0.0);
            for (var k = 0u; k < 4u; k++) {
                let a = sample(first, at[k] + v[k].xy - d * E.moment);
                let c = sample(last, at[k] + v[k].zw + d * (1.0 - E.moment));
                sum += abs(a.rgb - c.rgb);
            }
            cost[i] = dot(sum, vec3<f32>(8.0 / 12.0));
        }
        V[E.costs + place(cells, groups, id.xy, g)] = vec4<F>(cost);
    }
}

// What the network wants changed.
@compute @workgroup_size(8, 8)
fn improve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    let k = (id.x & 1u) + 2u * (id.y & 1u);
    var v = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        v[i] = f32(V[E.output + place(E.size / 2u, 5u, id.xy / 2u, i)][k]);
    }
    let m = f32(V[E.output + place(E.size / 2u, 5u, id.xy / 2u, 4u)][k]);
    let at = (vec2<f32>(id.xy) + 0.5) / E.scale;
    textureStore(result, id.xy, v + sample(moved, at) * E.scale);
    textureStore(chosen, id.xy, vec4<f32>(m + sample(choice, at).x));
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.whole) { return; }
    let at = vec2<f32>(id.xy) + 0.5;
    let v = sample(moved, at / E.scale) * E.scale;
    let m = sample(choice, at / E.scale).x;
    let c = mix(sharp(last, at + v.zw), sharp(first, at + v.xy), 1.0 / (1.0 + exp(-m)));
    textureStore(result, id.xy, c);
}

@compute @workgroup_size(8, 8)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.whole) { return; }
    var a = textureLoad(first, id.xy, 0);
    var c = textureLoad(last, id.xy, 0);
    if E.limited != 0u {
        a = clamp(a, vec4<f32>(0.0), vec4<f32>(1.0));
        c = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    textureStore(result, id.xy, mix(a, c, E.moment));
}

@compute @workgroup_size(8, 8)
fn black(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.whole) { return; }
    textureStore(result, id.xy, vec4<f32>(0.0, 0.0, 0.0, 1.0));
}
