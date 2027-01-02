// Entry points, one per plan::Op. Semantics match crispen-core/src/engine/cpu.rs.

struct Pass { size: vec4<u32>, u0: vec4<u32>, u1: vec4<u32>, f0: vec4<f32>, f1: vec4<f32> }

@group(0) @binding(0) var<uniform> A: Pass;
@group(0) @binding(3) var t0: texture_2d<f32>;
@group(0) @binding(4) var t1: texture_2d<f32>;
@group(0) @binding(5) var t2: texture_2d<f32>;
@group(0) @binding(6) var t3: texture_2d<f32>;
@group(0) @binding(7) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var<storage, read_write> bins: array<atomic<u32>>;
@group(0) @binding(9) var<storage, read_write> quantized: array<u32>;
@group(0) @binding(10) var<storage, read> planes: array<u32>;

fn load(t: texture_2d<f32>, p: vec2<i32>) -> vec4<f32> {
    return textureLoad(t, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(t)) - 1), 0);
}

// Outside the picture `t0` is its mirror image.
fn mirrored(p: vec2<i32>) -> vec2<i32> {
    let size = vec2<i32>(textureDimensions(t0));
    return select(min(p, 2 * size - 1 - p), -1 - p, p < vec2<i32>(0));
}

// Catmull–Rom interpolation at a position in pixels.
fn sharp(tex: texture_2d<f32>, at: vec2<f32>) -> vec4<f32> {
    let i = floor(at - 0.5);
    let t = at - 0.5 - i;
    var w: array<vec2<f32>, 4>;
    w[0] = t * (-0.5 + t * (1.0 - 0.5 * t));
    w[1] = 1.0 + t * t * (-2.5 + 1.5 * t);
    w[2] = t * (0.5 + t * (2.0 - 1.5 * t));
    w[3] = t * t * (-0.5 + 0.5 * t);
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            sum += load(tex, vec2<i32>(i) + vec2<i32>(x - 1, y - 1)) * w[x].x * w[y].y;
        }
    }
    return sum;
}

fn bilinear(t: texture_2d<f32>, at: vec2<f32>) -> vec4<f32> {
    let p = at - 0.5;
    let i = floor(p);
    let f = p - i;
    let c = vec2<i32>(i);
    return mix(
        mix(load(t, c), load(t, c + vec2<i32>(1, 0)), f.x),
        mix(load(t, c + vec2<i32>(0, 1)), load(t, c + vec2<i32>(1, 1)), f.x),
        f.y,
    );
}

fn site(id: vec3<u32>) -> vec2<f32> { return vec2<f32>(id.xy) + 0.5; }
fn height() -> f32 { return f32(A.size.y); }
fn outside(id: vec3<u32>) -> bool { return id.x >= A.size.x || id.y >= A.size.y; }
fn put(id: vec3<u32>, v: vec4<f32>) { textureStore(dst, vec2<i32>(id.xy), v); }

// Sample a possibly smaller image at this pixel's position.
fn soft(t: texture_2d<f32>, id: vec3<u32>) -> vec4<f32> {
    return bilinear(t, site(id) * vec2<f32>(textureDimensions(t)) / vec2<f32>(A.size.xy));
}

@compute @workgroup_size(8, 8)
fn chain(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let src = textureLoad(t0, p, 0);
    var c = src.rgb;
    var k = 1.0;
    if A.u0.x != 0u { c = input_transform(A.u0.x - 1u, c); }
    let count = A.u0.w;
    for (var i = 0u; i < count; i++) {
        var linked = 1.0;
        if i == 0u && A.u1.y != 0u { linked = textureLoad(t1, p, 0).a; }
        let o = run_node(pu(A.u0.z + i), c, site(id), height(), linked);
        c = o.rgb;
        k = o.a;
    }
    if count == 0u && A.u0.x == 0u { k = src.a; }
    if A.u0.y == 0u { put(id, vec4<f32>(c, k)); return; }
    let bars = vec2<f32>(P[A.u0.y - 1u + O_BARS], P[A.u0.y + O_BARS]);
    if any(min(site(id), vec2<f32>(A.size.xy) - site(id)) < bars) {
        put(id, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let e = A.u0.y - 1u + O_EDGE;
    let size = vec2<f32>(P[e + 6u], P[e + 7u]);
    if size.x > 0.0 {
        let s = vec3<f32>(site(id), 1.0);
        let at = vec2<f32>(dot(p3(e), s), dot(p3(e + 3u), s));
        if any(at < vec2<f32>(0.0)) || any(at > size) {
            put(id, vec4<f32>(0.0, 0.0, 0.0, textureLoad(t2, p, 0).a));
            return;
        }
    }
    if A.u1.x == 1u { put(id, vec4<f32>(k, k, k, 1.0)); return; }
    var o = output_transform(A.u0.y - 1u, c);
    if A.u1.x == 2u { o = mix(vec3<f32>(0.5), o, k); }
    put(id, vec4<f32>(o, textureLoad(t2, p, 0).a));
}

@compute @workgroup_size(8, 8)
fn resample(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let s = vec3<f32>(site(id), 1.0);
    let at = vec2<f32>(dot(A.f0.xyz, s), dot(vec3<f32>(A.f0.w, A.f1.xy), s));
    let size = vec2<f32>(textureDimensions(t0));
    if any(at < vec2<f32>(0.0)) || any(at > size) { put(id, vec4<f32>(0.0)); return; }
    let reach = A.f1.z;
    var sum = vec4<f32>(0.0);
    if reach > 1.0 {
        let n = min(i32(ceil(reach)), 16);
        for (var j = 0; j < n; j++) {
            for (var i = 0; i < n; i++) {
                let o = ((vec2<f32>(f32(i), f32(j)) + 0.5) / f32(n) - 0.5) * reach;
                sum += bilinear(t0, at + o);
            }
        }
        put(id, sum / f32(n * n));
        return;
    }
    put(id, sharp(t0, at));
}

// Undo a lens: every point is fetched from where the lens put it.
// `apart` is how far a color lies from the others, everywhere and towards the corners.
fn through_lens(from_center: vec2<f32>, far: f32, apart: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(t0));
    let bent = (1.0 - A.f0.x * far * A.f0.y * A.f0.y) * A.f0.y;
    let k = bent * (1.0 - apart.x - apart.y * far * bent * bent);
    let at = size * 0.5 + from_center * k;
    if any(at < vec2<f32>(0.0)) || any(at > size) { return vec4<f32>(0.0); }
    return sharp(t0, at);
}

// What fits at a pixel of a square hole, `d` from its middle: lines across it between its
// edges, most of all those with the same color at both ends.
const LINES = array<vec2<i32>, 8>(
    vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1),
    vec2<i32>(2, 1), vec2<i32>(1, 2), vec2<i32>(2, -1), vec2<i32>(1, -2),
);

// Steps in this direction until the hole ends.
fn steps_out(d: vec2<i32>, line: vec2<i32>, reach: i32) -> i32 {
    var n = 1000;
    if line.x != 0 { n = min(n, (reach - d.x * sign(line.x)) / abs(line.x) + 1); }
    if line.y != 0 { n = min(n, (reach - d.y * sign(line.y)) / abs(line.y) + 1); }
    return n;
}

fn bridge(p: vec2<i32>, d: vec2<i32>, reach: i32) -> vec4<f32> {
    let size = vec2<i32>(A.size.xy);
    var lines = LINES;
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = 0; i < 8; i++) {
        let line = lines[i];
        let near = steps_out(d, line, reach);
        let far = steps_out(d, -line, reach);
        let pa = p + line * near;
        let pb = p - line * far;
        let a_is = all(pa >= vec2<i32>(0)) && all(pa < size);
        let b_is = all(pb >= vec2<i32>(0)) && all(pb < size);
        if !a_is && !b_is { continue; }
        let va = load(t0, pa);
        let vb = load(t0, pb);
        let a = select(vb, va, a_is);
        let b = select(va, vb, b_is);
        let bright = dot(a.rgb, a.rgb) + dot(b.rgb, b.rgb);
        let differs = select(0.01 * bright, dot(a.rgb - b.rgb, a.rgb - b.rgb), a_is && b_is);
        let whole = f32(near + far);
        let d = differs + 1e-4 * bright + 1e-10;
        let w = 1.0 / (d * d * whole * length(vec2<f32>(line)));
        sum += (a + (b - a) * (f32(near) / whole)) * w;
        total += w;
    }
    if total > 0.0 { return sum / total; }
    return load(t0, p);
}

@compute @workgroup_size(8, 8)
fn repair(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let cell = A.u0.x + (id.y / 64u) * A.u0.y + id.x / 64u;
    let end = u32(P[cell + 1u]);
    for (var i = u32(P[cell]); i < end; i += 3u) {
        let d = p - vec2<i32>(vec2<f32>(P[i], P[i + 1u]));
        let reach = i32(P[i + 2u]);
        if max(abs(d.x), abs(d.y)) <= reach {
            put(id, bridge(p, d, reach));
            return;
        }
    }
    put(id, load(t0, p));
}

@compute @workgroup_size(8, 8)
fn lens(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let size = vec2<f32>(textureDimensions(t0));
    let d = site(id) - size * 0.5;
    // Distance from the center, where a corner is at 1.
    let far = 4.0 * dot(d, d) / dot(size, size);
    var o = through_lens(d, far, vec2<f32>(0.0));
    let red = vec2<f32>(A.f0.z, A.f1.y);
    let blue = vec2<f32>(A.f0.w, A.f1.z);
    if any(red != vec2<f32>(0.0)) { o.r = through_lens(d, far, red).r; }
    if any(blue != vec2<f32>(0.0)) { o.b = through_lens(d, far, blue).b; }
    if A.u0.x != 0u && A.f1.x > 0.0 {
        let t = tf(A.u0.x - 1u + I_TF);
        o = vec4<f32>(encode(t, decode(t, o.rgb) * (1.0 + A.f1.x * far)), o.a);
    }
    put(id, o);
}

@compute @workgroup_size(8, 8)
fn qualify_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let b = A.u0.x;
    put(id, vec4<f32>(qualify(b, to_node_space(b, textureLoad(t0, vec2<i32>(id.xy), 0).rgb))));
}

@compute @workgroup_size(8, 8)
fn grade_only(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let b = A.u0.x;
    var area = ALONE;
    if A.u0.y != 0u { area = soft(t1, id).xy; }
    put(id, vec4<f32>(grade(b, to_node_space(b, textureLoad(t0, vec2<i32>(id.xy), 0).rgb), area), 1.0));
}

@compute @workgroup_size(8, 8)
fn tone_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let b = A.u0.x;
    var x = soft(t0, id).rgb;
    if A.u0.y == 0u { x = before_tone(b, pu(b + N_FLAGS), to_node_space(b, x)); }
    let y = dot(LUMA, x);
    // Twice, as the passes for mattes look for it in the third.
    put(id, vec4<f32>(y, y * y, y * y, 1.0));
}

// `inside` is how far between an end of a range and black or white.
fn pop_fade(inside: f32, end: f32, softness: f32) -> f32 {
    let wide = max(end * softness, 1e-4);
    let u = clamp((inside - end) / wide + 1.0, 0.0, 1.0);
    return u * (3.0 - 2.0 * sqrt(u));
}

@compute @workgroup_size(8, 8)
fn contrast_pop(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let g = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let area = soft(t1, id).xy;
    let own = dot(LUMA, g);
    let y = area.x * own + area.y;
    let between = 0.5 * (own + y);
    var part = 1.0;
    if A.f0.y > 0.0 { part *= pop_fade(between, A.f0.y, A.f0.w); }
    if A.f0.z < 1.0 { part *= pop_fade(1.0 - between, 1.0 - A.f0.z, A.f0.w); }
    let more = A.f0.x * part * (own - y);
    put(id, vec4<f32>(g + more, 1.0));
}

@compute @workgroup_size(8, 8)
fn band_share(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let c = textureLoad(t0, p, 0).rgb;
    var equal = -1.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let d = abs(load(t0, p + vec2<i32>(i, j)).rgb - c);
            equal += clamp(1.5 - max(d.r, max(d.g, d.b)) / (0.3 * A.f0.x), 0.0, 1.0);
        }
    }
    put(id, vec4<f32>(equal / 24.0, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn band_smooth(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var taps = array<f32, 3>(0.375, 0.25, 0.0625);
    let p = vec2<i32>(id.xy);
    let first = textureLoad(t1, p, 0);
    let half = 0.5 * A.f0.x;
    let c = clamp(textureLoad(t0, p, 0).rgb, first.rgb - half, first.rgb + half);
    var sum = vec3<f32>(0.0);
    var total = vec3<f32>(0.0);
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            var v = load(t0, p + vec2<i32>(i, j) * i32(A.u0.x)).rgb;
            // Always near, whatever a small picture made of it.
            if i == 0 && j == 0 { v = c; }
            let d = (v - c) / (2.0 * A.f0.x);
            let near = max(1.0 - d * d, vec3<f32>(0.0));
            let w = taps[abs(i)] * taps[abs(j)] * near * near;
            sum += w * v;
            total += w;
        }
    }
    put(id, vec4<f32>(clamp(sum / total, first.rgb - half, first.rgb + half), first.a));
}

@compute @workgroup_size(8, 8)
fn band_mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let c = textureLoad(t0, p, 0);
    let t = clamp(textureLoad(t2, p, 0).x * 4.0 - 1.0, 0.0, 1.0);
    put(id, vec4<f32>(mix(c.rgb, textureLoad(t1, p, 0).rgb, t * t * (3.0 - 2.0 * t)), c.a));
}

// The next coarser level of a pyramid.
@compute @workgroup_size(8, 8)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var k = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    var sum = vec4<f32>(0.0);
    for (var j = 0; j < 5; j++) {
        for (var i = 0; i < 5; i++) {
            sum += k[i] * k[j] * load(t0, 2 * vec2<i32>(id.xy) + vec2<i32>(i, j) - 2);
        }
    }
    put(id, sum);
}

// See `engine/texture.rs`.
const TEXTURE_REACH = 22;
const TEXTURE_SIDE = 45;

fn texture_change(d: vec3<f32>, amount: f32, power: f32, reach: f32) -> vec3<f32> {
    let u = clamp(abs(d) / reach, vec3<f32>(1e-6), vec3<f32>(1.0));
    let p = pow(u, vec3<f32>(power)) - 1.0;
    if amount < 0.0 { return d * p; }
    let t = min(4.0 * u, vec3<f32>(1.0));
    let held = t * (t - 2.0);
    return d * p * held * held;
}

// Both differences in color change by the same share, which keeps hues.
fn texture_change_apart(d: vec3<f32>, amount: vec2<f32>, power: vec2<f32>, reach: vec2<f32>) -> vec3<f32> {
    let far = vec2<f32>(abs(d.x), max(length(d.yz), 1e-9));
    let u = clamp(far / reach, vec2<f32>(1e-6), vec2<f32>(1.0));
    let t = min(4.0 * u, vec2<f32>(1.0));
    let held = select(t * (t - 2.0), vec2<f32>(1.0), amount <= vec2<f32>(0.0));
    return d * ((pow(u, power) - 1.0) * held * held).xyy;
}

const SPREAD = vec2<f32>(1.5748, 1.8556);

@compute @workgroup_size(8, 8)
fn opponent(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let c = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let y = dot(LUMA, c);
    put(id, vec4<f32>(y, (c.rb - y) / SPREAD, 1.0));
}

fn texture_power(amount: f32) -> f32 {
    return select(-0.9 * pow(abs(amount), 0.6), -4.0 * amount, amount <= 0.0);
}

@compute @workgroup_size(8, 8)
fn texture_band(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let at = vec2<i32>(id.xy);
    let own = textureLoad(t0, at, 0).rgb;
    let amount = A.f0.x;
    let apart = A.u1.x != 0u;
    var color = vec2<f32>(0.0, 1.0);
    if apart { color = p2(A.u0.y + u32(4 * TEXTURE_SIDE)); }
    var sum = vec3<f32>(0.0);
    if amount != 0.0 || color.x != 0.0 {
        let first = A.u0.y + (id.xy % 2u) * u32(2 * TEXTURE_SIDE);
        // How far the weights reach after this many levels.
        let reach = array<i32, 3>(4, 10, TEXTURE_REACH)[A.u0.x];
        let power = vec2<f32>(texture_power(amount), texture_power(color.x));
        let middle = at << vec2<u32>(A.u0.x);
        for (var j = -reach; j <= reach; j++) {
            let v = p2(first.y + u32(2 * (j + TEXTURE_REACH)));
            for (var i = -reach; i <= reach; i++) {
                let u = p2(first.x + u32(2 * (i + TEXTURE_REACH)));
                let w = u.x * v.x - u.y * v.y;
                if w == 0.0 { continue; }
                let d = load(t1, middle + vec2<i32>(i, j)).rgb - own;
                if apart {
                    let reaches = vec2<f32>(A.f0.y, color.y);
                    sum += w * texture_change_apart(d, vec2<f32>(amount, color.x), power, reaches);
                } else {
                    sum += w * texture_change(d, amount, power.x, A.f0.y);
                }
            }
        }
    }
    if A.u0.z != 0u {
        // The sizes above, doubled.
        let odd = vec2<f32>(id.xy % 2u);
        let u = mix(vec3<f32>(0.125, 0.75, 0.125), vec3<f32>(0.0, 0.5, 0.5), odd.x);
        let v = mix(vec3<f32>(0.125, 0.75, 0.125), vec3<f32>(0.0, 0.5, 0.5), odd.y);
        for (var j = 0; j < 3; j++) {
            for (var i = 0; i < 3; i++) {
                sum += u[i] * v[j] * load(t2, at / 2 + vec2<i32>(i, j) - 1).rgb;
            }
        }
    }
    if A.u0.w != 0u {
        let y = select(dot(LUMA, own), own.x, apart);
        let t = clamp((y - vec2<f32>(A.f1.y, A.f1.z)) * 5.0 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
        let above = t * t * (3.0 - 2.0 * t);
        let part = A.f0.z * (1.0 - above.x)
            + above.x * (A.f0.w * (1.0 - above.y) + A.f1.x * above.y);
        sum = own + part * sum;
        if apart {
            let c = sum.yz * SPREAD;
            sum = sum.x + vec3<f32>(c.x, -(LUMA.x * c.x + LUMA.z * c.y) / LUMA.y, c.y);
        }
    }
    put(id, vec4<f32>(sum, 1.0));
}

@compute @workgroup_size(8, 8)
fn tone_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let mean = textureLoad(t0, vec2<i32>(id.xy), 0).xy;
    let spread = max(mean.y - mean.x * mean.x, 0.0);
    let own = spread / (spread + A.f0.x);
    put(id, vec4<f32>(own, mean.x * (1.0 - own), 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn pop_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let mean = textureLoad(t0, vec2<i32>(id.xy), 0).xy;
    let spread = max(mean.y - mean.x * mean.x, 0.0);
    let edge = spread * (spread + A.f0.x);
    let own = edge / max(edge + A.f0.y * textureLoad(t1, vec2<i32>(0), 0).x, 1e-12);
    put(id, vec4<f32>(own, mean.x * (1.0 - own), 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn clip_levels(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    put(id, vec4<f32>(clip_matte(A.u0.x, textureLoad(t0, vec2<i32>(id.xy), 0).x)));
}

@compute @workgroup_size(8, 8)
fn tone_levels(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let x = to_node_space(A.u0.x, textureLoad(t1, p, 0).rgb);
    put(id, vec4<f32>(tone_matte(A.u0.x, textureLoad(t0, p, 0).x, x)));
}

// The brightness of a pixel as a node sees it.
fn brightness(b: u32, v: vec4<f32>) -> f32 { return dot(LUMA, to_node_space(b, v.rgb)); }

@compute @workgroup_size(8, 8)
fn pack_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let y = brightness(A.u0.x, soft(t1, id));
    let k = soft(t0, id).x;
    put(id, vec4<f32>(y, k, y * y, y * k));
}

@compute @workgroup_size(8, 8)
fn matte_spread(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let v = textureLoad(t0, vec2<i32>(id.xy), 0);
    put(id, vec4<f32>(max(v.z - v.x * v.x, 0.0), 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn average(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let size = vec2<i32>(textureDimensions(t0));
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < size.y; y++) {
        for (var x = 0; x < size.x; x++) { sum += textureLoad(t0, vec2<i32>(x, y), 0); }
    }
    put(id, sum / f32(size.x * size.y));
}

@compute @workgroup_size(8, 8)
fn fit_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let v = textureLoad(t0, vec2<i32>(id.xy), 0);
    let spread = max(v.z - v.x * v.x, 0.0);
    var noise = A.f0.x;
    if A.u0.x != 0u { noise *= textureLoad(t1, vec2<i32>(0), 0).x / (spread + A.f0.y); }
    let a = max(v.w - v.x * v.y, 0.0) / max(spread + noise, 1e-9);
    put(id, vec4<f32>(a, v.y - a * v.x, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn apply_matte(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var k = textureLoad(t0, p, 0).x;
    let fit = soft(t1, id);
    let even = fit.x * brightness(A.u0.x, textureLoad(t2, p, 0)) + fit.y;
    let rest = 1.0 - A.f0.x;
    switch A.u0.y {
        case 0u: { k = even; }
        case 1u: { k = (min(k, even) - A.f0.x) / rest; }
        default: { k = max(k, even) / rest; }
    }
    put(id, vec4<f32>(clamp(k, 0.0, 1.0)));
}

// Along rows, columns and both diagonals.
fn axis() -> vec2<i32> {
    var axes = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1));
    return axes[min(A.u0.x, 3u)];
}

@compute @workgroup_size(8, 8)
fn morph(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.y);
    var v = -1e30;
    for (var i = -reach; i <= reach; i++) {
        v = max(v, load(t0, vec2<i32>(id.xy) + axis() * i).x * A.f0.x);
    }
    put(id, vec4<f32>(v * A.f0.x));
}

@compute @workgroup_size(8, 8)
fn grow(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy) + i32(A.u0.w) - i32(A.u0.z);
    var most = -1e30;
    for (var i = 0u; i < A.u0.y; i++) {
        let place = vec2<i32>(p2(A.u0.x + i * 2u));
        most = max(most, load(t0, p + place).x * A.f0.x);
    }
    put(id, vec4<f32>(most * A.f0.x));
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let n = i32(A.u0.x);
    let size = textureDimensions(t0);
    var sum = vec4<f32>(0.0);
    if all(A.size.xy * A.u0.x == size) {
        for (var j = 0; j < n; j++) {
            for (var i = 0; i < n; i++) { sum += load(t0, vec2<i32>(id.xy) * n + vec2<i32>(i, j)); }
        }
    } else {
        let step = vec2<f32>(size) / vec2<f32>(A.size.xy);
        for (var j = 0; j < n; j++) {
            for (var i = 0; i < n; i++) {
                let at = vec2<f32>(id.xy) + (vec2<f32>(vec2<i32>(i, j)) + 0.5) / f32(n);
                sum += bilinear(t0, at * step);
            }
        }
    }
    put(id, sum / f32(n * n));
}

@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.y);
    let rate = 1.0 / max(2.0 * A.f0.xyz * A.f0.xyz, vec3<f32>(1e-6));
    var sum = vec3<f32>(0.0);
    var total = vec3<f32>(0.0);
    for (var i = -reach; i <= reach; i++) {
        let w = exp(-f32(i * i) * rate);
        sum += load(t0, mirrored(vec2<i32>(id.xy) + axis() * i)).rgb * w;
        total += w;
    }
    put(id, vec4<f32>(sum / total, 1.0));
}

fn split(v: vec4<f32>) -> vec3<f32> {
    let y = dot(LUMA, v.rgb);
    return vec3<f32>(y, v.r - y, v.b - y);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var taps = array<f32, 3>(0.375, 0.25, 0.0625);
    let p = vec2<i32>(id.xy);
    let center = textureLoad(t0, p, 0);
    let c = split(center);
    let n = 1.0 / max(A.f0.xy * A.f0.xy, vec2<f32>(1e-10));
    var sum = vec3<f32>(0.0);
    var total = vec2<f32>(0.0);
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let v = split(load(t0, p + vec2<i32>(i, j) * i32(A.u0.x)));
            let d = v - c;
            var w = taps[abs(i)] * taps[abs(j)] * exp(-vec2<f32>(d.x * d.x, dot(d.yz, d.yz)) * n);
            if A.f0.z > 0.0 { w.y *= w.x / max(taps[abs(i)] * taps[abs(j)], 1e-10); }
            sum += v * w.xyy;
            total += w;
        }
    }
    let v = sum / total.xyy;
    let g = -(LUMA.x * v.y + LUMA.z * v.z) / LUMA.y;
    put(id, vec4<f32>(v.x + v.y, v.x + g, v.x + v.z, center.a));
}

@compute @workgroup_size(8, 8)
fn guide_mean(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.y);
    let rate = 1.0 / (2.0 * A.f0.x * A.f0.x);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = -reach; i <= reach; i++) {
        var v = load(t0, vec2<i32>(id.xy) + axis() * i);
        switch A.u0.z {
            case 0u: {}
            case 1u: { v = vec4<f32>(v.rgb * v.a, 0.0); }
            case 2u: { v = vec4<f32>(v.rgb * v.rgb, 0.0); }
            case 3u: { v = vec4<f32>(v.rrg * v.gbb, 0.0); }
            case 4u: { v = vec4<f32>(v.rgb, 1.0) * max(v.a, 0.0); }
            case 5u: { v = vec4<f32>(v.rgb, 1.0) * max(-v.a, 0.0); }
            case 6u: { v = vec4<f32>(v.rgb * v.rgb * abs(v.a), 0.0); }
            default: { v = vec4<f32>(v.rrg * v.gbb * abs(v.a), 0.0); }
        }
        let w = exp(-f32(i * i) * rate);
        sum += v * w;
        total += w;
    }
    put(id, sum / total);
}

// See least_squares in cpu.rs.
fn least_squares(own: vec3<f32>, mixed: vec3<f32>, v: vec3<f32>, noise: f32) -> vec3<f32> {
    let rg = mixed.x;
    let rb = mixed.y;
    let gb = mixed.z;
    let a = vec3<f32>(own.g * own.b - gb * gb, rb * gb - rg * own.b, rg * gb - rb * own.g);
    let d = own.r * own.b - rb * rb;
    let e = rg * rb - own.r * gb;
    let f = own.r * own.g - rg * rg;
    let whole = max(own.r * a.x + rg * a.y + rb * a.z, noise * noise * noise);
    return vec3<f32>(dot(a, v), dot(vec3<f32>(a.y, d, e), v), dot(vec3<f32>(a.z, e, f), v)) / whole;
}

// See guide_solve in cpu.rs.
@compute @workgroup_size(8, 8)
fn guide_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let mean = textureLoad(t0, p, 0);
    let m = mean.rgb;
    let v = textureLoad(t1, p, 0).rgb - m * mean.a;
    var own = max(textureLoad(t2, p, 0).rgb - m * m, vec3<f32>(0.0));
    let noise = A.f0.x + 0.002 * (own.r + own.g + own.b);
    own += noise;
    let mixed = textureLoad(t3, p, 0).rgb - m.rrg * m.gbb;
    var share = least_squares(own, mixed, v, noise);
    let both = max(mean.a * (1.0 - mean.a), 1e-4);
    let explained = dot(share, v) / both;
    share *= ramp(0.02, 0.1, explained) * ramp(0.0, 0.08, both) / sqrt(max(explained, 0.02));
    put(id, vec4<f32>(share, mean.a - dot(share, m)));
}

@compute @workgroup_size(8, 8)
fn guide_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let fit = soft(t1, id);
    let k = textureLoad(t2, vec2<i32>(id.xy), 0).x;
    let fitted = dot(fit.rgb, textureLoad(t0, vec2<i32>(id.xy), 0).rgb) + fit.a;
    put(id, vec4<f32>(mix(k, clamp((fitted - 0.06) / 0.88, 0.0, 1.0), A.f0.x)));
}

@compute @workgroup_size(8, 8)
fn filter_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    put(id, vec4<f32>(soft(t0, id).rgb, soft(t1, id).x));
}

// See filter_solve in cpu.rs.
@compute @workgroup_size(8, 8)
fn filter_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let mean = textureLoad(t0, p, 0);
    let m = mean.rgb;
    var own = textureLoad(t2, p, 0).rgb - m * m;
    let mixed = textureLoad(t3, p, 0).rgb - m.rrg * m.gbb;
    var v = textureLoad(t1, p, 0).rgb - m * mean.a;
    var middle = mean.a;
    switch A.u0.x {
        case 0u: { v = vec3<f32>(own.r, mixed.xy); middle = m.r; }
        case 1u: { v = vec3<f32>(mixed.x, own.g, mixed.z); middle = m.g; }
        case 2u: { v = vec3<f32>(mixed.yz, own.b); middle = m.b; }
        default: {}
    }
    let noise = A.f0.x;
    own = max(own, vec3<f32>(0.0)) + noise;
    let share = least_squares(own, mixed, v, noise);
    put(id, vec4<f32>(share, middle - dot(share, m)));
}

@compute @workgroup_size(8, 8)
fn filter_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let x = vec4<f32>(textureLoad(t0, vec2<i32>(id.xy), 0).rgb, 1.0);
    let first = dot(soft(t1, id), x);
    if A.u0.x != 0u {
        put(id, vec4<f32>(first));
        return;
    }
    put(id, vec4<f32>(first, dot(soft(t2, id), x), dot(soft(t3, id), x), 1.0));
}

@compute @workgroup_size(8, 8)
fn lerp(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    put(id, mix(soft(t0, id), soft(t1, id), A.f0.x));
}

@compute @workgroup_size(8, 8)
fn retouch(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let g = textureLoad(t0, p, 0);
    let smoothed = textureLoad(t2, p, 0).rgb + (g.rgb - textureLoad(t1, p, 0).rgb) * A.f0.y;
    let edge = min(soft(t3, id).r * 2.5, 1.0);
    put(id, vec4<f32>(mix(g.rgb, smoothed, A.f0.x * (1.0 - edge)), g.a));
}

// ── Flicker ─────────────────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn flicker_level(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let factor = i32(A.u0.y);
    var sum = vec3<f32>(0.0);
    for (var j = 0; j < factor; j++) {
        for (var i = 0; i < factor; i++) {
            let v = load(t0, vec2<i32>(id.xy) * factor + vec2<i32>(i, j)).rgb;
            sum += max(decode(t, v), vec3<f32>(0.0));
        }
    }
    let lin = sum / f32(factor * factor);
    let y = dot(LUMA, lin);
    put(id, vec4<f32>(log2(lin + 1e-3), y / (y + 0.01)));
}

@compute @workgroup_size(8, 8)
fn flicker_shift(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let a = textureLoad(t0, p, 0);
    let b = textureLoad(t1, p, 0);
    let shift = b.rgb - a.rgb;
    var w = min(a.a, b.a);
    if A.u0.x != 0u {
        let guess = textureLoad(t2, p, 0);
        let off = shift - guess.rgb / max(guess.a, 1e-6);
        w *= exp(-dot(off, off) * 12.0);
    }
    put(id, vec4<f32>(shift * w, w));
}

@compute @workgroup_size(8, 8)
fn flicker_sum(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var sum = vec4<f32>(0.0);
    if A.u0.x == 0u { sum = textureLoad(t0, p, 0); }
    let guess = textureLoad(t1, p, 0);
    let shift = textureLoad(t2, p, 0);
    let v = shift.rgb / max(shift.a, 1e-6);
    // Not after a cut, where little agrees, nor in a fast fade.
    let agree = ramp(0.1, 0.4, shift.a / max(guess.a, 1e-6));
    let most = max(max(abs(v.r), abs(v.g)), abs(v.b));
    put(id, sum + vec4<f32>(v, 1.0) * agree * (1.0 - ramp(0.8, 1.6, most)));
}

@compute @workgroup_size(8, 8)
fn flicker_fix(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let sum = soft(t1, id);
    let lin = decode(t, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    // The frame itself counts too, and differs by nothing.
    put(id, vec4<f32>(encode(t, lin * exp2(sum.rgb / (1.0 + sum.a) * A.f0.x)), 1.0));
}

// ── Haze ────────────────────────────────────────────────────────────────────

fn darkest(v: vec3<f32>) -> f32 { return min(min(v.r, v.g), v.b); }

// The average around a place, and how likely it shows haze. That lies evenly over
// large areas, unlike lamps and lit things, which can be brighter.
@compute @workgroup_size(8, 8)
fn haze_area(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.x);
    var sum = vec3<f32>(0.0);
    var dark = 0.0;
    var square = 0.0;
    for (var j = -reach; j <= reach; j++) {
        for (var i = -reach; i <= reach; i++) {
            let v = load(t0, vec2<i32>(id.xy) + vec2<i32>(i, j)).rgb;
            let d = darkest(v);
            sum += v;
            dark += d;
            square += d * d;
        }
    }
    let n = f32((2 * reach + 1) * (2 * reach + 1));
    dark /= n;
    let spread = sqrt(max(square / n - dark * dark, 0.0));
    // Where some contrast is left, not all of the light is haze yet, and all haze
    // would be brighter.
    let more = min(1.0 + 1.5 * spread / max(dark, 1e-4), 2.0);
    put(id, vec4<f32>(sum / n * more, dark - 2.0 * spread));
}

@compute @workgroup_size(8, 8)
fn haze_light(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    if A.u0.x != 0u {
        put(id, vec4<f32>(max(A.f0.xyz, vec3<f32>(1e-4)), 1.0));
        return;
    }
    let size = vec2<i32>(textureDimensions(t0));
    var most = 1e-4;
    for (var y = 0; y < size.y; y++) {
        for (var x = 0; x < size.x; x++) {
            most = max(most, textureLoad(t0, vec2<i32>(x, y), 0).a);
        }
    }
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var y = 0; y < size.y; y++) {
        for (var x = 0; x < size.x; x++) {
            let v = textureLoad(t0, vec2<i32>(x, y), 0);
            // A little of all, for when everything is uneven.
            let w = ramp(0.7 * most, most, v.a) + 1e-6;
            sum += v.rgb * w;
            total += w;
        }
    }
    let light = max(sum / total, vec3<f32>(1e-4));
    // Haze has little color of its own. A strong one is more likely that of a wall.
    let peak = max(max(light.r, light.g), light.b);
    put(id, vec4<f32>(mix(light, vec3<f32>(peak), 0.6), 1.0));
}

// How much of the darkest channel haze could be. What is brighter than the haze
// cannot be far behind it.
fn against_haze(lin: vec3<f32>, haze: vec3<f32>) -> f32 {
    let r = max(darkest(lin / haze), 0.0);
    return select(1.0 / (r * r * r * r), r, r <= 1.0);
}

@compute @workgroup_size(8, 8)
fn haze_dark(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let haze = textureLoad(t1, vec2<i32>(0), 0).rgb;
    put(id, vec4<f32>(against_haze(textureLoad(t0, vec2<i32>(id.xy), 0).rgb, haze)));
}

@compute @workgroup_size(8, 8)
fn haze_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let d = textureLoad(t0, vec2<i32>(id.xy), 0).x;
    let low = textureLoad(t1, vec2<i32>(id.xy), 0).x;
    put(id, vec4<f32>(d, low, d * d, d * low));
}

@compute @workgroup_size(8, 8)
fn haze_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let m = textureLoad(t0, vec2<i32>(id.xy), 0);
    let a = (m.w - m.x * m.y) / (max(m.z - m.x * m.x, 0.0) + A.f0.x);
    put(id, vec4<f32>(a, m.y - a * m.x, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn dehaze(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let lin = decode(t, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    let fit = soft(t1, id);
    let haze = textureLoad(t2, vec2<i32>(0), 0).rgb;
    let veil = clamp(fit.x * against_haze(lin, haze) + fit.y, 0.0, 1.0);
    var clear = 1.0 - 2.0 * A.f0.x * veil;
    if A.f0.x > 0.0 { clear = max(1.0 - 0.95 * A.f0.x * veil, 0.1); }
    // Values below 0 are colors outside the gamut, and stay.
    let freed = max((lin - haze) / clear + haze, min(lin, vec3<f32>(0.0)));
    // Haze washes colors out, so a strong one is not hazy: only its brightness
    // changes.
    let peak = max(max(max(lin.r, lin.g), lin.b), 1e-6);
    let strong = ramp(0.2, 0.8, 1.0 - darkest(lin) / peak);
    let light = max(dot(LUMA, freed), 0.0) / max(dot(LUMA, lin), 1e-6);
    let o = mix(freed, lin * light, strong);
    put(id, vec4<f32>(encode(t, o), 1.0));
}

// ── Patches ─────────────────────────────────────────────────────────────────

const PATCH_EDGE: f32 = 0.02;

// The other place that a patch comes from.
fn away(p: vec2<i32>) -> vec4<f32> {
    if A.u0.x != 0u { return vec4<f32>(0.0); }
    return load(t0, mirrored(p + vec2<i32>(A.f0.xy)));
}

@compute @workgroup_size(8, 8)
fn patch_gap(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let n = A.u0.y;
    let size = textureDimensions(t0);
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < n; j++) {
        for (var i = 0u; i < n; i++) {
            let p = vec2<i32>((id.xy * n + vec2<u32>(i, j)) * size / (A.size.xy * n));
            if textureLoad(t1, p, 0).a < PATCH_EDGE {
                sum += vec4<f32>(textureLoad(t0, p, 0).rgb - away(p).rgb, 1.0);
            }
        }
    }
    put(id, sum / f32(n * n));
}

@compute @workgroup_size(8, 8)
fn patch_relax(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let known = textureLoad(t0, vec2<i32>(id.xy), 0);
    if A.u0.x != 0u {
        put(id, vec4<f32>(known.rgb / max(known.a, 1e-6), 1.0));
        return;
    }
    let k = vec2<f32>(textureDimensions(t1)) / vec2<f32>(A.size.xy);
    let at = site(id);
    let four = bilinear(t1, (at - vec2<f32>(1.0, 0.0)) * k).rgb
        + bilinear(t1, (at + vec2<f32>(1.0, 0.0)) * k).rgb
        + bilinear(t1, (at - vec2<f32>(0.0, 1.0)) * k).rgb
        + bilinear(t1, (at + vec2<f32>(0.0, 1.0)) * k).rgb;
    put(id, vec4<f32>(known.rgb + (1.0 - known.a) * 0.25 * four, 1.0));
}

@compute @workgroup_size(8, 8)
fn patch_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let x = textureLoad(t0, p, 0);
    if textureLoad(t1, p, 0).a <= 0.0 {
        put(id, x);
        return;
    }
    var o = away(p).rgb;
    if A.u0.y != 0u { o += soft(t2, id).rgb; }
    put(id, vec4<f32>(o, x.a));
}

// ── Green and blue screens ──────────────────────────────────────────────────

// The channel that a screen shines in.
fn main_channel(s: vec3<f32>) -> u32 {
    if s.g >= max(s.r, s.b) { return 1u; }
    return select(0u, 2u, s.b >= s.r);
}

// How much more of a channel there is than of the others.
fn pureness(x: vec3<f32>, channel: u32) -> f32 {
    return x[channel] - max(x[(channel + 1u) % 3u], x[(channel + 2u) % 3u]);
}

// How much more of a channel there is than of the others on average.
fn above_average(x: vec3<f32>, channel: u32) -> f32 {
    return x[channel] - 0.5 * (x[(channel + 1u) % 3u] + x[(channel + 2u) % 3u]);
}

// How much of a color is a subject's. Next to the larger of the other channels, nothing
// solid counts as screen, but orange strands seem too dense; next to their average those
// are right.
fn in_front(x: vec3<f32>, screen: vec3<f32>, m: u32) -> f32 {
    let solid = clamp(1.0 - pureness(x, m) / pureness(screen, m), 0.0, 1.0);
    let thin = clamp(1.0 - above_average(x, m) / above_average(screen, m), 0.0, 1.0);
    let k = solid * solid;
    return mix(thin, solid, k * k);
}

fn total(x: vec3<f32>) -> f32 { return x.r + x.g + x.b; }

// The purest green or blue in a tiny picture, whichever has more of it.
@compute @workgroup_size(8, 8)
fn screen_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    if A.u0.x != 0u { put(id, vec4<f32>(A.f0.xyz, 1.0)); return; }
    let size = vec2<i32>(textureDimensions(t0));
    var sums = array<vec4<f32>, 2>();
    var all = vec2<f32>(0.0);
    for (var y = 0; y < size.y; y++) {
        for (var x = 0; x < size.x; x++) {
            let v = textureLoad(t0, vec2<i32>(x, y), 0).rgb;
            for (var i = 0u; i < 2u; i++) {
                let pure = max(pureness(v, i + 1u), 0.0);
                let r = pure / (total(v) + 1e-3);
                sums[i] += vec4<f32>(v, 1.0) * (r * r * r) * (r * r * r);
                all[i] += pure;
            }
        }
    }
    var s = sums[0];
    if all.y > all.x { s = sums[1]; }
    put(id, vec4<f32>(s.rgb / max(s.a, 1e-20), 1.0));
}

// Whether a color is the bare screen, in light or in shadow.
@compute @workgroup_size(8, 8)
fn screen_weigh(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let lin = decode(tf(A.u0.x + N_TF), textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    let screen = textureLoad(t1, vec2<i32>(0), 0).rgb;
    let m = main_channel(screen);
    let light = total(lin);
    let full = total(screen);
    var w = 0.0;
    if light > 0.08 * full {
        let pure = pureness(lin, m) / light / max(pureness(screen, m) / full, 1e-5);
        let near = clamp(2.0 * pure - 1.0, 0.0, 1.0);
        let cube = near * near * near;
        w = cube * cube * cube * cube;
    }
    // Where nothing is bare far and wide, it has the color that was found.
    const FEW = 1e-4;
    put(id, vec4<f32>(lin * w + screen * FEW, w + FEW));
}

@compute @workgroup_size(8, 8)
fn screen_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let a = textureLoad(t0, vec2<i32>(id.xy), 0);
    put(id, a + soft(t1, id) * clamp(1.0 - 2.0 * a.a, 0.02, 1.0));
}

// The color of a subject that lets `1 - k` of the screen through.
fn without_screen(x: vec3<f32>, screen: vec3<f32>, k: f32, spare: f32) -> vec3<f32> {
    let m = main_channel(screen);
    // Hardly anything is left where it is empty, and that should not become bright.
    var o = (x - (1.0 - k) * screen) * (min(k / 0.04, 1.0) / max(k, 0.04));
    let a = o[(m + 1u) % 3u];
    let b = o[(m + 2u) % 3u];
    o[m] = min(o[m], mix((a + b) * 0.5, max(a, b), spare));
    // Values below 0 are colors outside the gamut, and stay.
    return max(o, min(x, vec3<f32>(0.0)));
}

@compute @workgroup_size(8, 8)
fn screen_key(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let code = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let lin = decode(t, code);
    let field = soft(t1, id);
    let screen = field.rgb / field.a;
    let m = main_channel(screen);
    let pure = pureness(screen, m);
    var k = 1.0;
    // A grey screen is none.
    if pure > 0.02 * total(screen) + 1e-5 { k = in_front(lin, screen, m); }
    if A.u0.y == 0u {
        let white = max(A.f0.y, A.f0.x + 1e-3);
        put(id, vec4<f32>(clamp((k - A.f0.x) / (white - A.f0.x), 0.0, 1.0)));
        return;
    }
    let near = clamp(8.0 * soft(t2, id).a, 0.0, 1.0);
    let spare = mix(min(2.0 * A.f0.w, 1.0), max(2.0 * A.f0.w - 1.0, 0.0), near);
    let free = encode(t, without_screen(lin, screen, k, spare));
    put(id, vec4<f32>(mix(code, free, A.f0.z), 1.0));
}

// ── Lens blur ───────────────────────────────────────────────────────────────

// Size of the disc at a depth, below 0 behind the focus.
fn disc(depth: f32) -> f32 {
    let d = depth - A.f0.y;
    let away = min(max(abs(d) - A.f0.z, 0.0) / 0.5, 1.0);
    return A.f0.x * away * select(-1.0, 1.0, d >= 0.0);
}

// How much more than others a light counts where it meets them. Where all are bright it
// makes no difference.
fn standing_out(light: vec3<f32>, highlights: f32) -> f32 {
    return 1.0 + 8.0 * highlights * ramp(0.5, 1.0, max(max(light.r, light.g), light.b));
}

@compute @workgroup_size(8, 8)
fn lens_prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let factor = i32(A.u0.y);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    var bright = 0.0;
    for (var j = 0; j < factor; j++) {
        for (var i = 0; i < factor; i++) {
            let p = vec2<i32>(id.xy) * factor + vec2<i32>(i, j);
            let lin = decode(t, load(t0, p).rgb);
            var size = -A.f0.x;
            if A.u0.z != 0u { size = disc(load(t1, p).x); }
            // What is sharp stays out of the blur around it.
            let w = abs(size) + 0.01;
            let k = w * standing_out(lin, A.f0.w);
            sum += vec4<f32>(lin * k, size * w);
            total += w;
            bright += k;
        }
    }
    put(id, vec4<f32>(sum.rgb / bright, sum.a / total));
}

// Distance from the center of a disc, or of a polygon as its corners count it.
fn corners(at: vec2<i32>, blades: u32) -> f32 {
    let p = vec2<f32>(f32(at.x) / A.f0.w, f32(at.y) * A.f0.w);
    let r = length(p);
    if blades < 3u { return r; }
    let half = 0.5 * TAU / f32(blades);
    var angle = 0.0;
    if any(at != vec2<i32>(0)) { angle = atan2(p.y, p.x); }
    let turn = (angle - A.f0.z + 0.5 * TAU) / (2.0 * half);
    let straight = cos((fract(turn) - 0.5) * 2.0 * half) / cos(half);
    let curve = A.f0.y;
    return r * (1.0 + (straight - 1.0) * select(1.0 - 3.0 * curve, 1.0 - curve, curve > 0.0));
}

@compute @workgroup_size(8, 8)
fn lens_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let front = A.u0.x != 0u;
    let reach = i32(A.u0.y);
    let center = textureLoad(t0, vec2<i32>(id.xy), 0);
    let side = select(-1.0, 1.0, front);
    let limit = select(1e9, -center.a, !front && center.a < -1.0);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var bright = 0.0;
    for (var j = -reach; j <= reach; j++) {
        for (var i = -reach; i <= reach; i++) {
            let v = load(t0, vec2<i32>(id.xy) + vec2<i32>(i, j));
            // What is behind does not spread over what is less blurred before it.
            let own = min(v.a * side, limit);
            let far = corners(vec2<i32>(i, j), A.u0.z);
            let cover = clamp(own - far + 0.5, 0.0, 1.0);
            let size = max(own, 0.5);
            let place = min(far / size, 1.0);
            var light = 1.0 + A.f1.x * (2.0 * place * place - 1.0);
            if A.f1.y > 0.0 { light *= clamp(far - A.f1.y * size + 0.5, 0.0, 1.0); }
            let w = cover * light * ramp(0.25, 1.25, size) / (A.f0.x * size * size);
            let k = w * standing_out(v.rgb, A.f1.z);
            sum += v.rgb * k;
            total += w;
            bright += k;
        }
    }
    if front {
        // Slightly more than 1 where all is in front, to be sure to cover it.
        let cover = min(total * 1.05, 1.0);
        put(id, vec4<f32>(sum / max(bright, 1e-6) * cover, cover));
    } else if total < 1e-6 {
        put(id, center);
    } else {
        put(id, vec4<f32>(sum / bright, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn lens_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    var size = -A.f0.x;
    var front = vec4<f32>(0.0);
    if A.u0.z != 0u {
        size = disc(textureLoad(t2, vec2<i32>(id.xy), 0).x);
        front = soft(t3, id);
    }
    let lin = decode(t, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    let o = mix(lin, soft(t1, id).rgb, ramp(0.25, 1.25, -size));
    put(id, vec4<f32>(encode(t, o * (1.0 - front.a) + front.rgb), 1.0));
}

@compute @workgroup_size(8, 8)
fn tilt(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let down = dot(site(id), A.f0.xy) - A.f0.z;
    let fade = select(A.f1.y, A.f1.x, down < 0.0);
    let away = min(max(abs(down) - A.f0.w, 0.0) / fade, 1.0);
    let d = 0.5 * away * select(1.0, -1.0, down < 0.0);
    put(id, vec4<f32>(d, d, d, 1.0));
}

fn damage_hash(x: i32, y: i32, s: u32) -> vec3<f32> {
    return hash3(vec2<i32>(x, y), s ^ (A.u0.z * 7919u)) + 0.5;
}

// See `damaged` in cpu.rs.
@compute @workgroup_size(8, 8)
fn film_damage(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let tall = height();
    let p = site(id) / tall;
    let share = A.f0.w;
    let frame = A.u0.y;
    var cover = vec2<f32>(0.0);
    // As far as the ends of the largest hair.
    let reach = A.f0.y * 2.4 * 4.2 + 1.0 / tall;
    let first = vec2<i32>(floor((p - reach) / 0.1));
    let last = vec2<i32>(floor((p + reach) / 0.1));
    for (var j = first.y; j <= last.y; j++) {
        for (var i = first.x; i <= last.x; i++) {
            // In each cell lies at most one speck.
            let place = damage_hash(i, j, (frame * 3u) ^ 0xD127u);
            if place.z >= A.f0.x * 0.55 { continue; }
            let look = damage_hash(i, j, (frame * 3u + 1u) ^ 0xD127u);
            let d = p - (vec2<f32>(vec2<i32>(i, j)) + place.xy) * 0.1;
            // Few are large.
            let r = A.f0.y * (0.4 + 2.0 * look.x * look.x * look.x);
            var far = 0.0;
            if look.z < 0.15 {
                // A hair: a piece of a circle.
                let bow = r * 4.0;
                let c = cos(look.y * TAU);
                let s = sin(look.y * TAU);
                let q = vec2<f32>(d.x * c + d.y * s, d.y * c - d.x * s);
                let along = max(abs(atan2(q.y, q.x)) - 0.9, 0.0) * bow;
                far = max(abs(length(q) - bow), along) - r * 0.12;
            } else {
                let angle = atan2(d.y, d.x);
                let bumps = 0.25 * sin(2.0 * angle + look.y * TAU)
                    + 0.18 * sin(3.0 * angle + look.y * 7.0 * TAU)
                    + 0.1 * sin(5.0 * angle + look.y * 13.0 * TAU);
                far = length(d) - r * (1.0 + bumps);
            }
            let c = clamp(0.5 - far * tall / (1.0 + 0.15 * r * tall), 0.0, 1.0);
            if fract(look.z * 97.0) < share { cover.y = max(cover.y, c); } else { cover.x = max(cover.x, c); }
        }
    }
    let side = 0.008 + 1.0 / tall;
    for (var i = i32(floor((p.x - side) / 0.15)); i <= i32(floor((p.x + side) / 0.15)); i++) {
        // A scratch lasts for a second or so.
        let slot = damage_hash(i, 0, 0x5C2Au);
        let long = 12u + u32(slot.x * 40.0);
        let time = frame + u32(slot.y * 64.0);
        let part = i32(time / long);
        let age = f32(time % long) / f32(long);
        let it = damage_hash(i, part, 0x5C2Bu);
        if it.y >= A.f0.z * 0.6 { continue; }
        let more = damage_hash(i, part, 0x5C2Cu);
        let now = damage_hash(i, i32(frame), 0x5C2Du);
        let at = (f32(i) + it.x) * 0.15 + 0.012 * (more.z - 0.5) * sin(age * 4.0 + p.y)
            + 0.0012 * (now.x - 0.5);
        let half = 0.0003 + 0.0009 * it.z * it.z;
        var c = clamp(0.5 - (abs(p.x - at) - half) * tall, 0.0, 1.0);
        if c <= 0.0 { continue; }
        // It is not equally deep everywhere.
        let deep = clouds(vec3<f32>(f32(i) * 7.0, p.y * 9.0, f32(time) * 0.35), 0);
        c *= min(2.0 * half * tall, 1.0) * (0.35 + 0.65 * more.y) * (0.6 + 0.4 * now.y) * deep;
        if more.x < share { cover.y = max(cover.y, c); } else { cover.x = max(cover.x, c); }
    }
    let t = tf(A.u0.x + N_TF);
    let g = textureLoad(t0, vec2<i32>(id.xy), 0);
    let dark = mix(g.rgb, encode(t, vec3<f32>(0.0)), cover.x);
    put(id, vec4<f32>(mix(dark, encode(t, vec3<f32>(1.0)), cover.y), g.a));
}

@compute @workgroup_size(8, 8)
fn sharpen(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let g = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let d = g - soft(t1, id).rgb;
    var share = 1.0;
    if A.u0.x != 0u { share = min(soft(t2, id).r * 2.5, 1.0); }
    put(id, vec4<f32>(g + sign(d) * max(abs(d) - A.f0.y, vec3<f32>(0.0)) * A.f0.x * share, 1.0));
}

@compute @workgroup_size(8, 8)
fn find_steps(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    // A strong blur leaves a smaller picture.
    let scale = vec2<f32>(textureDimensions(t0)) / vec2<f32>(A.size.xy);
    let p = site(id);
    let right = vec2<f32>(1.0, 0.0);
    let down = vec2<f32>(0.0, 1.0);
    let x = bilinear(t0, (p + right) * scale).rgb - bilinear(t0, (p - right) * scale).rgb;
    let y = bilinear(t0, (p + down) * scale).rgb - bilinear(t0, (p - down) * scale).rgb;
    let steep = sqrt(x * x + y * y);
    let step = max(max(steep.r, steep.g), steep.b) * 0.5 * A.f0.x * 2.5066;
    let edge = ramp(0.5, 1.5, step / max(A.f0.y, 1e-6));
    put(id, vec4<f32>(edge, edge, edge, 1.0));
}

@compute @workgroup_size(8, 8)
fn glow_extract(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let lin = decode(tf(A.u0.x + N_TF), textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    let peak = max(max(lin.r, lin.g), lin.b);
    let k = max(peak - A.f0.x, 0.0) / max(peak, 1e-6);
    put(id, vec4<f32>(max(lin, vec3<f32>(0.0)) * k, 1.0));
}

@compute @workgroup_size(8, 8)
fn glow_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let t = tf(A.u0.x + N_TF);
    let lin = decode(t, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    put(id, vec4<f32>(encode(t, lin * (1.0 - A.f0.w) + soft(t1, id).rgb * A.f0.xyz), 1.0));
}

@compute @workgroup_size(8, 8)
fn rays_light(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let lin = decode(tf(A.u0.x + N_TF), textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    let peak = max(max(lin.r, lin.g), lin.b);
    var k = max(peak - A.f0.x, 0.0) / max(peak, 1e-6);
    if A.u0.y != 0u { k *= max(textureLoad(t1, vec2<i32>(id.xy), 0).a, 0.0); }
    let shimmer = A.f0.w;
    let beams = A.f1.x;
    if shimmer > 0.0 {
        let at = site(id);
        var u = (at.x * A.f1.w - at.y * A.f1.z) / height() * beams;
        var around = 0;
        if A.u0.z == 0u {
            let d = at - A.f0.yz;
            u = (atan2(d.y, d.x) / 6.283185307 + 0.5) * beams;
            around = i32(beams);
        }
        k *= 1.0 - shimmer * clouds(vec3<f32>(u, 0.0, A.f1.y), around);
    }
    put(id, vec4<f32>(max(lin, vec3<f32>(0.0)) * k, 1.0));
}

fn or_black(p: vec2<i32>) -> vec4<f32> {
    let there = all(p >= vec2<i32>(0)) && all(p < vec2<i32>(textureDimensions(t0)));
    return select(vec4<f32>(0.0), load(t0, p), there);
}

@compute @workgroup_size(8, 8)
fn rays(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var way = vec2<f32>(A.f0.w, A.f1.x);
    var far = 3e38;
    if A.u0.z == 0u {
        let d = site(id) - A.f0.yz;
        far = length(d);
        way = d / max(far, 1e-3);
    }
    // One step is a pixel along the longer axis, so that samples add up evenly.
    let step = 1.0 / max(max(abs(way.x), abs(way.y)), 1e-3);
    let flat = abs(way.x) >= abs(way.y);
    let n = A.u0.x;
    let last = A.f0.x / (f32(n * n) * step);
    var count = n;
    var stride = 1u;
    if A.u0.y == 1u {
        count = 2u * n - 1u;
        stride = n;
    } else if A.u0.y == 2u {
        stride = n;
    } else if A.u0.y == 3u {
        count = u32(max(ceil(last - 0.5), 0.0));
        stride = n * n;
    }
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    if A.u0.y == 3u {
        total = f32(n - 1u) / f32(2u * n);
        sum = textureLoad(t1, vec2<i32>(id.xy), 0) * total;
    }
    for (var i = 0u; i < count; i++) {
        var weight = 1.0;
        if A.u0.y == 1u {
            weight = 1.0 - abs(f32(i + 1u) - f32(n)) / f32(n);
        } else if A.u0.y == 2u {
            weight = f32(n - 1u - i);
        } else if A.u0.y == 3u {
            let left = max(1.0 - f32(i + 1u) / last, 0.0);
            weight = min(last - 0.5 - f32(i), 1.0);
            if A.f1.y * last > 1.0 { weight *= min(left / A.f1.y, 1.0); }
        }
        total += weight;
        let s = f32(i * stride) * step;
        if s > far { continue; }
        let at = site(id) - way * s - 0.5;
        var a = vec2<i32>(floor(at));
        var next = vec2<i32>(1, 0);
        var t = at.x - floor(at.x);
        if flat {
            a.x = i32(floor(at.x + 0.5));
            next = vec2<i32>(0, 1);
            t = at.y - floor(at.y);
        } else {
            a.y = i32(floor(at.y + 0.5));
        }
        sum += mix(or_black(a), or_black(a + next), t) * weight;
    }
    put(id, sum / max(total, 1e-6));
}

@compute @workgroup_size(8, 8)
fn rays_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0);
    var k = 1.0;
    if A.f0.w > 0.0 { k -= A.f0.w * clouds(vec3<f32>(site(id) / A.f1.x, A.f1.y), 0); }
    let light = soft(t1, id).rgb * A.f0.xyz * k;
    let t = tf(A.u0.x + select(N_TF, N_TL_TF, A.u0.y != 0u));
    put(id, vec4<f32>(encode(t, decode(t, own.rgb) + light), own.a));
}

@compute @workgroup_size(8, 8)
fn sweep(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let size = vec2<f32>(A.size.xy);
    let away = site(id) - A.f0.xy;
    let shift = A.f0.zw;
    let grow = A.f1.x;
    let turn = A.f1.y;
    let rate = grow * grow + turn * turn;
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < A.u0.x; i++) {
        let t = -(A.f1.z + f32(i) * A.f1.w);
        let now = exp(grow * t) * turned(turn * t);
        var way = vec2<f32>(t, 0.0);
        if rate > 1e-8 {
            let d = now - vec2<f32>(1.0, 0.0);
            way = vec2<f32>(d.x * grow + d.y * turn, d.y * grow - d.x * turn) / rate;
        }
        let at = abs(A.f0.xy + times(away, now) + times(shift, way)) % (2.0 * size);
        sum += bilinear(t0, size - abs(size - at));
    }
    put(id, sum / f32(A.u0.x));
}

fn distort_wave(at: f32) -> f32 {
    return A.f0.z * A.f1.y / TAU * sin(TAU * fract(at / A.f1.y - A.f1.z));
}

// Ripples: which way they push, how far, and how steep they are. As in distort.rs.
fn ripple(d: vec2<f32>) -> vec4<f32> {
    let amount = A.f0.z;
    let span = A.f1.y;
    let far = length(d);
    let out = d / max(far, 1e-6);
    let inside = max(1.0 - (far / A.f0.w) * (far / A.f0.w), 0.0);
    let near = inside * inside;
    let way = vec2<f32>(cos(A.f1.x), sin(A.f1.x));
    let p = vec2<f32>(dot(d, way), d.y * way.x - d.x * way.y);
    let parts = f32(max(A.u0.z, 2u));
    var turn = 0.0;
    if far > 1e-9 { turn = parts * atan2(p.y, p.x); }
    var at = far;
    switch A.u1.y {
        case 1u: { at = span * log(1.0 + far / span); }
        case 2u: { at = max(abs(p.x), abs(p.y)); }
        case 3u: { at = far * (0.75 + 0.25 * cos(turn)); }
        case 4u: {
            let steep = sin(TAU * fract(turn / TAU - A.f1.z)) * near;
            return vec4<f32>(-out.y, out.x, amount * far / parts * steep, steep);
        }
        case 5u: {
            let steep = sin(TAU * fract(p.x / span - A.f1.z)) * near;
            return vec4<f32>(way, amount * span / TAU * steep, steep);
        }
        default: {}
    }
    let steep = sin(TAU * fract(at / span - A.f1.z)) * near * min(2.0 * far / span, 1.0);
    return vec4<f32>(out, amount * span / TAU * steep, steep);
}

fn distort_pulled(place: vec2<f32>) -> vec2<f32> {
    let sheet = A.u0.w;
    let end = sheet + A.u1.x;
    if end <= sheet { return place; }
    let flat = vec3<f32>(1.0, place);
    var by = vec2<f32>(dot(p3(sheet), flat), dot(p3(sheet + 3u), flat));
    for (var i = sheet + 6u; i < end; i += 4u) {
        let q = p4(i);
        let d = place - q.xy;
        let far = dot(d, d);
        by += q.zw * far * log(max(far, 1e-12));
    }
    return place + by;
}

fn distort_shine(place: vec2<f32>) -> f32 {
    if A.f1.w <= 0.0 || A.u0.x != 3u { return 0.0; }
    let r = ripple(distort_pulled(place) - A.f0.xy);
    let toward = dot(r.xy, vec2<f32>(-0.5, -0.866)) * r.w * clamp(2.0 * A.f0.z, -1.0, 1.0);
    let k = max(toward, 0.0);
    return A.f1.w * k * k * k * k;
}

fn distort_done(id: vec3<u32>, v: vec4<f32>) {
    let k = distort_shine(site(id) / height());
    put(id, vec4<f32>(mix(v.rgb, vec3<f32>(bitcast<f32>(A.u1.z)), k), v.a));
}

// The place that a pixel shows, both in picture heights. As in distort.rs.
fn distort_source(place: vec2<f32>) -> vec2<f32> {
    let p = distort_pulled(place);
    if A.u0.x == 0u { return p; }
    let center = A.f0.xy;
    let amount = A.f0.z;
    let angle = A.f1.x;
    let d = p - center;
    let far = length(d);
    let inside = max(1.0 - (far / A.f0.w) * (far / A.f0.w), 0.0);
    let near = inside * inside;
    let way = vec2<f32>(cos(angle), sin(angle));
    let aside = vec2<f32>(-way.y, way.x);
    switch A.u0.x {
        case 1u: { return center + d * (1.0 - clamp(amount, -1.0, 0.95) * near); }
        case 2u: {
            let t = amount * TAU * near;
            return center + vec2<f32>(d.x * cos(t) + d.y * sin(t), d.y * cos(t) - d.x * sin(t));
        }
        case 3u: {
            let r = ripple(d);
            return p + r.xy * r.z;
        }
        case 4u: { return p + aside * distort_wave(dot(d, way)); }
        case 5u: { return p - aside * 2.0 * max(dot(d, aside), 0.0); }
        default: {
            let wedge = TAU / f32(A.u0.z);
            let whole = atan2(d.y, d.x) - angle + TAU;
            let turn = whole - wedge * floor(whole / wedge);
            let t = min(turn, wedge - turn) + angle;
            return center + far * vec2<f32>(cos(t), sin(t));
        }
    }
}

fn distort_fetch(at: vec2<f32>, clear: bool) -> vec4<f32> {
    let size = vec2<f32>(A.size.xy);
    var q = clamp(at, vec2<f32>(0.0), size);
    if A.u0.y == 0u { q = size - abs(size - abs(at) % (2.0 * size)); }
    if A.u0.y == 1u { q = at - size * floor(at / size); }
    if A.u0.y == 3u && any(q != at) { return vec4<f32>(0.0); }
    if clear { return sharp(t0, q); }
    return bilinear(t0, q);
}

@compute @workgroup_size(8, 8)
fn distort(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let h = height();
    let s = site(id);
    let at = distort_source(s / h) * h;
    let right = distort_source((s + vec2<f32>(1.0, 0.0)) / h) * h;
    let below = distort_source((s + vec2<f32>(0.0, 1.0)) / h) * h;
    // How many pixels this one covers, so that what gets smaller does not flicker.
    let reach = max(distance(at, right), distance(at, below));
    let n = u32(clamp(ceil(reach - 0.1), 1.0, 8.0));
    if n == 1u { distort_done(id, distort_fetch(at, true)); return; }
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < n; j++) {
        for (var i = 0u; i < n; i++) {
            let o = (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(n) - 0.5;
            sum += distort_fetch(distort_source((s + o) / h) * h, false);
        }
    }
    distort_done(id, sum / f32(n * n));
}

// As in stylize.rs.
@compute @workgroup_size(8, 8)
fn paint(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.x);
    let pace = i32(A.u0.y);
    let size = f32(reach);
    let zeta = 2.0 / size;
    let sn = sin(TAU / 16.0);
    let eta = (zeta + cos(TAU / 16.0)) / (sn * sn);
    var sums: array<vec4<f32>, 8>;
    var squares: array<vec3<f32>, 8>;
    for (var j = -reach; j <= reach; j++) {
        for (var i = -reach; i <= reach; i++) {
            let a = vec2<f32>(f32(i), f32(j)) / size;
            let far = dot(a, a);
            if far > 1.0 { continue; }
            let c = load(t0, vec2<i32>(id.xy) + vec2<i32>(i, j) * pace).rgb;
            let b = vec2<f32>(a.x - a.y, a.x + a.y) * 0.70710678;
            let va = zeta - eta * a * a;
            let vb = zeta - eta * b * b;
            let wa = max(vec4<f32>(a.y + va.x, va.y - a.x, va.x - a.y, a.x + va.y), vec4<f32>(0.0));
            let wb = max(vec4<f32>(b.y + vb.x, vb.y - b.x, vb.x - b.y, b.x + vb.y), vec4<f32>(0.0));
            let even = exp(-3.125 * far) / max(dot(wa, wa) + dot(wb, wb), 1e-9);
            for (var k = 0; k < 4; k++) {
                let u = wa[k] * wa[k] * even;
                let v = wb[k] * wb[k] * even;
                sums[2 * k] += vec4<f32>(c, 1.0) * u;
                sums[2 * k + 1] += vec4<f32>(c, 1.0) * v;
                squares[2 * k] += c * c * u;
                squares[2 * k + 1] += c * c * v;
            }
        }
    }
    var o = vec4<f32>(0.0);
    for (var k = 0; k < 8; k++) {
        let w = max(sums[k].w, 1e-9);
        let mean = sums[k].rgb / w;
        let uneven = 2000.0 * dot(abs(squares[k] / w - mean * mean), vec3<f32>(1.0));
        let share = 1.0 / (1.0 + uneven * uneven * uneven * uneven);
        o += vec4<f32>(mean, 1.0) * share;
    }
    put(id, vec4<f32>(o.rgb / max(o.w, 1e-20), 1.0));
}

@compute @workgroup_size(8, 8)
fn stylize(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let before = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let base = textureLoad(t1, vec2<i32>(id.xy), 0).rgb;
    let at = site(id);
    let apart = max(A.f0.y, 1.0);
    let strength = A.f0.z;
    let angle = A.f1.x;
    let black = A.f1.y;
    let range = A.f1.w - black;
    let l = bilinear(t2, at - vec2<f32>(apart, 0.0)).rgb;
    let r = bilinear(t2, at + vec2<f32>(apart, 0.0)).rgb;
    let u = bilinear(t2, at - vec2<f32>(0.0, apart)).rgb;
    let d = bilinear(t2, at + vec2<f32>(0.0, apart)).rgb;
    let faint = select(strength, 0.5, A.u0.x == 6u);
    let least = 0.2 * (1.0 - faint) * (1.0 - faint) + 0.01;
    let steep = sqrt((r - l) * (r - l) + (d - u) * (d - u));
    let edges = smoothstep(vec3<f32>(least), vec3<f32>(2.5 * least), steep);
    let edge = max(edges.x, max(edges.y, edges.z));
    let colored = A.u0.y != 0u;
    let light = dot(LUMA, base);
    var o = base;
    switch A.u0.x {
        case 1u: {
            var by = 0.0;
            if A.u0.z > 1u {
                let n = f32(A.u0.z);
                let v = max((light - black) / range, 0.0) * n;
                let t = smoothstep(0.35, 0.65, fract(v));
                by = (floor(v) + t) / n * range + black - max(light, black);
            }
            o = black + (base + by - black) * (1.0 - A.f0.w * edge);
        }
        case 2u: { o = black + range * select(vec3<f32>(edge), edges, colored); }
        case 3u: {
            let way = vec2<f32>(cos(angle), -sin(angle)) * apart;
            let by = (1.0 + 7.0 * strength) * (bilinear(t2, at + way) - bilinear(t2, at - way)).rgb;
            o = select(vec3<f32>(A.f1.z + dot(LUMA, by)), base + by, colored);
        }
        case 4u: {
            let dark = 1.0 - clamp((light - black) / range, 0.0, 1.0);
            var paper = 1.0 - edge;
            for (var k = 0; k < 3; k++) {
                let t = angle + f32(k);
                let along = dot(at, vec2<f32>(cos(t), sin(t))) / (4.0 * apart);
                let line = 0.5 + 0.5 * cos(TAU * fract(along));
                let start = 0.35 + 0.18 * f32(k);
                paper *= 1.0 - 0.6 * line * smoothstep(start, start + 0.3, dark);
            }
            let tone = black + range * paper;
            o = select(vec3<f32>(tone), tone + (base - max(base.x, max(base.y, base.z))) * 0.8, colored);
        }
        case 5u: {
            let across = (at.y * cos(angle) - at.x * sin(angle)) / (2.0 * apart);
            let line = 0.5 + 0.5 * cos(TAU * fract(across));
            let hard = 0.5 * (1.0 - strength) + 0.02;
            o = black + (base - black) * (1.0 - smoothstep(0.5 - hard, 0.5 + hard, line));
        }
        case 6u: {
            let q = at / max(0.5 * apart, 1.5);
            let hollow = tv_cloud(q, 77u).x + tv_cloud(q / 3.1, 78u).y;
            let thick = min(0.78 * (1.0 + 0.5 * strength * hollow + 0.6 * A.f0.w * edge), 0.95);
            o = black + range * (1.0 - (1.0 - (base - black) / range) * thick);
        }
        default: {}
    }
    put(id, vec4<f32>(mix(before, o, A.f0.x), 1.0));
}

fn cell_at(grid: vec2<u32>, place: vec2<f32>) -> vec2<i32> {
    let middle = vec2<i32>(grid / 2u);
    let at = (place - A.f0.zw / 2.0) / A.f0.xy;
    if A.u0.x == 0u { return vec2<i32>(floor(at + 0.5)) + middle; }
    var best = vec2<i32>(0);
    var least = 3e38;
    for (var j = i32(floor(at.y)); j <= i32(floor(at.y)) + 1; j++) {
        let aside = 0.5 * f32(j & 1);
        let i = floor(at.x - aside + 0.5);
        let d = vec2<f32>(at.x - aside - i, at.y - f32(j)) * A.f0.xy;
        if dot(d, d) < least {
            least = dot(d, d);
            best = vec2<i32>(i32(i), j) + middle;
        }
    }
    return best;
}

@compute @workgroup_size(8, 8)
fn mosaic_cells(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let grid = A.size.xy;
    let whole = A.f0.zw;
    let cell = vec2<i32>(id.xy) - vec2<i32>(grid / 2u);
    let hexagons = A.u0.x != 0u;
    let aside = select(0.0, 0.5 * f32(cell.y & 1), hexagons);
    let center = whole / 2.0 + (vec2<f32>(cell) + vec2<f32>(aside, 0.0)) * A.f0.xy;
    let reach = vec2<f32>(A.f0.x, select(A.f0.y, A.f0.y * 4.0 / 3.0, hexagons));
    let there = vec2<f32>(textureDimensions(t0));
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var i = 0u; i < 400u; i++) {
        let part = (vec2<f32>(f32(i % 20u), f32(i / 20u)) + 0.5) / 20.0 - 0.5;
        let at = center + part * reach;
        let inside = all(at >= vec2<f32>(0.0)) && all(at < whole);
        if inside && all(cell_at(grid, at) == vec2<i32>(id.xy)) {
            sum += load(t0, vec2<i32>(at / whole * there)).rgb;
            total += 1.0;
        }
    }
    put(id, vec4<f32>(sum / max(total, 1.0), 1.0));
}

@compute @workgroup_size(8, 8)
fn mosaic(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let d = vec2<f32>(f32(i % 2u), f32(i / 2u)) * 0.5 - 0.25;
        sum += load(t0, cell_at(textureDimensions(t0), site(id) + d)) / 4.0;
    }
    put(id, sum);
}

@compute @workgroup_size(8, 8)
fn reflect_light(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let there = vec2<f32>(textureDimensions(t0));
    let away = site(id) / vec2<f32>(A.size.xy) - A.f0.xy;
    var light = vec4<f32>(0.0, 0.0, 0.0, -A.f1.y);
    for (var c = 0u; c < 3u; c++) {
        let size = A.f0.z * (1.0 + 0.05 * A.f1.x * (1.0 - f32(c)));
        let at = A.f0.xy - away / (size * vec2<f32>(A.f0.w, 1.0));
        if all(at >= vec2<f32>(0.0)) && all(at <= vec2<f32>(1.0)) {
            light[c] = bilinear(t0, at * there)[c];
        }
    }
    put(id, light);
}

@compute @workgroup_size(8, 8)
fn add_light(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var sum = soft(t0, id).rgb * A.f0.xyz;
    if A.u0.x != 0u { sum += textureLoad(t1, vec2<i32>(id.xy), 0).rgb; }
    put(id, vec4<f32>(sum, 1.0));
}

@compute @workgroup_size(8, 8)
fn fourier(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let axis = A.u0.x;
    let before = A.u0.z;
    let together = before * A.u0.y;
    let to = id[axis];
    let first = to / together * before + to % before;
    let way = select(-1.0, 1.0, A.u1.x != 0u);
    let size = textureDimensions(t0);
    var sum = vec4<f32>(0.0);
    var place = id.xy;
    place[axis] = first;
    for (var j = 0u; j < A.u0.y; j++) {
        if all(place < size) {
            var v = textureLoad(t0, vec2<i32>(place), 0);
            if A.u1.y != 0u { v.a = 0.0; }
            let turn = A.u1.z + to * j % together * (A.u0.w / together) * 2u;
            sum += v * P[turn] + vec4<f32>(-v.y, v.x, -v.w, v.z) * (way * P[turn + 1u]);
        }
        place[axis] += A.u0.w / A.u0.y;
    }
    put(id, sum);
}

fn turned(a: f32) -> vec2<f32> { return vec2<f32>(cos(a), sin(a)); }
fn times(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

const WAVES: u32 = 48u;

@compute @workgroup_size(8, 8)
fn star_pattern(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let far = select(vec2<f32>(0.0), vec2<f32>(A.size.xy), 2u * id.xy >= A.size.xy);
    let away = vec2<f32>(id.xy) - far;
    let distance = length(away);
    if distance >= A.f0.w {
        put(id, vec4<f32>(0.0));
        return;
    }
    let k = select(away * A.f0.x, vec2<f32>(1e-2, 0.0), distance == 0.0);
    let waves = A.u0.z;
    let start = P[waves];
    let step = P[waves + 4u] - start;
    var sums: array<vec2<f32>, WAVES>;
    for (var e = 0u; e < A.u0.y; e++) {
        let i = A.u0.x + 4u * e;
        let half = vec2<f32>(P[i + 2u], P[i + 3u]);
        let along = abs(dot(k, half));
        let size = 2.0 * (k.x * half.y - k.y * half.x);
        let middle = -dot(k, vec2<f32>(P[i], P[i + 1u]));
        var a = turned(along * start);
        var b = turned(middle * start);
        let da = turned(along * step);
        let db = turned(middle * step);
        for (var w = 0u; w < WAVES; w++) {
            let wave = start + step * f32(w);
            let square = along * along * wave * wave;
            var part = wave * (1.0 - square / 6.0 * (1.0 - square / 20.0));
            if along >= 0.25 { part = a.y / along; }
            sums[w] += size * part * b;
            a = times(a, da);
            b = times(b, db);
        }
    }
    let whole = A.f0.y * dot(k, k);
    var light = vec3<f32>(0.0);
    for (var w = 0u; w < WAVES; w++) {
        let i = waves + 4u * w;
        let part = sums[w] / (whole * P[i]);
        light += dot(part, part) * vec3<f32>(P[i + 1u], P[i + 2u], P[i + 3u]);
    }
    let inside = 1.0 - distance * distance / (A.f0.w * A.f0.w);
    put(id, vec4<f32>(pow(light, vec3<f32>(A.f0.z)) * inside * inside, 0.0));
}

@compute @workgroup_size(8, 8)
fn star_times(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let a = textureLoad(t0, vec2<i32>(id.xy), 0);
    let b = textureLoad(t0, vec2<i32>((A.size.xy - id.xy) % A.size.xy), 0);
    let sum = max(textureLoad(t1, vec2<i32>(0), 0).rgb, vec3<f32>(1e-20));
    let k = textureLoad(t1, vec2<i32>(id.xy), 0).rgb / sum / f32(A.size.x * A.size.y);
    let red = vec2<f32>(a.x + b.x, a.y - b.y) * 0.5;
    let green = vec2<f32>(a.x - b.x, a.y + b.y) * 0.5;
    put(id, vec4<f32>(red * k.r + green * k.g, a.zw * k.b));
}

@compute @workgroup_size(8, 8)
fn flare_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0);
    var light = flare(A.u0.z, site(id), height());
    if A.u0.w != 0u {
        let place = vec2<f32>(P[A.u0.z + FL_PLACE], P[A.u0.z + FL_PLACE + 1u]);
        let size = vec2<f32>(A.size.xy);
        let inside = all(place >= vec2<f32>(0.0)) && all(place <= size);
        let there = bilinear(t1, place * vec2<f32>(textureDimensions(t1)) / size).rgb;
        light *= select(vec3<f32>(0.0), there, inside);
    }
    let t = tf(A.u0.x + select(N_TF, N_TL_TF, A.u0.y != 0u));
    put(id, vec4<f32>(encode(t, decode(t, own.rgb) + light), own.a));
}

@compute @workgroup_size(8, 8)
fn finish_node(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let b = A.u0.x;
    let x = textureLoad(t0, p, 0).rgb;
    var matte = -1.0;
    var linked = 1.0;
    if A.u0.y != 0u { matte = max(textureLoad(t2, p, 0).x, 0.0); }
    if A.u0.z != 0u { linked = textureLoad(t3, p, 0).a; }
    let k = key(b, to_node_space(b, x), site(id), height(), matte, linked);
    let o = finish(b, textureLoad(t1, p, 0).rgb, site(id), height());
    if A.u0.w != 0u { put(id, vec4<f32>(o, k)); return; }
    put(id, vec4<f32>(join(b, x, o, k), k));
}

@compute @workgroup_size(8, 8)
fn parallel(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let changed = textureLoad(t1, p, 0).rgb - textureLoad(t2, p, 0).rgb;
    put(id, vec4<f32>(textureLoad(t0, p, 0).rgb + changed, 1.0));
}

@compute @workgroup_size(8, 8)
fn layer(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let base = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let top = textureLoad(t1, vec2<i32>(id.xy), 0);
    put(id, vec4<f32>(mix(base, blend(A.u0.x, base, top.rgb), top.a), 1.0));
}

@compute @workgroup_size(8, 8)
fn combine(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    put(id, vec4<f32>(textureLoad(t0, p, 0).r, textureLoad(t1, p, 0).g, textureLoad(t2, p, 0).b, 1.0));
}

@compute @workgroup_size(8, 8)
fn key_mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let a = textureLoad(t0, vec2<i32>(id.xy), 0);
    let b = adjust_key(textureLoad(t1, vec2<i32>(id.xy), 0).a, A.f0.xyz);
    var k = a.a * b;
    if A.u0.x == 1u { k = clamp(join_masks(a.a, b), 0.0, 1.0); }
    if A.u0.x == 2u { k = clamp(join_masks(join_masks(a.a, 0.0), b), 0.0, 1.0); }
    if A.u0.x == 3u { k = clamp(limit_mask(a.a, b), 0.0, 1.0); }
    if A.u0.x == 4u { k = clamp(join_masks(join_masks(b, 0.0), a.a), 0.0, 1.0); }
    put(id, vec4<f32>(a.rgb, k));
}

// ── Object masks ────────────────────────────────────────────────────────────

const MASK_SIZE: i32 = 256;
const DEPTH_SIZE: i32 = 512;

fn on_outline(at: vec2<f32>) -> vec2<f32> {
    let s = vec3<f32>(at, 1.0);
    return vec2<f32>(dot(A.f0.xyz, s), dot(vec3<f32>(A.f0.w, A.f1.xy), s));
}

fn off_source(at: vec2<f32>) -> bool {
    return any(at < vec2<f32>(0.0)) || any(at > vec2<f32>(f32(MASK_SIZE)));
}

fn outline_cell(at: vec2<i32>) -> f32 {
    let c = clamp(at, vec2<i32>(0), vec2<i32>(MASK_SIZE - 1));
    return P[A.u0.x + u32(c.y * MASK_SIZE + c.x)];
}

fn outline(at: vec2<f32>) -> f32 {
    let p = at - 0.5;
    let i = floor(p);
    let t = p - i;
    let c = vec2<i32>(i);
    return mix(
        mix(outline_cell(c), outline_cell(c + vec2<i32>(1, 0)), t.x),
        mix(outline_cell(c + vec2<i32>(0, 1)), outline_cell(c + vec2<i32>(1, 1)), t.x),
        t.y,
    );
}

// See `reaches_border` in `cpu.rs`.
fn reaches_border(p: vec2<i32>) -> bool {
    let at = on_outline(vec2<f32>(p) + 0.5);
    let inner = clamp(at, vec2<f32>(3.5), vec2<f32>(f32(MASK_SIZE) - 3.5));
    if all(inner == at) || off_source(at) || outline(inner) <= 0.5 { return false; }
    let by = inner - at;
    let m = vec4<f32>(A.f0.x, A.f0.y, A.f0.w, A.f1.x);
    let step = vec2<f32>(m.w * by.x - m.y * by.y, m.x * by.y - m.z * by.x) / (m.x * m.w - m.y * m.z);
    let there = vec2<i32>(floor(vec2<f32>(p) + step + 0.5));
    let apart = abs(load(t0, p).rgb - load(t0, there).rgb);
    return apart.r + apart.g + apart.b < 0.15;
}

@compute @workgroup_size(8, 8)
fn object_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    if reaches_border(vec2<i32>(id.xy)) { put(id, vec4<f32>(1.0)); return; }
    let block = A.u0.y;
    var sum = 0.0;
    for (var j = 0u; j < block; j++) {
        for (var i = 0u; i < block; i++) {
            let at = vec2<f32>(id.xy) + (vec2<f32>(vec2<u32>(i, j)) + 0.5) / f32(block);
            if outline(on_outline(at)) > 0.5 { sum += 1.0; }
        }
    }
    put(id, vec4<f32>(sum / f32(block * block)));
}

// The three below are explained in cpu.rs.
const SURE: f32 = 0.95;

@compute @workgroup_size(8, 8)
fn object_sides(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let within = textureLoad(t1, vec2<i32>(id.xy), 0).x;
    var side = 0.0;
    if !off_source(on_outline(site(id))) {
        side = f32(within > SURE) - f32(within < 1.0 - SURE);
    }
    put(id, vec4<f32>(textureLoad(t0, vec2<i32>(id.xy), 0).rgb, side));
}

@compute @workgroup_size(8, 8)
fn object_solve(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let on = textureLoad(t0, p, 0);
    let off = textureLoad(t1, p, 0);
    let squares = textureLoad(t2, p, 0);
    let within = squares.a;
    let a = on.rgb / (on.a + 1e-5);
    let b = off.rgb / (off.a + 1e-5);
    let whole = on.a + off.a + 1e-5;
    let own = (squares.rgb - on.a * a * a - off.a * b * b) / whole;
    let mixed = (textureLoad(t3, p, 0).rgb - on.a * a.rrg * a.gbb - off.a * b.rrg * b.gbb) / whole;
    let d = a - b;
    let toward = least_squares(max(own, vec3<f32>(0.0)) + 1e-4, mixed, d, 1e-4);
    let apart = max(dot(toward, d), 1e-6);
    let trust = ramp(1.0, 9.0, apart) * min(min(on.a, off.a) * 50.0, 1.0);
    let fit = (0.4 * (2.0 * within - 1.0) - dot(toward, b) / apart - 0.1) / 0.8;
    let sure_on = ramp(SURE - 0.06, SURE, within);
    let sure_off = ramp(SURE - 0.06, SURE, 1.0 - within);
    let open = (1.0 - sure_on) * (1.0 - sure_off);
    let k = outline(on_outline(site(id)));
    put(id, vec4<f32>(toward / apart / 0.8 * trust * open, mix(k, fit, trust) * open + sure_on));
}

@compute @workgroup_size(8, 8)
fn object_fit(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    if off_source(on_outline(site(id))) { put(id, vec4<f32>(0.0)); return; }
    let fit = soft(t1, id);
    let k = dot(fit.rgb, textureLoad(t0, vec2<i32>(id.xy), 0).rgb) + fit.a;
    put(id, vec4<f32>(clamp(k, 0.0, 1.0)));
}

// What holds on to the object, see `strand_grid` and the two after it in `cpu.rs`.
@compute @workgroup_size(8, 8)
fn strand_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let block = A.u0.x;
    let first = id.xy * block;
    let end = min(first + block, textureDimensions(t1));
    var sure = 0.0;
    var most = 0.0;
    for (var j = first.y; j < end.y; j++) {
        for (var i = first.x; i < end.x; i++) {
            let k = textureLoad(t0, vec2<u32>(i, j), 0).x;
            sure = max(sure, k);
            most = max(max(most, textureLoad(t1, vec2<u32>(i, j), 0).x), ramp(0.4, 0.6, k));
        }
    }
    put(id, vec4<f32>(min(most, ramp(0.4, 0.6, sure)), most, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn strand_reach(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    var ways = array<vec2<i32>, 8>(
        vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1),
        vec2<i32>(-1, 0), vec2<i32>(0, -1), vec2<i32>(-1, -1), vec2<i32>(-1, 1),
    );
    let p = vec2<i32>(id.xy);
    let here = textureLoad(t0, p, 0).xy;
    var reached = here.x;
    for (var w = 0; w < 8; w++) {
        var way = here.y;
        for (var n = 1; n <= i32(A.u0.x); n++) {
            if way <= reached { break; }
            let there = load(t0, p + ways[w] * n).xy;
            reached = max(reached, min(way, there.x));
            way = min(way, there.y);
        }
    }
    put(id, vec4<f32>(reached, here.y, 0.0, 0.0));
}

fn strand_around(p: vec2<i32>) -> f32 {
    var most = 0.0;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) { most = max(most, load(t2, p + vec2<i32>(i, j)).x); }
    }
    return most;
}

@compute @workgroup_size(8, 8)
fn strand_keep(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let before = textureLoad(t0, p, 0).x;
    let after = textureLoad(t1, p, 0).x;
    if after <= before { put(id, vec4<f32>(after)); return; }
    let size = vec2<f32>(textureDimensions(t2));
    let at = (vec2<f32>(id.xy) + 0.5) * size / vec2<f32>(textureDimensions(t1)) - 0.5;
    let i = vec2<i32>(floor(at));
    let t = at - floor(at);
    let above = mix(strand_around(i), strand_around(i + vec2<i32>(1, 0)), t.x);
    let below = mix(strand_around(i + vec2<i32>(0, 1)), strand_around(i + vec2<i32>(1, 1)), t.x);
    let near = ramp(0.1, 0.3, mix(above, below, t.y));
    put(id, vec4<f32>(before + (after - before) * near));
}

@compute @workgroup_size(8, 8)
fn fit_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let s = vec3<f32>(site(id), 1.0);
    let at = vec2<f32>(dot(A.f0.xyz, s), dot(vec3<f32>(A.f0.w, A.f1.xy), s));
    if any(at < vec2<f32>(0.0)) || any(at > vec2<f32>(f32(DEPTH_SIZE))) {
        put(id, vec4<f32>(0.0));
        return;
    }
    let p = at - 0.5;
    let center = vec2<i32>(round(p));
    var total = 0.0;
    var squares = 0.0;
    var mean = vec3<f32>(0.0);
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let cell = center + vec2<i32>(i, j);
            let d = vec2<f32>(cell) - p;
            let w = exp(-0.5 * dot(d, d));
            let g = load(t1, cell).rgb;
            total += w;
            squares += w * dot(g, g);
            mean += w * g;
        }
    }
    mean /= total;
    let spread = max(squares / total - dot(mean, mean), 0.0);
    // Film grain must not decide between two cells.
    var here = vec3<f32>(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) { here += load(t0, vec2<i32>(id.xy) + vec2<i32>(i, j)).rgb / 9.0; }
    }
    var sum = 0.0;
    var weight = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let cell = center + vec2<i32>(i, j);
            let d = vec2<f32>(cell) - p;
            let g = load(t1, cell).rgb - here;
            let unlike = 1.0 + dot(g, g) / (0.1 * spread + 1e-5);
            let w = exp(-0.5 * dot(d, d)) / (unlike * unlike);
            let c = clamp(cell, vec2<i32>(0), vec2<i32>(DEPTH_SIZE - 1));
            sum += w * P[A.u0.x + u32(c.y * DEPTH_SIZE + c.x)];
            weight += w;
        }
    }
    put(id, vec4<f32>(sum / weight));
}

@compute @workgroup_size(8, 8)
fn depth_range(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let d = textureLoad(t0, vec2<i32>(id.xy), 0).x;
    let r = A.f0;
    var k = 1.0;
    if r.x > 0.0 { k = ramp(r.x - r.z, r.x, d); }
    if r.y < 1.0 { k *= 1.0 - ramp(r.y, r.y + r.w, d); }
    put(id, vec4<f32>(k));
}

// The gentler side, unless it is too steep for a surface.
fn lean(before: f32, here: f32, after: f32) -> f32 {
    let a = here - before;
    let b = after - here;
    let s = select(b, a, abs(a) < abs(b)) * A.f0.x * height() / f32(A.u0.x);
    let k = s / 1.5;
    return s / (1.0 + k * k * k * k);
}

@compute @workgroup_size(8, 8)
fn find_slope(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let r = i32(A.u0.x);
    let here = load(t0, p).x;
    put(id, vec4<f32>(
        lean(load(t0, p - vec2<i32>(r, 0)).x, here, load(t0, p + vec2<i32>(r, 0)).x),
        lean(load(t0, p - vec2<i32>(0, r)).x, here, load(t0, p + vec2<i32>(0, r)).x),
        here * A.f0.x,
        1.0,
    ));
}

// Direction and strength are computed as in `relight` of cpu.rs.
@compute @workgroup_size(8, 8)
fn relight(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let b = A.u0.x;
    let light = p3(b + L_FROM);
    let color = p3(b + L_COLOR);
    let rest = p3(b + L_AMBIENT);
    let k = vec2<f32>(textureDimensions(t1)) / vec2<f32>(A.size.xy);
    let at = site(id) * k;
    let slope = bilinear(t1, at);
    let n = normalize(vec3<f32>(-slope.xy, 1.0));
    var to = light;
    var strength = 1.0;
    if rest.y > 0.0 {
        to = light - vec3<f32>(site(id) / height(), slope.z);
        strength = 1.0 / (1.0 + dot(to, to) / (rest.y * rest.y));
    }
    to /= max(length(to), 1e-6);
    let between = to + vec3<f32>(0.0, 0.0, 1.0);
    let falls = max(dot(n, to), 0.0) * strength;
    let gleam = pow(max(dot(n, between / max(length(between), 1e-6)), 0.0), 32.0) * strength * rest.z * 0.18;
    let t = tf(b + L_TF);
    let lin = decode(t, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    put(id, vec4<f32>(encode(t, lin * (rest.x + color * falls) + color * gleam), 1.0));
}

@compute @workgroup_size(8, 8)
fn object_key(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let a = textureLoad(t0, vec2<i32>(id.xy), 0);
    var k = textureLoad(t1, vec2<i32>(id.xy), 0).x;
    if A.u0.x != 0u { k = 1.0 - k; }
    if A.u0.y != 0u { k *= a.a; }
    put(id, vec4<f32>(a.rgb, k));
}

@compute @workgroup_size(8, 8)
fn matte_key(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let a = textureLoad(t0, vec2<i32>(id.xy), 0);
    let m = textureLoad(t1, vec2<i32>(id.xy), 0);
    var k = dot(LUMA, m.rgb);
    if A.u0.x != 0u { k = m[A.u0.x - 1u]; }
    k = clamp(k, 0.0, 1.0);
    if A.u0.y != 0u { k = 1.0 - k; }
    if A.u0.z != 0u { k *= a.a; }
    put(id, vec4<f32>(a.rgb, k));
}

// ── Temporal noise reduction ────────────────────────────────────────────────

// Gives up once the cost is above `enough`, since only lower ones matter.
fn block_cost(p: vec2<i32>, v: vec2<i32>, last: vec2<i32>, enough: f32) -> f32 {
    var sum = 0.0;
    for (var j = -2; j <= 2 && sum <= enough * 25.0; j++) {
        for (var i = -2; i <= 2; i++) {
            let o = p + vec2<i32>(i, j);
            let a = textureLoad(t0, clamp(o, vec2<i32>(0), last), 0).rgb;
            let b = textureLoad(t1, clamp(o + v, vec2<i32>(0), last), 0).rgb;
            sum += abs(dot(LUMA, a) - dot(LUMA, b));
        }
    }
    return sum / 25.0;
}

fn vertex(before: f32, best: f32, after: f32) -> f32 {
    let curve = before - 2.0 * best + after;
    if curve < 1e-9 { return 0.0; }
    return clamp(0.5 * (before - after) / curve, -0.5, 0.5);
}

const NEAR: i32 = 3;
const FAR: i32 = 6;

@compute @workgroup_size(8, 8)
fn motion(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let last = vec2<i32>(textureDimensions(t0)) - 1;
    let whole = 1e30;
    let still = block_cost(p, vec2<i32>(0), last, whole);
    var best = vec2<i32>(0);
    var lowest = still;
    var reach = NEAR;
    if A.u0.x != 0u {
        reach = 1;
        var around = array<vec2<i32>, 5>(vec2<i32>(0, 0), vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1));
        for (var n = 0; n < 5; n++) {
            let v = vec2<i32>(floor(load(t2, p / 2 + around[n]).xy * 2.0 + 0.5));
            if all(v == best) { continue; }
            let k = block_cost(p, v, last, lowest);
            if k < lowest { best = v; lowest = k; }
        }
    }
    let base = best;
    for (var j = -reach; j <= reach; j++) {
        for (var i = -reach; i <= reach; i++) {
            let v = base + vec2<i32>(i, j);
            if i == 0 && j == 0 { continue; }
            let k = block_cost(p, v, last, lowest);
            if k < lowest { best = v; lowest = k; }
        }
    }
    if A.u0.x == 0u && A.u0.y != 0u {
        let near = lowest * 0.5;
        for (var j = -FAR; j <= FAR; j++) {
            for (var i = -FAR; i <= FAR; i++) {
                if max(abs(i), abs(j)) <= NEAR { continue; }
                let v = vec2<i32>(i, j);
                let k = block_cost(p, v, last, min(lowest, near));
                if k < lowest && k < near { best = v; lowest = k; }
            }
        }
    }
    if still <= lowest * 1.15 + 1e-5 {
        put(id, vec4<f32>(0.0, 0.0, still, 1.0));
        return;
    }
    let dx = vec2<i32>(1, 0);
    let dy = vec2<i32>(0, 1);
    let sub = vec2<f32>(
        vertex(block_cost(p, best - dx, last, whole), lowest, block_cost(p, best + dx, last, whole)),
        vertex(block_cost(p, best - dy, last, whole), lowest, block_cost(p, best + dy, last, whole)),
    );
    put(id, vec4<f32>(vec2<f32>(best) + sub, lowest, 1.0));
}

fn luma_chroma(c: vec4<f32>) -> vec3<f32> {
    let y = dot(LUMA, c.rgb);
    return vec3<f32>(y, c.r - y, c.b - y);
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var v = vec2<f32>(0.0);
    if A.u0.x != 0u { v = load(t3, p / i32(A.u0.y)).xy * f32(A.u0.y); }
    // Nine interpolated samples one pixel apart share these sixteen.
    let at = site(id) + v - 0.5;
    let corner = vec2<i32>(floor(at)) - 1;
    let f = fract(at);
    let last = vec2<i32>(textureDimensions(t1)) - 1;
    var theirs: array<vec3<f32>, 16>;
    for (var k = 0; k < 16; k++) {
        theirs[k] = luma_chroma(textureLoad(t2, clamp(corner + vec2<i32>(k & 3, k >> 2u), vec2<i32>(0), last), 0));
    }
    var d = vec2<f32>(0.0);
    var b = vec3<f32>(0.0);
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            let k = j * 4 + i;
            let c = mix(mix(theirs[k], theirs[k + 1], f.x), mix(theirs[k + 4], theirs[k + 5], f.x), f.y);
            if i == 1 && j == 1 { b = c; }
            let e = luma_chroma(textureLoad(t1, clamp(p + vec2<i32>(i, j) - 1, vec2<i32>(0), last), 0)) - c;
            d += vec2<f32>(e.x * e.x, e.y * e.y + e.z * e.z);
        }
    }
    let w = exp(-d / 9.0 / max(A.f0.xy * A.f0.xy, vec2<f32>(1e-10)));
    let center = textureLoad(t1, p, 0);
    let a = luma_chroma(center);
    let l = mix(a.x, b.x, w.x);
    let c = mix(a.yz, b.yz, w.y);
    let g = -(LUMA.r * c.x + LUMA.b * c.y) / LUMA.g;
    let sum = textureLoad(t0, p, 0).rgb + l + vec3<f32>(c.x, g, c.y);
    put(id, vec4<f32>(sum * A.f0.z, center.a));
}

// ── Dirt removal ────────────────────────────────────────────────────────────

@compute @workgroup_size(8, 8)
fn fastest(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let reach = i32(A.u0.y);
    var best = vec4<f32>(0.0);
    var most = 0.0;
    for (var i = -reach; i <= reach; i++) {
        let v = load(t0, vec2<i32>(id.xy) + axis() * i);
        let k = dot(v.xy, v.xy);
        if k > most { best = v; most = k; }
    }
    put(id, best);
}

fn path(field: texture_2d<f32>, at: vec2<f32>) -> vec2<f32> {
    let scale = f32(A.u0.y);
    let v = bilinear(field, at / scale).xy * scale * A.f0.x;
    return v * min(A.f0.y / max(length(v), 1e-6), 1.0);
}

@compute @workgroup_size(8, 8)
fn motion_blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0);
    let at = site(id);
    let widest = path(t2, at);
    let far = length(widest);
    if far < 0.5 { put(id, own); return; }
    let mine = path(t1, at);
    let timeline = tf(A.u0.x + N_TL_TF);
    let n = clamp(i32(ceil(far)) * 2, 8, 64);
    var base = vec3<f32>(0.0);
    var over = vec3<f32>(0.0);
    var covered = 0.0;
    for (var i = 0; i < n; i++) {
        let t = (f32(i) + 0.5) / f32(n) * 2.0 - 1.0;
        base += decode(timeline, bilinear(t0, at + mine * t).rgb);
        let there = at + widest * t;
        let v = path(t1, there);
        let arrives = clamp(length(v) - far * abs(t) + 1.0, 0.0, 1.0);
        let differs = clamp(length(v - mine) / far * 4.0 - 1.0, 0.0, 1.0);
        let k = arrives * differs;
        if k > 0.0 {
            over += decode(timeline, bilinear(t0, there).rgb) * k;
            covered += k;
        }
    }
    let sum = (base * (1.0 - covered / f32(n)) + over) / f32(n);
    put(id, vec4<f32>(encode(timeline, sum), own.a));
}

// How far a point is outside of a rectangle with round corners. See `gate.rs`.
fn off_opening(at: vec2<f32>, opening: vec2<f32>, radius: f32) -> f32 {
    let d = abs(at) - opening + radius;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - radius;
}

@compute @workgroup_size(8, 8)
fn gate_fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let middle = vec2<f32>(A.size.xy) * 0.5;
    let most = max(A.f0.yz - 0.5, vec2<f32>(0.0));
    put(id, bilinear(t0, middle + clamp((site(id) - middle) / A.f0.x, -most, most)));
}

@compute @workgroup_size(8, 8)
fn gate(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let space = tf(A.u0.x + N_TF);
    let b = A.u0.y;
    let p = vec2<i32>(id.xy);
    let middle = vec2<f32>(A.size.xy) * 0.5;
    let at = site(id) - middle;
    let opening = vec2<f32>(P[b], P[b + 1u]);
    let radius = P[b + 2u];
    let front = decode(space, bilinear(t0, middle + at / P[b + 4u]).rgb);
    let color = vec3<f32>(P[b + 10u], P[b + 11u], P[b + 12u]);
    var back = decode(space, textureLoad(t1, p, 0).rgb);
    back += (color - back) * P[b + 5u];
    let shade = vec2<f32>(P[b + 7u], P[b + 8u]);
    let deep = clamp(0.5 - off_opening(at - shade, opening, radius) / max(P[b + 9u], 1.0), 0.0, 1.0);
    back *= 1.0 - P[b + 6u] * deep * deep * (3.0 - 2.0 * deep);
    let there = clamp(0.5 - off_opening(at, opening, radius) / max(P[b + 3u], 1.0), 0.0, 1.0);
    let out = encode(space, back + (front - back) * there);
    put(id, vec4<f32>(out, textureLoad(t0, p, 0).a));
}

@compute @workgroup_size(8, 8)
fn prism(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let space = tf(A.u0.x + N_TF);
    let n = max(A.u0.y, 1u);
    let center = A.f0.xy;
    let at = site(id) - center;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < n; i++) {
        let along = (f32(i) + 0.5) / f32(n) * 2.0 - 1.0;
        for (var c = 0; c < 3; c++) {
            let larger = 1.0 + f32(c - 1) * A.f0.z + along * A.f0.w;
            sum[c] += decode(space, bilinear(t0, center + at / larger).rgb)[c];
        }
    }
    put(id, vec4<f32>(encode(space, sum / f32(n)), textureLoad(t0, vec2<i32>(id.xy), 0).a));
}

// Another sky. See `sky.rs`.
fn sky_place(id: vec3<u32>) -> vec2<f32> {
    let at = apply(A.u0.x + SKY_PLACE, vec3<f32>(site(id), 1.0));
    return at.xy / max(at.z, 1e-3);
}

@compute @workgroup_size(8, 8)
fn sky_picture(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let at = sky_place(id);
    let size = vec2<f32>(textureDimensions(t0));
    let n = clamp(i32(ceil(A.f0.x)), 1, 16);
    var sum = vec3<f32>(0.0);
    for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
            let off = ((vec2<f32>(f32(i), f32(j)) + 0.5) / f32(n) - 0.5) * A.f0.x;
            var p = at + off;
            p -= floor(p / (2.0 * size)) * 2.0 * size;
            p = min(p, 2.0 * size - p);
            if A.f0.x <= 1.0 { sum += sharp(t0, p).rgb; } else { sum += bilinear(t0, p).rgb; }
        }
    }
    put(id, vec4<f32>(input_transform(A.u0.y, sum / f32(n * n)), 1.0));
}

fn cloud_thickness(start: vec2<f32>, time: f32, detail: f32, step: f32, layers: i32) -> f32 {
    var at = start;
    var sum = 0.0;
    var whole = 0.0;
    var share = 1.0;
    var size = 1.0;
    for (var i = 0; i < 6; i++) {
        if i < layers {
            let seen = clamp(2.0 - 4.0 * step * size, 0.0, 1.0);
            let p = vec3<f32>(at, time * (1.0 + 0.5 * f32(i)));
            sum += share * seen * cloud_layer(p, 0, u32(i) * 0x9e3779b9u);
        }
        whole += share;
        share *= detail;
        size *= 2.0;
        at = 2.0 * vec2<f32>(0.8 * at.x - 0.6 * at.y, 0.6 * at.x + 0.8 * at.y) + vec2<f32>(17.0, 31.0);
    }
    return 0.5 + 1.6 * sum / whole;
}

fn on_clouds(b: u32, at: vec2<f32>) -> vec2<f32> {
    let k = 1.0 / (max(P[b + SKY_HORIZON] - at.y, 0.0) + 0.15);
    let size = P[b + SKY_CLOUD_SIZE];
    return vec2<f32>(at.x * k / (size * P[b + SKY_STRETCH]), k / size);
}

@compute @workgroup_size(8, 8)
fn sky_draw(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let b = A.u0.x;
    let at = sky_place(id);
    let up = P[b + SKY_HORIZON] - at.y;
    let high = max(up, 0.0);
    let far = exp(-high / max(P[b + SKY_HAZE], 0.01));
    let low = p3(b + SKY_NEAR_HORIZON);
    var light = mix(p3(b + SKY_ZENITH), low, far);

    let sun = vec2<f32>(P[b + SKY_SUN_AT], P[b + SKY_SUN_AT + 1u]);
    let radius = P[b + SKY_SUN_SIZE];
    let away = length(at - sun);
    let near = away / (3.0 * radius);
    let glare = P[b + SKY_GLARE] / (1.0 + near * near);
    light += p3(b + SKY_SUN_COLOR) * P[b + SKY_SUN] * (1.0 - ramp(0.9 * radius, 1.1 * radius, away) + glare);

    if P[b + SKY_CLOUDS] > 0.0 && up > 0.0 {
        let size = P[b + SKY_CLOUD_SIZE];
        var here = on_clouds(b, at);
        var way = on_clouds(b, sun) - here;
        way *= 0.3 / max(length(way), 1e-3);
        here.x += P[b + SKY_DRIFT];
        let time = P[b + SKY_TIME];
        let detail = P[b + SKY_DETAIL];
        let step = P[b + SKY_PIXEL] / ((high + 0.15) * (high + 0.15) * size);
        let thick = cloud_thickness(here, time, detail, step, 6);
        let toward = cloud_thickness(here + way, time, detail, step, 4);
        let least = 0.88 - 0.88 * P[b + SKY_COVER];
        let fade = 0.02 + 0.3 * P[b + SKY_SOFT];
        let lit = clamp(0.6 + 2.5 * (thick - toward), 0.0, 1.0);
        let shade = mix(0.35, 1.0, lit) * (1.0 - 0.35 * ramp(0.0, 0.35, thick - least));
        let there = ramp(least - fade, least + fade, thick) * min(high * 12.0, 1.0);
        let cloud = mix(p3(b + SKY_CLOUD_COLOR) * shade, low, far * far);
        light = mix(light, cloud, there * P[b + SKY_CLOUDS]);
    }
    put(id, vec4<f32>(encode(tf(A.u0.y + N_TL_TF), light), 1.0));
}

@compute @workgroup_size(8, 8)
fn sky_share(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let light = decode(tf(A.u0.x + N_TL_TF), textureLoad(t0, p, 0).rgb);
    let k = clamp(textureLoad(t1, p, 0).a, 0.0, 1.0);
    let weight = ramp(0.7, 0.98, k) / (1.0 + max(max(light.r, light.g), max(light.b, 0.0)));
    put(id, vec4<f32>(light, 1.0) * weight);
}

@compute @workgroup_size(8, 8)
fn sky_gaps(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var sky = textureLoad(t1, p, 0);
    let old = soft(t2, id);
    if old.a >= 1e-6 {
        let light = decode(tf(A.u0.x + N_TL_TF), textureLoad(t0, p, 0).rgb);
        let apart = abs(light / max(old.rgb / old.a, vec3<f32>(1e-4)) - 1.0);
        let same = 1.0 - ramp(0.06, 0.3, max(max(apart.r, apart.g), apart.b));
        sky.a = max(sky.a, same * ramp(0.02, 0.1, soft(t3, id).a));
    }
    put(id, sky);
}

fn sky_change(before: vec4<f32>, after: vec4<f32>) -> vec3<f32> {
    if before.a < 1e-6 || after.a < 1e-6 { return vec3<f32>(1.0); }
    let old = max(before.rgb / before.a, vec3<f32>(1e-4));
    let new_light = max(after.rgb / after.a, vec3<f32>(1e-4));
    let whole = clamp(max(dot(LUMA, new_light), 1e-4) / max(dot(LUMA, old), 1e-4), 0.0625, 16.0);
    let each = clamp(new_light / old / whole, vec3<f32>(0.25), vec3<f32>(4.0));
    return pow(each, vec3<f32>(A.f0.x)) * pow(whole, A.f0.y);
}

@compute @workgroup_size(8, 8)
fn sky_gain(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let before = textureLoad(t0, vec2<i32>(0), 0);
    let after = textureLoad(t1, vec2<i32>(0), 0);
    let far = sky_change(before, after);
    if A.f0.z <= 0.0 { put(id, vec4<f32>(far, 1.0)); return; }
    let near = sky_change(
        textureLoad(t2, p, 0) + 0.02 * before,
        textureLoad(t3, p, 0) + 0.02 * after,
    );
    put(id, vec4<f32>(pow(far, vec3<f32>(1.0 - A.f0.z)) * pow(near, vec3<f32>(A.f0.z)), 1.0));
}

@compute @workgroup_size(8, 8)
fn sky_join(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let b = A.u0.x;
    let timeline = tf(b + N_TL_TF);
    let signal = textureLoad(t0, p, 0).rgb;
    let sky = textureLoad(t1, p, 0);
    let shares = join_shares(b, sky.a);
    let over = decode(timeline, join_top(b, signal, sky.rgb));
    let old = soft(t2, id);
    var front = decode(timeline, signal);
    if old.a > 1e-6 {
        let k = clamp(sky.a, 0.0, 1.0);
        let clean = (front - k * old.rgb / old.a) / max(1.0 - k, 1e-3);
        let dark = max(front, vec3<f32>(0.0));
        front = select(front, mix(front, clamp(clean, vec3<f32>(0.0), dark), A.f0.x), front > vec3<f32>(0.0));
    }
    if A.u0.y != 0u { front *= soft(t3, id).rgb; }
    put(id, vec4<f32>(encode(timeline, front * (1.0 - shares) + over * shares), sky.a));
}

// Detail of the picture before the grade. See `detail.rs`.
@compute @workgroup_size(8, 8)
fn detail_stat(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let step = A.u0.z;
    let count = (A.u0.y + step - 1u) / step;
    var sum = vec3<f32>(0.0);
    for (var j = 0u; j < count; j++) {
        for (var i = 0u; i < count; i++) {
            let p = vec2<i32>(id.xy * A.u0.y + vec2<u32>(i, j) * step);
            switch A.u0.x {
                case 0u: { sum += load(t0, p).rgb; }
                case 1u: { sum += load(t1, p).rgb; }
                case 2u: { sum += load(t0, p).rgb * load(t1, p).rgb; }
                default: { let b = load(t1, p).rgb; sum += b * b; }
            }
        }
    }
    put(id, vec4<f32>(sum / f32(count * count), 1.0));
}

@compute @workgroup_size(8, 8)
fn detail_fit(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let a = textureLoad(t0, p, 0).rgb;
    let b = textureLoad(t1, p, 0).rgb;
    let spread = max(textureLoad(t3, p, 0).rgb - b * b, vec3<f32>(0.0));
    let k = (textureLoad(t2, p, 0).rgb - a * b + 1e-9) / (spread + 1e-9);
    let all = dot(LUMA, spread);
    put(id, vec4<f32>(clamp(k, vec3<f32>(0.0), vec3<f32>(4.0)), all / (all + 1e-6)));
}

@compute @workgroup_size(8, 8)
fn detail_best(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let near = textureLoad(t0, vec2<i32>(id.xy), 0);
    let wide = soft(t1, id);
    let full = soft(t2, id);
    let large = mix(mix(vec3<f32>(1.0), wide.rgb, wide.a), near.rgb, near.a);
    let share = full.rgb / max(large, vec3<f32>(1e-3));
    let whole = full.a * vec3<f32>(ramp(0.45, 0.7, share.r), ramp(0.45, 0.7, share.g), ramp(0.45, 0.7, share.b));
    put(id, vec4<f32>(mix(large, full.rgb, whole), 1.0));
}

@compute @workgroup_size(8, 8)
fn detail_from(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    put(id, vec4<f32>((own - soft(t1, id).rgb) * soft(t2, id).rgb, 1.0));
}

@compute @workgroup_size(8, 8)
fn detail_lack(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let own = textureLoad(t0, p, 0).rgb - soft(t1, id).rgb;
    let d = textureLoad(t2, p, 0).rgb - (1.0 - A.f0.x) * own;
    let light = dot(LUMA, d);
    put(id, vec4<f32>(d, light * light));
}

@compute @workgroup_size(8, 8)
fn detail_add(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0);
    let d = textureLoad(t1, vec2<i32>(id.xy), 0).rgb;
    let strong = max(soft(t2, id).a, 0.0) + 1e-12;
    let light = dot(LUMA, d);
    let k = A.f0.x * strong / (strong + A.f0.z * A.f0.z);
    put(id, vec4<f32>(own.rgb + k * (light + A.f0.y * (d - light)), own.a));
}

// What JPEG compression leaves. See `jpeg.rs`.
fn jpeg_wave(k: u32, n: u32) -> f32 {
    let scale = select(0.5, 0.35355339, k == 0u);
    return scale * cos(f32((2u * n + 1u) * k) * TAU / 32.0);
}

fn jpeg_levels(v: vec3<f32>) -> vec3<f32> {
    let c = (v - A.f0.x) / (A.f0.y - A.f0.x) * 255.0;
    let y = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    return vec3<f32>(y - 128.0, (c.b - y) / 1.772, (c.r - y) / 1.402);
}

@compute @workgroup_size(8, 8)
fn jpeg_waves(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let along = select(id.y, id.x, A.u0.x == 0u);
    let here = along % 8u;
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < 8u; i++) {
        let at = along - here + i;
        let p = select(vec2<u32>(id.x, at), vec2<u32>(at, id.y), A.u0.x == 0u);
        var c = load(t0, vec2<i32>(p)).rgb;
        if A.u0.z != 0u { c = jpeg_levels(c); }
        sum += c * select(jpeg_wave(i, here), jpeg_wave(here, i), A.u0.y == 0u);
    }
    put(id, vec4<f32>(sum, 1.0));
}

@compute @workgroup_size(8, 8)
fn jpeg_round(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let at = A.u0.x + (id.y % 8u) * 8u + id.x % 8u;
    let step = vec3<f32>(P[at], vec2<f32>(P[at + 64u]));
    let v = textureLoad(t0, vec2<i32>(id.xy), 0).rgb / step;
    let low = floor(v);
    let near = low + clamp((v - low - 0.5) * 50.0 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0));
    put(id, vec4<f32>(near * step, 1.0));
}

@compute @workgroup_size(8, 8)
fn jpeg_join(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let light = soft(t1, id).r + 128.0;
    let color = soft(t2, id).gb;
    let r = light + 1.402 * color.y;
    let b = light + 1.772 * color.x;
    let o = vec3<f32>(r, (light - 0.299 * r - 0.114 * b) / 0.587, b) / 255.0;
    let v = A.f0.x + o * (A.f0.y - A.f0.x);
    put(id, vec4<f32>(v, textureLoad(t0, vec2<i32>(id.xy), 0).a));
}

// Old television. See `tv.rs`.
fn tv_along(p: vec2<i32>, reach: i32, step: i32, sigma: f32) -> vec3<f32> {
    var sum = vec4<f32>(0.0);
    for (var i = -reach; i <= reach; i++) {
        let far = f32(i * step) / max(sigma, 1e-3);
        sum += exp(-0.5 * far * far) * vec4<f32>(load(t0, p + vec2<i32>(i * step, 0)).rgb, 1.0);
    }
    return sum.rgb / sum.a;
}

@compute @workgroup_size(8, 8)
fn tv_band(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let u = vec4<i32>(A.u0);
    let c = tv_along(p, u.z, u.w, A.f0.y);
    put(id, vec4<f32>(dot(LUMA, tv_along(p, u.x, u.y, A.f0.x)), c.br - dot(LUMA, c), 1.0));
}

fn tv_waver(at: f32, seed: u32) -> f32 {
    let i = floor(at);
    let n = vec2<i32>(i32(i), 0);
    return mix(hash3(n, seed).x, hash3(n + vec2<i32>(1, 0), seed).x, ramp(0.0, 1.0, at - i));
}

fn tv_cloud(at: vec2<f32>, seed: u32) -> vec3<f32> {
    let i = floor(at);
    let n = vec2<i32>(i);
    let s = ramp(0.0, 1.0, at.x - i.x);
    let above = mix(hash3(n, seed), hash3(n + vec2<i32>(1, 0), seed), s);
    let below = mix(hash3(n + vec2<i32>(0, 1), seed), hash3(n + vec2<i32>(1, 1), seed), s);
    return mix(above, below, ramp(0.0, 1.0, at.y - i.y));
}

@compute @workgroup_size(8, 8)
fn tv(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let s = A.u0.x;
    let h = height();
    let wide = f32(A.size.x) / h;
    let black = P[s + 14u];
    let white = P[s + 15u];
    let range = white - black;
    let seed = u32(P[s + 16u]) * 16u + u32(P[s + 17u]) * 0x9e37u;
    let curve = P[s + 13u];

    let here = site(id) / h - 0.5 * vec2<f32>(wide, 1.0);
    let on = here * (1.0 + 0.35 * curve * dot(here, here)) / (1.0 + 0.0875 * curve);
    let corner = 0.12 * curve;
    let d = abs(on) - 0.5 * vec2<f32>(wide, 1.0) + corner;
    let out = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - corner;
    let glass = select(1.0, clamp(0.5 - out * h * 0.5, 0.0, 1.0), curve > 0.0);
    let turn = P[s + 9u];
    var down = on.y + 0.5 + turn;
    if turn > 0.0 { down -= floor(down); }
    let count = P[s + 12u];
    let line = down * count;

    let low = P[s + 7u] * ramp(0.93, 0.985, down);
    let shake = 0.02 * tv_waver(line / 24.0, seed) + 0.006 * tv_waver(line, seed + 1u);
    let off = P[s + 6u] * shake + low * (0.12 + 0.15 * tv_waver(line * 0.5, seed + 2u));
    let across = on.x + 0.5 * wide + off;
    var luma = bilinear(t0, vec2<f32>(across, down) * h).x;
    var color = bilinear(t0, vec2<f32>(across - P[s + 5u], down) * h).yz;
    let ghost = P[s + 3u];
    if ghost > 0.0 {
        let other = bilinear(t0, vec2<f32>(across - P[s + 4u], down) * h).x - black;
        luma = black + (luma - black + ghost * other) / (1.0 + ghost);
    }

    let grain = P[s + 2u];
    luma += range * (P[s] + 0.5 * low) * tv_cloud(vec2<f32>(across / grain, line), seed + 3u).x;
    color += range * P[s + 1u] * tv_cloud(vec2<f32>(across / (3.0 * grain), line * 0.5), seed + 4u).yz;

    let cell = floor(vec2<f32>(across / 0.5, line * 0.5));
    let streak = hash3(vec2<i32>(cell), seed + 5u) + 0.5;
    if streak.x < 0.06 * P[s + 8u] {
        let t = (across - (cell.x + 0.6 * streak.y) * 0.5) / (0.03 + 0.17 * streak.z);
        let thick = 1.0 - abs(2.0 * (line * 0.5 - cell.y) - 1.0);
        let k = ramp(0.0, 0.08, t) * (1.0 - ramp(0.3, 1.0, t)) * ramp(0.0, 0.6, thick);
        luma = mix(luma, white, 0.9 * k);
        color *= 1.0 - k;
    }

    let bar = 0.5 * P[s + 10u];
    let dark = select(0.0, 1.0 - ramp(bar - 0.003, bar + 0.003, min(down, 1.0 - down)), bar > 0.0);
    let seen = P[s + 11u] * ramp(1.5, 3.0, h / count);
    let gap = 0.5 + 0.5 * cos(TAU * fract(line));
    let full = 0.6 * clamp((luma - black) / range, 0.0, 1.0);
    let light = glass * (1.0 - dark) * (1.0 - seen * gap * gap * (1.0 - full));
    let red = luma + color.y;
    let blue = luma + color.x;
    let o = vec3<f32>(red, (luma - LUMA.r * red - LUMA.b * blue) / LUMA.g, blue);
    put(id, vec4<f32>(black + (o - black) * light, 1.0));
}

// Purple and green halos beside bright things. See `halos.rs`.
fn halo_like(chroma: vec2<f32>, amounts: vec2<f32>) -> f32 {
    let strong = length(chroma);
    let way = chroma / max(strong, 1e-6);
    let purple = ramp(0.643, 0.906, dot(way, vec2<f32>(0.8660254, 0.5))) * amounts.x;
    let green = ramp(0.643, 0.906, dot(way, vec2<f32>(-0.70710678))) * amounts.y;
    return max(purple, green) * ramp(0.01, 0.05, strong);
}

@compute @workgroup_size(8, 8)
fn halo_pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let c = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let y = dot(LUMA, c);
    let clean = 1.0 - halo_like(c.br - y, A.f0.xy);
    put(id, vec4<f32>((c.br - y) * clean, clean, y));
}

@compute @workgroup_size(8, 8)
fn halo_edge(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let y = dot(LUMA, textureLoad(t0, vec2<i32>(id.xy), 0).rgb);
    put(id, vec4<f32>(vec3<f32>(abs(y - soft(t1, id).a)), 1.0));
}

@compute @workgroup_size(8, 8)
fn halo_mend(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let own = textureLoad(t0, vec2<i32>(id.xy), 0);
    let y = dot(LUMA, own.rgb);
    let chroma = own.br - y;
    let near = soft(t1, id);
    let by_edge = ramp(0.125 * A.f0.z, 0.25 * A.f0.z, soft(t2, id).r);
    let area = A.f0.w * ramp(0.4, 0.65, 1.0 - near.z);
    let k = halo_like(chroma, A.f0.xy) * by_edge * (1.0 - area);
    let mean = near.xy / max(near.z, 1e-3);
    let less = min(length(chroma) / max(length(mean), 1e-6), 1.0);
    let o = y + chroma + (mean * less - chroma) * k;
    put(id, vec4<f32>(o.y, (y - LUMA.r * o.y - LUMA.b * o.x) / LUMA.g, o.x, own.a));
}

// Whether a value is over the least one. 0 takes everything.
fn over_least(value: f32, least: f32) -> f32 {
    return select(1.0, clamp((value - least) * 10.0 + 0.5, 0.0, 1.0), least > 0.0);
}

// Another picture in the light that was gathered. See `trails.rs`.
@compute @workgroup_size(8, 8)
fn trail(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let timeline = tf(A.u0.x + N_TL_TF);
    let before = textureLoad(t1, vec2<i32>(id.xy), 0);
    let own = decode(timeline, before.rgb);
    var sum = vec4<f32>(own, 1.0);
    if (A.u0.z & 1u) == 0u { sum = textureLoad(t0, vec2<i32>(id.xy), 0); }
    let here = site(id);
    let at = A.f0.w * here + A.f1.x * vec2<f32>(here.y, -here.x) + A.f1.yz;
    let edge = min(at, vec2<f32>(A.size.xy) - at);
    let signal = bilinear(t2, at).rgb;
    let light = decode(timeline, signal);
    let high = max(light.r, max(light.g, light.b));
    let low = max(min(light.r, min(light.g, light.b)), 0.0);
    let weight = A.f0.x * clamp(min(edge.x, edge.y) + 0.5, 0.0, 1.0)
        * over_least(dot(LUMA, signal), A.f0.y)
        * over_least(1.0 - low / max(high, 1e-6), A.f0.z);
    if A.u0.y == 0u {
        sum += vec4<f32>(light, 1.0) * weight;
    } else if A.u0.y == 1u {
        sum = vec4<f32>(max(sum.rgb, light * weight), sum.a);
    } else {
        sum = vec4<f32>(min(sum.rgb, mix(own, light, weight)), sum.a);
    }
    if (A.u0.z & 2u) == 0u { put(id, sum); return; }
    put(id, vec4<f32>(encode(timeline, sum.rgb / sum.a), before.a));
}

@compute @workgroup_size(8, 8)
fn eyes(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let size = vec2<f32>(A.size.xy);
    let p = vec2<i32>(id.xy);
    if A.u0.x < 2u {
        let across = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), A.u0.x == 0u);
        let at = site(id) * (1.0 + across);
        if dot(at, across) < dot(size, across) {
            put(id, bilinear(t0, at));
        } else {
            put(id, bilinear(t1, at - size * across));
        }
        return;
    }
    let a = textureLoad(t0, p, 0).rgb;
    let b = textureLoad(t1, p, 0).rgb;
    if A.u0.x == 2u { put(id, vec4<f32>(a.r, b.gb, 1.0)); return; }
    put(id, vec4<f32>(0.5 + (a - b) * 0.5, 1.0));
}

@compute @workgroup_size(8, 8)
fn follow(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let k = i32(A.u0.x);
    put(id, bilinear(t0, site(id) + load(t1, vec2<i32>(id.xy) / k).xy * f32(k)));
}

@compute @workgroup_size(8, 8)
fn find_dirt(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var low = 1e30;
    var high = -1e30;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let a = dot(LUMA, load(t1, p + vec2<i32>(i, j)).rgb);
            let b = dot(LUMA, load(t2, p + vec2<i32>(i, j)).rgb);
            low = min(low, min(a, b));
            high = max(high, max(a, b));
        }
    }
    let v = dot(LUMA, textureLoad(t0, p, 0).rgb);
    put(id, vec4<f32>(ramp(A.f0.x, A.f0.x * 1.5, max(v - high, low - v))));
}

@compute @workgroup_size(8, 8)
fn fix_dirt(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var k = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) { k = max(k, load(t3, p + vec2<i32>(i, j)).x); }
    }
    let own = textureLoad(t0, p, 0);
    let beside = (textureLoad(t1, p, 0).rgb + textureLoad(t2, p, 0).rgb) * 0.5;
    put(id, vec4<f32>(mix(own.rgb, beside, k), own.a));
}

// ── Analysis and readback ───────────────────────────────────────────────────

fn bin(v: f32, size: u32) -> u32 { return u32(clamp(v, 0.0, 1.0) * f32(size - 1u) + 0.5); }

// All scopes in one trip over the picture. P holds the display encoding.
@compute @workgroup_size(8, 8)
fn scopes(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let c = textureLoad(t0, vec2<i32>(id.xy), 0).rgb;
    let luma = p3(TF_LEN + 9u);
    let y = dot(luma, c);
    let v = vec4<f32>(c, y);
    let column = id.x * WAVEFORM_COLUMNS / A.size.x;
    for (var k = 0u; k < 4u; k++) {
        let l = bin(v[k], SCOPE_LEVELS);
        atomicAdd(&bins[l * 4u + k], 1u);
        atomicAdd(&bins[SCOPE_WAVEFORM + (column * SCOPE_LEVELS + l) * 4u + k], 1u);
    }
    let cb = bin((c.b - y) * 0.5 / (1.0 - luma.b) + 0.5, VECTORSCOPE_SIZE);
    let cr = bin((c.r - y) * 0.5 / (1.0 - luma.r) + 0.5, VECTORSCOPE_SIZE);
    atomicAdd(&bins[SCOPE_VECTOR + cr * VECTORSCOPE_SIZE + cb], 1u);
    let xyz = apply(TF_LEN, decode(tf(0u), c));
    let sum = xyz.x + xyz.y + xyz.z;
    if sum > 1e-4 {
        let q = xyz.xy / sum / CIE_EXTENT;
        atomicAdd(&bins[SCOPE_CIE + bin(q.y, CIE_SIZE) * CIE_SIZE + bin(q.x, CIE_SIZE)], 1u);
    }
}

// Quantize to 8 or 16 bits per channel, tightly quantized.
@compute @workgroup_size(8, 8)
fn quantize(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let v = clamp(textureLoad(t0, vec2<i32>(id.xy), 0), vec4<f32>(0.0), vec4<f32>(1.0));
    let at = id.y * A.size.x + id.x;
    if A.u0.x == 8u {
        quantized[at] = pack4x8unorm(v);
    } else {
        quantized[at * 2u] = pack2x16unorm(v.xy);
        quantized[at * 2u + 1u] = pack2x16unorm(v.zw);
    }
}

// Planes for a video encoder, as `YuvFormat::encode` makes them. One invocation
// writes a word: four samples of 8 bits or two of 16.
// u0: depth, chroma halved in x and y; u1: chroma on luma in x and y, alpha.
// f0: weights of red and blue, y_gain, black; f1: c_gain, grey, r_cr, b_cb.
fn code_rgb(x: i32, y: i32) -> vec3<f32> {
    let v = clamp(load(t0, vec2<i32>(x, y)).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return floor(v * 65535.0 + 0.5) / 65535.0;
}
fn alpha_code(x: u32, y: u32) -> f32 { return textureLoad(t0, vec2<u32>(x, y), 0).a; }
fn luma_of(c: vec3<f32>) -> f32 {
    return A.f0.x * c.r + (1.0 - A.f0.x - A.f0.y) * c.g + A.f0.y * c.b;
}
fn difference(x: i32, y: i32) -> vec2<f32> {
    let c = code_rgb(x, y);
    return (c.br - luma_of(c)) / A.f1.wz;
}
fn narrow_row(x: i32, y: i32) -> vec2<f32> {
    if A.u0.y == 0u { return difference(x, y); }
    let i = 2 * x;
    if A.u1.x == 0u { return (difference(i, y) + difference(i + 1, y)) * 0.5; }
    return (16.0 * difference(i, y) + 9.0 * (difference(i - 1, y) + difference(i + 1, y))
        - difference(i - 3, y) - difference(i + 3, y)) / 32.0;
}
fn chroma_code(x: i32, y: i32) -> vec2<f32> {
    var v: vec2<f32>;
    if A.u0.z == 0u {
        v = narrow_row(x, y);
    } else {
        v = narrow_row(x, 2 * y);
        // Chroma sited on luma rows takes the even row alone.
        if A.u1.y == 0u && 2 * y + 1 < i32(A.size.y) { v = (v + narrow_row(x, 2 * y + 1)) * 0.5; }
    }
    return v / A.f1.x + A.f1.y;
}
fn bayer(x: u32, y: u32) -> f32 {
    var v = 0u;
    for (var bit = 0u; bit < 3u; bit++) {
        let a = (x >> bit) & 1u;
        let b = (y >> bit) & 1u;
        v |= (((a ^ b) << 1u) | b) << (2u * (2u - bit));
    }
    return (f32(v) + 0.5) / 64.0;
}

@compute @workgroup_size(8, 8)
fn to_yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    let depth = A.u0.x;
    let wide = depth > 8u;
    let per_word = select(4u, 2u, wide);
    let bits = 32u / per_word;
    let top = f32((1u << depth) - 1u);
    let row = A.size.x / per_word;
    let chroma = vec2<u32>(row >> A.u0.y, (A.size.y + A.u0.z) >> A.u0.z);
    if id.y >= A.size.y || id.x >= row { return; }
    // Cb and Cr alternate in one plane, with values in the high bits.
    let paired = A.u0.w == 1u;
    let raise = select(0u, 16u - depth, paired);
    let in_chroma = (paired || id.x < chroma.x) && id.y < chroma.y;
    if in_chroma && paired {
        let c = chroma_code(i32(id.x), i32(id.y));
        let v = vec2<u32>(clamp(c + 0.5, vec2<f32>(0.0), vec2<f32>(top))) << vec2<u32>(raise);
        quantized[(A.size.y + id.y) * row + id.x] = v.x | (v.y << 16u);
    }
    var y_word = 0u;
    var c_word = vec2<u32>(0u);
    for (var i = 0u; i < per_word; i++) {
        let x = id.x * per_word + i;
        let up = select(bayer(x, id.y), 0.5, wide);
        let l = luma_of(code_rgb(i32(x), i32(id.y))) / A.f0.z + A.f0.w;
        y_word |= u32(clamp(l + up, 0.0, top)) << (i * bits + raise);
        if in_chroma && !paired {
            let c = chroma_code(i32(x), i32(id.y));
            c_word |= vec2<u32>(clamp(c + up, vec2<f32>(0.0), vec2<f32>(top))) << vec2<u32>(i * bits);
        }
    }
    quantized[id.y * row + id.x] = y_word;
    if A.u1.z == 1u {
        // Alpha follows in 16 bits.
        let a = vec2<f32>(alpha_code(id.x * 2u, id.y), alpha_code(id.x * 2u + 1u, id.y));
        let v = vec2<u32>(clamp(a, vec2<f32>(0.0), vec2<f32>(1.0)) * 65535.0 + 0.5);
        quantized[A.size.y * row + 2u * chroma.x * chroma.y + id.y * row + id.x] = v.x | (v.y << 16u);
    }
    if in_chroma && !paired {
        let at = A.size.y * row + id.y * chroma.x + id.x;
        quantized[at] = c_word.x;
        quantized[at + chroma.x * chroma.y] = c_word.y;
    }
}

// ── Video planes ────────────────────────────────────────────────────────────
// Mirrors `yuv.rs`. u: chroma size, bytes per sample, flags and how far samples are
// raised in their words.

fn plane_sample(i: u32) -> f32 {
    if A.u0.z == 2u {
        let word = (planes[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
        return f32(word >> (A.u0.w >> 8u));
    }
    return f32((planes[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
}

fn chroma_at(x: i32, y: u32) -> vec2<f32> {
    let size = A.u0.xy;
    let i = y * size.x + u32(clamp(x, 0, i32(size.x) - 1));
    let first = A.size.x * A.size.y;
    if (A.u0.w & 32u) != 0u {
        return vec2<f32>(plane_sample(first + 2u * i), plane_sample(first + 2u * i + 1u));
    }
    return vec2<f32>(plane_sample(first + i), plane_sample(first + size.x * size.y + i));
}

fn chroma_row(x: u32, y: u32) -> vec2<f32> {
    if (A.u0.w & 1u) == 0u { return chroma_at(i32(x), y); }
    let i = i32(x / 2u);
    let first = (x & 1u) == 0u;
    if (A.u0.w & 4u) != 0u {
        if first { return chroma_at(i, y); }
        return (9.0 * (chroma_at(i, y) + chroma_at(i + 1, y)) - chroma_at(i - 1, y) - chroma_at(i + 2, y)) / 16.0;
    }
    return chroma_at(i, y) * 0.75 + chroma_at(select(i + 1, i - 1, first), y) * 0.25;
}

@compute @workgroup_size(8, 8)
fn from_yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= A.size.xy) { return; }
    var c: vec2<f32>;
    if (A.u0.w & 2u) == 0u {
        c = chroma_row(id.x, id.y);
    } else {
        let i = id.y / 2u;
        let first = (id.y & 1u) == 0u;
        c = chroma_row(id.x, i);
        let next = min(i + 1u, A.u0.y - 1u);
        if (A.u0.w & 8u) != 0u {
            if !first { c = mix(c, chroma_row(id.x, next), 0.5); }
        } else {
            c = mix(c, chroma_row(id.x, select(next, max(i, 1u) - 1u, first)), 0.25);
        }
    }
    let y = (plane_sample(id.y * A.size.x + id.x) - A.f0.x) * A.f0.y;
    c = (c - A.f0.w) * A.f0.z;
    let rgb = vec3<f32>(y + A.f1.x * c.y, y + A.f1.y * c.x + A.f1.z * c.y, y + A.f1.w * c.x);
    var alpha = 1.0;
    if (A.u0.w & 16u) != 0u {
        // In 16 bits behind the other planes.
        let first = A.size.x * A.size.y + 2u * A.u0.x * A.u0.y;
        alpha = plane_sample(first + id.y * A.size.x + id.x) / 65535.0;
    }
    textureStore(dst, id.xy, vec4<f32>(rgb, alpha));
}
