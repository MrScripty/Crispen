// Everything on screen is one instanced draw. Colors are display code values.
// On a plain target they are written as they are. An HDR target holds linear
// light with Rec.709 primaries, so there they are decoded first.
//
// `Tf`, `powr` and `decode` come from crispen-gpu/shaders/transfer.wgsl, the sizes
// of the scopes from `crispen_core::scopes`.

struct Item {
    rect: vec4<f32>,   // x, y, width, height in pixels
    clip: vec4<f32>,   // x0, y0, x1, y1
    color: vec4<f32>,
    color2: vec4<f32>,
    params: vec4<f32>,
    kind: u32,
    radius: f32,
    width: f32,
    extra: f32,
}

struct Globals {
    size: vec2<f32>, seed: f32, pixels: f32, columns: f32,
    white: f32,          // the interface's white on an HDR target, else 0
    picture_light: f32,  // what a decoded 1.0 of the picture becomes
    tf_kind: u32, tf_a: vec4<f32>, tf_b: vec4<f32>,
    to_709: mat3x3<f32>,
    luma: vec4<f32>,     // weights of the measured signal
}

@group(0) @binding(0) var<uniform> G: Globals;
@group(0) @binding(1) var<storage, read> items: array<Item>;
@group(0) @binding(2) var glyphs: texture_2d<f32>;
@group(0) @binding(3) var thumbs: texture_2d<f32>;
@group(0) @binding(4) var smooth_sampler: sampler;
@group(0) @binding(5) var picture: texture_2d<f32>;
@group(0) @binding(6) var reference: texture_2d<f32>;
@group(0) @binding(7) var<storage, read> bins: array<u32>;

struct V { @builtin(position) at: vec4<f32>, @location(0) @interpolate(flat) i: u32 }

@vertex
fn vertex(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> V {
    let r = items[i].rect;
    let corner = vec2<f32>(f32(v & 1u), f32(v >> 1u));
    let p = r.xy - 1.0 + corner * (r.zw + 2.0);
    return V(vec4<f32>(p / G.size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0), i);
}

const TAU: f32 = 6.2831853;

fn box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + r;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn cover(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }

// Fully saturated color of a hue in turns, red at 0.
fn hue(h: f32) -> vec3<f32> {
    return clamp(abs(fract(h + vec3<f32>(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn oklab_rgb(l: f32, a: f32, b: f32) -> vec3<f32> {
    let t = vec3<f32>(l + 0.39633778 * a + 0.21580376 * b, l - 0.105561346 * a - 0.06385417 * b, l - 0.08948418 * a - 1.2914855 * b);
    let c = t * t * t;
    let v = clamp(vec3<f32>(
        4.0767417 * c.x - 3.3077116 * c.y + 0.23096994 * c.z,
        -1.268438 * c.x + 2.6097574 * c.y - 0.34131938 * c.z,
        -0.0041960863 * c.x - 0.7034186 * c.y + 1.7076147 * c.z,
    ), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

// Color of a hue as the qualifier counts it.
fn key_hue(h: f32) -> vec3<f32> {
    let cb = 0.3 * cos(h * TAU);
    let cr = 0.3 * sin(h * TAU);
    let y = 0.5;
    return clamp(vec3<f32>(y + 1.402 * cr, y - 0.344 * cb - 0.714 * cr, y + 1.772 * cb), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Color of a hue as the grading tools count it.
fn tool_hue(h: f32, l: f32, c: f32) -> vec3<f32> { return oklab_rgb(l, c * cos(h * TAU), c * sin(h * TAU)); }

fn noise(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p + G.seed, vec2<f32>(12.9898, 78.233))) * 43758.547);
}

// Magnified pictures keep hard pixels, so they can be inspected.
fn fetch(t: texture_2d<f32>, uv: vec2<f32>, shown: f32) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(t));
    let last = vec2<i32>(size) - 1;
    let p = uv * size - 0.5;
    let c = vec2<i32>(floor(p));
    var f = p - floor(p);
    let zoom = shown / size.x;
    if zoom > 2.0 { f = clamp((f - 0.5) * zoom + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)); }
    let low = vec2<i32>(0);
    return mix(
        mix(textureLoad(t, clamp(c, low, last), 0).rgb, textureLoad(t, clamp(c + vec2<i32>(1, 0), low, last), 0).rgb, f.x),
        mix(textureLoad(t, clamp(c + vec2<i32>(0, 1), low, last), 0).rgb, textureLoad(t, clamp(c + 1, low, last), 0).rgb, f.x), f.y);
}

// Exposure bands of the displayed level, from clipped black to clipped white.
fn false_color(y: f32) -> vec3<f32> {
    if y <= 0.004 { return vec3<f32>(0.45, 0.1, 0.75); }
    if y < 0.08 { return vec3<f32>(0.1, 0.25, 0.85); }
    if y > 0.33 && y < 0.40 { return vec3<f32>(0.2, 0.7, 0.25); }
    if y > 0.52 && y < 0.60 { return vec3<f32>(0.95, 0.55, 0.65); }
    if y >= 0.996 { return vec3<f32>(0.95, 0.1, 0.1); }
    if y > 0.93 { return vec3<f32>(0.95, 0.85, 0.2); }
    return vec3<f32>(y);
}

fn show(c: vec3<f32>, mode: u32) -> vec3<f32> {
    let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    switch mode {
        case 1u: { return false_color(y); }
        case 2u: {
            if max(max(c.r, c.g), c.b) >= 0.9995 { return vec3<f32>(1.0, 0.1, 0.1); }
            if min(min(c.r, c.g), c.b) <= 0.0005 { return vec3<f32>(0.1, 0.3, 1.0); }
            return vec3<f32>(y);
        }
        case 3u: { return vec3<f32>(c.r); }
        case 4u: { return vec3<f32>(c.g); }
        case 5u: { return vec3<f32>(c.b); }
        case 6u: { return vec3<f32>(y); }
        default: { return c; }
    }
}

// Interface colors to the target.
fn emit(c: vec3<f32>) -> vec3<f32> {
    if G.white == 0.0 { return c; }
    return select(powr((c + 0.055) / 1.055, 2.4), c / 12.92, c <= vec3<f32>(0.04045)) * G.white;
}

// Code values of the project's output to light on an HDR target.
fn emit_picture(c: vec3<f32>) -> vec3<f32> {
    return G.to_709 * decode(Tf(G.tf_kind, G.tf_a, G.tf_b), c) * G.picture_light;
}

// How many picture columns a waveform column collects, relative to the mean.
// Without this, sizes that do not divide evenly show as stripes.
fn share(c: u32) -> f32 {
    let k = G.columns / f32(WAVEFORM_COLUMNS);
    return max(ceil(f32(c + 1u) * k) - ceil(f32(c) * k), 1.0) / max(k, 1.0);
}

// The part of bin `c` between two ends.
fn part(c: i32, low: f32, high: f32) -> f32 {
    return max(min(high, f32(c + 1)) - max(low, f32(c)), 0.0);
}

// Counts of one level in 256 at a pixel of a waveform that is `size` pixels large:
// the mean of all bins that the pixel covers, so that no level gets lost.
fn wave(uv: vec2<f32>, size: vec2<f32>, k: u32) -> f32 {
    let bins_of = vec2<f32>(f32(WAVEFORM_COLUMNS), f32(SCOPE_LEVELS));
    let span = max(bins_of / size, vec2<f32>(1.0));
    let low = max(uv * bins_of - span * 0.5, vec2<f32>(0.0));
    let high = min(uv * bins_of + span * 0.5, bins_of);
    var sum = 0.0;
    for (var x = i32(low.x); f32(x) < high.x; x++) {
        let w = part(x, low.x, high.x) / share(u32(x));
        let column = SCOPE_WAVEFORM + u32(x) * SCOPE_LEVELS * 4u + k;
        for (var y = i32(low.y); f32(y) < high.y; y++) {
            sum += f32(bins[column + u32(y) * 4u]) * w * part(y, low.y, high.y);
        }
    }
    return sum / (span.x * span.y) * f32(SCOPE_LEVELS) / 256.0;
}

// Counts of one cell in 256 by 256 of a square plot, likewise.
fn plane(base: u32, cells: u32, uv: vec2<f32>, size: f32) -> f32 {
    let n = f32(cells);
    let span = max(n / size, 1.0);
    let low = max(uv * n - span * 0.5, vec2<f32>(0.0));
    let high = min(uv * n + span * 0.5, vec2<f32>(n));
    var sum = 0.0;
    for (var y = i32(low.y); f32(y) < high.y; y++) {
        for (var x = i32(low.x); f32(x) < high.x; x++) {
            sum += f32(bins[base + u32(y) * cells + u32(x)]) * part(x, low.x, high.x) * part(y, low.y, high.y);
        }
    }
    return sum / (span * span) * (n / 256.0) * (n / 256.0);
}

// Counts of one level in 256 of the histogram. No finer than that: a picture of
// 8 bits would show nothing but gaps.
fn level(u: f32, width: f32, k: u32) -> f32 {
    let n = f32(SCOPE_LEVELS);
    let span = max(n / width, n / 256.0);
    let low = max(u * n - span * 0.5, 0.0);
    let high = min(u * n + span * 0.5, n);
    var sum = 0.0;
    for (var i = i32(low); f32(i) < high; i++) { sum += f32(bins[u32(i) * 4u + k]) * part(i, low, high); }
    return sum / (high - low) * n / 256.0;
}

fn glow(count: f32, scale: f32) -> f32 { return 1.0 - exp(-count * scale / max(G.pixels, 1.0)); }

// uv.y rises from the bottom.
fn scope(kind: u32, uv: vec2<f32>, size: vec2<f32>, gain: f32) -> vec4<f32> {
    let red = vec3<f32>(1.0, 0.28, 0.24);
    let green = vec3<f32>(0.3, 1.0, 0.42);
    let blue = vec3<f32>(0.3, 0.52, 1.0);
    switch kind {
        case 0u: { // overlaid waveform
            let k = 30000.0 * gain;
            let c = red * glow(wave(uv, size, 0u), k) + green * glow(wave(uv, size, 1u), k) + blue * glow(wave(uv, size, 2u), k);
            return vec4<f32>(c * 0.75, 1.0);
        }
        case 1u: { // parade
            let c = min(u32(uv.x * 3.0), 2u);
            let v = glow(wave(vec2<f32>(fract(uv.x * 3.0), uv.y), size / vec2<f32>(3.0, 1.0), c), 30000.0 * gain);
            return vec4<f32>(array<vec3<f32>, 3>(red, green, blue)[c] * v, 1.0);
        }
        case 2u: { // luma waveform
            return vec4<f32>(vec3<f32>(0.88, 0.92, 0.95) * glow(wave(uv, size, 3u), 30000.0 * gain), 1.0);
        }
        case 3u: { // vectorscope, magnified a little beyond the 75 % targets
            let p = (uv - 0.5) / 1.12 + 0.5;
            let v = glow(plane(SCOPE_VECTOR, VECTORSCOPE_SIZE, p, size.x * 1.12), 60000.0 * gain);
            let d = p - 0.5;
            let k = G.luma.xyz;
            let red_blue = 2.0 * (1.0 - k.xz) * d.yx;
            let green = -dot(k.xz, red_blue) / k.y;
            let c = 0.62 + vec3<f32>(red_blue.x, green, red_blue.y) * 1.6;
            return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * v, 1.0);
        }
        case 4u: { // histogram
            var c = vec3<f32>(0.0);
            for (var k = 0u; k < 3u; k++) {
                let h = pow(level(uv.x, size.x, k) / max(G.pixels, 1.0) * 14.0 * gain, 0.6);
                if h > uv.y { c += array<vec3<f32>, 3>(red, green, blue)[k] * 0.55; }
            }
            return vec4<f32>(c, 1.0);
        }
        default: { // chromaticity
            let v = glow(plane(SCOPE_CIE, CIE_SIZE, uv, size.x), 60000.0 * gain);
            let xy = max(uv * 0.9, vec2<f32>(1e-3));
            let z = 1.0 - xy.x - xy.y;
            let rgb = vec3<f32>(
                3.2406 * xy.x - 1.5372 * xy.y - 0.4986 * z,
                -0.9689 * xy.x + 1.8758 * xy.y + 0.0415 * z,
                0.0557 * xy.x - 0.2040 * xy.y + 1.0570 * z);
            let c = max(rgb, vec3<f32>(0.0)) / max(max(max(rgb.r, rgb.g), rgb.b), 1e-3);
            return vec4<f32>((0.35 + 0.65 * sqrt(c)) * v, 1.0);
        }
    }
}

@fragment
fn fragment(v: V) -> @location(0) vec4<f32> {
    let it = items[v.i];
    let p = v.at.xy;
    if p.x < it.clip.x || p.y < it.clip.y || p.x >= it.clip.z || p.y >= it.clip.w { discard; }
    let center = it.rect.xy + it.rect.zw * 0.5;
    let q = p - center;
    let half = it.rect.zw * 0.5;
    let uv = (p - it.rect.xy) / it.rect.zw;
    let shape = cover(box(q, half, it.radius));
    let picture_uv = (p - it.params.xy) / max(it.params.zw, vec2<f32>(1.0));
    var c = it.color;
    var a = 0.0;
    switch it.kind {
        case 0u: { c = mix(it.color, it.color2, clamp(uv.y, 0.0, 1.0)); a = shape; }
        case 1u: { a = cover(abs(box(q, half - it.width * 0.5, it.radius)) - it.width * 0.5); }
        case 2u: { a = textureSampleLevel(glyphs, smooth_sampler, mix(it.params.xy, it.params.zw, uv), 0.0).r * step(max(abs(uv.x - 0.5), abs(uv.y - 0.5)), 0.5); }
        case 3u: { // line
            let pa = p - it.params.xy;
            let ba = it.params.zw - it.params.xy;
            let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
            a = cover(length(pa - ba * h) - it.width * 0.5);
        }
        case 4u: { // picture, or the reference left of the wipe line
            c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            if all(picture_uv >= vec2<f32>(0.0)) && all(picture_uv <= vec2<f32>(1.0)) {
                var s: vec3<f32>;
                if picture_uv.x < it.extra { s = fetch(reference, picture_uv, it.params.z); } else {
                    s = fetch(picture, picture_uv, it.params.z);
                    if it.color.y > 0.0 {
                        let size = vec2<f32>(textureDimensions(picture));
                        let k = textureLoad(picture, vec2<i32>(min(picture_uv * size, size - 1.0)), 0).a;
                        let square = vec2<i32>(floor((p - it.params.xy) / it.color.y));
                        s = mix(vec3<f32>(select(0.30, 0.42, ((square.x + square.y) & 1) == 0)), s, clamp(k, 0.0, 1.0));
                    }
                }
                let mode = u32(it.color.x);
                if G.white != 0.0 && mode == 0u { return vec4<f32>(emit_picture(s), shape); }
                c = vec4<f32>(show(s, mode) + (noise(p) - 0.5) * 0.98 / 255.0, 1.0);
            }
            a = shape;
        }
        case 5u: { c = vec4<f32>(textureSampleLevel(thumbs, smooth_sampler, mix(it.params.xy, it.params.zw, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0))), 0.0).rgb, it.color.a); a = shape; }
        case 6u: { // color wheel: hue ring around a soft hue disc
            let d = length(q);
            let r = half.x;
            let h = atan2(-q.y, q.x) / TAU;
            let ring = cover(abs(d - r + it.width * 0.5) - it.width * 0.5);
            let inner = r - it.width - 3.0;
            let disc = cover(d - inner);
            let tint = mix(vec3<f32>(0.30), hue(h) * 0.42 + 0.06, clamp(d / inner, 0.0, 1.0));
            c = vec4<f32>(mix(tint, hue(h) * 0.92 + 0.04, ring), 1.0);
            a = max(ring, disc * 0.85) * it.color.a;
        }
        case 7u: { // strip of tool hues, brightest in the middle
            let fade = 1.0 - pow(abs(uv.y - 0.5) * 2.0, 2.0) * it.extra;
            c = vec4<f32>(select(tool_hue(uv.x, 0.72, 0.15), key_hue(uv.x), it.width > 0.0) * fade, it.color.a);
            a = shape;
        }
        case 8u: { c = scope(u32(it.extra), vec2<f32>(uv.x, 1.0 - uv.y), it.rect.zw, it.width); a = shape; }
        case 9u: { // hue and saturation plane of the color warper
            let d = length(q) / half.x;
            let h = atan2(-q.y, q.x) / TAU;
            c = vec4<f32>(tool_hue(h, 0.62, 0.17 * d) * 0.8, 1.0);
            a = cover((d - 1.0) * half.x);
        }
        case 10u: { a = shape; c = vec4<f32>(vec3<f32>(uv.x) * it.color.rgb, 1.0); }
        case 11u: { a = shape; c = vec4<f32>(mix(vec3<f32>(0.62), hue(it.extra) * 0.8 + 0.1, uv.x), 1.0); }
        default: {}
    }
    return vec4<f32>(emit(c.rgb), c.a * a);
}
