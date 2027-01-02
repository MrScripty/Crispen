// Per-pixel evaluation. Mirrors crispen-core/src/engine/point.rs function for
// function; offsets (N_*, W_*, I_*, O_*) and flags (F_*) are generated from
// crispen-core/src/engine/block.rs and prepended at build time.

@group(0) @binding(1) var<storage, read> P: array<f32>;
@group(0) @binding(2) var<storage, read> L: array<f32>;

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
const LUMA_601 = vec3<f32>(0.299, 0.587, 0.114);
const TAU: f32 = 6.283185307179586;
const SATURATION_SCALE: f32 = 2.5;

fn pu(at: u32) -> u32 { return u32(P[at]); }
fn p3(at: u32) -> vec3<f32> { return vec3<f32>(P[at], P[at + 1u], P[at + 2u]); }
fn p2(at: u32) -> vec2<f32> { return vec2<f32>(P[at], P[at + 1u]); }
fn p4(at: u32) -> vec4<f32> { return vec4<f32>(P[at], P[at + 1u], P[at + 2u], P[at + 3u]); }
fn l3(at: u32) -> vec3<f32> { return vec3<f32>(L[at], L[at + 1u], L[at + 2u]); }
fn tf(at: u32) -> Tf { return Tf(pu(at), p4(at + 1u), p4(at + 5u)); }

fn apply(at: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(p3(at), v), dot(p3(at + 3u), v), dot(p3(at + 6u), v));
}

fn ramp(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 - e0 <= 1e-6 { return select(0.0, 1.0, x >= e1); }
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn pow1(x: f32, y: f32) -> f32 {
    if x <= 0.0 { return 0.0; }
    return pow(x, y);
}

fn input_transform(b: u32, c: vec3<f32>) -> vec3<f32> {
    if P[b + I_BYPASS] != 0.0 { return c; }
    return encode(tf(b + I_TL_TF), apply(b + I_MATRIX, decode(tf(b + I_TF), c)));
}

fn to_node_space(b: u32, c: vec3<f32>) -> vec3<f32> {
    if (pu(b + N_FLAGS) & F_CONVERT) == 0u { return c; }
    return encode(tf(b + N_TF), apply(b + N_TO_NODE, decode(tf(b + N_TL_TF), c)));
}

fn from_node_space(b: u32, c: vec3<f32>) -> vec3<f32> {
    if (pu(b + N_FLAGS) & F_CONVERT) == 0u { return c; }
    return encode(tf(b + N_TL_TF), apply(b + N_FROM_NODE, decode(tf(b + N_TF), c)));
}

// ── Grading operations ──────────────────────────────────────────────────────

const ZONE_BEND: f32 = 0.805;

fn bend(x: vec3<f32>, r: f32) -> vec3<f32> {
    let t = max(x + r, vec3<f32>(0.0));
    return select(x, t * t / (4.0 * r), x < vec3<f32>(r));
}

fn zone(past: f32, width: f32) -> f32 {
    let v = bend(vec3<f32>(past, past - width, 0.0), ZONE_BEND);
    return (v.x - v.y) / width;
}

// JzAzBz, see point.rs.
const JZ_N: f32 = 0.15930176;
const JZ_M: f32 = 134.03438;
const JZ_C3: f32 = 18.6875;
const JZ_GAP: f32 = 0.1640625;
const JZ_SCALE: f32 = 0.01;

fn jz_from_xyz(c: vec3<f32>) -> vec3<f32> {
    let cones = vec3<f32>(
        dot(vec3<f32>(0.67420784, 0.38279934, -0.04757046), c),
        dot(vec3<f32>(0.14928416, 0.73962834, 0.0833273), c),
        dot(vec3<f32>(0.07094108, 0.174768, 0.67097), c));
    let z = powr(cones * JZ_SCALE, JZ_N);
    let s = JZ_GAP * (1.0 - z) / (1.0 + JZ_C3 * z);
    let w = s / (2.0 - s);
    let q = w * w;
    let v = exp(JZ_M * -2.0 * w * (1.0 + q * (1.0 / 3.0 + q * (0.2 + q / 7.0))));
    return vec3<f32>(
        0.5 * (v.x + v.y),
        dot(vec3<f32>(3.524, -4.066708, 0.542708), v),
        dot(vec3<f32>(0.199076, 1.096799, -1.295875), v));
}

fn jz_to_xyz(j: vec3<f32>) -> vec3<f32> {
    let v = vec3<f32>(
        dot(vec3<f32>(1.0, 0.13860504, 0.058047316), j),
        dot(vec3<f32>(1.0, -0.13860504, -0.058047316), j),
        dot(vec3<f32>(1.0, -0.09601924, -0.8118919), j));
    let t = log(max(v, vec3<f32>(3.727e-11))) / JZ_M;
    let series = 1.0 + t / 4.0 * (1.0 + t / 5.0 * (1.0 + t / 6.0));
    let s = max(-t * (1.0 + t / 2.0 * (1.0 + t / 3.0 * series)), vec3<f32>(-0.0075));
    let cones = powr((JZ_GAP - s) / (JZ_GAP + JZ_C3 * s), 1.0 / JZ_N) / JZ_SCALE;
    return vec3<f32>(
        dot(vec3<f32>(1.661373, -0.9145231, 0.23136208), cones),
        dot(vec3<f32>(-0.32507587, 1.571847, -0.21825383), cones),
        dot(vec3<f32>(-0.09098281, -0.3127283, 1.5227666), cones));
}

const LIMIT = array<vec3<f32>, 6>(
    vec3<f32>(48.5656, 0.40491, -0.01716), vec3<f32>(106.5307, 0.31249, -0.01777),
    vec3<f32>(138.2806, 0.47906, -0.00986), vec3<f32>(196.1102, 0.20183, -0.08289),
    vec3<f32>(266.7955, 0.49651, -0.0477), vec3<f32>(333.6755, 0.33104, -0.00397));

fn boost(j: vec3<f32>, luma: f32, sat: f32) -> f32 {
    // atan2 has no value at zero.
    if all(j.yz == vec2<f32>(0.0)) { return 1.0; }
    var hue = degrees(atan2(j.z, j.y));
    hue += select(0.0, 360.0, hue < LIMIT[0].x);
    hue += select(0.0, 360.0, hue < LIMIT[0].x);
    var i = 0u;
    for (var n = 1u; n < 6u; n++) { i = select(i, n, LIMIT[n].x <= hue); }
    let at = LIMIT[i];
    let next = LIMIT[(i + 1u) % 6u];
    let u = (hue - at.x) / (next.x - at.x + select(0.0, 360.0, i == 5u));
    let limit = mix(at.y, next.y, u) + at.z * u * (1.0 - u);
    let light = min(j.x, 1.0);
    let jz = 0.44 * light / (1.0 - 0.56 * light);
    let near = length(j.yz) / (limit * pow(max(jz, 1e-9), 0.4));
    let more = 3.0 * (sat - 1.0) * min(luma + 2.0 * near, 1.0);
    return max((1.0 + more) / (1.0 + more * near), 1.0);
}

fn saturate_even(b: u32, v: vec3<f32>, sat: f32) -> vec3<f32> {
    let luma = dot(p3(b + N_HDR_TO_XYZ + 3u), v);
    if luma <= 0.0 { return v; }
    let j = jz_from_xyz(max(apply(b + N_HDR_TO_XYZ, v), vec3<f32>(0.0)));
    var k = sat;
    if sat > 1.0 { k = boost(j, luma, sat); }
    if k == 1.0 { return v; }
    let o = jz_to_xyz(j * vec3<f32>(1.0, k, k));
    return apply(b + N_HDR_FROM_XYZ, max(o, vec3<f32>(0.0)));
}

const BALANCE_BLACK: f32 = 0.002;

fn balance(b: u32, v: vec3<f32>, by: vec2<f32>, share: f32) -> vec3<f32> {
    let luma = dot(p3(b + N_HDR_TO_XYZ + 3u), v);
    if share <= 0.0 || luma <= 0.0 { return v; }
    let even = clamp(apply(b + N_HDR_TO_XYZ, v) / luma, vec3<f32>(0.0), vec3<f32>(1e4));
    let o = max(jz_to_xyz(jz_from_xyz(even) + vec3<f32>(0.0, by)), vec3<f32>(0.0));
    return mix(v, apply(b + N_HDR_FROM_XYZ, vec3<f32>(o.x, 1.0, o.z) * luma), share);
}

fn hdr_wheels(b: u32, lin: vec3<f32>) -> vec3<f32> {
    let weights = p3(b + N_HDR_TO_XYZ + 3u);
    let luma = dot(weights, lin);
    let stops = log2(max(dot(weights, abs(lin)), 1e-6) / 0.18);
    // Exposure and balance.
    var sum = p3(b + N_HDR_GLOBAL);
    let past_pivot = stops - P[b + N_HDR_PIVOT];
    sum.x += min(P[b + N_HDR_CONTRAST] * past_pivot, max(16.0 - past_pivot, 0.0));
    var sat = P[b + N_HDR_SAT];
    for (var z = 0u; z < 6u; z++) {
        let at = b + N_HDR_ZONES + z * 6u;
        let past = stops - P[at + 4u];
        let w = zone(select(past, -past, z < 3u), P[at + 5u]);
        sum += w * p3(at);
        sat *= mix(1.0, P[at + 3u], w);
    }
    for (var i = 0u; i < pu(b + N_HDR_COUNT); i++) {
        let at = pu(b + N_HDR_MORE) + i * 7u;
        let past = stops - P[at + 4u];
        let w = zone(select(-past, past, P[at + 6u] > 0.0), P[at + 5u]);
        sum += w * p3(at);
        sat *= mix(1.0, P[at + 3u], w);
    }
    var v = lin;
    if any(sum.yz != vec2<f32>(0.0)) {
        v = balance(b, v, sum.yz, clamp(luma / BALANCE_BLACK, 0.0, 1.0));
    }
    if sat != 1.0 { v = saturate_even(b, v, sat); }
    v *= exp2(sum.x);
    return v + P[b + N_HDR_BLACK] * clamp(1.0 - dot(weights, v) / 0.36, 0.0, 1.0);
}

fn lgg(x: vec4<f32>, offset: vec4<f32>, lift: vec4<f32>, gain: vec4<f32>, inv_gamma: vec4<f32>) -> vec4<f32> {
    let v = gain * (x + lift * (1.0 - x)) + offset;
    // Mirrored below zero, so dark colors stay in order.
    return sign(v) * pow(max(abs(v), vec4<f32>(1e-30)), inv_gamma);
}

fn primaries(b: u32, flags: u32, x: vec3<f32>) -> vec3<f32> {
    var v = vec4<f32>(x, dot(LUMA, x));
    if (flags & F_PRIMARY) != 0u {
        v = lgg(v,
            vec4<f32>(p3(b + N_OFFSET), P[b + N_Y_OFFSET]),
            vec4<f32>(p3(b + N_LIFT), P[b + N_Y_LIFT]),
            vec4<f32>(p3(b + N_GAIN), P[b + N_Y_GAIN]),
            vec4<f32>(p3(b + N_INV_GAMMA), P[b + N_Y_INV_GAMMA]));
    }
    if (flags & F_CONTRAST) != 0u { v = contrast(b, flags, v); }
    if (flags & F_CURVES) != 0u {
        for (var c = 0u; c < 4u; c++) {
            let at = P[b + N_CURVES + c];
            if at >= 0.0 { v[c] = curve(u32(at), v[c]); }
        }
    }
    return v.xyz + (v.w - dot(LUMA, v.xyz)) * P[b + N_LUM_MIX];
}

fn s_curve(b: u32, d: vec4<f32>, beyond: vec4<f32>) -> vec4<f32> {
    let k = p4(b + N_S_CURVE);
    let end = P[b + N_S_CURVE + 4u];
    let first = d < vec4<f32>(k.x);
    let last = d >= vec4<f32>(k.x + 0.25);
    let start = select(select(vec4<f32>(k.x), vec4<f32>(k.x + 0.25), last), vec4<f32>(0.0), first);
    let width = select(select(vec4<f32>(0.25), vec4<f32>(0.75 - k.x), last), vec4<f32>(k.x), first);
    let low = select(select(vec4<f32>(k.y), vec4<f32>(k.y + 0.25), last), vec4<f32>(0.0), first);
    let rise = select(select(vec4<f32>(0.25), vec4<f32>(0.75 - k.y), last), vec4<f32>(k.y), first);
    let from_ = width * select(select(vec4<f32>(k.z), vec4<f32>(k.w), last), vec4<f32>(P[b + N_CONTRAST]), first);
    let to = width * select(select(vec4<f32>(k.w), vec4<f32>(end), last), vec4<f32>(k.z), first);
    let u = (d - start) / width;
    let inside = low + u * (from_ + u * (3.0 * rise - 2.0 * from_ - to + u * (from_ + to - 2.0 * rise)));
    return select(min(inside, vec4<f32>(1.0)), 1.0 + beyond * (d - 1.0), d >= vec4<f32>(1.0));
}

fn contrast(b: u32, flags: u32, x: vec4<f32>) -> vec4<f32> {
    let pivot = P[b + N_PIVOT];
    if (flags & F_S_CURVE) == 0u { return pivot + (x - pivot) * P[b + N_CONTRAST]; }
    let below = x < vec4<f32>(pivot);
    let size = select(vec4<f32>(1.0 - pivot), vec4<f32>(-pivot), below);
    let beyond = select(vec4<f32>(P[b + N_S_CURVE + 6u]), vec4<f32>(P[b + N_S_CURVE + 5u]), below);
    return pivot + size * s_curve(b, (x - pivot) / size, beyond);
}

// See shadows, highlights and tones in point.rs.
fn shadows(y: f32, power: f32, end: f32) -> f32 {
    let t = 8.0 * y - 7.5;
    if t >= 1.0 { return 0.0; }
    if t <= 0.0 { return (1.0 - y / 2.0) * (pow1(y, power) - y); }
    return end * (1.0 - t) * (1.0 - t * (0.592 - 0.127 * t));
}

fn highlights(y: f32, power: f32, end: f32) -> f32 {
    if y > 1.875 { return end * max(2.0 - y, 0.0) * 8.0; }
    return y / 2.0 * (2.0 - 2.0 * pow1(1.0 - y / 2.0, power) - y);
}

fn tones(b: u32, x: vec3<f32>, area: vec2<f32>) -> vec3<f32> {
    let own = dot(LUMA, x);
    let y = area.x * own + area.y;
    var ratio = mix(P[b + N_BLACKS], P[b + N_BLACKS + 1u], max(y / 0.004, 0.0));
    if y >= 0.004 {
        let low = shadows(y, P[b + N_SHADOWS], P[b + N_TONE_ENDS]);
        let high = highlights(y, P[b + N_HIGHLIGHTS], P[b + N_TONE_ENDS + 1u]);
        ratio = 1.0 + (low + high) / y;
    }
    let o = x * max(ratio, 1.0) - y * (1.0 - min(ratio, 1.0));
    let now = dot(LUMA, o);
    return o + P[b + N_DETAIL] * max(now * (2.0 - now), 0.0) * (own - y);
}

fn color_boost(b: u32, x: vec3<f32>) -> vec3<f32> {
    let y = dot(LUMA, x);
    let off = x - (x.x + x.y + x.z) / 3.0;
    let far2 = max(1.5 * dot(off, off), 1e-10);
    return y + (x - y) * max(1.0 + P[b + N_BOOST] * pow(far2, -0.3), 0.0);
}

fn curve(at: u32, x: f32) -> f32 {
    let last = f32(CURVE_SIZE - 1u);
    let p = x * last;
    let i = u32(clamp(p, 0.0, last - 1.0));
    let a = P[at + i];
    return a + (P[at + i + 1u] - a) * (p - f32(i));
}

fn soft_clip(b: u32, x: vec3<f32>) -> vec3<f32> {
    let c = p4(b + N_CLIP);
    return c.x + bend(x - bend(x - c.y, c.w) - c.x, c.z);
}

// Lightness, hue in turns, saturation.
fn perceive(b: u32, lin: vec3<f32>) -> vec3<f32> {
    let t = cbrt3(apply(b + N_TO_LMS, lin));
    let l = dot(vec3<f32>(0.21045426, 0.7936178, -0.004072047), t);
    let u = dot(vec3<f32>(1.9779985, -2.4285922, 0.4505937), t);
    let v = dot(vec3<f32>(0.025904037, 0.78277177, -0.80867577), t);
    var hue = 0.0;
    if u != 0.0 || v != 0.0 { hue = atan2(v, u) / TAU; }
    return vec3<f32>(l, hue - floor(hue), length(vec2<f32>(u, v)) / max(l, 1e-4) * SATURATION_SCALE);
}

fn hue_table(at: u32, x: f32) -> vec3<f32> {
    let p = clamp(x, 0.0, 1.0) * f32(HUE_TABLE - 1u);
    let i = min(u32(p), HUE_TABLE - 2u);
    return mix(p3(at + i * 3u), p3(at + i * 3u + 3u), p - f32(i));
}

fn axis_table(at: u32, stride: u32, x: f32, k: u32) -> f32 {
    let p = clamp(x, 0.0, 1.0) * f32(AXIS_TABLE - 1u);
    let i = min(u32(p), AXIS_TABLE - 2u);
    return mix(P[at + i * stride + k], P[at + (i + 1u) * stride + k], p - f32(i));
}

fn warp(at: u32, hue: f32, sat: f32) -> vec3<f32> {
    let h = hue * f32(WARP_HUES);
    let s = clamp(sat, 0.0, 1.0) * f32(WARP_SATS - 1u);
    let h0 = u32(h) % WARP_HUES;
    let s0 = min(u32(s), WARP_SATS - 2u);
    let h1 = (h0 + 1u) % WARP_HUES;
    let a = at + (h0 * WARP_SATS + s0) * 3u;
    let c = at + (h1 * WARP_SATS + s0) * 3u;
    let th = h - floor(h);
    return mix(mix(p3(a), p3(c), th), mix(p3(a + 3u), p3(c + 3u), th), s - f32(s0));
}

fn pinned(b: u32, at: vec2<f32>, lightness: f32) -> vec3<f32> {
    let first = pu(b + N_PINS);
    let count = pu(b + N_PIN_COUNT);
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var left = 1.0;
    for (var i = 0u; i < count; i++) {
        let p = first + i * PIN;
        let range = P[p + 5u];
        let near = 1.0 - ramp(range * 0.2, range, distance(at, vec2<f32>(P[p], P[p + 1u])));
        if near <= 0.0 { continue; }
        let k = near / max(1.0 - near, 1e-4);
        let above = ramp(P[p + 8u] - PIN_BLEND, P[p + 8u] + PIN_BLEND, lightness);
        sum += p3(p + 2u) * mix(P[p + 6u], P[p + 7u], above) * k;
        total += k;
        left *= 1.0 - near;
    }
    return sum / max(total, 1e-6) * (1.0 - left);
}

fn axis_warp(at: u32, chroma: f32, luma: f32) -> vec2<f32> {
    let p = clamp(vec2<f32>(chroma * 0.5 + 0.5, luma), vec2<f32>(0.0), vec2<f32>(1.0)) * f32(AXIS_GRID - 1u);
    let i = min(vec2<u32>(p), vec2<u32>(AXIS_GRID - 2u));
    let t = p - vec2<f32>(i);
    let a = at + (i.x * AXIS_GRID + i.y) * 2u;
    let c = a + AXIS_GRID * 2u;
    let low = mix(vec2<f32>(P[a], P[a + 1u]), vec2<f32>(P[c], P[c + 1u]), t.x);
    let high = mix(vec2<f32>(P[a + 2u], P[a + 3u]), vec2<f32>(P[c + 2u], P[c + 3u]), t.x);
    return mix(low, high, t.y);
}

fn perceptual_tools(b: u32, x: vec3<f32>) -> vec3<f32> {
    let t = tf(b + N_TF);
    let v = perceive(b, decode(t, x));
    var hue = v.y;
    var sat = v.z;
    var stops = 0.0;
    let colored = ramp(0.0, 0.08, v.z);
    if P[b + N_HUE_LUT] >= 0.0 {
        let e = hue_table(pu(b + N_HUE_LUT), v.y);
        hue += e.x;
        sat *= e.y;
        stops += e.z * colored;
    }
    if P[b + N_LUM_LUT] >= 0.0 { sat *= axis_table(pu(b + N_LUM_LUT), 1u, dot(LUMA, x), 0u); }
    if P[b + N_SAT_LUT] >= 0.0 {
        let at = pu(b + N_SAT_LUT);
        sat *= axis_table(at, 2u, v.z, 0u);
        stops += axis_table(at, 2u, v.z, 1u);
    }
    var uv = sat * vec2<f32>(cos(hue * TAU), sin(hue * TAU));
    if P[b + N_WARP] >= 0.0 {
        let d = warp(pu(b + N_WARP), hue - floor(hue), sat);
        uv += d.xy;
        stops += d.z;
    }
    if P[b + N_PIN_COUNT] > 0.0 {
        let d = pinned(b, uv, v.x);
        uv += d.xy;
        stops += d.z;
    }
    var lift = 0.0;
    for (var i = 0u; i < 2u; i++) {
        if P[b + N_AXIS + i] < 0.0 { continue; }
        let dir = vec2<f32>(P[b + N_AXIS_DIR + i * 2u], P[b + N_AXIS_DIR + i * 2u + 1u]);
        let d = axis_warp(pu(b + N_AXIS + i), dot(uv, dir), dot(LUMA, x));
        // Colors far to the side of the axis are of other hues.
        let near = 1.0 - ramp(0.15, 0.5, abs(uv.y * dir.x - uv.x * dir.y));
        uv += d.x * near * dir;
        lift += d.y * near;
    }
    let ab = uv * max(v.x, 1e-4) / SATURATION_SCALE;
    let lms = (v.x + vec3<f32>(
        dot(vec2<f32>(0.39633778, 0.21580376), ab),
        dot(vec2<f32>(-0.105561346, -0.06385417), ab),
        dot(vec2<f32>(-0.08948418, -1.2914855), ab),
    )) * exp2(stops / 3.0);
    return encode(t, apply(b + N_FROM_LMS, lms * lms * lms)) + lift;
}

// Length, luma and distance from grey, see point.rs.
fn arrow(x: vec3<f32>) -> vec3<f32> {
    let luma = max(key_axes(x).x, 0.0);
    let off = x - (x.x + x.y + x.z) / 3.0;
    let across = sqrt(dot(off, off));
    return vec3<f32>(sqrt(luma * luma + across * across), luma, across);
}

fn depth_share(length: f32, depth: f32) -> f32 {
    if depth == 0.0 { return 1.0; }
    let near = min(length, 1.0);
    let far = (select(1.0 - near, near, depth > 0.0) + 0.05) / depth;
    return 1.0 - exp(-far * far);
}

fn color_slice(b: u32, source: vec3<f32>) -> vec3<f32> {
    let side_ways = 0.8660254 * (source.y - source.z);
    let along = source.x - 0.5 * (source.y + source.z);
    var turns = 0.0;
    if side_ways != 0.0 || along != 0.0 { turns = atan2(side_ways, along) / TAU; }
    let p = (turns - floor(turns)) * f32(SLICE_TABLE - 1u);
    let i = min(u32(p), SLICE_TABLE - 2u);
    let at = pu(b + N_SLICE) + i * 5u;
    let e = mix(p4(at), p4(at + 5u), p - f32(i));
    let vibrance = mix(P[at + 4u], P[at + 9u], p - f32(i));
    let depths = p3(b + N_SLICE_MIX);
    let size = arrow(source).x;

    var hi = max(source.x, max(source.y, source.z));
    var lo = min(source.x, min(source.y, source.z));
    let mid = source.x + source.y + source.z - hi - lo;
    let share = depth_share(size, depths.x);
    let depth = share * e.w * ((hi - mid) + 0.5 * (mid - lo));
    var x = lo + (source - lo) * (1.0 + share * (vibrance - 1.0));
    let side = (1.0 - e.x) / 3.0;
    let lean = e.y * 0.57735027;
    x = (1.0 + 2.0 * e.x) / 3.0 * x + (side - lean) * x.yzx + (side + lean) * x.zxy - depth;
    if abs(e.z - 1.0) < 1e-5 { return x; }

    hi = max(x.x, max(x.y, x.z));
    lo = min(x.x, min(x.y, x.z));
    var more = (e.z - 1.0) * depth_share(size, depths.y);
    if more > 0.0 { more *= 1.5 * (1.0 - clamp((hi - lo) / max(hi, 1e-6), 0.0, 1.0)); }
    let k = 1.0 + more;
    let seen = max(x, vec3<f32>(0.0));
    let a = arrow(seen);
    let angle = k * atan2(a.z, max(a.y, 1e-9));
    let turned = a.x * (cos(angle) + sin(angle) / max(a.z, 1e-9) * (seen - a.y));
    return mix(hi + k * (x - hi), turned, depths.z);
}

const PIN_BLEND: f32 = 0.2;
const SPILL_SLOPE: f32 = 1.6;

fn despill(b: u32, x: vec3<f32>) -> vec3<f32> {
    let t = tf(b + N_TF);
    let c = cbrt3(apply(b + N_TO_LMS, decode(t, x)));
    let l = dot(vec3<f32>(0.21045426, 0.7936178, -0.004072047), c);
    var ab = vec2<f32>(
        dot(vec3<f32>(1.9779985, -2.4285922, 0.4505937), c),
        dot(vec3<f32>(0.025904037, 0.78277177, -0.80867577), c),
    );
    let screen = p3(b + N_DESPILL);
    let beside = abs(ab.y * screen.x - ab.x * screen.y);
    let extra = max(dot(ab, screen.xy) - beside * SPILL_SLOPE, 0.0) * screen.z;
    if extra == 0.0 { return x; }
    ab -= extra * screen.xy;
    let lms = l + vec3<f32>(
        dot(vec2<f32>(0.39633778, 0.21580376), ab),
        dot(vec2<f32>(-0.105561346, -0.06385417), ab),
        dot(vec2<f32>(-0.08948418, -1.2914855), ab),
    );
    return encode(t, apply(b + N_FROM_LMS, lms * lms * lms));
}

const EVEN_DARK: f32 = 0.05;

fn even_out(b: u32, x: vec3<f32>) -> vec3<f32> {
    let t = tf(b + N_TF);
    let c = cbrt3(apply(b + N_TO_LMS, decode(t, x)));
    var l = dot(vec3<f32>(0.21045426, 0.7936178, -0.004072047), c);
    let ab = vec2<f32>(
        dot(vec3<f32>(1.9779985, -2.4285922, 0.4505937), c),
        dot(vec3<f32>(0.025904037, 0.78277177, -0.80867577), c),
    );
    let to = vec2<f32>(P[b + N_EVEN], P[b + N_EVEN + 1u]);
    let share = p3(b + N_EVEN_SHARE);
    // atan2 of two zeros is undefined in WGSL.
    let along = dot(ab, to);
    let beside = ab.y * to.x - ab.x * to.y;
    let angle = select(atan2(beside, along), 0.0, along == 0.0 && beside == 0.0);
    let s = length(ab) / max(l, EVEN_DARK);
    let alike = 1.0 - ramp(1.5, 2.3, abs(angle));
    let colored = s / (s + 0.02 * share.y + 1e-9);
    let turn = angle * (1.0 - share.x * alike) * colored;
    l = mix(l, P[b + N_EVEN_L], share.z);
    let e = vec2<f32>(cos(turn), sin(turn));
    let lab = mix(s, P[b + N_EVEN_S], share.y) * max(l, EVEN_DARK)
        * vec2<f32>(to.x * e.x - to.y * e.y, to.y * e.x + to.x * e.y);
    let lms = l + vec3<f32>(
        dot(vec2<f32>(0.39633778, 0.21580376), lab),
        dot(vec2<f32>(-0.105561346, -0.06385417), lab),
        dot(vec2<f32>(-0.08948418, -1.2914855), lab),
    );
    return encode(t, apply(b + N_FROM_LMS, lms * lms * lms));
}

fn before_tone(b: u32, flags: u32, x: vec3<f32>) -> vec3<f32> {
    var o = x;
    if (flags & F_DESPILL) != 0u { o = despill(b, o); }
    if P[b + N_EVEN_L] > 0.0 { o = even_out(b, o); }
    if (flags & F_WHITE) != 0u {
        let t = tf(b + N_TF);
        o = encode(t, apply(b + N_WHITE, decode(t, o)));
    }
    return o;
}

// Every pixel is an area of its own.
const ALONE = vec2<f32>(1.0, 0.0);

fn grade(b: u32, x: vec3<f32>, area: vec2<f32>) -> vec3<f32> {
    let flags = pu(b + N_FLAGS);
    var o = before_tone(b, flags, x);
    if (flags & F_TONE) != 0u { o = tones(b, o, area); }
    if (flags & F_BOOST) != 0u { o = color_boost(b, o); }
    if (flags & F_HDR) != 0u {
        let t = tf(b + N_TF);
        o = encode(t, hdr_wheels(b, decode(t, o)));
    }
    if (flags & (F_PRIMARY | F_CONTRAST | F_CURVES)) != 0u { o = primaries(b, flags, o); }
    if (flags & F_LOG_WHEELS) != 0u {
        o = vec3<f32>(curve(pu(b + N_LOG), o.x), curve(pu(b + N_LOG + 1u), o.y), curve(pu(b + N_LOG + 2u), o.z));
    }
    if (flags & F_SATURATION) != 0u { o = apply(b + N_SATURATION, o); }
    if (flags & F_MIXER) != 0u {
        var m = apply(b + N_MIXER, o);
        if (flags & F_PRESERVE_LUM) != 0u { m += dot(LUMA, o) - dot(LUMA, m); }
        o = m;
    }
    if (flags & F_SLICE) != 0u { o = color_slice(b, o); }
    if (flags & F_PERCEPTUAL) != 0u { o = perceptual_tools(b, o); }
    if (flags & F_SOFT_CLIP) != 0u { o = soft_clip(b, o); }
    return o;
}

// ── Key ─────────────────────────────────────────────────────────────────────

// Rises over `soft`, half way up at zero.
fn edge(d: f32, soft: f32) -> f32 { return ramp(-soft * 0.5, soft * 0.5, d); }

fn key_axes(x: vec3<f32>) -> vec3<f32> {
    let y = dot(LUMA_601, x);
    return vec3<f32>(y, (x.z - y) / 0.886, (x.x - y) / 0.701);
}

// Between edges: where the selection starts, is full, begins to fade and ends.
fn band(at: u32, x: f32) -> f32 {
    let e = p4(at);
    return ramp(e.x, e.y, x) * (1.0 - ramp(e.z, e.w, x));
}

fn falloff(d: f32, reach: f32, soft: f32) -> f32 {
    return clamp(1.0 - (d - reach) / max(soft, 1e-4), 0.0, 1.0);
}

fn from_stroke(at: u32, p: vec2<f32>) -> f32 {
    // Everything inside the outline is as good as a sample.
    return max(polygon_distance(pu(at + S_POINTS), pu(at + S_COUNT), p), 0.0);
}

fn near_stroke(b: u32, at: u32, p: vec2<f32>) -> f32 {
    let fade = p2(at + S_NEAR);
    let steps = P[b + N_Q_STEPS];
    let d = from_stroke(at, p);
    if steps == 0.0 { return falloff(d, fade.x, fade.y); }
    let full = P[b + N_Q_FULL];
    if d > max(full, fade.x + fade.y) + 1.5 / steps { return 0.0; }
    // Between the entries of a table.
    let cell = floor(p * steps);
    let part = p * steps - cell;
    var entry: vec4<f32>;
    for (var i = 0u; i < 4u; i++) {
        let d = from_stroke(at, (cell + vec2<f32>(f32(i & 1u), f32(i >> 1u))) / steps);
        entry[i] = select(falloff(d, fade.x, fade.y), 1.0, d <= full);
    }
    let rows = mix(entry.xz, entry.yw, part.x);
    return mix(rows.x, rows.y, part.y);
}

fn qualify(b: u32, x: vec3<f32>) -> f32 {
    let mode = pu(b + N_Q_MODE);
    if mode == 1u {
        return min(min(band(b + N_Q_RGB, x.x), band(b + N_Q_RGB + 4u, x.y)), band(b + N_Q_RGB + 8u, x.z));
    }
    let p = key_axes(x);
    let lum = band(b + N_Q_LUM, p.x);
    if mode == 2u { return lum; }
    if mode == 0u {
        let saturation = length(p.yz);
        let color = band(b + N_Q_SAT, saturation);
        // What is left of a grey after rounding has no hue.
        var turns = 0.0;
        if saturation > 1e-6 { turns = atan2(p.z, p.y) / TAU; }
        let d = fract(turns - P[b + N_Q_CENTER] + 2.5) - 0.5;
        return min(lum, color * band(b + N_Q_HUE, d));
    }
    let first = pu(b + N_Q_STROKES);
    let n = pu(b + N_Q_COUNT);
    var k = 0.0;
    for (var i = 0u; i < n; i++) {
        let at = first + i * S_LEN;
        let e = p4(at + S_LUM);
        let lum = falloff(abs(p.x - e.x), e.y, select(e.w, e.z, p.x < e.x));
        let near = near_stroke(b, at, p.yz)
            * (lum + P[b + N_Q_ROUND] * lum * lum * (1.0 - lum));
        k = select(max(k, near), min(k, 1.0 - near), P[at + S_SUBTRACT] != 0.0);
    }
    return k;
}

fn clip_matte(b: u32, k: f32) -> f32 {
    let r = p2(b + N_Q_LEVELS);
    return clamp((k - r.x) / max(r.y - r.x, 1e-4), 0.0, 1.0);
}

fn tone_matte(b: u32, k: f32, x: vec3<f32>) -> f32 {
    let tone = p3(b + N_Q_TONE);
    if all(tone == vec3<f32>(0.0)) { return k; }
    let y = clamp(dot(LUMA, x), 0.0, 1.0);
    let rest = 1.0 - y;
    let more = 4.0 * dot(tone, vec3<f32>(rest * rest * rest, 3.0 * y * rest, y * y * y));
    return clamp(k * (1.0 + more), 0.0, 1.0);
}

fn finish_matte(b: u32, matte: f32) -> f32 {
    let edge = P[b + N_Q_IN_OUT];
    return clamp((matte - max(-edge, 0.0)) / max(1.0 - abs(edge), 1e-4), 0.0, 1.0);
}

fn polygon_distance(at: u32, n: u32, p: vec2<f32>) -> f32 {
    var d = 1e9;
    var inside = false;
    var b = vec2<f32>(P[at + n * 2u - 2u], P[at + n * 2u - 1u]);
    for (var i = 0u; i < n; i++) {
        let a = vec2<f32>(P[at + i * 2u], P[at + i * 2u + 1u]);
        let e = b - a;
        let w = p - a;
        let v = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
        d = min(d, dot(v, v));
        if (a.y > p.y) != (b.y > p.y) {
            if p.x < e.x * w.y / e.y + a.x { inside = !inside; }
        }
        b = a;
    }
    return select(sqrt(d), -sqrt(d), inside);
}


fn window_mask(w: u32, site: vec2<f32>, height: f32) -> f32 {
    let px = 1.0 / height;
    let q = site * px - vec2<f32>(P[w + W_CENTER], P[w + W_CENTER + 1u]);
    let cs = P[w + W_COS];
    let sn = P[w + W_SIN];
    var u = q.x * cs + q.y * sn;
    var v = q.y * cs - q.x * sn;
    // How much of the window a pixel covers along its axes.
    var fine = vec2<f32>(px);
    var seen = 1.0;
    if P[w + W_BENT] != 0.0 {
        let m = w + W_PLANE;
        let last = p3(m + 6u);
        let far = dot(last, vec3<f32>(q, 1.0));
        // Nothing lies behind the horizon.
        seen = select(0.0, 1.0, far > 1e-4);
        let k = 1.0 / max(far, 1e-4);
        u = dot(p3(m), vec3<f32>(q, 1.0)) * k;
        v = dot(p3(m + 3u), vec3<f32>(q, 1.0)) * k;
        fine = px * k * vec2<f32>(length(p2(m) - u * last.xy), length(p2(m + 3u) - v * last.xy));
    }
    let size = vec2<f32>(P[w + W_SIZE], P[w + W_SIZE + 1u]);
    let soft = max(p4(w + W_SOFT), fine.xxyy);
    let round = max(P[w + W_SOFT], max(fine.x, fine.y));
    var m = 0.0;
    switch pu(w + W_KIND) {
        case 0u: {
            m = edge(u + size.x, soft.x) * edge(size.x - u, soft.y)
                * edge(v + size.y, soft.z) * edge(size.y - v, soft.w);
        }
        case 1u: {
            // Distance from the center in units of the radius. The center is always
            // fully selected, however soft the edge.
            let half = round * 0.5 / min(size.x, size.y);
            m = 1.0 - ramp(max(1.0 - half, 0.0), 1.0 + half, length(vec2<f32>(u, v) / size));
        }
        case 2u: {
            let at = vec2<f32>(u, v);
            let bounds = p4(w + W_BOUNDS);
            if all(at >= bounds.xy) && all(at <= bounds.zw) {
                let d = polygon_distance(pu(w + W_POINTS), pu(w + W_COUNT), at);
                let inner = max(P[w + W_SOFT + 1u], max(fine.x, fine.y));
                m = 1.0 - edge(d, select(inner, round, d > 0.0));
            }
        }
        default: { m = edge(v, round); }
    }
    m *= seen;
    return select(m, 1.0 - m, P[w + W_INVERT] != 0.0) * P[w + W_OPACITY];
}

// Two selections as one, with a rounded change between close values. Can exceed 1.
fn join_masks(a: f32, b: f32) -> f32 {
    let near = max(0.5 - abs(a - b), 0.0);
    return (max(a, b) + 0.5 * near * near - 0.125) * (8.0 / 7.0);
}

fn limit_mask(a: f32, b: f32) -> f32 { return 1.0 - join_masks(1.0 - a, 1.0 - b); }

fn adjust_key(k: f32, how: vec3<f32>) -> f32 {
    let r = clamp(k * how.x + how.y, 0.0, 1.0);
    return select(r, 1.0 - r, how.z != 0.0);
}

fn windows(b: u32, site: vec2<f32>, height: f32) -> f32 {
    let n = pu(b + N_WINDOW_COUNT);
    if n == 0u { return 1.0; }
    let first = pu(b + N_WINDOWS);
    var m = window_mask(first, site, height);
    if pu(first + W_MODE) == 1u { m = 1.0 - m; }
    for (var i = 1u; i < n; i++) {
        let w = first + i * W_LEN;
        let k = window_mask(w, site, height);
        switch pu(w + W_MODE) {
            case 0u: { m = join_masks(m, k); }
            case 1u: { m = 1.0 - join_masks(1.0 - m, k); }
            default: { m = limit_mask(m, k); }
        }
    }
    return m;
}

// `matte` < 0 means the qualifier is evaluated here.
fn key(b: u32, x: vec3<f32>, site: vec2<f32>, height: f32, matte: f32, linked: f32) -> f32 {
    let flags = pu(b + N_FLAGS);
    if (flags & F_KEYED) == 0u { return 1.0; }
    let windowed = pu(b + N_WINDOW_COUNT) > 0u;
    let masked = (flags & F_MASKED) != 0u;
    let qualified = (flags & F_QUALIFIER) != 0u;
    // The node's own mask joins the others as a connected key does.
    let has_input = (flags & F_LINKED) != 0u || (masked && (windowed || qualified));
    var k = windows(b, site, height);
    if qualified || has_input {
        let how = p4(b + N_KEY_QUALIFIER);
        var q = 0.0;
        if qualified {
            q = matte;
            if q < 0.0 { q = tone_matte(b, clip_matte(b, qualify(b, x)), x); }
            q = adjust_key(finish_matte(b, q), how.xyz);
        }
        let how_input = p4(b + N_KEY_INPUT);
        let input = select(adjust_key(linked, how_input.xyz), linked, masked);
        let input_adds = !masked && how_input.w != 0.0;
        // The first selection is joined with nothing, which bends it a little. Only a
        // qualifier alone, as it comes, is taken without that.
        if !windowed { k = select(q, input, has_input); }
        let plain = all(how.xyz == vec3<f32>(1.0, 0.0, 0.0)) && pu(b + N_Q_MODE) != 2u;
        if windowed || has_input || !plain { k = join_masks(k, 0.0); }
        // What adds comes before what limits.
        let q_left = qualified && (windowed || has_input);
        let input_left = has_input && windowed;
        if q_left && how.w != 0.0 { k = join_masks(k, q); }
        if input_left && input_adds { k = join_masks(k, input); }
        if q_left && how.w == 0.0 { k = limit_mask(k, q); }
        if input_left && !input_adds { k = limit_mask(k, input); }
    }
    k = clamp(k, 0.0, 1.0);
    if !has_input { k *= linked; }
    return adjust_key(k, p3(b + N_KEY_OUTPUT));
}

// ── Node output ─────────────────────────────────────────────────────────────

fn hash3(p: vec2<i32>, seed: u32) -> vec3<f32> {
    var v = vec3<u32>(u32(p.x), u32(p.y), seed) * 1664525u + 1013904223u;
    for (var i = 0; i < 2; i++) {
        v.x += v.y * v.z;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        v ^= v >> vec3<u32>(16u);
    }
    return vec3<f32>(v >> vec3<u32>(8u)) / 16777216.0 - 0.5;
}

fn cloud_layer(p: vec3<f32>, around: i32, seed: u32) -> f32 {
    let cell = floor(p);
    var t = p - cell;
    t = t * t * (3.0 - 2.0 * t);
    let c = vec3<i32>(cell);
    var sheets: array<f32, 2>;
    for (var k = 0; k < 2; k++) {
        var rows: array<f32, 2>;
        for (var j = 0; j < 2; j++) {
            var x = vec2<i32>(c.x, c.x + 1);
            if around > 0 { x = ((x % around) + around) % around; }
            let s = u32(c.z + k) ^ seed;
            rows[j] = mix(hash3(vec2<i32>(x.x, c.y + j), s).x, hash3(vec2<i32>(x.y, c.y + j), s).x, t.x);
        }
        sheets[k] = mix(rows[0], rows[1], t.y);
    }
    return mix(sheets[0], sheets[1], t.z);
}

// Uneven haze, 0..1, that changes with the third coordinate. The first repeats after
// `around` steps, unless that is 0.
fn clouds(p: vec3<f32>, around: i32) -> f32 {
    let coarse = cloud_layer(p, around, 0x5bd10000u);
    let fine = cloud_layer(p * 2.0, around * 2, 0x2f7a0000u);
    return clamp(0.5 + 1.4 * coarse + 0.7 * fine, 0.0, 1.0);
}

fn square(v: f32) -> f32 { return v * v; }
fn eased(v: f32) -> f32 {
    let t = clamp(v, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The light of a lens flare at a pixel.
fn flare(list: u32, at: vec2<f32>, height: f32) -> vec3<f32> {
    let stretch = P[list + FL_STRETCH];
    let from_light = at - vec2<f32>(P[list + FL_PLACE], P[list + FL_PLACE + 1u]);
    let d = vec2<f32>(from_light.x / stretch, from_light.y);
    let r = max(length(d), 1e-3);
    let turn = P[list + FL_TURN];
    let tint = vec3<f32>(P[list + FL_COLOR], P[list + FL_COLOR + 1u], P[list + FL_COLOR + 2u]);

    var white = P[list + FL_GLARE] / (1.0 + square(2.0 * r / height));
    white += P[list + FL_SPOT] * square(1.0 / (1.0 + square(r / P[list + FL_SPOT_SIZE])));
    if P[list + FL_STAR] > 0.0 {
        let rays = P[list + FL_RAYS];
        let step = 6.283185307 / rays;
        let a = atan2(d.y, d.x) - turn;
        let i = floor(a / step + 0.5);
        let off = a - i * step;
        let n = i32(rays);
        let index = ((i32(i) % n) + n) % n;
        let longest = P[list + FL_STAR_SIZE];
        let long = longest * (1.0 - P[list + FL_UNEVEN] * (hash3(vec2<i32>(index, 7), 3u).x + 0.5));
        let width = 0.6 + 0.006 * longest + 0.012 * r;
        white += P[list + FL_STAR] * exp(-square(r * sin(off) / width)) * exp(-3.0 * r / max(long, 1.0));
    }
    var sum = tint * white;
    let streak = vec3<f32>(P[list + FL_STREAK], P[list + FL_STREAK + 1u], P[list + FL_STREAK + 2u]);
    if streak.r + streak.g + streak.b > 0.0 {
        let thin = 0.6 + 0.0015 * height;
        let e = abs(from_light);
        let line = exp(-square(e.y / thin)) + 0.15 * exp(-e.y / (6.0 * thin));
        sum += streak * line * exp(-3.0 * e.x / P[list + FL_STREAK_SIZE]);
    }
    for (var i = 0u; i < u32(P[list + FL_COUNT]); i++) {
        let g = list + FL_LEN + i * G_LEN;
        let radius = P[g + G_RADIUS];
        let e = vec2<f32>((at.x - P[g + G_PLACE]) / radius / stretch, (at.y - P[g + G_PLACE + 1u]) / radius);
        let own = length(e);
        if own > 1.5 { continue; }
        var far = own;
        var k = 1.0;
        let angle = atan2(e.y, select(1.0, e.x, own > 1e-4));
        let shape = u32(P[g + G_SHAPE]);
        if shape == 1u {
            let half = 3.14159265 / P[list + FL_BLADES];
            var a = angle - turn;
            a = a - floor(a / (2.0 * half)) * 2.0 * half - half;
            far *= cos(a) / cos(half);
        } else if shape == 2u {
            k = square(clouds(vec3<f32>((angle / 6.283185307 + 0.5) * 90.0, own, 0.0), 90));
        }
        let soft = max(P[g + G_SOFT], 1.5 / radius);
        let cut = P[g + G_CUT];
        if cut != 0.0 {
            let way = vec2<f32>(P[list + FL_WAY], P[list + FL_WAY + 1u]);
            k *= eased((1.0 - length(e - way * cut * 1.5)) / max(soft, 0.2));
        }
        for (var c = 0u; c < 3u; c++) {
            let there = far / (1.0 + P[g + G_RAINBOW] * 0.15 * (f32(c) - 1.0));
            let near = min(there, 1.0);
            let body = P[g + G_MIDDLE] + (P[g + G_EDGE] - P[g + G_MIDDLE]) * near * near * near;
            sum[c] += tint[c] * P[g + G_COLOR + c] * body * k * eased((1.0 - there) / soft);
        }
    }
    return sum;
}

fn grain(b: u32, x: vec3<f32>, site: vec2<f32>, height: f32) -> vec3<f32> {
    let uv = site / max(P[b + N_GRAIN_SIZE] * height, 1.0);
    let i = vec2<i32>(floor(uv));
    let f = fract(uv);
    let t = f * f * (3.0 - 2.0 * f);
    let seed = pu(b + N_GRAIN_SEED);
    let n = mix(
        mix(hash3(i, seed), hash3(i + vec2<i32>(1, 0), seed), t.x),
        mix(hash3(i + vec2<i32>(0, 1), seed), hash3(i + vec2<i32>(1, 1), seed), t.x),
        t.y,
    );
    let grey = (n.x + n.y + n.z) / 3.0;
    let y = clamp(dot(LUMA, x), 0.0, 1.0);
    return x + P[b + N_GRAIN] * (0.25 + 3.0 * y * (1.0 - y)) * mix(vec3<f32>(grey), n, P[b + N_GRAIN_SAT]);
}

fn film_skin(x: vec3<f32>, amount: f32) -> vec3<f32> {
    let range = x.r - x.b;
    if amount == 0.0 || range <= 0.0 || x.g >= x.r || x.g <= x.b { return x; }
    let hue = (x.g - x.b) / range;
    let near = smoothstep(0.0, 0.6, hue) * (1.0 - smoothstep(0.6, 0.9, hue));
    let share = amount * near * min(range / 0.09, 1.0);
    let way = select(vec3<f32>(0.016, 0.013, 0.019), vec3<f32>(0.024, 0.025, 0.029), amount > 0.0);
    return x + share * way;
}

fn film_look(b: u32, m: u32, x: vec3<f32>, site: vec2<f32>, height: f32) -> vec3<f32> {
    var o = x;
    let stops = P[m + M_VIGNETTE];
    var light = P[m + M_LIGHT];
    if stops != 0.0 {
        // 1 in the corners, whatever the shape of the picture.
        let q = 2.0 * site / vec2<f32>(height * P[m + M_ASPECT], height) - 1.0;
        let start = P[m + M_FROM];
        let t = clamp((sqrt(dot(q, q) * 0.5) - start) / (1.0 - start), 0.0, 1.0);
        light *= exp2(-stops * t * t * (3.0 - 2.0 * t));
    }
    if light != 1.0 {
        let space = tf(b + N_TF);
        o = encode(space, decode(space, o) * light);
    }
    o = film_skin(o, P[m + M_SKIN]);
    // More dye takes light from the weaker channels; strong colors have most of it.
    let gap = max(o.x, max(o.y, o.z)) - o;
    o -= gap * P[m + M_RICHNESS] * exp(-3.0 * gap);
    let black = P[m + M_BLACK];
    let pivot = P[m + M_PIVOT];
    let silver = P[m + M_BLEACH];
    let y0 = dot(LUMA, o);
    o = mix(o, vec3<f32>(y0), 0.6 * silver) + 0.5 * silver * (y0 - pivot);
    let y = dot(LUMA, o);
    let dark = y < pivot;
    let side = min(select((y - pivot) / (1.0 - pivot), (pivot - y) / (pivot - black), dark), 1.0);
    o += p3(select(m + M_HIGHLIGHTS, m + M_SHADOWS, dark)) * side * (2.0 - side);
    let low = 1.0 - clamp((o - black) / (pivot - black), vec3<f32>(0.0), vec3<f32>(1.0));
    return o + 0.6 * P[m + M_FADE] * (pivot - black) * low * sqrt(low);
}

fn lut_3d(at: u32, n: u32, x: vec3<f32>) -> vec3<f32> {
    let p = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0)) * f32(n - 1u);
    let i = min(vec3<u32>(p), vec3<u32>(n - 2u));
    let f = p - vec3<f32>(i);
    let base = at + 3u * (i.x + n * (i.y + n * i.z));
    let step = vec3<u32>(3u, 3u * n, 3u * n * n);
    // Order the axes by decreasing fraction, then walk corner to corner.
    var fr = f;
    var st = step;
    if fr.x < fr.y { fr = fr.yxz; st = st.yxz; }
    if fr.y < fr.z { fr = fr.xzy; st = st.xzy; }
    if fr.x < fr.y { fr = fr.yxz; st = st.yxz; }
    let i1 = base + st.x;
    let i2 = i1 + st.y;
    let i3 = i2 + st.z;
    return l3(base) * (1.0 - fr.x) + l3(i1) * (fr.x - fr.y) + l3(i2) * (fr.y - fr.z) + l3(i3) * fr.z;
}

fn lut_1d(at: u32, n: u32, x: vec3<f32>) -> vec3<f32> {
    let p = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0)) * f32(n - 1u);
    let i = min(vec3<u32>(p), vec3<u32>(n - 2u));
    var o: vec3<f32>;
    for (var c = 0u; c < 3u; c++) {
        let a = L[at + i[c] * 3u + c];
        o[c] = a + (L[at + i[c] * 3u + 3u + c] - a) * (p[c] - f32(i[c]));
    }
    return o;
}

fn finish(b: u32, graded: vec3<f32>, site: vec2<f32>, height: f32) -> vec3<f32> {
    let flags = pu(b + N_FLAGS);
    var o = graded;
    let look = pu(b + N_FILM);
    if look != 0u { o = film_look(b, look, o, site, height); }
    if (flags & F_GRAIN) != 0u { o = grain(b, o, site, height); }
    let transform = pu(b + N_TRANSFORM);
    if transform != 0u { o = output_transform(transform, o); }
    if (flags & F_LUT) != 0u {
        let p = (o - p3(b + N_LUT_MIN)) * p3(b + N_LUT_SCALE);
        let at = pu(b + N_LUT);
        let n = pu(b + N_LUT_SIZE);
        var y: vec3<f32>;
        if pu(b + N_LUT_KIND) == 0u { y = lut_1d(at, n, p); } else { y = lut_3d(at, n, p); }
        o = mix(o, y, P[b + N_LUT_MIX]);
    }
    if transform != 0u { return o; }
    return from_node_space(b, o);
}

fn hard(b: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    return select(1.0 - 2.0 * (1.0 - b) * (1.0 - t), 2.0 * b * t, t < vec3<f32>(0.5));
}

fn ratio(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return a / select(max(b, vec3<f32>(1e-6)), min(b, vec3<f32>(-1e-6)), b < vec3<f32>(0.0));
}

// The color of one over the brightness of the other, both as YIQ.
fn recolor(color: vec3<f32>, light: vec3<f32>) -> vec3<f32> {
    let i = dot(vec3<f32>(0.596, -0.274, -0.322), color);
    let q = dot(vec3<f32>(0.212, -0.523, 0.311), color);
    return dot(LUMA_601, light) + vec3<f32>(0.956, -0.272, -1.105) * i + vec3<f32>(0.621, -0.647, 1.702) * q;
}

fn far_from_grey(c: vec3<f32>) -> f32 { return length(c - dot(c, vec3<f32>(1.0 / 3.0))); }

// `color` as far from grey as `strong`, with the luminance `y`.
fn strength(color: vec3<f32>, strong: vec3<f32>, y: f32) -> vec3<f32> {
    // What is left of a grey after rounding has no hue to strengthen.
    let own = far_from_grey(color);
    if own <= 1e-5 { return vec3<f32>(y); }
    return y + (color - dot(LUMA, color)) * (far_from_grey(strong) / own);
}

fn dodge(b: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(1.0), ratio(b, 1.0 - t), t < vec3<f32>(1.0));
}

fn burn(b: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), 1.0 - ratio(1.0 - b, t), t > vec3<f32>(0.0));
}

fn blend(mode: u32, b: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    let one = vec3<f32>(1.0);
    let low = t <= vec3<f32>(0.5);
    let brighter = dot(b, one) - dot(t, one);
    switch mode {
        case 1u: { return b + t; }
        case 2u: { return b - t; }
        case 3u: { return b * t; }
        case 4u: { return ratio(b, t); }
        case 5u: { return 1.0 - (1.0 - b) * (1.0 - t); }
        case 6u: { return hard(t, b); }
        case 7u: {
            let root = select(sqrt(max(b, vec3<f32>(0.0))), ((16.0 * b - 12.0) * b + 4.0) * b, b <= vec3<f32>(0.25));
            return b + (2.0 * t - 1.0) * select(root - b, b * (1.0 - b), low);
        }
        case 8u: { return hard(b, t); }
        case 9u: { return b + 2.0 * t - 1.0; }
        case 10u: { return select(dodge(b, 2.0 * t - 1.0), burn(b, 2.0 * t), low); }
        case 11u: { return select(max(b, 2.0 * t - 1.0), min(b, 2.0 * t), low); }
        case 12u: { return select(vec3<f32>(0.0), one, b + t >= one); }
        case 13u: { return dodge(b, t); }
        case 14u: { return burn(b, t); }
        case 15u: { return max(b + t - 1.0, vec3<f32>(0.0)); }
        case 16u: { return min(b, t); }
        case 17u: { return max(b, t); }
        case 18u: { return select(t, b, brighter < 0.0); }
        case 19u: { return select(t, b, brighter > 0.0); }
        case 20u: { return abs(b - t); }
        case 21u: { return b + t - 2.0 * b * t; }
        case 22u: { return strength(t, b, dot(LUMA, b)); }
        case 23u: { return strength(b, t, dot(LUMA, b)); }
        case 24u: { return recolor(t, b); }
        case 25u: { return recolor(b, t); }
        default: { return t; }
    }
}

// Put a node's result over what came in.
fn join(b: u32, x: vec3<f32>, graded: vec3<f32>, k: f32) -> vec3<f32> {
    if (pu(b + N_FLAGS) & F_JOIN) == 0u { return mix(x, graded, k); }
    return mix(x, join_top(b, x, graded), join_shares(b, k));
}

// What a node puts over its input, and how much of it.
fn join_top(b: u32, x: vec3<f32>, graded: vec3<f32>) -> vec3<f32> {
    if (pu(b + N_FLAGS) & F_JOIN) == 0u { return graded; }
    return blend(pu(b + N_BLEND), x, graded);
}
fn join_shares(b: u32, k: f32) -> vec3<f32> {
    if (pu(b + N_FLAGS) & F_JOIN) == 0u { return vec3<f32>(k); }
    return k * p3(b + N_CHANNELS);
}

fn run_node(b: u32, x: vec3<f32>, site: vec2<f32>, height: f32, linked: f32) -> vec4<f32> {
    let local = to_node_space(b, x);
    let k = key(b, local, site, height, -1.0, linked);
    if k <= 0.0 { return vec4<f32>(x, 0.0); }
    return vec4<f32>(join(b, x, finish(b, grade(b, local, ALONE), site, height), k), k);
}

// ── Output ──────────────────────────────────────────────────────────────────

const AP1_LUMA = vec3<f32>(0.27222872, 0.67408176, 0.053689517);

fn neutral_curve(s: vec4<f32>, x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let f = s.x * powr(v / (v + s.y), s.z);
    return f * f / (f + s.w);
}

fn neutral_render(s: vec4<f32>, rgb: vec3<f32>) -> vec3<f32> {
    let p = max(rgb, vec3<f32>(0.0));
    let sq = dot(p, p);
    if sq < 1e-12 { return vec3<f32>(0.0); }
    let norm = dot(p * p, p) / sq;
    let k = neutral_curve(s, vec3<f32>(norm)).x / norm;
    return mix(rgb * k, neutral_curve(s, p), 0.65);
}

fn gamut_compress(rgb: vec3<f32>, scale: f32) -> vec3<f32> {
    let ach = max(max(rgb.x, rgb.y), rgb.z);
    if ach <= 1e-6 { return max(rgb, vec3<f32>(0.0)); }
    let d = (ach - rgb) / ach;
    let n = max(d - 0.85, vec3<f32>(0.0)) / scale;
    let q = 0.85 + scale * n / powr(1.0 + powr(n, 1.2), 1.0 / 1.2);
    return select(ach * (1.0 - q), rgb, d <= vec3<f32>(0.85));
}

fn aces_saturation(c: vec3<f32>) -> f32 {
    let lo = min(min(c.x, c.y), c.z);
    let hi = max(max(c.x, c.y), c.z);
    return (max(hi, 1e-10) - max(lo, 1e-10)) / max(hi, 1e-2);
}

fn aces_sweeteners(c: vec3<f32>) -> vec3<f32> {
    let chroma = sqrt(max(c.z * (c.z - c.y) + c.y * (c.y - c.x) + c.x * (c.x - c.z), 0.0));
    let yc = (c.x + c.y + c.z + 1.75 * chroma) / 3.0;
    let x = (aces_saturation(c) - 0.4) * 5.0;
    let s = select(1.0, -1.0, x < 0.0);
    let t = max(1.0 - 0.5 * s * x, 0.0);
    let gain = 0.05 * (1.0 + s * (1.0 - t * t)) * 0.5;
    var glow = 0.0;
    if yc <= 0.16 / 3.0 { glow = gain; } else if yc < 0.16 { glow = gain * (0.08 / yc - 0.5); }
    var o = c * (1.0 + glow);
    let a = 2.0 * o.x - (o.y + o.z);
    let b = 1.7320508 * (o.y - o.z);
    var hue = 0.0;
    if a != 0.0 || b != 0.0 { hue = atan2(b, a); }
    let k = hue * 1.6976527 + 2.0;
    if k > 0.0 && k < 4.0 {
        let f = fract(k);
        var w = 0.0;
        switch u32(k) {
            case 0u: { w = 0.25 * f * f * f; }
            case 1u: { w = 0.25 + f * (0.75 + f * (0.75 - 0.75 * f)); }
            case 2u: { w = 1.0 + f * f * (-1.5 + 0.75 * f); }
            default: { w = 0.25 + f * (-0.75 + f * (0.75 - 0.25 * f)); }
        }
        o.x += w * aces_saturation(o) * (0.03 - o.x) * 0.18;
    }
    return o;
}

fn aces_table(at: u32, x: f32) -> f32 {
    let last = f32(ACES_TABLE - 1u);
    let p = clamp((log2(max(x, 1e-10)) * 0.30103 + 6.0) / 11.0 * last, 0.0, last);
    let i = min(u32(p), ACES_TABLE - 2u);
    return mix(P[at + i], P[at + i + 1u], p - f32(i));
}

// ── ACES 2.0 ────────────────────────────────────────────────────────────────

const A2_CZ: f32 = 1.1370560;
const A2_AB: f32 = 15480.0;

fn a2_squash(v: vec3<f32>) -> vec3<f32> {
    let f = powr(abs(v), 0.42);
    return sign(v) * f / (27.13 + f);
}

fn a2_unsquash(v: vec3<f32>) -> vec3<f32> {
    let r = min(abs(v), vec3<f32>(0.99));
    return sign(v) * powr(27.13 * r / (1.0 - r), 1.0 / 0.42);
}

fn a2_toe(x: f32, limit: f32, k1_in: f32, k2_in: f32) -> f32 {
    if x > limit { return x; }
    let k2 = max(k2_in, 0.001);
    let k1 = length(vec2<f32>(k1_in, k2));
    let k3 = (limit + k1) / (limit + k2);
    let b = k3 * x - k1;
    return 0.5 * (b + sqrt(b * b + 4.0 * k2 * k3 * x));
}

// `f`: lightness of the focus, highest lightness, gain.
fn a2_axis(f: vec3<f32>, j: f32, m_in: f32) -> f32 {
    let m = m_in / f.z;
    let a = m / f.x;
    if j < f.x {
        let b = 1.0 - m;
        return 2.0 * j / (b + sqrt(b * b + 4.0 * a * j));
    }
    let b = -(1.0 + m + f.y * a);
    let c = f.y * m + j;
    return -2.0 * c / (b - sqrt(max(b * b - 4.0 * a * c, 0.0)));
}

fn a2_crossing(axis: f32, slope: f32, gamma: f32, hull: vec2<f32>, reference: f32) -> f32 {
    return reference * pow1(axis / reference, gamma) * hull.y / (hull.x - slope * hull.y);
}

fn aces2(t: u32, rgb: vec3<f32>) -> vec3<f32> {
    let a_white = P[t + A2_A_WHITE];
    let j_max = P[t + A2_J_MAX];
    let r = a2_squash(apply(t + A2_TO_CONE, clamp(rgb, vec3<f32>(0.0), vec3<f32>(P[t + A2_FORWARD_LIMIT]))));
    let a = (2.0 * r.x + r.y + 0.05 * r.z) / (3.05 * a_white);
    if a <= 0.0 { return vec3<f32>(0.0); }
    let ab = vec2<f32>(r.x - (12.0 * r.y - r.z) / 11.0, (r.x + r.y - 2.0 * r.z) / 9.0);
    let m0 = length(ab);
    var dir = vec2<f32>(1.0, 0.0);
    var turn = 0.0;
    if m0 > 0.0 {
        dir = ab / m0;
        turn = fract(atan2(ab.y, ab.x) / TAU + 1.0) * f32(A2_HUES);
    }
    let i = min(u32(turn), A2_HUES - 1u);
    let row = t + A2_TABLE + i * 4u;
    let hull = mix(p4(row), p4(row + 4u), turn - f32(i));

    let f_l = P[t + A2_F_L] * 100.0;
    let light = a2_unsquash(vec3<f32>(a * a_white)).x / f_l;
    let toned = a2_squash(neutral_curve(p4(t + A2_TONE), vec3<f32>(light)) * f_l).x / a_white;
    var j = 100.0 * pow1(toned, A2_CZ);
    if j <= 0.0 { return vec3<f32>(0.0); }

    let n = j / j_max;
    let rest = max(1.0 - n, 0.0);
    let c = dir.x;
    let s = dir.y;
    let norm = P[t + A2_CHROMA_SCALE] * (11.34072 * c + 16.46899 * (c * c - s * s)
        + 7.88380 * c * (4.0 * c * c - 3.0) + 14.66441 * s - 6.37224 * 2.0 * s * c
        + 9.19364 * s * (3.0 - 4.0 * s * s) + 77.12896);
    let limit = toned / P[t + A2_A_MAX] * hull.x / norm;
    var m = m0 * A2_AB * (toned / a) / norm;
    m = limit - a2_toe(limit - m, limit - 0.001, rest * P[t + A2_EXPAND], sqrt(n * n + P[t + A2_EXPAND_FLOOR]));
    m = a2_toe(m, limit, n * P[t + A2_COMPRESS], rest) * norm;

    if m <= 0.0 || j > j_max {
        m = 0.0;
    } else {
        let cusp = hull.yz;
        var gain = j_max * P[t + A2_FOCUS];
        let threshold = mix(cusp.x, j_max, 0.3);
        if j > threshold {
            let g = log2((j_max - threshold) / max(j_max - j, 1e-4)) * 0.30103;
            gain *= g * g + 1.0;
        }
        let f = vec3<f32>(mix(cusp.x, P[t + A2_J_MID], min(1.3 - cusp.x / j_max, 1.0)), j_max, gain);
        let axis = a2_axis(f, j, m);
        let slope = select(j_max - axis, axis, axis < f.x) * (axis - f.x) / (f.x * gain);
        let at_cusp = a2_axis(f, cusp.x, cusp.y);
        let lower = a2_crossing(axis, slope, P[t + A2_LOWER_GAMMA], cusp, at_cusp);
        let upper = a2_crossing(j_max - axis, -slope, hull.w, vec2<f32>(j_max - cusp.x, cusp.y), j_max - at_cusp);
        let near = 0.12 * cusp.y;
        let h = max(near - abs(lower - upper), 0.0) / near;
        let edge = min(lower, upper) - h * h * h * near / 6.0;
        if edge <= 0.0 {
            m = 0.0;
        } else {
            let reach = a2_crossing(axis, slope, 1.0 / A2_CZ, vec2<f32>(j_max, hull.x), j_max);
            let share = max(edge / reach, 0.75);
            let start = share * edge;
            if m > start && share < 1.0 {
                let scale = (reach - start) / ((reach - start) / (edge - start) - 1.0);
                let d = (m - start) / scale;
                m = start + scale * d / (1.0 + d);
            }
            j = axis + m * slope;
        }
    }
    let k = 460.0 * 3.05 * a_white * pow1(j / 100.0, 1.0 / A2_CZ);
    let q = dir * m / A2_AB;
    let cones = vec3<f32>(k + 451.0 * q.x + 288.0 * q.y, k - 891.0 * q.x - 261.0 * q.y, k - 220.0 * q.x - 6300.0 * q.y);
    return clamp(apply(t + A2_FROM_CONE, a2_unsquash(cones / 1403.0)), vec3<f32>(0.0), vec3<f32>(P[t + A2_PEAK]));
}

fn output_transform(b: u32, c: vec3<f32>) -> vec3<f32> {
    if P[b + O_BYPASS] != 0.0 { return c; }
    if P[b + O_LUT] >= 0.0 { return lut_3d(pu(b + O_LUT), pu(b + O_LUT_SIZE), c); }
    var v = apply(b + O_TO_RENDER, decode(tf(b + O_TL_TF), c));
    let tone = pu(b + O_TONE);
    if tone == 1u {
        v = neutral_render(p4(b + O_SCALE), v);
    } else if tone == 2u {
        v = max(aces_sweeteners(v), vec3<f32>(0.0));
        v = max(apply(b + O_AP0_TO_AP1, v), vec3<f32>(0.0));
        v = mix(vec3<f32>(dot(AP1_LUMA, v)), v, 0.96);
        let at = pu(b + O_TABLE);
        v = vec3<f32>(aces_table(at, v.x), aces_table(at, v.y), aces_table(at, v.z));
        let surround = P[b + O_SURROUND];
        if surround != 0.0 {
            v *= pow(max(dot(AP1_LUMA, v), 1e-10), surround);
            v = mix(vec3<f32>(dot(AP1_LUMA, v)), v, P[b + O_ODT_SAT]);
        }
        v *= P[b + O_NITS];
    } else if tone == 3u {
        v = aces2(pu(b + O_TABLE), v);
    }
    v = apply(b + O_TO_DISPLAY, v);
    if P[b + O_COMPRESS] > 0.0 { v = gamut_compress(v, P[b + O_COMPRESS]); }
    if P[b + O_CLAMP] != 0.0 { v = clamp(v, vec3<f32>(0.0), vec3<f32>(P[b + O_PEAK])); }
    if P[b + O_LIMIT] != 0.0 {
        v = max(apply(b + O_FROM_LIMIT, max(v, vec3<f32>(0.0))), vec3<f32>(0.0));
    }
    return encode(tf(b + O_TF), v);
}
