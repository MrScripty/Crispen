// ProRes frames (SMPTE RDD 36) to planes of 16-bit samples.

struct Frame {
    // Size, then macroblocks across and down.
    size: vec4<u32>,
    // Blocks of chroma in a macroblock, bits of a sample, parts, blocks.
    kind: vec4<u32>,
    // Where the parts, the scales and the code start in `data`, in words, and bits
    // of an alpha sample.
    at: vec4<u32>,
}

@group(0) @binding(0) var<uniform> F: Frame;
// Weights of luma and chroma, parts (start, length, first macroblock, count),
// the scale of each macroblock, and the code.
@group(0) @binding(1) var<storage, read> data: array<u32>;
// Two quantized values a word, block by block.
@group(0) @binding(2) var<storage, read_write> levels: array<u32>;
// Alpha comes last, in 16 bits.
@group(0) @binding(3) var<storage, read_write> planes: array<u32>;

var<private> scan: array<u32, 16> = array<u32, 16>(SCAN_WORDS);

fn place(i: u32) -> u32 { return (scan[i >> 2u] >> ((i & 3u) * 8u)) & 63u; }

// Parts of a slice: Y, Cb, Cr, and alpha if there is some.
fn kinds() -> u32 { return select(3u, 4u, F.at.w != 0u); }

fn blocks_before(plane: u32) -> u32 {
    let all = F.size.z * F.size.w;
    if plane == 0u { return 0u; }
    return all * (4u + (plane - 1u) * F.kind.x);
}

// ── Reading bits ────────────────────────────────────────────────────────────

var<private> bit: u32;
var<private> end: u32;

fn word(i: u32) -> u32 {
    let w = data[F.at.z + i];
    return (w << 24u) | ((w & 0xff00u) << 8u) | ((w >> 8u) & 0xff00u) | (w >> 24u);
}

// The next 32 bits, with zeros behind the end.
fn peek() -> u32 {
    if bit >= end { return 0u; }
    let s = bit & 31u;
    var v = word(bit >> 5u) << s;
    if s > 0u { v |= word((bit >> 5u) + 1u) >> (32u - s); }
    let left = end - bit;
    if left < 32u { v &= ~(0xffffffffu >> left); }
    return v;
}

// A code is `last | rice << 4 | exp << 8`: small values in a Golomb-Rice code,
// those above `last` zeros in an exponential one.
fn symbol(code: u32) -> u32 {
    let last = code & 15u;
    let rice = (code >> 4u) & 15u;
    let v = peek();
    let q = countLeadingZeros(v);
    if q <= last {
        bit += q + 1u + rice;
        return (q << rice) + extractBits(v, 31u - q - rice, rice);
    }
    let order = code >> 8u;
    let len = q - last - 1u + order + 1u;
    if q + len > 32u {
        // Damaged; nothing that follows can be trusted.
        bit = end;
        return 0u;
    }
    bit += q + len;
    return extractBits(v, 32u - q - len, len) - (1u << order) + ((last + 1u) << rice);
}

fn unsign(v: u32) -> i32 { return i32(v >> 1u) ^ -i32(v & 1u); }

fn run_code(before: u32) -> u32 {
    if before < 2u { return 0x102u; }
    if before < 4u { return 0x101u; }
    if before == 4u { return 0x100u; }
    if before < 9u { return 0x211u; }
    if before < 15u { return 0x210u; }
    return 0x320u;
}

fn level_code(before: u32) -> u32 {
    if before == 0u { return 0x202u; }
    if before == 1u { return 0x101u; }
    if before == 2u { return 0x102u; }
    if before == 3u { return 0x100u; }
    if before < 8u { return 0x210u; }
    return 0x320u;
}

fn dc_code(before: u32) -> u32 {
    if before == 0u { return 0x100u; }
    if before == 1u { return 0x210u; }
    if before == 2u { return 0x321u; }
    return 0x430u;
}

fn keep(i: u32, v: i32) {
    // Only one part writes to a word, and each value comes once.
    levels[i >> 1u] |= (u32(v) & 0xffffu) << ((i & 1u) * 16u);
}

fn take(len: u32) -> u32 {
    let v = peek() >> (32u - len);
    bit += len;
    return v;
}

// Runs of equal samples and the steps between them, row by row through the slice.
fn read_alpha(macroblock: u32, wide: u32) {
    let bits = F.at.w;
    let top = (1u << bits) - 1u;
    let corner = vec2<u32>(macroblock % F.size.z, macroblock / F.size.z) * 16u;
    let start = plane_start(3u);
    let count = wide * 256u;
    var v = top;
    // Samples to come before the next step.
    var left = select(0u, count, bit == end);
    for (var i = 0u; i < count; i++) {
        if left > 0u {
            left -= 1u;
        } else {
            if take(1u) == 1u {
                v += take(bits);
            } else {
                let step = take(select(4u, 7u, bits == 16u));
                let size = (step + 2u) >> 1u;
                v = select(v + size, v - size, (step & 1u) == 1u);
            }
            v &= top;
            if take(1u) == 0u {
                left = take(4u);
                if left == 0u { left = take(11u); }
            }
            // Damaged or empty: opaque from here on.
            if bit > end + 32u { v = top; left = count; }
        }
        let at = corner + vec2<u32>(i % (wide * 16u), i / (wide * 16u));
        if any(at >= F.size.xy) { continue; }
        let sample = start + at.y * F.size.x + at.x;
        let shift = (sample & 1u) * 16u;
        let code = select(v * 257u, v, bits == 16u);
        let word = planes[sample >> 1u];
        planes[sample >> 1u] = (word & (0xffff0000u >> shift)) | (code << shift);
    }
}

@compute @workgroup_size(64)
fn read_parts(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= F.kind.z { return; }
    let p = F.at.x + id.x * 4u;
    let plane = id.x % kinds();
    let each = select(F.kind.x, 4u, plane == 0u);
    let count = data[p + 3u] * each;
    let first = (blocks_before(plane) + data[p + 2u] * each) * 64u;
    bit = data[p] * 8u;
    end = bit + data[p + 1u] * 8u;
    if plane == 3u {
        read_alpha(data[p + 2u], data[p + 3u]);
        return;
    }

    var dc = unsign(symbol(0x650u));
    keep(first, dc);
    var step = 3;
    for (var i = 1u; i < count; i++) {
        let d = unsign(symbol(dc_code(u32(abs(step)))));
        step = select(d, -d, step < 0);
        dc += step;
        keep(first + i * 64u, dc);
    }
    let shift = countTrailingZeros(count);
    var at = count - 1u;
    var run = 4u;
    var level = 1u;
    // What remains at the end is less than a word of zeros.
    while peek() != 0u {
        run = symbol(run_code(run));
        at += run + 1u;
        if at >= count * 64u { return; }
        level = symbol(level_code(level));
        let negative = (peek() >> 31u) != 0u;
        bit += 1u;
        let v = i32(level) + 1;
        keep(first + (at & (count - 1u)) * 64u + place(at >> shift), select(v, -v, negative));
    }
}

// ── Transform ───────────────────────────────────────────────────────────────

// Eight values of four columns, or rows, at once.
fn inverse(s: array<vec4<f32>, 8>) -> array<vec4<f32>, 8> {
    let a = (s[0] + s[4]) * 0.35355339;
    let b = (s[0] - s[4]) * 0.35355339;
    let c = s[2] * 0.46193977 + s[6] * 0.19134172;
    let d = s[2] * 0.19134172 - s[6] * 0.46193977;
    let e = array<vec4<f32>, 4>(a + c, b + d, b - d, a - c);
    let k = vec4<f32>(0.49039264, 0.41573481, 0.27778512, 0.09754516);
    let o = array<vec4<f32>, 4>(
        s[1] * k.x + s[3] * k.y + s[5] * k.z + s[7] * k.w,
        s[1] * k.y - s[3] * k.w - s[5] * k.x - s[7] * k.z,
        s[1] * k.z - s[3] * k.x + s[5] * k.w + s[7] * k.y,
        s[1] * k.w - s[3] * k.z + s[5] * k.y - s[7] * k.x,
    );
    return array<vec4<f32>, 8>(
        e[0] + o[0], e[1] + o[1], e[2] + o[2], e[3] + o[3],
        e[3] - o[3], e[2] - o[2], e[1] - o[1], e[0] - o[0],
    );
}

// Where a block lies in its plane.
fn corner(plane: u32, i: u32) -> vec2<u32> {
    let each = select(F.kind.x, 4u, plane == 0u);
    let m = i / each;
    let b = i % each;
    let at = vec2<u32>(m % F.size.z, m / F.size.z) * 16u;
    if plane == 0u { return at + vec2<u32>(b & 1u, b >> 1u) * 8u; }
    if each == 4u { return at + vec2<u32>(b >> 1u, b & 1u) * 8u; }
    return vec2<u32>(at.x / 2u, at.y + b * 8u);
}

fn plane_width(plane: u32) -> u32 {
    return select(F.size.x, F.size.x / 2u, plane > 0u && F.kind.x == 2u);
}

fn plane_start(plane: u32) -> u32 {
    if plane == 0u { return 0u; }
    return (F.size.x + (plane - 1u) * plane_width(plane)) * F.size.y;
}

@compute @workgroup_size(64)
fn draw_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= F.kind.w { return; }
    let plane = u32(id.x >= blocks_before(1u)) + u32(id.x >= blocks_before(2u));
    let i = id.x - blocks_before(plane);
    let at = corner(plane, i);
    let macroblock = i / select(F.kind.x, 4u, plane == 0u);
    let scale = f32(data[F.at.y + macroblock]) / 8.0;
    let weights = min(plane, 1u) * 64u;
    // Rows of coefficients; their left and right halves are done apart.
    var left: array<vec4<f32>, 8>;
    var right: array<vec4<f32>, 8>;
    for (var v = 0u; v < 8u; v++) {
        for (var u = 0u; u < 8u; u += 2u) {
            let pair = levels[(id.x * 64u + v * 8u + u) >> 1u];
            if pair == 0u { continue; }
            let w = weights + v * 8u + u;
            let a = f32(extractBits(i32(pair), 0u, 16u)) * f32(data[w]) * scale;
            let b = f32(extractBits(i32(pair), 16u, 16u)) * f32(data[w + 1u]) * scale;
            if u < 4u {
                left[v][u] = a;
                left[v][u + 1u] = b;
            } else {
                right[v][u - 4u] = a;
                right[v][u - 3u] = b;
            }
        }
    }
    left = inverse(left);
    right = inverse(right);
    let up = transpose(mat4x4<f32>(left[0], left[1], left[2], left[3]));
    let up2 = transpose(mat4x4<f32>(right[0], right[1], right[2], right[3]));
    let low = transpose(mat4x4<f32>(left[4], left[5], left[6], left[7]));
    let low2 = transpose(mat4x4<f32>(right[4], right[5], right[6], right[7]));
    // Now indexed by column, holding four rows each.
    var top = inverse(array<vec4<f32>, 8>(up[0], up[1], up[2], up[3], up2[0], up2[1], up2[2], up2[3]));
    var bottom = inverse(array<vec4<f32>, 8>(low[0], low[1], low[2], low[3], low2[0], low2[1], low2[2], low2[3]));

    let wide = plane_width(plane);
    let start = plane_start(plane);
    let steps = f32(1u << F.kind.y);
    for (var y = 0u; y < 8u; y++) {
        if at.y + y >= F.size.y { break; }
        for (var x = 0u; x < 8u; x += 2u) {
            if at.x + x >= wide { break; }
            var v: vec2<f32>;
            if y < 4u {
                v = vec2<f32>(top[x][y], top[x + 1u][y]);
            } else {
                v = vec2<f32>(bottom[x][y - 4u], bottom[x + 1u][y - 4u]);
            }
            let s = vec2<u32>(clamp((v + 256.0) / 512.0 * steps + 0.5, vec2<f32>(0.0), vec2<f32>(steps - 1.0)));
            planes[(start + (at.y + y) * wide + at.x + x) >> 1u] = s.x | (s.y << 16u);
        }
    }
}
