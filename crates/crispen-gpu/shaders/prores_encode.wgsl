
// ── Encoding ────────────────────────────────────────────────────────────────
// `F.at.x` is the size a frame may have, and `F.at.y` the first step to measure.
// STEPS, WINDOW, ROUNDING and HEADER come from `prores.rs`.

// Sizes of all parts but the last are in it.
fn slice_header() -> u32 { return 2u * kinds(); }

@group(0) @binding(4) var<storage, read> samples: array<u32>;
// Coefficients times 16, two a word, in scan order.
@group(0) @binding(5) var<storage, read_write> coefs: array<u32>;
// For each step size, what turns those into levels, in scan order.
@group(0) @binding(6) var<storage, read> dividers: array<f32>;
// Bytes of each part at each step size.
@group(0) @binding(7) var<storage, read_write> sizes: array<u32>;
// The same for the frame, then for each row, then where each row starts.
@group(0) @binding(8) var<storage, read_write> sums: array<atomic<u32>>;
// The frame. Its first words tell the step size and length until the CPU
// writes the header over them.
@group(0) @binding(9) var<storage, read_write> code: array<atomic<u32>>;

fn forward(s: array<vec4<f32>, 8>) -> array<vec4<f32>, 8> {
    let e = array<vec4<f32>, 4>(s[0] + s[7], s[1] + s[6], s[2] + s[5], s[3] + s[4]);
    let o = array<vec4<f32>, 4>(s[0] - s[7], s[1] - s[6], s[2] - s[5], s[3] - s[4]);
    let k = vec4<f32>(0.49039264, 0.41573481, 0.27778512, 0.09754516);
    return array<vec4<f32>, 8>(
        (e[0] + e[1] + e[2] + e[3]) * 0.35355339,
        o[0] * k.x + o[1] * k.y + o[2] * k.z + o[3] * k.w,
        (e[0] - e[3]) * 0.46193977 + (e[1] - e[2]) * 0.19134172,
        o[0] * k.y - o[1] * k.w - o[2] * k.x - o[3] * k.z,
        (e[0] - e[1] - e[2] + e[3]) * 0.35355339,
        o[0] * k.z - o[1] * k.x + o[2] * k.w + o[3] * k.y,
        (e[0] - e[3]) * 0.19134172 - (e[1] - e[2]) * 0.46193977,
        o[0] * k.w - o[1] * k.z + o[2] * k.y - o[3] * k.x,
    );
}

@compute @workgroup_size(64)
fn transform_blocks(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= F.kind.w { return; }
    let plane = u32(id.x >= blocks_before(1u)) + u32(id.x >= blocks_before(2u));
    let at = corner(plane, id.x - blocks_before(plane));
    let wide = plane_width(plane);
    let start = plane_start(plane);
    let scale = 512.0 / f32(1u << F.kind.y);
    var left: array<vec4<f32>, 8>;
    var right: array<vec4<f32>, 8>;
    for (var y = 0u; y < 8u; y++) {
        // The picture's edge is repeated beyond it.
        let row = start + min(at.y + y, F.size.y - 1u) * wide;
        for (var x = 0u; x < 8u; x++) {
            let i = row + min(at.x + x, wide - 1u);
            let v = f32((samples[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu) * scale - 256.0;
            if x < 4u { left[y][x] = v; } else { right[y][x - 4u] = v; }
        }
    }
    left = forward(left);
    right = forward(right);
    let a = transpose(mat4x4<f32>(left[0], left[1], left[2], left[3]));
    let b = transpose(mat4x4<f32>(right[0], right[1], right[2], right[3]));
    let c = transpose(mat4x4<f32>(left[4], left[5], left[6], left[7]));
    let d = transpose(mat4x4<f32>(right[4], right[5], right[6], right[7]));
    var top = forward(array<vec4<f32>, 8>(a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]));
    var low = forward(array<vec4<f32>, 8>(c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3]));
    for (var n = 0u; n < 64u; n += 2u) {
        var pair = 0u;
        for (var i = 0u; i < 2u; i++) {
            let p = place(n + i);
            var v = top[p & 7u][(p >> 3u) & 3u];
            if p >= 32u { v = low[p & 7u][(p >> 3u) & 3u]; }
            pair |= (u32(i32(clamp(round(v * 16.0), -32768.0, 32767.0))) & 0xffffu) << (i * 16u);
        }
        coefs[(id.x * 64u + n) >> 1u] = pair;
    }
}

var<private> writing: bool;
var<private> pending: u32;

fn flush(word: u32) {
    let w = pending;
    // Neighbors share the words at their ends.
    atomicOr(&code[word], (w << 24u) | ((w & 0xff00u) << 8u) | ((w >> 8u) & 0xff00u) | (w >> 24u));
}

fn put(v: u32, len: u32) {
    if writing {
        let room = 32u - (bit & 31u);
        if len < room {
            pending |= v << (room - len);
        } else {
            pending |= v >> (len - room);
            flush(bit >> 5u);
            pending = 0u;
            if len > room { pending = v << (32u - (len - room)); }
        }
    }
    bit += len;
}

// The inverse of `symbol`.
fn put_symbol(kind: u32, v: u32) {
    let last = kind & 15u;
    let rice = (kind >> 4u) & 15u;
    let small = (last + 1u) << rice;
    if v < small {
        put((1u << rice) | (v & ((1u << rice) - 1u)), (v >> rice) + 1u + rice);
        return;
    }
    let order = kind >> 8u;
    let x = v - small + (1u << order);
    let digits = 32u - countLeadingZeros(x);
    put(x, last + digits - order + digits);
}

fn sign_last(v: i32) -> u32 { return u32((v << 1u) ^ (v >> 31u)); }

fn level_at(block: u32, n: u32, divider: f32) -> i32 {
    let i = block * 64u + n;
    let c = extractBits(i32(coefs[i >> 1u]), (i & 1u) * 16u, 16u);
    if c == 0 { return 0; }
    let v = i32(f32(abs(c)) * divider + ROUNDING);
    return select(v, -v, c < 0);
}

fn per_row() -> u32 { return (F.size.z >> 3u) + countOneBits(F.size.z & 7u); }

// First macroblock and width of a slice in its row.
fn slice_place(i: u32) -> vec2<u32> {
    let full = F.size.z >> 3u;
    if i < full { return vec2<u32>(i * 8u, 8u); }
    var x = full * 8u;
    var left = i - full;
    for (var w = 4u; w > 1u; w >>= 1u) {
        if (F.size.z & w) == 0u { continue; }
        if left == 0u { return vec2<u32>(x, w); }
        left -= 1u;
        x += w;
    }
    return vec2<u32>(x, 1u);
}

fn put_run(run: u32) {
    if run == 0u { put(1u, 1u); } else { put(run, select(16u, 5u, run < 16u)); }
}

// The inverse of `read_alpha`.
fn put_alpha(slice: u32) {
    let at = slice_place(slice % per_row());
    let corner = vec2<u32>(at.x, slice / per_row()) * 16u;
    let start = plane_start(3u);
    let wide = at.y * 16u;
    var before = 0xffffu;
    var run = 0u;
    for (var i = 0u; i < wide * 16u; i++) {
        let p = min(corner + vec2<u32>(i % wide, i / wide), F.size.xy - 1u);
        let sample = start + p.y * F.size.x + p.x;
        let v = (samples[sample >> 1u] >> ((sample & 1u) * 16u)) & 0xffffu;
        // The first sample is always coded.
        if i > 0u {
            if v == before {
                run += 1u;
                continue;
            }
            put_run(run);
            run = 0u;
        }
        let d = extractBits(i32(v - before), 0u, 16u);
        if d != 0 && abs(d) <= 64 {
            put(((u32(abs(d)) - 1u) << 1u) | u32(d < 0), 8u);
        } else {
            put(0x10000u | (u32(d) & 0xffffu), 17u);
        }
        before = v;
    }
    put_run(run);
}

// Code a part from the bit `bit` on.
fn put_part(part: u32, step_size: u32) {
    let plane = part % kinds();
    let slice = part / kinds();
    if plane == 3u {
        put_alpha(slice);
        return;
    }
    let at = slice_place(slice % per_row());
    let each = select(F.kind.x, 4u, plane == 0u);
    let count = at.y * each;
    let first = blocks_before(plane) + (slice / per_row() * F.size.z + at.x) * each;
    let table = step_size * 64u;

    var dc = level_at(first, 0u, dividers[table]);
    put_symbol(0x650u, sign_last(dc));
    var before = 3;
    for (var b = 1u; b < count; b++) {
        let now = level_at(first + b, 0u, dividers[table]);
        let d = now - dc;
        put_symbol(dc_code(u32(abs(before))), sign_last(select(d, -d, before < 0)));
        before = d;
        dc = now;
    }
    var run = 4u;
    var level = 1u;
    var zeros = 0u;
    for (var n = 1u; n < 64u; n++) {
        let divider = dividers[table + n];
        for (var b = 0u; b < count; b++) {
            let v = level_at(first + b, n, divider);
            if v == 0 {
                zeros += 1u;
                continue;
            }
            put_symbol(run_code(run), zeros);
            run = zeros;
            zeros = 0u;
            let size = u32(abs(v)) - 1u;
            put_symbol(level_code(level), size);
            level = size;
            put(u32(v < 0), 1u);
        }
    }
}

// Steps are measured near the one of the last frame, and all of them only if
// the right one is not there.
@compute @workgroup_size(64)
fn measure_parts(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= F.kind.z { return; }
    writing = false;
    bit = 0u;
    let all = atomicLoad(&code[2]) == 1u;
    let step_size = id.y + select(F.at.y, 0u, all);
    let row = (1u + id.x / kinds() / per_row()) * STEPS;
    if id.x % kinds() == 3u {
        // Alpha is as large at every step size.
        if id.y > 0u { return; }
        if !all {
            put_part(id.x, 0u);
            sizes[id.x * STEPS] = (bit + 7u) / 8u;
        }
        for (var i = 0u; i < STEPS; i++) { atomicAdd(&sums[row + i], sizes[id.x * STEPS]); }
        return;
    }
    put_part(id.x, step_size);
    let bytes = (bit + 7u) / 8u;
    sizes[id.x * STEPS + step_size] = bytes;
    atomicAdd(&sums[step_size], bytes);
    atomicAdd(&sums[row + step_size], bytes);
}

// Workgroups of the second measurement.
@group(1) @binding(0) var<storage, read_write> again: array<u32, 3>;

@compute @workgroup_size(1)
fn choose_step() {
    let state = atomicLoad(&code[2]);
    if state == 2u { return; }
    let all = state == 1u;
    let first = select(F.at.y, 0u, all);
    let last = select(first + WINDOW, STEPS, all) - 1u;
    let slices = per_row() * F.size.w;
    let around = HEADER + slices * (2u + slice_header());
    var chosen = first;
    while chosen < last && atomicLoad(&sums[chosen]) + around > F.at.x { chosen += 1u; }
    let fits = atomicLoad(&sums[chosen]) + around <= F.at.x;
    let finest = chosen > first || first == 0u;
    if !all && !(fits && finest) {
        for (var i = 0u; i < (1u + F.size.w) * STEPS; i++) { atomicStore(&sums[i], 0u); }
        again = array<u32, 3>((F.kind.z + 63u) / 64u, STEPS, 1u);
        atomicStore(&code[2], 1u);
        return;
    }
    again = array<u32, 3>(0u, 0u, 0u);
    var at = HEADER + slices * 2u;
    for (var row = 0u; row < F.size.w; row++) {
        atomicStore(&sums[(1u + F.size.w) * STEPS + row], at);
        at += atomicLoad(&sums[(1u + row) * STEPS + chosen]) + per_row() * slice_header();
    }
    atomicStore(&code[0], chosen);
    atomicStore(&code[1], at);
    atomicStore(&code[2], 2u);
}

fn part_size(part: u32, step_size: u32) -> u32 {
    return sizes[part * STEPS + select(step_size, 0u, part % kinds() == 3u)];
}

fn put_byte(at: u32, v: u32) { atomicOr(&code[at >> 2u], (v & 0xffu) << ((at & 3u) * 8u)); }
fn put_short(at: u32, v: u32) {
    put_byte(at, v >> 8u);
    put_byte(at + 1u, v);
}

@compute @workgroup_size(64)
fn write_parts(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= F.kind.z { return; }
    let chosen = atomicLoad(&code[0]);
    let kinds = kinds();
    let slice = id.x / kinds;
    let row = slice / per_row();
    var at = atomicLoad(&sums[(1u + F.size.w) * STEPS + row]);
    for (var p = row * per_row() * kinds; p < id.x; p++) {
        at += part_size(p, chosen) + select(0u, slice_header(), p % kinds == 0u);
    }
    if id.x % kinds == 0u {
        put_byte(at, slice_header() << 3u);
        put_byte(at + 1u, u32(dividers[STEPS * 64u + chosen]));
        var size = slice_header();
        for (var i = 0u; i < kinds; i++) {
            let part = part_size(id.x + i, chosen);
            if i + 1u < kinds { put_short(at + 2u + i * 2u, part); }
            size += part;
        }
        put_short(HEADER + slice * 2u, size);
        at += slice_header();
    }
    writing = true;
    pending = 0u;
    bit = at * 8u;
    put_part(id.x, chosen);
    if (bit & 31u) != 0u { flush(bit >> 5u); }
}
