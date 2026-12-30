// What happens around the networks for noise reduction: measuring how the noise
// depends on brightness, filling a tile with parts of pictures, and what becomes of the
// result.
// `F` is f16 where the graphics card has it, or f32. `place` comes from
// `denoise_place.wgsl`.

struct Ends {
    // Of the picture.
    size: vec2<u32>,
    // Where the tile starts in the picture, and its size.
    corner: vec2<u32>,
    tile: vec2<u32>,
    // The part of the picture that is taken from this tile.
    first: vec2<u32>,
    end: vec2<u32>,
    // Where the network finds the pictures, and leaves its result.
    input: u32,
    output: u32,
    // Standard deviation of the noise, on average.
    level: f32,
    // Networks are worse below black, where noise and wide colors reach, so they see
    // pictures brighter by this.
    lift: f32,
    // Pictures that the network sees.
    frames: u32,
    // Their noise is less by what the first network found.
    second: u32,
}

@group(0) @binding(0) var<uniform> E: Ends;
// The picture to clean is the middle one.
@group(0) @binding(1) var before: texture_2d<f32>;
@group(0) @binding(2) var middle: texture_2d<f32>;
@group(0) @binding(3) var after: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> V: array<vec4<F>>;
// How strong the noise is at each brightness, relative to the average.
@group(0) @binding(5) var<storage, read> strength: array<f32, BINS>;
// Noise that the first network found in each picture.
@group(0) @binding(6) var<storage, read> found_before: array<vec4<F>>;
@group(0) @binding(7) var<storage, read> found: array<vec4<F>>;
@group(0) @binding(8) var<storage, read> found_after: array<vec4<F>>;
@group(0) @binding(9) var<storage, read_write> find: array<vec4<F>>;
@group(0) @binding(10) var clean: texture_storage_2d<rgba32float, write>;

// Beyond the picture is its mirror image.
fn mirror(i: i32, length: u32) -> i32 {
    let last = i32(length) - 1;
    let near = abs(i);
    return clamp(select(near, 2 * last - near, near > last), 0, last);
}

fn inside(at: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(mirror(at.x, E.size.x), mirror(at.y, E.size.y));
}

fn light(at: vec2<i32>) -> f32 {
    return dot(textureLoad(middle, inside(at), 0).rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The brightness around a pixel, from every second one of 9×9.
fn around(at: vec2<i32>) -> f32 {
    const SHARE = array<f32, 5>(1.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0);
    var sum = 0.0;
    for (var y = 0; y < 5; y++) {
        for (var x = 0; x < 5; x++) {
            sum += SHARE[x] * SHARE[y] * light(at + vec2<i32>(x, y) * 2 - 4);
        }
    }
    return sum;
}

const BINS: u32 = 48u;
const DARKEST: f32 = -0.25;
const BRIGHTEST: f32 = 1.25;

fn bin(brightness: f32) -> f32 {
    return (brightness - DARKEST) / (BRIGHTEST - DARKEST) * f32(BINS);
}

// How much pixels differ from those around, in sixths of stops.
const KINDS: u32 = 80u;
const PER_STOP: f32 = 6.0;
const FAINTEST: f32 = -14.0;

@group(0) @binding(11) var<storage, read_write> counts: array<atomic<u32>, BINS * KINDS>;
@group(0) @binding(12) var<storage, read_write> middles: array<f32, BINS>;
@group(0) @binding(13) var<storage, read_write> settled: array<f32, BINS>;

// Every second pixel both ways is enough.
@compute @workgroup_size(8, 8)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy * 2u >= E.size) { return; }
    let at = vec2<i32>(id.xy) * 2;
    var smooth_ = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            smooth_ += light(at + vec2<i32>(x, y)) * f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
        }
    }
    let differs = max(abs(light(at) - smooth_), 1e-9);
    let b = u32(clamp(bin(around(at)), 0.0, f32(BINS - 1u)));
    let k = u32(clamp((log2(differs) - FAINTEST) * PER_STOP, 0.0, f32(KINDS - 1u)));
    atomicAdd(&counts[b * KINDS + k], 1u);
}

fn mass(b: u32) -> f32 {
    var sum = 0u;
    for (var k = 0u; k < KINDS; k++) { sum += atomicLoad(&counts[b * KINDS + k]); }
    return f32(sum);
}

// How much half of the pixels of one brightness differ, as a logarithm. Those that differ
// most are taken for detail.
@compute @workgroup_size(1)
fn find_middle(@builtin(global_invocation_id) id: vec3<u32>) {
    let b = i32(id.x);
    var masses: array<f32, BINS>;
    var all = 0.0;
    for (var i = 0u; i < BINS; i++) {
        masses[i] = mass(i);
        all += masses[i];
    }
    // Brightnesses with few pixels go by those next to them.
    var reach = 1;
    for (; reach < i32(BINS) - 1; reach++) {
        var near = 0.0;
        for (var i = max(b - reach, 0); i <= min(b + reach, i32(BINS) - 1); i++) { near += masses[i]; }
        if near >= 0.02 * all { break; }
    }
    var kinds: array<f32, KINDS>;
    var sum = 0.0;
    for (var i = max(b - reach, 0); i <= min(b + reach, i32(BINS) - 1); i++) {
        if masses[i] == 0.0 { continue; }
        let share = f32(reach + 1 - abs(i - b));
        for (var k = 0u; k < KINDS; k++) {
            let n = share * f32(atomicLoad(&counts[u32(i) * KINDS + k]));
            kinds[k] += n;
            sum += n;
        }
    }
    let wanted = 0.45 * sum;
    var past = 0.0;
    var k = 0u;
    while k < KINDS - 1u && past + kinds[k] < wanted {
        past += kinds[k];
        k++;
    }
    let part = select(0.0, (wanted - past) / kinds[k], kinds[k] > 0.0);
    middles[id.x] = (f32(k) + part) / PER_STOP + FAINTEST;
}

@compute @workgroup_size(1)
fn settle() {
    var sum = 0.0;
    var weight = 0.0;
    for (var b = 0u; b < BINS; b++) {
        // Without any noise it is a frame around the picture, or drawn.
        if middles[b] > FAINTEST + 1.0 {
            let m = mass(b);
            sum += m * middles[b];
            weight += m;
        }
    }
    for (var b = 0u; b < BINS; b++) {
        settled[b] = select(1.0, clamp(exp2(middles[b] - sum / max(weight, 1.0)), 1.0 / 3.0, 3.0), weight > 0.0);
    }
}

fn noise_at(at: vec2<i32>) -> f32 {
    let b = clamp(bin(around(at)) - 0.5, 0.0, f32(BINS - 1u));
    let low = min(u32(b), BINS - 2u);
    return mix(strength[low], strength[low + 1u], b - f32(low));
}

fn put(at: vec2<u32>, group: u32, color: vec4<f32>, noise: f32) {
    let v = vec4<f32>(color.rgb + E.lift, noise);
    V[E.input + place(E.tile, E.frames, at, group)] = vec4<F>(v);
}

@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.tile) { return; }
    let at = inside(vec2<i32>(E.corner + id.xy));
    let noise = E.level * noise_at(at);
    let color = textureLoad(middle, at, 0);
    if E.frames == 1u {
        put(id.xy, 0u, max(color, vec4<f32>(-E.lift)), noise);
        return;
    }
    var less = array<vec4<f32>, 3>();
    if E.second != 0u {
        let i = u32(at.y) * E.size.x + u32(at.x);
        less = array<vec4<f32>, 3>(vec4<f32>(found_before[i]), vec4<f32>(found[i]), vec4<f32>(found_after[i]));
    }
    put(id.xy, 0u, textureLoad(before, at, 0) - less[0], noise);
    put(id.xy, 1u, color - less[1], noise);
    put(id.xy, 2u, textureLoad(after, at, 0) - less[2], noise);
}

// The network's result for a pixel of the tile.
fn result(at: vec2<u32>) -> vec3<f32> {
    let i = E.output + (at.y * E.tile.x + at.x) * 2u;
    return vec3<f32>(V[i].xyz) + vec3<f32>(V[i + 1u].xyz);
}

fn wanted(at: vec2<u32>) -> bool {
    return all(at >= E.first) && all(at < E.end);
}

// The result is the picture. What is darker than a network can see is left alone.
@compute @workgroup_size(8, 8)
fn finish_picture(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = E.corner + id.xy;
    if any(id.xy >= E.tile) || !wanted(at) { return; }
    let was = textureLoad(middle, at, 0);
    let v = result(id.xy) - E.lift + min(was.rgb + E.lift, vec3<f32>(0.0));
    textureStore(clean, at, vec4<f32>(v, was.a));
}

// The result is the noise, for the second network.
@compute @workgroup_size(8, 8)
fn finish_first(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = E.corner + id.xy;
    if any(id.xy >= E.tile) || !wanted(at) { return; }
    find[at.y * E.size.x + at.x] = vec4<F>(vec4<f32>(result(id.xy), 0.0));
}

// The result is the rest of the noise.
@compute @workgroup_size(8, 8)
fn finish_second(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = E.corner + id.xy;
    if any(id.xy >= E.tile) || !wanted(at) { return; }
    let was = textureLoad(middle, at, 0);
    let first = vec3<f32>(found[at.y * E.size.x + at.x].xyz);
    textureStore(clean, at, vec4<f32>(was.rgb - first - result(id.xy), was.a));
}
