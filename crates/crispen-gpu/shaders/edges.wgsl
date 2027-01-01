// Around the network for hair and other fine edges, see `edges.rs` in the core: what goes
// in, and what becomes of its result. `F` is f16 where the graphics card has it, or f32.
// `place` comes from `denoise_place.wgsl`.

struct Ends {
    // Of the picture.
    size: vec2<u32>,
    // Where the tile starts in the picture, and its size.
    corner: vec2<u32>,
    tile: vec2<u32>,
    // The part of the picture that is taken from this tile.
    first: vec2<u32>,
    end: vec2<u32>,
    // Where the network finds what goes in, and leaves its result.
    input: u32,
    output: u32,
    // Subtracted from what goes in, and added to the result.
    middle: f32,
    offset: f32,
    // What is empty, and what is solid.
    limits: vec2<f32>,
}

@group(0) @binding(0) var<uniform> E: Ends;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var matte: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<vec4<F>>;
@group(0) @binding(4) var finer: texture_storage_2d<rgba32float, write>;

// What is not worked on stays as it is.
@compute @workgroup_size(8, 8)
fn keep(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.size) { return; }
    textureStore(finer, id.xy, vec4<f32>(textureLoad(matte, id.xy, 0).x));
}

// How much lies within the outline, which is a smaller picture.
@group(0) @binding(5) var within: texture_2d<f32>;

fn within_at(at: vec2<u32>) -> f32 {
    let small = vec2<i32>(textureDimensions(within));
    let p = (vec2<f32>(at) + 0.5) * vec2<f32>(small) / vec2<f32>(E.size) - 0.5;
    let i = vec2<i32>(floor(p));
    let t = p - floor(p);
    let last = small - 1;
    let a = clamp(i, vec2<i32>(0), last);
    let b = clamp(i + 1, vec2<i32>(0), last);
    let above = mix(textureLoad(within, a, 0).x, textureLoad(within, vec2<i32>(b.x, a.y), 0).x, t.x);
    let below = mix(textureLoad(within, vec2<i32>(a.x, b.y), 0).x, textureLoad(within, b, 0).x, t.x);
    return mix(above, below, t.y);
}

@compute @workgroup_size(8, 8)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= E.tile) { return; }
    let at = min(E.corner + id.xy, E.size - 1u);
    let color = clamp(textureLoad(picture, at, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let k = clamp(textureLoad(matte, at, 0).x, 0.0, 1.0);
    let i = E.input + place(E.tile, 2u, id.xy, 0u);
    let j = E.input + place(E.tile, 2u, id.xy, 1u);
    V[i] = vec4<F>(vec4<f32>(color, within_at(at)) - E.middle);
    V[j] = vec4<F>(vec4<f32>(k - E.middle, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn finish_edges(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = E.corner + id.xy;
    if any(id.xy >= E.tile) || any(at < E.first) || any(at >= E.end) { return; }
    let i = E.output + (id.y * E.tile.x + id.x) * 2u;
    let more = f32(V[i].x) + f32(V[i + 1u].x) + E.offset;
    let k = clamp(textureLoad(matte, at, 0).x, 0.0, 1.0);
    let finest = (k + more - E.limits.x) / (E.limits.y - E.limits.x);
    textureStore(finer, at, vec4<f32>(clamp(finest, 0.0, 1.0)));
}
