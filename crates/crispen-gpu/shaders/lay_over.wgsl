// Lays a small picture, already multiplied by its opacity, over part of a large one.

struct Place {
    at: vec2<u32>,
    size: vec2<u32>,
    // Not 0 if what is below ends at black and white, as in files of whole numbers.
    limited: u32,
}

@group(0) @binding(0) var<uniform> place: Place;
@group(0) @binding(1) var drawn: texture_2d<f32>;
@group(0) @binding(2) var under: texture_2d<f32>;
@group(0) @binding(3) var result: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= place.size) {
        return;
    }
    let over = textureLoad(drawn, id.xy, 0);
    var below = textureLoad(under, id.xy, 0);
    if place.limited != 0 {
        below = clamp(below, vec4(0.0), vec4(1.0));
    }
    textureStore(result, place.at + id.xy, below * (1.0 - over.a) + over);
}
