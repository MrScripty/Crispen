// Work on whole pictures: smaller copies, graded maps, and who covers what.

@group(0) @binding(0) var from_map: texture_2d<f32>;
@group(0) @binding(1) var from_sampler: sampler;
@group(0) @binding(2) var alpha_map: texture_2d<f32>;
@group(0) @binding(3) var ids: texture_multisampled_2d<u32>;
@group(0) @binding(4) var<uniform> chosen: vec4<u32>;

struct Whole { @builtin(position) at: vec4<f32>, @location(0) p: vec2<f32> }

@vertex
fn cover(@builtin(vertex_index) i: u32) -> Whole {
    let p = vec2<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return Whole(vec4<f32>(p, 0.0, 1.0), p);
}

@fragment
fn halve(v: Whole) -> @location(0) vec4<f32> {
    return textureSampleLevel(from_map, from_sampler, v.p * vec2<f32>(0.5, -0.5) + 0.5, 0.0);
}

// Colors from a graded picture, transparency from the original.
@fragment
fn adopt(v: Whole) -> @location(0) vec4<f32> {
    let p = vec2<i32>(v.at.xy);
    return vec4<f32>(textureLoad(from_map, p, 0).rgb, textureLoad(alpha_map, p, 0).a);
}

// The share of each pixel that an object covers.
@fragment
fn covered(v: Whole) -> @location(0) vec4<f32> {
    var sum = 0.0;
    for (var i = 0; i < 4; i++) {
        sum += f32(textureLoad(ids, vec2<i32>(v.at.xy), i).x == chosen.x) * 0.25;
    }
    return vec4<f32>(vec3<f32>(sum), 1.0);
}
@fragment
fn picked(v: Whole) -> @location(0) u32 {
    return textureLoad(ids, vec2<i32>(chosen.yz), 0).x;
}
