// Metallic-roughness surfaces as glTF defines them, in linear Rec.709.

struct Frame {
    projection: mat4x4<f32>,
    // From the screen back to directions.
    backward: mat4x4<f32>,
    shadow: mat4x4<f32>,
    // Position, or with w = 0 the direction of a parallel view.
    eye: vec4<f32>,
    // In w, whether the surroundings show.
    background: vec4<f32>,
    // Strength, sine and cosine of the rotation, last level.
    around: vec4<f32>,
    // Exposure factor and the size of a shadow pixel.
    scale: vec4<f32>,
    // Lights, and which of them casts the shadow, from 1.
    counts: vec4<u32>,
    matte: array<vec4<f32>, 9>,
}
struct Light {
    // Range in w, 0 for none.
    at: vec4<f32>,
    // Kind in w: 0 sun, 1 point, 2 spot.
    toward: vec4<f32>,
    color: vec4<f32>,
    // Scale and offset of the cone's edge.
    cone: vec4<f32>,
}
struct Object { matrices: u32, skinned: u32, id: u32, pad: u32 }
struct Map { u: vec4<f32>, v: vec4<f32> }
struct Material {
    base: vec4<f32>,
    // Strength in w.
    emission: vec4<f32>,
    // Metallic, roughness, normal scale, occlusion.
    surface: vec4<f32>,
    // Alpha cutoff, unlit, blended.
    flags: vec4<f32>,
    // Which texture coordinates in u.w; whether there is a picture in v.w.
    maps: array<Map, 5>,
}

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> lights: array<Light>;
@group(0) @binding(2) var<storage, read> objects: array<Object>;
@group(0) @binding(3) var<storage, read> matrices: array<mat4x4<f32>>;
@group(0) @binding(4) var around: texture_2d<f32>;
@group(0) @binding(5) var around_sampler: sampler;
@group(0) @binding(6) var shadow_map: texture_depth_2d;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;
@group(0) @binding(8) var shares: texture_2d<f32>;

@group(1) @binding(0) var<uniform> M: Material;
@group(1) @binding(1) var base_map: texture_2d<f32>;
@group(1) @binding(2) var emission_map: texture_2d<f32>;
@group(1) @binding(3) var rough_map: texture_2d<f32>;
@group(1) @binding(4) var normal_map: texture_2d<f32>;
@group(1) @binding(5) var occlusion_map: texture_2d<f32>;
@group(1) @binding(6) var base_sampler: sampler;
@group(1) @binding(7) var emission_sampler: sampler;
@group(1) @binding(8) var rough_sampler: sampler;
@group(1) @binding(9) var normal_sampler: sampler;
@group(1) @binding(10) var occlusion_sampler: sampler;

const PI: f32 = 3.14159265;

struct In {
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @builtin(instance_index) object: u32,
}
struct Out {
    @builtin(position) screen: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) @interpolate(flat) id: u32,
    // Mirrored objects show their front where the graphics card sees the back.
    @location(6) @interpolate(flat) mirrored: u32,
}

fn matrix_of(v: In) -> mat4x4<f32> {
    let o = objects[v.object];
    if o.skinned == 0u { return matrices[o.matrices]; }
    return matrices[o.matrices + v.joints.x] * v.weights.x
        + matrices[o.matrices + v.joints.y] * v.weights.y
        + matrices[o.matrices + v.joints.z] * v.weights.z
        + matrices[o.matrices + v.joints.w] * v.weights.w;
}

@vertex
fn place(v: In) -> Out {
    let m = matrix_of(v);
    let a = m[0].xyz;
    let b = m[1].xyz;
    let c = m[2].xyz;
    // Turns normals correctly also when the scale is uneven or mirrors.
    let side = sign(dot(a, cross(b, c)));
    let n = mat3x3<f32>(cross(b, c), cross(c, a), cross(a, b)) * v.normal * side;
    let at = (m * vec4<f32>(v.at, 1.0)).xyz;
    var o: Out;
    o.screen = F.projection * vec4<f32>(at, 1.0);
    o.at = at;
    o.normal = n / max(length(n), 1e-20);
    let t = mat3x3<f32>(a, b, c) * v.tangent.xyz;
    o.tangent = vec4<f32>(t / max(length(t), 1e-20), v.tangent.w * side);
    o.uv = v.uv;
    o.color = v.color;
    o.id = objects[v.object].id;
    o.mirrored = select(0u, 1u, side < 0.0);
    return o;
}

fn uv_of(i: u32, uv: vec4<f32>) -> vec2<f32> {
    let m = M.maps[i];
    let p = vec3<f32>(select(uv.xy, uv.zw, m.u.w > 0.5), 1.0);
    return vec2<f32>(dot(m.u.xyz, p), dot(m.v.xyz, p));
}
fn has(i: u32) -> bool { return M.maps[i].v.w > 0.5; }

fn base_color(v: Out) -> vec4<f32> {
    return M.base * v.color * textureSample(base_map, base_sampler, uv_of(0u, v.uv));
}

struct ShadowOut {
    @builtin(position) screen: vec4<f32>,
    @location(0) uv: vec4<f32>,
    @location(1) alpha: f32,
}

@vertex
fn place_shadow(v: In) -> ShadowOut {
    var o: ShadowOut;
    o.screen = F.shadow * matrix_of(v) * vec4<f32>(v.at, 1.0);
    o.uv = v.uv;
    o.alpha = v.color.a;
    return o;
}

@fragment
fn cut_shadow(v: ShadowOut) {
    let a = textureSample(base_map, base_sampler, uv_of(0u, v.uv)).a * M.base.a * v.alpha;
    if a < M.flags.x { discard; }
}

fn turned(d: vec3<f32>) -> vec3<f32> {
    let s = F.around.y;
    let c = F.around.z;
    return vec3<f32>(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}
fn mirrored(direction: vec3<f32>, level: f32) -> vec3<f32> {
    let d = turned(direction);
    let uv = vec2<f32>(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
    return textureSampleLevel(around, around_sampler, uv, level).rgb * F.around.x;
}
fn gathered(normal: vec3<f32>) -> vec3<f32> {
    let d = turned(normal);
    let c = F.matte[0] + F.matte[1] * d.y + F.matte[2] * d.z + F.matte[3] * d.x
        + F.matte[4] * d.x * d.y + F.matte[5] * d.y * d.z + F.matte[6] * (3.0 * d.z * d.z - 1.0)
        + F.matte[7] * d.x * d.z + F.matte[8] * (d.x * d.x - d.y * d.y);
    return max(c.rgb, vec3<f32>(0.0)) * F.around.x;
}

// How much of the sun reaches a point.
fn sunlit(at: vec3<f32>, n: vec3<f32>) -> f32 {
    let p = F.shadow * vec4<f32>(at + n * F.scale.y * 2.0, 1.0);
    let uv = p.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || p.z > 1.0 { return 1.0; }
    let step = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = uv + vec2<f32>(f32(x), f32(y)) * step;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, q, p.z);
        }
    }
    return sum / 9.0;
}

struct Surface { diffuse: vec3<f32>, f0: vec3<f32>, again: vec3<f32>, a: f32, n: vec3<f32>, v: vec3<f32>, nv: f32 }

fn reflected(s: Surface, l: vec3<f32>) -> vec3<f32> {
    let nl = dot(s.n, l);
    if nl <= 0.0 { return vec3<f32>(0.0); }
    let h = normalize(l + s.v);
    let nh = clamp(dot(s.n, h), 0.0, 1.0);
    let vh = clamp(dot(s.v, h), 0.0, 1.0);
    let a2 = s.a * s.a;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let spread = a2 / (PI * d * d);
    let hides = 0.5 / max(nl * sqrt(s.nv * s.nv * (1.0 - a2) + a2) + s.nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-6);
    let f = s.f0 + (1.0 - s.f0) * pow(1.0 - vh, 5.0);
    return ((1.0 - f) * s.diffuse / PI + f * spread * hides * s.again) * nl;
}

// The share of light that a surface mirrors for F0 = 0 and what F0 adds to it.
fn mirror_shares(rough: f32, nv: f32) -> vec2<f32> {
    let side = vec2<f32>(textureDimensions(shares));
    let at = (vec2<f32>(nv, rough) * (side - 1.0) + 0.5) / side;
    return textureSampleLevel(shares, around_sampler, at, 0.0).xy;
}

fn normal_of(v: Out, front: bool) -> vec3<f32> {
    var n = normalize(v.normal);
    // Taken before any return, where all pixels still agree.
    let uv = uv_of(3u, v.uv);
    let e1 = dpdx(v.at);
    let e2 = dpdy(v.at);
    let d1 = dpdx(uv);
    let d2 = dpdy(uv);
    let s = textureSample(normal_map, normal_sampler, uv).xyz * 2.0 - 1.0;
    if has(3u) {
        var t = v.tangent.xyz;
        var b = cross(n, t) * v.tangent.w;
        if v.tangent.w == 0.0 {
            // Without tangents in the file, from how the texture runs on screen.
            let across = cross(e2, n);
            let down = cross(n, e1);
            t = across * d1.x + down * d2.x;
            b = across * d1.y + down * d2.y;
            let k = sign(dot(e1, across)) * inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-30));
            t *= k;
            // Texture rows run down, the second axis of a normal map up.
            b *= -k;
        }
        let bent = t * s.x * M.surface.z + b * s.y * M.surface.z + n * s.z;
        n = bent / max(length(bent), 1e-20);
    }
    return select(-n, n, front);
}

fn shade(v: Out, facing: bool) -> vec4<f32> {
    let front = facing != (v.mirrored == 1u);
    let base = base_color(v);
    let glow = M.emission.rgb * M.emission.w * textureSample(emission_map, emission_sampler, uv_of(1u, v.uv)).rgb;
    let mr = textureSample(rough_map, rough_sampler, uv_of(2u, v.uv));
    let open = mix(1.0, textureSample(occlusion_map, occlusion_sampler, uv_of(4u, v.uv)).r, M.surface.w);
    let n = normal_of(v, front);
    if base.a < M.flags.x { discard; }
    if M.flags.y > 0.5 { return vec4<f32>(base.rgb, base.a); }

    let metal = clamp(M.surface.x * mr.b, 0.0, 1.0);
    let rough = clamp(M.surface.y * mr.g, 0.045, 1.0);
    var s: Surface;
    s.v = normalize(F.eye.xyz - v.at * F.eye.w);
    s.n = n;
    s.nv = max(dot(n, s.v), 1e-4);
    s.a = rough * rough;
    s.diffuse = base.rgb * (1.0 - metal);
    s.f0 = mix(vec3<f32>(0.04), base.rgb, metal);

    let parts = mirror_shares(rough, s.nv);
    // Light that bounces between the facets of rough surfaces before it leaves.
    s.again = 1.0 + s.f0 * (1.0 / max(parts.x + parts.y, 1e-3) - 1.0);
    let share = (s.f0 * parts.x + parts.y) * s.again;
    let mirror = mirrored(reflect(-s.v, n), rough * F.around.w);
    var light = (gathered(n) * s.diffuse * (1.0 - share) + mirror * share) * open + glow;
    for (var i = 0u; i < F.counts.x; i++) {
        let l = lights[i];
        var toward = -l.toward.xyz;
        var strength = 1.0;
        if l.toward.w > 0.5 {
            let way = l.at.xyz - v.at;
            let d2 = max(dot(way, way), 1e-8);
            toward = way / sqrt(d2);
            strength = 1.0 / d2;
            if l.at.w > 0.0 {
                let r = d2 / (l.at.w * l.at.w);
                strength *= clamp(1.0 - r * r, 0.0, 1.0);
            }
            if l.toward.w > 1.5 {
                let edge = clamp(dot(-toward, l.toward.xyz) * l.cone.x + l.cone.y, 0.0, 1.0);
                strength *= edge * edge;
            }
        } else if i + 1u == F.counts.y {
            strength = sunlit(v.at, normalize(v.normal) * select(-1.0, 1.0, front));
        }
        light += reflected(s, toward) * l.color.rgb * strength;
    }
    return vec4<f32>(light, base.a);
}

// Half floats end at 65504, and a value that is not a number would spread.
fn exposed(c: vec3<f32>) -> vec3<f32> {
    return clamp(c * F.scale.x, vec3<f32>(0.0), vec3<f32>(60000.0));
}

struct Pixel { @location(0) color: vec4<f32>, @location(1) id: vec2<u32> }

@fragment
fn solid(v: Out, @builtin(front_facing) front: bool) -> Pixel {
    return Pixel(vec4<f32>(exposed(shade(v, front).rgb), 1.0), vec2<u32>(v.id, 0u));
}
@fragment
fn glass(v: Out, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let c = shade(v, front);
    return vec4<f32>(exposed(c.rgb), clamp(c.a, 0.0, 1.0));
}
// What is more than half opaque hides what lies behind from selection.
@fragment
fn glass_id(v: Out) -> @location(1) vec2<u32> {
    if base_color(v).a < 0.5 { discard; }
    return vec2<u32>(v.id, 0u);
}

struct Whole { @builtin(position) at: vec4<f32>, @location(0) p: vec2<f32> }

@vertex
fn cover(@builtin(vertex_index) i: u32) -> Whole {
    let p = vec2<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    return Whole(vec4<f32>(p, 0.0, 1.0), p);
}

@fragment
fn backdrop(v: Whole) -> Pixel {
    var c = F.background.rgb;
    if F.background.w > 0.5 {
        let near = F.backward * vec4<f32>(v.p, 1.0, 1.0);
        let far = F.backward * vec4<f32>(v.p, 0.5, 1.0);
        c = mirrored(normalize(far.xyz / far.w - near.xyz / near.w), 0.0);
    }
    return Pixel(vec4<f32>(exposed(c), 1.0), vec2<u32>(0u));
}
