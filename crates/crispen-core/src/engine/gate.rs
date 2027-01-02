//! The opening that a picture is seen through, and light that a prism spreads.

use super::plan::Pass;
use super::point::{self, Params};
use crate::grade::Gate;
use crate::image::Image;

/// Half the width and height of the largest opening in a frame, in pixels.
pub(super) fn opening(size: [u32; 2], ratio: f32) -> [f32; 2] {
    let [w, h] = size.map(|n| n as f32 * 0.5);
    let ratio = ratio.clamp(0.1, 10.0);
    [w.min(h * ratio), h.min(w / ratio)]
}

/// What the passes need to know: half the opening and the radius of its corners, all as large
/// as they are seen.
pub(super) fn seen(g: &Gate, size: [u32; 2], ratio: f32, soft: f32) -> [f32; 3] {
    let scale = g.scale.clamp(0.05, 1.0);
    let half = opening(size, ratio).map(|n| n * scale);
    let radius = g.round.clamp(0.0, 1.0) * half[0].min(half[1]);
    let mut out = [half[0], half[1], radius];
    for (out, whole) in out.iter_mut().zip(size.map(|n| n as f32 * 0.5)) {
        // An edge at the end of the picture is not a soft one.
        if radius == 0.0 && *out > whole - 0.01 {
            *out += soft.max(1.0);
        }
    }
    out
}

/// How far a point is outside of a rectangle with round corners.
fn outside(at: [f32; 2], half: [f32; 2], radius: f32) -> f32 {
    let d = [0, 1].map(|i| at[i].abs() - half[i] + radius);
    let corner = d[0].max(0.0).hypot(d[1].max(0.0));
    corner + d[0].max(d[1]).min(0.0) - radius
}

fn rgb(v: [f32; 4]) -> [f32; 3] {
    [v[0], v[1], v[2]]
}

/// What is in the opening, so large that it covers the whole frame. `f = [how much larger,
/// half the opening in the picture]`.
pub(super) fn behind(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let middle = [src.width, src.height].map(|n| n as f32 * 0.5);
    let at = [x as f32 + 0.5, y as f32 + 0.5];
    let [u, v] = [0, 1].map(|i| {
        let most = (p.f[1 + i] - 0.5).max(0.0);
        middle[i] + ((at[i] - middle[i]) / p.f[0]).clamp(-most, most)
    });
    src.bilinear(u, v)
}

/// The picture in its opening in front of what is behind it. `u = [params block of the node,
/// params block of the tool]`.
pub(super) fn gate(q: Params, src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (b, g) = (p.u[0] as usize, &q.p[p.u[1] as usize..]);
    let middle = [src[0].width, src[0].height].map(|n| n as f32 * 0.5);
    let at = [x as f32 + 0.5 - middle[0], y as f32 + 0.5 - middle[1]];
    let half = [g[0], g[1]];
    let (radius, soft, scale) = (g[2], g[3].max(1.0), g[4]);
    let light = |v: [f32; 4]| point::timeline_decode(q, b, rgb(v));
    let own = src[0].bilinear(middle[0] + at[0] / scale, middle[1] + at[1] / scale);
    let (fade, shadow) = (g[5], g[6]);
    let color = [g[10], g[11], g[12]];
    let back = light(src[1].at(x, y));
    let back: [f32; 3] = std::array::from_fn(|c| back[c] + (color[c] - back[c]) * fade);
    let from = [at[0] - g[7], at[1] - g[8]];
    let deep = (0.5 - outside(from, half, radius) / g[9].max(1.0)).clamp(0.0, 1.0);
    let deep = 1.0 - shadow * deep * deep * (3.0 - 2.0 * deep);
    let there: f32 = (0.5 - outside(at, half, radius) / soft).clamp(0.0, 1.0);
    let front = light(own);
    let sum = std::array::from_fn(|c| {
        let back = back[c] * deep;
        back + (front[c] - back) * there
    });
    let out = point::timeline_encode(q, b, sum);
    [out[0], out[1], out[2], src[0].at(x, y)[3]]
}

/// Red, green and blue of a picture that grows by other amounts around a point. `u = [params
/// block, samples]`, `f = [the point, how much more blue grows than green, and how far each
/// of them is smeared]`.
pub(super) fn prism(q: Params, src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (b, n) = (p.u[0] as usize, p.u[1].max(1));
    let center = [p.f[0], p.f[1]];
    let at = [x as f32 + 0.5 - center[0], y as f32 + 0.5 - center[1]];
    let mut sum = [0.0; 3];
    for i in 0..n {
        let along = (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        for (c, sum) in sum.iter_mut().enumerate() {
            let larger = 1.0 + (c as f32 - 1.0) * p.f[2] + along * p.f[3];
            let v = src.bilinear(center[0] + at[0] / larger, center[1] + at[1] / larger);
            *sum += point::timeline_decode(q, b, rgb(v))[c];
        }
    }
    let out = point::timeline_encode(q, b, sum.map(|v| v / n as f32));
    [out[0], out[1], out[2], src.at(x, y)[3]]
}
