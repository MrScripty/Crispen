//! Another sky: a picture or a drawn one, and how it is joined with what stands before it.

use super::block::sky;
use super::plan::Pass;
use super::point::{self, Params};
use crate::image::Image;
use crate::math::{apply, mix, mix3, ramp};

type Rgb = [f32; 3];

const LUMA: Rgb = point::LUMA;
/// Each finer layer of clouds is turned, which hides the grid they are made on.
const TURN: [f32; 2] = [0.8, 0.6];
const LAYERS: i32 = 6;
/// Differences in light of what has the sky's color, and of what has surely another one.
const SAME: f32 = 0.06;
const OTHER: f32 = 0.3;

fn rgb(v: [f32; 4]) -> Rgb {
    [v[0], v[1], v[2]]
}

/// Where a pixel lies in the sky, by the matrix at `at`.
fn place(q: Params, at: usize, x: u32, y: u32) -> [f32; 2] {
    let [u, v, w] = apply(q.m3(at), [x as f32 + 0.5, y as f32 + 0.5, 1.0]);
    let w = w.max(1e-3);
    [u / w, v / w]
}

/// Beyond its edges, the picture of a sky goes on as its mirror image.
fn mirrored(v: f32, n: f32) -> f32 {
    let v = v - (v / (2.0 * n)).floor() * 2.0 * n;
    v.min(2.0 * n - v)
}

/// A picture of a sky, in the timeline's encoding. `u = [params block, block of its color
/// space]`, `f = [its pixels in one of the frame]`.
pub(super) fn picture(q: Params, src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let at = place(q, p.u[0] as usize, x, y);
    let size = [src.width as f32, src.height as f32];
    let n = (p.f[0].ceil() as i32).clamp(1, 16);
    let mut sum = [0.0; 3];
    for (j, i) in (0..n).flat_map(|j| (0..n).map(move |i| (j, i))) {
        let off = [i, j].map(|k| ((k as f32 + 0.5) / n as f32 - 0.5) * p.f[0]);
        let [u, v] = [0, 1].map(|c| mirrored(at[c] + off[c], size[c]));
        let v = if p.f[0] <= 1.0 {
            super::cpu::sharp(src, u, v)
        } else {
            src.bilinear(u, v)
        };
        for c in 0..3 {
            sum[c] += v[c];
        }
    }
    let c = point::input_transform(q, p.u[1] as usize, sum.map(|v| v / (n * n) as f32));
    [c[0], c[1], c[2], 1.0]
}

/// How thick clouds are at a place on them. Layers finer than a pixel fade out; `step` is
/// how far the next pixel is.
fn thickness(mut at: [f32; 2], time: f32, detail: f32, step: f32, layers: i32) -> f32 {
    let (mut sum, mut all, mut share, mut size) = (0.0, 0.0, 1.0f32, 1.0f32);
    for i in 0..LAYERS {
        if i < layers {
            let seen = (2.0 - 4.0 * step * size).clamp(0.0, 1.0);
            let p = [at[0], at[1], time * (1.0 + 0.5 * i as f32)];
            sum += share * seen * point::cloud_layer(p, 0, (i as u32).wrapping_mul(0x9e37_79b9));
        }
        all += share;
        share *= detail;
        size *= 2.0;
        at = [
            2.0 * (TURN[0] * at[0] - TURN[1] * at[1]) + 17.0,
            2.0 * (TURN[1] * at[0] + TURN[0] * at[1]) + 31.0,
        ];
    }
    0.5 + 1.6 * sum / all
}

/// A drawn sky, in the timeline's encoding. `u = [params block, block of the node]`.
pub(super) fn draw(q: Params, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (b, node) = (p.u[0] as usize, p.u[1] as usize);
    let f = |i: usize| q.f(b + i);
    let color = |i: usize| [f(i), f(i + 1), f(i + 2)];
    let at = place(q, b, x, y);
    // How high above the horizon.
    let up = f(sky::HORIZON) - at[1];
    let high = up.max(0.0);
    let far = (-high / f(sky::HAZE).max(0.01)).exp();
    let mut light = mix3(color(sky::ZENITH), color(sky::NEAR_HORIZON), far);

    let sun = [f(sky::SUN_AT), f(sky::SUN_AT + 1)];
    let (size, away) = (f(sky::SUN_SIZE), (at[0] - sun[0]).hypot(at[1] - sun[1]));
    let near = away / (3.0 * size);
    let shine = f(sky::SUN)
        * (1.0 - ramp(0.9 * size, 1.1 * size, away) + f(sky::GLARE) / (1.0 + near * near));
    let sunlight = color(sky::SUN_COLOR);
    for c in 0..3 {
        light[c] += sunlight[c] * shine;
    }

    if f(sky::CLOUDS) > 0.0 && up > 0.0 {
        // Clouds lie on a level above, which seems to come down toward the horizon.
        let size = f(sky::CLOUD_SIZE);
        let over = |at: [f32; 2]| {
            let k = 1.0 / ((f(sky::HORIZON) - at[1]).max(0.0) + 0.15);
            [at[0] * k / (size * f(sky::STRETCH)), k / size]
        };
        let here = over(at);
        let way = over(sun);
        let way = [way[0] - here[0], way[1] - here[1]];
        let k = 0.3 / way[0].hypot(way[1]).max(1e-3);
        let way = way.map(|v| v * k);
        let drift = f(sky::DRIFT);
        let (time, detail) = (f(sky::TIME), f(sky::DETAIL));
        let step = f(sky::PIXEL) / ((high + 0.15) * (high + 0.15) * size);
        let here = [here[0] + drift, here[1]];
        let thick = thickness(here, time, detail, step, LAYERS);
        // Lit where there is less cloud toward the sun.
        let toward = thickness([here[0] + way[0], here[1] + way[1]], time, detail, step, 4);
        let least = 0.88 - 0.88 * f(sky::COVER);
        let soft = 0.02 + 0.3 * f(sky::SOFT);
        let lit = (0.6 + 2.5 * (thick - toward)).clamp(0.0, 1.0);
        let shade = mix(0.35, 1.0, lit) * (1.0 - 0.35 * ramp(0.0, 0.35, thick - least));
        let there = ramp(least - soft, least + soft, thick) * (high * 12.0).min(1.0);
        let cloud = color(sky::CLOUD_COLOR).map(|v| v * shade);
        let cloud = mix3(cloud, color(sky::NEAR_HORIZON), far * far);
        light = mix3(light, cloud, there * f(sky::CLOUDS));
    }
    let c = point::timeline_encode(q, node, light);
    [c[0], c[1], c[2], 1.0]
}

/// Light where the key is full, and its weight. A bright sun counts for little. Inputs:
/// picture, key in alpha. `u = [params block of the node]`.
pub(super) fn share(q: Params, src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let light = point::timeline_decode(q, p.u[0] as usize, rgb(src[0].at(x, y)));
    let k = src[1].at(x, y)[3].clamp(0.0, 1.0);
    let most = light.iter().copied().fold(0.0, f32::max);
    // Half a key is no clear view of the sky.
    let weight = ramp(0.7, 0.98, k) / (1.0 + most);
    [
        light[0] * weight,
        light[1] * weight,
        light[2] * weight,
        weight,
    ]
}

/// Around the key's edge, what has the old sky's color is sky, too. Inputs: picture, graded
/// sky with the key in alpha, the old sky's light times its weight, the key of an area.
/// `u = [params block of the node]`.
pub(super) fn gaps(q: Params, src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let sky = src[1].at(x, y);
    let soft = |i: &Image| {
        i.bilinear(
            (x as f32 + 0.5) * i.width as f32 / src[1].width as f32,
            (y as f32 + 0.5) * i.height as f32 / src[1].height as f32,
        )
    };
    let (old, around) = (soft(src[2]), soft(src[3])[3]);
    if old[3] < 1e-6 {
        return sky;
    }
    let light = point::timeline_decode(q, p.u[0] as usize, rgb(src[0].at(x, y)));
    let apart = (0..3)
        .map(|c| (light[c] / (old[c] / old[3]).max(1e-4) - 1.0).abs())
        .fold(0.0, f32::max);
    let same = 1.0 - ramp(SAME, OTHER, apart);
    let k = sky[3].max(same * ramp(0.02, 0.1, around));
    [sky[0], sky[1], sky[2], k]
}

/// How much more light than the old sky the new one sends. Inputs: the mean of each, and
/// what each is close by. `f = [how much of the change in color, and of that in brightness,
/// how much of both comes from close by]`.
pub(super) fn gain(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let whole = [src[0].at(0, 0), src[1].at(0, 0)];
    let far = change(whole, p.f[0], p.f[1]);
    if p.f[2] <= 0.0 {
        return [far[0], far[1], far[2], 1.0];
    }
    // Where no sky is close, it is the whole sky that counts.
    let near = [0, 1].map(|i| {
        let (near, all) = (src[i + 2].at(x, y), whole[i]);
        std::array::from_fn(|c| near[c] + 0.02 * all[c])
    });
    let near = change(near, p.f[0], p.f[1]);
    let [r, g, b] = std::array::from_fn(|c| far[c].powf(1.0 - p.f[2]) * near[c].powf(p.f[2]));
    [r, g, b, 1.0]
}

/// The gain from one light to another, both times their weight.
fn change([old, new]: [[f32; 4]; 2], color: f32, light: f32) -> Rgb {
    if old[3] < 1e-6 || new[3] < 1e-6 {
        return [1.0; 3];
    }
    let [old, new] = [old, new].map(|m| rgb(m).map(|v| (v / m[3]).max(1e-4)));
    let sum = |v: Rgb| crate::math::dot(LUMA, v).max(1e-4);
    let whole = (sum(new) / sum(old)).clamp(1.0 / 16.0, 16.0);
    std::array::from_fn(|c| {
        let each = (new[c] / old[c] / whole).clamp(0.25, 4.0);
        each.powf(color) * whole.powf(light)
    })
}

/// The new sky behind what stands before it. At a half covered edge, the old sky's light is
/// taken out of the picture first. Inputs: picture, graded sky with the key in alpha, the
/// old sky's light times its weight, gain of the foreground. `u = [params block of the
/// node, has a gain]`, `f = [how much of the old light is taken out]`.
pub(super) fn join(q: Params, src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let b = p.u[0] as usize;
    let (own, sky) = (rgb(src[0].at(x, y)), src[1].at(x, y));
    let (new, shares) = point::shares(q, b, own, rgb(sky), sky[3]);
    let [own, new] = [own, new].map(|v| point::timeline_decode(q, b, v));
    let size = [src[1].width as f32, src[1].height as f32];
    let old = src[2].bilinear(
        (x as f32 + 0.5) * src[2].width as f32 / size[0],
        (y as f32 + 0.5) * src[2].height as f32 / size[1],
    );
    let gain = if p.u[1] != 0 {
        src[3].bilinear(
            (x as f32 + 0.5) * src[3].width as f32 / size[0],
            (y as f32 + 0.5) * src[3].height as f32 / size[1],
        )
    } else {
        [1.0; 4]
    };
    let k = sky[3].clamp(0.0, 1.0);
    let sum = std::array::from_fn(|c| {
        let mut front = own[c];
        if old[3] > 1e-6 && front > 0.0 {
            let clean = (front - k * old[c] / old[3]) / (1.0 - k).max(1e-3);
            front = mix(front, clean.clamp(0.0, front), p.f[0]);
        }
        front * gain[c] * (1.0 - shares[c]) + new[c] * shares[c]
    });
    let o = point::timeline_encode(q, b, sum);
    [o[0], o[1], o[2], sky[3]]
}
