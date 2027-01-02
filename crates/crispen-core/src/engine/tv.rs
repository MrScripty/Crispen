//! Pictures that were broadcast, recorded on tape and shown on an old tube.

use std::f32::consts::TAU;

use super::plan::Pass;
use super::point::{LUMA, hash3};
use crate::grade::Television;
use crate::image::Image;
use crate::math::{dot, mix, ramp};

/// Samples on each side of a blurred pixel.
const MOST: u32 = 24;
/// Numbers of a frame, see [`sheet`].
pub const SHEET: usize = 24;

/// How far to look along a line for luma and for color: `[samples, pixels between them]`
/// of each, and sigma of each in pixels.
pub fn bands(t: &Television, height: f32) -> ([u32; 4], [f32; 2]) {
    let sigma = [0.008 * t.softness, 0.03 * t.color_softness].map(|v| v.max(0.0) * height);
    let [a, b] = sigma.map(|s| {
        let reach = (2.5 * s).ceil() as u32;
        let step = reach.div_ceil(MOST).max(1);
        [reach.div_ceil(step), step]
    });
    ([a[0], a[1], b[0], b[1]], sigma)
}

/// What [`show`] needs to know, in this order. Lengths are in picture heights.
pub fn sheet(t: &Television, frame: u32, black: f32, white: f32) -> [f32; SHEET] {
    let turn = (t.roll + t.roll_speed * frame as f32 / 100.0).rem_euclid(1.0);
    // Without rolling, the space between two pictures is out of sight.
    let bar = if turn == 0.0 { 0.0 } else { t.bar };
    [
        t.noise,
        t.color_noise,
        t.noise_size.max(1e-4),
        t.ghost,
        t.ghost_offset,
        t.color_shift,
        t.wobble,
        t.tracking,
        t.dropouts,
        turn,
        bar,
        t.lines,
        t.line_count.max(1) as f32,
        t.curve,
        black,
        white,
        // Up to 24 bits are exact.
        (frame & 0xff_ffff) as f32,
        (t.seed & 0xff_ffff) as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
}

/// Luma, and blue and red above it, as soft along the line as the signal lets them be.
/// `u` and `f` are those of [`bands`].
pub(super) fn band(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let along = |reach: u32, step: u32, sigma: f32| {
        let (mut sum, mut all) = ([0.0f32; 3], 0.0);
        for i in -(reach as i32)..=reach as i32 {
            let far = (i * step as i32) as f32 / sigma.max(1e-3);
            let w = (-0.5 * far * far).exp();
            let c = src.clamped(x as i32 + i * step as i32, y as i32);
            (0..3).for_each(|k| sum[k] += w * c[k]);
            all += w;
        }
        sum.map(|v| v / all)
    };
    let luma = dot(LUMA, along(p.u[0], p.u[1], p.f[0]));
    let c = along(p.u[2], p.u[3], p.f[1]);
    let own = dot(LUMA, c);
    [luma, c[2] - own, c[0] - own, 1.0]
}

/// Smooth noise of −0.5..0.5 along a line.
fn waver(at: f32, seed: u32) -> f32 {
    let i = at.floor();
    let t = ramp(0.0, 1.0, at - i);
    mix(
        hash3(i as i32, 0, seed)[0],
        hash3(i as i32 + 1, 0, seed)[0],
        t,
    )
}

/// Smooth noise of −0.5..0.5 in a plane, three numbers of it.
pub(super) fn cloud(x: f32, y: f32, seed: u32) -> [f32; 3] {
    let (i, j) = (x.floor(), y.floor());
    let (s, t) = (ramp(0.0, 1.0, x - i), ramp(0.0, 1.0, y - j));
    let at = |a, b| hash3(i as i32 + a, j as i32 + b, seed);
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    std::array::from_fn(|k| mix(mix(a[k], b[k], s), mix(c[k], d[k], s), t))
}

/// The picture on the screen, from what [`band`] gives. `v` is the [`sheet`].
pub(super) fn show(src: &Image, v: &[f32], x: u32, y: u32) -> [f32; 4] {
    let height = src.height as f32;
    let wide = src.width as f32 / height;
    let [
        noise,
        color_noise,
        grain,
        ghost,
        ghost_offset,
        shift,
        wobble,
        tracking,
    ] = std::array::from_fn(|i| v[i]);
    let [dropouts, turn, bar, lines, count, curve, black, white] =
        std::array::from_fn(|i| v[8 + i]);
    let seed = (v[16] as u32)
        .wrapping_mul(16)
        .wrapping_add((v[17] as u32).wrapping_mul(0x9e37));
    let range = white - black;

    // Where the glass shows the picture.
    let from = [
        (x as f32 + 0.5) / height - 0.5 * wide,
        (y as f32 + 0.5) / height - 0.5,
    ];
    // The middle of the upper and lower edge stays where it is.
    let far = from[0] * from[0] + from[1] * from[1];
    let bend = (1.0 + 0.35 * curve * far) / (1.0 + 0.0875 * curve);
    let on = from.map(|c| c * bend);
    let corner = 0.12 * curve;
    let d = [
        on[0].abs() - 0.5 * wide + corner,
        on[1].abs() - 0.5 + corner,
    ];
    let out = d[0].max(0.0).hypot(d[1].max(0.0)) + d[0].max(d[1]).min(0.0) - corner;
    let glass = if curve > 0.0 {
        (0.5 - out * height * 0.5).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let down = on[1] + 0.5 + turn;
    let down = if turn > 0.0 {
        down - down.floor()
    } else {
        down
    };
    let line = down * count;

    // The tape moves past the head unevenly, most of all where the heads take turns.
    let low = tracking * ramp(0.93, 0.985, down);
    let shake = 0.02 * waver(line / 24.0, seed) + 0.006 * waver(line, seed + 1);
    let off = wobble * shake + low * (0.12 + 0.15 * waver(line * 0.5, seed + 2));
    let across = on[0] + 0.5 * wide + off;
    let at = |x: f32| src.bilinear(x * height, down * height);
    let mut luma = at(across)[0];
    let color = at(across - shift);
    let mut color = [color[1], color[2]];
    if ghost > 0.0 {
        let other = at(across - ghost_offset)[0] - black;
        luma = black + (luma - black + ghost * other) / (1.0 + ghost);
    }

    let n = cloud(across / grain, line, seed + 3);
    luma += range * (noise + 0.5 * low) * n[0];
    let n = cloud(across / (3.0 * grain), line * 0.5, seed + 4);
    color[0] += range * color_noise * n[1];
    color[1] += range * color_noise * n[2];

    // Where the tape lost its coating.
    let (i, j) = ((across / 0.5).floor(), (line * 0.5).floor());
    let [there, start, long] = hash3(i as i32, j as i32, seed + 5).map(|v| v + 0.5);
    if there < 0.06 * dropouts {
        let t = (across - (i + 0.6 * start) * 0.5) / (0.03 + 0.17 * long);
        let thick = 1.0 - (2.0 * (line * 0.5 - j) - 1.0).abs();
        let k = ramp(0.0, 0.08, t) * (1.0 - ramp(0.3, 1.0, t)) * ramp(0.0, 0.6, thick);
        luma = mix(luma, white, 0.9 * k);
        color = color.map(|c| c * (1.0 - k));
    }

    let edge = down.min(1.0 - down);
    let dark = if bar > 0.0 {
        1.0 - ramp(0.5 * bar - 0.003, 0.5 * bar + 0.003, edge)
    } else {
        0.0
    };
    // Lines that are too fine for this picture would only make patterns.
    let seen = lines * ramp(1.5, 3.0, height / count);
    // A bright beam is wider and fills more of the space between the lines.
    let gap = (0.5 + 0.5 * (TAU * line.fract()).cos()).powi(2);
    let full = 0.6 * ((luma - black) / range).clamp(0.0, 1.0);
    let light = glass * (1.0 - dark) * (1.0 - seen * gap * (1.0 - full));
    let r = luma + color[1];
    let b = luma + color[0];
    let g = (luma - LUMA[0] * r - LUMA[2] * b) / LUMA[1];
    let [r, g, b] = [r, g, b].map(|c| black + (c - black) * light);
    [r, g, b, 1.0]
}
