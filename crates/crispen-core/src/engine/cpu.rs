//! Reference renderer: runs a [`Plan`] on the CPU.
//!
//! Used where no GPU is available and as the oracle for the GPU renderer.

use rayon::prelude::*;

use super::block::{light, output};
use super::plan::{
    self, EffectError, EffectHost, EffectInput, EffectKind, NoEffects, Op, Pass, Plan,
};
use super::point::{self, LUMA, Params, Site};
use super::texture;
use crate::color::transfer::{decode_rgb, encode_rgb};
use crate::depth::DEPTH_SIZE;
use crate::image::Image;
use crate::mask::MASK_SIZE;
use crate::math::{Rgb, dot, mix, mix3, ramp};

fn rgb(p: [f32; 4]) -> Rgb {
    [p[0], p[1], p[2]]
}

fn with_alpha(c: Rgb, a: f32) -> [f32; 4] {
    [c[0], c[1], c[2], a]
}

/// Execute a plan that needs one frame and no effects.
pub fn render(plan: &Plan, source: &Image) -> Image {
    render_with(plan, &[source], &mut NoEffects).expect("the plan has no effects")
}

/// Execute every pass. `sources` are the frames listed in [`Plan::sources`], in
/// the size the plan was made for.
pub fn render_with(
    plan: &Plan,
    sources: &[&Image],
    effects: &mut dyn EffectHost,
) -> Result<Image, EffectError> {
    assert_eq!(plan.sources.len(), sources.len(), "frames are missing");
    for (s, i) in plan.sources.iter().zip(sources) {
        let size = [i.width, i.height];
        assert_eq!(
            plan.textures[s.texture], size,
            "plan made for another image"
        );
    }
    let external = |id: usize| {
        let i = plan.sources.iter().position(|s| s.texture == id)?;
        Some(sources[i])
    };
    let mut last_use = vec![0; plan.textures.len()];
    for (i, p) in plan.passes.iter().enumerate() {
        for t in plan.read_by(p) {
            last_use[t] = i;
        }
    }
    let mut images: Vec<Option<Image>> = vec![None; plan.textures.len()];
    for (i, p) in plan.passes.iter().enumerate() {
        let out = {
            let image = |id: usize| {
                external(id).unwrap_or_else(|| images[id].as_ref().expect("passes are ordered"))
            };
            let input = |slot: usize| {
                let id = p.inputs[slot].or(p.inputs[0]);
                image(id.expect("every pass has an input"))
            };
            if p.op == Op::Effect {
                let call = &plan.effects[p.u[0] as usize];
                if let EffectKind::Script(script, params) = &call.kind {
                    let key = call.key.map(image);
                    script.render(input(0), key, call.frame, params)
                } else {
                    let others = call.others.iter().map(|(f, id)| (*f, image(*id).clone()));
                    let input = EffectInput {
                        picture: input(0).clone(),
                        key: call.key.map(|id| image(id).clone()),
                        others: others.collect(),
                    };
                    effects.run(call, input)?
                }
            } else if p.op == Op::Edges {
                super::edges::refine(&plan.edges[p.u[0] as usize], input(0), input(1), input(2))
            } else {
                run(plan, p, [input(0), input(1), input(2), input(3)])
            }
        };
        images[p.output] = Some(out);
        for t in plan.read_by(p) {
            if last_use[t] == i && t != plan.output {
                images[t] = None;
            }
        }
    }
    Ok(images[plan.output].take().expect("the output was rendered"))
}

fn run(plan: &Plan, p: &Pass, src: [&Image; 4]) -> Image {
    let [w, h] = plan.textures[p.output];
    let q = Params {
        p: &plan.params,
        luts: &plan.luts,
    };
    let height = h as f32;
    let pixel = |x: u32, y: u32| -> [f32; 4] {
        let site = Site {
            x: x as f32 + 0.5,
            y: y as f32 + 0.5,
            height,
        };
        let at = |i: usize| src[i].clamped(x as i32, y as i32);
        // Sample a smaller blurred image at this pixel's position.
        let soft = |i: usize| {
            let s = src[i];
            s.bilinear(
                site.x * s.width as f32 / w as f32,
                site.y * s.height as f32 / h as f32,
            )
        };
        match p.op {
            Op::Resample => resample(src[0], &p.f, site),
            Op::Repair => repair(q, src[0], p, [x as i32, y as i32]),
            Op::Lens => lens(q, src[0], p, site),
            Op::Chain => chain(q, p, at(0), at(1)[3], at(2)[3], site, [w as f32, h as f32]),
            Op::Qualify => [point::run_qualify(q, p.u[0] as usize, rgb(at(0))); 4],
            Op::MatteClip => [point::clip_matte(q, p.u[0] as usize, at(0)[0]); 4],
            Op::MatteTone => {
                let b = p.u[0] as usize;
                let x = point::to_node_space(q, b, rgb(at(1)));
                [point::tone_matte(q, b, at(0)[0], x); 4]
            }
            Op::MattePack => {
                let light = brightness(q, p.u[0], soft(1));
                let k = soft(0)[0];
                [light, k, light * light, light * k]
            }
            Op::MatteSpread => {
                let [y, _, square, _] = at(0);
                [(square - y * y).max(0.0), 0.0, 0.0, 1.0]
            }
            Op::Average => {
                let mut sum = [0.0f32; 4];
                for v in &src[0].pixels {
                    sum = std::array::from_fn(|c| sum[c] + v[c]);
                }
                sum.map(|v| v / src[0].pixels.len() as f32)
            }
            Op::MatteFit => {
                let [y, k, square, product] = at(0);
                let spread = (square - y * y).max(0.0);
                let noise = if p.u[0] != 0 {
                    p.f[0] * src[1].at(0, 0)[0] / (spread + p.f[1])
                } else {
                    p.f[0]
                };
                // Where the matte falls as the picture gets brighter, only its average
                // counts.
                let a = (product - y * k).max(0.0) / (spread + noise).max(1e-9);
                [a, k - a * y, 0.0, 1.0]
            }
            Op::MatteApply => {
                let (k, fit) = (at(0)[0], soft(1));
                let even = fit[0] * brightness(q, p.u[0], at(2)) + fit[1];
                let rest = 1.0 - p.f[0];
                let k = match p.u[1] {
                    0 => even,
                    1 => (k.min(even) - p.f[0]) / rest,
                    _ => k.max(even) / rest,
                };
                [k.clamp(0.0, 1.0); 4]
            }
            Op::Grade => {
                let area = (p.u[1] != 0).then(|| soft(1)).map(|a| [a[0], a[1]]);
                with_alpha(point::run_grade(q, p.u[0] as usize, rgb(at(0)), area), 1.0)
            }
            Op::ToneLevel => {
                let y = match p.u[1] {
                    0 => point::tone_level(q, p.u[0] as usize, rgb(soft(0))),
                    _ => dot(LUMA, rgb(soft(0))),
                };
                // Twice, as the passes for mattes look for it in the third.
                [y, y * y, y * y, 1.0]
            }
            Op::ToneSolve => {
                let [y, square, ..] = at(0);
                let spread = (square - y * y).max(0.0);
                let own = spread / (spread + p.f[0]);
                [own, y * (1.0 - own), 0.0, 1.0]
            }
            Op::PopSolve => {
                let [y, square, ..] = at(0);
                let spread = (square - y * y).max(0.0);
                let edge = spread * (spread + p.f[0]);
                let own = edge / (edge + p.f[1] * src[1].at(0, 0)[0]).max(1e-12);
                [own, y * (1.0 - own), 0.0, 1.0]
            }
            Op::BandShare => {
                let c = at(0);
                let mut equal = -1.0;
                for (i, j) in around() {
                    let v = src[0].clamped(x as i32 + i, y as i32 + j);
                    let d = (0..3).fold(0.0f32, |m, k| m.max((v[k] - c[k]).abs()));
                    equal += (1.5 - d / (0.3 * p.f[0])).clamp(0.0, 1.0);
                }
                [equal / 24.0, 0.0, 0.0, 1.0]
            }
            Op::BandSmooth => {
                let first = at(1);
                let half = 0.5 * p.f[0];
                let limited = |v: f32, k: usize| v.clamp(first[k] - half, first[k] + half);
                let c: [f32; 3] = std::array::from_fn(|k| limited(at(0)[k], k));
                let (mut sum, mut total) = ([0.0f32; 3], [0.0f32; 3]);
                for (i, j) in around() {
                    let [i2, j2] = [i, j].map(|v| v * p.u[0] as i32);
                    let mut v = src[0].clamped(x as i32 + i2, y as i32 + j2);
                    if (i, j) == (0, 0) {
                        // Always near, whatever a small picture made of it.
                        v[..3].copy_from_slice(&c);
                    }
                    let near = [0.375, 0.25, 0.0625];
                    let k = near[i.unsigned_abs() as usize] * near[j.unsigned_abs() as usize];
                    for n in 0..3 {
                        let d = (v[n] - c[n]) / (2.0 * p.f[0]);
                        let w = k * (1.0 - d * d).max(0.0).powi(2);
                        sum[n] += w * v[n];
                        total[n] += w;
                    }
                }
                with_alpha(
                    std::array::from_fn(|k| limited(sum[k] / total[k], k)),
                    first[3],
                )
            }
            Op::BandMix => {
                let (c, smooth) = (at(0), at(1));
                let t = (at(2)[0] * 4.0 - 1.0).clamp(0.0, 1.0);
                let t = t * t * (3.0 - 2.0 * t);
                with_alpha(mix3(rgb(c), rgb(smooth), t), c[3])
            }
            Op::Halve => texture::halve(src[0], x, y),
            Op::Opponent => with_alpha(texture::opponent(at(0)), 1.0),
            Op::TextureBand => {
                let [steps, weights, above, last, apart, ..] = p.u;
                let own = at(0);
                let block = &plan.params[weights as usize..];
                let (weights, behind) = block.split_at(texture::WEIGHTS);
                let color = (apart != 0).then_some([behind[0], behind[1]]);
                let mut sum = [0.0; 3];
                if p.f[0] != 0.0 || color.is_some_and(|c| c[0] != 0.0) {
                    let how = [p.f[0], p.f[1]];
                    sum = texture::band(own, src[1], weights, steps, how, color, [x, y]);
                }
                if above != 0 {
                    let more = texture::double(src[2], x, y);
                    sum = std::array::from_fn(|c| sum[c] + more[c]);
                }
                if last != 0 {
                    let [_, _, tone @ .., _] = p.f;
                    let light = if color.is_some() {
                        own[0]
                    } else {
                        dot(LUMA, rgb(own))
                    };
                    let part = texture::tone(light, tone);
                    sum = std::array::from_fn(|c| own[c] + part * sum[c]);
                    if color.is_some() {
                        sum = texture::rgb_of(sum);
                    }
                }
                with_alpha(sum, 1.0)
            }
            Op::ContrastPop => {
                let (g, [a, b, ..]) = (rgb(at(0)), soft(1));
                let own = dot(LUMA, g);
                let y = a * own + b;
                let [gain, low, high, softness, ..] = p.f;
                // `inside` is how far between an end of the range and black or white.
                let fade = |inside: f32, end: f32| {
                    let wide = (end * softness).max(1e-4);
                    let u = ((inside - end) / wide + 1.0).clamp(0.0, 1.0);
                    u * (3.0 - 2.0 * u.sqrt())
                };
                let between = 0.5 * (own + y);
                let mut part = 1.0;
                if low > 0.0 {
                    part *= fade(between, low);
                }
                if high < 1.0 {
                    part *= fade(1.0 - between, 1.0 - high);
                }
                let more = gain * part * (own - y);
                with_alpha(g.map(|v| v + more), 1.0)
            }
            Op::Morph => morph(src[0], p, x, y),
            Op::Grow => {
                let shift = p.u[3] as i32 - p.u[2] as i32;
                let (x, y) = (x as i32 + shift, y as i32 + shift);
                let at = |i: u32| {
                    let i = (p.u[0] + i * 2) as usize;
                    let (dx, dy) = (q.f(i) as i32, q.f(i + 1) as i32);
                    src[0].clamped(x + dx, y + dy)[0] * p.f[0]
                };
                [(0..p.u[1]).map(at).fold(f32::MIN, f32::max) * p.f[0]; 4]
            }
            Op::Down => down(src[0], p.u[0], [w, h], x, y),
            Op::Blur => blur(src[0], p, x, y),
            Op::Atrous => atrous(src[0], p, x, y),
            Op::GuideMean => guide_mean(src[0], p, x, y),
            Op::GuideSolve => guide_solve([at(0), at(1), at(2), at(3)], p.f[0]),
            Op::GuideApply => {
                let (fit, k) = (soft(1), at(2)[0]);
                let fitted = dot(rgb(fit), rgb(at(0))) + fit[3];
                // Faint traces are noise.
                let fitted = ((fitted - 0.06) / 0.88).clamp(0.0, 1.0);
                [mix(k, fitted, p.f[0]); 4]
            }
            Op::FilterPack => with_alpha(rgb(soft(0)), soft(1)[0]),
            Op::FilterSolve => filter_solve([at(0), at(1), at(2), at(3)], p.u[0], p.f[0]),
            Op::FilterApply => {
                let x = rgb(at(0));
                let from = |i| {
                    let fit = soft(i);
                    dot(rgb(fit), x) + fit[3]
                };
                if p.u[0] != 0 {
                    [from(1); 4]
                } else {
                    with_alpha([1, 2, 3].map(from), 1.0)
                }
            }
            Op::Lerp => {
                let (a, b) = (soft(0), soft(1));
                std::array::from_fn(|c| mix(a[c], b[c], p.f[0]))
            }
            Op::Retouch => {
                let (g, fine, even) = (at(0), at(1), at(2));
                let edge = (soft(3)[0] * 2.5).min(1.0);
                let o = std::array::from_fn(|c| {
                    let smooth = even[c] + (g[c] - fine[c]) * p.f[1];
                    mix(g[c], smooth, p.f[0] * (1.0 - edge))
                });
                with_alpha(o, g[3])
            }
            Op::HazeArea => haze_area(src[0], p.u[0] as i32, x as i32, y as i32),
            Op::HazeLight if p.u[0] != 0 => {
                with_alpha([p.f[0], p.f[1], p.f[2]].map(|v| v.max(1e-4)), 1.0)
            }
            Op::HazeLight => haze_light(src[0]),
            Op::HazeDark => [haze_dark(rgb(at(0)), rgb(src[1].at(0, 0))); 4],
            Op::HazePack => {
                let (d, low) = (at(0)[0], at(1)[0]);
                [d, low, d * d, d * low]
            }
            Op::HazeSolve => {
                let [d, low, square, product] = at(0);
                let a = (product - d * low) / ((square - d * d).max(0.0) + p.f[0]);
                [a, low - a * d, 0.0, 1.0]
            }
            Op::Dehaze => {
                let b = p.u[0] as usize;
                let lin = point::node_decode(q, b, rgb(at(0)));
                let (fit, haze) = (soft(1), rgb(src[2].at(0, 0)));
                let veil = (fit[0] * haze_dark(lin, haze) + fit[1]).clamp(0.0, 1.0);
                let clear = if p.f[0] > 0.0 {
                    (1.0 - 0.95 * p.f[0] * veil).max(0.1)
                } else {
                    1.0 - 2.0 * p.f[0] * veil
                };
                // Values below 0 are colors outside the gamut, and stay.
                let freed: Rgb = std::array::from_fn(|c| {
                    ((lin[c] - haze[c]) / clear + haze[c]).max(lin[c].min(0.0))
                });
                // Haze washes colors out, so a strong one is not hazy: only its
                // brightness changes.
                let peak = lin[0].max(lin[1]).max(lin[2]).max(1e-6);
                let strong = ramp(0.2, 0.8, 1.0 - lin[0].min(lin[1]).min(lin[2]) / peak);
                let light = dot(LUMA, freed).max(0.0) / dot(LUMA, lin).max(1e-6);
                let o = std::array::from_fn(|c| mix(freed[c], lin[c] * light, strong));
                with_alpha(point::node_encode(q, b, o), 1.0)
            }
            Op::ScreenColor if p.u[0] != 0 => with_alpha([p.f[0], p.f[1], p.f[2]], 1.0),
            Op::ScreenColor => screen_color(src[0]),
            Op::ScreenWeigh => {
                let lin = point::node_decode(q, p.u[0] as usize, rgb(at(0)));
                let screen = rgb(src[1].at(0, 0));
                let w = screen_weight(lin, screen);
                // Where nothing is bare far and wide, it has the color that was found.
                let few = 1e-4;
                with_alpha(
                    std::array::from_fn(|c| lin[c] * w + screen[c] * few),
                    w + few,
                )
            }
            Op::ScreenFill => {
                let (a, b) = (at(0), soft(1));
                let k = (1.0 - 2.0 * a[3]).clamp(0.02, 1.0);
                std::array::from_fn(|c| a[c] + b[c] * k)
            }
            Op::ScreenKey => {
                let b = p.u[0] as usize;
                let code = rgb(at(0));
                let lin = point::node_decode(q, b, code);
                let field = soft(1);
                let screen = rgb(field).map(|v| v / field[3]);
                let m = main_channel(screen);
                let (pure, light) = (pureness(screen, m), screen[0] + screen[1] + screen[2]);
                // A grey screen is none.
                let k = if pure > 0.02 * light + 1e-5 {
                    in_front(lin, screen, m)
                } else {
                    1.0
                };
                if p.u[1] == 0 {
                    let [black, white] = [p.f[0], p.f[1].max(p.f[0] + 1e-3)];
                    [((k - black) / (white - black)).clamp(0.0, 1.0); 4]
                } else {
                    let near = (8.0 * soft(2)[3]).clamp(0.0, 1.0);
                    let [inside, beside] = [2.0 * p.f[3], 2.0 * p.f[3] - 1.0];
                    let spare = mix(inside.min(1.0), beside.max(0.0), near);
                    let free = without_screen(lin, screen, k, spare);
                    let free = point::node_encode(q, b, free);
                    with_alpha(std::array::from_fn(|c| mix(code[c], free[c], p.f[2])), 1.0)
                }
            }
            Op::LensPrepare => lens_prepare(q, src[0], src[1], p, x, y),
            Op::LensBlur => lens_blur(src[0], p, x, y),
            Op::PatchGap => {
                let n = p.u[1];
                let place = |v: u32, i: u32, from: u32, to: u32| {
                    ((v * n + i) as u64 * from as u64 / (to * n) as u64) as i32
                };
                let mut sum = [0.0; 4];
                for (j, i) in (0..n).flat_map(|j| (0..n).map(move |i| (j, i))) {
                    let from = src[0];
                    let x = place(x, i, from.width, w);
                    let y = place(y, j, from.height, h);
                    if src[1].clamped(x, y)[3] < PATCH_EDGE {
                        let (here, there) = (from.clamped(x, y), away(from, p, x, y));
                        for c in 0..3 {
                            sum[c] += here[c] - there[c];
                        }
                        sum[3] += 1.0;
                    }
                }
                sum.map(|v| v / (n * n) as f32)
            }
            Op::PatchRelax => {
                let known = at(0);
                if p.u[0] != 0 {
                    let k = known[3].max(1e-6);
                    with_alpha(rgb(known).map(|v| v / k), 1.0)
                } else {
                    let s = src[1];
                    let k = [s.width as f32 / w as f32, s.height as f32 / h as f32];
                    let near = |x: f32, y: f32| s.bilinear(x * k[0], y * k[1]);
                    let four = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
                        .map(|(i, j)| near(site.x + i, site.y + j));
                    let o = std::array::from_fn(|c| {
                        let mean = four.iter().map(|v| v[c]).sum::<f32>() * 0.25;
                        known[c] + (1.0 - known[3]) * mean
                    });
                    with_alpha(o, 1.0)
                }
            }
            Op::PatchFill if at(1)[3] <= 0.0 => at(0),
            Op::PatchFill => {
                let there = away(src[0], p, x as i32, y as i32);
                let even = if p.u[1] != 0 { soft(2) } else { [0.0; 4] };
                with_alpha(std::array::from_fn(|c| there[c] + even[c]), at(0)[3])
            }
            Op::LensApply => {
                let b = p.u[0] as usize;
                let size = if p.u[2] != 0 {
                    disc(p, at(2)[0])
                } else {
                    -p.f[0]
                };
                let own = ramp(0.25, 1.25, -size);
                let (sharp, rest) = (point::node_decode(q, b, rgb(at(0))), soft(1));
                let front = if p.u[2] != 0 { soft(3) } else { [0.0; 4] };
                let o = std::array::from_fn(|c| {
                    mix(sharp[c], rest[c], own) * (1.0 - front[3]) + front[c]
                });
                with_alpha(point::node_encode(q, b, o), 1.0)
            }
            Op::Tilt => {
                let down = site.x * p.f[0] + site.y * p.f[1] - p.f[2];
                let fade = if down < 0.0 { p.f[4] } else { p.f[5] };
                let away = ((down.abs() - p.f[3]).max(0.0) / fade).min(1.0);
                let d = 0.5 * away * down.signum();
                [d, d, d, 1.0]
            }
            Op::JpegWaves => super::jpeg::waves(src[0], p, x, y),
            Op::JpegRound => {
                let table = &plan.params[p.u[0] as usize..][..super::jpeg::TABLES];
                super::jpeg::round(src[0], table, x, y)
            }
            Op::JpegJoin => super::jpeg::join(src, p, x, y),
            Op::TvBand => super::tv::band(src[0], p, x, y),
            Op::Tv => {
                let sheet = &plan.params[p.u[0] as usize..][..super::tv::SHEET];
                super::tv::show(src[0], sheet, x, y)
            }
            Op::Damage => {
                let o = damaged(p, site);
                let ink = |v| point::node_encode(q, p.u[0] as usize, [v; 3]);
                let (dark, bright) = (ink(0.0), ink(1.0));
                let g = at(0);
                let o = std::array::from_fn(|c| mix(mix(g[c], dark[c], o[0]), bright[c], o[1]));
                with_alpha(o, g[3])
            }
            Op::Sharpen => {
                let (g, s) = (rgb(at(0)), rgb(soft(1)));
                // Spreading the edges made them fainter.
                let share = if p.u[0] != 0 {
                    (soft(2)[0] * 2.5).min(1.0)
                } else {
                    1.0
                };
                let o = std::array::from_fn(|c| {
                    let d = g[c] - s[c];
                    let kept = d.signum() * (d.abs() - p.f[1]).max(0.0);
                    g[c] + kept * p.f[0] * share
                });
                with_alpha(o, 1.0)
            }
            Op::Steps => {
                // A strong blur leaves a smaller picture.
                let s = src[0];
                let scale = [s.width as f32 / w as f32, s.height as f32 / h as f32];
                let near = |dx: f32, dy: f32| {
                    rgb(s.bilinear((site.x + dx) * scale[0], (site.y + dy) * scale[1]))
                };
                let (x0, x1) = (near(-1.0, 0.0), near(1.0, 0.0));
                let (y0, y1) = (near(0.0, -1.0), near(0.0, 1.0));
                let steepest = (0..3)
                    .map(|c| (x1[c] - x0[c]).hypot(y1[c] - y0[c]))
                    .fold(0.0, f32::max);
                // The height of a step that got as steep as this by the blur.
                let step = steepest * 0.5 * p.f[0] * 2.5066;
                let edge = ramp(0.5, 1.5, step / p.f[1].max(1e-6));
                [edge, edge, edge, 1.0]
            }
            Op::GlowExtract => {
                let lin = point::node_decode(q, p.u[0] as usize, rgb(at(0)));
                let peak = lin[0].max(lin[1]).max(lin[2]);
                let k = (peak - p.f[0]).max(0.0) / peak.max(1e-6);
                with_alpha(lin.map(|c| c.max(0.0) * k), 1.0)
            }
            Op::GlowAdd => {
                let b = p.u[0] as usize;
                let lin = point::node_decode(q, b, rgb(at(0)));
                let s = soft(1);
                let sum = std::array::from_fn(|c| lin[c] * (1.0 - p.f[3]) + s[c] * p.f[c]);
                with_alpha(point::node_encode(q, b, sum), 1.0)
            }
            Op::RaysLight => {
                let lin = point::node_decode(q, p.u[0] as usize, rgb(at(0)));
                let peak = lin[0].max(lin[1]).max(lin[2]);
                let mut k = (peak - p.f[0]).max(0.0) / peak.max(1e-6);
                if p.u[1] != 0 {
                    k *= at(1)[3].max(0.0);
                }
                let [_, ox, oy, shimmer, beams, time, dx, dy] = p.f;
                if shimmer > 0.0 {
                    let (u, around) = if p.u[2] != 0 {
                        ((site.x * dy - site.y * dx) / h as f32 * beams, 0)
                    } else {
                        let turn = (site.y - oy).atan2(site.x - ox) / std::f32::consts::TAU;
                        ((turn + 0.5) * beams, beams as i32)
                    };
                    k *= 1.0 - shimmer * point::clouds([u, 0.0, time], around);
                }
                with_alpha(lin.map(|c| c.max(0.0) * k), 1.0)
            }
            Op::Rays => rays(src[0], at(1), p, [site.x, site.y]),
            Op::Flare => {
                let b = p.u[0] as usize;
                let own = at(0);
                let size = [w as f32, h as f32];
                let mut light = point::flare(q, p.u[2] as usize, [site.x, site.y], size[1]);
                if p.u[3] != 0 {
                    let place = point::flare_place(q, p.u[2] as usize);
                    let inside = (0..2).all(|i| place[i] >= 0.0 && place[i] <= size[i]);
                    let [sx, sy] = [src[1].width as f32, src[1].height as f32];
                    let there = src[1].bilinear(place[0] * sx / size[0], place[1] * sy / size[1]);
                    for (l, t) in light.iter_mut().zip(there) {
                        *l *= if inside { t } else { 0.0 };
                    }
                }
                let add = |lin: Rgb| std::array::from_fn(|c| lin[c] + light[c]);
                let o = if p.u[1] != 0 {
                    point::timeline_encode(q, b, add(point::timeline_decode(q, b, rgb(own))))
                } else {
                    point::node_encode(q, b, add(point::node_decode(q, b, rgb(own))))
                };
                with_alpha(o, own[3])
            }
            Op::RaysAdd => {
                let b = p.u[0] as usize;
                let own = at(0);
                let light = soft(1);
                let [red, green, blue, haze, clouds, time, ..] = p.f;
                let mut k = 1.0;
                if haze > 0.0 {
                    let place = [site.x / clouds, site.y / clouds, time];
                    k -= haze * point::clouds(place, 0);
                }
                let tint = [red, green, blue];
                let add = |lin: Rgb| std::array::from_fn(|c| lin[c] + light[c] * tint[c] * k);
                let o = if p.u[1] != 0 {
                    point::timeline_encode(q, b, add(point::timeline_decode(q, b, rgb(own))))
                } else {
                    point::node_encode(q, b, add(point::node_decode(q, b, rgb(own))))
                };
                with_alpha(o, own[3])
            }
            Op::Paint => super::stylize::paint(src[0], p, x, y),
            Op::Stylize => super::stylize::stylize(&src, p, x, y),
            Op::Trail => super::trails::trail(q, src, p, x, y),
            Op::SkyPicture => super::sky::picture(q, src[0], p, x, y),
            Op::SkyDraw => super::sky::draw(q, p, x, y),
            Op::SkyShare => super::sky::share(q, src, p, x, y),
            Op::SkyGaps => super::sky::gaps(q, src, p, x, y),
            Op::SkyGain => super::sky::gain(src, p, x, y),
            Op::SkyJoin => super::sky::join(q, src, p, x, y),
            Op::GateFill => super::gate::behind(src[0], p, x, y),
            Op::Gate => super::gate::gate(q, src, p, x, y),
            Op::HaloPack => super::halos::pack(src[0], p, x, y),
            Op::HaloEdge => super::halos::edge(src, x, y),
            Op::DetailStat => super::detail::stat(src, p, x, y),
            Op::DetailFit => super::detail::fit(src, x, y),
            Op::DetailBest => super::detail::best(src, x, y),
            Op::DetailFrom => super::detail::from(src, x, y),
            Op::DetailLack => super::detail::lack(src, p, x, y),
            Op::DetailAdd => super::detail::add(src, p, x, y),
            Op::HaloMend => super::halos::mend(src, p, x, y),
            Op::Prism => super::gate::prism(q, src[0], p, x, y),
            Op::Distort => {
                let sheet = &plan.params[p.u[3] as usize..][..p.u[4] as usize];
                super::distort::distort(src[0], p, sheet, [site.x, site.y])
            }
            Op::Sweep => sweep(src[0], p, site),
            Op::MosaicCells => mosaic_cell(src[0], p, [x, y], [w, h]),
            Op::Mosaic => {
                let mut sum = [0.0; 4];
                for [dx, dy] in [[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]] {
                    let [i, j] =
                        cell_at(p, [src[0].width, src[0].height], [site.x + dx, site.y + dy]);
                    let v = src[0].clamped(i, j);
                    sum = std::array::from_fn(|c| sum[c] + v[c] / 4.0);
                }
                sum
            }
            Op::Reflect => {
                let [cx, cy, size, wide, rainbow, radius, ..] = p.f;
                let from = src[0];
                let mut o = [0.0, 0.0, 0.0, -radius];
                for (c, o) in o.iter_mut().take(3).enumerate() {
                    // Red is the largest.
                    let size = size * (1.0 + 0.05 * rainbow * (1.0 - c as f32));
                    let x = cx - (site.x / w as f32 - cx) / (size * wide);
                    let y = cy - (site.y / h as f32 - cy) / size;
                    if (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) {
                        let at = [x * from.width as f32, y * from.height as f32];
                        *o = from.bilinear(at[0], at[1])[c];
                    }
                }
                o
            }
            Op::AddLight => {
                let (light, before) = (soft(0), at(1));
                let before = if p.u[0] != 0 { rgb(before) } else { [0.0; 3] };
                let sum = std::array::from_fn(|c| before[c] + light[c] * p.f[c]);
                with_alpha(sum, 1.0)
            }
            Op::Fourier => fourier(q, src[0], p, x, y),
            Op::StarPattern => star_pattern(q, p, [x, y], [w, h]),
            Op::StarTimes => {
                let i = (y * w + x) as usize;
                // A real picture's transform at the opposite place is conjugate.
                let there = (h - y) % h * w + (w - x) % w;
                let (a, b) = (src[0].pixels[i], src[0].pixels[there as usize]);
                let (k, sum) = (src[1].pixels[i], src[1].pixels[0]);
                let all = 1.0 / (w * h) as f32;
                let [kr, kg, kb] = [0, 1, 2].map(|c| k[c] / sum[c].max(1e-20) * all);
                let red = [(a[0] + b[0]) / 2.0, (a[1] - b[1]) / 2.0];
                let green = [(a[0] - b[0]) / 2.0, (a[1] + b[1]) / 2.0];
                [
                    red[0] * kr + green[0] * kg,
                    red[1] * kr + green[1] * kg,
                    a[2] * kb,
                    a[3] * kb,
                ]
            }
            Op::Finish => {
                let matte = (p.u[1] != 0).then(|| at(2)[0]);
                let external = if p.u[2] != 0 { at(3)[3] } else { 1.0 };
                let b = p.u[0] as usize;
                let (x, graded) = (rgb(at(0)), rgb(at(1)));
                point::run_finish(q, b, x, graded, site, matte, external, p.u[3] != 0)
            }
            Op::Parallel => {
                let (sum, new, before) = (at(0), at(1), at(2));
                with_alpha(std::array::from_fn(|c| sum[c] + new[c] - before[c]), 1.0)
            }
            Op::Layer => {
                let (base, top) = (rgb(at(0)), at(1));
                with_alpha(
                    mix3(base, point::blend(p.u[0], base, rgb(top)), top[3]),
                    1.0,
                )
            }
            Op::Combine => [at(0)[0], at(1)[1], at(2)[2], 1.0],
            Op::KeyMix => {
                let (a, b) = (at(0), at(1));
                let [gain, offset, invert] = [p.f[0], p.f[1], p.f[2]];
                let k = point::adjust_key(b[3], gain, offset, invert != 0.0);
                with_alpha(rgb(a), point::mix_keys(p.u[0], a[3], k))
            }
            Op::Object => [object(q, src[0], p, x, y); 4],
            Op::ObjectSides => with_alpha(rgb(at(0)), object_side(p, at(1)[0], site)),
            Op::ObjectSolve => object_solve(q, p, [at(0), at(1), at(2), at(3)], site),
            Op::ObjectFit => {
                if off_source(on_outline(p, site.x, site.y)) {
                    return [0.0; 4];
                }
                let fit = soft(1);
                [(dot(rgb(fit), rgb(at(0))) + fit[3]).clamp(0.0, 1.0); 4]
            }
            Op::StrandGrid => strand_grid([src[0], src[1]], p.u[0], x, y),
            Op::StrandReach => strand_reach(src[0], p.u[0] as i32, x, y),
            Op::StrandKeep => {
                let (before, after) = (at(0)[0], at(1)[0]);
                let least = before.min(after);
                let added = (after - before).max(0.0);
                [least + added * strand_near(src, x, y); 4]
            }
            Op::Depth => [depth(q, p, src, site); 4],
            Op::DepthRange => {
                let d = at(0)[0];
                let [low, high, below, above] = [p.f[0], p.f[1], p.f[2], p.f[3]];
                let k = if low > 0.0 {
                    ramp(low - below, low, d)
                } else {
                    1.0
                };
                let past = if high < 1.0 {
                    ramp(high, high + above, d)
                } else {
                    0.0
                };
                [k * (1.0 - past); 4]
            }
            Op::Slope => slope(src[0], p.u[0] as i32, p.f[0], h as f32, x, y),
            Op::Relight => {
                let h = h as f32;
                with_alpha(
                    relight(q, p.u[0] as usize, rgb(at(0)), src[1], site, h, w),
                    1.0,
                )
            }
            Op::ObjectKey => {
                let (a, k) = (at(0), at(1)[0]);
                let k = if p.u[0] != 0 { 1.0 - k } else { k };
                with_alpha(rgb(a), if p.u[1] != 0 { a[3] * k } else { k })
            }
            Op::MatteKey => {
                let (a, m) = (at(0), at(1));
                let k = match p.u[0] {
                    0 => dot(LUMA, rgb(m)),
                    c => m[c as usize - 1],
                };
                let k = k.clamp(0.0, 1.0);
                let k = if p.u[1] != 0 { 1.0 - k } else { k };
                with_alpha(rgb(a), if p.u[2] != 0 { a[3] * k } else { k })
            }
            Op::Motion => motion(src, p, x, y),
            Op::FlickerLevel => flicker_level(q, src[0], p, x, y),
            Op::FlickerShift => {
                let (a, b) = (at(0), at(1));
                let shift: Rgb = std::array::from_fn(|c| b[c] - a[c]);
                let mut w = a[3].min(b[3]);
                if p.u[0] != 0 {
                    let guess = at(2);
                    let off: Rgb =
                        std::array::from_fn(|c| shift[c] - guess[c] / guess[3].max(1e-6));
                    w *= (-dot(off, off) * 12.0).exp();
                }
                with_alpha(shift.map(|v| v * w), w)
            }
            Op::FlickerSum => {
                let sum = if p.u[0] != 0 { [0.0; 4] } else { at(0) };
                let (guess, shift) = (at(1), at(2));
                let v = rgb(shift).map(|v| v / shift[3].max(1e-6));
                // Not after a cut, where little agrees, nor in a fast fade.
                let agree = ramp(0.1, 0.4, shift[3] / guess[3].max(1e-6));
                let most = v[0].abs().max(v[1].abs()).max(v[2].abs());
                let k = agree * (1.0 - ramp(0.8, 1.6, most));
                [
                    sum[0] + v[0] * k,
                    sum[1] + v[1] * k,
                    sum[2] + v[2] * k,
                    sum[3] + k,
                ]
            }
            Op::FlickerFix => {
                let (b, sum) = (p.u[0] as usize, soft(1));
                let lin = point::node_decode(q, b, rgb(at(0)));
                // The frame itself counts too, and differs by nothing.
                let o = std::array::from_fn(|c| lin[c] * (sum[c] / (1.0 + sum[3]) * p.f[0]).exp2());
                with_alpha(point::node_encode(q, b, o), 1.0)
            }
            Op::Temporal => temporal(src, p, x, y),
            Op::Warp => {
                let k = p.u[0];
                let m = src[1].clamped((x / k) as i32, (y / k) as i32);
                let at = [site.x + m[0] * k as f32, site.y + m[1] * k as f32];
                src[0].bilinear(at[0], at[1])
            }
            Op::Fastest => fastest(src[0], p, x, y),
            Op::MotionBlur => motion_blur(q, src, p, at(0), [site.x, site.y]),
            Op::FindDirt => {
                let luma = |i: &Image, dx: i32, dy: i32| {
                    dot(LUMA, rgb(i.clamped(x as i32 + dx, y as i32 + dy)))
                };
                let (mut low, mut high) = (f32::MAX, f32::MIN);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        for v in [luma(src[1], dx, dy), luma(src[2], dx, dy)] {
                            (low, high) = (low.min(v), high.max(v));
                        }
                    }
                }
                let v = luma(src[0], 0, 0);
                [ramp(p.f[0], p.f[0] * 1.5, (v - high).max(low - v)); 4]
            }
            Op::FixDirt => {
                let mut k = 0.0f32;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        k = k.max(src[3].clamped(x as i32 + dx, y as i32 + dy)[0]);
                    }
                }
                let (own, a, b) = (at(0), at(1), at(2));
                let o = std::array::from_fn(|c| mix(own[c], (a[c] + b[c]) * 0.5, k));
                with_alpha(o, own[3])
            }
            Op::Eyes => {
                let (a, b) = (at(0), at(1));
                match p.u[0] {
                    0 => {
                        let (at, w) = (site.x * 2.0, w as f32);
                        if at < w {
                            src[0].bilinear(at, site.y)
                        } else {
                            src[1].bilinear(at - w, site.y)
                        }
                    }
                    1 => {
                        let (at, h) = (site.y * 2.0, h as f32);
                        if at < h {
                            src[0].bilinear(site.x, at)
                        } else {
                            src[1].bilinear(site.x, at - h)
                        }
                    }
                    2 => [a[0], b[1], b[2], 1.0],
                    _ => with_alpha(std::array::from_fn(|c| 0.5 + (a[c] - b[c]) * 0.5), 1.0),
                }
            }
            Op::Effect | Op::Edges => unreachable!("they need whole pictures"),
        }
    };
    let mut pixels = vec![[0.0; 4]; w as usize * h as usize];
    pixels
        .par_chunks_mut(w as usize)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                *out = pixel(x as u32, y as u32);
            }
        });
    Image {
        width: w,
        height: h,
        pixels,
    }
}

fn chain(
    q: Params,
    p: &Pass,
    src: [f32; 4],
    key: f32,
    alpha: f32,
    s: Site,
    size: [f32; 2],
) -> [f32; 4] {
    let mut c = rgb(src);
    let mut k = 1.0;
    if p.u[0] != 0 {
        c = point::input_transform(q, p.u[0] as usize - 1, c);
    }
    for i in 0..p.u[3] as usize {
        let block = q.p[p.u[2] as usize + i] as usize;
        let external = if i == 0 && p.u[5] != 0 { key } else { 1.0 };
        let o = point::run_node(q, block, c, s, external);
        (c, k) = (rgb(o), o[3]);
    }
    if p.u[3] == 0 && p.u[0] == 0 {
        k = src[3];
    }
    if p.u[1] == 0 {
        return with_alpha(c, k);
    }
    let [w, h] = size;
    let bars = |i: usize| q.p[p.u[1] as usize - 1 + output::BARS + i];
    if s.x.min(w - s.x) < bars(0) || s.y.min(h - s.y) < bars(1) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let e = |i: usize| q.p[p.u[1] as usize - 1 + output::EDGE + i];
    if e(6) > 0.0 {
        let x = e(0) * s.x + e(1) * s.y + e(2);
        let y = e(3) * s.x + e(4) * s.y + e(5);
        if x < 0.0 || y < 0.0 || x > e(6) || y > e(7) {
            return [0.0, 0.0, 0.0, alpha];
        }
    }
    if p.u[4] == 1 {
        return [k, k, k, 1.0];
    }
    let mut o = point::output_transform(q, p.u[1] as usize - 1, c);
    if p.u[4] == 2 {
        o = mix3([0.5; 3], o, k);
    }
    with_alpha(o, alpha)
}

/// Catmull–Rom when enlarging, area average when reducing.
fn resample(src: &Image, f: &[f32; 8], s: Site) -> [f32; 4] {
    let x = f[0] * s.x + f[1] * s.y + f[2];
    let y = f[3] * s.x + f[4] * s.y + f[5];
    let (w, h) = (src.width as f32, src.height as f32);
    if x < 0.0 || y < 0.0 || x > w || y > h {
        return [0.0; 4];
    }
    if f[6] > 1.0 {
        let n = (f[6].ceil() as i32).min(16);
        let mut sum = [0.0; 4];
        for j in 0..n {
            for i in 0..n {
                let o = |k: i32| ((k as f32 + 0.5) / n as f32 - 0.5) * f[6];
                let p = src.bilinear(x + o(i), y + o(j));
                for c in 0..4 {
                    sum[c] += p[c];
                }
            }
        }
        return sum.map(|v| v / (n * n) as f32);
    }
    sharp(src, x, y)
}

/// The brightness of a pixel as a node sees it.
fn brightness(q: Params, node: u32, v: [f32; 4]) -> f32 {
    dot(LUMA, point::to_node_space(q, node as usize, rgb(v)))
}

fn guide_mean(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let reach = p.u[1] as i32;
    let rate = 1.0 / (2.0 * p.f[0] * p.f[0]);
    let (mut sum, mut total) = ([0.0f32; 4], 0.0);
    for i in -reach..=reach {
        let (dx, dy) = if p.u[0] == 0 { (i, 0) } else { (0, i) };
        let [r, g, b, k] = src.clamped(x as i32 + dx, y as i32 + dy);
        let v = match p.u[2] {
            0 => [r, g, b, k],
            1 => [r * k, g * k, b * k, 0.0],
            2 => [r * r, g * g, b * b, 0.0],
            3 => [r * g, r * b, g * b, 0.0],
            4 => [r, g, b, 1.0].map(|v| v * k.max(0.0)),
            5 => [r, g, b, 1.0].map(|v| v * (-k).max(0.0)),
            6 => [r * r, g * g, b * b, 0.0].map(|v| v * k.abs()),
            _ => [r * g, r * b, g * b, 0.0].map(|v| v * k.abs()),
        };
        let w = (-((i * i) as f32) * rate).exp();
        sum = std::array::from_fn(|c| sum[c] + v[c] * w);
        total += w;
    }
    sum.map(|v| v / total)
}

/// `v` times the inverse of a covariance matrix with rr, gg and bb on its diagonal and
/// rg, rb and gb beside it. The diagonal has `noise` in it.
fn least_squares([rr, gg, bb]: Rgb, [rg, rb, gb]: Rgb, v: Rgb, noise: f32) -> Rgb {
    let (a, b, c) = (gg * bb - gb * gb, rb * gb - rg * bb, rg * gb - rb * gg);
    let (d, e, f) = (rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg);
    let whole = (rr * a + rg * b + rb * c).max(noise * noise * noise);
    [[a, b, c], [b, d, e], [c, e, f]].map(|row| dot(row, v) / whole)
}

/// Least squares, the covariance of the guide, inverted, times its covariance with
/// the matte, gives the direction in which colors turn from outside to inside.
/// It is scaled up by as much as blurring took from the matte's contrast, which
/// restores the edge. Where colors say little about the matte, its average stays.
fn guide_solve([mean, with, squares, mixed]: [[f32; 4]; 4], noise: f32) -> [f32; 4] {
    let m = rgb(mean);
    let v: Rgb = std::array::from_fn(|c| with[c] - m[c] * mean[3]);
    let own: Rgb = std::array::from_fn(|c| (squares[c] - m[c] * m[c]).max(0.0));
    // A share of the variance keeps colors along one line solvable.
    let noise = noise + 0.002 * (own[0] + own[1] + own[2]);
    let mixed = [
        mixed[0] - m[0] * m[1],
        mixed[1] - m[0] * m[2],
        mixed[2] - m[1] * m[2],
    ];
    let share = least_squares(own.map(|v| v + noise), mixed, v, noise);
    let k = mean[3];
    let both = (k * (1.0 - k)).max(1e-4);
    let explained = dot(share, v) / both;
    // Far inside and outside there is nothing to find.
    let trust = ramp(0.02, 0.1, explained) * ramp(0.0, 0.08, both);
    let gain = trust / explained.max(0.02).sqrt();
    let share = share.map(|s| s * gain);
    with_alpha(share, k - dot(share, m))
}

/// Least squares: the covariance of the colors, inverted, times that with the value
/// to follow. See [`Op::FilterSolve`].
fn filter_solve(means: [[f32; 4]; 4], what: u32, noise: f32) -> [f32; 4] {
    let [mean, with, squares, mixed] = means;
    let m = rgb(mean);
    let [rr, gg, bb]: Rgb = std::array::from_fn(|c| squares[c] - m[c] * m[c]);
    let (rg, rb, gb) = (
        mixed[0] - m[0] * m[1],
        mixed[1] - m[0] * m[2],
        mixed[2] - m[1] * m[2],
    );
    let (v, middle) = match what {
        0 => ([rr, rg, rb], m[0]),
        1 => ([rg, gg, gb], m[1]),
        2 => ([rb, gb, bb], m[2]),
        _ => (std::array::from_fn(|c| with[c] - m[c] * mean[3]), mean[3]),
    };
    let own = [rr, gg, bb].map(|v| v.max(0.0) + noise);
    let share = least_squares(own, [rg, rb, gb], v, noise);
    with_alpha(share, middle - dot(share, m))
}

/// Undo a lens: every point is fetched from where the lens put it.
fn repair(q: Params, src: &Image, p: &Pass, [x, y]: [i32; 2]) -> [f32; 4] {
    let cell = p.u[0] as usize + (y as usize / 64) * p.u[1] as usize + x as usize / 64;
    for i in (q.p[cell] as usize..q.p[cell + 1] as usize).step_by(3) {
        let d = [x - q.p[i] as i32, y - q.p[i + 1] as i32];
        let reach = q.p[i + 2] as i32;
        if d[0].abs().max(d[1].abs()) <= reach {
            return bridge(src, [x, y], d, reach);
        }
    }
    src.clamped(x, y)
}

/// What fits at a pixel of a square hole, `d` from its middle: lines across it between
/// its edges, most of all those with the same color at both ends.
fn bridge(src: &Image, [x, y]: [i32; 2], d: [i32; 2], reach: i32) -> [f32; 4] {
    const LINES: [[i32; 2]; 8] = [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
        [2, 1],
        [1, 2],
        [2, -1],
        [1, -2],
    ];
    let (mut sum, mut total) = ([0.0f32; 4], 0.0);
    for line in LINES {
        // Steps until the line leaves the hole.
        let steps = |way: i32| {
            let one = |k: usize| match line[k] * way {
                0 => i32::MAX,
                s => (reach - d[k] * s.signum()) / s.abs() + 1,
            };
            one(0).min(one(1))
        };
        let end = |way: i32, steps: i32| {
            let [x, y] = [x + line[0] * way * steps, y + line[1] * way * steps];
            let inside = x >= 0 && y >= 0 && x < src.width as i32 && y < src.height as i32;
            (src.clamped(x, y), inside)
        };
        let (near, far) = (steps(1), steps(-1));
        let ((a, a_is), (b, b_is)) = (end(1, near), end(-1, far));
        if !a_is && !b_is {
            continue;
        }
        let (a, b) = (if a_is { a } else { b }, if b_is { b } else { a });
        let square = |v: [f32; 4]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let bright = square(a) + square(b);
        let differs = if a_is && b_is {
            square(std::array::from_fn(|c| a[c] - b[c]))
        } else {
            0.01 * bright
        };
        let length = ((line[0] * line[0] + line[1] * line[1]) as f32).sqrt();
        let all = (near + far) as f32;
        let w = 1.0 / ((differs + 1e-4 * bright + 1e-10).powi(2) * all * length);
        let t = near as f32 / all;
        sum = std::array::from_fn(|c| sum[c] + (a[c] + (b[c] - a[c]) * t) * w);
        total += w;
    }
    if total > 0.0 {
        sum.map(|v| v / total)
    } else {
        src.clamped(x, y)
    }
}

fn lens(q: Params, src: &Image, p: &Pass, s: Site) -> [f32; 4] {
    let (w, h) = (src.width as f32, src.height as f32);
    let (dx, dy) = (s.x - w * 0.5, s.y - h * 0.5);
    // Distance from the center, where a corner is at 1.
    let far = 4.0 * (dx * dx + dy * dy) / (w * w + h * h);
    let bent = (1.0 - p.f[0] * far * p.f[1] * p.f[1]) * p.f[1];
    // A color that lies apart does so by its distance in the recorded picture.
    let apart = |by: f32, edge: f32| 1.0 - by - edge * far * bent * bent;
    let fetch = |scale: f32| {
        let k = bent * scale;
        let (x, y) = (w * 0.5 + dx * k, h * 0.5 + dy * k);
        if x < 0.0 || y < 0.0 || x > w || y > h {
            return [0.0; 4];
        }
        sharp(src, x, y)
    };
    let mut o = fetch(1.0);
    if p.f[2] != 0.0 || p.f[5] != 0.0 {
        o[0] = fetch(apart(p.f[2], p.f[5]))[0];
    }
    if p.f[3] != 0.0 || p.f[6] != 0.0 {
        o[2] = fetch(apart(p.f[3], p.f[6]))[2];
    }
    if p.u[0] != 0 && p.f[4] > 0.0 {
        let gain = 1.0 + p.f[4] * far;
        return with_alpha(
            point::scale_source(q, p.u[0] as usize - 1, rgb(o), gain),
            o[3],
        );
    }
    o
}

/// Catmull–Rom interpolation at a position in pixels.
fn rays(src: &Image, start: [f32; 4], p: &Pass, at: [f32; 2]) -> [f32; 4] {
    let [length, ox, oy, dx, dy, fade, ..] = p.f;
    let (mut way, mut far) = ([dx, dy], f32::MAX);
    if p.u[2] == 0 {
        let d = [at[0] - ox, at[1] - oy];
        far = (d[0] * d[0] + d[1] * d[1]).sqrt();
        way = d.map(|v| v / far.max(1e-3));
    }
    // One step is a pixel along the longer axis, so that samples add up evenly.
    let step = 1.0 / way[0].abs().max(way[1].abs()).max(1e-3);
    let flat = way[0].abs() >= way[1].abs();
    let n = p.u[0];
    let last = length / ((n * n) as f32 * step);
    let (count, stride) = match p.u[1] {
        0 => (n, 1),
        1 => (2 * n - 1, n),
        2 => (n, n),
        _ => ((last - 0.5).ceil().max(0.0) as u32, n * n),
    };
    let size = [src.width as i32, src.height as i32];
    let (mut sum, mut total) = ([0.0; 4], 0.0);
    if p.u[1] == 3 {
        total = (n - 1) as f32 / (2 * n) as f32;
        sum = start.map(|v| v * total);
    }
    for i in 0..count {
        let weight = match p.u[1] {
            0 => 1.0,
            1 => 1.0 - ((i + 1) as f32 - n as f32).abs() / n as f32,
            2 => (n - 1 - i) as f32,
            _ => {
                let left = (1.0 - (i + 1) as f32 / last).max(0.0);
                let fades = if fade * last > 1.0 {
                    (left / fade).min(1.0)
                } else {
                    1.0
                };
                fades * (last - 0.5 - i as f32).min(1.0)
            }
        };
        total += weight;
        let s = (i * stride) as f32 * step;
        if s > far {
            continue;
        }
        let [x, y] = [at[0] - way[0] * s - 0.5, at[1] - way[1] * s - 0.5];
        let (a, b, t) = if flat {
            let (x, below) = ((x + 0.5).floor() as i32, y.floor());
            ([x, below as i32], [x, below as i32 + 1], y - below)
        } else {
            let (y, below) = ((y + 0.5).floor() as i32, x.floor());
            ([below as i32, y], [below as i32 + 1, y], x - below)
        };
        for ([x, y], part) in [(a, 1.0 - t), (b, t)] {
            if x >= 0 && y >= 0 && x < size[0] && y < size[1] {
                let v = src.at(x as u32, y as u32);
                for c in 0..4 {
                    sum[c] += v[c] * part * weight;
                }
            }
        }
    }
    sum.map(|v| v / total.max(1e-6))
}

pub(super) fn sharp(src: &Image, x: f32, y: f32) -> [f32; 4] {
    let (fx, fy) = (x - 0.5, y - 0.5);
    let (ix, iy) = (fx.floor(), fy.floor());
    let weights = |t: f32| {
        [
            t * (-0.5 + t * (1.0 - 0.5 * t)),
            1.0 + t * t * (-2.5 + 1.5 * t),
            t * (0.5 + t * (2.0 - 1.5 * t)),
            t * t * (-0.5 + 0.5 * t),
        ]
    };
    let (wx, wy) = (weights(fx - ix), weights(fy - iy));
    let mut sum = [0.0; 4];
    for j in 0..4 {
        for i in 0..4 {
            let p = src.clamped(ix as i32 + i as i32 - 1, iy as i32 + j as i32 - 1);
            for c in 0..4 {
                sum[c] += p[c] * wx[i] * wy[j];
            }
        }
    }
    sum
}

/// Depth at a pixel, taken from the cells around it that look like it.
fn depth(q: Params, p: &Pass, src: [&Image; 4], s: Site) -> f32 {
    let n = DEPTH_SIZE as i32;
    let x = p.f[0] * s.x + p.f[1] * s.y + p.f[2];
    let y = p.f[3] * s.x + p.f[4] * s.y + p.f[5];
    if x < 0.0 || y < 0.0 || x > n as f32 || y > n as f32 {
        return 0.0;
    }
    let (fx, fy) = (x - 0.5, y - 0.5);
    let (cx, cy) = (fx.round() as i32, fy.round() as i32);
    let cells = || (-2..=2).flat_map(|j| (-2..=2).map(move |i| (cx + i, cy + j)));
    let near = |(tx, ty): (i32, i32)| {
        let (dx, dy) = (tx as f32 - fx, ty as f32 - fy);
        (-0.5 * (dx * dx + dy * dy)).exp()
    };
    let (mut total, mut squares, mut mean) = (0.0, 0.0, [0.0f32; 3]);
    for c in cells() {
        let (w, g) = (near(c), rgb(src[1].clamped(c.0, c.1)));
        total += w;
        squares += w * dot(g, g);
        mean = std::array::from_fn(|k| mean[k] + w * g[k]);
    }
    let mean = mean.map(|m| m / total);
    let spread = (squares / total - dot(mean, mean)).max(0.0);
    // Film grain must not decide between two cells.
    let around = (-1..=1).flat_map(|j| (-1..=1).map(move |i| (i, j)));
    let here = around.fold([0.0f32; 3], |sum, (i, j)| {
        let v = src[0].clamped(s.x as i32 + i, s.y as i32 + j);
        std::array::from_fn(|k| sum[k] + v[k] / 9.0)
    });
    let (mut sum, mut weight) = (0.0, 0.0);
    for c in cells() {
        let g = rgb(src[1].clamped(c.0, c.1));
        let d: Rgb = std::array::from_fn(|k| g[k] - here[k]);
        let unlike = 1.0 + dot(d, d) / (0.1 * spread + 1e-5);
        let w = near(c) / (unlike * unlike);
        let cell = c.1.clamp(0, n - 1) * n + c.0.clamp(0, n - 1);
        sum += w * q.p[p.u[0] as usize + cell as usize];
        weight += w;
    }
    sum / weight
}

fn slope(depth: &Image, reach: i32, relief: f32, h: f32, x: u32, y: u32) -> [f32; 4] {
    let near = |dx: i32, dy: i32| depth.clamped(x as i32 + dx, y as i32 + dy)[0];
    let here = near(0, 0);
    let lean = |before: f32, after: f32| {
        // At the edge of a thing, one side still lies on it.
        let (a, b) = (here - before, after - here);
        let step = if a.abs() < b.abs() { a } else { b };
        let s = step * relief * h / reach as f32;
        s / (1.0 + (s / STEEPEST).powi(4))
    };
    [
        lean(near(-reach, 0), near(reach, 0)),
        lean(near(0, -reach), near(0, reach)),
        here * relief,
        1.0,
    ]
}

/// Anything much steeper is taken for a jump from one thing to another.
const STEEPEST: f32 = 1.5;

/// Add a light to a pixel of the timeline's signal.
fn relight(q: Params, b: usize, x: Rgb, slope: &Image, s: Site, h: f32, w: u32) -> Rgb {
    let at = |i: usize| q.p[b + i];
    let three = |i: usize| [at(i), at(i + 1), at(i + 2)];
    let (ambient, reach) = (at(light::AMBIENT), at(light::REACH));
    let shine = at(light::SHINE);
    // The slope may be smaller than the picture.
    let k = [slope.width as f32 / w as f32, slope.height as f32 / h];
    let [right, down, z, _] = slope.bilinear(s.x * k[0], s.y * k[1]);
    let n = unit([-right, -down, 1.0]);
    let from = three(light::FROM);
    let (to, strength) = if reach > 0.0 {
        let here = [s.x / h, s.y / h, z];
        let v: Rgb = std::array::from_fn(|i| from[i] - here[i]);
        let far = dot(v, v) / (reach * reach);
        (unit(v), 1.0 / (1.0 + far))
    } else {
        (unit(from), 1.0)
    };
    let half = unit([to[0], to[1], to[2] + 1.0]);
    let falls = dot(n, to).max(0.0) * strength;
    let gleam = dot(n, half).max(0.0).powi(32) * strength * shine * 0.18;
    let color = three(light::COLOR);
    let tf = q.tf(b + light::TF);
    let lin = decode_rgb(&tf, x);
    let lit = |i: usize| lin[i] * (ambient + color[i] * falls) + color[i] * gleam;
    encode_rgb(&tf, std::array::from_fn(lit))
}

fn unit(v: Rgb) -> Rgb {
    let l = dot(v, v).sqrt().max(1e-6);
    v.map(|c| c / l)
}

/// Where a pixel lies on an outline, in cells.
fn on_outline(p: &Pass, x: f32, y: f32) -> [f32; 2] {
    [
        p.f[0] * x + p.f[1] * y + p.f[2],
        p.f[3] * x + p.f[4] * y + p.f[5],
    ]
}

fn off_source(at: [f32; 2]) -> bool {
    at.iter().any(|v| !(0.0..=MASK_SIZE as f32).contains(v))
}

/// An outline between its cells.
fn outline(q: Params, mask: u32, [x, y]: [f32; 2]) -> f32 {
    let last = MASK_SIZE as i32 - 1;
    let at = |x: i32, y: i32| {
        let cell = y.clamp(0, last) * (last + 1) + x.clamp(0, last);
        q.p[mask as usize + cell as usize]
    };
    let (x, y) = (x - 0.5, y - 0.5);
    let (i, j) = (x.floor(), y.floor());
    let (tx, ty) = (x - i, y - j);
    let (i, j) = (i as i32, j as i32);
    let row = |j| at(i, j) * (1.0 - tx) + at(i + 1, j) * tx;
    row(j) * (1.0 - ty) + row(j + 1) * ty
}

/// The network often leaves out the last cells before the picture's border, where an
/// object goes on beyond it. It does where the color stays the same.
fn reaches_border(q: Params, colors: &Image, p: &Pass, x: u32, y: u32) -> bool {
    const DEEP: f32 = 3.5;
    const SAME: f32 = 0.05;
    let at = on_outline(p, x as f32 + 0.5, y as f32 + 0.5);
    let inner = at.map(|v| v.clamp(DEEP, MASK_SIZE as f32 - DEEP));
    if inner == at || off_source(at) || outline(q, p.u[0], inner) <= 0.5 {
        return false;
    }
    let by = [inner[0] - at[0], inner[1] - at[1]];
    let [a, b, c, d] = [p.f[0], p.f[1], p.f[3], p.f[4]];
    let whole = a * d - b * c;
    let there = [
        x as f32 + (d * by[0] - b * by[1]) / whole,
        y as f32 + (a * by[1] - c * by[0]) / whole,
    ];
    let [i, j] = there.map(|v| (v + 0.5).floor() as i32);
    let (here, inside) = (colors.at(x, y), colors.clamped(i, j));
    (0..3).map(|c| (here[c] - inside[c]).abs()).sum::<f32>() < 3.0 * SAME
}

fn strand_grid([before, after]: [&Image; 2], block: u32, x: u32, y: u32) -> [f32; 4] {
    let (mut sure, mut most) = (0.0f32, 0.0f32);
    for j in y * block..((y + 1) * block).min(after.height) {
        for i in x * block..((x + 1) * block).min(after.width) {
            let k = before.at(i, j)[0];
            sure = sure.max(k);
            most = most.max(after.at(i, j)[0]).max(ramp(0.4, 0.6, k));
        }
    }
    [most.min(ramp(0.4, 0.6, sure)), most, 0.0, 0.0]
}

/// A strand holds as well as its weakest place.
fn strand_reach(grid: &Image, steps: i32, x: u32, y: u32) -> [f32; 4] {
    const WAYS: [[i32; 2]; 8] = [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
        [-1, 0],
        [0, -1],
        [-1, -1],
        [-1, 1],
    ];
    let [mut reached, most, ..] = grid.at(x, y);
    for [i, j] in WAYS {
        let mut way = most;
        for n in 1..=steps {
            if way <= reached {
                break;
            }
            let [there, holds, ..] = grid.clamped(x as i32 + i * n, y as i32 + j * n);
            reached = reached.max(way.min(there));
            way = way.min(holds);
        }
    }
    [reached, most, 0.0, 0.0]
}

/// Whether something that holds on to the object is close to a pixel, from 0 to 1.
fn strand_near(src: [&Image; 4], x: u32, y: u32) -> f32 {
    let (fine, grid) = (src[1], src[2]);
    let u = (x as f32 + 0.5) * grid.width as f32 / fine.width as f32 - 0.5;
    let v = (y as f32 + 0.5) * grid.height as f32 / fine.height as f32 - 0.5;
    let (i, j) = (u.floor(), v.floor());
    let (s, t) = (u - i, v - j);
    let around = |i: i32, j: i32| {
        let all = (-1..=1).flat_map(|b| (-1..=1).map(move |a| (a, b)));
        all.map(|(a, b)| grid.clamped(i + a, j + b)[0])
            .fold(0.0, f32::max)
    };
    let (i, j) = (i as i32, j as i32);
    let row = |j: i32| around(i, j) * (1.0 - s) + around(i + 1, j) * s;
    ramp(0.1, 0.3, row(j) * (1.0 - t) + row(j + 1) * t)
}

fn object(q: Params, colors: &Image, p: &Pass, x: u32, y: u32) -> f32 {
    if reaches_border(q, colors, p, x, y) {
        return 1.0;
    }
    let block = p.u[1];
    let mut sum = 0u32;
    let place = |x: u32, i: u32| x as f32 + (i as f32 + 0.5) / block as f32;
    for j in 0..block {
        for i in 0..block {
            let at = on_outline(p, place(x, i), place(y, j));
            sum += (outline(q, p.u[0], at) > 0.5) as u32;
        }
    }
    sum as f32 / (block * block) as f32
}

/// With less of a key than this, a pixel is around the patch and not in it.
const PATCH_EDGE: f32 = 0.02;

/// The other place that a patch comes from, mirrored at the picture's border.
fn away(src: &Image, p: &Pass, x: i32, y: i32) -> [f32; 4] {
    if p.u[0] != 0 {
        return [0.0; 4];
    }
    let mirrored = |v: i32, size: u32| {
        let last = 2 * size as i32 - 1;
        if v < 0 { -1 - v } else { v.min(last - v) }
    };
    src.clamped(
        mirrored(x + p.f[0] as i32, src.width),
        mirrored(y + p.f[1] as i32, src.height),
    )
}

/// From this share of an averaged outline on, a place is surely on one side.
const SURE: f32 = 0.95;

fn object_side(p: &Pass, within: f32, s: Site) -> f32 {
    if off_source(on_outline(p, s.x, s.y)) {
        0.0
    } else {
        (within > SURE) as u8 as f32 - (within < 1.0 - SURE) as u8 as f32
    }
}

/// Fisher's linear discriminant between the colors on the object and off it. Where they
/// do not differ clearly, the outline stays, and far from it nothing is in question.
fn object_solve(q: Params, p: &Pass, means: [[f32; 4]; 4], s: Site) -> [f32; 4] {
    let [on, off, squares, mixed] = means;
    let within = squares[3];
    let (a, b) = (
        rgb(on).map(|v| v / (on[3] + 1e-5)),
        rgb(off).map(|v| v / (off[3] + 1e-5)),
    );
    let whole = on[3] + off[3] + 1e-5;
    let spread =
        |sum: f32, i: usize, j: usize| (sum - on[3] * a[i] * a[j] - off[3] * b[i] * b[j]) / whole;
    let own = std::array::from_fn(|c| spread(squares[c], c, c).max(0.0) + 1e-4);
    let mixed = [
        spread(mixed[0], 0, 1),
        spread(mixed[1], 0, 2),
        spread(mixed[2], 1, 2),
    ];
    let d: Rgb = std::array::from_fn(|c| a[c] - b[c]);
    let toward = least_squares(own, mixed, d, 1e-4);
    // The squared distance between both sides, in units of their spread.
    let apart = dot(toward, d).max(1e-6);
    let trust = ramp(1.0, 9.0, apart) * (on[3].min(off[3]) * 50.0).min(1.0);
    // Something of the object's color is less likely on it the further away it is.
    let fit = 0.4 * (2.0 * within - 1.0) - dot(toward, b) / apart;
    let fit = (fit - 0.1) / 0.8;
    let sure = [within, 1.0 - within].map(|k| ramp(SURE - 0.06, SURE, k));
    let open = (1.0 - sure[0]) * (1.0 - sure[1]);
    let k = outline(q, p.u[0], on_outline(p, s.x, s.y));
    with_alpha(
        toward.map(|v| v / apart / 0.8 * trust * open),
        mix(k, fit, trust) * open + sure[0],
    )
}

fn along(p: &Pass, x: u32, y: u32, i: i32) -> (i32, i32) {
    // Along rows, columns and both diagonals.
    let (dx, dy) = [(1, 0), (0, 1), (1, 1), (1, -1)][p.u[0].min(3) as usize];
    (x as i32 + i * dx, y as i32 + i * dy)
}

fn morph(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let reach = p.u[1] as i32;
    let v = (-reach..=reach)
        .map(|i| {
            let (sx, sy) = along(p, x, y, i);
            src.clamped(sx, sy)[0] * p.f[0]
        })
        .fold(f32::MIN, f32::max);
    [v * p.f[0]; 4]
}

fn down(src: &Image, factor: u32, [w, h]: [u32; 2], x: u32, y: u32) -> [f32; 4] {
    let mut sum = [0.0; 4];
    let exact = [w * factor, h * factor] == [src.width, src.height];
    let [step_x, step_y] = [src.width as f32 / w as f32, src.height as f32 / h as f32];
    let place = |x: u32, i: u32| x as f32 + (i as f32 + 0.5) / factor as f32;
    for j in 0..factor {
        for i in 0..factor {
            let v = if exact {
                src.clamped((x * factor + i) as i32, (y * factor + j) as i32)
            } else {
                src.bilinear(place(x, i) * step_x, place(y, j) * step_y)
            };
            for c in 0..4 {
                sum[c] += v[c];
            }
        }
    }
    sum.map(|v| v / (factor * factor) as f32)
}

fn blur(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let reach = p.u[1] as i32;
    let rate: Rgb = std::array::from_fn(|c| 1.0 / (2.0 * p.f[c] * p.f[c]).max(1e-6));
    let (mut sum, mut total) = ([0.0f32; 3], [0.0f32; 3]);
    for i in -reach..=reach {
        let (sx, sy) = along(p, x, y, i);
        let v = src.mirrored(sx, sy);
        for c in 0..3 {
            let w = (-(i * i) as f32 * rate[c]).exp();
            sum[c] += v[c] * w;
            total[c] += w;
        }
    }
    [sum[0] / total[0], sum[1] / total[1], sum[2] / total[2], 1.0]
}

fn sweep(src: &Image, p: &Pass, site: Site) -> [f32; 4] {
    let [cx, cy, dx, dy, grow, turn, start, step] = p.f;
    let [w, h] = [src.width as f32, src.height as f32];
    let (x, y) = (site.x - cx, site.y - cy);
    let rate = grow * grow + turn * turn;
    let mut sum = [0.0f32; 4];
    for i in 0..p.u[0] {
        // Where this was before: turned back, and moved back on the way.
        let t = -(start + i as f32 * step);
        let size = (grow * t).exp();
        let (s, c) = (turn * t).sin_cos();
        let (re, im) = (size * c, size * s);
        // The integral of turning and growing until then.
        let (a, b) = if rate > 1e-8 {
            let (re, im) = (re - 1.0, im);
            (
                (re * grow + im * turn) / rate,
                (im * grow - re * turn) / rate,
            )
        } else {
            (t, 0.0)
        };
        let at = [
            cx + x * re - y * im + dx * a - dy * b,
            cy + x * im + y * re + dx * b + dy * a,
        ];
        // Beyond its edges is the mirror image of the picture.
        let mirror = |v: f32, size: f32| {
            let v = v.abs() % (2.0 * size);
            size - (size - v).abs()
        };
        let v = src.bilinear(mirror(at[0], w), mirror(at[1], h));
        sum = std::array::from_fn(|c| sum[c] + v[c]);
    }
    sum.map(|v| v / p.u[0] as f32)
}

/// The cell of a mosaic at a place, as a pixel of the picture of all cells.
fn cell_at(p: &Pass, grid: [u32; 2], at: [f32; 2]) -> [i32; 2] {
    let [width, row, w, h, ..] = p.f;
    let middle = grid.map(|n| (n / 2) as i32);
    let (x, y) = ((at[0] - w / 2.0) / width, (at[1] - h / 2.0) / row);
    if p.u[0] == 0 {
        return [
            (x + 0.5).floor() as i32 + middle[0],
            (y + 0.5).floor() as i32 + middle[1],
        ];
    }
    // The nearest center in the rows above and below.
    let mut best = ([0; 2], f32::MAX);
    for j in [y.floor() as i32, y.floor() as i32 + 1] {
        let aside = 0.5 * (j & 1) as f32;
        let i = (x - aside + 0.5).floor();
        let (dx, dy) = ((x - aside - i) * width, (y - j as f32) * row);
        let far = dx * dx + dy * dy;
        if far < best.1 {
            best = ([i as i32 + middle[0], j + middle[1]], far);
        }
    }
    best.0
}

fn mosaic_cell(src: &Image, p: &Pass, cell: [u32; 2], grid: [u32; 2]) -> [f32; 4] {
    const SAMPLES: i32 = 20;
    let [width, row, w, h, ..] = p.f;
    let [i, j] = [0, 1].map(|k| cell[k] as i32 - (grid[k] / 2) as i32);
    let aside = if p.u[0] == 0 {
        0.0
    } else {
        0.5 * (j & 1) as f32
    };
    let center = [
        w / 2.0 + (i as f32 + aside) * width,
        h / 2.0 + j as f32 * row,
    ];
    // Hexagons reach above and below their rows.
    let tall = if p.u[0] == 0 { row } else { row * 4.0 / 3.0 };
    let (mut sum, mut total) = ([0.0f32; 3], 0.0);
    for (b, a) in (0..SAMPLES).flat_map(|b| (0..SAMPLES).map(move |a| (b, a))) {
        let part = |v: i32| (v as f32 + 0.5) / SAMPLES as f32 - 0.5;
        let at = [center[0] + part(a) * width, center[1] + part(b) * tall];
        let inside = at[0] >= 0.0 && at[0] < w && at[1] >= 0.0 && at[1] < h;
        if !inside || cell_at(p, grid, at) != cell.map(|c| c as i32) {
            continue;
        }
        let x = (at[0] / w * src.width as f32) as i32;
        let y = (at[1] / h * src.height as f32) as i32;
        let v = src.clamped(x, y);
        sum = std::array::from_fn(|c| sum[c] + v[c]);
        total += 1.0;
    }
    with_alpha(sum.map(|v| v / f32::max(total, 1.0)), 1.0)
}

fn fourier(q: Params, src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let [axis, radix, before, length, back, real, turns, _] = p.u;
    let to = if axis == 0 { x } else { y };
    let together = before * radix;
    let first = to / together * before + to % before;
    let way = if back != 0 { 1.0 } else { -1.0 };
    let mut sum = [0.0f32; 4];
    for j in 0..radix {
        let from = first + j * (length / radix);
        let [x, y] = if axis == 0 { [from, y] } else { [x, from] };
        if x >= src.width || y >= src.height {
            continue;
        }
        let mut v = src.pixels[(y * src.width + x) as usize];
        if real != 0 {
            v[3] = 0.0;
        }
        let turn = turns + to * j % together * (length / together) * 2;
        let (c, s) = (q.f(turn as usize), way * q.f(turn as usize + 1));
        for i in [0, 2] {
            sum[i] += v[i] * c - v[i + 1] * s;
            sum[i + 1] += v[i] * s + v[i + 1] * c;
        }
    }
    sum
}

/// The Fourier transform of an iris is a sum over its edges. Its square is the light.
fn star_pattern(q: Params, p: &Pass, at: [u32; 2], size: [u32; 2]) -> [f32; 4] {
    let [edges, count, waves, n, ..] = p.u.map(|v| v as usize);
    let [rate, area, power, radius, ..] = p.f;
    let away = [0, 1].map(|i| {
        let far = if 2 * at[i] >= size[i] { size[i] } else { 0 };
        at[i] as f32 - far as f32
    });
    let distance = (away[0] * away[0] + away[1] * away[1]).sqrt();
    if distance >= radius {
        return [0.0; 4];
    }
    // In the middle all waves meet, which the sum could not tell.
    let k = if distance == 0.0 {
        [1e-2, 0.0]
    } else {
        away.map(|v| v * rate)
    };
    let [start, step] = [q.f(waves), q.f(waves + 4) - q.f(waves)];
    let mut sums = [[0.0f32; 2]; plan::WAVES];
    for e in 0..count {
        let [x, y, dx, dy] = [0, 1, 2, 3].map(|i| q.f(edges + 4 * e + i));
        let along = (k[0] * dx + k[1] * dy).abs();
        let size = 2.0 * (k[0] * dy - k[1] * dx);
        let middle = -(k[0] * x + k[1] * y);
        // For each wavelength the angles are one step further.
        let turned = |a: f32| (a.cos(), a.sin());
        let (mut a, mut b) = (turned(along * start), turned(middle * start));
        let (da, db) = (turned(along * step), turned(middle * step));
        let times = |u: (f32, f32), v: (f32, f32)| (u.0 * v.0 - u.1 * v.1, u.0 * v.1 + u.1 * v.0);
        for (i, sum) in sums[..n].iter_mut().enumerate() {
            // The sine by its angle, which is not exact for small angles.
            let wave = start + step * i as f32;
            let square = (along * wave).powi(2);
            let part = if along < 0.25 {
                wave * (1.0 - square / 6.0 * (1.0 - square / 20.0))
            } else {
                a.1 / along
            };
            sum[0] += size * part * b.0;
            sum[1] += size * part * b.1;
            (a, b) = (times(a, da), times(b, db));
        }
    }
    let all = area * (k[0] * k[0] + k[1] * k[1]);
    let mut light = [0.0f32; 3];
    for (i, [re, im]) in sums[..n].iter().enumerate() {
        let wave = |j| q.f(waves + 4 * i + j);
        let here = (re * re + im * im) / (all * wave(0)).powi(2);
        for (c, light) in light.iter_mut().enumerate() {
            *light += here * wave(c + 1);
        }
    }
    let edge = 1.0 - (distance / radius).powi(2);
    with_alpha(light.map(|l| l.powf(power) * edge * edge), 0.0)
}

fn flicker_level(q: Params, src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let factor = p.u[1];
    let mut sum = [0.0f32; 3];
    for j in 0..factor {
        for i in 0..factor {
            let v = src.clamped((x * factor + i) as i32, (y * factor + j) as i32);
            let lin = point::node_decode(q, p.u[0] as usize, rgb(v));
            sum = std::array::from_fn(|c| sum[c] + lin[c].max(0.0));
        }
    }
    let lin = sum.map(|v| v / (factor * factor) as f32);
    let y = dot(LUMA, lin);
    with_alpha(lin.map(|v| (v + 1e-3).log2()), y / (y + 0.01))
}

/// The average around a place, and how likely it shows haze. That lies evenly over
/// large areas, unlike lamps and lit things, which can be brighter.
fn haze_area(src: &Image, reach: i32, x: i32, y: i32) -> [f32; 4] {
    let (mut sum, mut dark, mut square) = ([0.0f32; 3], 0.0, 0.0);
    for j in -reach..=reach {
        for i in -reach..=reach {
            let v = src.clamped(x + i, y + j);
            let d = v[0].min(v[1]).min(v[2]);
            sum = std::array::from_fn(|c| sum[c] + v[c]);
            dark += d;
            square += d * d;
        }
    }
    let n = ((2 * reach + 1) * (2 * reach + 1)) as f32;
    let dark = dark / n;
    let spread = (square / n - dark * dark).max(0.0).sqrt();
    // Where some contrast is left, not all of the light is haze yet, and all haze
    // would be brighter.
    let more = (1.0 + 1.5 * spread / dark.max(1e-4)).min(2.0);
    with_alpha(sum.map(|v| v / n * more), dark - 2.0 * spread)
}

/// The color of the haziest areas, which count more the hazier they are, so that it
/// does not jump from frame to frame.
fn haze_light(src: &Image) -> [f32; 4] {
    let most = src.pixels.iter().map(|v| v[3]).fold(1e-4, f32::max);
    let (mut sum, mut total) = ([0.0f32; 3], 0.0);
    for v in &src.pixels {
        // A little of all, for when everything is uneven.
        let w = ramp(0.7 * most, most, v[3]) + 1e-6;
        sum = std::array::from_fn(|c| sum[c] + v[c] * w);
        total += w;
    }
    let light = sum.map(|v| (v / total).max(1e-4));
    // Haze has little color of its own. A strong one is more likely that of a wall.
    let peak = light[0].max(light[1]).max(light[2]);
    with_alpha(light.map(|v| mix(v, peak, 0.6)), 1.0)
}

/// How much of the darkest channel haze could be. What is brighter than the haze
/// cannot be far behind it.
fn haze_dark(lin: Rgb, haze: Rgb) -> f32 {
    let of = |c: usize| lin[c] / haze[c];
    let r = of(0).min(of(1)).min(of(2)).max(0.0);
    if r <= 1.0 { r } else { 1.0 / (r * r * r * r) }
}

/// The channel that a screen shines in.
fn main_channel(screen: Rgb) -> usize {
    let [r, g, b] = screen;
    if g >= r.max(b) {
        1
    } else if b >= r {
        2
    } else {
        0
    }
}

/// How much more of a channel there is than of the others.
fn pureness(x: Rgb, channel: usize) -> f32 {
    x[channel] - x[(channel + 1) % 3].max(x[(channel + 2) % 3])
}

/// How much of a color is a subject's. Next to the larger of the other channels, nothing
/// solid counts as screen, but orange strands seem too dense; next to their average those
/// are right.
fn in_front(x: Rgb, screen: Rgb, m: usize) -> f32 {
    let above = |v: Rgb| v[m] - 0.5 * (v[(m + 1) % 3] + v[(m + 2) % 3]);
    let solid = (1.0 - pureness(x, m) / pureness(screen, m)).clamp(0.0, 1.0);
    let thin = (1.0 - above(x) / above(screen)).clamp(0.0, 1.0);
    let k = solid * solid;
    mix(thin, solid, k * k)
}

/// The purest green or blue in a picture, whichever has more of it.
fn screen_color(src: &Image) -> [f32; 4] {
    let mut sums = [[0.0f32; 5]; 2];
    for v in &src.pixels {
        let x = rgb(*v);
        let light = x[0] + x[1] + x[2] + 1e-3;
        for (i, s) in sums.iter_mut().enumerate() {
            let pure = pureness(x, i + 1).max(0.0);
            let w = (pure / light).powi(6);
            for c in 0..3 {
                s[c] += x[c] * w;
            }
            s[3] += w;
            s[4] += pure;
        }
    }
    let s = if sums[1][4] > sums[0][4] {
        sums[1]
    } else {
        sums[0]
    };
    with_alpha([s[0], s[1], s[2]].map(|v| v / s[3].max(1e-20)), 1.0)
}

/// Whether a color is the bare screen, in light or in shadow.
fn screen_weight(x: Rgb, screen: Rgb) -> f32 {
    let m = main_channel(screen);
    let (light, full) = (x[0] + x[1] + x[2], screen[0] + screen[1] + screen[2]);
    if light <= 0.08 * full {
        return 0.0;
    }
    let pure = pureness(x, m) / light / (pureness(screen, m) / full).max(1e-5);
    let near = (2.0 * pure - 1.0).clamp(0.0, 1.0);
    let square = near * near * near;
    square * square * square * square
}

/// The color of a subject that lets `1 - k` of the screen through.
fn without_screen(x: Rgb, screen: Rgb, k: f32, spare: f32) -> Rgb {
    let m = main_channel(screen);
    // Hardly anything is left where it is empty, and that should not become bright.
    let whole = (k / 0.04).min(1.0) / k.max(0.04);
    let mut o: Rgb = std::array::from_fn(|c| (x[c] - (1.0 - k) * screen[c]) * whole);
    let (a, b) = (o[(m + 1) % 3], o[(m + 2) % 3]);
    o[m] = o[m].min(mix((a + b) * 0.5, a.max(b), spare));
    // Values below 0 are colors outside the gamut, and stay.
    std::array::from_fn(|c| o[c].max(x[c].min(0.0)))
}

/// How much dark and bright damage of a film covers a pixel.
fn damaged(p: &Pass, site: Site) -> [f32; 2] {
    use std::f32::consts::TAU;
    const CELL: f32 = 0.1;
    const COLUMN: f32 = 0.15;
    let [dirt, size, scratches, share] = [0, 1, 2, 3].map(|i| p.f[i]);
    let height = site.height;
    let (frame, seed) = (p.u[1], p.u[2].wrapping_mul(7919));
    let hash = |x, y, s: u32| point::hash3(x, y, s ^ seed).map(|v| v + 0.5);
    let mut cover = [0.0f32; 2];
    let mut add = |bright: bool, c: f32| {
        let c = c.clamp(0.0, 1.0);
        cover[bright as usize] = cover[bright as usize].max(c);
    };
    let [x, y] = [site.x / height, site.y / height];
    // As far as the ends of the largest hair.
    let reach = size * 2.4 * 4.2 + 1.0 / height;
    let near = |v: f32, step: f32, reach: f32| {
        let end = |v: f32| (v / step).floor() as i32;
        end(v - reach)..=end(v + reach)
    };
    for j in near(y, CELL, reach) {
        for i in near(x, CELL, reach) {
            // In each cell lies at most one speck.
            let [dx, dy, there] = hash(i, j, frame.wrapping_mul(3) ^ 0xD127);
            let [big, turn, kind] = hash(i, j, frame.wrapping_mul(3).wrapping_add(1) ^ 0xD127);
            if there >= dirt * 0.55 {
                continue;
            }
            let (dx, dy) = (x - (i as f32 + dx) * CELL, y - (j as f32 + dy) * CELL);
            // Few are large.
            let r = size * (0.4 + 2.0 * big * big * big);
            let bright = (kind * 97.0).fract() < share;
            let far = if kind < 0.15 {
                // A hair: a piece of a circle.
                let bow = r * 4.0;
                let (sin, cos) = (turn * TAU).sin_cos();
                let (a, b) = (dx * cos + dy * sin, dy * cos - dx * sin);
                let along = (b.atan2(a).abs() - 0.9).max(0.0) * bow;
                ((a * a + b * b).sqrt() - bow).abs().max(along) - r * 0.12
            } else {
                let angle = dy.atan2(dx);
                let bumps = 0.25 * (2.0 * angle + turn * TAU).sin()
                    + 0.18 * (3.0 * angle + turn * 7.0 * TAU).sin()
                    + 0.1 * (5.0 * angle + turn * 13.0 * TAU).sin();
                (dx * dx + dy * dy).sqrt() - r * (1.0 + bumps)
            };
            add(bright, 0.5 - far * height / (1.0 + 0.15 * r * height));
        }
    }
    for i in near(x, COLUMN, 0.008 + 1.0 / height) {
        // A scratch lasts for a second or so.
        let [long, from, _] = hash(i, 0, 0x5C2A);
        let long = 12 + (long * 40.0) as u32;
        let time = frame.wrapping_add((from * 64.0) as u32);
        let (part, age) = ((time / long) as i32, (time % long) as f32 / long as f32);
        let [place, there, thick] = hash(i, part, 0x5C2B);
        let [kind, strong, sway] = hash(i, part, 0x5C2C);
        if there >= scratches * 0.6 {
            continue;
        }
        let [jump, flicker, _] = hash(i, frame as i32, 0x5C2D);
        let at = (i as f32 + place) * COLUMN
            + 0.012 * (sway - 0.5) * (age * 4.0 + y).sin()
            + 0.0012 * (jump - 0.5);
        let half = 0.0003 + 0.0009 * thick * thick;
        let c = (0.5 - ((x - at).abs() - half) * height).clamp(0.0, 1.0);
        if c <= 0.0 {
            continue;
        }
        // It is not equally deep everywhere.
        let deep = point::clouds([i as f32 * 7.0, y * 9.0, time as f32 * 0.35], 0);
        let c = c * (2.0 * half * height).min(1.0);
        add(
            kind < share,
            c * (0.35 + 0.65 * strong) * (0.6 + 0.4 * flicker) * deep,
        );
    }
    cover
}

/// Size of the disc at a depth, below 0 behind the focus.
fn disc(p: &Pass, depth: f32) -> f32 {
    let d = depth - p.f[1];
    let away = ((d.abs() - p.f[2]).max(0.0) / 0.5).min(1.0);
    p.f[0] * away * d.signum()
}

fn lens_prepare(q: Params, src: &Image, near: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let factor = p.u[1];
    let (mut sum, mut total, mut bright) = ([0.0f32; 4], 0.0, 0.0);
    for j in 0..factor {
        for i in 0..factor {
            let (x, y) = ((x * factor + i) as i32, (y * factor + j) as i32);
            let lin = point::node_decode(q, p.u[0] as usize, rgb(src.clamped(x, y)));
            let size = if p.u[2] != 0 {
                disc(p, near.clamped(x, y)[0])
            } else {
                -p.f[0]
            };
            // What is sharp stays out of the blur around it.
            let w = size.abs() + 0.01;
            let k = w * standing_out(lin, p.f[3]);
            for c in 0..3 {
                sum[c] += lin[c] * k;
            }
            bright += k;
            sum[3] += size * w;
            total += w;
        }
    }
    with_alpha(std::array::from_fn(|c| sum[c] / bright), sum[3] / total)
}

/// How much more than others a light counts where it meets them. Where all are bright it
/// makes no difference.
fn standing_out(light: [f32; 3], highlights: f32) -> f32 {
    let peak = light[0].max(light[1]).max(light[2]);
    1.0 + 8.0 * highlights * ramp(0.5, 1.0, peak)
}

fn lens_blur(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (front, reach) = (p.u[0] != 0, p.u[1] as i32);
    let center = src.at(x, y);
    let sign = if front { 1.0 } else { -1.0 };
    let limit = if !front && center[3] < -1.0 {
        -center[3]
    } else {
        f32::MAX
    };
    let (mut sum, mut total, mut bright) = ([0.0f32; 3], 0.0, 0.0);
    for j in -reach..=reach {
        for i in -reach..=reach {
            let v = src.clamped(x as i32 + i, y as i32 + j);
            // What is behind does not spread over what is less blurred before it.
            let size = (v[3] * sign).min(limit);
            let far = corners(i, j, p);
            let cover = (size - far + 0.5).clamp(0.0, 1.0);
            let size = size.max(0.5);
            let place = (far / size).min(1.0);
            let open = match p.f[5] {
                mirror if mirror > 0.0 => (far - mirror * size + 0.5).clamp(0.0, 1.0),
                _ => 1.0,
            };
            let light = open * (1.0 + p.f[4] * (2.0 * place * place - 1.0));
            let w = cover * light * ramp(0.25, 1.25, size) / (p.f[0] * size * size);
            let k = w * standing_out(rgb(v), p.f[6]);
            sum = std::array::from_fn(|c| sum[c] + v[c] * k);
            (total, bright) = (total + w, bright + k);
        }
    }
    if front {
        // Slightly more than 1 where all is in front, to be sure to cover it.
        let cover = (total * 1.05).min(1.0);
        return with_alpha(sum.map(|v| v / bright.max(1e-6) * cover), cover);
    }
    if total < 1e-6 {
        return center;
    }
    with_alpha(sum.map(|v| v / bright), 1.0)
}

/// Distance from the center of a disc, or of a polygon as its corners count it.
fn corners(x: i32, y: i32, p: &Pass) -> f32 {
    let blades = p.u[2];
    let (x, y) = (x as f32 / p.f[3], y as f32 * p.f[3]);
    let r = (x * x + y * y).sqrt();
    if blades < 3 {
        return r;
    }
    let half = std::f32::consts::PI / blades as f32;
    let turn = (y.atan2(x) - p.f[2] + std::f32::consts::PI) / (2.0 * half);
    let from_middle = (turn - turn.floor() - 0.5) * 2.0 * half;
    r * super::plan::blade(from_middle.cos() / half.cos(), p.f[1])
}

/// B3-spline taps weighted by how alike the pixels are, in luma and chroma.
/// The 5 × 5 places around and at a pixel.
fn around() -> impl Iterator<Item = (i32, i32)> {
    (-2..=2).flat_map(|j| (-2..=2).map(move |i| (i, j)))
}

fn atrous(src: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    const TAPS: [f32; 3] = [0.375, 0.25, 0.0625];
    let split = |v: [f32; 4]| {
        let y = dot(LUMA, rgb(v));
        [y, v[0] - y, v[2] - y]
    };
    let step = p.u[0] as i32;
    let center = src.at(x, y);
    let c = split(center);
    let (nl, nc) = (
        1.0 / (p.f[0] * p.f[0]).max(1e-10),
        1.0 / (p.f[1] * p.f[1]).max(1e-10),
    );
    let (mut sum, mut wl, mut wc) = ([0.0f32; 3], 0.0, 0.0);
    for j in -2i32..=2 {
        for i in -2i32..=2 {
            let k = TAPS[i.unsigned_abs() as usize] * TAPS[j.unsigned_abs() as usize];
            let v = split(src.clamped(x as i32 + i * step, y as i32 + j * step));
            let d = [v[0] - c[0], v[1] - c[1], v[2] - c[2]];
            let luma = (-d[0] * d[0] * nl).exp();
            let chroma = (-(d[1] * d[1] + d[2] * d[2]) * nc).exp();
            let joined = if p.f[2] > 0.0 { luma } else { 1.0 };
            let (a, b) = (k * luma, k * chroma * joined);
            sum[0] += v[0] * a;
            sum[1] += v[1] * b;
            sum[2] += v[2] * b;
            wl += a;
            wc += b;
        }
    }
    let (y, cr, cb) = (sum[0] / wl, sum[1] / wc, sum[2] / wc);
    let g = -(LUMA[0] * cr + LUMA[2] * cb) / LUMA[1];
    [y + cr, y + g, y + cb, center[3]]
}

/// Mean difference in luma between the blocks around two positions.
fn block_cost(a: &Image, b: &Image, x: i32, y: i32, v: [i32; 2]) -> f32 {
    let mut sum = 0.0;
    for j in -2..=2 {
        for i in -2..=2 {
            let p = rgb(a.clamped(x + i, y + j));
            let q = rgb(b.clamped(x + v[0] + i, y + v[1] + j));
            sum += (dot(LUMA, p) - dot(LUMA, q)).abs();
        }
    }
    sum / 25.0
}

/// Vertex of the parabola through three costs, as an offset from the middle.
fn vertex(before: f32, best: f32, after: f32) -> f32 {
    let curve = before - 2.0 * best + after;
    if curve < 1e-9 {
        return 0.0;
    }
    (0.5 * (before - after) / curve).clamp(-0.5, 0.5)
}

/// Pixels searched to each side at the coarsest level.
const NEAR: i32 = 3;
const FAR: i32 = 6;

fn motion(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let (x, y) = (x as i32, y as i32);
    let cost = |v: [i32; 2]| block_cost(src[0], src[1], x, y, v);
    let still = cost([0, 0]);
    let (mut best, mut lowest) = ([0, 0], still);
    let mut reach = NEAR;
    if p.u[0] != 0 {
        reach = 1;
        // The neighbours' motion as well, or blocks at edges get stuck.
        for [i, j] in [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]] {
            let c = src[2].clamped(x / 2 + i, y / 2 + j);
            let v = [c[0], c[1]].map(|v| (v * 2.0 + 0.5).floor() as i32);
            let k = cost(v);
            if k < lowest {
                (best, lowest) = (v, k);
            }
        }
    }
    let base = best;
    for j in -reach..=reach {
        for i in -reach..=reach {
            let v = [base[0] + i, base[1] + j];
            let k = cost(v);
            if k < lowest {
                (best, lowest) = (v, k);
            }
        }
    }
    if p.u[0] == 0 && p.u[1] != 0 {
        // Repeating patterns match in many places. Far ones must be clearly better.
        let near = lowest;
        for j in -FAR..=FAR {
            for i in -FAR..=FAR {
                if i.abs().max(j.abs()) > NEAR {
                    let k = cost([i, j]);
                    if k < lowest && k < near * 0.5 {
                        (best, lowest) = ([i, j], k);
                    }
                }
            }
        }
    }
    // Noise alone makes some other place look slightly better than none.
    if still <= lowest * 1.15 + 1e-5 {
        return [0.0, 0.0, still, 1.0];
    }
    let [a, b] = best;
    [
        a as f32 + vertex(cost([a - 1, b]), lowest, cost([a + 1, b])),
        b as f32 + vertex(cost([a, b - 1]), lowest, cost([a, b + 1])),
        lowest,
        1.0,
    ]
}

fn fastest(field: &Image, p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let reach = p.u[1] as i32;
    let step = if p.u[0] == 0 { [1, 0] } else { [0, 1] };
    let mut best = [0.0; 4];
    let mut most = 0.0;
    for i in -reach..=reach {
        let v = field.clamped(x as i32 + step[0] * i, y as i32 + step[1] * i);
        let k = v[0] * v[0] + v[1] * v[1];
        if k > most {
            (best, most) = (v, k);
        }
    }
    best
}

/// A pixel shows its own content along its own path, and in front of that
/// whatever else passes over it. Nothing tells which of two things is nearer.
fn motion_blur(q: Params, src: [&Image; 4], p: &Pass, own: [f32; 4], at: [f32; 2]) -> [f32; 4] {
    let (b, scale) = (p.u[0] as usize, p.u[1] as f32);
    let path = |field: &Image, at: [f32; 2]| {
        let v = field.bilinear(at[0] / scale, at[1] / scale);
        let v = [v[0], v[1]].map(|v| v * scale * p.f[0]);
        let k = (p.f[1] / v[0].hypot(v[1]).max(1e-6)).min(1.0);
        v.map(|v| v * k)
    };
    let widest = path(src[2], at);
    let far = widest[0].hypot(widest[1]);
    if far < 0.5 {
        return own;
    }
    let mine = path(src[1], at);
    let light = |at: [f32; 2]| point::timeline_decode(q, b, rgb(src[0].bilinear(at[0], at[1])));
    let n = (far.ceil() as i32 * 2).clamp(8, 64);
    let (mut base, mut over, mut covered) = ([0.0; 3], [0.0; 3], 0.0);
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32 * 2.0 - 1.0;
        let c = light([at[0] + mine[0] * t, at[1] + mine[1] * t]);
        base = std::array::from_fn(|i| base[i] + c[i]);
        let there = [at[0] + widest[0] * t, at[1] + widest[1] * t];
        let v = path(src[1], there);
        let arrives = (v[0].hypot(v[1]) - far * t.abs() + 1.0).clamp(0.0, 1.0);
        let differs = ((v[0] - mine[0]).hypot(v[1] - mine[1]) / far * 4.0 - 1.0).clamp(0.0, 1.0);
        let k = arrives * differs;
        if k > 0.0 {
            let c = light(there);
            over = std::array::from_fn(|i| over[i] + c[i] * k);
            covered += k;
        }
    }
    let n = n as f32;
    let sum = std::array::from_fn(|i| (base[i] * (1.0 - covered / n) + over[i]) / n);
    with_alpha(point::timeline_encode(q, b, sum), own[3])
}

fn temporal(src: [&Image; 4], p: &Pass, x: u32, y: u32) -> [f32; 4] {
    let split = |v: [f32; 4]| {
        let y = dot(LUMA, rgb(v));
        [y, v[0] - y, v[2] - y]
    };
    let [sum, own, other, field] = src;
    let mut v = [0.0; 2];
    if p.u[0] != 0 {
        let m = field.clamped((x / p.u[1]) as i32, (y / p.u[1]) as i32);
        v = [m[0] * p.u[1] as f32, m[1] * p.u[1] as f32];
    }
    let there = |i: i32, j: i32| {
        let (sx, sy) = (x as f32 + 0.5 + v[0], y as f32 + 0.5 + v[1]);
        split(other.bilinear(sx + i as f32, sy + j as f32))
    };
    let (mut luma, mut chroma) = (0.0, 0.0);
    for j in -1..=1 {
        for i in -1..=1 {
            let (a, b) = (split(own.clamped(x as i32 + i, y as i32 + j)), there(i, j));
            luma += (a[0] - b[0]) * (a[0] - b[0]);
            chroma += (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
        }
    }
    let alike = |d: f32, t: f32| (-d / 9.0 / (t * t).max(1e-10)).exp();
    let (wl, wc) = (alike(luma, p.f[0]), alike(chroma, p.f[1]));
    let center = own.at(x, y);
    let (a, b) = (split(center), there(0, 0));
    let l = mix(a[0], b[0], wl);
    let (cr, cb) = (mix(a[1], b[1], wc), mix(a[2], b[2], wc));
    let g = -(LUMA[0] * cr + LUMA[2] * cb) / LUMA[1];
    let s = sum.at(x, y);
    let k = p.f[2];
    [
        (s[0] + l + cr) * k,
        (s[1] + l + g) * k,
        (s[2] + l + cb) * k,
        center[3],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strands_count_as_far_as_they_hold_on_to_the_object() {
        // A disc, a bent strand that starts at it, one with a faint place in the middle,
        // and a line that touches nothing.
        let disc = |x: u32, y: u32| (x as f32 - 60.0).hypot(y as f32 - 60.0) < 30.0;
        let image = |f: &dyn Fn(u32, u32) -> f32| Image::from_fn(320, 160, |x, y| [f(x, y); 4]);
        let before = image(&|x, y| disc(x, y) as u8 as f32);
        let after = image(&|x, y| match (x, y) {
            _ if disc(x, y) => 1.0,
            (85..=200, 60) | (200, 60..=140) => 0.7,
            (150..=165, 40) => 0.05,
            (80..=250, 40) => 0.7,
            (20..=300, 150) => 0.9,
            _ => 0.0,
        });
        let block = 4;
        let small = |f: &dyn Fn(u32, u32) -> [f32; 4]| Image::from_fn(80, 40, f);
        let mut grid = small(&|x, y| strand_grid([&before, &after], block, x, y));
        for _ in 0..8 {
            grid = small(&|x, y| strand_reach(&grid, 16, x, y));
        }
        let near = |x, y| strand_near([&before, &after, &grid, &grid], x, y);
        assert_eq!(near(60, 60), 1.0);
        // Around its corner to the end.
        for (x, y) in [(95, 60), (198, 60), (200, 100), (200, 139)] {
            assert_eq!(near(x, y), 1.0, "{x} {y}");
        }
        // Up to the faint place, and hardly beyond it.
        assert_eq!(near(130, 40), 1.0);
        assert!(near(240, 40) < 0.1, "{}", near(240, 40));
        for x in [30, 100, 290] {
            assert_eq!(near(x, 150), 0.0, "{x}");
        }
    }
}
