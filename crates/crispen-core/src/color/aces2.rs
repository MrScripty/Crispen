//! The ACES 2.0 output transform.
//!
//! Follows the Academy's reference (`Lib.Academy.OutputTransform.ctl`,
//! Apache-2.0, Copyright Contributors to the ACES Project). The reference looks
//! its per-hue values up in tables with uneven steps; here they are resampled
//! to even ones, so that a renderer needs no search. The per-pixel half is
//! mirrored by `aces2` in `crispen-gpu/shaders/point.wgsl`.

use std::sync::{Arc, Mutex};

use super::gamut::{Gamut, rgb_to_xyz};
use super::render::ToneScale;
use crate::math::{Mat3, Rgb, apply, diag, inverse, mul, mul_vec, to_f32};

/// Offsets in the packed block that [`display_block`] returns.
pub mod slot {
    pub const FORWARD_LIMIT: usize = 0;
    pub const F_L: usize = 1;
    pub const A_WHITE: usize = 2;
    pub const J_MAX: usize = 3;
    pub const A_MAX: usize = 4;
    pub const EXPAND: usize = 5;
    pub const EXPAND_FLOOR: usize = 6;
    pub const COMPRESS: usize = 7;
    pub const CHROMA_SCALE: usize = 8;
    pub const J_MID: usize = 9;
    pub const FOCUS: usize = 10;
    pub const LOWER_GAMMA: usize = 11;
    pub const PEAK: usize = 12;
    pub const TONE: usize = 13;
    pub const TO_CONE: usize = 17;
    pub const FROM_CONE: usize = 26;
    /// `HUES + 1` times: reach, cusp lightness, cusp colorfulness, and the
    /// exponent of the hull above the cusp.
    pub const TABLE: usize = 35;
}
/// Even steps around the hue circle in the packed table.
pub const HUES: usize = 3600;

/// Exponent from achromatic response to lightness: 0.59·(1.48 + √0.2).
const CZ: f64 = 1.137_056_021_344_975;
const CONE_OFFSET: f64 = 27.13;
const AB_SCALE: f64 = 400.0 * 43.0 * 0.9;
const SMOOTH_CUSPS: f64 = 0.12;
/// Entries of the reference's tables, before the wrapping ones.
const STEPS: usize = 360;

fn squash(v: f64) -> f64 {
    let f = v.abs().powf(0.42);
    (f / (CONE_OFFSET + f)).copysign(v)
}

fn unsquash(v: f64) -> f64 {
    let r = v.abs().min(0.99);
    (CONE_OFFSET * r / (1.0 - r)).powf(1.0 / 0.42).copysign(v)
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Luminance level adaptation, for an adapting field of 100 cd/m².
fn f_l() -> f64 {
    let k4 = (1.0f64 / 501.0).powi(4);
    0.2 * k4 * 500.0 + 0.1 * (1.0 - k4).powi(2) * 500f64.cbrt()
}

/// Linear RGB, 1 at 100 cd/m², to adapted cone response.
fn to_cone(primaries: [[f64; 2]; 4]) -> Mat3 {
    let cam = [
        [0.8336, 0.1735],
        [2.3854, -1.4659],
        [0.087, -0.125],
        [0.333, 0.333],
    ];
    let m = mul(&inverse(&rgb_to_xyz(cam)), &rgb_to_xyz(primaries));
    let white = mul_vec(&m, [1.0; 3]);
    mul(&diag(white.map(|w| f_l() / w)), &m)
}

/// Lightness, colorfulness and hue in degrees.
type Jmh = [f64; 3];

/// Relates the RGB of one gamut to the appearance model.
struct Model {
    to_cone: Mat3,
    from_cone: Mat3,
    a_white: f64,
}

impl Model {
    fn new(gamut: Gamut) -> Self {
        let to_cone = to_cone(gamut.primaries());
        Self {
            from_cone: inverse(&to_cone),
            to_cone,
            a_white: squash(f_l()),
        }
    }

    fn jmh(&self, rgb: [f64; 3]) -> Jmh {
        let [r, g, b] = mul_vec(&self.to_cone, rgb).map(squash);
        let a = (2.0 * r + g + 0.05 * b) / (3.05 * self.a_white);
        if a <= 0.0 {
            return [0.0; 3];
        }
        let (x, y) = (r - (12.0 * g - b) / 11.0, (r + g - 2.0 * b) / 9.0);
        let hue = y.atan2(x).to_degrees().rem_euclid(360.0);
        [100.0 * a.powf(CZ), x.hypot(y) * AB_SCALE, hue]
    }

    fn rgb(&self, [j, m, h]: Jmh) -> [f64; 3] {
        let a = 3.05 * self.a_white * (j / 100.0).powf(1.0 / CZ);
        let (sin, cos) = h.to_radians().sin_cos();
        let (x, y) = (m * cos / AB_SCALE, m * sin / AB_SCALE);
        let cones = [
            460.0 * a + 451.0 * x + 288.0 * y,
            460.0 * a - 891.0 * x - 261.0 * y,
            460.0 * a - 220.0 * x - 6300.0 * y,
        ];
        mul_vec(&self.from_cone, cones.map(|v| unsquash(v / 1403.0)))
    }

    /// Lightness of a neutral of this luminance in cd/m².
    fn lightness(&self, nits: f64) -> f64 {
        100.0 * (squash(nits * f_l() / 100.0) / self.a_white).powf(CZ)
    }
}

/// How colors are moved toward a point on the neutral axis.
struct Focus {
    j: f64,
    j_max: f64,
    gain: f64,
}

impl Focus {
    fn new(cusp_j: f64, j: f64, j_mid: f64, j_max: f64, distance: f64) -> Self {
        let mut gain = j_max * distance;
        let threshold = lerp(cusp_j, j_max, 0.3);
        if j > threshold {
            let g = ((j_max - threshold) / (j_max - j).max(1e-4)).log10();
            gain *= g * g + 1.0;
        }
        Self {
            j: lerp(cusp_j, j_mid, (1.3 - cusp_j / j_max).min(1.0)),
            j_max,
            gain,
        }
    }

    /// Where the line of movement through a color meets the neutral axis.
    fn axis(&self, j: f64, m: f64) -> f64 {
        let m = m / self.gain;
        let a = m / self.j;
        if j < self.j {
            let b = 1.0 - m;
            2.0 * j / (b + (b * b + 4.0 * a * j).sqrt())
        } else {
            let b = -(1.0 + m + self.j_max * a);
            let c = self.j_max * m + j;
            -2.0 * c / (b - (b * b - 4.0 * a * c).sqrt())
        }
    }

    fn slope(&self, axis: f64) -> f64 {
        let room = if axis < self.j {
            axis
        } else {
            self.j_max - axis
        };
        room * (axis - self.j) / (self.j * self.gain)
    }
}

/// Approximate colorfulness at which a line crosses a hull.
fn crossing(axis: f64, slope: f64, gamma: f64, [j, m]: [f64; 2], reference: f64) -> f64 {
    reference * (axis / reference).powf(gamma) * m / (j - slope * m)
}

fn boundary(cusp: [f64; 2], f: &Focus, gammas: [f64; 2], axis: f64, slope: f64) -> f64 {
    let at_cusp = f.axis(cusp[0], cusp[1]);
    let lower = crossing(axis, slope, gammas[0], cusp, at_cusp);
    let flipped = [f.j_max - cusp[0], cusp[1]];
    let upper = crossing(
        f.j_max - axis,
        -slope,
        gammas[1],
        flipped,
        f.j_max - at_cusp,
    );
    let s = SMOOTH_CUSPS * cusp[1];
    let h = (s - (lower - upper).abs()).max(0.0) / s;
    lower.min(upper) - h * h * h * s / 6.0
}

/// Red, yellow, green, cyan, blue and magenta, in order of hue.
fn corners() -> [[f64; 3]; 6] {
    let on = |i: usize, by: usize| ((i + by) % 6 < 3) as u8 as f64;
    std::array::from_fn(|i| [on(i, 1), on(i, 5), on(i, 3)])
}

/// Start at the lowest hue, and repeat the last and first corner around that.
fn cycle(points: Vec<([f64; 3], Jmh)>) -> Vec<([f64; 3], Jmh)> {
    let first = (0..6)
        .min_by(|a, b| points[*a].1[2].total_cmp(&points[*b].1[2]))
        .expect("six corners");
    (0..8)
        .map(|i| {
            let (rgb, mut p) = points[(first + i + 5) % 6];
            p[2] += match i {
                0 => -360.0,
                7 => 360.0,
                _ => 0.0,
            };
            (rgb, p)
        })
        .collect()
}

/// Bisect to the point where `beyond` turns true.
fn bisect(mut low: f64, mut high: f64, within: f64, beyond: impl Fn(f64) -> bool) -> [f64; 2] {
    while high - low > within {
        let mid = 0.5 * (low + high);
        if beyond(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    [low, high]
}

/// Sampled hues: as even as possible while hitting every corner exactly.
fn hue_steps(corners: &[f64]) -> Vec<f64> {
    let mut counts: Vec<usize> = Vec::new();
    let mut least = (corners[0] != 0.0) as usize;
    for (i, hue) in corners.iter().enumerate() {
        let mut at = (hue.round() as usize).clamp(least, STEPS - 1);
        if i > 0 && at == least {
            if i > 1 && counts[i - 2] + 1 != counts[i - 1] {
                counts[i - 1] -= 1;
            } else {
                at += 1;
            }
        }
        counts.push(at.min(STEPS - 1));
        least = at;
    }
    let mut hues = vec![0.0];
    let ends = corners.iter().copied().zip(counts).chain([(360.0, STEPS)]);
    let (mut from, mut done) = (0.0, 0);
    for (to, count) in ends {
        let n = count - done;
        hues.extend((0..n).map(|k| from + (to - from) * k as f64 / n as f64));
        (from, done) = (to, count);
    }
    hues[0] = hues[STEPS] - 360.0;
    hues.push(hues[1] + 360.0);
    hues
}

fn build(peak: f64, limit: Gamut) -> Vec<f32> {
    let (reach, display) = (Model::new(Gamut::AcesAp1), Model::new(limit));
    let ts = ToneScale::new(peak);
    let forward_limit = 8.0 * ToneScale::roof(peak);
    let log_peak = (peak / 100.0).log10();
    let (j_max, a_white) = (reach.lightness(peak), reach.a_white);
    let j_mid = reach.lightness(100.0 * ToneScale::grey(peak));
    let focus = 1.35 + 1.35 * 1.75 * log_peak;
    let lower_gamma = 1.0 / (1.14 + 0.07 * log_peak);

    // The most colorful light that the working gamut holds at full lightness.
    let mut reach_m: Vec<f64> = (0..STEPS)
        .map(|h| {
            let outside = |m: f64| reach.rgb([j_max, m, h as f64]).iter().any(|v| *v < 0.0);
            let mut high = 50.0;
            while high < 1300.0 && !outside(high) {
                high += 50.0;
            }
            bisect(high - 50.0, high, 1e-2, outside)[1]
        })
        .collect();
    reach_m.push(reach_m[0]);

    let reach_corners = corners().map(|c| {
        let j = |s: f64| reach.jmh(c.map(|v| v * s));
        let s = bisect(0.0, forward_limit, 1e-3, |s| j(s)[0] >= j_max)[1];
        (c, j(s))
    });
    let top = peak / 100.0;
    let display_corners = corners().map(|c| {
        let c = c.map(|v| v * top);
        (c, display.jmh(c))
    });
    let edges = cycle(display_corners.to_vec());
    let mut hues: Vec<f64> = reach_corners.iter().map(|c| c.1[2]).collect();
    hues.extend(display_corners.iter().map(|c| c.1[2]));
    hues.sort_by(f64::total_cmp);
    hues.dedup();
    let hues = hue_steps(&hues);

    // The display's most colorful light of each hue, which lies on an edge of
    // its cube, and how the hull bends from there up to white.
    let mut cusps: Vec<[f64; 3]> = hues[1..=STEPS]
        .iter()
        .map(|&hue| {
            let hi = (1..7).find(|i| edges[*i].1[2] > hue).unwrap_or(7);
            let ((from, a), (to, b)) = (edges[hi - 1], edges[hi]);
            let at = |t: f64| {
                let rgb: [f64; 3] = std::array::from_fn(|c| lerp(from[c], to[c], t));
                display.jmh(rgb)
            };
            let [low, high] = bisect(0.0, 1.0, 1e-7, |t| {
                let h = at(t)[2];
                h < a[2] || (h < b[2] && h > hue)
            });
            let [j, m, _] = at(0.5 * (low + high));
            let cusp = [j, m * (1.0 + 0.27 * SMOOTH_CUSPS)];
            let tests = [0.01, 0.1, 0.5, 0.8, 0.99].map(|t| {
                let j = lerp(cusp[0], j_max, t);
                let f = Focus::new(cusp[0], j, j_mid, j_max, focus);
                let axis = f.axis(j, cusp[1]);
                let slope = f.slope(axis);
                (f, axis, slope)
            });
            let holds = |gamma: f64| {
                tests.iter().all(|(f, axis, slope)| {
                    let m = boundary(cusp, f, [lower_gamma, 1.0 / gamma], *axis, *slope);
                    let rgb = display.rgb([axis + slope * m, m, hue]);
                    rgb.iter().any(|v| *v > top)
                })
            };
            let mut high = 0.4;
            while high < 5.0 && !holds(high) {
                high += 0.4;
            }
            let gamma = bisect(high - 0.4, high, 1e-5, holds)[1];
            [cusp[0], cusp[1], 1.0 / gamma]
        })
        .collect();
    cusps.insert(0, cusps[STEPS - 1]);
    cusps.push(cusps[1]);

    let mut block = vec![
        forward_limit as f32,
        f_l() as f32 / 100.0,
        a_white as f32,
        j_max as f32,
        (j_max / 100.0).powf(1.0 / CZ) as f32,
        (1.3 - 1.3 * 0.69 * log_peak).max(0.2) as f32,
        (0.5 / peak) as f32,
        (2.4 + 2.4 * 3.3 * log_peak) as f32,
        ((0.03379 * peak).powf(0.30596) - 0.45135) as f32,
        j_mid as f32,
        focus as f32,
        lower_gamma as f32,
        top as f32,
        ts.m2,
        ts.s2,
        ts.g,
        ts.toe,
    ];
    block.extend(to_f32(&reach.to_cone));
    block.extend(to_f32(&display.from_cone));
    for k in 0..=HUES {
        let hue = k as f64 * 360.0 / HUES as f64;
        let i = (hue as usize).min(STEPS - 1);
        block.push(lerp(reach_m[i], reach_m[i + 1], hue - i as f64) as f32);
        let hi = hues.partition_point(|h| *h < hue).clamp(1, STEPS + 1);
        let (a, b) = (cusps[hi - 1], cusps[hi]);
        let t = (hue - hues[hi - 1]) / (hues[hi] - hues[hi - 1]);
        block.extend((0..3).map(|c| lerp(a[c], b[c], t) as f32));
    }
    block
}

/// Packed parameters for a display of this peak in cd/m² that shows this gamut.
pub fn display_block(peak: f32, limit: Gamut) -> Arc<[f32]> {
    type Kept = Vec<((u32, Gamut), Arc<[f32]>)>;
    static KEPT: Mutex<Kept> = Mutex::new(Vec::new());
    let key = (peak.to_bits(), limit);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, block)) = kept.iter().find(|(k, _)| *k == key) {
        return block.clone();
    }
    let block: Arc<[f32]> = build(peak as f64, limit).into();
    kept.truncate(7);
    kept.insert(0, (key, block.clone()));
    block
}

fn toe(x: f32, limit: f32, k1: f32, k2: f32) -> f32 {
    if x > limit {
        return x;
    }
    let k2 = k2.max(0.001);
    let k1 = k1.hypot(k2);
    let k3 = (limit + k1) / (limit + k2);
    let b = k3 * x - k1;
    0.5 * (b + (b * b + 4.0 * k2 * k3 * x).sqrt())
}

/// Linear AP1 to the light of the display, limited to its gamut and in units
/// of 100 cd/m². `p` starts with a block from [`display_block`].
pub fn render(p: &[f32], rgb: Rgb) -> Rgb {
    let squash = |v: f32| squash(v as f64) as f32;
    let f = |i: usize| p[i] as f64;
    let cz = CZ as f32;
    let (a_white, j_max) = (p[slot::A_WHITE], p[slot::J_MAX]);
    let x = rgb.map(|v| v.clamp(0.0, p[slot::FORWARD_LIMIT]));
    let [r, g, b] = apply(&p[slot::TO_CONE..], x).map(squash);
    let a = (2.0 * r + g + 0.05 * b) / (3.05 * a_white);
    if a <= 0.0 {
        return [0.0; 3];
    }
    let (x, y) = (r - (12.0 * g - b) / 11.0, (r + g - 2.0 * b) / 9.0);
    let m0 = x.hypot(y);
    let (cos, sin) = if m0 > 0.0 {
        (x / m0, y / m0)
    } else {
        (1.0, 0.0)
    };
    let turn = (y.atan2(x) / std::f32::consts::TAU).rem_euclid(1.0) * HUES as f32;
    let i = (turn as usize).min(HUES - 1);
    let row = &p[slot::TABLE + i * 4..];
    let at = |c: usize| row[c] + (row[c + 4] - row[c]) * (turn - i as f32);
    let (reach, cusp, upper) = (at(0), [at(1) as f64, at(2) as f64], at(3) as f64);

    // Tone scale, on the luminance of the neutral that is as light.
    let ts = ToneScale {
        m2: p[slot::TONE],
        s2: p[slot::TONE + 1],
        g: p[slot::TONE + 2],
        toe: p[slot::TONE + 3],
    };
    let light = unsquash((a * a_white) as f64) as f32 / (p[slot::F_L] * 100.0);
    let toned = squash(ts.eval(light) * 100.0 * p[slot::F_L]) / a_white;
    let j = 100.0 * toned.powf(cz);
    if j <= 0.0 {
        return [0.0; 3];
    }

    // Colorfulness follows lightness; weak colors gain and bright ones fade.
    let n = j / j_max;
    let rest = (1.0 - n).max(0.0);
    let (cos2, sin2) = (cos * cos - sin * sin, 2.0 * sin * cos);
    let (cos3, sin3) = (cos * (4.0 * cos * cos - 3.0), sin * (3.0 - 4.0 * sin * sin));
    let norm = p[slot::CHROMA_SCALE]
        * (11.34072 * cos + 16.46899 * cos2 + 7.88380 * cos3 + 14.66441 * sin - 6.37224 * sin2
            + 9.19364 * sin3
            + 77.12896);
    let limit = toned / p[slot::A_MAX] * reach / norm;
    let mut m = m0 * AB_SCALE as f32 * (toned / a) / norm;
    let floor = (n * n + p[slot::EXPAND_FLOOR]).sqrt();
    m = limit - toe(limit - m, limit - 0.001, rest * p[slot::EXPAND], floor);
    m = toe(m, limit, n * p[slot::COMPRESS], rest) * norm;

    // Into the display's gamut, toward a focus on the neutral axis.
    let (mut j, mut m) = (j as f64, m as f64);
    if m <= 0.0 || j > j_max as f64 {
        m = 0.0;
    } else {
        let to = Focus::new(cusp[0], j, f(slot::J_MID), f(slot::J_MAX), f(slot::FOCUS));
        let axis = to.axis(j, m);
        let slope = to.slope(axis);
        let edge = boundary(cusp, &to, [f(slot::LOWER_GAMMA), upper], axis, slope);
        if edge <= 0.0 {
            m = 0.0;
        } else {
            let far = [to.j_max, reach as f64];
            let reach = crossing(axis, slope, 1.0 / CZ, far, to.j_max);
            let share = (edge / reach).max(0.75);
            let start = share * edge;
            if m > start && share < 1.0 {
                let (edge, reach) = (edge - start, reach - start);
                let scale = reach / (reach / edge - 1.0);
                let d = (m - start) / scale;
                m = start + scale * d / (1.0 + d);
            }
            j = axis + m * slope;
        }
    }
    let a = 3.05 * a_white as f64 * (j / 100.0).max(0.0).powf(1.0 / CZ);
    let m = m / AB_SCALE;
    let (x, y) = (m * cos as f64, m * sin as f64);
    let cones = [
        460.0 * a + 451.0 * x + 288.0 * y,
        460.0 * a - 891.0 * x - 261.0 * y,
        460.0 * a - 220.0 * x - 6300.0 * y,
    ];
    apply(
        &p[slot::FROM_CONE..],
        cones.map(|v| unsquash(v / 1403.0) as f32),
    )
    .map(|v| v.clamp(0.0, p[slot::PEAK]))
}
