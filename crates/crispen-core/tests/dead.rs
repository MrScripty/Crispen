//! Dead pixels in pictures of which the truth is known.

use crispen_core::dead::{self, DeadPixel, Found};
use crispen_core::engine::cpu;
use crispen_core::engine::plan::plan;
use crispen_core::{
    ColorSpace, Image, Lens, LutLibrary, NoMasks, NodeGraph, OutputTransform, RenderRequest,
    Sizing, View,
};

const SIZE: [u32; 2] = [480, 270];
/// Where a pixel is broken, how far around it, and what it does to the light.
const BROKEN: [([u32; 2], u32, [f32; 3]); 6] = [
    ([100, 60], 0, [0.9, 0.9, 0.9]),
    ([240, 135], 1, [0.5, -0.1, -0.1]),
    ([1, 200], 1, [0.4, 0.4, 0.4]),
    ([400, 30], 2, [-0.5, -0.5, -0.5]),
    ([330, 220], 1, [-0.1, 0.5, 0.0]),
    ([479, 269], 1, [0.5, 0.5, 0.6]),
];

/// Values that look random but are the same every time.
fn noise(x: u32, y: u32, seed: u32) -> f32 {
    let mut h =
        x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1 << 24) as f32 - 0.5
}

/// A wall with lines, leaves and small lights, `pan` pixels further on.
fn scene(x: f32, y: f32) -> [f32; 3] {
    let wave = (x * 0.11).sin() * (y * 0.07 + x * 0.02).cos() * 0.12;
    let line = if (x * 0.5 + y).rem_euclid(37.0) < 2.0 {
        0.25
    } else {
        0.0
    };
    let (a, b) = ((x / 23.0).floor(), (y / 23.0).floor());
    let (i, j) = (x.rem_euclid(23.0) - 11.0, y.rem_euclid(23.0) - 11.0);
    let lit = noise(a as i32 as u32, b as i32 as u32, 9) > 0.3 && i * i + j * j < 3.0;
    let v = 0.4 + wave - line + if lit { 0.5 } else { 0.0 };
    [v, v * 0.9, v * 0.8 + 0.05]
}

fn clean(frame: u32, step: f32) -> Image {
    Image::from_fn(SIZE[0], SIZE[1], |x, y| {
        let v = scene(
            x as f32 + frame as f32 * step,
            y as f32 + frame as f32 * step * 0.4,
        );
        let grain = noise(x, y, frame + 100) * 0.03;
        [v[0] + grain, v[1] + grain, v[2] + grain, 1.0]
    })
}

fn broken(frame: u32, step: f32) -> Image {
    let mut i = clean(frame, step);
    for (at, reach, by) in BROKEN {
        for y in at[1].saturating_sub(reach)..=(at[1] + reach).min(SIZE[1] - 1) {
            for x in at[0].saturating_sub(reach)..=(at[0] + reach).min(SIZE[0] - 1) {
                let p = &mut i.pixels[(y * SIZE[0] + x) as usize];
                // Weaker to the sides, as cameras leave it.
                let far = x.abs_diff(at[0]).max(y.abs_diff(at[1]));
                let k = 1.0 / (1 + far) as f32;
                for c in 0..3 {
                    p[c] = (p[c] + by[c] * k).clamp(0.0, 1.2);
                }
            }
        }
    }
    i
}

fn find(frame: impl Fn(u32) -> Image) -> Found {
    let all: Vec<Image> = (0..16).map(frame).collect();
    let mut search = dead::Search::new(all.len());
    while let Some(i) = search.next() {
        search.add(&all[i]);
    }
    search.found()
}

#[test]
fn dead_pixels_are_found_and_nothing_else() {
    let found = find(|i| broken(i, 7.3));
    assert!(found.moves);
    assert_eq!(found.pixels.len(), BROKEN.len(), "{:?}", found.pixels);
    for (at, reach, _) in BROKEN {
        let near = |p: &&DeadPixel| {
            p.at[0].abs_diff(at[0]).max(p.at[1].abs_diff(at[1])) <= 1 && p.reach >= reach
        };
        let p = found.pixels.iter().find(near);
        assert!(
            p.is_some_and(|p| p.reach <= reach + 2),
            "{at:?}: {:?}",
            found.pixels
        );
    }
    assert_eq!(find(|i| clean(i, 7.3)).pixels, []);
}

#[test]
fn writing_over_the_picture_is_no_dead_pixel() {
    // Letters of three strokes with dots beside them.
    let found = find(|i| {
        let mut p = broken(i, 7.3);
        for letter in 0..12 {
            for (x, y) in (0..12)
                .map(|k| (2, k))
                .chain((0..8).map(|k| (k, 11)))
                .chain([(7, 2), (7, 3)])
            {
                let at = (240 + y) * SIZE[0] + 30 + letter * 11 + x;
                p.pixels[at as usize] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        p
    });
    assert_eq!(found.pixels.len(), BROKEN.len(), "{:?}", found.pixels);
}

#[test]
fn a_clear_sky_looks_the_same_wherever_the_camera_turns() {
    // It pans sideways over hills.
    let found = find(|n| {
        let mut i = Image::from_fn(SIZE[0], SIZE[1], |x, y| {
            let hill = 180.0 + 30.0 * ((x + n * 23) as f32 * 0.03).sin();
            let sky = 0.3 + y as f32 / 600.0 + (y as f32 / 300.0).powi(2) * 0.1;
            let v = if y as f32 > hill { 0.15 } else { sky };
            [v, v, v * 1.1, 1.0]
        });
        i.pixels[(70 * SIZE[0] + 200) as usize] = [0.9, 0.2, 0.9, 1.0];
        i
    });
    assert!(found.moves);
    let at: Vec<_> = found.pixels.iter().map(|p| p.at).collect();
    assert_eq!(at, [[200, 70]]);
}

#[test]
fn a_camera_at_rest_is_noticed() {
    assert!(!find(|i| broken(i, 0.0)).moves);
}

#[test]
fn what_stands_out_near_a_place_is_taken() {
    let i = broken(0, 0.0);
    let p = dead::near(&i, [244.0, 131.0], 8).unwrap();
    assert!(
        p.at[0].abs_diff(240) <= 1 && p.at[1].abs_diff(135) <= 1,
        "{p:?}"
    );
    let calm = Image::from_fn(64, 64, |x, _| [x as f32 / 64.0; 4]);
    assert_eq!(dead::near(&calm, [30.0, 30.0], 8), None);
}

fn repaired(i: &Image, dead: &[DeadPixel]) -> Image {
    let rq = RenderRequest {
        reach: &[],
        graphs: &[&NodeGraph::default()],
        luts: &LutLibrary::default(),
        source_size: SIZE,
        output_size: SIZE,
        source_space: ColorSpace::SRGB,
        timeline: ColorSpace::SRGB,
        output: &OutputTransform::default(),
        output_lut: None,
        dead,
        lens: Lens::default(),
        sizing: Sizing::default(),
        stabilizer: None,
        blanking: None,
        mattes: &Default::default(),
        masks: &NoMasks,
        frame: 0,
        view: View::Final,
        frames: 1,
        keep_timeline: true,
    };
    cpu::render(&plan(&rq).unwrap(), i)
}

#[test]
fn lines_go_on_across_what_is_covered() {
    // A dark line over a gradient, and a hole in the middle of it.
    let line = Image::from_fn(SIZE[0], SIZE[1], |x, y| {
        let on = (x as f32 - y as f32 - 100.0).abs() < 2.0;
        let v = if on { 0.1 } else { 0.3 + x as f32 / 1000.0 };
        [v, v, v, 1.0]
    });
    let mut hurt = line.clone();
    let hole = |x: u32, y: u32| (x.abs_diff(200)).max(y.abs_diff(100)) <= 3;
    for (i, p) in hurt.pixels.iter_mut().enumerate() {
        if hole(i as u32 % SIZE[0], i as u32 / SIZE[0]) {
            *p = [1.0; 4];
        }
    }
    // Entries outside the picture do no harm.
    let dead = [[200, 100, 3], [5000, 1, 2], [10, 9000, 8]].map(DeadPixel::from);
    let done = repaired(&hurt, &dead);
    let mut worst = 0.0f32;
    for (i, (a, b)) in done.pixels.iter().zip(&line.pixels).enumerate() {
        let far = (a[0] - b[0]).abs();
        if hole(i as u32 % SIZE[0], i as u32 / SIZE[0]) {
            worst = worst.max(far);
        } else {
            assert!(far < 1e-5);
        }
    }
    assert!(worst < 0.01, "{worst}");
}

#[test]
fn a_repaired_frame_is_like_one_from_a_whole_sensor() {
    let dead = find(|i| broken(i, 7.3)).pixels;
    // In a single frame a small thing may hide behind a broken pixel altogether.
    let mut sums = [[0.0f32; 2]; BROKEN.len()];
    for frame in 0..16 {
        let (hurt, truth) = (broken(frame, 7.3), clean(frame, 7.3));
        let done = repaired(&hurt, &dead);
        for (sum, (at, reach, _)) in sums.iter_mut().zip(BROKEN) {
            let r = reach as i32;
            for (j, i) in (-r..=r).flat_map(|j| (-r..=r).map(move |i| (j, i))) {
                let (x, y) = (at[0] as i32 + i, at[1] as i32 + j);
                let w = truth.clamped(x, y);
                let far = |v: [f32; 4]| (0..3).map(|c| (v[c] - w[c]).abs()).fold(0.0, f32::max);
                sum[0] += far(hurt.clamped(x, y));
                sum[1] += far(done.clamped(x, y));
            }
        }
    }
    for ([hurt, done], (at, ..)) in sums.into_iter().zip(BROKEN) {
        assert!(done < 0.25 * hurt, "{at:?}: {done} {hurt}");
    }
}
