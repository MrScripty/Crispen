//! Color fringes of lenses of which the truth is known.

use crispen_core::fringes::Search;
use crispen_core::{Image, Lens};

fn noise(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / (1 << 24) as f32 - 0.5
}

/// Tiles of many colors with soft edges, `part` of 1 pixel wide and up.
fn scene(x: f32, y: f32) -> [f32; 3] {
    const TILE: f32 = 37.0;
    let (x, y) = (x + 0.3 * y, y - 0.3 * x);
    let (i, j) = ((x / TILE).floor(), (y / TILE).floor());
    let edge = |v: f32| {
        let t = (v.rem_euclid(TILE) / 1.5).min(1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let color = |i: f32, j: f32| {
        let v = 0.45 + 0.6 * noise(i as i32, j as i32, 1);
        let tint = |s| 1.0 + 0.5 * noise(i as i32, j as i32, s);
        [v * tint(2), v * tint(3), v * tint(4)]
    };
    let mix = |a: [f32; 3], b: [f32; 3], t: f32| [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * t);
    let (u, v) = (edge(x), edge(y));
    let above = mix(color(i - 1.0, j - 1.0), color(i, j - 1.0), u);
    mix(above, mix(color(i - 1.0, j), color(i, j), u), v)
}

/// What a camera records through a lens that `lens` would correct, with each color plane
/// moved by `shift` as well.
fn recorded(size: [u32; 2], lens: &Lens, shift: [f32; 2], grain: f32) -> Image {
    let [w, h] = size.map(|s| s as f32);
    Image::from_fn(size[0], size[1], |x, y| {
        let (dx, dy) = (x as f32 + 0.5 - w / 2.0, y as f32 + 0.5 - h / 2.0);
        let through = |amount: f32, edge: f32, shift: f32| {
            // Where the light at this place would have been: the reverse of the correction.
            let mut k = 1.0;
            for _ in 0..20 {
                let far = 4.0 * (dx * dx + dy * dy) * k * k / (w * w + h * h);
                k = 1.0 / (1.0 - 0.005 * (amount + edge * far));
            }
            scene(dx * k + shift + 900.0, dy * k + 900.0)
        };
        let n = |s| grain * noise(x as i32, y as i32, s);
        [
            through(lens.red_fringe, lens.red_edge, shift[0])[0] + n(5),
            through(0.0, 0.0, 0.0)[1] + n(6),
            through(lens.blue_fringe, lens.blue_edge, shift[1])[2] + n(7),
            1.0,
        ]
    })
}

/// How far the correction misses at most, in pixels.
fn miss(size: [u32; 2], truth: &Lens, found: &Lens) -> f32 {
    let corner = (size[0] as f32).hypot(size[1] as f32) / 2.0;
    let mut most = 0.0f32;
    for i in 1..=20 {
        let r = i as f32 / 20.0;
        let by = |l: &Lens| {
            [(l.red_fringe, l.red_edge), (l.blue_fringe, l.blue_edge)]
                .map(|(a, e)| 0.005 * corner * r * (a + e * r * r))
        };
        let (a, b) = (by(truth), by(found));
        most = most.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
    }
    most
}

fn lens(red: [f32; 2], blue: [f32; 2]) -> Lens {
    Lens {
        red_fringe: red[0],
        red_edge: red[1],
        blue_fringe: blue[0],
        blue_edge: blue[1],
        ..Lens::default()
    }
}

#[test]
fn fringes_are_measured_to_a_fraction_of_a_pixel() {
    for (size, red, blue, shift, grain) in [
        ([1920, 1080], [0.3, 0.0], [-0.2, 0.0], [0.0; 2], 0.02),
        ([1920, 1080], [-0.9, 0.0], [0.8, 0.0], [0.0; 2], 0.06),
        ([1280, 720], [0.1, 0.4], [-0.1, -0.5], [0.0; 2], 0.02),
        // Video whose colors lie half a pixel to the side.
        ([1920, 1080], [0.2, 0.0], [-0.3, 0.0], [0.5, -0.5], 0.02),
    ] {
        let truth = lens(red, blue);
        let mut search = Search::default();
        search.add(&recorded(size, &truth, shift, grain));
        let found = search.found().expect("enough to see");
        let mut l = Lens::default();
        found.apply(&mut l);
        let off = miss(size, &truth, &l);
        println!("{red:?} {blue:?} {shift:?}: {found:?}, off by {off:.3} pixels");
        assert!(off < 0.12, "{found:?} is off by {off} pixels");
    }
}

#[test]
fn a_good_lens_stays_as_it_is_and_an_empty_picture_says_nothing() {
    let size = [1280, 720];
    let mut search = Search::default();
    search.add(&recorded(size, &Lens::default(), [0.0; 2], 0.05));
    let found = search.found().expect("enough to see");
    assert_eq!(
        (found.red, found.blue, found.pixels),
        ([0.0; 2], [0.0; 2], 0.0)
    );

    for grain in [0.0, 0.05] {
        let mut search = Search::default();
        let wall = |x, y| [0, 1, 2, 3].map(|c| 0.5 + grain * noise(x as i32, y as i32, c));
        search.add(&Image::from_fn(size[0], size[1], wall));
        assert_eq!(search.found(), None, "grain {grain}");
    }
    let mut search = Search::default();
    search.add(&Image::from_fn(64, 64, |_, _| [0.5; 4]));
    assert_eq!(search.found(), None);
}
