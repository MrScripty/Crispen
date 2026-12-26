//! The shape by which mattes grow and shrink.
//!
//! DaVinci Resolve lets a disc with a radius of 5 pixels go along the outline
//! again and again, and one with what is left of the radius. That makes a shape
//! with twelve sides. The same pixels come out of a small shape that then moves
//! along lines in six directions, which takes far fewer reads.

use std::collections::HashSet;
use std::sync::LazyLock;

type Place = [i32; 2];

const DISC: i32 = 5;

/// Directions of the twelve sides. Together they are as wide as the disc.
const SIDES: [Place; 6] = [[1, 3], [1, 1], [3, 1], [3, -1], [1, -1], [1, -3]];

/// The first steps for radii up to two discs. The lines go on from the last five.
static FIRST: LazyLock<[Vec<Vec<Place>>; 2 * DISC as usize]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let reach = i as i32 + 1;
        let left = i as i32 % DISC + 1;
        // Small discs do not fit into the corners of one of 3.
        let small = disc(if left > 3 { 1 } else { left });
        let mut steps = vec![small.clone()];
        let mut done = small;
        if left > 3 {
            steps.push(cover(&done, &disc(left)));
            done = disc(left);
        }
        if reach > DISC {
            steps.push(cover(&done, &sum(&done, &disc(DISC))));
        }
        steps
    })
});

pub(super) struct Steps {
    /// Places around a pixel, the highest value of which it takes, step after step.
    pub round: Vec<Vec<Place>>,
    /// The same along lines. In between, they need values from outside the picture.
    pub lines: Vec<Vec<Place>>,
    /// How far outside.
    pub margin: u32,
}

pub(super) fn steps(reach: u32) -> Steps {
    let reach = reach as i32;
    if reach == 0 {
        return Steps {
            round: vec![],
            lines: vec![],
            margin: 0,
        };
    }
    // Lines are centred for an even number of discs, and without a disc they would
    // leave gaps in the smallest shapes.
    let left = (reach - 1) % DISC + 1;
    let discs = (reach - left) / DISC;
    let whole = match left {
        1 | 2 if discs > 0 => 2 - discs % 2,
        _ => discs % 2,
    };
    let first = if whole == 2 {
        DISC + left
    } else {
        left + whole * DISC
    };
    let mut steps = FIRST[first as usize - 1].clone();
    if whole == 2 {
        steps.push(steps[steps.len() - 1].clone());
    }
    let half = (discs - whole) / 2;
    let line = |[x, y]: Place| (-half..=half).map(|n| [x * n, y * n]).collect();
    Steps {
        round: steps,
        lines: if half > 0 {
            SIDES.map(line).into()
        } else {
            vec![]
        },
        margin: (2 * DISC * half) as u32,
    }
}

fn disc(radius: i32) -> Vec<Place> {
    let line = move |y| (-radius..=radius).map(move |x| [x, y]);
    let inside = |[x, y]: &Place| x * x + y * y <= radius * radius;
    (-radius..=radius).flat_map(line).filter(inside).collect()
}

fn sum(a: &[Place], b: &[Place]) -> Vec<Place> {
    let all = a
        .iter()
        .flat_map(|p| b.iter().map(|q| [p[0] + q[0], p[1] + q[1]]));
    let all: HashSet<Place> = all.collect();
    let mut all: Vec<Place> = all.into_iter().collect();
    all.sort_unstable();
    all
}

/// A few places from which the small shape fills the whole one.
fn cover(small: &[Place], whole: &[Place]) -> Vec<Place> {
    let mut open: HashSet<Place> = whole.iter().copied().collect();
    let fits = |p: &Place| sum(small, &[*p]).iter().all(|q| whole.contains(q));
    let candidates: Vec<Place> = whole.iter().copied().filter(fits).collect();
    let mut chosen = vec![];
    while !open.is_empty() {
        let gain = |p: &Place| {
            sum(small, &[*p])
                .iter()
                .filter(|q| open.contains(*q))
                .count()
        };
        let best = candidates.iter().copied().max_by_key(gain);
        let best = best.expect("the small shape fits into the whole one");
        for q in sum(small, &[best]) {
            open.remove(&q);
        }
        chosen.push(best);
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_make_the_same_shape_as_discs() {
        for reach in (0..=32).chain([54, 61]) {
            let quick = steps(reach);
            let quick = quick
                .round
                .iter()
                .chain(&quick.lines)
                .fold(vec![[0, 0]], |all, step| sum(&all, step));
            let mut whole = vec![[0, 0]];
            let mut left = reach as i32;
            while left > 0 {
                whole = sum(&whole, &disc(left.min(DISC)));
                left -= DISC;
            }
            assert_eq!(quick, whole, "{reach}");
        }
        // Few reads, even for large shapes.
        let large = steps(108);
        let reads = large.round.iter().chain(&large.lines).map(Vec::len);
        assert!(reads.sum::<usize>() < 210);
    }
}
