//! Picks among the outlines a model suggests.

use crate::{Candidate, GRID, Prompt, SegmentError};

/// A click, in fractions of the picture's width and height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub at: [f32; 2],
    /// The object must not cover this point.
    pub exclude: bool,
}

/// Suggests outlines for a prompt.
type Ask<'a> = &'a mut dyn FnMut(&Prompt) -> Result<Vec<Candidate>, SegmentError>;

/// Outlines this much worse than the best still count as good.
const CLOSE: f32 = 0.1;
/// Overlap between frames below which the object counts as lost.
const LOST: f32 = 0.6;

fn cell(p: [f32; 2]) -> usize {
    let [x, y] = p.map(|v| ((v.clamp(0.0, 1.0) * GRID as f32) as usize).min(GRID - 1));
    y * GRID + x
}

fn covers(outline: &[f32], p: &[f32; 2]) -> bool {
    outline[cell(*p)] >= 0.5
}

fn area(outline: &[f32]) -> f32 {
    outline.iter().sum()
}

/// The outline of the object that the points describe.
///
/// A click is ambiguous: it may mean a shirt or the person in it. The largest
/// convincing reading wins, and an excluded point rules out readings with it.
pub fn select(points: &[Point], ask: Ask) -> Result<Vec<f32>, SegmentError> {
    let part = |exclude| {
        let some = points.iter().filter(move |p| p.exclude == exclude);
        some.map(|p| p.at).collect::<Vec<_>>()
    };
    let (on, off) = (part(false), part(true));
    if on.is_empty() {
        return Ok(vec![0.0; GRID * GRID]);
    }
    let mut outline = best(&on, &off, ask)?;
    // Points on separate things have no common outline; join their own.
    for p in &on {
        if !covers(&outline, p) {
            let more = best(&[*p], &off, ask)?;
            outline
                .iter_mut()
                .zip(more)
                .for_each(|(a, b)| *a = a.max(b));
        }
    }
    for p in &off {
        if covers(&outline, p) {
            // Take out the smallest thing at that point.
            let found = ask(&Prompt {
                points: vec![*p],
                area: None,
            })?;
            let hole = good(&found, |c| covers(&c.outline, p))
                .min_by(|a, b| area(&a.outline).total_cmp(&area(&b.outline)));
            if let Some(hole) = hole {
                let hole = hole.outline.iter();
                outline
                    .iter_mut()
                    .zip(hole)
                    .for_each(|(a, b)| *a = a.min(1.0 - b));
            }
        }
    }
    Ok(without_specks(outline, &on))
}

fn best(on: &[[f32; 2]], off: &[[f32; 2]], ask: Ask) -> Result<Vec<f32>, SegmentError> {
    let found = ask(&Prompt {
        points: on.to_vec(),
        area: None,
    })?;
    let fits = |c: &Candidate| {
        on.iter().all(|p| covers(&c.outline, p)) && !off.iter().any(|p| covers(&c.outline, p))
    };
    let largest = |fits: &dyn Fn(&Candidate) -> bool| {
        good(&found, fits)
            .max_by(|a, b| area(&a.outline).total_cmp(&area(&b.outline)))
            .map(|c| c.outline.clone())
    };
    largest(&fits)
        .or_else(|| largest(&|_| true))
        .ok_or_else(|| SegmentError::Model("no outline was suggested".into()))
}

/// Suggestions that pass a test, without those clearly worse than the best.
fn good(
    found: &[Candidate],
    test: impl Fn(&Candidate) -> bool,
) -> impl Iterator<Item = &Candidate> {
    let kept: Vec<_> = found.iter().filter(|c| test(c)).collect();
    let top = kept.iter().map(|c| c.score).fold(f32::MIN, f32::max);
    kept.into_iter().filter(move |c| c.score >= top - CLOSE)
}

/// Find an object again, given where its outline should be now. `None` means it
/// is not there any more.
pub(crate) fn follow(
    expected: &[f32],
    ask: &(dyn Fn(&Prompt) -> Result<Vec<Candidate>, SegmentError> + Sync),
) -> Result<Option<Vec<f32>>, SegmentError> {
    let Some(area) = bounds(expected) else {
        return Ok(None);
    };
    let points = inner_points(expected, 3);
    let best = suggestions(&points, Some(area), ask)?
        .into_iter()
        .map(|c| without_specks(c.outline, &points))
        .map(|outline| (overlap(&outline, expected), outline))
        .max_by(|a, b| a.0.total_cmp(&b.0));
    Ok(best.filter(|(o, _)| *o >= LOST).map(|(_, m)| m))
}

/// What is suggested for points, both by themselves and with the area around the object.
pub(crate) fn suggestions(
    points: &[[f32; 2]],
    area: Option<[f32; 4]>,
    ask: &(dyn Fn(&Prompt) -> Result<Vec<Candidate>, SegmentError> + Sync),
) -> Result<Vec<Candidate>, SegmentError> {
    let look = |area| {
        ask(&Prompt {
            points: points.to_vec(),
            area,
        })
    };
    let (inside, anywhere) = std::thread::scope(|threads| {
        let inside = threads.spawn(|| look(area));
        let anywhere = look(None);
        let crashed = |_| Err(SegmentError::Model("it crashed".into()));
        (inside.join().unwrap_or_else(crashed), anywhere)
    });
    let mut found = inside?;
    found.extend(anywhere?);
    Ok(found)
}

/// Remove specks: areas that hold none of the points and are small next to those
/// that do. A post in front of a person may well split them in two, so larger
/// areas stay.
pub(crate) fn without_specks(mut outline: Vec<f32>, points: &[[f32; 2]]) -> Vec<f32> {
    const FAINT: f32 = 0.25;
    const SMALL: usize = 10;
    let around = |i: usize| {
        let (x, y) = (i % GRID, i / GRID);
        [
            (x > 0).then(|| i - 1),
            (x + 1 < GRID).then_some(i + 1),
            (y > 0).then(|| i - GRID),
            (y + 1 < GRID).then_some(i + GRID),
        ]
        .into_iter()
        .flatten()
    };
    let mut seen = vec![false; outline.len()];
    let mut areas: Vec<Vec<usize>> = Vec::new();
    for start in 0..outline.len() {
        if seen[start] || outline[start] < FAINT {
            continue;
        }
        seen[start] = true;
        let mut cells = vec![start];
        let mut next = 0;
        while next < cells.len() {
            for j in around(cells[next]) {
                if !seen[j] && outline[j] >= FAINT {
                    seen[j] = true;
                    cells.push(j);
                }
            }
            next += 1;
        }
        areas.push(cells);
    }
    let chosen = |cells: &[usize]| points.iter().any(|p| cells.contains(&cell(*p)));
    let main = areas.iter().filter(|a| chosen(a)).map(Vec::len).max();
    let Some(main) = main else {
        return outline;
    };
    let mut kept = vec![false; outline.len()];
    for a in areas {
        if chosen(&a) || a.len() * SMALL >= main {
            for i in a {
                kept[i] = true;
                around(i).for_each(|j| kept[j] = true);
            }
        }
    }
    for (v, kept) in outline.iter_mut().zip(kept) {
        *v = if kept { *v } else { 0.0 };
    }
    outline
}

/// Shared part of two outlines relative to both together.
pub(crate) fn overlap(a: &[f32], b: &[f32]) -> f32 {
    let (mut both, mut any) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        both += x.min(*y);
        any += x.max(*y);
    }
    if any > 0.0 { both / any } else { 0.0 }
}

pub(crate) fn bounds(outline: &[f32]) -> Option<[f32; 4]> {
    let mut r: Option<[usize; 4]> = None;
    for (i, _) in outline.iter().enumerate().filter(|(_, v)| **v >= 0.5) {
        let (x, y) = (i % GRID, i / GRID);
        let b = r.get_or_insert([x, y, x + 1, y + 1]);
        *b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
    }
    r.map(|r| r.map(|v| v as f32 / GRID as f32))
}

/// Points deep inside an outline and far from each other.
pub(crate) fn inner_points(outline: &[f32], count: usize) -> Vec<[f32; 2]> {
    // Steps to the nearest cell outside, in two sweeps.
    let mut depth: Vec<i32> = outline
        .iter()
        .map(|v| if *v >= 0.5 { i32::MAX / 2 } else { 0 })
        .collect();
    let near = |d: &[i32], x: usize, y: usize, step: isize| {
        let read = |x: isize, y: isize| {
            let inside = (0..GRID as isize).contains(&x) && (0..GRID as isize).contains(&y);
            if inside {
                d[y as usize * GRID + x as usize]
            } else {
                0
            }
        };
        let (x, y) = (x as isize, y as isize);
        read(x + step, y).min(read(x, y + step)) + 1
    };
    for i in 0..depth.len() {
        depth[i] = depth[i].min(near(&depth, i % GRID, i / GRID, -1));
    }
    for i in (0..depth.len()).rev() {
        depth[i] = depth[i].min(near(&depth, i % GRID, i / GRID, 1));
    }
    let mut picked: Vec<(usize, usize)> = Vec::new();
    for _ in 0..count {
        let room = |i: usize| {
            let (x, y) = (i % GRID, i / GRID);
            let apart = picked.iter().map(|p| p.0.abs_diff(x) + p.1.abs_diff(y));
            depth[i].min(apart.min().unwrap_or(usize::MAX / 2).min(1 << 20) as i32 / 2)
        };
        let Some(i) = (0..depth.len()).max_by_key(|i| room(*i)) else {
            break;
        };
        if room(i) <= 0 {
            break;
        }
        picked.push((i % GRID, i / GRID));
    }
    picked
        .iter()
        .map(|(x, y)| [*x, *y].map(|v| (v as f32 + 0.5) / GRID as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(x: f32, y: f32, r: f32) -> Vec<f32> {
        (0..GRID * GRID)
            .map(|i| {
                let c = |v: usize| (v as f32 + 0.5) / GRID as f32;
                ((c(i % GRID) - x).hypot(c(i / GRID) - y) < r) as u8 as f32
            })
            .collect()
    }

    fn suggestion(outline: Vec<f32>, score: f32) -> Candidate {
        Candidate { outline, score }
    }

    /// A head on a body, and a ball elsewhere.
    fn scene(p: &Prompt) -> Result<Vec<Candidate>, SegmentError> {
        let (head, person, ball) = (
            disc(0.3, 0.3, 0.05),
            disc(0.3, 0.4, 0.2),
            disc(0.8, 0.8, 0.08),
        );
        let first = p.points[0];
        Ok(if covers(&ball, &first) {
            vec![
                suggestion(ball, 0.9),
                suggestion(vec![1.0; GRID * GRID], 0.3),
            ]
        } else {
            vec![suggestion(head, 0.95), suggestion(person, 0.9)]
        })
    }

    fn on(x: f32, y: f32) -> Point {
        Point {
            at: [x, y],
            exclude: false,
        }
    }

    fn off(x: f32, y: f32) -> Point {
        Point {
            exclude: true,
            ..on(x, y)
        }
    }

    #[test]
    fn points_narrow_down_what_is_meant() {
        let select = |points: &[Point]| select(points, &mut scene).unwrap();
        let person = disc(0.3, 0.4, 0.2);
        assert_eq!(select(&[on(0.3, 0.3)]), person);
        assert_eq!(select(&[on(0.3, 0.3), off(0.3, 0.5)]), disc(0.3, 0.3, 0.05));
        // Separate things are joined, and one can be taken out of another.
        let both = select(&[on(0.3, 0.5), on(0.8, 0.8)]);
        assert!(covers(&both, &[0.3, 0.5]) && covers(&both, &[0.8, 0.8]));
        assert!(!covers(&both, &[0.8, 0.2]));
        let headless = select(&[on(0.3, 0.5), off(0.3, 0.3)]);
        assert!(covers(&headless, &[0.3, 0.5]) && !covers(&headless, &[0.3, 0.3]));
        assert_eq!(area(&select(&[off(0.3, 0.3)])), 0.0);
    }

    #[test]
    fn specks_are_removed_but_not_large_parts() {
        let join = |a: Vec<f32>, b: &[f32]| -> Vec<f32> {
            a.iter().zip(b).map(|(a, b)| a.max(*b)).collect()
        };
        let body = disc(0.3, 0.4, 0.15);
        let other_half = join(body, &disc(0.7, 0.4, 0.1));
        let speckled = join(other_half.clone(), &disc(0.9, 0.9, 0.02));
        assert_eq!(without_specks(speckled.clone(), &[[0.3, 0.4]]), other_half);
        // A small thing that was asked for stays.
        let both = [[0.3, 0.4], [0.9, 0.9]];
        assert_eq!(without_specks(speckled.clone(), &both), speckled);
    }

    #[test]
    fn an_object_is_followed_until_it_is_gone() {
        let now = disc(0.42, 0.4, 0.2);
        let asked = std::sync::Mutex::new(Vec::new());
        let ask = |p: &Prompt| {
            asked.lock().unwrap().push(p.clone());
            Ok(vec![
                suggestion(disc(0.42, 0.3, 0.05), 0.99),
                suggestion(now.clone(), 0.8),
            ])
        };
        let found = follow(&disc(0.4, 0.4, 0.2), &ask).unwrap();
        assert_eq!(found, Some(now.clone()));
        assert_eq!(follow(&disc(0.8, 0.8, 0.1), &ask).unwrap(), None);
        assert_eq!(follow(&vec![0.0; GRID * GRID], &ask).unwrap(), None);
        let asked = asked.into_inner().unwrap();
        for p in &asked[0].points {
            assert!(covers(&disc(0.4, 0.4, 0.2), p));
        }
        // Asked with and without an area, in any order.
        let area = asked[..2].iter().find_map(|p| p.area).unwrap();
        for (a, b) in area.iter().zip([0.2, 0.2, 0.6, 0.6]) {
            assert!((a - b).abs() < 0.01, "{area:?}");
        }
    }
}
