//! Cuts pictures into overlapping parts for neural networks.

/// Part of a row or column that is worked on at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub size: usize,
    /// What is used of the result, in the picture.
    pub keep: std::ops::Range<usize>,
}

/// Cut a length into spans of at most `tile`, which overlap by twice the margin and start
/// and end at multiples of `step`. The last one may reach beyond the length.
pub fn cut(length: usize, tile: usize, margin: usize, step: usize) -> Vec<Span> {
    if length <= tile {
        return vec![Span {
            start: 0,
            size: length.next_multiple_of(step),
            keep: 0..length,
        }];
    }
    let inner = tile - 2 * margin;
    let parts = (length - 2 * margin).div_ceil(inner);
    let stride = (length - 2 * margin).div_ceil(parts).next_multiple_of(step);
    (0..parts)
        .map(|i| {
            let start = i * stride;
            let first = if i == 0 { 0 } else { start + margin };
            let last = i + 1 == parts;
            Span {
                start,
                size: if last {
                    (length - start).next_multiple_of(step)
                } else {
                    stride + 2 * margin
                },
                keep: first..if last {
                    length
                } else {
                    start + stride + margin
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_cover_a_length_once() {
        const TILE: usize = 1488;
        for (length, margin, step) in [1, 7, 256, 799, 801, 1080, 1920, 2160, 3840, 4096]
            .into_iter()
            .flat_map(|l| [(l, 40, 8), (l, 80, 8), (l, 64, 16)])
        {
            let spans = cut(length, TILE, margin, step);
            let mut next = 0;
            for s in &spans {
                assert_eq!(s.keep.start, next, "{length}: {spans:?}");
                assert!(s.size <= TILE && s.size % step == 0 && s.start % step == 0);
                assert!(s.keep.start == 0 || s.keep.start >= s.start + margin);
                let end = s.start + s.size;
                assert!(s.keep.end == length || s.keep.end + margin <= end);
                assert!(end < length + step && !s.keep.is_empty());
                next = s.keep.end;
            }
            assert_eq!(next, length);
        }
    }
}
