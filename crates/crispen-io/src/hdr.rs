//! Writes [`Mastering`] the ways that video files hold it.

use crispen_core::color::hdr::Mastering;

/// Chromaticities in steps of 0.00002 and light in steps of 0.0001 cd/m²: green,
/// blue, red and white, then the peak and black.
fn steps(m: &Mastering) -> ([u16; 8], [u32; 2]) {
    let [r, g, b, w] = m.primaries;
    let mut colors = [0; 8];
    for (to, v) in colors.iter_mut().zip([g, b, r, w].as_flattened()) {
        *to = (v * 50_000.0).round() as u16;
    }
    let light = [m.peak_nits as f64, Mastering::BLACK_NITS].map(|v| (v * 10_000.0).round() as u32);
    (colors, light)
}

/// Alike in HEVC messages and in the atom `mdcv`.
pub(crate) fn display(m: &Mastering) -> Vec<u8> {
    let (colors, light) = steps(m);
    let colors = colors.iter().flat_map(|v| v.to_be_bytes());
    colors
        .chain(light.iter().flat_map(|v| v.to_be_bytes()))
        .collect()
}

/// Alike in HEVC messages and in the atom `clli`.
pub(crate) fn light(m: &Mastering) -> Option<Vec<u8>> {
    let l = m.light?;
    Some([l.max_cll, l.max_fall].map(u16::to_be_bytes).concat())
}

pub(crate) fn x265(m: &Mastering) -> String {
    let ([gx, gy, bx, by, rx, ry, wx, wy], [peak, black]) = steps(m);
    let mut s = format!(
        ":hdr10=1:repeat-headers=1:master-display=G({gx},{gy})B({bx},{by})R({rx},{ry})WP({wx},{wy})L({peak},{black})"
    );
    if let Some(l) = m.light {
        s += &format!(":max-cll={},{}", l.max_cll, l.max_fall);
    }
    s
}

/// A NAL unit with the messages, for every key frame of an HEVC stream.
pub(crate) fn hevc_message(m: &Mastering) -> Vec<u8> {
    const PREFIX_SEI: u8 = 39;
    let mut body = Vec::new();
    for (kind, data) in [(137, Some(display(m))), (144, light(m))] {
        if let Some(d) = data {
            body.extend([kind, d.len() as u8]);
            body.extend(d);
        }
    }
    // The bit that ends the messages.
    body.push(0x80);
    let mut out = vec![0, 0, 0, 1, PREFIX_SEI << 1, 1];
    let mut zeros = 0;
    for b in body {
        // Keeps the data from looking like the start of a unit.
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// Put a unit into an HEVC frame, behind its parameter sets.
pub(crate) fn insert(frame: &[u8], unit: &[u8]) -> Vec<u8> {
    let mut at = 0;
    let mut place = 0;
    while let Some(found) = frame[at..].windows(3).position(|w| w == [0, 0, 1]) {
        let start = at + found;
        // A start code may have one more zero.
        let whole = start - usize::from(start > 0 && frame[start - 1] == 0);
        let kind = frame.get(start + 3).map_or(0, |b| b >> 1 & 63);
        place = whole;
        if !(32..=35).contains(&kind) {
            break;
        }
        at = start + 3;
    }
    [&frame[..place], unit, &frame[place..]].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_unit_goes_between_parameter_sets_and_picture() {
        let unit = |kind: u8, body: &[u8]| [&[0, 0, 0, 1, kind << 1, 1], body].concat();
        let sets = [unit(32, &[7]), unit(33, &[8]), unit(34, &[9])].concat();
        let picture = unit(19, &[1, 2, 3]);
        let message = unit(39, &[5]);
        let got = insert(&[&sets[..], &picture].concat(), &message);
        assert_eq!(got, [&sets[..], &message, &picture].concat());
        assert_eq!(
            insert(&picture, &message),
            [&message[..], &picture].concat()
        );
    }
}
