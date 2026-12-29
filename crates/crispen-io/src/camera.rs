//! What a camera wrote about a recording beside the picture: log curves have no tag of
//! their own in video files, so without this log footage looks like Rec.709.
//!
//! Sony puts an XML text into MP4 files, and next to MXF files; Panasonic puts one into
//! MOV and MP4 files. Both name the curve and the primaries.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crispen_core::color::{ColorSpace, Gamut, Transfer};

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct CameraNotes {
    pub space: Option<ColorSpace>,
    pub timecode: Option<String>,
}

/// Larger parts of a file hold its picture.
const LARGEST: u64 = 32 << 20;

pub(crate) fn read(path: &Path) -> CameraNotes {
    let inside = in_boxes(path).unwrap_or_default();
    if inside != CameraNotes::default() {
        return inside;
    }
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return inside;
    };
    ["M01.XML", "M01.xml"]
        .iter()
        .find_map(|end| {
            let beside = path.with_file_name(format!("{stem}{end}"));
            let size = std::fs::metadata(&beside).ok()?.len();
            (size <= LARGEST).then(|| std::fs::read(beside).ok())?
        })
        .map(|text| parse(&text))
        .unwrap_or_default()
}

/// Search the parts of an MP4 or MOV file that describe it.
fn in_boxes(path: &Path) -> std::io::Result<CameraNotes> {
    let mut file = File::open(path)?;
    let end = file.metadata()?.len();
    let mut at = 0;
    while at + 16 <= end {
        file.seek(SeekFrom::Start(at))?;
        let mut head = [0; 16];
        file.read_exact(&mut head)?;
        let [a, b, c, d, kind @ .., _, _, _, _, _, _, _, _] = head;
        let size = match u32::from_be_bytes([a, b, c, d]) {
            0 => end - at,
            1 => u64::from_be_bytes(*head.last_chunk().expect("16 bytes")),
            n => n as u64,
        };
        // Any other file, or a damaged one.
        if size < 8 || size > end - at || !kind.iter().all(|c| (32..127).contains(c)) {
            break;
        }
        if matches!(&kind, b"meta" | b"uuid" | b"udta" | b"moov") && size <= LARGEST {
            let mut part = vec![0; size as usize];
            file.seek(SeekFrom::Start(at))?;
            file.read_exact(&mut part)?;
            let notes = parse(&part);
            if notes != CameraNotes::default() {
                return Ok(notes);
            }
        }
        at += size;
    }
    Ok(CameraNotes::default())
}

fn parse(data: &[u8]) -> CameraNotes {
    let sony = |name: &str| {
        let item = after(data, &format!("name=\"{name}\""))?;
        until(after(until(item, b'>')?, "value=\"")?, b'"')
    };
    let panasonic = |name: &str| until(after(data, &format!("<{name}>"))?, b'<');
    let either = |a: &str, b: &str| {
        let text = sony(a).or_else(|| panasonic(b))?;
        Some(std::str::from_utf8(text).ok()?.trim().to_ascii_lowercase())
    };
    let gamma = either("CaptureGammaEquation", "CaptureGamma");
    let gamut = either("CaptureColorPrimaries", "CaptureGamut").unwrap_or_default();
    let space = gamma.and_then(|gamma| {
        let (transfer, usual) = match gamma.as_str() {
            "s-log2" => (Transfer::SLog2, Gamut::SGamut3),
            "s-log3" => (Transfer::SLog3, Gamut::SGamut3),
            "s-log3-cine" => (Transfer::SLog3, Gamut::SGamut3Cine),
            // The curve of V-Log L is the same and ends earlier.
            "v-log" | "v-logl" => (Transfer::VLog, Gamut::VGamut),
            _ => return None,
        };
        let gamut = match gamut.as_str() {
            // S-Gamut has the primaries of S-Gamut3.
            "s-gamut" | "s-gamut3" => Gamut::SGamut3,
            "s-gamut3-cine" => Gamut::SGamut3Cine,
            "v-gamut" => Gamut::VGamut,
            "rec709" | "bt.709" => Gamut::Rec709,
            "rec2020" | "bt.2020" => Gamut::Rec2020,
            _ => usual,
        };
        Some(ColorSpace { gamut, transfer })
    });
    CameraNotes {
        space,
        timecode: timecode(data),
    }
}

/// Sony writes frames, seconds, minutes and hours in this order.
fn timecode(data: &[u8]) -> Option<String> {
    let change = until(after(data, "<LtcChange frameCount=\"0\"")?, b'>')?;
    let text = until(after(change, "value=\"")?, b'"')?;
    let digits = text.len() == 8 && text.iter().all(u8::is_ascii_digit);
    let part = |i: usize| std::str::from_utf8(&text[i..i + 2]).expect("digits");
    digits.then(|| [6, 4, 2, 0].map(part).join(":"))
}

fn after<'a>(data: &'a [u8], text: &str) -> Option<&'a [u8]> {
    let at = data
        .windows(text.len())
        .position(|w| w == text.as_bytes())?;
    Some(&data[at + text.len()..])
}

/// Up to a character, which comes soon.
fn until(data: &[u8], end: u8) -> Option<&[u8]> {
    let near = &data[..data.len().min(400)];
    near.iter().position(|c| *c == end).map(|n| &near[..n])
}

#[cfg(test)]
mod tests {
    use super::*;

    const SONY: &str = r#"<LtcChangeTable tcFps="24" halfStep="false">
        <LtcChange frameCount="0" value="00095102" status="increment"/>
        <LtcChange frameCount="767" value="23405102" status="end"/></LtcChangeTable>
        <Item name="CaptureGammaEquation" value="s-log3-cine"/>
        <Item name="CaptureColorPrimaries" value="s-gamut3-cine"/>
        <Item name="CodingEquations" value="rec709"/>"#;

    #[test]
    fn a_camera_names_its_curve() {
        let notes = parse(SONY.as_bytes());
        assert_eq!(notes.space.unwrap().transfer, Transfer::SLog3);
        assert_eq!(notes.space.unwrap().gamut, Gamut::SGamut3Cine);
        assert_eq!(notes.timecode.as_deref(), Some("02:51:09:00"));

        let v = parse(b"<CaptureGamma>V-LogL</CaptureGamma><CaptureGamut>V-Gamut</CaptureGamut>");
        assert_eq!(v.space.unwrap().transfer, Transfer::VLog);
        for finished in ["rec709", "s-cinetone"] {
            let text = SONY.replace("s-log3-cine", finished);
            assert_eq!(parse(text.as_bytes()).space, None);
        }
        for cut in 0..SONY.len() {
            parse(&SONY.as_bytes()[..cut]);
        }
    }

    #[test]
    fn notes_are_found_in_and_beside_a_file() {
        let dir = std::env::temp_dir().join(format!("crispen-camera-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let part = |kind: &str, body: &[u8]| {
            let mut b = (body.len() as u32 + 8).to_be_bytes().to_vec();
            b.extend(kind.as_bytes());
            b.extend(body);
            b
        };
        let picture = part("mdat", SONY.replace("s-log3-cine", "s-log2").as_bytes());
        let file = [
            part("ftyp", b"XAVC1234"),
            picture,
            part("meta", SONY.as_bytes()),
        ]
        .concat();
        let path = dir.join("a.mp4");
        std::fs::write(&path, &file).unwrap();
        assert_eq!(read(&path), parse(SONY.as_bytes()));
        for cut in 0..file.len() {
            std::fs::write(&path, &file[..cut]).unwrap();
            read(&path);
        }

        let path = dir.join("b.mxf");
        std::fs::write(&path, b"\x06\x0e\x2b\x34 something else entirely").unwrap();
        assert_eq!(read(&path), CameraNotes::default());
        std::fs::write(dir.join("bM01.XML"), SONY).unwrap();
        assert_eq!(read(&path), parse(SONY.as_bytes()));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
