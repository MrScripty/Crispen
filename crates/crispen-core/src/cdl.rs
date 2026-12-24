//! ASC Color Decision List exchange.
//!
//! The lift/gamma/gain/offset stack contains the CDL exactly: slope, offset and
//! power convert to and from primaries without approximation as long as
//! luminance mixing is off.

use std::fmt::Write as _;

use crate::grade::tools::Primaries;

#[derive(Debug, Clone, PartialEq)]
pub struct Cdl {
    pub id: String,
    pub slope: [f32; 3],
    pub offset: [f32; 3],
    pub power: [f32; 3],
    pub saturation: f32,
}

impl Default for Cdl {
    fn default() -> Self {
        Self {
            id: String::new(),
            slope: [1.0; 3],
            offset: [0.0; 3],
            power: [1.0; 3],
            saturation: 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CdlError {
    #[error("no ColorCorrection or ASC_SOP data found")]
    Empty,
    #[error("`{0}` needs three finite numbers")]
    BadTriple(String),
    #[error("slope and power must be greater than zero")]
    OutOfRange,
}

impl Cdl {
    /// The part of the primaries that a CDL can carry.
    pub fn from_primaries(p: &Primaries) -> Self {
        let l = p.levels();
        Self {
            id: String::new(),
            slope: std::array::from_fn(|i| l[i].gain * (1.0 - l[i].lift)),
            offset: std::array::from_fn(|i| l[i].gain * l[i].lift + l[i].offset),
            power: std::array::from_fn(|i| l[i].power),
            saturation: p.saturation,
        }
    }

    /// Replace the wheels and saturation; other primaries stay as they are.
    pub fn apply_to(&self, p: &mut Primaries) {
        let d = Primaries::default();
        (p.lift, p.gamma, p.gain, p.offset) = (d.lift, d.gamma, d.gain, d.offset);
        [p.gain.r, p.gain.g, p.gain.b] = self.slope;
        [p.offset.r, p.offset.g, p.offset.b] = self.offset;
        let gamma = |power: f32| {
            if power < 1.0 {
                1.0 / power
            } else {
                2.0 - power
            }
        };
        [p.gamma.r, p.gamma.g, p.gamma.b] = self.power.map(gamma);
        p.saturation = self.saturation;
        p.lum_mix = 0.0;
    }

    /// Read every correction in a `.cc`, `.ccc` or `.cdl` document, or in the
    /// `ASC_SOP` / `ASC_SAT` comments of an EDL.
    pub fn parse(text: &str) -> Result<Vec<Self>, CdlError> {
        let mut out = Vec::new();
        if text.contains("<ColorCorrection") {
            for part in text.split("<ColorCorrection").skip(1) {
                // Skips the enclosing ColorCorrectionCollection element.
                if !part.starts_with([' ', '>', '\n', '\r', '\t']) {
                    continue;
                }
                let body = part.split("</ColorCorrection>").next().unwrap_or(part);
                let head = body.split('>').next().unwrap_or("");
                let mut c = Cdl {
                    id: attribute(head, "id").unwrap_or_default().to_owned(),
                    ..Cdl::default()
                };
                for (name, slot) in [
                    ("Slope", &mut c.slope),
                    ("Offset", &mut c.offset),
                    ("Power", &mut c.power),
                ] {
                    if let Some(t) = element(body, name) {
                        *slot = triple(name, t)?;
                    }
                }
                if let Some(t) = element(body, "Saturation") {
                    c.saturation = number(t).ok_or(CdlError::BadTriple("Saturation".into()))?;
                }
                out.push(c.checked()?);
            }
        } else {
            for line in text.lines() {
                if let Some(rest) = line.split("ASC_SOP").nth(1) {
                    let mut groups = rest
                        .split('(')
                        .skip(1)
                        .map(|g| g.split(')').next().unwrap_or(""));
                    let mut next = |name: &str| triple(name, groups.next().unwrap_or(""));
                    let c = Cdl {
                        slope: next("ASC_SOP slope")?,
                        offset: next("ASC_SOP offset")?,
                        power: next("ASC_SOP power")?,
                        ..Cdl::default()
                    };
                    out.push(c.checked()?);
                } else if let Some(rest) = line.split("ASC_SAT").nth(1) {
                    let v = number(rest.trim_start_matches([':', ' ', '\t']))
                        .ok_or(CdlError::BadTriple("ASC_SAT".into()))?;
                    if let Some(c) = out.last_mut() {
                        c.saturation = v;
                    }
                }
            }
        }
        if out.is_empty() {
            Err(CdlError::Empty)
        } else {
            Ok(out)
        }
    }

    fn checked(self) -> Result<Self, CdlError> {
        let positive = self.slope.iter().chain(&self.power).all(|v| *v > 0.0);
        if positive && self.saturation >= 0.0 {
            Ok(self)
        } else {
            Err(CdlError::OutOfRange)
        }
    }

    /// A ColorCorrectionCollection holding these corrections.
    pub fn to_ccc(list: &[Self]) -> String {
        let mut s = String::from(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ColorCorrectionCollection xmlns=\"urn:ASC:CDL:v1.2\">\n",
        );
        for c in list {
            let t = |v: [f32; 3]| format!("{:.6} {:.6} {:.6}", v[0], v[1], v[2]);
            let id =
                c.id.replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('"', "&quot;");
            let _ = write!(
                s,
                "  <ColorCorrection id=\"{id}\">\n    <SOPNode>\n      <Slope>{}</Slope>\n      <Offset>{}</Offset>\n      <Power>{}</Power>\n    </SOPNode>\n    <SatNode>\n      <Saturation>{:.6}</Saturation>\n    </SatNode>\n  </ColorCorrection>\n",
                t(c.slope),
                t(c.offset),
                t(c.power),
                c.saturation,
            );
        }
        s + "</ColorCorrectionCollection>\n"
    }
}

fn element<'a>(body: &'a str, name: &str) -> Option<&'a str> {
    let start = body.find(&format!("<{name}>"))? + name.len() + 2;
    let end = body[start..].find(&format!("</{name}>"))? + start;
    Some(&body[start..end])
}

fn attribute<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.split(&format!("{name}=\"")).nth(1)?.split('"').next()
}

fn number(t: &str) -> Option<f32> {
    t.split_whitespace()
        .next()?
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite())
}

fn triple(name: &str, t: &str) -> Result<[f32; 3], CdlError> {
    let v: Vec<f32> = t.split_whitespace().filter_map(number).collect();
    v.try_into()
        .map_err(|_| CdlError::BadTriple(name.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collection_round_trips() {
        let c = Cdl {
            id: "shot_010".into(),
            slope: [1.1, 0.9, 1.0],
            offset: [0.01, -0.02, 0.0],
            power: [0.95, 1.0, 1.2],
            saturation: 0.8,
        };
        assert_eq!(
            Cdl::parse(&Cdl::to_ccc(&[c.clone(), c.clone()])).unwrap(),
            [c.clone(), c.clone()]
        );
        let mut p = Primaries::default();
        c.apply_to(&mut p);
        let back = Cdl::from_primaries(&p);
        for i in 0..3 {
            assert!((back.slope[i] - c.slope[i]).abs() < 1e-6);
            assert!((back.offset[i] - c.offset[i]).abs() < 1e-6);
            assert!((back.power[i] - c.power[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn edl_comments_parse() {
        let t = "* ASC_SOP: (1.1 1.0 0.9)(0.0 0.1 0.0)(1 1 1)\n* ASC_SAT: 0.9\n";
        let c = &Cdl::parse(t).unwrap()[0];
        assert_eq!((c.slope[0], c.offset[1], c.saturation), (1.1, 0.1, 0.9));
        assert_eq!(Cdl::parse("nothing here"), Err(CdlError::Empty));
        assert_eq!(
            Cdl::parse("ASC_SOP (0 1 1)(0 0 0)(1 1 1)"),
            Err(CdlError::OutOfRange)
        );
    }
}
