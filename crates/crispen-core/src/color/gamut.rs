//! RGB primaries and conversions between them.
//!
//! Chromaticities come from the camera vendors' white papers and the ACES, ITU
//! and SMPTE documents; `crispen-ocio`'s tests cross-check them against
//! OpenColorIO's built-in transforms.

use serde::{Deserialize, Serialize};

use crate::math::{Mat3, diag, inverse, mul, mul_vec};

macro_rules! gamuts {
    ($($variant:ident, $id:literal, $label:literal, $r:expr, $g:expr, $b:expr, $w:expr;)*) => {
        /// A set of RGB primaries and a white point.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum Gamut { $(#[serde(rename = $id)] $variant,)* }

        impl Gamut {
            pub const ALL: &'static [Gamut] = &[$(Gamut::$variant,)*];

            pub const fn id(self) -> &'static str { match self { $(Gamut::$variant => $id,)* } }
            pub const fn label(self) -> &'static str { match self { $(Gamut::$variant => $label,)* } }

            /// CIE 1931 xy of red, green, blue and white.
            pub const fn primaries(self) -> [[f64; 2]; 4] {
                match self { $(Gamut::$variant => [$r, $g, $b, $w],)* }
            }
        }
    };
}

impl Gamut {
    /// Weights of red, green and blue in the luma of video with these primaries: those
    /// of ITU-R BT.2020, or of BT.709, whose matrix P3 and all others are sent with.
    pub const fn luma(self) -> [f32; 3] {
        match self {
            Gamut::Rec2020 => [0.2627, 0.6780, 0.0593],
            _ => [0.2126, 0.7152, 0.0722],
        }
    }
}

pub const D65: [f64; 2] = [0.3127, 0.3290];
const D60: [f64; 2] = [0.32168, 0.33767];

gamuts! {
    Rec709, "rec709", "Rec.709 / sRGB", [0.64, 0.33], [0.30, 0.60], [0.15, 0.06], D65;
    P3D65, "p3-d65", "P3-D65", [0.68, 0.32], [0.265, 0.69], [0.15, 0.06], D65;
    P3Dci, "p3-dci", "P3-DCI", [0.68, 0.32], [0.265, 0.69], [0.15, 0.06], [0.314, 0.351];
    Rec2020, "rec2020", "Rec.2020", [0.708, 0.292], [0.170, 0.797], [0.131, 0.046], D65;
    AdobeRgb, "adobe-rgb", "Adobe RGB (1998)", [0.64, 0.33], [0.21, 0.71], [0.15, 0.06], D65;
    ProPhoto, "prophoto", "ProPhoto RGB", [0.734699, 0.265301], [0.159597, 0.840403], [0.036598, 0.000105], [0.345704, 0.358540];
    XyzD65, "xyz-d65", "CIE XYZ (D65)", [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.333333333333333, 0.333333333333333];
    AcesAp0, "aces-ap0", "ACES AP0", [0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.0770], D60;
    AcesAp1, "aces-ap1", "ACES AP1", [0.713, 0.293], [0.165, 0.830], [0.128, 0.044], D60;
    DavinciWg, "davinci-wg", "DaVinci Wide Gamut", [0.8000, 0.3130], [0.1682, 0.9877], [0.0790, -0.1155], D65;
    ArriWg3, "arri-wg3", "ARRI Wide Gamut 3", [0.6840, 0.3130], [0.2210, 0.8480], [0.0861, -0.1020], D65;
    ArriWg4, "arri-wg4", "ARRI Wide Gamut 4", [0.7347, 0.2653], [0.1424, 0.8576], [0.0991, -0.0308], D65;
    SGamut3, "s-gamut3", "Sony S-Gamut3", [0.730, 0.280], [0.140, 0.855], [0.100, -0.050], D65;
    SGamut3Cine, "s-gamut3-cine", "Sony S-Gamut3.Cine", [0.766, 0.275], [0.225, 0.800], [0.089, -0.087], D65;
    RedWg, "red-wg", "REDWideGamutRGB", [0.780308, 0.304253], [0.121595, 1.493994], [0.095612, -0.084589], D65;
    VGamut, "v-gamut", "Panasonic V-Gamut", [0.730, 0.280], [0.165, 0.840], [0.100, -0.030], D65;
    CanonCinema, "canon-cinema", "Canon Cinema Gamut", [0.740, 0.270], [0.170, 1.140], [0.080, -0.100], D65;
    BmdWg5, "bmd-wg5", "Blackmagic Wide Gamut Gen 5", [0.7177215, 0.3171181], [0.2280410, 0.8615690], [0.1005841, -0.0820452], [0.3127170, 0.3290312];
    FGamutC, "f-gamut-c", "Fujifilm F-Gamut C", [0.7347, 0.2653], [0.0263, 0.9737], [0.1173, -0.0224], D65;
    DjiD, "dji-d-gamut", "DJI D-Gamut", [0.71, 0.31], [0.21, 0.88], [0.09, -0.08], D65;
}

pub(super) const BRADFORD: Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

pub fn xy_to_xyz(xy: [f64; 2]) -> [f64; 3] {
    [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]]
}

/// Matrix for red, green, blue and white given as chromaticities.
pub fn rgb_to_xyz([r, g, b, w]: [[f64; 2]; 4]) -> Mat3 {
    // Scaled by x+y+z = 1 rather than Y = 1 so y = 0 primaries stay finite.
    let col = |p: [f64; 2]| [p[0], p[1], 1.0 - p[0] - p[1]];
    let (r, g, b) = (col(r), col(g), col(b));
    let p = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    mul(&p, &diag(mul_vec(&inverse(&p), xy_to_xyz(w))))
}

/// Bradford chromatic adaptation between two white points given in XYZ.
pub fn adaptation(src: [f64; 3], dst: [f64; 3]) -> Mat3 {
    adaptation_by(&BRADFORD, src, dst)
}

/// Chromatic adaptation between two white points given in XYZ, where `cones` turns XYZ
/// into what the eye scales by itself.
pub fn adaptation_by(cones: &Mat3, src: [f64; 3], dst: [f64; 3]) -> Mat3 {
    let s = mul_vec(cones, src);
    let d = mul_vec(cones, dst);
    let scale = diag([d[0] / s[0], d[1] / s[1], d[2] / s[2]]);
    mul(&inverse(cones), &mul(&scale, cones))
}

impl Gamut {
    /// Linear RGB to CIE XYZ relative to the gamut's own white.
    pub fn to_xyz_native(self) -> Mat3 {
        if self == Gamut::XyzD65 {
            return crate::math::IDENTITY;
        }
        rgb_to_xyz(self.primaries())
    }

    /// Linear RGB to CIE XYZ adapted to D65.
    pub fn to_xyz_d65(self) -> Mat3 {
        let native = self.to_xyz_native();
        let white = self.primaries()[3];
        if self == Gamut::XyzD65 || white == D65 {
            return native;
        }
        mul(&adaptation(xy_to_xyz(white), xy_to_xyz(D65)), &native)
    }

    /// Like [`Self::to_xyz_d65`], for tools that judge brightness and hue. Camera
    /// gamuts reach past what is visible, down to a blue of negative luminance.
    /// As DaVinci Resolve does, this pulls their primaries toward white until
    /// that of blue is just visible, which keeps the results sensible.
    pub fn to_xyz_visible(self) -> Mat3 {
        /// CIE y of the deepest blue.
        const DEEPEST: f64 = 0.0245;
        let [r, g, b, w] = self.primaries();
        if self == Gamut::XyzD65 || b[1] >= DEEPEST {
            return self.to_xyz_d65();
        }
        if self == Gamut::DavinciWg {
            // Resolve pulls the red of its own gamut less. Measured: the share of
            // white in each primary.
            const PART: [f64; 3] = [0.06152, 0.09411, 0.1373];
            let (m, white) = (self.to_xyz_d65(), xy_to_xyz(D65));
            let rest = 1.0 - PART.iter().sum::<f64>();
            return std::array::from_fn(|r| {
                std::array::from_fn(|c| rest * m[r][c] + white[r] * PART[c])
            });
        }
        let keep = (w[1] - DEEPEST) / (w[1] - b[1]);
        let pull = |p: [f64; 2]| [0, 1].map(|i| w[i] + (p[i] - w[i]) * keep);
        let native = rgb_to_xyz([pull(r), pull(g), pull(b), w]);
        mul(&adaptation(xy_to_xyz(w), xy_to_xyz(D65)), &native)
    }

    /// Linear RGB in `self` to linear RGB in `dst`.
    pub fn convert_to(self, dst: Gamut) -> Mat3 {
        if self == dst {
            return crate::math::IDENTITY;
        }
        mul(&inverse(&dst.to_xyz_d65()), &self.to_xyz_d65())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rec709_matrix_matches_iec_61966() {
        let m = Gamut::Rec709.to_xyz_d65();
        let want = [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!((m[i][j] - want[i][j]).abs() < 2e-4, "{i}{j} {}", m[i][j]);
            }
        }
    }

    #[test]
    fn every_conversion_preserves_neutral() {
        for &a in Gamut::ALL {
            for &b in Gamut::ALL {
                if a == Gamut::XyzD65 || b == Gamut::XyzD65 {
                    continue;
                }
                let v = mul_vec(&a.convert_to(b), [1.0; 3]);
                for c in v {
                    assert!((c - 1.0).abs() < 1e-9, "{} -> {}: {v:?}", a.id(), b.id());
                }
            }
        }
    }

    #[test]
    fn camera_gamuts_become_visible_without_changing_grey() {
        for &g in Gamut::ALL.iter().filter(|g| **g != Gamut::XyzD65) {
            let m = g.to_xyz_visible();
            assert!(m[1].iter().all(|y| *y > 0.0), "{}: {m:?}", g.id());
            let (white, d65) = (mul_vec(&m, [1.0; 3]), xy_to_xyz(D65));
            for c in 0..3 {
                assert!((white[c] - d65[c]).abs() < 1e-4, "{}: {white:?}", g.id());
            }
        }
        assert_eq!(Gamut::Rec2020.to_xyz_visible(), Gamut::Rec2020.to_xyz_d65());
    }
}
