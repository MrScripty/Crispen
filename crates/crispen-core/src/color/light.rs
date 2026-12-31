//! Light sources by name or temperature, and adaptation from one to another.

use serde::{Deserialize, Serialize};

use super::gamut::{BRADFORD, Gamut, adaptation_by, xy_to_xyz};
use crate::math::{IDENTITY, Mat3, inverse, mul};

/// Lowest and highest temperature of [`black_body`].
pub const KELVIN: [f64; 2] = [1667.0, 50_000.0];

macro_rules! lights {
    ($($variant:ident $id:literal $label:literal $xy:expr,)*) => {
        /// A light by its name in the CIE's tables, or one given by numbers.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum LightSource {
            $(#[serde(rename = $id)] $variant,)*
            /// Given by temperature and tint.
            #[serde(rename = "temperature")]
            Temperature,
            /// Given by its chromaticity.
            #[serde(rename = "xy")]
            Xy,
        }

        impl LightSource {
            pub const ALL: &'static [Self] =
                &[Self::Temperature, Self::Xy, $(Self::$variant,)*];

            pub const fn label(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)*
                    Self::Temperature => "Temperature",
                    Self::Xy => "CIE x and y",
                }
            }

            /// CIE 1931 chromaticity of the lights that have a name.
            pub const fn xy(self) -> Option<[f64; 2]> {
                match self {
                    $(Self::$variant => Some($xy),)*
                    Self::Temperature | Self::Xy => None,
                }
            }
        }
    };
}

lights! {
    A "a" "A, light bulb" [0.44757, 0.40745],
    B "b" "B, old noon sun" [0.34842, 0.35161],
    C "c" "C, old daylight" [0.31006, 0.31616],
    D50 "d50" "D50, print" [0.34567, 0.35850],
    D55 "d55" "D55, sun and sky" [0.33242, 0.34743],
    D60 "d60" "D60" [0.32168, 0.33780],
    D65 "d65" "D65, video" super::gamut::D65,
    D75 "d75" "D75, shade" [0.29902, 0.31485],
    Aces "aces" "ACES white" [0.32168, 0.33767],
    Dci "dci" "DCI projector" [0.314, 0.351],
    E "e" "E, equal energy" [1.0 / 3.0, 1.0 / 3.0],
    F1 "f1" "F1, daylight tube" [0.31310, 0.33727],
    F2 "f2" "F2, cool white tube" [0.37208, 0.37529],
    F3 "f3" "F3, white tube" [0.40910, 0.39430],
    F4 "f4" "F4, warm white tube" [0.44018, 0.40329],
    F5 "f5" "F5, daylight tube" [0.31379, 0.34531],
    F6 "f6" "F6, light white tube" [0.37790, 0.38835],
    F7 "f7" "F7, D65 tube" [0.31292, 0.32933],
    F8 "f8" "F8, D50 tube" [0.34588, 0.35875],
    F9 "f9" "F9, cool white de luxe" [0.37417, 0.37281],
    F10 "f10" "F10, 5000 K tube" [0.34609, 0.35986],
    F11 "f11" "F11, 4000 K tube" [0.38052, 0.37713],
    F12 "f12" "F12, 3000 K tube" [0.43695, 0.40441],
}

/// How the eye is taken to adapt. All of them agree on greys and differ in strong colors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CatMethod {
    /// CIECAM02's.
    #[default]
    Cat02,
    /// CIECAM16's, which keeps strong blues in order.
    Cat16,
    /// That of ICC profiles and ACES.
    Bradford,
    Cmccat2000,
    /// With the cones of Hunt, Pointer and Estevez.
    VonKries,
    /// Not how eyes work, but found in old software.
    XyzScale,
}

impl CatMethod {
    pub const ALL: [(Self, &'static str); 6] = [
        (Self::Cat02, "CAT02"),
        (Self::Cat16, "CAT16"),
        (Self::Bradford, "Bradford"),
        (Self::Cmccat2000, "CMCCAT2000"),
        (Self::VonKries, "Von Kries"),
        (Self::XyzScale, "XYZ scaling"),
    ];

    const fn cones(self) -> Mat3 {
        match self {
            Self::Cat02 => [
                [0.7328, 0.4296, -0.1624],
                [-0.7036, 1.6975, 0.0061],
                [0.0030, 0.0136, 0.9834],
            ],
            Self::Cat16 => [
                [0.401288, 0.650173, -0.051461],
                [-0.250268, 1.204414, 0.045854],
                [-0.002079, 0.048952, 0.953127],
            ],
            Self::Bradford => BRADFORD,
            Self::Cmccat2000 => [
                [0.7982, 0.3389, -0.1371],
                [-0.5918, 1.5512, 0.0406],
                [0.0008, 0.0239, 0.9753],
            ],
            Self::VonKries => [
                [0.40024, 0.70760, -0.08081],
                [-0.22630, 1.16532, 0.04570],
                [0.0, 0.0, 0.91822],
            ],
            Self::XyzScale => IDENTITY,
        }
    }
}

/// What was grey under `from` becomes grey under `to`: a matrix for linear RGB in `gamut`.
/// Both are CIE 1931 chromaticities.
pub fn adapt(gamut: Gamut, method: CatMethod, from: [f64; 2], to: [f64; 2]) -> Mat3 {
    if from == to {
        return IDENTITY;
    }
    let m = adaptation_by(&method.cones(), xy_to_xyz(from), xy_to_xyz(to));
    let to_xyz = gamut.to_xyz_d65();
    mul(&inverse(&to_xyz), &mul(&m, &to_xyz))
}

/// Reciprocal megakelvins, CIE 1960 u and v, and the slope of the line of equal
/// temperature: Robertson's table (1968) as printed by Wyszecki and Stiles, with the
/// misprint at 325 put right.
#[rustfmt::skip]
const ROBERTSON: [[f64; 4]; 31] = [
    [0.0, 0.18006, 0.26352, -0.24341], [10.0, 0.18066, 0.26589, -0.25479],
    [20.0, 0.18133, 0.26846, -0.26876], [30.0, 0.18208, 0.27119, -0.28539],
    [40.0, 0.18293, 0.27407, -0.30470], [50.0, 0.18388, 0.27709, -0.32675],
    [60.0, 0.18494, 0.28021, -0.35156], [70.0, 0.18611, 0.28342, -0.37915],
    [80.0, 0.18740, 0.28668, -0.40955], [90.0, 0.18880, 0.28997, -0.44278],
    [100.0, 0.19032, 0.29326, -0.47888], [125.0, 0.19462, 0.30141, -0.58204],
    [150.0, 0.19962, 0.30921, -0.70471], [175.0, 0.20525, 0.31647, -0.84901],
    [200.0, 0.21142, 0.32312, -1.0182], [225.0, 0.21807, 0.32909, -1.2168],
    [250.0, 0.22511, 0.33439, -1.4512], [275.0, 0.23247, 0.33904, -1.7298],
    [300.0, 0.24010, 0.34308, -2.0637], [325.0, 0.24792, 0.34655, -2.4681],
    [350.0, 0.25591, 0.34951, -2.9641], [375.0, 0.26400, 0.35200, -3.5814],
    [400.0, 0.27218, 0.35407, -4.3633], [425.0, 0.28039, 0.35577, -5.3762],
    [450.0, 0.28863, 0.35714, -6.7262], [475.0, 0.29685, 0.35823, -8.5955],
    [500.0, 0.30505, 0.35907, -11.324], [525.0, 0.31320, 0.35968, -15.628],
    [550.0, 0.32129, 0.36011, -23.325], [575.0, 0.32931, 0.36038, -40.770],
    [600.0, 0.33724, 0.36051, -116.45],
];

/// Chromaticity of what glows at a temperature. A `tint` of 100 is 0.01 off it in CIE 1960
/// u and v, toward magenta if positive and green if negative.
pub fn black_body(kelvin: f64, tint: f64) -> [f64; 2] {
    let mired = 1e6 / kelvin.clamp(KELVIN[0], KELVIN[1]);
    let i = ROBERTSON.iter().rposition(|r| r[0] <= mired).unwrap_or(0);
    let i = i.min(ROBERTSON.len() - 2);
    let (a, b) = (ROBERTSON[i], ROBERTSON[i + 1]);
    let t = (mired - a[0]) / (b[0] - a[0]);
    let along = |r: [f64; 4]| [1.0, r[3]].map(|v| v / r[3].hypot(1.0));
    let (da, db) = (along(a), along(b));
    let [du, dv]: [f64; 2] = std::array::from_fn(|k| da[k] + (db[k] - da[k]) * t);
    let off = tint * 1e-4 / du.hypot(dv);
    let u = a[1] + (b[1] - a[1]) * t + du * off;
    let v = a[2] + (b[2] - a[2]) * t + dv * off;
    let d = 2.0 * u - 8.0 * v + 4.0;
    [3.0 * u / d, 2.0 * v / d]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::mul_vec;

    #[test]
    fn temperatures_are_where_other_tools_have_them() {
        // Read off DaVinci Resolve's Chromatic Adaptation.
        for (kelvin, tint, want) in [
            (2000.0, 0.0, [0.52670, 0.41330]),
            (2500.0, 0.0, [0.47701, 0.41367]),
            (4000.0, 0.0, [0.38044, 0.37674]),
            (5600.0, 0.0, [0.33017, 0.33894]),
            (6500.0, 0.0, [0.31352, 0.32351]),
            (10000.0, 0.0, [0.28062, 0.28826]),
            (50000.0, 0.0, [0.24558, 0.24238]),
            (6500.0, 150.0, [0.31685, 0.29953]),
            (6500.0, -150.0, [0.30984, 0.34999]),
            (10000.0, 50.0, [0.28360, 0.28248]),
        ] {
            let at = black_body(kelvin, tint);
            for k in 0..2 {
                assert!((at[k] - want[k]).abs() < 1e-4, "{kelvin} {tint}: {at:?}");
            }
        }
        let ends = [black_body(0.0, 0.0), black_body(1e9, 0.0)];
        assert!(ends.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn methods_agree_with_resolve() {
        // Linear Rec.709 from the light of a bulb to D65, read off DaVinci Resolve.
        let (a, d) = (LightSource::A.xy().unwrap(), super::super::gamut::D65);
        for (method, grey) in [
            (CatMethod::Cat02, [0.1123, 0.58995, 1.63789]),
            (CatMethod::Bradford, [0.0976, 0.57653, 1.72378]),
            (CatMethod::Cmccat2000, [0.09524, 0.55753, 1.62700]),
            (CatMethod::VonKries, [0.21821, 0.46897, 1.68987]),
            (CatMethod::XyzScale, [-0.26694, 0.60869, 1.68221]),
        ] {
            let got = mul_vec(&adapt(Gamut::Rec709, method, a, d), [0.5; 3]);
            for k in 0..3 {
                assert!((got[k] - grey[k]).abs() < 1e-3, "{method:?}: {got:?}");
            }
        }
        // And what a bulb shines on a grey card becomes grey, by any method.
        for (method, _) in CatMethod::ALL {
            let card = mul_vec(&adapt(Gamut::Rec2020, method, d, a), [0.5; 3]);
            let back = mul_vec(&adapt(Gamut::Rec2020, method, a, d), card);
            assert!(back.iter().all(|v| (v - 0.5).abs() < 1e-9), "{back:?}");
        }
    }
}
