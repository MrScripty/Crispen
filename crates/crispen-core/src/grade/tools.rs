//! Parameters of every tool in a corrector node.
//!
//! Each `Default` is the tool's neutral position: a default node returns its
//! input. Field names are the public vocabulary of the RPC interface.

use serde::{Deserialize, Serialize};

use super::curve::Curve;
use super::graph::BlendMode;
use crate::color::{CatMethod, ColorSpace, Gamut, LightSource, ToneMap, light};
use crate::engine::point::{LUMA, segment_distance};
use crate::math::{self, Mat3, dot, inverse, mul, mul_vec};

macro_rules! params {
    ($(#[doc = $doc:literal])* $name:ident { $($(#[doc = $fdoc:literal])* $field:ident : $ty:ty = $default:expr,)* }) => {
        $(#[doc = $doc])*
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct $name { $($(#[doc = $fdoc])* pub $field: $ty,)* }

        impl Default for $name {
            fn default() -> Self { Self { $($field: $default,)* } }
        }

        impl $name {
            /// The documentation above, for interfaces that explain the tools.
            pub const SUMMARY: &str = concat!($($doc,)*);
            pub const FIELDS: &[(&str, &str)] =
                &[$((stringify!($field), concat!($($fdoc,)*)),)*];

            pub fn is_neutral(&self) -> bool { *self == Self::default() }
        }
    };
}

/// A primary control: `master` drives all channels, `r`/`g`/`b` balance them
/// and `y` moves luminance alone, to the extent of `lum_mix`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wheel {
    pub master: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub y: f32,
}

impl Wheel {
    pub const fn neutral(v: f32) -> Self {
        Self {
            master: v,
            r: v,
            g: v,
            b: v,
            y: v,
        }
    }
    pub fn rgb(&self) -> [f32; 3] {
        [self.r, self.g, self.b]
    }
}

params! {
    /// Lift, gamma, gain, offset and the global sliders, applied to the
    /// log-encoded timeline signal. Wheels have `master`, `r`, `g`, `b` and `y`.
    Primaries {
        /// Kelvin offset, −4000..4000. Positive warms.
        temperature: f32 = 0.0,
        /// −100..100. Positive adds magenta.
        tint: f32 = 0.0,
        /// Neutral 0. Raises blacks while holding 1.0.
        lift: Wheel = Wheel::neutral(0.0),
        /// Neutral 1. The exponent is `1/gamma` above 1 and `2 - gamma` below.
        gamma: Wheel = Wheel::neutral(1.0),
        /// Neutral 1. Multiplies the signal, holding 0.
        gain: Wheel = Wheel::neutral(1.0),
        /// Neutral 0. Adds to the signal after lift and gain, before gamma.
        offset: Wheel = Wheel::neutral(0.0),
        /// 0..2, neutral 1. Above 1 the slope at the pivot is `1/(2 - contrast)`.
        contrast: f32 = 1.0,
        pivot: f32 = 0.435,
        /// Roll contrast off toward 0 and 1 instead of extending in a line.
        contrast_s_curve: bool = true,
        /// −1..1 differences from the surroundings, less in the dark; edges stay.
        /// 1 is 100 in DaVinci Resolve.
        midtone_detail: f32 = 0.0,
        /// −1..1 saturation of weakly saturated colors.
        color_boost: f32 = 0.0,
        /// −1..1. Brightens or darkens dark areas and keeps their texture.
        shadows: f32 = 0.0,
        /// −1..1. Brightens or darkens bright areas and keeps their texture.
        highlights: f32 = 0.0,
        /// How far `shadows`, `highlights` and `midtone_detail` look around to tell
        /// areas apart, as a fraction of the longer side of the picture. They stop at
        /// strong edges. 0 judges each pixel by itself: that flattens texture and
        /// leaves `midtone_detail` nothing to do.
        tone_reach: f32 = 0.01,
        /// 0..2, neutral 1.
        saturation: f32 = 1.0,
        /// Rotation in degrees; positive turns red toward yellow.
        hue: f32 = 0.0,
        /// 0..1. At 1, channel balance leaves luminance unchanged.
        lum_mix: f32 = 1.0,
    }
}

/// `max(0, gain·(x + lift·(1 − x)) + offset) ^ power`, the form in which lift,
/// gamma, gain and offset are applied to one channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Levels {
    pub offset: f32,
    pub lift: f32,
    pub gain: f32,
    pub power: f32,
}

impl Primaries {
    /// Levels of red, green, blue and luminance.
    pub fn levels(&self) -> [Levels; 4] {
        let level = |offset: f32, lift: f32, gain: f32, gamma: f32| Levels {
            offset,
            lift,
            // Lift holds white and gain holds black, also when both are set.
            gain: gain / (1.0 + lift * (gain - 1.0)).max(0.05),
            power: if gamma > 1.0 {
                1.0 / gamma
            } else {
                2.0 - gamma
            },
        };
        let (o, l, g, m) = (&self.offset, &self.lift, &self.gain, &self.gamma);
        let channel = |i: usize| {
            level(
                o.rgb()[i] + o.master,
                l.rgb()[i] + l.master,
                g.rgb()[i] * g.master,
                m.rgb()[i] * m.master,
            )
        };
        let [r, g_, b] = [channel(0), channel(1), channel(2)];
        // Offset does not take part in keeping the luminance.
        let shift = dot(LUMA, [r.offset, g_.offset, b.offset]);
        let y = level(shift + o.y, l.y + l.master, g.y * g.master, m.y * m.master);
        [r, g_, b, y]
    }
}

/// An RGB offset plus a master for the log wheels.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LogWheel {
    pub master: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

params! {
    /// Shadow, midtone and highlight wheels with narrow overlap.
    LogWheels {
        shadow: LogWheel = LogWheel::default(),
        midtone: LogWheel = LogWheel::default(),
        highlight: LogWheel = LogWheel::default(),
        /// Boundary between shadows and midtones.
        low_range: f32 = 0.333,
        /// Boundary between midtones and highlights.
        high_range: f32 = 0.55,
    }
}

/// One zone of the HDR wheels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HdrZone {
    /// Stops.
    pub exposure: f32,
    /// Balance toward red (`x`) and yellow (`y`) at constant luminance, or away
    /// from them. It grows up to a length of 0.2, a very strong tint.
    pub x: f32,
    pub y: f32,
    /// Neutral 1.
    pub saturation: f32,
    /// Zone boundary in stops from mid grey.
    pub range: f32,
    /// 0..1. Width of the transition as a share of the stops between the range
    /// and the far end of the scale, 8 stops from mid grey.
    pub falloff: f32,
}

impl HdrZone {
    /// Length of the balance vector with the strongest effect.
    pub const MOST_BALANCE: f32 = 0.2;

    pub const fn at(range: f32, falloff: f32) -> Self {
        Self {
            exposure: 0.0,
            x: 0.0,
            y: 0.0,
            saturation: 1.0,
            range,
            falloff,
        }
    }
    pub fn is_neutral(&self) -> bool {
        self.exposure == 0.0 && self.x == 0.0 && self.y == 0.0 && self.saturation == 1.0
    }
}

/// A zone of the HDR wheels added by the user.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraZone {
    #[serde(default)]
    pub name: String,
    /// Act above the zone's range instead of below it.
    #[serde(default)]
    pub above: bool,
    pub zone: HdrZone,
}

params! {
    /// Zone-based exposure and balance in scene-linear light. `black`, `dark`
    /// and `shadow` act below their range; the other zones act above it. Each
    /// zone has `exposure` in stops, a balance `x` toward red and `y` toward
    /// yellow (up to 0.2, luminance stays), `saturation` (neutral 1), and its
    /// boundary as `range` in stops from mid grey with a `falloff` of 0..1. Strong
    /// lifts of dark tones are spread further so that tones keep their order.
    HdrWheels {
        /// 0..2, neutral 1. Below 1 it multiplies the distance in stops from
        /// `pivot`; above 1 its fourth power does, up to 16 times.
        contrast: f32 = 1.0,
        /// Stops from mid grey that `contrast` leaves alone.
        pivot: f32 = 0.0,
        /// Positive lifts the darkest tones like flare in a lens, by about 1% of
        /// white at 1; negative deepens them. It fades out a stop above mid grey.
        black_offset: f32 = 0.0,
        global: HdrZone = HdrZone::at(0.0, 0.2),
        black: HdrZone = HdrZone::at(-4.0, 0.1),
        dark: HdrZone = HdrZone::at(-1.5, 0.2),
        shadow: HdrZone = HdrZone::at(1.0, 0.22),
        light: HdrZone = HdrZone::at(-1.0, 0.22),
        highlight: HdrZone = HdrZone::at(1.5, 0.2),
        specular: HdrZone = HdrZone::at(4.0, 0.1),
        /// More zones, each `{"name", "above", "zone"}`. `above` tells whether
        /// it acts above its range or below.
        extra: Vec<ExtraZone> = Vec::new(),
    }
}

impl HdrWheels {
    /// Low zones first, then high zones; the order used by the renderers.
    pub fn zones(&self) -> [&HdrZone; 6] {
        [
            &self.black,
            &self.dark,
            &self.shadow,
            &self.light,
            &self.highlight,
            &self.specular,
        ]
    }
}

params! {
    /// Channel mixer. Each row lists how much R, G and B feed that output.
    RgbMixer {
        red: [f32; 3] = [1.0, 0.0, 0.0],
        green: [f32; 3] = [0.0, 1.0, 0.0],
        blue: [f32; 3] = [0.0, 0.0, 1.0],
        /// Use the red row for every output.
        monochrome: bool = false,
        preserve_luminance: bool = true,
    }
}

/// Soft clipping of one channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SoftClip {
    pub low: f32,
    pub high: f32,
    /// 0..1: how far the limit is rounded, up to a quarter of the signal.
    pub low_soft: f32,
    pub high_soft: f32,
}

impl Default for SoftClip {
    fn default() -> Self {
        Self {
            low: 0.0,
            high: 1.0,
            low_soft: 0.0,
            high_soft: 0.0,
        }
    }
}

params! {
    /// Custom curves. `master` shapes red, green, blue and luminance, before the
    /// curve of each. They run together with the primaries, so at a `lum_mix` of 1
    /// luminance follows only `master` and `y`.
    Curves {
        master: Curve = Curve::default(),
        y: Curve = Curve::default(),
        r: Curve = Curve::default(),
        g: Curve = Curve::default(),
        b: Curve = Curve::default(),
        /// How far luminance, red, green and blue follow their curves: 1 as drawn,
        /// 0 not at all, −1 the opposite way.
        mirror: [f32; 4] = [1.0; 4],
        /// 0..1 strength of the custom curves.
        intensity: f32 = 1.0,
        soft_clip: Option<SoftClip> = None,
    }
}

params! {
    /// Secondary curves. Hue runs 0..1 around the wheel from red; values are a
    /// hue shift in turns (neutral 0) or a multiplier (neutral 1).
    HueCurves {
        hue_vs_hue: Curve = Curve::default(),
        hue_vs_sat: Curve = Curve::default(),
        hue_vs_lum: Curve = Curve::default(),
        lum_vs_sat: Curve = Curve::default(),
        sat_vs_sat: Curve = Curve::default(),
        sat_vs_lum: Curve = Curve::default(),
    }
}

/// A moved vertex of the color warper grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarpPoint {
    /// Column around the hue wheel, `0..hue_steps`.
    pub hue: u32,
    /// Ring from the center, `0..=sat_steps`.
    pub sat: u32,
    /// Displacement in the hue/saturation plane; the plane's radius is 1.
    pub dx: f32,
    pub dy: f32,
    /// Stops of brightness.
    #[serde(default)]
    pub lum: f32,
}

/// A moved vertex of a chroma/luma grid, which has 9 columns and 7 rows.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AxisPoint {
    /// Column: 0 is the full opposite color, 4 neutral, 8 the full color.
    pub chroma: u32,
    /// Row: 0 is black, 6 white.
    pub luma: u32,
    /// Movement toward the color; the full color is 1 away from neutral.
    pub dx: f32,
    /// Movement toward white, which is 1 away from black.
    pub dy: f32,
}

/// Moves the chroma and brightness of colors near one hue and its opposite.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AxisWarp {
    /// Hue in degrees, on the wheel of the warper.
    pub axis: f32,
    pub points: Vec<AxisPoint>,
}

impl AxisWarp {
    pub const COLUMNS: u32 = 9;
    pub const ROWS: u32 = 7;

    fn at(axis: f32) -> Self {
        Self {
            axis,
            points: Vec::new(),
        }
    }
}

/// Moves the colors around one place of the hue/saturation plane.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WarpPin {
    /// The color to move: saturation times the cosine and sine of its hue.
    pub x: f32,
    pub y: f32,
    /// Where it goes, relative to its place.
    pub dx: f32,
    pub dy: f32,
    /// Distance at which colors are no longer affected.
    pub range: f32,
    /// Stops of brightness.
    pub exposure: f32,
    /// 0..1 effect on tones below and above the pivot.
    pub low: f32,
    pub high: f32,
    /// Lightness where `low` meets `high`: 0.56 is mid grey and 1 is white.
    pub pivot: f32,
}

impl Default for WarpPin {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            dx: 0.0,
            dy: 0.0,
            range: 0.25,
            exposure: 0.0,
            low: 1.0,
            high: 1.0,
            pivot: 0.56,
        }
    }
}

impl WarpPin {
    pub fn is_neutral(&self) -> bool {
        (self.dx, self.dy, self.exposure) == (0.0, 0.0, 0.0)
    }
}

/// The most pins of a warper.
pub const MAX_PINS: usize = 32;

params! {
    /// Hue/saturation mesh warp. Each point names a grid vertex by `hue` column
    /// and `sat` ring and moves it by `dx`/`dy` (radius of the plane is 1) and
    /// `lum` stops.
    ColorWarper {
        hue_steps: u32 = 12,
        sat_steps: u32 = 6,
        points: Vec<WarpPoint> = Vec::new(),
        /// Pins at any place of the same plane, applied after the mesh. Each has a
        /// place `x`, `y` (saturation times the cosine and sine of the hue, as when
        /// sampling a color), a movement `dx`, `dy`, `exposure` in stops, `range`,
        /// and its effect on tones `low` and `high` around `pivot`. A pin that
        /// changes nothing holds the colors around it in place.
        pins: Vec<WarpPin> = Vec::new(),
        /// Two grids of chroma against luma. Each has an `axis` in degrees and
        /// `points` with `chroma` column 0 to 8 (4 is neutral), `luma` row 0 to
        /// 6, and the movement `dx` toward the color and `dy` toward white.
        chroma_luma: [AxisWarp; 2] = [AxisWarp::at(50.0), AxisWarp::at(145.0)],
    }
}

/// Adjustment of one color vector.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SliceVector {
    /// Degrees added to the vector's nominal hue center.
    pub center: f32,
    /// Hue shift in degrees.
    pub hue: f32,
    pub saturation: f32,
    /// Positive deepens saturated colors the way dye does.
    pub density: f32,
}

impl Default for SliceVector {
    fn default() -> Self {
        Self {
            center: 0.0,
            hue: 0.0,
            saturation: 1.0,
            density: 0.0,
        }
    }
}

params! {
    /// Seven-vector subtractive color control. Each vector has `center` and
    /// `hue` in degrees around the grey axis, `saturation` (neutral 1; above it
    /// pure colors stay in range) and `density` (positive deepens saturated colors
    /// the way dye does). The settings for all colors add to those of the vectors.
    ColorSlice {
        red: SliceVector = SliceVector::default(),
        skin: SliceVector = SliceVector::default(),
        yellow: SliceVector = SliceVector::default(),
        green: SliceVector = SliceVector::default(),
        cyan: SliceVector = SliceVector::default(),
        blue: SliceVector = SliceVector::default(),
        magenta: SliceVector = SliceVector::default(),
        saturation: f32 = 1.0,
        /// -1 holds the brightest channel, 1 the length of luma and color
        /// together; in between it mixes both.
        saturation_balance: f32 = 0.0,
        /// Above 0 dark colors change less, below 0 bright ones; a small amount
        /// spares only the very darkest or brightest.
        saturation_depth: f32 = 0.0,
        density: f32 = 0.0,
        /// The same for the density.
        density_depth: f32 = 0.0,
        /// Degrees that all colors turn.
        hue: f32 = 0.0,
    }
}

/// Hue centers of the slice vectors in degrees around the grey axis.
pub const SLICE_CENTERS: [f32; 7] = [0.0, 20.16, 60.0, 120.0, 180.0, 240.0, 300.0];

impl ColorSlice {
    pub fn vectors(&self) -> [&SliceVector; 7] {
        [
            &self.red,
            &self.skin,
            &self.yellow,
            &self.green,
            &self.cyan,
            &self.blue,
            &self.magenta,
        ]
    }
}

/// A range along one axis. Each softness is the full width of that edge, which is
/// half selected at the limit. Limits of 0 and 1 leave their side open. An edge is
/// steeper inside where it would reach past the middle of the range, so that the
/// middle is always fully selected.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Band {
    pub low: f32,
    pub high: f32,
    pub low_soft: f32,
    pub high_soft: f32,
}

/// Where the edges of an open side are.
const FAR: f32 = 1e9;

impl Band {
    /// Values that luminance, red, green and blue can have.
    pub const SIGNAL: [f32; 2] = [-2.0, 2.0];
    /// Values that the saturation of a key can have.
    pub const SATURATION: [f32; 2] = [0.0, 4.86];

    /// Where the selection starts, is full, begins to fade and ends.
    pub fn edges(&self, [least, most]: [f32; 2]) -> [f32; 4] {
        let (open_low, open_high) = (self.low <= 0.0, self.high >= 1.0);
        let low = if open_low { least } else { self.low };
        let high = if open_high { most } else { self.high };
        let [a, b, c, d] = soft_edges([low, high], [self.low_soft, self.high_soft]);
        let [a, b] = if open_low {
            [-FAR; 2]
        } else {
            [a.max(least), b]
        };
        let [c, d] = if open_high {
            [FAR; 2]
        } else {
            [c, d.min(most)]
        };
        [a, b, c, d]
    }
}

fn soft_edges([low, high]: [f32; 2], soft: [f32; 2]) -> [f32; 4] {
    let middle = (low + high) * 0.5;
    let [below, above] = soft.map(|s| s * 0.5);
    [
        low - below,
        (low + below).min(middle),
        (high - above).max(middle),
        high + above,
    ]
}

impl Default for Band {
    fn default() -> Self {
        Self {
            low: 0.0,
            high: 1.0,
            low_soft: 0.0,
            high_soft: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QualifierMode {
    Hsl,
    Rgb,
    Luma,
    /// Closeness to a path through sampled colors.
    #[serde(rename = "3d")]
    ThreeD,
}

params! {
    /// Keys a region by color, limiting the node to it. Hue (in turns),
    /// saturation and luminance are those reported as `key` when sampling a color,
    /// and RGB those reported as `input`. Bands have `low`, `high`, `low_soft` and
    /// `high_soft`.
    Qualifier {
        enabled: bool = false,
        mode: QualifierMode = QualifierMode::Hsl,
        invert: bool = false,
        hue_center: f32 = 0.0,
        /// Full width in turns; 1 selects every hue.
        hue_width: f32 = 1.0,
        /// Full width of the soft edges, in turns.
        hue_soft: f32 = 0.0,
        /// Below 0.5 hardens the edge above the center, above 0.5 the one below.
        hue_symmetry: f32 = 0.5,
        saturation: Band = Band::default(),
        luminance: Band = Band::default(),
        red: Band = Band::default(),
        green: Band = Band::default(),
        blue: Band = Band::default(),
        /// 3D mode samples as `[luminance, saturation·cos(hue), saturation·sin(hue)]`.
        /// Everything between them is selected too.
        samples: Vec<[f32; 3]> = Vec::new(),
        /// More strokes of samples, which add to the 3D key or take away from it.
        strokes: Vec<KeyStroke> = Vec::new(),
        /// Fade over a longer distance the more colorful a stroke is, so that greys
        /// stay out. A softness of 0.2 is then what DaVinci Resolve starts with.
        adaptive: bool = false,
        /// Look the key up in a table of 256 steps, as DaVinci Resolve does. A sample
        /// fills the cell around it, from whose border the tolerances count.
        grid: bool = false,
        /// [`KeyShape`] has useful values for the next five.
        ///
        /// How far from the samples' hue and saturation a color is still fully
        /// selected in 3D mode, and over what distance the key then fades out.
        tolerance: f32 = 0.015,
        softness: f32 = 0.2,
        /// The same for luminance outside the range of the samples.
        luma_tolerance: f32 = 0.0,
        luma_softness: f32 = 0.22,
        /// 0 fades straight with luminance, 1 keeps more of the colors near the
        /// samples.
        luma_round: f32 = 0.0,
        finesse: MatteFinesse = MatteFinesse::default(),
    }
}

impl Qualifier {
    /// Where the hue range starts, is full, begins to fade and ends, seen from its
    /// center. An edge that hardens stays fully selected as far as before.
    pub fn hue_edges(&self) -> [f32; 4] {
        if self.hue_width >= 1.0 {
            // A full circle has no edges.
            return [-FAR, -FAR, FAR, FAR];
        }
        let soft = [1.0 - self.hue_symmetry, self.hue_symmetry]
            .map(|side| self.hue_soft * (2.0 * side).clamp(0.0, 1.0));
        let [below, above] = soft.map(|s| (self.hue_width - self.hue_soft + s) * 0.5);
        soft_edges([-below, above], soft)
    }
}

/// Distance of a convex outline from the origin, 0 inside.
fn distance_to_outline(hull: &[[f32; 2]]) -> f32 {
    let mut nearest = f32::INFINITY;
    let mut inside = hull.len() > 2;
    for (i, a) in hull.iter().enumerate() {
        let b = hull[(i + 1) % hull.len()];
        nearest = nearest.min(segment_distance([0.0; 2], *a, b));
        inside &= a[0] * b[1] - a[1] * b[0] >= 0.0;
    }
    if inside { 0.0 } else { nearest }
}

/// Starting points for a 3D key, after DaVinci Resolve's shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyShape {
    Flat,
    Soft,
    Tight,
    /// Luminance alone.
    Luma,
}

/// How a picked stroke changes a 3D key.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StrokeUse {
    /// Start over with it.
    #[default]
    Replace,
    Add,
    Subtract,
}

params! {
    /// Colors picked together for a 3D key.
    KeyStroke {
        samples: Vec<[f32; 3]> = Vec::new(),
        /// Take these colors out of the key.
        subtract: bool = false,
    }
}

/// Steps of DaVinci Resolve's tables per unit of blue and red difference, and of
/// luminance, whose table starts below black.
const KEY_STEPS: f32 = 128.0 * 0.9;
const KEY_LUMA_STEPS: f32 = 256.0 * 0.9;
const KEY_LUMA_START: f32 = 256.0 * 0.05;

/// The smallest convex outline around points, counterclockwise.
pub fn convex_hull(points: impl Iterator<Item = [f32; 2]>) -> Vec<[f32; 2]> {
    let mut p: Vec<_> = points.collect();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let right = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 0.0
    };
    let half = |points: &mut dyn Iterator<Item = [f32; 2]>| {
        let mut h: Vec<[f32; 2]> = Vec::new();
        for q in points {
            while h.len() > 1 && right(h[h.len() - 2], h[h.len() - 1], q) {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
        h
    };
    let mut hull = half(&mut p.iter().copied());
    hull.extend(half(&mut p.iter().rev().copied()));
    hull
}

impl Qualifier {
    /// The strokes of a 3D key that hold colors, and whether each is taken away.
    pub fn key_strokes(&self) -> impl Iterator<Item = (&[[f32; 3]], bool)> {
        let more = self.strokes.iter().map(|s| (&s.samples[..], s.subtract));
        std::iter::once((&self.samples[..], false))
            .chain(more)
            .filter(|s| !s.0.is_empty())
    }

    /// The outline of a stroke in blue and red difference, and its range of luminance.
    pub(crate) fn stroke_extent(&self, samples: &[[f32; 3]]) -> (Vec<[f32; 2]>, [f32; 2]) {
        let cell = |v: f32, steps: f32, start: f32| {
            let at = (v * steps + start).floor();
            [at, at + 1.0].map(|c| (c - start) / steps)
        };
        let mut corners = Vec::with_capacity(samples.len() * 4);
        let mut range = [f32::INFINITY, f32::NEG_INFINITY];
        for &[l, u, v] in samples {
            let ([low, high], us, vs) = if self.grid {
                (
                    cell(l, KEY_LUMA_STEPS, KEY_LUMA_START),
                    cell(u, KEY_STEPS, 0.0),
                    cell(v, KEY_STEPS, 0.0),
                )
            } else {
                ([l; 2], [u; 2], [v; 2])
            };
            range = [range[0].min(low), range[1].max(high)];
            corners.extend(us.iter().flat_map(|u| vs.map(|v| [*u, v])));
        }
        (convex_hull(corners.into_iter()), range)
    }

    /// Over what distance the key fades around a stroke with this outline.
    pub(crate) fn stroke_softness(&self, hull: &[[f32; 2]]) -> f32 {
        if !self.adaptive {
            return self.softness;
        }
        // Resolve's rule, from its distance between the outline and grey.
        let grey = distance_to_outline(hull) * KEY_STEPS;
        let steps = match self.grid {
            true if grey < 20.0 => 6.7 * (grey / 20.0).powf(1.5),
            true => 0.67 * (grey - 10.0),
            false => (0.67 * (grey - 10.6)).max(2.5),
        };
        steps / KEY_STEPS * self.softness / Self::default().softness
    }

    /// Steps per unit of the table in which the key is looked up, 0 for none, and up
    /// to which distance from a stroke its entries are full.
    pub(crate) fn key_table(&self) -> [f32; 2] {
        if !self.grid {
            return [0.0, self.tolerance];
        }
        // Resolve fills the ring around the tolerance as well, unless a key is tight.
        let ring = if self.adaptive { 1.0 } else { 0.0 };
        // A bit more, for rounding.
        [KEY_STEPS, self.tolerance + (ring + 0.01) / KEY_STEPS]
    }

    /// How far the key fades below a stroke that starts at `low`, if it fades over
    /// `above` on its other side. Resolve cuts the end of the fade to a whole step
    /// towards 0, which makes it a step longer here. Its fades of a single step are exact.
    pub(crate) fn luma_below(&self, low: f32, above: f32) -> f32 {
        let end = (low - above) * KEY_LUMA_STEPS + KEY_LUMA_START;
        let longer = self.grid && self.adaptive && end > 0.01;
        above + if longer { 1.0 / KEY_LUMA_STEPS } else { 0.0 }
    }

    /// Change the samples of a 3D key by a stroke.
    pub fn add_stroke(&mut self, samples: Vec<[f32; 3]>, how: StrokeUse) {
        if how == StrokeUse::Replace {
            let d = Self::default();
            let shape = |q: &Self| {
                let luma = [q.luma_tolerance, q.luma_softness, q.luma_round];
                ([q.tolerance, q.softness], luma, q.adaptive, q.grid)
            };
            if self.samples.is_empty() && self.strokes.is_empty() && shape(self) == shape(&d) {
                self.set_shape(KeyShape::Flat);
            }
            (self.samples, self.strokes) = (samples, Vec::new());
        } else {
            let subtract = how == StrokeUse::Subtract;
            self.strokes.push(KeyStroke { samples, subtract });
        }
    }

    pub fn set_shape(&mut self, shape: KeyShape) {
        let d = Self::default();
        self.adaptive = matches!(shape, KeyShape::Flat | KeyShape::Soft);
        self.grid = true;
        let (step, luma_step) = (1.0 / KEY_STEPS, 1.0 / KEY_LUMA_STEPS);
        let v = match shape {
            KeyShape::Flat => [step, d.softness, d.luma_tolerance, d.luma_softness, 0.0],
            KeyShape::Soft => [
                step,
                d.softness * 1.225,
                d.luma_tolerance,
                d.luma_softness,
                1.0,
            ],
            KeyShape::Tight => [0.0, step, 0.0, luma_step, 0.0],
            KeyShape::Luma => [4.0, d.softness, 0.0, luma_step, 0.0],
        };
        [
            self.tolerance,
            self.softness,
            self.luma_tolerance,
            self.luma_softness,
            self.luma_round,
        ] = v;
    }
}

params! {
    /// Cleanup of the qualifier's matte, in the order of the controls. Radii are
    /// fractions of image height.
    MatteFinesse {
        /// 0..1 evens out the picture that the key is made from, for noise and
        /// the blocks of strong compression, and keeps its edges. What the node shows
        /// stays sharp. Noise goes best with 0.1 to 0.3; more evens out larger patches
        /// but leaves more of the noise.
        pre_filter: f32 = 0.0,
        /// 0..1 evens out noise and keeps the edges that the picture has too.
        denoise: f32 = 0.0,
        /// Negative shrinks, positive grows.
        shrink_grow: f32 = 0.0,
        /// Negative removes specks up to this radius, positive closes holes and
        /// gaps. Larger shapes keep their size.
        open_close: f32 = 0.0,
        /// 0..2 weakens or strengthens the matte in dark, medium and bright parts of
        /// the picture; 1 is neutral.
        shadow: f32 = 1.0,
        midtone: f32 = 1.0,
        highlight: f32 = 1.0,
        black_clip: f32 = 0.0,
        white_clip: f32 = 1.0,
        /// 0..1 removes stray low values, quickly at first, and with larger values
        /// small specks too.
        clean_black: f32 = 0.0,
        /// 0..1 fills up high values, and with larger values small holes.
        clean_white: f32 = 0.0,
        blur: f32 = 0.0,
        /// 0..1 evens out the finished matte and takes over edges of the picture.
        post_filter: f32 = 0.0,
        /// 0..1 brings back sharp edges where the matte is softer than the picture,
        /// such as hair. Larger values look for edges farther away. This is what
        /// `post_filter` of an object or depth key does.
        edge_fit: f32 = 0.0,
        /// −1..1 moves the blurred edge inward or outward by clipping black or white.
        in_out: f32 = 0.0,
    }
}

impl MatteFinesse {
    /// The part of the range that cleaning black and white takes away.
    pub(crate) fn cleaning(&self) -> [f32; 2] {
        [self.clean_black, self.clean_white].map(|v| 0.6 * v.max(0.0).sqrt())
    }

    /// Leave out what needs neighbouring pixels.
    pub fn strip_spatial(&mut self) {
        // Clipping alone does the same to a single pixel.
        let [black, white] = self.cleaning();
        self.black_clip += (self.white_clip - self.black_clip) * black;
        self.white_clip -= (self.white_clip - self.black_clip) * white;
        *self = Self {
            shadow: self.shadow,
            midtone: self.midtone,
            highlight: self.highlight,
            black_clip: self.black_clip,
            white_clip: self.white_clip,
            in_out: self.in_out,
            ..Self::default()
        };
    }

    /// Whether the matte needs neighbouring pixels.
    pub fn is_spatial(&self) -> bool {
        self.blur > 0.0
            || self.denoise > 0.0
            || self.pre_filter > 0.0
            || self.post_filter > 0.0
            || self.edge_fit > 0.0
            || self.clean_black.max(self.clean_white) > 0.0
            || self.shrink_grow != 0.0
            || self.open_close != 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WindowMode {
    #[default]
    Add,
    Subtract,
    Intersect,
}

/// Outline of a power window in its own space, before the window transform.
/// The unit box spans −1..1; polygon points use the same units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", from = "SavedShape")]
pub enum WindowShape {
    /// Softness for the left, right, top and bottom edges.
    Linear {
        softness: [f32; 4],
    },
    Circle {
        softness: f32,
    },
    /// The edge reaches half of `softness` out from the line, and half of `inside` in.
    Polygon {
        points: Vec<[f32; 2]>,
        softness: f32,
        inside: f32,
    },
    /// Closed Bézier; each vertex is `[x, y, in_dx, in_dy, out_dx, out_dy]`.
    Curve {
        points: Vec<[f32; 6]>,
        softness: f32,
        inside: f32,
    },
    /// Full strength at the center line, fading along the window's −y axis.
    Gradient {
        softness: f32,
    },
}

/// A shape as it is written: `inside` may be left out where it equals `softness`.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
enum SavedShape {
    Linear {
        softness: [f32; 4],
    },
    Circle {
        softness: f32,
    },
    Polygon {
        points: Vec<[f32; 2]>,
        softness: f32,
        inside: Option<f32>,
    },
    Curve {
        points: Vec<[f32; 6]>,
        softness: f32,
        inside: Option<f32>,
    },
    Gradient {
        softness: f32,
    },
}

impl From<SavedShape> for WindowShape {
    fn from(shape: SavedShape) -> Self {
        match shape {
            SavedShape::Linear { softness } => Self::Linear { softness },
            SavedShape::Circle { softness } => Self::Circle { softness },
            SavedShape::Polygon {
                points,
                softness,
                inside,
            } => Self::Polygon {
                points,
                softness,
                inside: inside.unwrap_or(softness),
            },
            SavedShape::Curve {
                points,
                softness,
                inside,
            } => Self::Curve {
                points,
                softness,
                inside: inside.unwrap_or(softness),
            },
            SavedShape::Gradient { softness } => Self::Gradient { softness },
        }
    }
}

impl WindowShape {
    /// Part `t` of the way to another shape. Shapes that have nothing in common, such as
    /// outlines with different numbers of points, do not mix: the first one stays.
    pub fn toward(&self, other: &Self, t: f32) -> Self {
        fn mix<const N: usize>(a: &[[f32; N]], b: &[[f32; N]], t: f32) -> Vec<[f32; N]> {
            let point =
                |(a, b): (&[f32; N], &[f32; N])| std::array::from_fn(|k| math::mix(a[k], b[k], t));
            a.iter().zip(b).map(point).collect()
        }
        let m = |a: &f32, b: &f32| math::mix(*a, *b, t);
        match (self, other) {
            (Self::Linear { softness: a }, Self::Linear { softness: b }) => Self::Linear {
                softness: std::array::from_fn(|i| m(&a[i], &b[i])),
            },
            (Self::Circle { softness: a }, Self::Circle { softness: b }) => {
                Self::Circle { softness: m(a, b) }
            }
            (Self::Gradient { softness: a }, Self::Gradient { softness: b }) => {
                Self::Gradient { softness: m(a, b) }
            }
            (
                Self::Polygon {
                    points: a,
                    softness: s,
                    inside: i,
                },
                Self::Polygon {
                    points: b,
                    softness: s2,
                    inside: i2,
                },
            ) if a.len() == b.len() => Self::Polygon {
                points: mix(a, b, t),
                softness: m(s, s2),
                inside: m(i, i2),
            },
            (
                Self::Curve {
                    points: a,
                    softness: s,
                    inside: i,
                },
                Self::Curve {
                    points: b,
                    softness: s2,
                    inside: i2,
                },
            ) if a.len() == b.len() => Self::Curve {
                points: mix(a, b, t),
                softness: m(s, s2),
                inside: m(i, i2),
            },
            _ => self.clone(),
        }
    }

    /// Add a point to a drawn outline, part `t` of the way from point `i` to the next.
    /// The outline stays as it is.
    fn insert_point(&mut self, i: usize, t: f32) {
        match self {
            Self::Polygon { points, .. } if i < points.len() => {
                let (a, b) = (points[i], points[(i + 1) % points.len()]);
                points.insert(i + 1, [0, 1].map(|k| math::mix(a[k], b[k], t)));
            }
            Self::Curve { points, .. } if i < points.len() => {
                let next = (i + 1) % points.len();
                let (a, b) = (points[i], points[next]);
                // De Casteljau's way to split a curve in two.
                let mid = |a: [f32; 2], b: [f32; 2]| [0, 1].map(|k| math::mix(a[k], b[k], t));
                let ends = [[a[0], a[1]], [b[0], b[1]]];
                let (c, d) = ([a[0] + a[4], a[1] + a[5]], [b[0] + b[2], b[1] + b[3]]);
                let (p, q, r) = (mid(ends[0], c), mid(c, d), mid(d, ends[1]));
                let (u, v) = (mid(p, q), mid(q, r));
                let at = mid(u, v);
                (points[i][4], points[i][5]) = (p[0] - a[0], p[1] - a[1]);
                (points[next][2], points[next][3]) = (r[0] - b[0], r[1] - b[1]);
                let new = [
                    at[0],
                    at[1],
                    u[0] - at[0],
                    u[1] - at[1],
                    v[0] - at[0],
                    v[1] - at[1],
                ];
                points.insert(i + 1, new);
            }
            _ => {}
        }
    }

    /// Take a point out of a drawn outline, down to three.
    fn remove_point(&mut self, i: usize) {
        match self {
            Self::Polygon { points, .. } if points.len() > 3 && i < points.len() => {
                points.remove(i);
            }
            Self::Curve { points, .. } if points.len() > 3 && i < points.len() => {
                points.remove(i);
            }
            _ => {}
        }
    }

    /// The same outline as a curve, whose points can then be moved. Nothing for a curve
    /// and for a gradient, which has no outline. A curve is equally soft all round, so
    /// different sides of a rectangle get their average.
    pub fn as_curve(&self) -> Option<Self> {
        let corners = |points: &[[f32; 2]]| {
            let point = |p: &[f32; 2]| [p[0], p[1], 0.0, 0.0, 0.0, 0.0];
            points.iter().map(point).collect()
        };
        let (points, softness, inside) = match self {
            Self::Linear { softness } => {
                let mean = softness.iter().sum::<f32>() / 4.0;
                let unit = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
                (corners(&unit), mean, mean)
            }
            Self::Circle { softness } => {
                // Handles of this length keep within 0.03 percent of a circle.
                const K: f32 = 0.552_285;
                let points = [[1.0f32, 0.0f32], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
                    .map(|[x, y]| [x, y, K * y, -K * x, -K * y, K * x]);
                (points.to_vec(), *softness, *softness)
            }
            Self::Polygon {
                points,
                softness,
                inside,
            } => (corners(points), *softness, *inside),
            Self::Curve { .. } | Self::Gradient { .. } => return None,
        };
        Some(Self::Curve {
            points,
            softness,
            inside,
        })
    }
}

/// Movement of a window at one frame, relative to its untracked placement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackSample {
    pub frame: u32,
    pub dx: f32,
    pub dy: f32,
    pub scale: f32,
    /// Degrees.
    pub rotation: f32,
    /// How much the content became wider than high, and how much it leans, seen before
    /// the rotation.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub stretch: [f32; 2],
    /// Perspective: how much smaller the content gets per picture height to the right
    /// and down, seen before the rotation.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tilt: [f32; 2],
}

fn is_zero(v: &[f32; 2]) -> bool {
    *v == [0.0; 2]
}

impl TrackSample {
    /// A window that has not moved.
    pub fn still(frame: u32) -> Self {
        Self {
            frame,
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
            rotation: 0.0,
            stretch: [0.0; 2],
            tilt: [0.0; 2],
        }
    }

    /// From offsets to the untracked center to offsets to the tracked one, both in
    /// picture heights.
    pub fn plane(&self) -> Mat3 {
        let (sin, cos) = (self.rotation as f64).to_radians().sin_cos();
        // A stretch of 1 would flatten the window to a line.
        let [p, q] = self.stretch.map(f64::from);
        let k = 0.98 / p.hypot(q).max(0.98);
        let (p, q, s) = (p * k, q * k, self.scale as f64);
        let turn = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
        let shape = [
            [s * (1.0 + p), s * q, 0.0],
            [s * q, s * (1.0 - p), 0.0],
            [self.tilt[0] as f64, self.tilt[1] as f64, 1.0],
        ];
        mul(&turn, &shape)
    }

    /// The sample with this plane, which must leave the center in place. `None` for
    /// planes seen from the side or from behind.
    pub fn from_plane(frame: u32, [dx, dy]: [f32; 2], m: &Mat3) -> Option<Self> {
        let turn = (m[1][0] - m[0][1]).atan2(m[0][0] + m[1][1]);
        let (sin, cos) = turn.sin_cos();
        let xx = cos * m[0][0] + sin * m[1][0];
        let xy = cos * m[0][1] + sin * m[1][1];
        let yy = cos * m[1][1] - sin * m[0][1];
        let scale = (xx + yy) * 0.5;
        let stretch = [(xx - yy) * 0.5 / scale, xy / scale];
        let fine = scale > 0.0 && stretch[0].hypot(stretch[1]) < 0.95;
        fine.then(|| Self {
            frame,
            dx,
            dy,
            scale: scale as f32,
            rotation: turn.to_degrees() as f32,
            stretch: stretch.map(|v| v as f32),
            tilt: [m[2][0] as f32, m[2][1] as f32],
        })
    }
}

/// Where a window is at one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    /// Fractions of the picture's width and height.
    pub center: [f32; 2],
    /// Half extents in picture heights.
    pub size: [f32; 2],
    /// Degrees, clockwise.
    pub rotation: f32,
    /// From offsets along the window's own axes to offsets from the center in the
    /// picture, both in picture heights. Only for windows seen in perspective; others
    /// are just turned.
    pub plane: Option<Mat3>,
}

impl Placed {
    /// What `plane` says, for any window.
    pub fn matrix(&self) -> Mat3 {
        self.plane.unwrap_or_else(|| {
            let (sin, cos) = (self.rotation as f64).to_radians().sin_cos();
            [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
        })
    }

    /// A position in the window's space of −1..1 as an offset from the center in the
    /// picture, in picture heights.
    pub fn outward(&self, p: [f32; 2]) -> [f32; 2] {
        let at = [0, 1].map(|k| (p[k] * self.size[k]) as f64);
        let [x, y, w] = mul_vec(&self.matrix(), [at[0], at[1], 1.0]);
        // What lies behind the horizon is far away instead.
        [x, y].map(|v| (v / w.max(0.02)) as f32)
    }

    /// The other way. `None` behind the horizon.
    pub fn inward(&self, [x, y]: [f32; 2]) -> Option<[f32; 2]> {
        let [u, v, w] = mul_vec(&inverse(&self.matrix()), [x as f64, y as f64, 1.0]);
        let at = [u, v].map(|v| (v / w) as f32);
        (w > 1e-6).then(|| [at[0] / self.size[0], at[1] / self.size[1]])
    }
}

params! {
    /// A power window, limiting the node to an area. Positions are fractions of
    /// image width and height. `shape` is one of `{"kind":"circle","softness":s}`,
    /// `{"kind":"linear","softness":[left,right,top,bottom]}`,
    /// `{"kind":"polygon","points":[[x,y],…],"softness":s}`,
    /// `{"kind":"curve","points":[[x,y,in_dx,in_dy,out_dx,out_dy],…],"softness":s}`
    /// or `{"kind":"gradient","softness":s}`, with points spanning −1..1. Softness is
    /// the width of the edge, half of it on each side of the line. A polygon and a curve
    /// take `"inside":s` too, for an edge that reaches in by another width than out.
    Window {
        enabled: bool = true,
        name: String = String::new(),
        shape: WindowShape = WindowShape::Circle { softness: 0.15 },
        center: [f32; 2] = [0.5, 0.5],
        /// Half extents as fractions of image height.
        size: [f32; 2] = [0.25, 0.25],
        /// Degrees, clockwise.
        rotation: f32 = 0.0,
        opacity: f32 = 1.0,
        invert: bool = false,
        /// `add`, `subtract` or `intersect`, applied in list order. Where soft
        /// edges meet, the change from one window to the next is rounded off.
        mode: WindowMode = WindowMode::Add,
        track: Vec<TrackSample> = Vec::new(),
        /// The window's shape and place at some frames. Between them it changes evenly.
        /// `track` moves it on top of that. Changing a window that has poses, as it is
        /// at a frame, gives it a pose there.
        poses: Vec<WindowPose> = Vec::new(),
    }
}

/// How a window is at one frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowPose {
    pub frame: u32,
    pub shape: WindowShape,
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub rotation: f32,
    pub opacity: f32,
}

/// A closed Bézier outline as straight lines that stay within a quarter of a pixel of
/// it. `scale`: pixels per unit.
pub fn curve_lines(points: &[[f32; 6]], scale: [f32; 2]) -> Vec<[f32; 2]> {
    const WITHIN: f32 = 0.25;
    const MAX_LINES: f32 = 256.0;
    let n = points.len();
    if n < 2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let (a, b) = (points[i], points[(i + 1) % n]);
        let corners: [[f32; 2]; 4] = [
            [a[0], a[1]],
            [a[0] + a[4], a[1] + a[5]],
            [b[0] + b[2], b[1] + b[3]],
            [b[0], b[1]],
        ];
        let [p, c, d, q] = corners.map(|c| [c[0] * scale[0], c[1] * scale[1]]);
        let straight = segment_distance(c, p, q).max(segment_distance(d, p, q)) < WITHIN;
        // A line over 1/n of the curve is off by at most 1/8n² of its largest second
        // derivative, which is 6 times the larger bend of its corners.
        let bend = |i: usize| {
            let of = |k: usize| corners[i][k] - 2.0 * corners[i + 1][k] + corners[i + 2][k];
            (of(0) * scale[0]).hypot(of(1) * scale[1])
        };
        let lines = if straight {
            1
        } else {
            let lines = (0.75 * bend(0).max(bend(1)) / WITHIN).sqrt().ceil();
            lines.clamp(1.0, MAX_LINES) as usize
        };
        for s in 0..lines {
            let t = s as f32 / lines as f32;
            let u = 1.0 - t;
            let share = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
            out.push(std::array::from_fn(|k| {
                (0..4).map(|c| share[c] * corners[c][k]).sum()
            }));
        }
    }
    out
}

impl Window {
    /// The window as its poses have it at a frame. `None` without poses.
    pub fn pose_at(&self, frame: u32) -> Option<WindowPose> {
        let i = self.poses.partition_point(|p| p.frame <= frame);
        let after = self.poses.get(i);
        let before = i.checked_sub(1).map(|j| &self.poses[j]);
        let (Some(a), Some(b)) = (before, after) else {
            return before.or(after).cloned();
        };
        let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
        let two = |a: [f32; 2], b: [f32; 2]| [0, 1].map(|k| math::mix(a[k], b[k], t));
        // The short way round.
        let turn = (b.rotation - a.rotation + 180.0).rem_euclid(360.0) - 180.0;
        Some(WindowPose {
            frame,
            shape: a.shape.toward(&b.shape, t),
            center: two(a.center, b.center),
            size: two(a.size, b.size),
            rotation: a.rotation + turn * t,
            opacity: math::mix(a.opacity, b.opacity, t),
        })
    }

    /// Put the window where its poses have it at a frame.
    pub fn pose(&mut self, frame: u32) {
        if let Some(p) = self.pose_at(frame) {
            self.shape = p.shape;
            (self.center, self.size) = (p.center, p.size);
            (self.rotation, self.opacity) = (p.rotation, p.opacity);
        }
    }

    /// The window as it is now, for one frame.
    fn present(&self, frame: u32) -> WindowPose {
        WindowPose {
            frame,
            shape: self.shape.clone(),
            center: self.center,
            size: self.size,
            rotation: self.rotation,
            opacity: self.opacity,
        }
    }

    /// Keep the window as it is now for a frame.
    pub fn keep_pose(&mut self, frame: u32) {
        let pose = self.present(frame);
        match self.poses.binary_search_by_key(&frame, |p| p.frame) {
            Ok(i) => self.poses[i] = pose,
            Err(i) => self.poses.insert(i, pose),
        }
    }

    /// Whether shape and place are the same as those of another window.
    pub(crate) fn stands_like(&self, other: &Self) -> bool {
        self.present(0) == other.present(0)
    }

    /// Change the shape, in all poses alike.
    fn reshape(&mut self, change: impl Fn(&mut WindowShape)) {
        change(&mut self.shape);
        self.poses.iter_mut().for_each(|p| change(&mut p.shape));
    }

    /// Turn the outline into a curve, whose points can then be moved.
    pub fn to_curve(&mut self) {
        self.reshape(|s| {
            if let Some(curve) = s.as_curve() {
                *s = curve;
            }
        });
    }

    /// Add a point to a drawn outline, part `t` of the way from point `i` to the next.
    pub fn insert_point(&mut self, i: usize, t: f32) {
        self.reshape(|s| s.insert_point(i, t));
    }

    /// Take a point out of a drawn outline, which keeps at least three.
    pub fn remove_point(&mut self, i: usize) {
        self.reshape(|s| s.remove_point(i));
    }

    /// Placement at a frame, with tracking applied.
    pub fn placed(&self, frame: u32) -> Placed {
        let t = self.track_at(frame).unwrap_or(TrackSample::still(frame));
        let flat = t.stretch == [0.0; 2] && t.tilt == [0.0; 2] || t.scale < 1e-5;
        Placed {
            center: [self.center[0] + t.dx, self.center[1] + t.dy],
            size: self.size.map(|s| s * t.scale),
            rotation: self.rotation + t.rotation,
            plane: (!flat).then(|| {
                // The scale is part of the size already.
                let (sin, cos) = (self.rotation as f64).to_radians().sin_cos();
                let k = 1.0 / t.scale as f64;
                let own = [
                    [cos * k, -sin * k, 0.0],
                    [sin * k, cos * k, 0.0],
                    [0.0, 0.0, 1.0],
                ];
                mul(&t.plane(), &own)
            }),
        }
    }

    /// The tracked movement at a frame, between samples by interpolation.
    pub fn track_at(&self, frame: u32) -> Option<TrackSample> {
        let i = self.track.partition_point(|s| s.frame <= frame);
        let after = self.track.get(i);
        let before = i.checked_sub(1).map(|j| &self.track[j]);
        match (before, after) {
            (Some(a), Some(b)) => {
                let t = (frame - a.frame) as f32 / (b.frame - a.frame) as f32;
                let m = |x: f32, y: f32| x + (y - x) * t;
                Some(TrackSample {
                    frame,
                    dx: m(a.dx, b.dx),
                    dy: m(a.dy, b.dy),
                    scale: m(a.scale, b.scale),
                    rotation: m(a.rotation, b.rotation),
                    stretch: [0, 1].map(|k| m(a.stretch[k], b.stretch[k])),
                    tilt: [0, 1].map(|k| m(a.tilt[k], b.tilt[k])),
                })
            }
            (Some(s), None) | (None, Some(s)) => Some(*s),
            (None, None) => None,
        }
    }
}

/// A place in a frame that is on the object, or that must stay off it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectPoint {
    /// Fractions of the source frame's width and height.
    pub x: f32,
    pub y: f32,
    #[serde(default)]
    pub exclude: bool,
}

params! {
    /// Limits the node to an object that was recognised in the picture. Frames
    /// without an outline of the object are left as they are.
    ObjectMask {
        enabled: bool = true,
        /// Names the outlines; set by selecting an object. Empty for none.
        mask: String = String::new(),
        /// Select and follow with a larger network, which outlines more things correctly
        /// and takes longer. Outlines that are there already stay as they are.
        better: bool = false,
        /// Find hair and other fine edges with a neural network.
        hair: bool = false,
        /// The points the object was selected with.
        points: Vec<ObjectPoint> = Vec::new(),
        /// The frame that `points` belong to.
        frame: u32 = 0,
        invert: bool = false,
        /// Fraction of image height; positive grows the object.
        shrink_grow: f32 = 0.0,
        /// Edge softness as a fraction of image height.
        blur: f32 = 0.0,
        /// 0..1 fits the edge to the picture, such as hair. Larger values look for
        /// edges farther away.
        post_filter: f32 = 0.0,
    }
}

impl ObjectMask {
    pub fn is_active(&self) -> bool {
        self.enabled && !self.mask.is_empty()
    }
}

params! {
    /// Limits the node to things at a distance from the camera. Needs the clip's
    /// depth map; frames without one are left as they are. Distances run from 0,
    /// the farthest thing in the picture, to 1, the nearest.
    DepthKey {
        enabled: bool = false,
        low: f32 = 0.5,
        high: f32 = 1.0,
        /// How gradually the selection fades below `low`.
        low_soft: f32 = 0.25,
        /// How gradually the selection fades above `high`.
        high_soft: f32 = 0.25,
        invert: bool = false,
        /// Fraction of image height; positive grows the selection.
        shrink_grow: f32 = 0.0,
        /// Edge softness as a fraction of image height.
        blur: f32 = 0.0,
        /// 0..1 fits the edge to the picture, such as hair. Larger values look for
        /// edges farther away.
        post_filter: f32 = 0.0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LightKind {
    /// Shines on everything from one side.
    #[default]
    Sun,
    /// Shines from a place in the scene and fades with distance.
    Lamp,
}

params! {
    /// Adds a light to the scene, which falls on surfaces according to their
    /// shape. Needs the clip's depth map; frames without one are left as they
    /// are. It casts no shadows.
    Relight {
        enabled: bool = false,
        /// `sun` shines from a direction, `lamp` from a place.
        kind: LightKind = LightKind::Sun,
        /// Where the light is, as fractions of the picture. A sun shines from
        /// there towards the middle.
        position: [f32; 2] = [0.2, 0.2],
        /// Towards the camera: 0 at the farthest thing, 1 at the nearest. A lamp
        /// behind a person lights their edge.
        height: f32 = 1.5,
        color: [f32; 3] = [1.0; 3],
        strength: f32 = 1.0,
        /// How much of the light that is already there remains.
        ambient: f32 = 0.6,
        /// Distance at which a lamp has half its strength, in picture heights.
        reach: f32 = 0.5,
        /// Highlights on surfaces that face the light.
        shine: f32 = 0.0,
        /// How deep the scene is, in picture heights.
        relief: f32 = 0.4,
        /// Evens out small shapes, as a fraction of image height.
        smoothness: f32 = 0.01,
    }
}

/// The part of a matte picture that forms the key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatteChannel {
    #[default]
    Luma,
    Red,
    Green,
    Blue,
    Alpha,
}

params! {
    /// Limits the node with a matte from another file, such as a rendered
    /// alpha or a hand-drawn mask. It is framed like the clip. A matte shorter
    /// than the clip holds its last frame.
    ExternalMatte {
        enabled: bool = true,
        /// The picture or video to read. Empty for none.
        path: String = String::new(),
        /// Layer or single channel of an OpenEXR file, such as `beauty` or
        /// `mask.hero`. Empty for the main picture.
        layer: String = String::new(),
        channel: MatteChannel = MatteChannel::Luma,
        invert: bool = false,
        /// Frames by which the matte starts later than the clip.
        delay: i32 = 0,
    }
}

/// A picture that mattes are read from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct MatteFile {
    pub path: String,
    pub layer: String,
}

impl std::fmt::Display for MatteFile {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.path)?;
        match self.layer.as_str() {
            "" => Ok(()),
            l => write!(f, " ({l})"),
        }
    }
}

impl ExternalMatte {
    pub fn file(&self) -> MatteFile {
        MatteFile {
            path: self.path.clone(),
            layer: self.layer.clone(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled && !self.path.is_empty()
    }
}

params! {
    /// Moves the picture within the node, before its tools. With a window it
    /// covers one part of the picture with another.
    NodeSizing {
        /// Fractions of the frame.
        pan: f32 = 0.0,
        tilt: f32 = 0.0,
        /// Neutral 1.
        zoom: f32 = 1.0,
        /// Degrees, clockwise.
        rotation: f32 = 0.0,
        flip_x: bool = false,
        flip_y: bool = false,
    }
}

params! {
    /// The node's key: how strongly the correction applies at each pixel. Windows,
    /// the qualifier and the key of a connected node limit each other, or add to the
    /// selection. Gain and offset come before an inversion.
    KeyOutput {
        gain: f32 = 1.0,
        offset: f32 = 0.0,
        invert: bool = false,
        /// The key of the connected node.
        input_gain: f32 = 1.0,
        input_offset: f32 = 0.0,
        input_invert: bool = false,
        /// Add it to the selection instead of limiting that.
        input_adds: bool = false,
        /// The qualifier. Its own `invert` turns it around.
        qualifier_gain: f32 = 1.0,
        qualifier_offset: f32 = 0.0,
        qualifier_adds: bool = false,
    }
}

params! {
    /// Blur and sharpening. Radii are fractions of image height.
    BlurSharpen {
        blur: [f32; 3] = [0.0; 3],
        /// 0..4.
        sharpen: f32 = 0.0,
        sharpen_radius: f32 = 0.0015,
        /// 0..1 share of the sharpened detail that is kept. Below 1 it softens
        /// into a haze that still has sharp edges, the mist of DaVinci Resolve.
        sharpen_mix: f32 = 1.0,
        /// Differences below this level are left alone.
        coring: f32 = 0.0,
        /// Sharpen only edges where the level changes by at least about this much, 0..1.
        /// Grain, noise and flat areas stay as they are. 0 sharpens everything.
        sharpen_edges: f32 = 0.0,
    }
}

impl BlurSharpen {
    /// How much of the detail to add, or to take away if negative.
    pub fn detail(&self) -> Option<f32> {
        let amount = self.sharpen_mix * (1.0 + self.sharpen) - 1.0;
        (amount != 0.0).then_some(amount)
    }
}

params! {
    /// Noise reduction. The temporal part averages neighbouring frames along the
    /// motion in the picture and comes first; it keeps detail that the
    /// edge-preserving spatial part would soften. Stills have no neighbours.
    NoiseReduction {
        /// 0..5 frames to use on each side.
        temporal_frames: u32 = 0,
        /// 0..1 difference that still counts as noise between frames.
        temporal_luma: f32 = 0.5,
        /// 0..1.
        temporal_chroma: f32 = 0.5,
        /// Follow moving content. Without it, only still areas are cleaned.
        temporal_motion: bool = true,
        /// 0..1.
        luma: f32 = 0.0,
        /// 0..1.
        chroma: f32 = 0.0,
        /// 1..5 wavelet scales.
        radius: u32 = 3,
        /// 0..1 noise to remove with a neural network, before the spatial part: about
        /// 0.15 for light and 0.4 for strong noise. How the noise depends on brightness
        /// is measured. Needs a GPU and a model file.
        ai: f32 = 0.0,
        /// The network that also looks at two frames on each side, instead of the
        /// temporal part. Off, one that sees single frames, takes several times as long,
        /// and can follow the temporal part. Stills always use that one.
        ai_fast: bool = true,
        blend: f32 = 1.0,
    }
}

params! {
    /// Repairs what went wrong before grading.
    Repair {
        /// 0..0.05. Turns the bands that rounding left in skies and on walls back into
        /// gradients: the height of the steps between them, in the node's color space.
        /// One step of 8 bits is 0.004 in a display space and about half of that in a
        /// log one; compression needs two or three times as much. No pixel moves by
        /// more than half a step, and grain and texture are left alone.
        bands: f32 = 0.0,
        /// Removes dirt, scratches and dropouts that appear in a single frame, by
        /// comparing it with its neighbours along the motion in the picture.
        /// 0..1. Higher finds fainter dirt, and at some point fine detail.
        dirt: f32 = 0.0,
        /// 0..1. Evens out light that changes from frame to frame, in the whole
        /// picture or in parts of it. Slow changes stay.
        flicker: f32 = 0.0,
    }
}

params! {
    /// Takes back what a camera's automatic exposure and white balance did during a shot,
    /// before the node's other tools. It has to be measured first.
    SteadyLight {
        /// 0..1, how much of the change in brightness goes.
        exposure: f32 = 1.0,
        /// 0..1, how much of the change in color goes.
        color: f32 = 1.0,
        /// The first frame that was measured.
        from: u32 = 0,
        /// How much brighter red, green and blue are on it and the frames after it than on
        /// the frame that the others are matched to, in stops.
        stops: Vec<[f32; 3]> = Vec::new(),
    }
}

impl SteadyLight {
    /// Factors for red, green and blue at a frame. Frames that were not measured are taken
    /// to be like the nearest that was.
    pub fn factors(&self, frame: u32) -> [f32; 3] {
        let last = self.stops.len().saturating_sub(1);
        let at = (frame.saturating_sub(self.from) as usize).min(last);
        let Some(stops) = self.stops.get(at) else {
            return [1.0; 3];
        };
        // Green stands for brightness, as in a camera's white balance.
        let all = stops[1];
        stops.map(|s| (-(all * self.exposure + (s - all) * self.color)).exp2())
    }
}

params! {
    /// A light, for [`Adaptation`].
    Illuminant {
        /// `d65`, `a` and the CIE's other lights by name, `temperature` or `xy`.
        light: LightSource = LightSource::D65,
        /// Of `temperature`.
        kelvin: f32 = 6500.0,
        /// Of `temperature`: toward magenta, or green if negative.
        tint: f32 = 0.0,
        /// CIE 1931 chromaticity of `xy`.
        xy: [f32; 2] = [0.3127, 0.3290],
    }
}

impl Illuminant {
    pub fn chromaticity(&self) -> [f64; 2] {
        self.light.xy().unwrap_or_else(|| match self.light {
            LightSource::Xy => self.xy.map(|v| f64::from(v).clamp(0.01, 0.9)),
            _ => light::black_body(self.kelvin.into(), self.tint.into()),
        })
    }
}

params! {
    /// Turns the colors that things have under one light into those under another, the
    /// way eyes adapt, before the node's other tools. Temperature and tint do the same by
    /// eye; this is for known lights.
    Adaptation {
        /// `cat02`, `cat16`, `bradford`, `cmccat2000`, `von-kries` or `xyz-scale`. Greys
        /// come out the same with each.
        method: CatMethod = CatMethod::Cat02,
        /// What looked white: the light on the scene, or a screen's white.
        from: Illuminant = Illuminant::default(),
        /// What it becomes.
        to: Illuminant = Illuminant::default(),
    }
}

params! {
    /// Strengthens or softens the structure of areas within a range of brightness,
    /// far more than `midtone_detail`. All channels change by the same. High amounts
    /// leave halos at edges.
    ContrastPop {
        /// −1..1. At 1 structure stands out up to six times as much, for looks that are
        /// meant to be harsh; 0.2 is already plain to see. At −1 it is gone.
        amount: f32 = 0.0,
        /// Up to how large structure is, as a fraction of the picture's longer side.
        size: f32 = 0.042,
        /// 0..1 brightness where the range starts; 0 includes black.
        low: f32 = 0.3,
        /// 0..1 where it ends; 1 includes white.
        high: f32 = 0.7,
        /// 0..1 how gently it fades beyond them; 1 reaches as far as black and white.
        softness: f32 = 0.5,
    }
}

impl ContrastPop {
    /// What is added of the difference between a pixel and its area.
    pub fn gain(&self) -> f32 {
        self.amount * if self.amount > 0.0 { 5.0 } else { 1.0 }
    }
}

params! {
    /// Makes texture stronger or weaker, one size at a time, and leaves edges as they
    /// are: skin gets smoother without looking blurred, and stone rougher without
    /// halos. The six sizes are fractions of the picture, each twice the one before.
    /// −1 takes a size away, 1 makes it up to four times as strong.
    Texture {
        /// 0..1 how much contrast still counts as texture; more is an edge. Half of it
        /// is the difference in the node's color space.
        strength: f32 = 0.2,
        /// Pores and grain: about 1 pixel in HD.
        tiny: f32 = 0.0,
        /// Blemishes, hair: 2 pixels in HD.
        fine: f32 = 0.0,
        /// Wrinkles, leaves: 4 pixels in HD.
        small: f32 = 0.0,
        /// 8 pixels in HD.
        medium: f32 = 0.0,
        /// 16 pixels in HD.
        coarse: f32 = 0.0,
        /// Shading of faces and objects: 32 pixels in HD.
        rough: f32 = 0.0,
        /// 0..1 how much of it shows in the shadows,
        shadows: f32 = 1.0,
        midtones: f32 = 1.0,
        highlights: f32 = 1.0,
        /// 0..1 brightness where the midtones begin
        low: f32 = 0.3,
        /// and where they end.
        high: f32 = 0.7,
        /// The sizes above change only brightness, and `color` changes colors, such as
        /// blotches of skin or color noise.
        apart: bool = false,
        /// Like `strength`, for differences in color.
        color_strength: f32 = 0.1,
        /// The same six sizes, from tiny to rough.
        color: [f32; 6] = [0.0; 6],
    }
}

impl Texture {
    /// The sizes from the smallest to the largest.
    pub fn sizes(&self) -> [f32; 6] {
        [
            self.tiny,
            self.fine,
            self.small,
            self.medium,
            self.coarse,
            self.rough,
        ]
    }

    pub fn is_active(&self) -> bool {
        let used = |strength: f32, sizes: [f32; 6]| strength > 0.0 && sizes != [0.0; 6];
        (used(self.strength, self.sizes()) || self.apart && used(self.color_strength, self.color))
            && [self.shadows, self.midtones, self.highlights]
                .iter()
                .any(|&v| v > 0.0)
    }
}

params! {
    /// Highlight bloom in linear light; a red-orange tint gives halation.
    Glow {
        amount: f32 = 0.0,
        /// Stops above mid grey where the glow starts.
        threshold: f32 = 2.0,
        radius: f32 = 0.02,
        tint: [f32; 3] = [1.0, 1.0, 1.0],
    }
}

params! {
    /// Rays that stream out of bright places, as sunlight does through haze, clouds or
    /// a window. They are added in linear light.
    Rays {
        /// Brightness of the rays. The longer they are, the more a light spreads.
        amount: f32 = 0.0,
        /// Stops above mid grey from which on something sends out rays.
        threshold: f32 = 2.0,
        /// Where the rays come from, as fractions of the picture. It may lie outside.
        position: [f32; 2] = [0.5, 0.0],
        /// The rays come from the middle of the node's first window instead, and move with
        /// its track.
        follow_window: bool = false,
        /// All rays go the same way, by `angle`, instead of away from `position`.
        parallel: bool = false,
        /// Degrees: 0 falls straight down, 90 to the left and -90 to the right.
        angle: f32 = 0.0,
        /// In picture heights.
        length: f32 = 0.7,
        /// 0..1, the part of their length over which rays fade out. At 0 they keep the
        /// shape of their source to the end.
        fade: f32 = 0.5,
        /// Blurs the rays, as a fraction of the picture's height.
        soften: f32 = 0.004,
        tint: [f32; 3] = [1.0, 1.0, 1.0],
        /// Only what the node's key selects sends out rays, and these fall on the whole
        /// picture. Without it, rays end where the key does.
        from_key: bool = false,
        /// 0..1, splits the light into single beams that come and go.
        shimmer: f32 = 0.0,
        /// Width of the beams: a part of the full circle, or of the picture's height if
        /// they are parallel.
        shimmer_size: f32 = 0.01,
        /// 0..1, how uneven the haze is that the rays light up.
        haze: f32 = 0.0,
        /// Size of clouds in the haze, as a fraction of the picture's height.
        haze_size: f32 = 0.3,
        /// How often beams and haze change in 24 frames.
        speed: f32 = 0.3,
    }
}

params! {
    /// Stars around bright lights, as light makes them that bends around the blades of a
    /// small iris. They are worked out from the shape of the iris and the wavelengths of
    /// light, and added in linear light. Each straight blade makes an arm to both
    /// sides, so an odd number of blades makes twice as many arms.
    Starburst {
        /// Light in a star, as a multiple of what its source sends out. A star is spread
        /// over a wide area, so small lights need a lot.
        amount: f32 = 0.0,
        /// Stops above mid grey from which on something makes a star.
        threshold: f32 = 2.0,
        /// From the middle to where the arms end, in picture heights.
        length: f32 = 0.45,
        /// Width of the arms, as a fraction of the picture's height. A smaller iris makes
        /// them wider.
        width: f32 = 0.006,
        /// 0..1, how much the faint parts far from the light are lifted. At 0 they are as
        /// faint as in nature, which takes lights that are not clipped.
        faint: f32 = 0.5,
        /// Blades of the iris.
        blades: u32 = 6,
        /// -1..1; above 0 the blades are curved outward, and at 1 the iris is round.
        /// Below 0 they are curved inward.
        curvature: f32 = 0.0,
        /// Turns the iris clockwise, in degrees.
        rotation: f32 = 0.0,
        /// Height of the iris relative to its width. A tall one makes a wide star.
        oval: f32 = 1.0,
        /// 0..1, how much the colors of light are bent by their own amounts, red the
        /// most.
        rainbow: f32 = 1.0,
        tint: [f32; 3] = [1.0, 1.0, 1.0],
        /// Only what the node's key selects gets stars, and these fall on the whole
        /// picture. Without it, stars end where the key does.
        from_key: bool = false,
    }
}

params! {
    /// One pair of surfaces in the lens that the picture is reflected by.
    Reflection {
        /// Size of the reflection relative to the picture, around the middle of the
        /// lens. Above 0 it is upside down: at 1 it lies opposite of its light, and
        /// towards 0 it shrinks into the middle. At -1 it lies on its light.
        position: f32 = 1.0,
        brightness: f32 = 0.5,
        /// Radius of the discs that lights turn into, as a fraction of the picture's
        /// height.
        blur: f32 = 0.02,
        /// Blurred evenly, without the shape of the iris.
        soft: bool = false,
        /// How far it is drawn out to both sides, in picture heights.
        stretch: f32 = 0.0,
        /// 0..1, the part of `stretch` over which it fades out.
        fade: f32 = 1.0,
        /// What the coating of the lens leaves of the light.
        color: [f32; 3] = [1.0, 1.0, 1.0],
        /// -1..1, how far its colors lie apart.
        rainbow: f32 = 0.0,
    }
}

params! {
    /// Bright parts of the picture once more, as the lenses reflect them: scaled around
    /// the middle of the lens, out of focus, and added in linear light. A lens flare
    /// belongs to one light, while these follow everything that is bright.
    Reflections {
        amount: f32 = 0.0,
        /// Stops above mid grey from which on something is reflected.
        threshold: f32 = 2.0,
        /// Middle of the lens, as fractions of the picture.
        center: [f32; 2] = [0.5, 0.5],
        /// Blurs all of them more or less.
        defocus: f32 = 1.0,
        /// Their width against their height, such as 2 for an anamorphic lens.
        anamorphic: f32 = 1.0,
        /// Blades of the iris, which give the discs corners. Below 3 it is round.
        blades: u32 = 6,
        /// Turns the corners clockwise, in degrees.
        rotation: f32 = 0.0,
        tint: [f32; 3] = [1.0, 1.0, 1.0],
        /// Only what the node's key selects is reflected, and that over the whole
        /// picture. Without it, reflections end where the key does.
        from_key: bool = false,
        /// Up to 8.
        elements: Vec<Reflection> = Reflections::looks()[0].1.clone(),
    }
}

impl Reflections {
    pub const MAX_ELEMENTS: usize = 8;

    /// Elements to start from.
    pub fn looks() -> [(&'static str, Vec<Reflection>); 5] {
        let at = |position, brightness, blur, color| Reflection {
            position,
            brightness,
            blur,
            color,
            ..Reflection::default()
        };
        let soft = |r: Reflection| Reflection { soft: true, ..r };
        let long = |stretch, r: Reflection| Reflection { stretch, ..r };
        let split = |rainbow, r: Reflection| Reflection { rainbow, ..r };
        [
            (
                "Classic",
                vec![
                    at(1.0, 0.35, 0.02, [0.8, 0.9, 1.0]),
                    at(0.45, 0.5, 0.035, [1.0, 0.75, 0.5]),
                    at(-0.4, 0.3, 0.015, [0.6, 1.0, 0.75]),
                    soft(at(1.7, 0.3, 0.1, [0.7, 0.5, 1.0])),
                ],
            ),
            ("Mirror", vec![at(1.0, 0.5, 0.0, [1.0; 3])]),
            (
                "Discs",
                vec![
                    at(0.7, 0.5, 0.06, [1.0, 0.8, 0.6]),
                    at(1.25, 0.4, 0.09, [0.6, 0.8, 1.0]),
                    at(-0.6, 0.4, 0.045, [0.8, 1.0, 0.8]),
                ],
            ),
            (
                "Streaks",
                vec![
                    long(1.2, at(-1.0, 3.0, 0.002, [0.25, 0.5, 1.0])),
                    long(0.5, at(1.0, 1.0, 0.006, [0.4, 0.6, 1.0])),
                    at(0.5, 0.3, 0.02, [0.6, 0.8, 1.0]),
                ],
            ),
            (
                "Prism",
                vec![
                    split(1.0, at(1.15, 0.5, 0.008, [1.0; 3])),
                    split(-0.8, at(0.6, 0.5, 0.012, [1.0; 3])),
                    split(1.0, soft(at(-1.6, 0.4, 0.02, [1.0; 3]))),
                ],
            ),
        ]
    }
}

/// The outline of a reflection between the lenses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GhostShape {
    #[default]
    Disc,
    /// The opening of the aperture, with the flare's `blades`.
    Blades,
    /// A ring of fine rays.
    Corona,
}

params! {
    /// One reflection between the lenses.
    Ghost {
        shape: GhostShape = GhostShape::Disc,
        /// Along the line from the light, at 0, through the middle of the lens, at 1.
        position: f32 = 2.0,
        /// Radius as a fraction of the picture's height.
        size: f32 = 0.1,
        color: [f32; 3] = [1.0; 3],
        /// Brightness of its middle, and of its edge.
        middle: f32 = 0.03,
        edge: f32 = 0.06,
        /// 0..1 of the radius over which it fades out.
        softness: f32 = 0.15,
        /// -1..1, how far its colors lie apart.
        rainbow: f32 = 0.0,
        /// -1..1, cut by a second disc that lies this far to one side.
        cut: f32 = 0.0,
    }
}

params! {
    /// The reflections and glare of a light in a lens, in linear light: a white with a
    /// brightness of 1 is as bright as paper in the sun.
    Flare {
        amount: f32 = 0.0,
        /// Where the light is, as fractions of the picture. It may lie outside.
        position: [f32; 2] = [0.25, 0.25],
        /// The light is in the middle of the node's first window instead, and moves with
        /// its track. The flare then falls on the whole picture, not only on the window.
        follow_window: bool = false,
        /// Brightness and color of the picture at the light count, so that the flare
        /// goes out when something passes in front of it.
        from_light: bool = false,
        /// Middle of the lens, around which the reflections lie.
        center: [f32; 2] = [0.5, 0.5],
        /// Makes everything larger or smaller.
        size: f32 = 1.0,
        /// Width of everything against its height, such as 2 for an anamorphic lens.
        stretch: f32 = 1.0,
        color: [f32; 3] = [1.0, 0.85, 0.65],
        /// A veil over the picture that is strongest around the light.
        glare: f32 = 0.04,
        /// The light itself.
        spot: f32 = 1.5,
        spot_size: f32 = 0.03,
        /// Rays that the blades of the aperture cause.
        star: f32 = 1.0,
        star_size: f32 = 0.35,
        /// 0..1, how different the rays are.
        uneven: f32 = 0.5,
        /// An odd number of blades makes twice as many rays.
        blades: u32 = 6,
        /// Turns rays and blades clockwise, in degrees.
        rotation: f32 = 10.0,
        /// The horizontal line of an anamorphic lens.
        streak: f32 = 0.0,
        streak_size: f32 = 0.8,
        streak_color: [f32; 3] = [0.25, 0.5, 1.0],
        /// Reflections between the lenses, up to 16.
        ghosts: Vec<Ghost> = Flare::common_ghosts(),
    }
}

impl Flare {
    pub const MAX_GHOSTS: usize = 16;

    fn common_ghosts() -> Vec<Ghost> {
        let ghost = |shape, position, size, color, [middle, edge]: [f32; 2]| Ghost {
            shape,
            position,
            size,
            color,
            middle,
            edge,
            ..Ghost::default()
        };
        use GhostShape::*;
        vec![
            Ghost {
                rainbow: 0.6,
                softness: 0.4,
                ..ghost(Disc, 0.0, 0.32, [1.0; 3], [0.0, 0.03])
            },
            ghost(Blades, 0.55, 0.035, [0.5, 0.7, 1.0], [0.05, 0.04]),
            ghost(Blades, 1.3, 0.09, [1.0, 0.35, 0.7], [0.03, 0.035]),
            ghost(Blades, 1.45, 0.05, [0.6, 0.5, 1.0], [0.03, 0.03]),
            ghost(Disc, 1.7, 0.025, [0.6, 1.0, 0.8], [0.12, 0.08]),
            Ghost {
                rainbow: 0.7,
                cut: -0.3,
                ..ghost(Disc, 2.2, 0.2, [0.7, 1.0, 1.0], [0.015, 0.07])
            },
        ]
    }

    /// Lenses to start from.
    pub fn looks() -> [(&'static str, Flare); 4] {
        let base = Flare::default;
        let clean = Flare {
            glare: 0.015,
            star: 0.8,
            star_size: 0.3,
            uneven: 0.2,
            blades: 9,
            ghosts: Flare::common_ghosts().split_off(4),
            ..base()
        };
        let anamorphic = Flare {
            star: 0.0,
            glare: 0.03,
            stretch: 0.6,
            streak: 1.2,
            streak_size: 1.6,
            color: [0.8, 0.9, 1.0],
            ..base()
        };
        let mut old = Flare {
            glare: 0.12,
            spot_size: 0.06,
            star: 0.4,
            blades: 5,
            uneven: 0.8,
            color: [1.0, 0.7, 0.4],
            ..base()
        };
        for g in &mut old.ghosts {
            g.color = [1.0, 0.75, 0.45];
            (g.size, g.softness) = (g.size * 1.5, 0.5);
        }
        old.ghosts.push(Ghost {
            shape: GhostShape::Corona,
            position: 0.0,
            size: 0.25,
            color: [1.0, 0.6, 0.3],
            middle: 0.0,
            edge: 0.25,
            ..Ghost::default()
        });
        [
            ("Lens", base()),
            ("Clean", clean),
            ("Anamorphic", anamorphic),
            ("Old lens", old),
        ]
    }
}

params! {
    /// Evens out blemishes and blotches and keeps the fine texture of skin. Meant
    /// for a node that is limited to a face; edges and strong features stay.
    SkinSmoothing {
        /// 0..1.
        amount: f32 = 0.0,
        /// The largest blemish that goes, as a fraction of the picture's height.
        size: f32 = 0.012,
        /// 0..1 share of pores and fine lines that is kept.
        texture: f32 = 1.0,
    }
}

params! {
    /// Clears haze and fog, whose color and thickness it finds in the picture.
    Dehaze {
        /// -1..1; below 0 adds to the haze that is there.
        amount: f32 = 0.0,
        /// The color of the haze where it hides everything, in linear light. Black
        /// finds it in the picture.
        color: [f32; 3] = [0.0; 3],
    }
}

params! {
    /// The blur of a lens that is out of focus: lights become discs. With a known
    /// depth, only what is nearer or farther than the focus is blurred.
    LensBlur {
        /// Radius of the discs as a fraction of the picture's height; with depth,
        /// of what is half the range of depths away from the focus.
        radius: f32 = 0.0,
        /// 0..1, makes bright lights stand out more from what is darker around them.
        highlights: f32 = 0.0,
        /// Blades of the aperture, which give the discs corners. Below 3 it is round.
        blades: u32 = 0,
        /// -1..1; above 0 the blades are curved outward, and at 1 the discs are round.
        /// Below 0 they are curved inward, which makes a star.
        curvature: f32 = 0.0,
        /// Turns the corners clockwise, in degrees.
        rotation: f32 = 0.0,
        /// Height of the discs relative to their width, such as 2 for an anamorphic
        /// lens.
        oval: f32 = 1.0,
        /// -1..1; above 0 the rim of a disc is brighter than its middle, below 0 it
        /// fades out.
        rim: f32 = 0.0,
        /// 0..0.9, the part of the radius that the mirror of a mirror lens hides.
        mirror: f32 = 0.0,
        by_depth: bool = false,
        /// Depth that is sharp: 0 is the farthest and 1 the nearest.
        focus: f32 = 0.8,
        /// How far from the focus things still are sharp.
        sharp: f32 = 0.05,
        /// Without a known depth: sharp along a line and blurred away from it, as if
        /// the picture were a small model. `by_depth` comes first.
        tilt: bool = false,
        /// A place on that line, in fractions of the picture.
        tilt_center: [f32; 2] = [0.5, 0.5],
        /// Turns the line clockwise, in degrees; 0 is level.
        tilt_angle: f32 = 0.0,
        /// Half the width of the sharp band as a fraction of the picture's height.
        tilt_sharp: f32 = 0.04,
        /// From the band to the full blur, above and below the line, as fractions of
        /// the picture's height. It grows evenly, as behind a tilted lens.
        tilt_fade: [f32; 2] = [0.6, 0.6],
    }
}

params! {
    /// A diffusion filter in front of the lens: part of the light spreads around
    /// where it belongs, which softens contrast and gives highlights a halo.
    Mist {
        /// 0..1 share of the light that spreads.
        amount: f32 = 0.0,
        radius: f32 = 0.02,
    }
}

params! {
    /// Blurs moving content along its path, as a longer exposure would have. It
    /// follows the movement to the next frame, so stills are left alone.
    MotionBlur {
        /// Exposure in frames, added to that of the camera: 0.5 is a 180° shutter.
        shutter: f32 = 0.0,
    }
}

params! {
    /// Takes the light of a colored screen off what stands in front of it, before
    /// the node's other tools. Colors near the screen's hue lose what they have
    /// too much of and keep their lightness; others stay as they are.
    Despill {
        /// 0..1.
        amount: f32 = 0.0,
        /// The screen's hue in turns, as in the qualifier: 0.396 is green and
        /// 0.733 blue.
        hue: f32 = 0.396,
    }
}

/// What a [`Patch`] covers things with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PatchFill {
    /// Another place of the picture, in the light and color of the edge around the patch.
    #[default]
    Blend,
    /// Another place as it is.
    Clone,
    /// A smooth transition between the edges, for small things on plain ground.
    Smooth,
}

params! {
    /// Covers what the node's key selects, such as a blemish or a sign, before the node's
    /// other tools. Windows, objects and keys say where, and their tracks make the patch
    /// follow. Without any of those it does nothing.
    Patch {
        enabled: bool = false,
        /// `blend` (another place in the light around the patch), `clone` (another place
        /// as it is) or `smooth` (only what is around the patch).
        fill: PatchFill = PatchFill::Blend,
        /// How far away the other place is, to the right and down, in parts of the
        /// picture's width and height.
        source: [f32; 2] = [0.1, 0.0],
    }
}

params! {
    /// Pulls the colors of a node toward one, before its other tools: evens out blotchy
    /// skin, or a dress in uneven light. Meant for a node that is limited to things of
    /// about that color. Hues on the other side of the color wheel stay.
    EvenOut {
        /// The color to come closer to, in linear light of the node's space. Black turns the tool off.
        color: [f32; 3] = [0.0; 3],
        /// 0..1, of the way to that color's hue.
        hue: f32 = 0.0,
        /// 0..1, of the way to its saturation. Shading stays.
        saturation: f32 = 0.0,
        /// 0..1, of the way to its brightness. This flattens shading and texture.
        luminance: f32 = 0.0,
    }
}

impl EvenOut {
    pub fn is_active(&self) -> bool {
        let used = [self.hue, self.saturation, self.luminance];
        self.color != [0.0; 3] && used != [0.0; 3]
    }
}

params! {
    /// The blur of a camera that moves, zooms or rolls while its shutter is open, or all
    /// at once. It averages light, so bright lights draw bright lines.
    CameraBlur {
        /// How far the picture moves, in picture heights.
        length: f32 = 0.0,
        /// Where to, in degrees: 0 is to the right and 90 up.
        angle: f32 = 0.0,
        /// How much larger the picture gets around `center`: 0.1 by a tenth. Below 0 it
        /// gets smaller.
        zoom: f32 = 0.0,
        /// How far it turns clockwise around `center`, in degrees.
        roll: f32 = 0.0,
        /// As fractions of the picture.
        center: [f32; 2] = [0.5, 0.5],
        /// The center is the middle of the node's first window instead, and moves with
        /// its track.
        follow_window: bool = false,
        /// Starts slowly and ends slowly, which leaves no sharp ends.
        soft: bool = false,
        /// The picture starts where it is and moves on from there. Without it, what it
        /// shows lies in the middle of the movement.
        from_here: bool = false,
    }
}

impl CameraBlur {
    pub fn is_active(&self) -> bool {
        [self.length, self.zoom, self.roll] != [0.0; 3]
    }
}

params! {
    /// Moves the picture as if the camera had been held by hand, or as if the ground shook.
    /// The same settings always give the same movement.
    CameraShake {
        /// How far it moves at most to either side, in picture heights.
        pan: f32 = 0.0,
        /// How far it moves at most up and down, in picture heights.
        tilt: f32 = 0.0,
        /// How far it turns at most to either side, in degrees.
        roll: f32 = 0.0,
        /// How much larger and smaller it gets at most: 0.1 by a tenth.
        zoom: f32 = 0.0,
        /// Frames that it takes to move there and back. Few shake, many sway.
        period: f32 = 48.0,
        /// 0..1, adds faster and smaller jolts.
        jolts: f32 = 0.3,
        /// How long the shutter is open, in frames, which blurs the picture along its
        /// way: 0.5 is a 180° shutter.
        shutter: f32 = 0.0,
        /// Enlarges the picture just enough that its edges stay out of sight.
        cover: bool = true,
        /// Another number gives another movement.
        seed: u32 = 0,
    }
}

impl CameraShake {
    pub fn is_active(&self) -> bool {
        [self.pan, self.tilt, self.roll, self.zoom] != [0.0; 4]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DistortKind {
    /// Only the pins.
    #[default]
    None,
    /// Enlarges what is in a circle, or makes it smaller.
    Bulge,
    /// Turns what is in a circle, most in its middle.
    Twirl,
    /// Rings as on water, or of another [`RippleShape`].
    Ripples,
    /// Straight waves as in a flag.
    Waves,
    /// Shows one side also on the other.
    Mirror,
    Kaleidoscope,
}

impl DistortKind {
    pub const ALL: [DistortKind; 7] = [
        DistortKind::None,
        DistortKind::Bulge,
        DistortKind::Twirl,
        DistortKind::Ripples,
        DistortKind::Waves,
        DistortKind::Mirror,
        DistortKind::Kaleidoscope,
    ];
}

/// How ripples spread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RippleShape {
    /// Rings as on water.
    #[default]
    Round,
    /// Rings that get wider outward.
    Widening,
    Square,
    /// With as many points as the distortion has `parts`.
    Star,
    /// From the middle outward, as many as the distortion has `parts`.
    Rays,
    /// Straight ones, which run along `angle`.
    Straight,
}

impl RippleShape {
    pub const ALL: [RippleShape; 6] = [
        RippleShape::Round,
        RippleShape::Widening,
        RippleShape::Square,
        RippleShape::Star,
        RippleShape::Rays,
        RippleShape::Straight,
    ];
}

/// What the distorted picture shows from beyond the edges of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DistortEdge {
    #[default]
    Mirror,
    Repeat,
    /// The outermost pixels.
    Stretch,
    Black,
}

impl DistortEdge {
    pub const ALL: [DistortEdge; 4] = [
        DistortEdge::Mirror,
        DistortEdge::Repeat,
        DistortEdge::Stretch,
        DistortEdge::Black,
    ];
}

params! {
    /// A place in the picture that is pulled to another one. Where both are the same, the
    /// picture stays.
    DistortPin {
        /// Fractions of the picture's width and height.
        from: [f32; 2] = [0.5; 2],
        to: [f32; 2] = [0.5; 2],
        /// A line from the pin before pulls the picture along its whole length, or holds it.
        joined: bool = false,
    }
}

params! {
    /// Bends the picture. Pins pull it like a sheet of rubber that is fixed at the corners;
    /// add pins that stay to keep a part as it is. The other kinds are ready-made.
    Distort {
        kind: DistortKind = DistortKind::None,
        /// -1..1 enlarges or shrinks the middle of a bulge. Full turns for a twirl. For
        /// ripples and waves, 1 is almost steep enough to fold the picture over; straight
        /// waves can be higher. A mirror and a kaleidoscope do not use it.
        amount: f32 = 0.5,
        /// Middle of the bulge, the twirl and the rings; a place on the mirror.
        center: [f32; 2] = [0.5; 2],
        /// The middle is that of the node's first window, and follows its track.
        follow_window: bool = false,
        /// Radius of what is changed, in picture heights.
        size: f32 = 0.5,
        /// Degrees: which way waves and straight ripples run, how the mirror, the
        /// kaleidoscope and ripples with corners or rays are turned. At 0
        /// a mirror shows the upper half below as well, at 90 the right half on the left.
        angle: f32 = 0.0,
        /// From one wave to the next, in picture heights.
        length: f32 = 0.1,
        /// 0..1, moves the waves by up to one of them.
        phase: f32 = 0.0,
        /// How many waves pass in 100 frames.
        speed: f32 = 0.0,
        /// Parts of the kaleidoscope, points of a star and number of rays.
        parts: u32 = 6,
        /// How ripples spread.
        shape: RippleShape = RippleShape::Round,
        /// 0..1, light from above on the slopes of ripples.
        shine: f32 = 0.0,
        edge: DistortEdge = DistortEdge::Mirror,
        pins: Vec<DistortPin> = Vec::new(),
        /// Lines between pins bend through them instead of having corners.
        round: bool = false,
    }
}

impl Distort {
    pub const MAX_PINS: usize = 32;

    pub fn is_active(&self) -> bool {
        let moved = self.pins.iter().any(|p| p.from != p.to);
        moved
            || match self.kind {
                DistortKind::None => false,
                DistortKind::Mirror | DistortKind::Kaleidoscope => true,
                _ => self.amount != 0.0,
            }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StylizeKind {
    #[default]
    None,
    /// Pools of even color with clear borders, as in a painting or a cartoon.
    Paint,
    /// Bright edges on black.
    Outlines,
    /// A relief in grey, or over the picture.
    Emboss,
    /// Pencil lines and hatching on paper.
    Sketch,
    /// The dark lines of an old screen.
    Scanlines,
    /// Washes of color on rough paper, darker where they dried at their borders.
    Watercolor,
}

impl StylizeKind {
    pub const ALL: [StylizeKind; 7] = [
        StylizeKind::None,
        StylizeKind::Paint,
        StylizeKind::Outlines,
        StylizeKind::Emboss,
        StylizeKind::Sketch,
        StylizeKind::Scanlines,
        StylizeKind::Watercolor,
    ];
}

params! {
    /// Makes a picture look painted, drawn or shown on an old screen.
    Stylize {
        kind: StylizeKind = StylizeKind::None,
        /// 0..1 of the effect over the picture.
        amount: f32 = 1.0,
        /// In picture heights: the radius of the brush, the width of edges and pencil
        /// lines, the depth of the relief, or the width of a dark line of the screen.
        size: f32 = 0.004,
        /// 0..1: how faint an edge still shows, how high the relief is, or how sharp the
        /// lines of the screen or the grain of the paper are.
        strength: f32 = 0.5,
        /// Degrees: where the light on a relief comes from, and how hatching or the lines
        /// of a screen are turned.
        angle: f32 = 0.0,
        /// Outlines, relief and pencil have the colors of the picture.
        colored: bool = false,
        /// For paint: steps of brightness, or 0 for none.
        steps: u32 = 0,
        /// For paint and watercolor: 0..1, how dark the borders of its pools are.
        outline: f32 = 0.0,
    }
}

impl Stylize {
    pub fn is_active(&self) -> bool {
        self.kind != StylizeKind::None && self.amount > 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrailKind {
    #[default]
    None,
    /// Copies of earlier frames that fade.
    Trails,
    /// As much of the frames on both sides as of this one.
    Smear,
    /// Each picture stays for a few frames, as in stop motion.
    Steps,
}

impl TrailKind {
    pub const ALL: [TrailKind; 4] = [
        TrailKind::None,
        TrailKind::Trails,
        TrailKind::Smear,
        TrailKind::Steps,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrailBlend {
    /// The average, as in a long exposure.
    #[default]
    Mix,
    /// What is lighter stays, as when painting with light.
    Lighter,
    Darker,
}

impl TrailBlend {
    pub const ALL: [TrailBlend; 3] = [TrailBlend::Mix, TrailBlend::Lighter, TrailBlend::Darker];
}

params! {
    /// Effects across time. They mix light, not signal.
    Trails {
        kind: TrailKind = TrailKind::None,
        /// 1 to 10: how many copies trail behind, how many frames smear on each side, or how
        /// many frames a picture stays.
        frames: u32 = 4,
        blend: TrailBlend = TrailBlend::Mix,
        /// For trails: 0..1, how strong each copy is next to the one before it.
        fade: f32 = 0.7,
        /// 0..1 in the timeline's signal: only what is brighter in other frames shows. 0 is
        /// everything.
        brighter: f32 = 0.0,
        /// 0..1: only what has at least this saturation in other frames shows.
        colorful: f32 = 0.0,
        /// For trails: how far each copy lies from the one before it, in picture heights,
        /// and where it lies, in degrees: 0 is right and 90 up.
        pan: f32 = 0.0,
        pan_angle: f32 = 0.0,
        /// For trails: how much larger each copy is than the one before it, and how far it
        /// is turned, in degrees clockwise.
        zoom: f32 = 1.0,
        turn: f32 = 0.0,
        /// For trails: all copies show this frame, which also works on stills.
        same_frame: bool = false,
        /// For stop motion: 0..1, how uneven the steps are, and a frame that begins one.
        uneven: f32 = 0.0,
        start: u32 = 0,
    }
}

impl Trails {
    pub fn is_active(&self) -> bool {
        match self.kind {
            TrailKind::None => false,
            TrailKind::Trails => self.fade > 0.0,
            TrailKind::Smear => true,
            TrailKind::Steps => self.frames > 1,
        }
    }
}

params! {
    /// Spreads colors away from a point and blurs the picture, as a prism in front of the
    /// lens does.
    Prism {
        /// How much larger blue is than green, and green than red: 0.02 by a fiftieth.
        /// Below 0, red is the largest.
        distance: f32 = 0.0,
        /// 0..1: from three clear pictures to streaks that flow into each other.
        smear: f32 = 0.5,
        /// Of the whole picture, in picture heights.
        blur: f32 = 0.0,
        /// As fractions of the picture.
        center: [f32; 2] = [0.5, 0.5],
    }
}

impl Prism {
    pub fn is_active(&self) -> bool {
        self.distance != 0.0 || self.blur > 0.0
    }
}

params! {
    /// Brings back fine detail of the picture as it came into the grade, which noise
    /// reduction or smoothing took, in the color and contrast that it has by now.
    OriginalDetail {
        /// 1 gives the picture as much detail as the original has there; more exaggerates.
        amount: f32 = 0.0,
        /// The largest detail, in picture heights. Several times as large as what was lost.
        size: f32 = 0.002,
        /// 0..1, how much of its color comes along. Without it color noise stays out.
        color: f32 = 1.0,
        /// Detail that is fainter than this, such as noise, stays out. In the signal, where
        /// 1 is its whole range.
        over: f32 = 0.0,
        /// 0..1, how much of the picture's own detail stays besides, for what only it has.
        keep: f32 = 0.0,
    }
}

impl OriginalDetail {
    pub fn is_active(&self) -> bool {
        self.amount > 0.0 && self.size > 0.0
    }
}

params! {
    /// Takes away the purple and green halos that lenses leave beside bright things.
    Halos {
        /// 0..1, from blue violet to magenta.
        purple: f32 = 0.0,
        /// 0..1.
        green: f32 = 0.0,
        /// At least as wide as the halos, in picture heights.
        size: f32 = 0.003,
        /// The least step in brightness that can have a halo, in the signal of the timeline.
        /// At 0, all edges can.
        step: f32 = 0.15,
        /// 0..1, how much areas of these colors are kept that are wider than a halo. Less
        /// is right where halos meet, as between twigs.
        keep: f32 = 1.0,
    }
}

impl Halos {
    pub fn is_active(&self) -> bool {
        self.size > 0.0 && (self.purple > 0.0 || self.green > 0.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SkyKind {
    #[default]
    None,
    /// From a file.
    Picture,
    /// With clouds and a sun, all set by numbers.
    Drawn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SkyFollow {
    #[default]
    Still,
    /// The first tracked window of the node. One that is turned off can lead, too.
    Window,
    /// The camera's movement, once the clip was analyzed for the stabilizer.
    Camera,
}

params! {
    /// Puts another sky where the node's key is: select the sky with a window, the
    /// qualifier or an object. The node's other tools grade the new sky.
    Sky {
        kind: SkyKind = SkyKind::None,
        /// The picture or video to read, as large as it must be to cover the frame. Beyond
        /// its edges it is mirrored. A shorter one holds its last frame.
        path: String = String::new(),
        /// How its colors are stored, or none for what the file itself says.
        color_space: Option<ColorSpace> = None,
        /// Frames by which it starts later than the clip.
        delay: i32 = 0,

        /// Fractions of the frame, to the right and down.
        pan: f32 = 0.0,
        tilt: f32 = 0.0,
        /// Neutral 1.
        zoom: f32 = 1.0,
        /// Degrees, clockwise.
        rotation: f32 = 0.0,
        flip: bool = false,
        follow: SkyFollow = SkyFollow::Still,
        /// Makes the picture of a moving sky just large enough, and places it so that none
        /// of its edges is ever seen. Pan, tilt and zoom come on top.
        fit: bool = false,

        /// Of a drawn sky, high above and close to the horizon, as Rec.709 light: 1 is
        /// white paper.
        color: [f32; 3] = [0.1, 0.22, 0.5],
        horizon_color: [f32; 3] = [0.55, 0.68, 0.85],
        /// How far down the horizon is, as a fraction of the frame, and how far up its
        /// color reaches, in picture heights.
        horizon: f32 = 0.7,
        haze: f32 = 0.25,
        /// 0..1, how much of the clouds is seen, and how much of the sky they cover.
        clouds: f32 = 1.0,
        cover: f32 = 0.5,
        cloud_color: [f32; 3] = [0.95, 0.95, 0.97],
        /// 0..1, of their edges.
        softness: f32 = 0.4,
        /// How large clouds are, how much wider than deep, and how torn: 0..1.
        cloud_size: f32 = 0.6,
        stretch: f32 = 1.5,
        detail: f32 = 0.6,
        /// How far clouds move to the left in a frame, as part of their size.
        drift: f32 = 0.0,
        /// Other clouds for every number, and how much they change in a frame.
        time: f32 = 0.0,
        change: f32 = 0.0,
        /// Light of the sun or moon; 0 is none. 1 is as bright as white paper.
        sun: f32 = 0.0,
        sun_center: [f32; 2] = [0.7, 0.3],
        /// Radius in picture heights.
        sun_size: f32 = 0.02,
        sun_color: [f32; 3] = [1.0, 0.9, 0.75],
        /// 0..1, how much light is seen around it.
        glare: f32 = 0.03,

        /// 0..1, how much of the old sky's light is taken out of edges that it shines
        /// through, such as hair and leaves.
        clean: f32 = 1.0,
        /// How far from the key's edge, in picture heights, things count as sky that have
        /// its color, such as gaps between leaves. Far from it, water may have that color
        /// as well. 0 takes the key as it is.
        gaps: f32 = 0.02,
        /// 0..1, how much the color and the brightness of what stands before the sky change
        /// as the sky does.
        match_color: f32 = 0.0,
        match_light: f32 = 0.0,
        /// 0..1, how much of that comes from the sky close by, so that a place below a
        /// bright part gets brighter than others, and not from the whole sky.
        match_near: f32 = 0.0,
    }
}

impl Sky {
    pub fn is_active(&self) -> bool {
        match self.kind {
            SkyKind::None => false,
            SkyKind::Picture => !self.path.is_empty(),
            SkyKind::Drawn => true,
        }
    }

    pub fn file(&self) -> MatteFile {
        MatteFile {
            path: self.path.clone(),
            layer: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GateFill {
    #[default]
    Color,
    /// The picture itself, larger and blurred.
    Picture,
}

params! {
    /// Shows the picture in an opening of another shape: the gate of a film camera, an old
    /// picture whose bars are filled, or a picture that floats above its background.
    Gate {
        enabled: bool = false,
        /// Width by height of the opening, or 0 for the shape of the clip.
        ratio: f32 = 0.0,
        /// Size of the opening with the picture in it; 1 is as large as fits.
        scale: f32 = 1.0,
        /// 0..1, how round the corners are.
        round: f32 = 0.0,
        /// Width of a soft edge, in picture heights.
        soft: f32 = 0.0,
        fill: GateFill = GateFill::Color,
        /// Around the opening, as light: 0.18 is middle grey.
        color: [f32; 3] = [0.0; 3],
        /// 0..1, how much of the color lies over a fill with the picture.
        fade: f32 = 0.3,
        /// Of a fill with the picture, in picture heights.
        blur: f32 = 0.03,
        /// 0..1, how dark the shadow is that the picture throws on what is behind it.
        shadow: f32 = 0.0,
        /// Where the shadow falls, in degrees: 0 is right and 90 up, and how far, in
        /// picture heights.
        shadow_angle: f32 = -45.0,
        shadow_distance: f32 = 0.01,
        shadow_blur: f32 = 0.02,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MosaicCells {
    #[default]
    Squares,
    Hexagons,
}

params! {
    /// Cells of one color each, which make faces and number plates unrecognizable. Use it
    /// with a window that follows them. Large cells are safer: with small ones, a film
    /// shows more than each of its frames.
    Mosaic {
        /// Width of the cells, as a fraction of the picture's height.
        size: f32 = 0.0,
        cells: MosaicCells = MosaicCells::Squares,
    }
}

params! {
    /// Cuts out what stands in front of a green, blue or other colored screen: hair,
    /// glass, smoke and motion blur keep their transparency, and the screen's light goes
    /// from the picture. The node's key is then the subject. It finds the screen itself,
    /// also where that is lit unevenly. For a finished cut-out, connect the node's key to
    /// the end of the graph.
    ScreenKey {
        enabled: bool = false,
        /// The color of the evenly lit screen, in linear light. Black finds it in the
        /// picture.
        color: [f32; 3] = [0.0; 3],
        /// 0..1, a key up to this counts as empty, against noise and folds in the screen.
        black: f32 = 0.03,
        /// 0..1, a key from this on counts as solid, for what shines a little in the
        /// screen's color.
        white: f32 = 0.95,
        /// 0..1, how much of the screen's light goes from the picture.
        spill: f32 = 1.0,
        /// 0 takes the screen's color out of everything, 1 leaves things that are yellow
        /// or cyan alone. In between, what is close to the screen loses it.
        spare: f32 = 0.5,
        /// -0.25..0.25 fractions of image height.
        shrink_grow: f32 = 0.0,
        /// Fraction of image height.
        blur: f32 = 0.0,
        /// Select the screen instead.
        invert: bool = false,
    }
}

params! {
    /// What film and its print do to a picture, after the node's other tools and before
    /// the grain. Made for a node that works in a logarithmic space, like the
    /// timeline's own. Goes well with `grain`, `mist`, and `glow` in red as halation.
    FilmLook {
        /// 0..1, colors gain strength by getting darker, as dyes do. Below 0 they fade.
        richness: f32 = 0.0,
        /// -1..1, how the film shows skin: above 0 brighter, rosier and paler, below 0
        /// darker, more golden and stronger. Other hues and greys stay.
        skin: f32 = 0.0,
        /// 0..1, leaves silver in the print: more contrast and less color.
        bleach_bypass: f32 = 0.0,
        /// 0..1, lifts the blacks like an old print.
        fade: f32 = 0.0,
        /// 0..1, tints shadows and highlights. Mid grey and brightness stay.
        split_tone: f32 = 0.0,
        /// Hues of the two tints: 0 is red, 0.333 green and 0.667 blue.
        shadow_hue: f32 = 0.53,
        highlight_hue: f32 = 0.12,
        /// Stops by which the corners are darker, or below 0 brighter.
        vignette: f32 = 0.0,
        /// Where the vignette starts: 0 is the middle and 1 the corners.
        vignette_size: f32 = 0.3,
        /// 0..1, light that changes a little with every frame.
        flicker: f32 = 0.0,
        /// 0..1, film that does not lie still in the gate. Enlarges the picture
        /// slightly, so that its edges stay out of sight.
        weave: f32 = 0.0,
    }
}

impl FilmLook {
    /// Whether it changes pixels where they are.
    pub fn changes_color(&self) -> bool {
        let used = [
            self.richness,
            self.skin,
            self.bleach_bypass,
            self.fade,
            self.split_tone,
            self.vignette,
            self.flicker,
        ];
        used != [0.0; 7]
    }
}

params! {
    /// Dirt and scratches on a worn film. They change from frame to frame, and the same
    /// settings always give the same ones.
    FilmDamage {
        /// 0..1, how many specks and hairs a frame has; at 1 it is about a hundred.
        dirt: f32 = 0.0,
        /// Usual radius of a speck, as a fraction of the picture's height.
        size: f32 = 0.003,
        /// 0..1, how many scratches run down the film.
        scratches: f32 = 0.0,
        /// 0..1, the share of them that is bright, as damage of a negative is on its
        /// print. The others are dark.
        bright: f32 = 0.3,
        /// Another number gives other damage.
        seed: u32 = 0,
    }
}

impl FilmDamage {
    pub fn is_active(&self) -> bool {
        self.dirt > 0.0 || self.scratches > 0.0
    }
}

params! {
    /// What strong JPEG compression leaves of a picture: squares, and ripples in them.
    Compression {
        enabled: bool = false,
        /// 1..100, as encoders count it. Damage is plain below about 20.
        quality: f32 = 10.0,
        /// Height of a square in picture heights. A file as large as the picture has squares
        /// of 8 pixels; larger ones are those of a small file that was enlarged.
        size: f32 = 0.0075,
        /// How many times as wide as high a square is.
        width: f32 = 1.0,
    }
}

params! {
    /// A picture that was broadcast, recorded on tape and shown on an old tube. Lengths are
    /// in picture heights.
    Television {
        enabled: bool = false,
        /// 0..1, how much detail is lost along the lines.
        softness: f32 = 0.15,
        /// The same for color, which got much less of the signal.
        color_softness: f32 = 0.4,
        /// How far color lies to the right of the picture.
        color_shift: f32 = 0.003,
        /// 0..1 of snow in brightness.
        noise: f32 = 0.05,
        /// 0..1 of it in color.
        color_noise: f32 = 0.05,
        /// Length of a grain of snow along the line.
        noise_size: f32 = 0.003,
        /// 0..1, how strong the echo of the signal is.
        ghost: f32 = 0.0,
        ghost_offset: f32 = 0.03,
        /// 0..1, how unevenly the tape runs.
        wobble: f32 = 0.0,
        /// 0..1, how torn the last lines are, where the heads take turns.
        tracking: f32 = 0.0,
        /// 0..1, how many white streaks there are where the tape is damaged.
        dropouts: f32 = 0.0,
        /// How far the picture has rolled up. 1 is once around.
        roll: f32 = 0.0,
        /// How often it goes around in a hundred frames.
        roll_speed: f32 = 0.0,
        /// Height of the black bar between two pictures, which shows when it rolls.
        bar: f32 = 0.08,
        /// 0..1, how dark the space between the lines of the tube is.
        lines: f32 = 0.0,
        /// From top to bottom. They are not drawn where the picture has too few pixels.
        line_count: u32 = 480,
        /// 0..1, how much the glass bulges and how round its corners are.
        curve: f32 = 0.0,
        /// Another number gives other noise.
        seed: u32 = 0,
    }
}

params! {
    /// Film grain, strongest in the midtones.
    Grain {
        amount: f32 = 0.0,
        /// Grain size as a fraction of image height.
        size: f32 = 0.0015,
        saturation: f32 = 0.3,
        seed: u32 = 0,
    }
}

params! {
    /// Leaves the picture in another color space, after the node's tools and before its
    /// LUT. The nodes after it get it as it is, so set the project's output to match.
    /// Among others it prepares a picture for a film print table, which wants Cineon.
    SpaceTransform {
        /// What the picture is in. By default the node's space.
        from: Option<ColorSpace> = None,
        /// What it becomes. By default the timeline's space.
        to: Option<ColorSpace> = None,
        /// How the range of a scene is fitted to a display. `{"kind": "auto"}`
        /// does nothing between two camera spaces; others are `none`, `neutral`, and
        /// `aces2` and `aces1` with their settings.
        tone_map: ToneMap = ToneMap::Auto,
        /// Peak of a PQ or HLG display in cd/m².
        peak_nits: f32 = 1000.0,
        /// Bring colors that the new space does not hold back inside. Only for displays.
        gamut_compress: bool = true,
        /// Use only colors of this smaller gamut, like `p3-d65` in a Rec.2020 display space.
        gamut_limit: Option<Gamut> = None,
    }
}

params! {
    /// A lookup table from the project's library, applied after the tools.
    LutRef {
        name: String = String::new(),
        /// 0..1.
        intensity: f32 = 1.0,
    }
}

params! {
    /// Everything one corrector node can do.
    Corrector {
        /// Grade in this space instead of the timeline's.
        color_space: Option<ColorSpace> = None,
        /// Whether the node changes red, green and blue.
        channels: [bool; 3] = [true; 3],
        /// How the graded picture is put over what came into the node: `normal`,
        /// `add`, `multiply`, `screen`, `soft-light` and so on.
        blend: BlendMode = BlendMode::Normal,
        sizing: NodeSizing = NodeSizing::default(),
        repair: Repair = Repair::default(),
        steady: SteadyLight = SteadyLight::default(),
        adaptation: Adaptation = Adaptation::default(),
        noise_reduction: NoiseReduction = NoiseReduction::default(),
        motion_blur: MotionBlur = MotionBlur::default(),
        screen: ScreenKey = ScreenKey::default(),
        despill: Despill = Despill::default(),
        patch: Patch = Patch::default(),
        even_out: EvenOut = EvenOut::default(),
        primaries: Primaries = Primaries::default(),
        log_wheels: LogWheels = LogWheels::default(),
        hdr: HdrWheels = HdrWheels::default(),
        mixer: RgbMixer = RgbMixer::default(),
        curves: Curves = Curves::default(),
        hue_curves: HueCurves = HueCurves::default(),
        warper: ColorWarper = ColorWarper::default(),
        slice: ColorSlice = ColorSlice::default(),
        qualifier: Qualifier = Qualifier::default(),
        windows: Vec<Window> = Vec::new(),
        object: ObjectMask = ObjectMask::default(),
        matte: ExternalMatte = ExternalMatte::default(),
        depth: DepthKey = DepthKey::default(),
        relight: Relight = Relight::default(),
        key: KeyOutput = KeyOutput::default(),
        contrast_pop: ContrastPop = ContrastPop::default(),
        texture: Texture = Texture::default(),
        blur: BlurSharpen = BlurSharpen::default(),
        skin: SkinSmoothing = SkinSmoothing::default(),
        halos: Halos = Halos::default(),
        original_detail: OriginalDetail = OriginalDetail::default(),
        dehaze: Dehaze = Dehaze::default(),
        lens_blur: LensBlur = LensBlur::default(),
        camera_blur: CameraBlur = CameraBlur::default(),
        camera_shake: CameraShake = CameraShake::default(),
        distort: Distort = Distort::default(),
        stylize: Stylize = Stylize::default(),
        trails: Trails = Trails::default(),
        prism: Prism = Prism::default(),
        gate: Gate = Gate::default(),
        sky: Sky = Sky::default(),
        mosaic: Mosaic = Mosaic::default(),
        glow: Glow = Glow::default(),
        rays: Rays = Rays::default(),
        starburst: Starburst = Starburst::default(),
        reflections: Reflections = Reflections::default(),
        flare: Flare = Flare::default(),
        mist: Mist = Mist::default(),
        film: FilmLook = FilmLook::default(),
        damage: FilmDamage = FilmDamage::default(),
        tv: Television = Television::default(),
        compression: Compression = Compression::default(),
        grain: Grain = Grain::default(),
        transform: Option<SpaceTransform> = None,
        lut: Option<LutRef> = None,
    }
}

/// Bounds on list sizes, so that a hostile or mistaken grade cannot stall a
/// renderer whose cost grows with them.
pub const MAX_WINDOWS: usize = 64;
pub const MAX_WINDOW_POINTS: usize = 512;
pub const MAX_CURVE_POINTS: usize = 256;
pub const MAX_SAMPLES: usize = 64;
pub const MAX_STROKES: usize = 32;
pub const MAX_OBJECT_POINTS: usize = 16;
pub const MAX_EXTRA_ZONES: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{what} is limited to {limit} entries")]
pub struct TooMany {
    pub what: &'static str,
    pub limit: usize,
}

impl Corrector {
    /// What becomes of the light at a frame before the tools for color: a matrix for
    /// linear RGB in the node's `gamut`.
    pub fn light(&self, gamut: Gamut, frame: u32) -> Option<Mat3> {
        let (a, steady) = (&self.adaptation, self.steady.factors(frame));
        let [from, to] = [&a.from, &a.to].map(Illuminant::chromaticity);
        (from != to || steady != [1.0; 3]).then(|| {
            let m = light::adapt(gamut, a.method, from, to);
            math::mul(&m, &math::diag(steady.map(f64::from)))
        })
    }

    /// Whether the node has something of its own that limits it to a part of the picture.
    pub fn selects(&self) -> bool {
        self.qualifier.enabled
            || self.screen.enabled
            || self.depth.enabled
            || self.object.is_active()
            || self.matte.is_active()
            || self.windows.iter().any(|w| w.enabled)
    }

    /// Make red, green and blue brighter by printer points, as film labs count
    /// them: twelve take mid grey up one stop. `timeline` is the project's space.
    pub fn add_printer_points(&mut self, timeline: ColorSpace, points: [f32; 3]) {
        let t = self.color_space.unwrap_or(timeline).transfer;
        let step = (t.encode(0.36) - t.encode(0.18)) / 12.0;
        let o = &mut self.primaries.offset;
        let common = points[0].min(points[1]).min(points[2]);
        // What all three share belongs to the master.
        let common = if points.iter().all(|p| *p == common) {
            common
        } else {
            0.0
        };
        o.master += common * step;
        for (v, p) in [&mut o.r, &mut o.g, &mut o.b].into_iter().zip(points) {
            *v += (p - common) * step;
        }
    }

    /// Put lists in the order the renderers expect and enforce their bounds.
    pub fn normalize(&mut self) -> Result<(), TooMany> {
        let check = |what, len: usize, limit| {
            if len > limit {
                Err(TooMany { what, limit })
            } else {
                Ok(())
            }
        };
        let (c, h) = (&mut self.curves, &mut self.hue_curves);
        for curve in [
            &mut c.master,
            &mut c.y,
            &mut c.r,
            &mut c.g,
            &mut c.b,
            &mut h.hue_vs_hue,
            &mut h.hue_vs_sat,
            &mut h.hue_vs_lum,
            &mut h.lum_vs_sat,
            &mut h.sat_vs_sat,
            &mut h.sat_vs_lum,
        ] {
            check("a curve", curve.points.len(), MAX_CURVE_POINTS)?;
            curve.sort();
        }
        check(
            "the 3D qualifier's sample list",
            self.qualifier.samples.len(),
            MAX_SAMPLES,
        )?;
        let strokes = &self.qualifier.strokes;
        check("the 3D qualifier's stroke list", strokes.len(), MAX_STROKES)?;
        for s in strokes {
            check("a 3D qualifier's stroke", s.samples.len(), MAX_SAMPLES)?;
        }
        check("the color warper", self.warper.points.len(), 64 * 33)?;
        check("the color warper's pins", self.warper.pins.len(), MAX_PINS)?;
        let cells = (AxisWarp::COLUMNS * AxisWarp::ROWS) as usize;
        for w in &self.warper.chroma_luma {
            check("a chroma and luma grid", w.points.len(), cells)?;
        }
        check(
            "an object's point list",
            self.object.points.len(),
            MAX_OBJECT_POINTS,
        )?;
        check("the list of zones", self.hdr.extra.len(), MAX_EXTRA_ZONES)?;
        check(
            "the list of ghosts",
            self.flare.ghosts.len(),
            Flare::MAX_GHOSTS,
        )?;
        check(
            "the list of reflections",
            self.reflections.elements.len(),
            Reflections::MAX_ELEMENTS,
        )?;
        check(
            "the list of pins",
            self.distort.pins.len(),
            Distort::MAX_PINS,
        )?;
        check("the window list", self.windows.len(), MAX_WINDOWS)?;
        for w in &mut self.windows {
            for shape in w.poses.iter().map(|p| &p.shape).chain([&w.shape]) {
                let points = match shape {
                    WindowShape::Polygon { points, .. } => points.len(),
                    WindowShape::Curve { points, .. } => points.len(),
                    _ => 0,
                };
                check("a window outline", points, MAX_WINDOW_POINTS)?;
            }
            w.poses.sort_by_key(|p| p.frame);
            w.poses.dedup_by_key(|p| p.frame);
            w.track.sort_by_key(|s| s.frame);
            w.track.dedup_by_key(|s| s.frame);
        }
        Ok(())
    }
}

/// Name, purpose and fields of one tool, taken from its definition.
#[derive(Debug, Clone, Serialize)]
pub struct ToolDoc {
    pub name: &'static str,
    pub summary: &'static str,
    pub fields: Vec<(&'static str, &'static str)>,
    pub defaults: serde_json::Value,
}

/// Every tool of a corrector, in the order of its fields.
pub fn tool_docs() -> Vec<ToolDoc> {
    macro_rules! docs {
        ($($name:literal: $ty:ident,)*) => { vec![$(ToolDoc {
            name: $name,
            summary: $ty::SUMMARY.trim(),
            fields: $ty::FIELDS.iter().map(|(n, d)| (*n, d.trim())).collect(),
            defaults: serde_json::to_value($ty::default()).expect("plain data"),
        },)*] };
    }
    docs! {
        "sizing": NodeSizing,
        "repair": Repair,
        "steady": SteadyLight,
        "adaptation": Adaptation,
        "noise_reduction": NoiseReduction,
        "motion_blur": MotionBlur,
        "screen": ScreenKey,
        "despill": Despill,
        "patch": Patch,
        "even_out": EvenOut,
        "primaries": Primaries,
        "log_wheels": LogWheels,
        "hdr": HdrWheels,
        "mixer": RgbMixer,
        "curves": Curves,
        "hue_curves": HueCurves,
        "warper": ColorWarper,
        "slice": ColorSlice,
        "qualifier": Qualifier,
        "windows[]": Window,
        "object": ObjectMask,
        "matte": ExternalMatte,
        "depth": DepthKey,
        "relight": Relight,
        "key": KeyOutput,
        "contrast_pop": ContrastPop,
        "texture": Texture,
        "blur": BlurSharpen,
        "skin": SkinSmoothing,
        "halos": Halos,
        "original_detail": OriginalDetail,
        "dehaze": Dehaze,
        "lens_blur": LensBlur,
        "camera_blur": CameraBlur,
        "camera_shake": CameraShake,
        "distort": Distort,
        "stylize": Stylize,
        "trails": Trails,
        "prism": Prism,
        "gate": Gate,
        "sky": Sky,
        "mosaic": Mosaic,
        "glow": Glow,
        "rays": Rays,
        "starburst": Starburst,
        "reflections": Reflections,
        "reflections.elements[]": Reflection,
        "flare": Flare,
        "mist": Mist,
        "film": FilmLook,
        "damage": FilmDamage,
        "tv": Television,
        "compression": Compression,
        "grain": Grain,
        "transform": SpaceTransform,
        "lut": LutRef,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_samples_describe_planes() {
        let t = TrackSample {
            dx: 0.1,
            dy: -0.05,
            scale: 1.4,
            rotation: -35.0,
            stretch: [-0.3, 0.2],
            tilt: [0.4, -0.7],
            ..TrackSample::still(7)
        };
        let back = TrackSample::from_plane(7, [t.dx, t.dy], &t.plane()).unwrap();
        let of = |t: &TrackSample| {
            let ([a, b], [c, d]) = (t.stretch, t.tilt);
            [t.scale, t.rotation, a, b, c, d]
        };
        assert!(
            of(&t)
                .iter()
                .zip(of(&back))
                .all(|(a, b)| (a - b).abs() < 1e-4),
            "{back:?}"
        );
        // Seen from behind.
        let m = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(TrackSample::from_plane(0, [0.0; 2], &m).is_none());

        let w = Window {
            rotation: 20.0,
            size: [0.3, 0.2],
            track: vec![t],
            ..Default::default()
        };
        let at = w.placed(7);
        for p in [[0.0, 0.0], [1.0, -1.0], [-0.5, 0.7]] {
            let q = at.inward(at.outward(p)).unwrap();
            assert!((q[0] - p[0]).hypot(q[1] - p[1]) < 1e-4, "{p:?} {q:?}");
        }
        // The window's own rotation and size come first, then the plane.
        let (sin, cos) = 20.0f32.to_radians().sin_cos();
        let [x, y] = [0.3 * cos + 0.2 * sin, 0.3 * sin - 0.2 * cos];
        let [a, b, w] = mul_vec(&t.plane(), [x as f64, y as f64, 1.0]);
        let q = at.outward([1.0, -1.0]);
        assert!((q[0] as f64 - a / w).hypot(q[1] as f64 - b / w) < 1e-5);
    }

    #[test]
    fn tracks_without_perspective_stay_as_they_were() {
        let old = r#"{"frame":3,"dx":0.1,"dy":0.0,"scale":1.1,"rotation":5.0}"#;
        let t: TrackSample = serde_json::from_str(old).unwrap();
        assert_eq!(serde_json::to_string(&t).unwrap(), old);
        let w = Window {
            track: vec![t],
            ..Default::default()
        };
        assert!(w.placed(3).plane.is_none());
    }
}
