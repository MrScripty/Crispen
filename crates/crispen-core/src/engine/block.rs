//! Layout of the flat `f32` parameter buffer read by both renderers.
//!
//! The slot lists below generate the Rust offsets and, through
//! [`wgsl_constants`], the WGSL offsets. A slot added here exists in both.

use std::fmt::Write as _;

use crate::color::aces2::slot as aces2;
use crate::scopes;

macro_rules! block {
    ($(#[$doc:meta])* $module:ident, $prefix:literal { $($name:ident : $len:expr,)* }) => {
        $(#[$doc])*
        pub mod $module {
            block!(@offsets 0; $($name : $len,)*);
            pub const SLOTS: &[(&str, usize)] = &[$((stringify!($name), $name),)*];
            pub const PREFIX: &str = $prefix;
        }
    };
    (@offsets $at:expr; ) => { pub const LEN: usize = $at; };
    (@offsets $at:expr; $name:ident : $len:expr, $($rest:tt)*) => {
        pub const $name: usize = $at;
        block!(@offsets $at + $len; $($rest)*);
    };
}

/// `kind` followed by eight coefficients.
pub const TF_LEN: usize = 9;
pub const CURVE_SIZE: usize = 1024;
pub const HUE_TABLE: usize = 512;
pub const AXIS_TABLE: usize = 256;
pub const SLICE_TABLE: usize = 2048;
pub const WARP_HUES: usize = 64;
pub const WARP_SATS: usize = 33;
pub const AXIS_GRID: usize = 33;
/// Numbers that describe a pin of the warper.
pub const PIN: usize = 9;

block! {
    /// The light of a node.
    light, "L" {
        TF: 9,
        // Place of a lamp or direction to a sun, in picture heights.
        FROM: 3,
        COLOR: 3,
        AMBIENT: 1,
        // Zero for a sun.
        REACH: 1,
        SHINE: 1,
    }
}

block! {
    /// One corrector node.
    node, "N" {
        FLAGS: 1,
        TF: 9, TL_TF: 9, TO_NODE: 9, FROM_NODE: 9,
        WHITE: 9,
        // The middle row of the first gives luminance.
        HDR_TO_XYZ: 9, HDR_FROM_XYZ: 9, HDR_CONTRAST: 1, HDR_PIVOT: 1,
        // Exposure and balance of all tones; the zones add saturation and a ramp.
        HDR_BLACK: 1, HDR_GLOBAL: 3, HDR_SAT: 1, HDR_ZONES: 36, HDR_MORE: 1, HDR_COUNT: 1,
        OFFSET: 3, LIFT: 3, GAIN: 3, INV_GAMMA: 3,
        Y_OFFSET: 1, Y_LIFT: 1, Y_GAIN: 1, Y_INV_GAMMA: 1, LUM_MIX: 1,
        CONTRAST: 1, PIVOT: 1,
        // The S-curve: its second point, the slopes at the last three, then those
        // below 0 and above 1.
        S_CURVE: 7,
        // Tables of red, green and blue.
        LOG: 3,
        // Exponents of shadows and highlights; what they change where they fade out;
        // their factors in black and just above; the amount of midtone detail.
        SHADOWS: 1, HIGHLIGHTS: 1, TONE_ENDS: 2, BLACKS: 2, DETAIL: 1, BOOST: 1,
        SATURATION: 9,
        MIXER: 9,
        CURVES: 4,
        CLIP: 4,
        TO_LMS: 9, FROM_LMS: 9,
        HUE_LUT: 1, LUM_LUT: 1, SAT_LUT: 1, WARP: 1, SLICE: 1,
        // Density depth, saturation depth, share of the saturation at constant length.
        SLICE_MIX: 3,
        PINS: 1, PIN_COUNT: 1,
        AXIS: 2, AXIS_DIR: 4,
        // Direction of the screen's hue, amount.
        DESPILL: 3,
        // Direction of the hue that others come closer to, its lightness, or 0 for none,
        // and its chroma by lightness; how close in hue, saturation and lightness.
        EVEN: 2, EVEN_L: 1, EVEN_S: 1, EVEN_SHARE: 3,
        Q_MODE: 1, Q_CENTER: 1, Q_HUE: 4, Q_SAT: 4, Q_LUM: 4, Q_RGB: 12,
        // Strokes of the 3D key, how round its fade with luminance is, the steps of its
        // table, and up to which distance the table is full.
        Q_STROKES: 1, Q_COUNT: 1, Q_ROUND: 1, Q_STEPS: 1, Q_FULL: 1,
        Q_TONE: 3, Q_LEVELS: 2, Q_IN_OUT: 1,
        WINDOWS: 1, WINDOW_COUNT: 1,
        // Gain, offset, whether to invert, then whether to add: of the qualifier, of
        // the connected node's key, and of all together.
        KEY_QUALIFIER: 4, KEY_INPUT: 4, KEY_OUTPUT: 3,
        BLEND: 1, CHANNELS: 3,
        GRAIN: 1, GRAIN_SIZE: 1, GRAIN_SAT: 1, GRAIN_SEED: 1,
        LUT: 1, LUT_KIND: 1, LUT_SIZE: 1, LUT_MIX: 1, LUT_MIN: 3, LUT_SCALE: 3,
        // The block of a color space transform, or 0.
        TRANSFORM: 1,
        // The block of a film look, or 0.
        FILM: 1,
    }
}

block! {
    /// What film does to a picture.
    film, "M" {
        // Factor of the light in this frame; stops and start of the vignette; width by
        // height of the picture.
        LIGHT: 1, VIGNETTE: 1, FROM: 1, ASPECT: 1,
        RICHNESS: 1, SKIN: 1, BLEACH: 1, FADE: 1,
        // Signal of black and of mid grey.
        BLACK: 1, PIVOT: 1,
        SHADOWS: 3, HIGHLIGHTS: 3,
    }
}

block! {
    /// One power window. Coordinates are in units of image height.
    window, "W" {
        KIND: 1, MODE: 1, INVERT: 1, OPACITY: 1,
        CENTER: 2, COS: 1, SIN: 1, SIZE: 2, SOFT: 4,
        POINTS: 1, COUNT: 1,
        // Lowest and highest corner of an outline with its soft edge. Nothing beyond
        // them is selected.
        BOUNDS: 4,
        // Whether the window is seen in perspective, and then from offsets to its
        // center to its own axes.
        BENT: 1, PLANE: 9,
    }
}

block! {
    /// Colors picked together for a 3D key: their outline in blue and red
    /// difference, and what is full and what fades around it. Of luminance the middle,
    /// what is full on both sides of it, and what fades below and above.
    stroke, "S" {
        POINTS: 1, COUNT: 1, SUBTRACT: 1, NEAR: 2, LUM: 4,
    }
}

block! {
    /// A lens flare, followed by its ghosts. Lengths are in pixels.
    flare, "FL" {
        PLACE: 2,
        // Direction to the middle of the lens.
        WAY: 2,
        COLOR: 3, GLARE: 1, SPOT: 1, SPOT_SIZE: 1, STAR: 1, STAR_SIZE: 1,
        RAYS: 1, UNEVEN: 1, BLADES: 1, TURN: 1,
        STREAK: 3, STREAK_SIZE: 1, STRETCH: 1, COUNT: 1,
    }
}

block! {
    ghost, "G" {
        SHAPE: 1, PLACE: 2, RADIUS: 1, COLOR: 3, MIDDLE: 1, EDGE: 1, SOFT: 1,
        RAINBOW: 1, CUT: 1,
    }
}

block! {
    /// Source to timeline.
    input, "I" { TF: 9, MATRIX: 9, TL_TF: 9, BYPASS: 1, }
}

block! {
    /// A drawn sky. Lengths are in picture heights from the middle of the frame, and colors
    /// are light in the timeline's primaries.
    sky, "SKY" {
        // From pixels to places in the sky.
        PLACE: 9,
        HORIZON: 1, HAZE: 1, ZENITH: 3, NEAR_HORIZON: 3,
        CLOUDS: 1, CLOUD_COLOR: 3, COVER: 1, SOFT: 1, CLOUD_SIZE: 1, STRETCH: 1, DETAIL: 1,
        // Of the clouds, in their own size.
        DRIFT: 1, TIME: 1,
        SUN: 1, SUN_AT: 2, SUN_SIZE: 1, SUN_COLOR: 3, GLARE: 1,
        // How large one is.
        PIXEL: 1,
    }
}

block! {
    /// Timeline to display.
    output, "O" {
        TL_TF: 9, TONE: 1, TO_RENDER: 9, SCALE: 4, TO_DISPLAY: 9,
        COMPRESS: 1, PEAK: 1, TABLE: 1, SURROUND: 1, ODT_SAT: 1, NITS: 1,
        AP0_TO_AP1: 9, TF: 9, CLAMP: 1, LIMIT: 1, FROM_LIMIT: 9, BYPASS: 1,
        LUT: 1, LUT_SIZE: 1, BARS: 2, EDGE: 8,
    }
}

/// Bits of `node::FLAGS`. Parameters are `f32`, which hold 24 bits exactly.
pub mod flag {
    pub const CONVERT: u32 = 1 << 0;
    pub const WHITE: u32 = 1 << 1;
    pub const HDR: u32 = 1 << 2;
    pub const PRIMARY: u32 = 1 << 3;
    /// The external key is a connected node's.
    pub const LINKED: u32 = 1 << 4;
    pub const BOOST: u32 = 1 << 5;
    pub const CONTRAST: u32 = 1 << 6;
    pub const S_CURVE: u32 = 1 << 7;
    pub const LOG_WHEELS: u32 = 1 << 8;
    pub const TONE: u32 = 1 << 9;
    pub const SATURATION: u32 = 1 << 10;
    /// The external key is a mask of the node itself, such as an object.
    pub const MASKED: u32 = 1 << 11;
    pub const MIXER: u32 = 1 << 12;
    pub const PRESERVE_LUM: u32 = 1 << 13;
    pub const CURVES: u32 = 1 << 14;
    pub const SOFT_CLIP: u32 = 1 << 15;
    pub const PERCEPTUAL: u32 = 1 << 16;
    pub const QUALIFIER: u32 = 1 << 17;
    pub const GRAIN: u32 = 1 << 18;
    pub const LUT: u32 = 1 << 19;
    /// The key is not simply 1 everywhere.
    pub const KEYED: u32 = 1 << 20;
    /// The result is blended, or some channels stay as they were.
    pub const JOIN: u32 = 1 << 21;
    pub const DESPILL: u32 = 1 << 22;
    pub const SLICE: u32 = 1 << 23;

    pub const ALL: &[(&str, u32)] = &[
        ("CONVERT", CONVERT),
        ("WHITE", WHITE),
        ("HDR", HDR),
        ("PRIMARY", PRIMARY),
        ("BOOST", BOOST),
        ("CONTRAST", CONTRAST),
        ("S_CURVE", S_CURVE),
        ("LOG_WHEELS", LOG_WHEELS),
        ("TONE", TONE),
        ("SATURATION", SATURATION),
        ("MIXER", MIXER),
        ("PRESERVE_LUM", PRESERVE_LUM),
        ("CURVES", CURVES),
        ("SOFT_CLIP", SOFT_CLIP),
        ("PERCEPTUAL", PERCEPTUAL),
        ("QUALIFIER", QUALIFIER),
        ("GRAIN", GRAIN),
        ("LUT", LUT),
        ("KEYED", KEYED),
        ("JOIN", JOIN),
        ("DESPILL", DESPILL),
        ("SLICE", SLICE),
        ("LINKED", LINKED),
        ("MASKED", MASKED),
    ];

    const _: () = {
        let (mut i, mut seen) = (0, 0);
        while i < ALL.len() {
            let bit = ALL[i].1;
            assert!(bit.is_power_of_two() && bit < 1 << 24 && seen & bit == 0);
            seen |= bit;
            i += 1;
        }
    };
}

/// WGSL declarations for every offset and flag above.
pub fn wgsl_constants() -> String {
    let mut s = String::new();
    let mut emit = |prefix: &str, slots: &[(&str, usize)], len: usize| {
        for (name, at) in slots {
            let _ = writeln!(s, "const {prefix}_{name}: u32 = {at}u;");
        }
        let _ = writeln!(s, "const {prefix}_LEN: u32 = {len}u;");
    };
    emit(light::PREFIX, light::SLOTS, light::LEN);
    emit(node::PREFIX, node::SLOTS, node::LEN);
    emit(film::PREFIX, film::SLOTS, film::LEN);
    emit(flare::PREFIX, flare::SLOTS, flare::LEN);
    emit(ghost::PREFIX, ghost::SLOTS, ghost::LEN);
    emit(stroke::PREFIX, stroke::SLOTS, stroke::LEN);
    emit(window::PREFIX, window::SLOTS, window::LEN);
    emit(input::PREFIX, input::SLOTS, input::LEN);
    emit(sky::PREFIX, sky::SLOTS, sky::LEN);
    emit(output::PREFIX, output::SLOTS, output::LEN);
    for (name, bit) in flag::ALL {
        let _ = writeln!(s, "const F_{name}: u32 = {bit}u;");
    }
    for (name, v) in [
        ("TF_LEN", TF_LEN),
        ("CURVE_SIZE", CURVE_SIZE),
        ("HUE_TABLE", HUE_TABLE),
        ("AXIS_TABLE", AXIS_TABLE),
        ("SLICE_TABLE", SLICE_TABLE),
        ("WARP_HUES", WARP_HUES),
        ("WARP_SATS", WARP_SATS),
        ("AXIS_GRID", AXIS_GRID),
        ("PIN", PIN),
        ("A2_FORWARD_LIMIT", aces2::FORWARD_LIMIT),
        ("A2_F_L", aces2::F_L),
        ("A2_A_WHITE", aces2::A_WHITE),
        ("A2_J_MAX", aces2::J_MAX),
        ("A2_A_MAX", aces2::A_MAX),
        ("A2_EXPAND", aces2::EXPAND),
        ("A2_EXPAND_FLOOR", aces2::EXPAND_FLOOR),
        ("A2_COMPRESS", aces2::COMPRESS),
        ("A2_CHROMA_SCALE", aces2::CHROMA_SCALE),
        ("A2_J_MID", aces2::J_MID),
        ("A2_FOCUS", aces2::FOCUS),
        ("A2_LOWER_GAMMA", aces2::LOWER_GAMMA),
        ("A2_PEAK", aces2::PEAK),
        ("A2_TONE", aces2::TONE),
        ("A2_TO_CONE", aces2::TO_CONE),
        ("A2_FROM_CONE", aces2::FROM_CONE),
        ("A2_TABLE", aces2::TABLE),
        ("A2_HUES", crate::color::aces2::HUES),
        ("ACES_TABLE", crate::color::render::ACES_TABLE_SIZE),
    ] {
        let _ = writeln!(s, "const {name}: u32 = {v}u;");
    }
    s + &scopes::wgsl_constants()
}
