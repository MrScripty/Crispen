//! Colors and sizes. Greys are close to neutral so they do not bias judgment
//! of the picture.

use crate::gfx::Color;

const fn grey(v: f32) -> Color {
    [v * 0.985, v, v * 1.025, 1.0]
}

pub const VIEWER: Color = [0.055, 0.055, 0.055, 1.0];
pub const BASE: Color = grey(0.105);
pub const PANEL: Color = grey(0.135);
pub const HEADER: Color = grey(0.16);
pub const FIELD: Color = grey(0.20);
pub const HOVER: Color = grey(0.27);
pub const LINE: Color = grey(0.24);
pub const GRID: Color = [1.0, 1.0, 1.0, 0.07];
pub const DIM: Color = grey(0.50);
pub const TEXT: Color = grey(0.78);
pub const BRIGHT: Color = grey(0.97);
/// Selection. The teal of the application icon.
pub const ACCENT: Color = [0.13, 0.70, 0.67, 1.0];
pub const ACCENT_DARK: Color = [0.08, 0.32, 0.32, 1.0];
pub const WARN: Color = [0.95, 0.62, 0.25, 1.0];
pub const RED: Color = [0.93, 0.33, 0.30, 1.0];
pub const GREEN: Color = [0.35, 0.80, 0.42, 1.0];
pub const BLUE: Color = [0.36, 0.55, 0.96, 1.0];

/// How flags and markers look.
pub fn mark(c: crispen::MarkColor) -> Color {
    use crispen::MarkColor as M;
    match c {
        M::Blue => BLUE,
        M::Cyan => [0.30, 0.80, 0.90, 1.0],
        M::Green => GREEN,
        M::Yellow => [0.95, 0.85, 0.30, 1.0],
        M::Orange => WARN,
        M::Red => RED,
        M::Pink => [0.97, 0.55, 0.75, 1.0],
        M::Purple => [0.66, 0.45, 0.92, 1.0],
    }
}

pub const SMALL: f32 = 11.5;
pub const NORMAL: f32 = 13.0;
pub const ROW: f32 = 24.0;

pub const fn alpha(c: Color, a: f32) -> Color {
    [c[0], c[1], c[2], a]
}
