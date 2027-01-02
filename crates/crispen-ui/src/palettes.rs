//! The grading tools. Each palette edits a copy of the node's parameters;
//! the caller stores it when something changed.

use crispen::core::color::render::{ToneScale, neutral_render};
use crispen::core::color::{CatMethod, Gamut, LightSource};
use crispen::core::grade::curve::Domain;
use crispen::core::grade::{
    Adaptation, BlendMode, BlurSharpen, CameraBlur, CameraShake, ColorSlice, ColorWarper,
    Compression, ContrastPop, Corrector, Curve, Curves, Dehaze, Despill, Distort, DistortEdge,
    DistortKind, EvenOut, ExternalMatte, ExtraZone, FilmDamage, FilmLook, Flare, Gate, GateFill,
    GhostShape, Glow, Grain, Halos, HdrWheels, HdrZone, HueCurves, KeyOutput, KeyShape, LensBlur,
    LogWheels, LutRef, MAX_EXTRA_ZONES, MatteChannel, Mist, Mosaic, MosaicCells, MotionBlur,
    NodeSizing, NoiseReduction, OriginalDetail, Patch, PatchFill, Primaries, Prism, Qualifier,
    QualifierMode, Rays, Reflections, RgbMixer, RippleShape, ScreenKey, SkinSmoothing, Sky,
    SkyFollow, SkyKind, SoftClip, SpaceTransform, Starburst, SteadyLight, Stylize, StylizeKind,
    Television, Texture, TrailBlend, TrailKind, Trails, WarpPin, Wheel, Window, WindowMode,
    WindowShape,
};
use crispen::core::math::{apply, to_f32};
use crispen::core::{ColorSpace, Stabilizer, Steadiness};
#[cfg(feature = "objects")]
use crispen::{
    JobState, ObjectStatus, Search,
    core::grade::{DepthKey, LightKind, ObjectMask, Relight},
    segment::FacePart,
};
use crispen::{Level, Session};

use crate::app::{App, Ask, EYES, Metering, Tracking};
use crate::curves::{Axis, IDENTITY, axis_warper, band, curve, hue_band, pins, warp_point, warper};
use crate::gfx::{Align, Color, Rect, rect};
use crate::theme::*;
use crate::ui::{Asked, Cursor, Number, Ui, What, id, number};
use crate::viewer::Picker;

const PRIMARY: [&str; 10] = [
    "Wheels", "Bars", "Log", "HDR", "Mixer", "Slice", "Space", "Raw", "Film", "Light",
];
const SECONDARY: [&str; 11] = [
    "Curves",
    "Hue",
    "Warper",
    "Qualifier",
    "Windows",
    "Object",
    "Detail",
    "Effects",
    "Key",
    "Sizing",
    "Depth",
];
pub(crate) const WINDOWS: usize = 4;
pub(crate) const OBJECT: usize = 5;
pub(crate) const KEY: usize = 8;
pub(crate) const SIZING: usize = 9;
pub(crate) const DEPTH: usize = 10;
pub(crate) const LIGHT: usize = 9;

/// The height that the panels with a fixed set of controls were laid out for: what they have
/// in a window of the usual size.
const ROOM: f32 = 311.0;

const HALATION: Glow = Glow {
    amount: 0.35,
    threshold: 1.5,
    radius: 0.012,
    tint: [1.0, 0.28, 0.06],
};

const LIFT: Number = number(-1.0, 1.0, 0.0).speed(0.0006);
const UNIT: Number = number(0.0, 1.0, 0.0).speed(0.002);
const GAIN: Number = number(0.0, 4.0, 1.0).speed(0.0015);
const SIGNED: Number = number(-1.0, 1.0, 0.0).speed(0.002);

const HUE_VS_HUE: Axis = Axis {
    domain: Domain::Periodic,
    low: -0.25,
    high: 0.25,
    neutral: |_| 0.0,
};
const HUE_VS: Axis = Axis {
    domain: Domain::Periodic,
    low: 0.0,
    high: 2.0,
    neutral: |_| 1.0,
};
const LEVEL_VS: Axis = Axis {
    domain: Domain::Open,
    low: 0.0,
    high: 2.0,
    neutral: |_| 1.0,
};

fn hue_curve(h: &mut HueCurves, i: usize) -> (&mut Curve, &'static Axis) {
    match i {
        0 => (&mut h.hue_vs_hue, &HUE_VS_HUE),
        1 => (&mut h.hue_vs_sat, &HUE_VS),
        2 => (&mut h.hue_vs_lum, &HUE_VS),
        3 => (&mut h.lum_vs_sat, &LEVEL_VS),
        4 => (&mut h.sat_vs_sat, &LEVEL_VS),
        _ => (&mut h.sat_vs_lum, &LEVEL_VS),
    }
}

/// The warper's tab for pins, after its three grids.
const PINS: usize = 3;

/// Bracket a picked hue so that dragging its point affects only that hue.
pub(crate) fn isolate_hue(c: &mut Corrector, i: usize, hue: f32) {
    let (curve, axis) = hue_curve(&mut c.hue_curves, i.min(2));
    crate::viewer::around(curve, hue, (axis.neutral)(hue));
}

/// Color wheel whose puck adds opposite amounts to the channels. `reach` is
/// the change at the rim.
fn wheel(ui: &mut Ui, r: Rect, path: &str, rgb: [&mut f32; 3], reach: f32) {
    let [red, green, blue] = rgb;
    let e = r.w.min(r.h);
    let c = r.center();
    let radius = e * 0.5;
    ui.d.wheel(
        rect(c[0] - radius, c[1] - radius, e, e),
        (e * 0.055).max(4.0),
        1.0,
    );
    let inner = radius * 0.86;
    let res = ui.interact(
        id(("wheel", path)),
        rect(c[0] - radius, c[1] - radius, e, e),
    );
    if res.hover || res.held {
        ui.s.cursor = Cursor::Move;
    }
    if res.held && res.drag != [0.0; 2] {
        // Fine by default, like a trackball.
        let k = reach / inner * if ui.i.mods.shift { 0.1 } else { 0.5 };
        let (x, y) = (res.drag[0] * k, -res.drag[1] * k);
        let half_root_3 = 0.866_025_4;
        *red += x;
        *green += -0.5 * x + half_root_3 * y;
        *blue += -0.5 * x - half_root_3 * y;
    }
    if res.right {
        ui.s.context = Some(Asked {
            path: path.to_owned(),
            what: What::Wheel(reach),
        });
    }
    if res.double {
        let mean = (*red + *green + *blue) / 3.0;
        (*red, *green, *blue) = (mean, mean, mean);
    }
    let x = (2.0 * *red - *green - *blue) / 3.0 / reach;
    let y = (*green - *blue) / 3f32.sqrt() / reach;
    let k = 1.0 / x.hypot(y).max(1.0);
    let at = [c[0] + x * k * inner, c[1] - y * k * inner];
    let cross = [0.0, 0.0, 0.0, 0.35];
    ui.d.line([c[0] - inner, c[1]], [c[0] + inner, c[1]], 1.0, cross);
    ui.d.line([c[0], c[1] - inner], [c[0], c[1] + inner], 1.0, cross);
    if x.hypot(y) > 0.001 {
        ui.d.line(c, at, 1.2, alpha(BRIGHT, 0.7));
    }
    ui.d.disc(at, 5.5, [0.0, 0.0, 0.0, 0.8]);
    ui.d.disc(at, 4.0, BRIGHT);
}

/// Title with a reset arrow.
fn heading(ui: &mut Ui, r: Rect, text: &str, key: &str) -> bool {
    let (place, align) = if ui.d.text_width(text, NORMAL) > r.w - 36.0 {
        (rect(r.x, r.y, r.w - 18.0, r.h), Align::Left)
    } else {
        (rect(r.x + 18.0, r.y, r.w - 36.0, r.h), Align::Center)
    };
    ui.d.text(place, text, NORMAL, TEXT, align);
    ui.reset([r.right() - 9.0, r.center()[1]], key)
}

const CHANNELS: [(&str, Color); 4] = [("y", TEXT), ("r", RED), ("g", GREEN), ("b", BLUE)];

fn channel<'a>(w: &'a mut Wheel, name: &str) -> &'a mut f32 {
    match name {
        "y" => &mut w.y,
        "r" => &mut w.r,
        "g" => &mut w.g,
        _ => &mut w.b,
    }
}

fn channel_fields(ui: &mut Ui, r: Rect, path: &str, w: &mut Wheel, n: &Number) {
    for (i, (name, color)) in CHANNELS.into_iter().enumerate() {
        let f = r.column(i, 4, 3.0);
        ui.value(
            rect(f.x, f.y, f.w, f.h - 3.0),
            &format!("{path}.{name}"),
            channel(w, name),
            n,
        );
        ui.d.fill(
            rect(f.x + 4.0, f.bottom() - 2.0, f.w - 8.0, 2.0),
            1.0,
            alpha(color, 0.8),
        );
    }
}

/// The four controls of the primaries with their ranges.
fn primary_wheels(p: &mut Primaries) -> [(&'static str, &'static str, &mut Wheel, Number, f32); 4] {
    [
        ("Lift", "primaries.lift", &mut p.lift, LIFT, 0.25),
        (
            "Gamma",
            "primaries.gamma",
            &mut p.gamma,
            number(0.1, 4.0, 1.0).speed(0.0015),
            0.6,
        ),
        ("Gain", "primaries.gain", &mut p.gain, GAIN, 0.6),
        ("Offset", "primaries.offset", &mut p.offset, LIFT, 0.25),
    ]
}

fn fields<const N: usize>(
    ui: &mut Ui,
    r: Rect,
    prefix: &str,
    list: [(&str, &str, &mut f32, Number); N],
) {
    for (i, (label, name, v, n)) in list.into_iter().enumerate() {
        ui.field(
            r.column(i, N, 12.0),
            label,
            &format!("{prefix}.{name}"),
            v,
            &n,
        );
    }
}

fn primary_fields(ui: &mut Ui, top: Rect, bottom: Rect, p: &mut Primaries) {
    let percent = |n| number(0.0, 2.0, n).speed(0.002);
    fields(
        ui,
        top,
        "primaries",
        [
            (
                "Temp",
                "temperature",
                &mut p.temperature,
                number(-4000.0, 4000.0, 0.0).decimals(0).speed(8.0),
            ),
            (
                "Tint",
                "tint",
                &mut p.tint,
                number(-100.0, 100.0, 0.0).decimals(1).speed(0.2),
            ),
            ("Contrast", "contrast", &mut p.contrast, percent(1.0)),
            (
                "Pivot",
                "pivot",
                &mut p.pivot,
                number(0.0, 1.0, 0.435).decimals(3).speed(0.001),
            ),
            ("Detail", "midtone_detail", &mut p.midtone_detail, SIGNED),
        ],
    );
    fields(
        ui,
        bottom,
        "primaries",
        [
            ("Boost", "color_boost", &mut p.color_boost, SIGNED),
            ("Shad", "shadows", &mut p.shadows, SIGNED),
            ("High", "highlights", &mut p.highlights, SIGNED),
            ("Sat", "saturation", &mut p.saturation, percent(1.0)),
            (
                "Hue",
                "hue",
                &mut p.hue,
                number(-180.0, 180.0, 0.0).decimals(1).speed(0.2),
            ),
            (
                "L.Mix",
                "lum_mix",
                &mut p.lum_mix,
                number(0.0, 1.0, 1.0).speed(0.002),
            ),
        ],
    );
}

/// The color space that a node works in, and the one that it leaves the picture in.
fn spaces(ui: &mut Ui, s: &Session, r: Rect, c: &mut Corrector) {
    let mut left = r.column(0, 2, 24.0);
    if heading(ui, left.take_top(22.0), "Working space", "color space") {
        c.color_space = None;
    }
    let names = ("The tools of this node work in", "The timeline's space");
    App::space_choice(ui, left.take_top(48.0), names, &mut c.color_space);
    ui.note(
        left.take_top(20.0),
        "The picture returns to the timeline's space.",
        Align::Left,
    );
    left.take_top(12.0);
    adaptation(ui, left, &mut c.adaptation);

    let mut right = r.column(1, 2, 24.0);
    if heading(
        ui,
        right.take_top(22.0),
        "Color space transform",
        "transform",
    ) {
        c.transform = None;
    }
    let mut t = c.transform.clone().unwrap_or_default();
    let names = ("From", "The node's space");
    App::space_choice(ui, right.take_top(48.0), names, &mut t.from);
    let names = ("To, for the LUT and the next nodes", "The timeline's space");
    App::space_choice(ui, right.take_top(48.0), names, &mut t.to);
    if let Some(m) = App::tone_menu(ui, right.take_top(48.0), t.tone_map) {
        t.tone_map = m;
    }
    ui.check(
        right.take_top(26.0),
        "Compress out-of-gamut colors",
        &mut t.gamut_compress,
    );
    if let Some(to) = t.to.filter(|s| App::holds_more(*s)) {
        let row = right.take_top(44.0);
        App::limit_menu(ui, row.column(0, 2, 12.0), &mut t.gamut_limit);
        if to.transfer.is_hdr_display() {
            let peak = row.column(1, 2, 12.0);
            ui.field(
                rect(peak.x, peak.y + 18.0, peak.w, 24.0),
                "Peak (nits)",
                "transform.peak_nits",
                &mut t.peak_nits,
                &number(100.0, 10000.0, 1000.0).decimals(0),
            );
        }
    }
    if c.transform.is_some() || t != SpaceTransform::default() {
        c.transform = Some(t);
    }
    right.take_top(5.0);
    if heading(ui, right.take_top(22.0), "LUT", "lut") {
        c.lut = None;
    }
    let names: Vec<String> = std::iter::once("None".to_owned())
        .chain(s.luts().names().map(|n| n.to_string()))
        .collect();
    let shown = c.lut.as_ref().map_or("None".to_owned(), |l| l.name.clone());
    let now = names.iter().position(|n| *n == shown);
    if let Some(i) = ui.dropdown(
        right.take_top(24.0),
        "node lut",
        &shown,
        || names.clone(),
        now,
    ) {
        c.lut = (i > 0).then(|| LutRef {
            name: names[i].clone(),
            intensity: 1.0,
        });
    }
    if let Some(l) = &mut c.lut {
        ui.slider(
            right.take_top(26.0),
            "Intensity",
            "lut.intensity",
            &mut l.intensity,
            &number(0.0, 1.0, 1.0),
        );
    }
}

/// The lights that a node adapts from and to.
fn adaptation(ui: &mut Ui, mut r: Rect, a: &mut Adaptation) {
    if heading(ui, r.take_top(22.0), "Adapt to another light", "adaptation") {
        *a = Adaptation::default();
    }
    let area = r.take_top(98.0);
    let ends = [("From", "from", &mut a.from), ("To", "to", &mut a.to)];
    for (i, (label, end, light)) in ends.into_iter().enumerate() {
        let mut r = area.column(i, 2, 12.0);
        ui.note(r.take_top(18.0), label, Align::Left);
        let all = || LightSource::ALL.iter().map(|l| l.label().to_owned());
        let now = LightSource::ALL.iter().position(|l| *l == light.light);
        let shown = light.light.label();
        let row = r.take_top(26.0);
        if let Some(i) = ui.dropdown(row, ("light", end), shown, || all().collect(), now) {
            light.light = LightSource::ALL[i];
        }
        r.take_top(2.0);
        let mut field = |label, name: &str, v: &mut f32, n| {
            let path = format!("adaptation.{end}.{name}");
            ui.field(r.take_top(26.0), label, &path, v, &n);
        };
        match light.light {
            LightSource::Temperature => {
                let kelvin = number(1667.0, 50_000.0, 6500.0).decimals(0).speed(10.0);
                field("Kelvin", "kelvin", &mut light.kelvin, kelvin);
                let tint = number(-150.0, 150.0, 0.0).decimals(1).speed(0.2);
                field("Tint", "tint", &mut light.tint, tint);
            }
            LightSource::Xy => {
                for (k, name) in ["x", "y"].into_iter().enumerate() {
                    let n = number(0.01, 0.9, [0.3127, 0.3290][k]).decimals(4);
                    field(name, &format!("xy.{k}"), &mut light.xy[k], n.speed(0.0002));
                }
            }
            _ => {}
        }
    }
    let mut row = r.take_top(24.0);
    ui.note(row.take_left(56.0), "Method", Align::Left);
    let all = || CatMethod::ALL.iter().map(|m| m.1.to_owned()).collect();
    let now = CatMethod::ALL.iter().position(|m| m.0 == a.method);
    let shown = now.map_or("", |i| CatMethod::ALL[i].1);
    if let Some(i) = ui.dropdown(row, "cat method", shown, all, now) {
        a.method = CatMethod::ALL[i].0;
    }
}

/// Looks to start from: name, film, amounts of grain, halation and mist, and damage.
fn film_looks() -> [(&'static str, FilmLook, [f32; 3], FilmDamage); 4] {
    let base = FilmLook::default;
    let print = FilmLook {
        richness: 0.35,
        split_tone: 0.35,
        fade: 0.1,
        ..base()
    };
    let silver = FilmLook {
        bleach_bypass: 0.7,
        split_tone: 0.1,
        ..base()
    };
    let faded = FilmLook {
        richness: -0.3,
        fade: 0.6,
        split_tone: 0.5,
        vignette: 0.4,
        ..base()
    };
    let old = FilmLook {
        richness: 0.25,
        fade: 0.4,
        split_tone: 0.6,
        vignette: 1.0,
        flicker: 0.4,
        weave: 0.5,
        ..base()
    };
    let new = FilmDamage::default;
    let worn = FilmDamage {
        dirt: 0.15,
        scratches: 0.3,
        ..new()
    };
    [
        ("Print", print, [0.05, 0.15, 0.1], new()),
        ("Bleach bypass", silver, [0.08, 0.0, 0.0], new()),
        ("Faded", faded, [0.06, 0.1, 0.2], new()),
        ("Old projector", old, [0.12, 0.3, 0.15], worn),
    ]
}

fn light_rays(ui: &mut Ui, r: Rect, c: &mut Corrector) {
    let mut r = r;
    let mut left = r.take_left(r.w * 0.5 - 10.0);
    r.take_left(20.0);
    let mut right = r;
    let l = &mut c.rays;
    for (label, path, v, n) in [
        ("Amount", "amount", &mut l.amount, number(0.0, 8.0, 0.0)),
        (
            "Threshold",
            "threshold",
            &mut l.threshold,
            number(-4.0, 6.0, 2.0).decimals(1),
        ),
        ("Length", "length", &mut l.length, number(0.0, 2.0, 0.7)),
        ("Fade", "fade", &mut l.fade, number(0.0, 1.0, 0.5)),
        (
            "Soften",
            "soften",
            &mut l.soften,
            number(0.0, 0.1, 0.004).decimals(3),
        ),
    ] {
        ui.slider(left.take_top(26.0), label, &format!("rays.{path}"), v, &n);
    }
    let row = left.take_top(26.0);
    for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        ui.field(
            row.column(i, 3, 8.0),
            name,
            &format!("rays.tint.{i}"),
            &mut l.tint[i],
            &number(0.0, 2.0, 1.0).speed(0.004),
        );
    }

    let row = right.take_top(24.0);
    if ui.toggle(row.column(0, 2, 6.0), "From a place", !l.parallel) {
        l.parallel = false;
    }
    if ui.toggle(row.column(1, 2, 6.0), "Parallel", l.parallel) {
        l.parallel = true;
    }
    right.take_top(4.0);
    let row = right.take_top(24.0);
    if l.parallel {
        let turn = number(-180.0, 180.0, 0.0).decimals(1);
        ui.slider(row, "Angle", "rays.angle", &mut l.angle, &turn);
    } else {
        for (i, name) in ["X", "Y"].into_iter().enumerate() {
            let place = number(-4.0, 5.0, [0.5, 0.0][i]).decimals(3).speed(0.001);
            let path = format!("rays.position.{i}");
            ui.field(
                row.column(i, 2, 10.0),
                name,
                &path,
                &mut l.position[i],
                &place,
            );
        }
    }
    let row = right.take_top(24.0);
    if !l.parallel {
        ui.check(row, "Along with the window", &mut l.follow_window);
    }
    let row = right.take_top(24.0);
    ui.check(row, "Only from what the key selects", &mut l.from_key);
    for (label, path, v, n) in [
        ("Shimmer", "shimmer", &mut l.shimmer, UNIT),
        ("Haze", "haze", &mut l.haze, UNIT),
    ] {
        ui.slider(right.take_top(26.0), label, &format!("rays.{path}"), v, &n);
    }
    let row = right.take_top(26.0);
    let beam = number(0.0005, 0.5, 0.01).decimals(3).speed(0.0002);
    let cloud = number(0.01, 4.0, 0.3).speed(0.002);
    for (i, label, path, v, n) in [
        (0, "Beams", "shimmer_size", &mut l.shimmer_size, beam),
        (1, "Clouds", "haze_size", &mut l.haze_size, cloud),
        (2, "Speed", "speed", &mut l.speed, number(0.0, 16.0, 0.3)),
    ] {
        ui.field(row.column(i, 3, 8.0), label, &format!("rays.{path}"), v, &n);
    }
}

/// Numbers of the tools of the light palette.
const STARBURST: usize = 1;
const REFLECTIONS: usize = 2;
pub const FLARE: usize = 3;

fn starburst(ui: &mut Ui, r: Rect, l: &mut Starburst) {
    let mut r = r;
    let mut left = r.take_left(r.w * 0.5 - 10.0);
    r.take_left(20.0);
    let mut right = r;
    let fine = |from, to, usual| number(from, to, usual).decimals(3);
    for (label, path, v, n) in [
        ("Amount", "amount", &mut l.amount, number(0.0, 200.0, 0.0)),
        (
            "Threshold",
            "threshold",
            &mut l.threshold,
            number(-4.0, 6.0, 2.0).decimals(1),
        ),
        ("Length", "length", &mut l.length, number(0.02, 1.0, 0.45)),
        ("Width", "width", &mut l.width, fine(0.001, 0.05, 0.006)),
        ("Faint parts", "faint", &mut l.faint, number(0.0, 1.0, 0.5)),
    ] {
        let path = format!("starburst.{path}");
        ui.slider(left.take_top(26.0), label, &path, v, &n);
    }
    let row = left.take_top(26.0);
    for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        ui.field(
            row.column(i, 3, 8.0),
            name,
            &format!("starburst.tint.{i}"),
            &mut l.tint[i],
            &number(0.0, 2.0, 1.0).speed(0.004),
        );
    }

    let mut blades = l.blades as f32;
    for (label, path, v, n) in [
        (
            "Blades",
            "blades",
            &mut blades,
            number(3.0, 18.0, 6.0).decimals(0),
        ),
        (
            "Curvature",
            "curvature",
            &mut l.curvature,
            number(-1.0, 1.0, 0.0),
        ),
        (
            "Rotation",
            "rotation",
            &mut l.rotation,
            number(-180.0, 180.0, 0.0).decimals(1),
        ),
        ("Oval", "oval", &mut l.oval, number(0.2, 5.0, 1.0)),
        ("Rainbow", "rainbow", &mut l.rainbow, number(0.0, 1.0, 1.0)),
    ] {
        let path = format!("starburst.{path}");
        ui.slider(right.take_top(26.0), label, &path, v, &n);
    }
    l.blades = blades.round() as u32;
    let row = right.take_top(24.0);
    ui.check(row, "Only from what the key selects", &mut l.from_key);
}

fn reflections(ui: &mut Ui, r: Rect, l: &mut Reflections, chosen: &mut usize) {
    let mut r = r;
    let row = r.take_top(24.0);
    for (i, (name, elements)) in Reflections::looks().into_iter().enumerate() {
        if ui.toggle(row.column(i, 5, 6.0), name, l.elements == elements) {
            l.elements = elements;
            if l.amount == 0.0 {
                l.amount = 1.0;
            }
        }
    }
    r.take_top(2.0);
    let mut area = r.take_top(125.0);
    let mut left = area.take_left(area.w * 0.5 - 10.0);
    area.take_left(20.0);
    let mut right = area;
    for (label, path, v, n) in [
        ("Amount", "amount", &mut l.amount, number(0.0, 4.0, 0.0)),
        (
            "Threshold",
            "threshold",
            &mut l.threshold,
            number(-4.0, 6.0, 2.0).decimals(1),
        ),
        ("Defocus", "defocus", &mut l.defocus, number(0.0, 4.0, 1.0)),
        (
            "Wide",
            "anamorphic",
            &mut l.anamorphic,
            number(0.2, 5.0, 1.0),
        ),
    ] {
        let path = format!("reflections.{path}");
        ui.slider(left.take_top(25.0), label, &path, v, &n);
    }
    let row = left.take_top(25.0);
    ui.check(row, "Only from what the key selects", &mut l.from_key);
    let row = right.take_top(25.0);
    for (i, name) in ["X", "Y"].into_iter().enumerate() {
        let place = number(-1.0, 2.0, 0.5).decimals(3).speed(0.001);
        let path = format!("reflections.center.{i}");
        let v = &mut l.center[i];
        ui.field(row.column(i, 2, 10.0), name, &path, v, &place);
    }
    let mut blades = l.blades as f32;
    for (label, path, v, n) in [
        (
            "Blades",
            "blades",
            &mut blades,
            number(0.0, 9.0, 6.0).decimals(0),
        ),
        (
            "Rotation",
            "rotation",
            &mut l.rotation,
            number(-180.0, 180.0, 0.0).decimals(1),
        ),
    ] {
        let path = format!("reflections.{path}");
        ui.slider(right.take_top(25.0), label, &path, v, &n);
    }
    l.blades = blades.round() as u32;
    let tint = number(0.0, 2.0, 1.0).speed(0.004);
    let row = right.take_top(25.0);
    for (i, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        let path = format!("reflections.tint.{i}");
        let v = &mut l.tint[i];
        ui.field(row.column(i, 3, 8.0), label, &path, v, &tint);
    }

    r.take_top(4.0);
    let most = Reflections::MAX_ELEMENTS;
    let Some(e) = one_of(ui, &mut r, &mut l.elements, chosen, most) else {
        return;
    };
    r.take_top(3.0);
    let row = r.take_top(24.0);
    if ui.toggle(row.column(0, 6, 6.0), "Iris", !e.soft) {
        e.soft = false;
    }
    if ui.toggle(row.column(1, 6, 6.0), "Soft", e.soft) {
        e.soft = true;
    }
    for (i, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        let path = format!("reflections.elements.{chosen}.color.{i}");
        let v = &mut e.color[i];
        ui.field(row.column(i + 3, 6, 10.0), label, &path, v, &tint);
    }
    let rows = [r.take_top(24.0), r.take_top(24.0)];
    let length = number(0.0, 3.0, 0.0).speed(0.002);
    for (i, (label, path, v, n)) in [
        (
            "Place",
            "position",
            &mut e.position,
            number(-5.0, 5.0, 1.0).speed(0.004),
        ),
        (
            "Light",
            "brightness",
            &mut e.brightness,
            number(0.0, 10.0, 0.5).speed(0.004),
        ),
        (
            "Blur",
            "blur",
            &mut e.blur,
            number(0.0, 0.5, 0.02).decimals(3).speed(0.0005),
        ),
        ("Rainbow", "rainbow", &mut e.rainbow, SIGNED),
        ("Stretch", "stretch", &mut e.stretch, length),
        ("Fade", "fade", &mut e.fade, number(0.0, 1.0, 1.0)),
    ]
    .into_iter()
    .enumerate()
    {
        let path = format!("reflections.elements.{chosen}.{path}");
        ui.field(rows[i / 4].column(i % 4, 4, 10.0), label, &path, v, &n);
    }
}

/// Choose one reflection of a list, add one, or remove the chosen one.
fn one_of<'a, T: Default>(
    ui: &mut Ui,
    r: &mut Rect,
    list: &'a mut Vec<T>,
    chosen: &mut usize,
    most: usize,
) -> Option<&'a mut T> {
    let mut row = r.take_top(24.0);
    ui.d.text(row.take_left(72.0), "Reflection", NORMAL, TEXT, Align::Left);
    let buttons = row.take_right(130.0);
    *chosen = (*chosen).min(list.len().saturating_sub(1));
    for i in 0..list.len() {
        let cell = row.take_left(26.0);
        let cell = rect(cell.x, cell.y, cell.w - 3.0, cell.h);
        if ui.toggle(cell, &(i + 1).to_string(), i == *chosen) {
            *chosen = i;
        }
    }
    if ui.button_if(buttons.column(0, 2, 6.0), "Add", list.len() < most) {
        list.push(T::default());
        *chosen = list.len() - 1;
    }
    if ui.button_if(buttons.column(1, 2, 6.0), "Remove", !list.is_empty()) {
        list.remove(*chosen);
        *chosen = chosen.saturating_sub(1);
    }
    list.get_mut(*chosen)
}

fn lens_flare(ui: &mut Ui, r: Rect, l: &mut Flare, chosen: &mut usize) {
    let mut r = r;
    let row = r.take_top(24.0);
    for (i, (name, look)) in Flare::looks().into_iter().enumerate() {
        let same = Flare {
            amount: l.amount,
            position: l.position,
            center: l.center,
            follow_window: l.follow_window,
            from_light: l.from_light,
            ..look
        };
        if ui.toggle(row.column(i, 4, 6.0), name, *l == same) {
            let amount = if l.amount > 0.0 { l.amount } else { 1.0 };
            *l = Flare { amount, ..same };
        }
    }
    r.take_top(2.0);
    let mut area = r.take_top(150.0);
    let mut left = area.take_left(area.w * 0.5 - 10.0);
    area.take_left(20.0);
    let mut right = area;
    for (label, path, v, n) in [
        ("Amount", "amount", &mut l.amount, number(0.0, 4.0, 0.0)),
        ("Size", "size", &mut l.size, number(0.05, 4.0, 1.0)),
        ("Glare", "glare", &mut l.glare, number(0.0, 0.5, 0.04)),
        ("Spot", "spot", &mut l.spot, number(0.0, 8.0, 1.5)),
        ("Star", "star", &mut l.star, number(0.0, 8.0, 1.0)),
        ("Streak", "streak", &mut l.streak, number(0.0, 8.0, 0.0)),
    ] {
        ui.slider(left.take_top(25.0), label, &format!("flare.{path}"), v, &n);
    }
    let row = right.take_top(25.0);
    for (i, name) in ["X", "Y"].into_iter().enumerate() {
        let place = number(-4.0, 5.0, 0.25).decimals(3).speed(0.001);
        let path = format!("flare.position.{i}");
        ui.field(
            row.column(i, 2, 10.0),
            name,
            &path,
            &mut l.position[i],
            &place,
        );
    }
    let row = right.take_top(25.0);
    ui.check(row.column(0, 2, 6.0), "At the window", &mut l.follow_window);
    ui.check(row.column(1, 2, 6.0), "Lit by picture", &mut l.from_light);
    let mut blades = l.blades as f32;
    let row = right.take_top(25.0);
    for (i, label, path, v, n) in [
        (
            0,
            "Blades",
            "blades",
            &mut blades,
            number(3.0, 18.0, 6.0).decimals(0).speed(0.05),
        ),
        (
            1,
            "Turn",
            "rotation",
            &mut l.rotation,
            number(-180.0, 180.0, 10.0).decimals(0).speed(0.3),
        ),
        (2, "Uneven", "uneven", &mut l.uneven, UNIT),
    ] {
        ui.field(
            row.column(i, 3, 8.0),
            label,
            &format!("flare.{path}"),
            v,
            &n,
        );
    }
    l.blades = blades.round() as u32;
    let row = right.take_top(25.0);
    let size = number(0.0, 4.0, 0.35).speed(0.002);
    for (i, label, path, v, n) in [
        (0, "Rays", "star_size", &mut l.star_size, size),
        (
            1,
            "Line",
            "streak_size",
            &mut l.streak_size,
            number(0.0, 4.0, 0.8).speed(0.002),
        ),
        (
            2,
            "Wide",
            "stretch",
            &mut l.stretch,
            number(0.2, 5.0, 1.0).speed(0.004),
        ),
    ] {
        ui.field(
            row.column(i, 3, 8.0),
            label,
            &format!("flare.{path}"),
            v,
            &n,
        );
    }
    let tint = number(0.0, 2.0, 1.0).speed(0.004);
    for (name, color) in [
        ("color", &mut l.color),
        ("streak_color", &mut l.streak_color),
    ] {
        let row = right.take_top(25.0);
        for (i, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
            let label = if name == "color" {
                label
            } else {
                ["Line R", "G", "B"][i]
            };
            let path = format!("flare.{name}.{i}");
            ui.field(row.column(i, 3, 8.0), label, &path, &mut color[i], &tint);
        }
    }

    r.take_top(4.0);
    let most = Flare::MAX_GHOSTS;
    let Some(g) = one_of(ui, &mut r, &mut l.ghosts, chosen, most) else {
        return;
    };
    r.take_top(3.0);
    let row = r.take_top(24.0);
    for (i, (name, shape)) in [
        ("Disc", GhostShape::Disc),
        ("Blades", GhostShape::Blades),
        ("Corona", GhostShape::Corona),
    ]
    .into_iter()
    .enumerate()
    {
        if ui.toggle(row.column(i, 6, 6.0), name, g.shape == shape) {
            g.shape = shape;
        }
    }
    for (i, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        let path = format!("flare.ghosts.{chosen}.color.{i}");
        ui.field(
            row.column(i + 3, 6, 10.0),
            label,
            &path,
            &mut g.color[i],
            &tint,
        );
    }
    let rows = [r.take_top(24.0), r.take_top(24.0)];
    let light = || number(0.0, 4.0, 0.05).decimals(3).speed(0.0005);
    for (i, (label, path, v, n)) in [
        (
            "Place",
            "position",
            &mut g.position,
            number(-4.0, 6.0, 2.0).speed(0.004),
        ),
        (
            "Size",
            "size",
            &mut g.size,
            number(0.001, 2.0, 0.1).decimals(3).speed(0.0005),
        ),
        ("Middle", "middle", &mut g.middle, light()),
        ("Edge", "edge", &mut g.edge, light()),
        ("Soft", "softness", &mut g.softness, number(0.0, 1.0, 0.15)),
        ("Rainbow", "rainbow", &mut g.rainbow, SIGNED),
        ("Cut", "cut", &mut g.cut, SIGNED),
    ]
    .into_iter()
    .enumerate()
    {
        let path = format!("flare.ghosts.{chosen}.{path}");
        ui.field(rows[i / 4].column(i % 4, 4, 10.0), label, &path, v, &n);
    }
}

fn film(ui: &mut Ui, r: Rect, c: &mut Corrector) {
    let mut r = r;
    let row = r.take_top(24.0);
    for (i, (name, look, [grain, halation, mist], damage)) in film_looks().into_iter().enumerate() {
        if ui.toggle(row.column(i, 5, 6.0), name, c.film == look) {
            c.film = look;
            c.grain = Grain {
                amount: grain,
                ..Default::default()
            };
            c.glow = Glow {
                amount: halation,
                ..HALATION
            };
            c.mist.amount = mist;
            c.damage = damage;
        }
    }
    if ui.button(row.column(4, 5, 6.0), "Reset") {
        c.film = FilmLook::default();
        (c.grain, c.glow, c.mist, c.damage) = Default::default();
    }
    r.take_top(10.0);
    let mut left = r.take_left(r.w * 0.5 - 10.0);
    r.take_left(20.0);
    let mut right = r;
    let f = &mut c.film;
    for (label, path, v, n) in [
        ("Richness", "film.richness", &mut f.richness, SIGNED),
        ("Skin", "film.skin", &mut f.skin, SIGNED),
        ("Bleach", "film.bleach_bypass", &mut f.bleach_bypass, UNIT),
        ("Fade", "film.fade", &mut f.fade, UNIT),
        ("Split tone", "film.split_tone", &mut f.split_tone, UNIT),
        (
            "Shadows",
            "film.shadow_hue",
            &mut f.shadow_hue,
            number(0.0, 1.0, 0.53),
        ),
        (
            "Highlights",
            "film.highlight_hue",
            &mut f.highlight_hue,
            number(0.0, 1.0, 0.12),
        ),
        ("Dirt", "damage.dirt", &mut c.damage.dirt, UNIT),
        (
            "Scratches",
            "damage.scratches",
            &mut c.damage.scratches,
            UNIT,
        ),
    ] {
        ui.slider(left.take_top(26.0), label, path, v, &n);
    }
    for (label, path, v, n) in [
        (
            "Vignette",
            "film.vignette",
            &mut f.vignette,
            number(-2.0, 4.0, 0.0),
        ),
        (
            "Start",
            "film.vignette_size",
            &mut f.vignette_size,
            number(0.0, 1.0, 0.3),
        ),
        ("Flicker", "film.flicker", &mut f.flicker, UNIT),
        ("Weave", "film.weave", &mut f.weave, UNIT),
        ("Grain", "grain.amount", &mut c.grain.amount, UNIT),
        ("Mist", "mist.amount", &mut c.mist.amount, UNIT),
        ("Halation", "glow.amount", &mut c.glow.amount, UNIT),
        (
            "Bright dirt",
            "damage.bright",
            &mut c.damage.bright,
            number(0.0, 1.0, 0.3),
        ),
    ] {
        ui.slider(right.take_top(26.0), label, path, v, &n);
    }
    r = left;
    r.take_top(8.0);
    ui.note(
        r.take_top(18.0),
        "Grain, mist and glow have more",
        Align::Left,
    );
    ui.note(
        r.take_top(18.0),
        "settings in the Effects tab.",
        Align::Left,
    );
}

impl App {
    pub(crate) fn palettes(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        let left = r.take_left((r.w * 0.53).round());
        r.take_left(1.0);
        for (r, names, second) in [(left, &PRIMARY[..], false), (r, &SECONDARY[..], true)] {
            ui.d.fill(r, 0.0, PANEL);
            let head = rect(r.x, r.y, r.w, 28.0);
            ui.d.fill(head, 0.0, HEADER);
            let current = if second { self.secondary } else { self.primary };
            if let Some(t) = ui.tabs(head, names, current) {
                *(if second {
                    &mut self.secondary
                } else {
                    &mut self.primary
                }) = t;
                self.viewer.picker = Picker::None;
            }
        }
        let body = |r: Rect| {
            let mut r = r;
            r.take_top(28.0);
            r.inset(10.0)
        };
        let p = s.snapshot();
        let Some(shown) = self.shown(&p) else {
            if self.clip.is_some() {
                self.other_node(ui, s, body(left));
            }
            return;
        };
        let mut c = shown.clone();
        let area = body(left);
        let least = match self.primary {
            5 | 8 => ROOM,
            LIGHT if self.light_tool > STARBURST => ROOM,
            _ => 0.0,
        };
        let area = ui.room(("primary", self.primary), area, least);
        match self.primary {
            0 | 1 => self.primaries(ui, area, &mut c, p.color.timeline),
            2 => log(ui, area, &mut c),
            3 => hdr(ui, area, &mut c.hdr, &mut self.hdr_added),
            4 => mixer(ui, area, &mut c.mixer),
            5 => {
                let mut area = area;
                slice(ui, area.take_top(216.0), &mut c.slice);
                self.even_out(ui, area, &mut c, p.color.timeline);
            }
            6 => spaces(ui, s, area, &mut c),
            7 => self.raw(ui, s, area),
            8 => film(ui, area, &mut c),
            _ => self.lights(ui, area, &mut c),
        }
        ui.d.pop_clip();
        let area = body(r);
        let least = match self.secondary {
            3 | DEPTH => ROOM,
            KEY if c.matte.path.is_empty() => ROOM + 8.0,
            KEY => ROOM + 36.0,
            _ => 0.0,
        };
        let area = ui.room(("secondary", self.secondary), area, least);
        match self.secondary {
            0 => self.custom_curves(ui, area, &mut c.curves),
            1 => self.hue_curves(ui, area, &mut c.hue_curves),
            2 => self.warper(ui, area, &mut c.warper),
            3 => self.qualifier(ui, area, &mut c),
            WINDOWS => self.windows(ui, area, &mut c),
            OBJECT => self.object(ui, s, area, &mut c),
            6 => {
                let mut measure = false;
                let (tool, of_color) = (&mut self.detail_tool, &mut self.texture_color);
                if let Some(rest) = detail(ui, area, &mut c, tool, of_color, &mut measure) {
                    self.steady_light(ui, s, rest, &mut c.steady);
                }
                ui.d.pop_clip();
                if measure {
                    let (node, frame) = (self.node, self.frame);
                    self.act(move |a, s| {
                        a.target()
                            .map_or(Ok(()), |t| s.measure_noise(t, node, frame))
                    });
                }
            }
            7 => self.effects(ui, area, &mut c),
            KEY => self.key(ui, area, &mut c),
            DEPTH => self.depth(ui, s, area, &mut c),
            _ => self.sizing(ui, s, area, &mut c),
        }
        ui.d.pop_clip();
        if c != shown {
            let merge = App::merge_key(ui);
            self.commit(s, &shown, c, merge);
        }
    }

    fn primaries(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector, timeline: ColorSpace) {
        let mut r = r;
        let row = r.take_top(24.0);
        let (node, frame) = (self.node, self.frame);
        if ui.button(row.column(0, 6, 6.0), "Auto color") {
            self.act(move |a, s| a.target().map_or(Ok(()), |t| s.auto_color(t, node, frame)));
        }
        if ui.button(row.column(1, 6, 6.0), "Auto balance") {
            self.act(move |a, s| {
                a.target()
                    .map_or(Ok(()), |t| s.auto_balance(t, node, frame))
            });
        }
        let picking = self.viewer.picker == Picker::White;
        if ui.toggle(row.column(2, 6, 6.0), "Pick neutral", picking) {
            self.viewer.picker = if picking { Picker::None } else { Picker::White };
        }
        let mut soft = c.primaries.contrast_s_curve;
        if ui.toggle(row.column(3, 6, 6.0), "Soft contrast", soft) {
            soft = !soft;
        }
        c.primaries.contrast_s_curve = soft;
        let marking = matches!(self.viewer.picker, Picker::Chart(_));
        if ui.toggle(row.column(4, 6, 6.0), "Match chart", marking) {
            self.viewer.picker = if marking {
                Picker::None
            } else {
                Picker::Chart(Vec::new())
            };
        }
        if ui.button(row.column(5, 6, 6.0), "Reset") {
            c.primaries = Primaries::default();
        }
        r.take_top(4.0);
        let top = r.take_top(26.0);
        let bottom = r.take_bottom(26.0);
        primary_fields(ui, top, bottom, &mut c.primaries);
        r.take_bottom(4.0);
        r.take_top(2.0);
        let bars = self.primary == 1;
        if bars {
            let mut row = r.take_bottom(26.0);
            row.take_top(4.0);
            ui.note(row.take_left(90.0), "Printer points", Align::Left);
            let names = ["R", "G", "B", "All"];
            for (i, name) in names.into_iter().enumerate() {
                let cell = row.column(i, 4, 10.0);
                for (j, sign) in [(0, "−"), (1, "+")] {
                    let amount = if j == 0 { -1.0 } else { 1.0 };
                    let text = format!("{name} {sign}");
                    if ui.button(cell.column(j, 2, 3.0), &text) {
                        let points = std::array::from_fn(|k| match i {
                            3 => amount,
                            _ if i == k => amount,
                            _ => 0.0,
                        });
                        c.add_printer_points(timeline, points);
                    }
                }
            }
        }
        for (i, (label, path, w, n, reach)) in
            primary_wheels(&mut c.primaries).into_iter().enumerate()
        {
            let mut cell = r.column(i, 4, 14.0);
            if heading(ui, cell.take_top(20.0), label, path) {
                *w = Wheel::neutral(n.neutral);
            }
            let level = match path {
                "primaries.lift" => Some(Level::Black),
                "primaries.gain" => Some(Level::White),
                _ => None,
            };
            if let Some(level) = level {
                let picking = self.viewer.picker == Picker::Level(level);
                let b = rect(cell.x, cell.y - 20.0, 38.0, 18.0);
                if ui.toggle(b, "Pick", picking) {
                    self.viewer.picker = if picking {
                        Picker::None
                    } else {
                        Picker::Level(level)
                    };
                }
            }
            channel_fields(ui, cell.take_bottom(24.0), path, w, &n);
            cell.take_bottom(3.0);
            let mut dial = cell.take_bottom(18.0);
            ui.value(
                dial.take_right(46.0),
                &format!("{path}.master"),
                &mut w.master,
                &n,
            );
            dial.take_right(4.0);
            ui.jog(dial, &format!("{path}.master"), &mut w.master, &n);
            cell.take_bottom(6.0);
            if !bars {
                wheel(ui, cell, path, [&mut w.r, &mut w.g, &mut w.b], reach);
                continue;
            }
            for (j, (name, color)) in CHANNELS.into_iter().enumerate() {
                let slot = cell.column(j, 4, 8.0);
                let bar = rect(slot.center()[0] - 7.0, slot.y, 14.0, slot.h);
                let v = channel(w, name);
                let res = ui.interact(id(("bar", path, name)), bar);
                if res.double {
                    *v = n.neutral;
                } else if res.held {
                    let fine = if ui.i.mods.shift { 0.1 } else { 1.0 };
                    *v = (*v - res.drag[1] / bar.h * reach * 2.0 * fine).clamp(n.min, n.max);
                }
                let at = |v: f32| {
                    bar.center()[1] - ((v - n.neutral) / reach).clamp(-1.0, 1.0) * bar.h * 0.5
                };
                ui.d.fill(bar, 3.0, FIELD);
                let (a, b) = (at(n.neutral), at(*v));
                ui.d.fill(
                    rect(bar.x, a.min(b), bar.w, (a - b).abs()),
                    0.0,
                    alpha(color, 0.7),
                );
                ui.d.fill(
                    rect(bar.x - 3.0, b - 1.5, bar.w + 6.0, 3.0),
                    1.5,
                    if res.hover || res.held { BRIGHT } else { color },
                );
            }
        }
    }

    fn custom_curves(&mut self, ui: &mut Ui, r: Rect, c: &mut Curves) {
        let mut r = r;
        let mut side = r.take_right(150.0);
        r.take_right(12.0);
        let names = ["Master", "Luminance", "Red", "Green", "Blue"];
        let colors = [BRIGHT, WARN, RED, GREEN, BLUE];
        for (i, name) in names.into_iter().enumerate() {
            if ui.toggle(side.take_top(24.0), name, self.channel == i) {
                self.channel = i;
            }
            side.take_top(3.0);
        }
        let list = [&mut c.master, &mut c.y, &mut c.r, &mut c.g, &mut c.b];
        for (i, curve_i) in list.into_iter().enumerate() {
            if i == self.channel {
                curve(ui, r, names[i], curve_i, &IDENTITY, colors[i]);
            } else if !curve_i.is_empty() {
                let y = curve_i.sample(96, Domain::Straight);
                let line: Vec<_> = y
                    .iter()
                    .enumerate()
                    .map(|(j, v)| {
                        [
                            r.x + j as f32 / 95.0 * r.w,
                            r.bottom() - v.clamp(0.0, 1.0) * r.h,
                        ]
                    })
                    .collect();
                ui.d.polyline(&line, 1.0, alpha(colors[i], 0.45));
            }
        }
        side.take_top(4.0);
        if ui.button(side.take_top(24.0), "Reset curve") {
            *[&mut c.master, &mut c.y, &mut c.r, &mut c.g, &mut c.b][self.channel] =
                Curve::default();
        }
        ui.field(
            side.take_top(26.0),
            "Intensity",
            "curves.intensity",
            &mut c.intensity,
            &number(0.0, 1.0, 1.0).speed(0.002),
        );
        if let Some(i) = self.channel.checked_sub(1) {
            ui.field(
                side.take_top(26.0),
                "Strength",
                &format!("curves.mirror.{i}"),
                &mut c.mirror[i],
                &number(-1.0, 1.0, 1.0).speed(0.004),
            );
        }
        let mut on = c.soft_clip.is_some();
        if ui.check(side.take_top(24.0), "Soft clip", &mut on) {
            c.soft_clip = on.then(SoftClip::default);
        }
        if let Some(k) = &mut c.soft_clip {
            let n = number(0.0, 1.0, 1.0).decimals(3).speed(0.001);
            for (label, name, v, n) in [
                ("Low", "low", &mut k.low, &UNIT),
                ("Low soft", "low_soft", &mut k.low_soft, &UNIT),
                ("High", "high", &mut k.high, &n),
                ("High soft", "high_soft", &mut k.high_soft, &UNIT),
            ] {
                ui.field(
                    side.take_top(23.0),
                    label,
                    &format!("curves.soft_clip.{name}"),
                    v,
                    n,
                );
            }
        }
    }

    fn hue_curves(&mut self, ui: &mut Ui, r: Rect, h: &mut HueCurves) {
        let mut r = r;
        let row = r.take_top(24.0);
        let names = [
            "Hue / Hue",
            "Hue / Sat",
            "Hue / Lum",
            "Lum / Sat",
            "Sat / Sat",
            "Sat / Lum",
        ];
        for (i, name) in names.into_iter().enumerate() {
            if ui.toggle(row.column(i, 6, 4.0), name, self.hue_curve == i) {
                self.hue_curve = i;
            }
        }
        let foot = r.take_bottom(24.0);
        let picking = self.viewer.picker == Picker::HueCurve;
        if self.hue_curve < 3 && ui.toggle(foot.column(0, 3, 6.0), "Pick from picture", picking) {
            self.viewer.picker = if picking {
                Picker::None
            } else {
                Picker::HueCurve
            };
        }
        let i = self.hue_curve;
        let (c, axis) = hue_curve(h, i);
        if ui.button(foot.column(2, 3, 6.0), "Reset curve") {
            *c = Curve::default();
        }
        r = rect(r.x, r.y + 8.0, r.w, r.h - 16.0);
        match i {
            0..=2 => ui.d.hue_strip(r, 0.0, 0.55, 0.75),
            3 => ui.d.ramp(r, 0.0, [0.32, 0.32, 0.32, 1.0]),
            _ => {
                ui.d.saturation_ramp(r, 0.0, 0.0);
                ui.d.fill(r, 0.0, [0.0, 0.0, 0.0, 0.62]);
            }
        }
        curve(ui, r, names[i], c, axis, BRIGHT);
    }

    fn warper(&mut self, ui: &mut Ui, r: Rect, w: &mut ColorWarper) {
        let mut r = r;
        let mut side = r.take_right(170.0);
        r.take_right(12.0);
        let row = side.take_top(24.0);
        for (i, name) in ["Hue", "C–L 1", "C–L 2", "Pins"].into_iter().enumerate() {
            if ui.toggle(row.column(i, 4, 3.0), name, self.warp_grid == i) {
                self.warp_grid = i;
                self.viewer.picker = Picker::None;
            }
        }
        side.take_top(6.0);
        if self.warp_grid == PINS {
            self.warper_pins(ui, r, side, w);
            return;
        }
        if let Some(i) = self.warp_grid.checked_sub(1) {
            let grid = &mut w.chroma_luma[i];
            axis_warper(ui, r, grid, i);
            ui.field(
                side.take_top(26.0),
                "Hue",
                &format!("warper.chroma_luma.{i}.axis"),
                &mut grid.axis,
                &number(0.0, 360.0, if i == 0 { 50.0 } else { 145.0 })
                    .decimals(0)
                    .speed(0.5),
            );
            ui.note(
                side.take_top(20.0),
                "Across: chroma. Up: luma.",
                Align::Left,
            );
            side.take_top(8.0);
            if ui.button(side.take_top(24.0), "Reset") {
                grid.points.clear();
            }
            return;
        }
        warper(ui, r, w, &mut self.warp);
        ui.note(
            side.take_top(20.0),
            "Grid (changing it resets)",
            Align::Left,
        );
        let grids = [(6, 4), (8, 4), (12, 6), (16, 8), (24, 8)];
        let shown = format!("{} hues × {}", w.hue_steps, w.sat_steps);
        let options = || grids.map(|(h, s)| format!("{h} hues × {s}")).to_vec();
        if let Some(i) = ui.dropdown(side.take_top(24.0), "warp grid", &shown, options, None) {
            *w = ColorWarper {
                hue_steps: grids[i].0,
                sat_steps: grids[i].1,
                points: Vec::new(),
                pins: w.pins.clone(),
                chroma_luma: w.chroma_luma.clone(),
            };
            self.warp = None;
        }
        side.take_top(8.0);
        if let Some((h, s)) = self
            .warp
            .filter(|v| v.0 < w.hue_steps && v.1 <= w.sat_steps)
        {
            let mut p = w.points.iter().find(|p| (p.hue, p.sat) == (h, s)).copied();
            let now = p.get_or_insert(crispen::core::grade::WarpPoint {
                hue: h,
                sat: s,
                dx: 0.0,
                dy: 0.0,
                lum: 0.0,
            });
            let lum = now.lum;
            ui.field(
                side.take_top(26.0),
                "Brightness",
                "warp lum",
                &mut now.lum,
                &number(-3.0, 3.0, 0.0).speed(0.01),
            );
            if now.lum != lum {
                warp_point(w, h, s).lum = now.lum;
            }
        } else {
            ui.note(
                side.take_top(20.0),
                "Drag a point to move a color.",
                Align::Left,
            );
        }
        side.take_top(8.0);
        if ui.button(side.take_top(24.0), "Reset") {
            w.points.clear();
        }
    }

    fn warper_pins(&mut self, ui: &mut Ui, r: Rect, side: Rect, w: &mut ColorWarper) {
        let mut side = side;
        pins(ui, r, w, &mut self.pin);
        let picking = self.viewer.picker == Picker::Pin;
        if ui.toggle(side.take_top(24.0), "Pick from picture", picking) {
            self.viewer.picker = if picking { Picker::None } else { Picker::Pin };
        }
        side.take_top(6.0);
        let Some(p) = w.pins.get_mut(self.pin) else {
            ui.note(side.take_top(20.0), "Click a color to pin it.", Align::Left);
            return;
        };
        let normal = WarpPin::default();
        for (label, name, v, n) in [
            (
                "Range",
                "range",
                &mut p.range,
                &number(0.01, 1.0, normal.range),
            ),
            (
                "Exposure",
                "exposure",
                &mut p.exposure,
                &number(-3.0, 3.0, 0.0),
            ),
            ("Low tones", "low", &mut p.low, &number(0.0, 1.0, 1.0)),
            ("High tones", "high", &mut p.high, &number(0.0, 1.0, 1.0)),
            (
                "Tone pivot",
                "pivot",
                &mut p.pivot,
                &number(0.0, 1.5, normal.pivot),
            ),
        ] {
            let path = format!("warper.pins.{}.{name}", self.pin);
            ui.field(side.take_top(24.0), label, &path, v, n);
        }
        side.take_top(6.0);
        if ui.button(side.take_top(24.0), "Remove pin") {
            w.pins.remove(self.pin);
            self.pin = 0;
        }
    }

    fn qualifier(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut r = r;
        let row = r.take_top(24.0);
        let screen = c.screen.enabled;
        let picking = matches!(self.viewer.picker, Picker::Key(_) | Picker::Screen);
        let name = if screen { "Pick screen" } else { "Pick colors" };
        if ui.toggle(row.column(0, 5, 6.0), name, picking) {
            match screen {
                true if picking => self.viewer.picker = Picker::None,
                true => self.viewer.picker = Picker::Screen,
                false => self.start_picking(c),
            }
        }
        let q = &mut c.qualifier;
        let modes = [
            ("HSL", QualifierMode::Hsl),
            ("RGB", QualifierMode::Rgb),
            ("Luma", QualifierMode::Luma),
            ("3D", QualifierMode::ThreeD),
        ];
        let mut names = modes.map(|m| m.0).to_vec();
        names.push("Screen");
        let now = match modes.iter().position(|m| m.1 == q.mode) {
            Some(i) if !screen => i,
            _ => modes.len(),
        };
        if let Some(i) = ui.dropdown(
            row.column(1, 5, 6.0),
            "key mode",
            names[now],
            || names.iter().map(|n| n.to_string()).collect(),
            Some(now),
        ) {
            c.screen.enabled = i == modes.len();
            if c.screen.enabled != screen {
                self.viewer.picker = Picker::None;
            }
            match modes.get(i) {
                Some(m) => q.mode = m.1,
                None => q.enabled = false,
            }
        }
        self.viewer.strokes = q.mode == QualifierMode::ThreeD;
        let shown = self.viewer.matte_shown();
        if ui.toggle(row.column(2, 5, 6.0), "Show matte", shown) {
            self.viewer.show_matte(!shown);
        }
        let invert = match screen {
            true => &mut c.screen.invert,
            false => &mut q.invert,
        };
        if ui.toggle(row.column(3, 5, 6.0), "Invert", *invert) {
            *invert ^= true;
        }
        if ui.button(row.column(4, 5, 6.0), "Clear") {
            (*q, c.screen) = (Qualifier::default(), ScreenKey::default());
        }
        if screen {
            r.take_top(6.0);
            return self.screen_key(ui, r, c);
        }
        r.take_top(6.0);
        let mut side = r.take_right(r.w * 0.41);
        r.take_right(16.0);
        ui.check(
            r.take_top(22.0),
            "Limit this node to the selected colors",
            &mut q.enabled,
        );
        let before = q.clone();
        let mut line = |ui: &mut Ui, f: &mut dyn FnMut(&mut Ui, Rect)| {
            f(ui, r.take_top(62.0));
            r.take_top(3.0);
        };
        let grey = [1.0, 1.0, 1.0, 1.0];
        match q.mode {
            QualifierMode::Hsl => {
                line(ui, &mut |ui, r| hue_band(ui, r, q));
                line(ui, &mut |ui, r| {
                    band(
                        ui,
                        r,
                        "Saturation",
                        "qualifier.saturation",
                        &mut q.saturation,
                        [0.9, 0.35, 0.3, 1.0],
                    )
                });
                line(ui, &mut |ui, r| {
                    band(
                        ui,
                        r,
                        "Luminance",
                        "qualifier.luminance",
                        &mut q.luminance,
                        grey,
                    )
                });
            }
            QualifierMode::Rgb => {
                line(ui, &mut |ui, r| {
                    band(ui, r, "Red", "qualifier.red", &mut q.red, RED)
                });
                line(ui, &mut |ui, r| {
                    band(ui, r, "Green", "qualifier.green", &mut q.green, GREEN)
                });
                line(ui, &mut |ui, r| {
                    band(ui, r, "Blue", "qualifier.blue", &mut q.blue, BLUE)
                });
            }
            QualifierMode::Luma => {
                line(ui, &mut |ui, r| {
                    band(
                        ui,
                        r,
                        "Luminance",
                        "qualifier.luminance",
                        &mut q.luminance,
                        grey,
                    )
                });
            }
            QualifierMode::ThreeD => {
                let (strokes, colors) = q
                    .key_strokes()
                    .fold((0, 0), |(n, c), s| (n + 1, c + s.0.len()));
                let many = |n: usize| if n == 1 { "" } else { "s" };
                let text = format!(
                    "{strokes} stroke{} with {colors} color{}",
                    many(strokes),
                    many(colors)
                );
                line(ui, &mut |ui, r| {
                    let mut r = r;
                    ui.note(r.take_top(24.0), &text, Align::Left);
                    let row = r.take_top(24.0);
                    let shapes = [
                        ("Flat", KeyShape::Flat),
                        ("Soft", KeyShape::Soft),
                        ("Tight", KeyShape::Tight),
                        ("Luma", KeyShape::Luma),
                    ];
                    for (i, (name, shape)) in shapes.into_iter().enumerate() {
                        if ui.button(row.column(i, 4, 6.0), name) {
                            q.set_shape(shape);
                        }
                    }
                });
                let rows = [
                    vec![
                        ("Color", "tolerance", &mut q.tolerance, 0.015),
                        ("Soft", "softness", &mut q.softness, 0.2),
                    ],
                    vec![
                        ("Luma", "luma_tolerance", &mut q.luma_tolerance, 0.0),
                        ("Soft", "luma_softness", &mut q.luma_softness, 0.22),
                        ("Round", "luma_round", &mut q.luma_round, 0.0),
                    ],
                ];
                for mut row in rows {
                    let short = row.len() < 3;
                    line(ui, &mut |ui, r| {
                        let mut r = r;
                        let r = r.take_top(ROW);
                        if short {
                            ui.check(r.column(2, 3, 12.0), "Adaptive", &mut q.adaptive);
                        }
                        for (i, (label, name, v, normal)) in row.iter_mut().enumerate() {
                            ui.field(
                                r.column(i, 3, 12.0),
                                label,
                                &format!("qualifier.{name}"),
                                v,
                                &number(0.0, 1.0, *normal).decimals(3).speed(0.0005),
                            );
                        }
                    });
                }
            }
        }
        // Moving a selection control means the selection is wanted.
        if *q != before {
            q.enabled = true;
        }
        ui.note(side.take_top(20.0), "Matte cleanup", Align::Left);
        let f = &mut q.finesse;
        let small = number(0.0, 0.1, 0.0).decimals(3).speed(0.0001);
        let radius = number(-0.05, 0.05, 0.0).decimals(3).speed(0.0001);
        let high = number(0.0, 1.0, 1.0).speed(0.002);
        let tone = number(0.0, 2.0, 1.0).speed(0.002);
        let rows = [
            [
                ("Denoise", "denoise", &mut f.denoise, &UNIT),
                ("Shadow", "shadow", &mut f.shadow, &tone),
            ],
            [
                ("Grow", "shrink_grow", &mut f.shrink_grow, &radius),
                ("Midtone", "midtone", &mut f.midtone, &tone),
            ],
            [
                ("Open / close", "open_close", &mut f.open_close, &radius),
                ("Highlight", "highlight", &mut f.highlight, &tone),
            ],
            [
                ("Black clip", "black_clip", &mut f.black_clip, &UNIT),
                ("White clip", "white_clip", &mut f.white_clip, &high),
            ],
            [
                ("Clean black", "clean_black", &mut f.clean_black, &UNIT),
                ("Clean white", "clean_white", &mut f.clean_white, &UNIT),
            ],
            [
                ("Blur", "blur", &mut f.blur, &small),
                ("In / out", "in_out", &mut f.in_out, &SIGNED),
            ],
            [
                ("Pre-filter", "pre_filter", &mut f.pre_filter, &UNIT),
                ("Post-filter", "post_filter", &mut f.post_filter, &UNIT),
            ],
        ];
        for row in rows {
            let r = side.take_top(25.0);
            for (i, (label, name, v, n)) in row.into_iter().enumerate() {
                let path = format!("qualifier.finesse.{name}");
                ui.field(r.column(i, 2, 8.0), label, &path, v, n);
            }
        }
        let row = side.take_top(25.0);
        ui.field(
            row.column(0, 2, 8.0),
            "Edge fit",
            "qualifier.finesse.edge_fit",
            &mut f.edge_fit,
            &UNIT,
        );
        let row = side.take_top(25.0);
        let d = &mut c.despill;
        ui.field(
            row.column(0, 2, 8.0),
            "Despill",
            "despill.amount",
            &mut d.amount,
            &UNIT,
        );
        ui.field(
            row.column(1, 2, 8.0),
            "Hue",
            "despill.hue",
            &mut d.hue,
            &number(0.0, 1.0, 0.396).decimals(3).speed(0.0005),
        );
        let row = side.take_top(25.0);
        for (i, (name, hue)) in [("Green screen", 0.396), ("Blue screen", 0.733)]
            .into_iter()
            .enumerate()
        {
            if ui.button(row.column(i, 2, 8.0), name) {
                *d = Despill { amount: 1.0, hue };
            }
        }
    }

    /// Bringing colors closer to a picked one.
    fn even_out(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector, timeline: ColorSpace) {
        let mut r = r;
        r.take_top(6.0);
        if heading(ui, r.take_top(24.0), "Even out", "even_out") {
            c.even_out = EvenOut::default();
        }
        let mut row = r.take_top(26.0);
        let picking = self.viewer.picker == Picker::EvenOut;
        if ui.toggle(row.take_left(100.0), "Pick color", picking) {
            self.viewer.picker = if picking {
                Picker::None
            } else {
                Picker::EvenOut
            };
        }
        row.take_left(8.0);
        let swatch = row.take_left(44.0).inset(2.0);
        let e = &mut c.even_out;
        if e.color == [0.0; 3] {
            ui.d.stroke(swatch, 3.0, 1.0, LINE);
        } else {
            let gamut = c.color_space.unwrap_or(timeline).gamut;
            let [r, g, b] = to_screen(gamut, e.color);
            ui.d.fill(swatch, 3.0, [r, g, b, 1.0]);
        }
        row.take_left(12.0);
        fields(
            ui,
            row,
            "even_out",
            [
                ("Hue", "hue", &mut e.hue, UNIT),
                ("Saturation", "saturation", &mut e.saturation, UNIT),
                ("Luminance", "luminance", &mut e.luminance, UNIT),
            ],
        );
    }

    /// The controls for a green or blue screen.
    fn screen_key(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut r = r;
        let s = &mut c.screen;
        let found = s.color == [0.0; 3];
        let text = match found {
            true => "The screen's color is found in every frame. Pick it if that goes wrong.",
            false => "Keys what stands in front of the picked color.",
        };
        ui.note(r.take_top(24.0), text, Align::Left);
        let row = r.take_top(26.0);
        if ui.toggle(row.column(0, 3, 6.0), "Find screen", found) {
            s.color = [0.0; 3];
        }
        if ui.button(row.column(1, 3, 6.0), "Cut out") {
            let node = self.node;
            self.act(move |a, s| {
                let Some(t) = a.target() else { return Ok(()) };
                s.edit_graph(t, |g| g.connect_alpha(Some(node)))?;
                a.say("The finished picture is transparent where the screen was");
                Ok(())
            });
        }
        r.take_top(6.0);
        let mut left = r.take_left(r.w * 0.5 - 10.0);
        r.take_left(20.0);
        let mut right = r;
        let part = |neutral| number(0.0, 1.0, neutral);
        let small = |low, high| number(low, high, 0.0).decimals(3).speed(0.0002);
        for (name, path, v, n) in [
            ("Black clip", "black", &mut s.black, part(0.03)),
            ("White clip", "white", &mut s.white, part(0.95)),
            (
                "Grow",
                "shrink_grow",
                &mut s.shrink_grow,
                small(-0.05, 0.05),
            ),
            ("Softness", "blur", &mut s.blur, small(0.0, 0.1)),
        ] {
            ui.slider(left.take_top(26.0), name, &format!("screen.{path}"), v, &n);
        }
        for (name, path, v, n) in [
            ("Remove spill", "spill", &mut s.spill, part(1.0)),
            ("Spare yellow", "spare", &mut s.spare, part(0.5)),
        ] {
            ui.slider(right.take_top(26.0), name, &format!("screen.{path}"), v, &n);
        }
    }

    fn windows(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut r = r;
        let row = r.take_top(24.0);
        let shapes = [
            ("Circle", WindowShape::Circle { softness: 0.1 }),
            (
                "Linear",
                WindowShape::Linear {
                    softness: [0.03; 4],
                },
            ),
            ("Gradient", WindowShape::Gradient { softness: 0.4 }),
        ];
        for (i, (name, shape)) in shapes.into_iter().enumerate() {
            if ui.button(row.column(i, 5, 6.0), name) {
                self.add_window(Window {
                    shape,
                    ..Window::default()
                });
            }
        }
        for (i, name) in ["Polygon", "Curve"].into_iter().enumerate() {
            let smooth = i == 1;
            let on = matches!(self.viewer.picker, Picker::Pen { smooth: s, .. } if s == smooth);
            if ui.toggle(row.column(3 + i, 5, 6.0), name, on) {
                self.viewer.picker = if on {
                    Picker::None
                } else {
                    Picker::Pen {
                        smooth,
                        points: Vec::new(),
                    }
                };
            }
        }
        r.take_top(8.0);
        let mut list = r.take_left(r.w * 0.34);
        r.take_left(14.0);
        let all = list;
        if c.windows.is_empty() {
            ui.note(
                list.take_top(20.0),
                "Add a shape to grade only part of",
                Align::Left,
            );
            ui.note(list.take_top(18.0), "the picture.", Align::Left);
            return;
        }
        self.window = self.window.min(c.windows.len() - 1);
        let offset = ui.scroll("windows", all, c.windows.len() as f32 * ROW);
        ui.d.push_clip(all);
        for (i, w) in c.windows.iter_mut().enumerate() {
            let line = rect(
                list.x,
                list.y + i as f32 * ROW - offset,
                list.w - 6.0,
                ROW - 2.0,
            );
            let kind = match w.shape {
                WindowShape::Circle { .. } => "Circle",
                WindowShape::Linear { .. } => "Linear",
                WindowShape::Polygon { .. } => "Polygon",
                WindowShape::Curve { .. } => "Curve",
                WindowShape::Gradient { .. } => "Gradient",
            };
            if self.window == i {
                ui.d.fill(line, 3.0, ACCENT_DARK);
            }
            ui.check(rect(line.x + 5.0, line.y, 18.0, line.h), "", &mut w.enabled);
            let name = rect(line.x + 28.0, line.y, line.w - 28.0, line.h);
            ui.d.text(
                name,
                &format!("{} {kind}", i + 1),
                NORMAL,
                TEXT,
                Align::Left,
            );
            if ui.interact(id(("window", i)), name).clicked {
                self.window = i;
            }
        }
        ui.d.pop_clip();

        let i = self.window;
        let path = |name: &str| format!("windows.{i}.{name}");
        let w = &mut c.windows[i];
        let place = number(-1.0, 2.0, 0.5).decimals(3).speed(0.001);
        let extent = number(0.002, 4.0, 0.25).decimals(3).speed(0.001);
        let soft = number(0.0, 1.0, 0.1).decimals(3).speed(0.001);
        let mut row = r.take_top(26.0);
        ui.field(
            row.column(0, 3, 12.0),
            "X",
            &path("center.0"),
            &mut w.center[0],
            &place,
        );
        ui.field(
            row.column(1, 3, 12.0),
            "Y",
            &path("center.1"),
            &mut w.center[1],
            &place,
        );
        ui.field(
            row.column(2, 3, 12.0),
            "Rotate",
            &path("rotation"),
            &mut w.rotation,
            &number(-180.0, 180.0, 0.0).decimals(1).speed(0.3),
        );
        row = r.take_top(26.0);
        ui.field(
            row.column(0, 3, 12.0),
            "Width",
            &path("size.0"),
            &mut w.size[0],
            &extent,
        );
        ui.field(
            row.column(1, 3, 12.0),
            "Height",
            &path("size.1"),
            &mut w.size[1],
            &extent,
        );
        ui.field(
            row.column(2, 3, 12.0),
            "Opacity",
            &path("opacity"),
            &mut w.opacity,
            &number(0.0, 1.0, 1.0).speed(0.002),
        );
        row = r.take_top(26.0);
        match &mut w.shape {
            WindowShape::Linear { softness } => {
                for (j, name) in ["Soft L", "Soft R", "Soft T", "Soft B"]
                    .into_iter()
                    .enumerate()
                {
                    ui.field(
                        row.column(j, 4, 8.0),
                        name,
                        &path(&format!("shape.softness.{j}")),
                        &mut softness[j],
                        &soft,
                    );
                }
            }
            WindowShape::Polygon {
                softness, inside, ..
            }
            | WindowShape::Curve {
                softness, inside, ..
            } => {
                let sides = [
                    ("Soft in", "inside", inside),
                    ("Soft out", "softness", softness),
                ];
                for (j, (name, field, value)) in sides.into_iter().enumerate() {
                    let path = path(&format!("shape.{field}"));
                    ui.field(row.column(j, 3, 12.0), name, &path, value, &soft);
                }
            }
            WindowShape::Circle { softness } | WindowShape::Gradient { softness } => {
                ui.field(
                    row.column(0, 3, 12.0),
                    "Softness",
                    &path("shape.softness"),
                    softness,
                    &soft,
                );
            }
        }
        r.take_top(4.0);
        row = r.take_top(24.0);
        let modes = [
            ("Add", WindowMode::Add),
            ("Subtract", WindowMode::Subtract),
            ("Intersect", WindowMode::Intersect),
        ];
        let now = modes.iter().position(|m| m.1 == w.mode).unwrap_or(0);
        if let Some(j) = ui.dropdown(
            row.column(0, 4, 8.0),
            "window mode",
            modes[now].0,
            || modes.map(|m| m.0.to_owned()).to_vec(),
            Some(now),
        ) {
            w.mode = modes[j].1;
        }
        if ui.toggle(row.column(1, 4, 8.0), "Invert", w.invert) {
            w.invert ^= true;
        }
        let other = w.shape.as_curve().is_some();
        if ui.button_if(row.column(2, 4, 8.0), "To curve", other) {
            w.to_curve();
        }
        let remove = ui.button(row.column(3, 4, 8.0), "Delete");
        r.take_top(6.0);
        row = r.take_top(24.0);
        let (node, frame) = (self.node, self.frame);
        let here = w.poses.iter().any(|p| p.frame == frame);
        let text = match w.poses.len() {
            0 => "Shape stays".to_owned(),
            1 => "Shape: 1 key".to_owned(),
            n => format!("Shape: {n} keys"),
        };
        ui.note(row.column(0, 4, 8.0), &text, Align::Left);
        if ui.button_if(row.column(1, 4, 8.0), "Key shape", !here) {
            self.act(move |a, s| {
                a.target()
                    .map_or(Ok(()), |t| s.pose_window(t, node, i, frame))
            });
        }
        for (j, name, on, at) in [
            (2, "Unkey", here, Some(frame)),
            (3, "Unkey all", !w.poses.is_empty(), None),
        ] {
            if ui.button_if(row.column(j, 4, 8.0), name, on) {
                self.act(move |a, s| {
                    a.target()
                        .map_or(Ok(()), |t| s.remove_window_pose(t, node, i, at))
                });
            }
        }
        r.take_top(6.0);
        let text = match w.track.len() {
            0 => "Tracker: follow the content under the window".to_owned(),
            n => format!("Tracker: {n} frames recorded"),
        };
        ui.note(r.take_top(20.0), &text, Align::Left);
        row = r.take_top(24.0);
        let f = &mut self.follows;
        for (j, (name, on)) in [
            ("Pan", &mut f.pan),
            ("Tilt", &mut f.tilt),
            ("Zoom", &mut f.zoom),
            ("Rotate", &mut f.rotate),
            ("Perspective", &mut f.perspective),
        ]
        .into_iter()
        .enumerate()
        {
            if ui.toggle(row.column(j, 5, 6.0), name, *on) {
                *on ^= true;
            }
        }
        r.take_top(6.0);
        row = r.take_top(24.0);
        let running = self.tracking.is_some();
        for (j, (name, forward)) in [("Track back", false), ("Track forward", true)]
            .into_iter()
            .enumerate()
        {
            if ui.button_if(row.column(j * 2, 4, 6.0), name, !running)
                && let Some(target) = self.target()
            {
                self.playing = None;
                let key = format!("track {}", ui.s.press);
                self.tracking = Some(Tracking {
                    target,
                    node: self.node,
                    window: i,
                    forward,
                    tracker: None,
                    key,
                });
            }
        }
        if ui.button_if(row.column(1, 4, 6.0), "Stop", running) {
            self.tracking = None;
        }
        if ui.button_if(row.column(3, 4, 6.0), "Clear", !w.track.is_empty()) {
            w.track.clear();
        }
        if remove {
            c.windows.remove(i);
        }
    }

    fn lights(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut r = r;
        let mut row = r.take_top(24.0);
        let reset = row.take_right(80.0);
        row.take_right(10.0);
        let tools = ["Light rays", "Starburst", "Reflections", "Lens flare"];
        for (i, name) in tools.into_iter().enumerate() {
            if ui.toggle(row.column(i, 4, 6.0), name, self.light_tool == i) {
                self.light_tool = i;
            }
        }
        let reset = ui.button(reset, "Reset");
        r.take_top(4.0);
        if self.light_tool == 0 {
            light_rays(ui, r, c);
            if reset {
                c.rays = Rays::default();
            }
        } else if self.light_tool == STARBURST {
            starburst(ui, r, &mut c.starburst);
            if reset {
                c.starburst = Starburst::default();
            }
        } else if self.light_tool == REFLECTIONS {
            reflections(ui, r, &mut c.reflections, &mut self.ghost);
            if reset {
                c.reflections = Reflections::default();
            }
        } else {
            lens_flare(ui, r, &mut c.flare, &mut self.ghost);
            if reset {
                c.flare = Flare::default();
            }
        }
    }

    fn effects(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut area = r;
        let mut left = area.take_left(r.w * 0.5 - 10.0);
        area.take_left(20.0);
        let mut right = area;
        left = ui.room("effects left", left, ROOM);
        if heading(ui, left.take_top(22.0), "Glow and halation", "glow") {
            c.glow = Glow::default();
        }
        let g = &mut c.glow;
        let tint = number(0.0, 2.0, 1.0).speed(0.004);
        ui.slider(
            left.take_top(26.0),
            "Amount",
            "glow.amount",
            &mut g.amount,
            &number(0.0, 2.0, 0.0),
        );
        ui.slider(
            left.take_top(26.0),
            "Threshold",
            "glow.threshold",
            &mut g.threshold,
            &number(-4.0, 6.0, 2.0).decimals(1),
        );
        ui.slider(
            left.take_top(26.0),
            "Radius",
            "glow.radius",
            &mut g.radius,
            &number(0.0, 0.2, 0.02).decimals(3),
        );
        let row = left.take_top(26.0);
        for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
            ui.field(
                row.column(i, 3, 8.0),
                name,
                &format!("glow.tint.{i}"),
                &mut g.tint[i],
                &tint,
            );
        }
        left.take_top(8.0);
        if ui.button(left.take_top(24.0), "Halation preset") {
            *g = HALATION;
        }
        left.take_top(3.0);
        if heading(ui, left.take_top(22.0), "Mist", "mist") {
            c.mist = Mist::default();
        }
        ui.slider(
            left.take_top(26.0),
            "Amount",
            "mist.amount",
            &mut c.mist.amount,
            &number(0.0, 1.0, 0.0),
        );
        ui.slider(
            left.take_top(26.0),
            "Radius",
            "mist.radius",
            &mut c.mist.radius,
            &number(0.0, 0.2, 0.02).decimals(3),
        );
        left.take_top(3.0);
        if heading(ui, left.take_top(22.0), "Dehaze", "dehaze") {
            c.dehaze = Dehaze::default();
        }
        ui.slider(
            left.take_top(26.0),
            "Amount",
            "dehaze.amount",
            &mut c.dehaze.amount,
            &number(-1.0, 1.0, 0.0),
        );
        let row = left.take_top(26.0);
        let picking = self.viewer.picker == Picker::Haze;
        if ui.toggle(row.column(0, 2, 6.0), "Pick haze", picking) {
            self.viewer.picker = if picking { Picker::None } else { Picker::Haze };
        }
        let found = c.dehaze.color == [0.0; 3];
        if ui.toggle(row.column(1, 2, 6.0), "Find haze", found) {
            c.dehaze.color = [0.0; 3];
        }
        ui.d.pop_clip();
        // Three headings, twelve rows and what lies between them, and the last tools.
        let height = 3.0 * 22.0
            + 12.0 * 24.0
            + 8.0 * 3.0
            + STYLIZE_HEIGHT
            + TRAILS_HEIGHT
            + PRISM_HEIGHT
            + GATE_HEIGHT
            + tv_height(&c.tv)
            + COMPRESSION_HEIGHT
            + HALOS_HEIGHT
            + sky_height(&c.sky);
        let offset = ui.scroll("effects", right, height);
        ui.d.push_clip(right);
        let shown = if height > right.h { 8.0 } else { 0.0 };
        right = rect(right.x, right.y - offset, right.w - shown, height);
        if heading(ui, right.take_top(22.0), "Contrast pop", "contrast pop") {
            c.contrast_pop = ContrastPop::default();
        }
        let p = &mut c.contrast_pop;
        ui.slider(
            right.take_top(24.0),
            "Amount",
            "contrast_pop.amount",
            &mut p.amount,
            &SIGNED,
        );
        let rows = [right.take_top(24.0), right.take_top(24.0)];
        let size = number(0.0, 0.2, 0.042).decimals(3).speed(0.0002);
        for (i, (label, name, v, n)) in [
            ("From", "low", &mut p.low, number(0.0, 1.0, 0.3)),
            ("To", "high", &mut p.high, number(0.0, 1.0, 0.7)),
            ("Soft", "softness", &mut p.softness, number(0.0, 1.0, 0.5)),
            ("Size", "size", &mut p.size, size),
        ]
        .into_iter()
        .enumerate()
        {
            let cell = rows[i / 2].column(i % 2, 2, 8.0);
            ui.field(cell, label, &format!("contrast_pop.{name}"), v, &n);
        }
        right.take_top(3.0);
        if heading(ui, right.take_top(22.0), "Film grain", "grain") {
            c.grain = Grain::default();
        }
        let g = &mut c.grain;
        ui.slider(
            right.take_top(24.0),
            "Amount",
            "grain.amount",
            &mut g.amount,
            &number(0.0, 1.0, 0.0),
        );
        let row = right.take_top(24.0);
        ui.field(
            row.column(0, 2, 8.0),
            "Size",
            "grain.size",
            &mut g.size,
            &number(0.0005, 0.01, 0.0015).decimals(4),
        );
        ui.field(
            row.column(1, 2, 8.0),
            "Color",
            "grain.saturation",
            &mut g.saturation,
            &number(0.0, 1.0, 0.3),
        );
        right.take_top(3.0);
        if heading(ui, right.take_top(22.0), "Lens blur", "lens blur") {
            c.lens_blur = LensBlur::default();
        }
        let l = &mut c.lens_blur;
        ui.slider(
            right.take_top(24.0),
            "Radius",
            "lens_blur.radius",
            &mut l.radius,
            &number(0.0, 0.1, 0.0).decimals(3).speed(0.0002),
        );
        let row = right.take_top(24.0);
        ui.field(
            row.column(0, 2, 8.0),
            "Lights",
            "lens_blur.highlights",
            &mut l.highlights,
            &number(0.0, 1.0, 0.0),
        );
        let mut blades = l.blades as f32;
        if ui.field(
            row.column(1, 2, 8.0),
            "Blades",
            "lens_blur.blades",
            &mut blades,
            &number(0.0, 9.0, 0.0).decimals(0).speed(0.05),
        ) {
            l.blades = blades.round() as u32;
        }
        let row = right.take_top(24.0);
        let shape = [
            (
                "Curve",
                "curvature",
                &mut l.curvature,
                number(-1.0, 1.0, 0.0),
            ),
            (
                "Turn",
                "rotation",
                &mut l.rotation,
                number(-360.0, 360.0, 0.0).decimals(0).speed(0.5),
            ),
            ("Oval", "oval", &mut l.oval, number(0.4, 2.5, 1.0)),
            ("Rim", "rim", &mut l.rim, number(-1.0, 1.0, 0.0)),
            ("Mirror", "mirror", &mut l.mirror, number(0.0, 0.9, 0.0)),
        ];
        let rows = [row, right.take_top(24.0)];
        for (i, (label, name, v, n)) in shape.into_iter().enumerate() {
            let cell = rows[i / 3].column(i % 3, 3, 6.0);
            ui.field(cell, label, &format!("lens_blur.{name}"), v, &n);
        }
        let row = right.take_top(24.0);
        if ui.toggle(row.column(0, 3, 6.0), "By depth", l.by_depth) {
            l.by_depth ^= true;
        }
        ui.field(
            row.column(1, 3, 6.0),
            "Focus",
            "lens_blur.focus",
            &mut l.focus,
            &number(0.0, 1.0, 0.8),
        );
        ui.field(
            row.column(2, 3, 6.0),
            "Sharp",
            "lens_blur.sharp",
            &mut l.sharp,
            &number(0.0, 1.0, 0.05),
        );
        let row = right.take_top(24.0);
        if ui.toggle(row.column(0, 3, 6.0), "Tilt", l.tilt && !l.by_depth) {
            l.tilt = !l.tilt || l.by_depth;
            l.by_depth = false;
        }
        let [x, y] = &mut l.tilt_center;
        let [above, below] = &mut l.tilt_fade;
        let place = || number(0.0, 1.0, 0.5);
        let fade = || number(0.0, 1.5, 0.6);
        let angle = number(-180.0, 180.0, 0.0).decimals(1).speed(0.2);
        let rest = right.take_top(24.0);
        for (cell, label, name, v, n) in [
            (row.column(1, 3, 6.0), "X", "center.0", x, place()),
            (row.column(2, 3, 6.0), "Y", "center.1", y, place()),
            (
                rest.column(0, 4, 6.0),
                "Angle",
                "angle",
                &mut l.tilt_angle,
                angle,
            ),
            (
                rest.column(1, 4, 6.0),
                "Band",
                "sharp",
                &mut l.tilt_sharp,
                number(0.0, 1.0, 0.04),
            ),
            (rest.column(2, 4, 6.0), "Up", "fade.0", above, fade()),
            (rest.column(3, 4, 6.0), "Down", "fade.1", below, fade()),
        ] {
            ui.field(cell, label, &format!("lens_blur.tilt_{name}"), v, &n);
        }
        right.take_top(3.0);
        stylize(ui, right.take_top(STYLIZE_HEIGHT), &mut c.stylize);
        right.take_top(3.0);
        trails(ui, right.take_top(TRAILS_HEIGHT), &mut c.trails);
        right.take_top(3.0);
        prism(ui, right.take_top(PRISM_HEIGHT), &mut c.prism);
        right.take_top(3.0);
        gate(ui, right.take_top(GATE_HEIGHT), &mut c.gate);
        right.take_top(3.0);
        television(ui, right.take_top(tv_height(&c.tv)), &mut c.tv);
        compression(ui, right.take_top(COMPRESSION_HEIGHT), &mut c.compression);
        halos(ui, right.take_top(HALOS_HEIGHT), &mut c.halos);
        right.take_top(3.0);
        self.sky(ui, right, &mut c.sky);
        ui.d.pop_clip();
    }

    /// Another sky where the node's key is.
    fn sky(&mut self, ui: &mut Ui, mut r: Rect, t: &mut Sky) {
        if heading(ui, r.take_top(22.0), "Sky", "sky") {
            *t = Sky::default();
        }
        let kinds = [
            ("The clip's own sky", SkyKind::None),
            ("From a picture or video", SkyKind::Picture),
            ("Drawn, with clouds", SkyKind::Drawn),
        ];
        let now = kinds.iter().position(|k| k.1 == t.kind).unwrap_or(0);
        let names = || kinds.map(|k| k.0.to_owned()).to_vec();
        if let Some(i) = ui.dropdown(r.take_top(24.0), "sky-kind", kinds[now].0, names, Some(now)) {
            t.kind = kinds[i].1;
        }
        if t.kind == SkyKind::None {
            return;
        }
        if t.kind == SkyKind::Picture {
            let mut row = r.take_top(24.0);
            if ui.button(row.take_left(80.0), "Choose…") {
                self.ask(Ask::Sky, String::new());
            }
            row.take_left(8.0);
            let name = std::path::Path::new(&t.path).file_name();
            let text = name.map_or_else(
                || "Nothing is chosen".to_owned(),
                |n| n.to_string_lossy().into_owned(),
            );
            ui.note(row, &text, Align::Left);
            let names = ("Its color space", "What the file says");
            App::space_choice(ui, r.take_top(44.0), names, &mut t.color_space);
        } else {
            drawn_sky(ui, r.take_top(DRAWN_SKY_HEIGHT), t);
        }
        let mut pair = || {
            let row = r.take_top(24.0);
            [row.column(0, 2, 8.0), row.column(1, 2, 8.0)]
        };
        let place = number(-2.0, 2.0, 0.0).decimals(3).speed(0.001);
        let [left, right] = pair();
        ui.field(left, "Pan", "sky.pan", &mut t.pan, &place);
        ui.field(right, "Tilt", "sky.tilt", &mut t.tilt, &place);
        let [left, right] = pair();
        ui.field(
            left,
            "Zoom",
            "sky.zoom",
            &mut t.zoom,
            &number(0.1, 10.0, 1.0),
        );
        let n = number(-180.0, 180.0, 0.0).decimals(1).speed(0.1);
        ui.field(right, "Turn", "sky.rotation", &mut t.rotation, &n);
        let [left, right] = pair();
        ui.check(left, "Mirrored", &mut t.flip);
        let ways = [
            ("Stands still", SkyFollow::Still),
            ("Follows a window", SkyFollow::Window),
            ("Follows the camera", SkyFollow::Camera),
        ];
        let now = ways.iter().position(|k| k.1 == t.follow).unwrap_or(0);
        let names = || ways.map(|k| k.0.to_owned()).to_vec();
        if let Some(i) = ui.dropdown(right, "sky-follow", ways[now].0, names, Some(now)) {
            t.follow = ways[i].1;
        }
        if t.kind == SkyKind::Picture {
            ui.check(
                r.take_top(24.0),
                "Large enough for the whole movement",
                &mut t.fit,
            );
        }
        for (label, path, v, usual) in [
            ("Gaps", "sky.gaps", &mut t.gaps, 0.02),
            ("Clean edges", "sky.clean", &mut t.clean, 1.0),
            ("Match color", "sky.match_color", &mut t.match_color, 0.0),
            ("Match light", "sky.match_light", &mut t.match_light, 0.0),
            ("Close by", "sky.match_near", &mut t.match_near, 0.0),
        ] {
            let most = if label == "Gaps" { 0.2 } else { 1.0 };
            let n = number(0.0, most, usual).decimals(3);
            ui.slider(r.take_top(24.0), label, path, v, &n);
        }
    }

    #[cfg(not(feature = "objects"))]
    fn object(&mut self, ui: &mut Ui, _: &mut Session, mut r: Rect, _: &mut Corrector) {
        let text = "This build cannot select objects.";
        ui.note(r.take_top(20.0), text, Align::Left);
    }

    #[cfg(feature = "objects")]
    fn object(&mut self, ui: &mut Ui, s: &mut Session, r: Rect, c: &mut Corrector) {
        let mut r = r;
        let row = r.take_top(24.0);
        for (i, (name, exclude)) in [("Click object", false), ("Leave out", true)]
            .into_iter()
            .enumerate()
        {
            let picker = Picker::Object { exclude };
            let on = self.viewer.picker == picker;
            if ui.toggle(row.column(i, 6, 6.0), name, on) {
                self.viewer.picker = if on { Picker::None } else { picker };
            }
        }
        let shown = self.viewer.matte_shown();
        if ui.toggle(row.column(2, 6, 6.0), "Show matte", shown) {
            self.viewer.show_matte(!shown);
        }
        let o = &mut c.object;
        if ui.toggle(row.column(3, 6, 6.0), "Invert", o.invert) {
            o.invert ^= true;
        }
        // Selects with the larger network.
        let better = !o.better;
        if ui.toggle(row.column(4, 6, 6.0), "Better", o.better)
            && let Some(t) = self.target()
        {
            let node = self.node;
            self.act(move |_, s| s.select_better(t, node, better).map(drop));
        }
        // Finds fine edges with a network of their own.
        if ui.toggle(row.column(5, 6, 6.0), "Hair", o.hair) {
            o.hair ^= true;
        }
        r.take_top(10.0);
        let Some(t) = self.target() else { return };
        let node = self.node;
        let latest = s.object_jobs().iter().rfind(|j| {
            let j = j.status();
            j.search == Search::Object && (j.clip, j.scope, j.node) == (t.clip, t.scope, node)
        });
        let latest = latest.cloned();
        let status = latest.as_ref().map(|j| j.status());
        let running = status
            .as_ref()
            .is_some_and(|j| j.state == JobState::Running);
        let frames = s.masks().frames(t.clip, &o.mask);
        let here = frames.iter().any(|f| (f[0]..=f[1]).contains(&self.frame));
        let runs: Vec<_> = frames
            .iter()
            .map(|[a, b]| match a == b {
                true => format!("{}", a + 1),
                false => format!("{}–{}", a + 1, b + 1),
            })
            .collect();
        let text = match &status {
            Some(j) if running && j.missed > 0 => {
                format!("Out of sight after frame {}, searching", j.reached + 1)
            }
            Some(j) if running && j.total > 1 => format!("Following: {} of {}", j.done, j.total),
            Some(_) if running => "Looking for the object…".to_owned(),
            _ if o.mask.is_empty() => {
                "Click a person or thing in the picture to grade only that.".to_owned()
            }
            Some(j) => match &j.state {
                JobState::Failed { message } => message.clone(),
                _ if j.lost => format!("Not found again after frame {}", j.reached + 1),
                _ => format!("Outlined on frames {}", runs.join(", ")),
            },
            None => format!("Outlined on frames {}", runs.join(", ")),
        };
        ui.note(r.take_top(20.0), &text, Align::Left);
        let hidden = || {
            let outline = s.masks().get(t.clip, &o.mask, self.frame);
            outline.is_some_and(|m| m.coverage() == 0.0)
        };
        let hint = if !o.mask.is_empty() && !here && !running {
            "This frame has no outline, so the node does nothing here."
        } else if here && hidden() {
            "The object is out of sight on this frame."
        } else {
            ""
        };
        ui.note(r.take_top(20.0), hint, Align::Left);
        r.take_top(4.0);
        let row = r.take_top(24.0);
        let [first, last] = crate::app::span(s, t.clip);
        let from = self.frame;
        for (i, name, to) in [(0, "Track back", first), (2, "Track forward", last)] {
            if ui.button_if(row.column(i, 4, 6.0), name, here && !running && to != from) {
                self.playing = None;
                self.act(move |_, s| s.track_object(t, node, from, to).map(drop));
            }
        }
        if ui.button_if(row.column(1, 4, 6.0), "Stop", running)
            && let Some(j) = &latest
        {
            j.cancel();
        }
        if ui.button_if(row.column(3, 4, 6.0), "Clear", !o.mask.is_empty()) {
            if let Some(j) = &latest {
                j.cancel();
            }
            *o = ObjectMask {
                better: o.better,
                hair: o.hair,
                ..Default::default()
            };
        }
        r.take_top(6.0);
        let row = r.take_top(24.0);
        for (i, name, part) in [
            (0, "Face", FacePart::Face),
            (1, "Skin", FacePart::Skin),
            (2, "Eyes", FacePart::Eyes),
            (3, "Lips", FacePart::Lips),
        ] {
            if ui.button_if(row.column(i, 4, 6.0), name, !running) {
                self.playing = None;
                let range = [first.min(from), last.max(from)];
                self.act(move |_, s| s.select_face(t, node, part, from, None, range).map(drop));
            }
        }
        r.take_top(6.0);
        let row = r.take_top(24.0);
        if ui.button(row.column(0, 2, 6.0), "Retouch face in new nodes") {
            self.playing = None;
            let range = [first.min(from), last.max(from)];
            self.act(move |a, s| {
                let parts = [FacePart::Skin, FacePart::Eyes, FacePart::Lips];
                let (_, nodes) = s.retouch_face(t, from, None, range, &parts)?;
                a.node = nodes[0];
                Ok(())
            });
        }
        const OTHERS: [(&str, FacePart); 6] = [
            ("Forehead", FacePart::Forehead),
            ("Cheeks", FacePart::Cheeks),
            ("Chin", FacePart::Chin),
            ("Eyelids", FacePart::Eyelids),
            ("Under the eyes", FacePart::UnderEyes),
            ("Teeth", FacePart::Teeth),
        ];
        let names = || OTHERS.map(|o| o.0.to_owned()).to_vec();
        let list = row.column(1, 2, 6.0);
        if let Some(i) = ui.dropdown(list, "face part", "Another part of the face", names, None)
            && !running
        {
            self.playing = None;
            let range = [first.min(from), last.max(from)];
            let part = OTHERS[i].1;
            self.act(move |_, s| s.select_face(t, node, part, from, None, range).map(drop));
        }
        r.take_top(12.0);
        r.w = r.w.min(460.0);
        ui.slider(
            r.take_top(26.0),
            "Shrink / grow",
            "object.shrink_grow",
            &mut o.shrink_grow,
            &number(-0.05, 0.05, 0.0).decimals(3).speed(0.0002),
        );
        ui.slider(
            r.take_top(26.0),
            "Softness",
            "object.blur",
            &mut o.blur,
            &number(0.0, 0.1, 0.0).decimals(3).speed(0.0002),
        );
        ui.slider(
            r.take_top(26.0),
            "Post-filter",
            "object.post_filter",
            &mut o.post_filter,
            &UNIT,
        );
    }

    #[cfg(not(feature = "objects"))]
    fn depth(&mut self, ui: &mut Ui, _: &mut Session, mut r: Rect, _: &mut Corrector) {
        ui.note(
            r.take_top(20.0),
            "This build cannot judge depth.",
            Align::Left,
        );
    }

    #[cfg(feature = "objects")]
    fn depth(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect, c: &mut Corrector) {
        let Some(clip) = self.clip else { return };
        let Ok(file) = s.project().clip(clip).map(|c| c.path.clone()) else {
            return;
        };
        let latest = s.object_jobs().iter().rfind(|j| {
            let j = j.status();
            j.search == Search::Depth && j.clip == clip
        });
        let latest = latest.cloned();
        let status = latest.as_ref().map(|j| j.status());
        let running = status
            .as_ref()
            .is_some_and(|j| j.state == JobState::Running);
        let known = s.masks().depth_frames(&file);
        let here = known.iter().any(|f| (f[0]..=f[1]).contains(&self.frame));

        let row = r.take_top(24.0);
        let ([first, last], frame) = (crate::app::span(s, clip), self.frame);
        for (i, name, [from, to]) in [
            (0, "Find on frame", [frame, frame]),
            (1, "Find on clip", [first, last]),
        ] {
            if ui.button_if(row.column(i, 4, 6.0), name, !running) {
                self.act(move |_, s| s.find_depth(clip, from, to).map(drop));
            }
        }
        if ui.button_if(row.column(2, 4, 6.0), "Stop", running)
            && let Some(j) = &latest
        {
            j.cancel();
        }
        if ui.button_if(
            row.column(3, 4, 6.0),
            "Forget",
            !known.is_empty() && !running,
        ) {
            self.act(move |_, s| s.clear_depth(clip));
        }
        let text = match &status {
            Some(j) if running => format!("Finding depth: {} of {}", j.done, j.total),
            Some(ObjectStatus {
                state: JobState::Failed { message },
                ..
            }) => message.clone(),
            _ if here => "The depth of this frame is known.".to_owned(),
            _ if known.is_empty() => {
                "Find how near things are, then grade or light by it.".to_owned()
            }
            _ => "This frame has no depth, so the tools below do nothing here.".to_owned(),
        };
        ui.note(r.take_top(24.0), &text, Align::Left);

        let mut left = r.take_left(r.w * 0.5 - 10.0);
        r.take_left(20.0);
        let mut right = r;
        if heading(ui, left.take_top(22.0), "Limit node by depth", "depth") {
            c.depth = DepthKey::default();
        }
        let d = &mut c.depth;
        let row = left.take_top(26.0);
        ui.check(row.column(0, 3, 4.0), "On", &mut d.enabled);
        ui.check(row.column(1, 3, 4.0), "Invert", &mut d.invert);
        let shown = self.viewer.matte_shown();
        if ui.toggle(row.column(2, 3, 4.0), "Matte", shown) {
            self.viewer.show_matte(!shown);
        }
        let part = |neutral| number(0.0, 1.0, neutral);
        for (name, path, v, n) in [
            ("Far limit", "low", &mut d.low, part(0.5)),
            ("Far fade", "low_soft", &mut d.low_soft, part(0.25)),
            ("Near limit", "high", &mut d.high, part(1.0)),
            ("Near fade", "high_soft", &mut d.high_soft, part(0.25)),
            (
                "Grow",
                "shrink_grow",
                &mut d.shrink_grow,
                number(-0.05, 0.05, 0.0).decimals(3).speed(0.0002),
            ),
            (
                "Softness",
                "blur",
                &mut d.blur,
                number(0.0, 0.1, 0.0).decimals(3).speed(0.0002),
            ),
            ("Post-filter", "post_filter", &mut d.post_filter, part(0.0)),
        ] {
            ui.slider(left.take_top(26.0), name, &format!("depth.{path}"), v, &n);
        }

        if heading(ui, right.take_top(22.0), "Light", "relight") {
            c.relight = Relight::default();
        }
        let l = &mut c.relight;
        let row = right.take_top(26.0);
        ui.check(row.column(0, 3, 4.0), "On", &mut l.enabled);
        for (i, name, kind) in [(1, "Sun", LightKind::Sun), (2, "Lamp", LightKind::Lamp)] {
            if ui.toggle(row.column(i, 3, 4.0), name, l.kind == kind) {
                l.kind = kind;
            }
        }
        for (name, path, v, n) in [
            (
                "Strength",
                "strength",
                &mut l.strength,
                number(0.0, 5.0, 1.0),
            ),
            ("Ambient", "ambient", &mut l.ambient, number(0.0, 2.0, 0.6)),
            ("Distance", "height", &mut l.height, number(0.0, 3.0, 1.5)),
            ("Reach", "reach", &mut l.reach, number(0.05, 2.0, 0.5)),
        ] {
            let row = right.take_top(26.0);
            if path != "reach" || l.kind == LightKind::Lamp {
                ui.slider(row, name, &format!("relight.{path}"), v, &n);
            }
        }
        let row = right.take_top(26.0);
        for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
            ui.field(
                row.column(i, 3, 8.0),
                name,
                &format!("relight.color.{i}"),
                &mut l.color[i],
                &number(0.0, 2.0, 1.0).speed(0.004),
            );
        }
        let row = right.take_top(26.0);
        let smooth = number(0.0, 0.1, 0.01).decimals(3).speed(0.0002);
        for (i, name, path, v, n) in [
            (0, "Shine", "shine", &mut l.shine, number(0.0, 4.0, 0.0)),
            (1, "Relief", "relief", &mut l.relief, number(0.0, 2.0, 0.4)),
            (2, "Soft", "smoothness", &mut l.smoothness, smooth),
        ] {
            let cell = row.column(i, 3, 8.0);
            ui.field(cell, name, &format!("relight.{path}"), v, &n);
        }
    }

    fn key(&mut self, ui: &mut Ui, r: Rect, c: &mut Corrector) {
        let mut r = r;
        r.w = r.w.min(480.0);
        if heading(
            ui,
            r.take_top(22.0),
            "How strongly this node applies",
            "key",
        ) {
            c.key = KeyOutput::default();
        }
        let k = &mut c.key;
        let sources = [
            (
                "Whole key",
                ["key.gain", "key.offset"],
                (&mut k.gain, &mut k.offset, &mut k.invert),
                None,
            ),
            (
                "Connected key",
                ["key.input_gain", "key.input_offset"],
                (&mut k.input_gain, &mut k.input_offset, &mut k.input_invert),
                Some(&mut k.input_adds),
            ),
            (
                "Qualifier",
                ["key.qualifier_gain", "key.qualifier_offset"],
                (
                    &mut k.qualifier_gain,
                    &mut k.qualifier_offset,
                    &mut c.qualifier.invert,
                ),
                Some(&mut k.qualifier_adds),
            ),
        ];
        // The rows become narrower if they do not fit.
        let k = (r.w / 484.0).min(1.0);
        for (name, paths, (gain, offset, invert), adds) in sources {
            let mut row = r.take_top(28.0);
            ui.note(row.take_left(96.0 * k), name, Align::Left);
            let cell = row.take_left(116.0 * k);
            ui.field(cell, "Gain", paths[0], gain, &number(0.0, 1.0, 1.0));
            row.take_left(12.0 * k);
            let cell = row.take_left(116.0 * k);
            ui.field(cell, "Offset", paths[1], offset, &number(-1.0, 1.0, 0.0));
            row.take_left(12.0 * k);
            ui.check(row.take_left(72.0 * k), "Invert", invert);
            if let Some(adds) = adds {
                ui.check(row, "Add", adds);
            }
        }
        r.take_top(4.0);
        let mut row = r.take_top(24.0);
        ui.note(row.take_left(96.0 * k), "Put over input", Align::Left);
        let now = BlendMode::ALL.iter().position(|m| *m == c.blend);
        let modes = || BlendMode::ALL.map(|m| m.name().to_owned()).to_vec();
        let shown = c.blend.name();
        if let Some(i) = ui.dropdown(row.take_left(150.0 * k), "node blend", shown, modes, now) {
            c.blend = BlendMode::ALL[i];
        }
        row.take_left(12.0 * k);
        for (on, name) in c.channels.iter_mut().zip(["Red", "Green", "Blue"]) {
            ui.check(row.take_left(68.0 * k), name, on);
        }
        r.take_top(4.0);
        let rows = if c.matte.path.is_empty() { 52.0 } else { 80.0 };
        self.matte(ui, r.take_top(rows), &mut c.matte);
        r.take_top(4.0);
        self.patch(ui, r.take_top(48.0), &mut c.patch);
        r.take_top(4.0);
        ui.note(
            r.take_top(20.0),
            "ASC CDL (slope, offset, power, saturation)",
            Align::Left,
        );
        let row = r.take_top(24.0);
        if ui.button(row.column(0, 2, 8.0), "Import CDL…") {
            self.ask(Ask::ImportCdl, String::new());
        }
        if ui.button(row.column(1, 2, 8.0), "Export CDL…") {
            self.ask(Ask::ExportCdl, "grade.ccc".into());
        }
    }

    /// Taking back what the camera's automatic exposure and white balance did.
    fn steady_light(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect, l: &mut SteadyLight) {
        let mut row = r.take_top(26.0);
        let button = row.take_left(116.0);
        let span = self.clip.and_then(|c| s.used(c).ok()).unwrap_or_default();
        let frames = span[1] - span[0] + 1;
        let known = crispen::known(l.from, l.stops.len(), span);
        if self.metering.is_some() {
            let text = format!("Stop ({}%)", known * 100 / frames.max(1));
            if ui.toggle(button, &text, true) {
                self.metering = None;
            }
        } else if known >= frames.max(2) {
            if ui.toggle(button, "Light matched", true) {
                l.stops.clear();
            }
        } else if ui.button_if(button, "Match to frame", frames > 1) {
            self.playing = None;
            self.metering = self.target().map(|target| Metering {
                target,
                node: self.node,
                like: self.frame,
                meter: None,
                key: format!("light {}", ui.s.press),
            });
        }
        row.take_left(10.0);
        let share = |ui: &mut Ui, r, name, path, v: &mut f32| {
            ui.field(r, name, path, v, &number(0.0, 1.0, 1.0));
        };
        share(
            ui,
            row.column(0, 2, 8.0),
            "Light",
            "steady.exposure",
            &mut l.exposure,
        );
        share(
            ui,
            row.column(1, 2, 8.0),
            "Color",
            "steady.color",
            &mut l.color,
        );
    }

    /// Covering what the key selects.
    fn patch(&mut self, ui: &mut Ui, mut r: Rect, p: &mut Patch) {
        ui.note(
            r.take_top(24.0),
            "Patch: cover what the key selects",
            Align::Left,
        );
        let mut row = r.take_top(24.0);
        if ui.toggle(row.take_left(70.0), "Cover", p.enabled) {
            p.enabled ^= true;
        }
        row.take_left(6.0);
        let fills = [
            ("Blend", PatchFill::Blend),
            ("Clone", PatchFill::Clone),
            ("Smooth", PatchFill::Smooth),
        ];
        let now = fills.iter().position(|f| f.1 == p.fill);
        let names = || fills.map(|f| f.0.to_owned()).to_vec();
        let shown = fills[now.unwrap_or(0)].0;
        if let Some(i) = ui.dropdown(row.take_left(86.0), "patch fill", shown, names, now) {
            p.fill = fills[i].1;
        }
        row.take_left(6.0);
        if ui.button(row.take_left(90.0), "Find place") {
            let (node, frame) = (self.node, self.frame);
            self.act(move |a, s| a.target().map_or(Ok(()), |t| s.find_patch(t, node, frame)));
        }
        row.take_left(12.0);
        let far = number(-1.0, 1.0, 0.0).decimals(3).speed(0.001);
        let [x, y] = &mut p.source;
        ui.field(row.column(0, 2, 10.0), "X", "patch.source.0", x, &far);
        ui.field(row.column(1, 2, 10.0), "Y", "patch.source.1", y, &far);
    }

    /// A key from another file.
    fn matte(&mut self, ui: &mut Ui, mut r: Rect, m: &mut ExternalMatte) {
        let name = std::path::Path::new(&m.path).file_name();
        let text = match name {
            Some(n) => format!("Matte: {}", n.to_string_lossy()),
            None => "Matte from another file".to_owned(),
        };
        ui.note(r.take_top(24.0), &text, Align::Left);
        let row = r.take_top(24.0);
        if ui.button(row.column(0, 5, 6.0), "Choose…") {
            self.ask(Ask::Matte, String::new());
        }
        let picking = self.viewer.picker == Picker::Rendered;
        if ui.toggle(row.column(1, 5, 6.0), "Pick object", picking) {
            self.viewer.picker = if picking {
                Picker::None
            } else {
                Picker::Rendered
            };
        }
        if m.path.is_empty() {
            return;
        }
        let channels = [
            ("Luma", MatteChannel::Luma),
            ("Red", MatteChannel::Red),
            ("Green", MatteChannel::Green),
            ("Blue", MatteChannel::Blue),
            ("Alpha", MatteChannel::Alpha),
        ];
        let now = channels.iter().position(|c| c.1 == m.channel).unwrap_or(0);
        let names = || channels.map(|c| c.0.to_owned()).to_vec();
        let menu = row.column(2, 5, 6.0);
        if let Some(i) = ui.dropdown(menu, "matte channel", channels[now].0, names, Some(now)) {
            m.channel = channels[i].1;
        }
        if ui.toggle(row.column(3, 5, 6.0), "Invert", m.invert) {
            m.invert ^= true;
        }
        if ui.button(row.column(4, 5, 6.0), "Remove") {
            *m = ExternalMatte::default();
            return;
        }
        if self.layers.0 != m.path {
            // A file that cannot be read says so when it is rendered.
            let found = crispen::io::Media::layers(std::path::Path::new(&m.path));
            self.layers = (m.path.clone(), found.unwrap_or_default());
        }
        if self.layers.1.is_empty() && m.layer.is_empty() {
            return;
        }
        r.take_top(4.0);
        let mut row = r.take_top(24.0);
        ui.note(row.take_left(60.0), "Layer", Align::Left);
        let known = &self.layers.1;
        let main = "Main picture".to_owned();
        let shown = if m.layer.is_empty() { &main } else { &m.layer };
        let now = known
            .iter()
            .position(|l| *l == m.layer)
            .map_or(0, |i| i + 1);
        let names = || {
            std::iter::once(main.clone())
                .chain(known.iter().cloned())
                .collect()
        };
        let field = row.take_left(260.0);
        if let Some(i) = ui.dropdown(field, "matte layer", shown, names, Some(now)) {
            m.layer = i
                .checked_sub(1)
                .map_or_else(String::new, |i| known[i].clone());
        }
    }

    /// How Blackmagic RAW is developed, before any node.
    fn raw(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        let shot = self.clip.and_then(|c| {
            let info = s.media_info(c).ok()?;
            Some((c, info.raw?, s.project().clip(c).ok()?.raw))
        });
        let Some((clip, shot, before)) = shot else {
            ui.note(
                r.take_top(24.0),
                "Blackmagic RAW clips are developed here.",
                Align::Left,
            );
            return;
        };
        let mut raw = before;
        r.w = r.w.min(460.0);
        let mut row = r.take_top(26.0);
        if ui.button(rect(row.right() - 100.0, row.y, 100.0, 24.0), "As shot") {
            raw = Default::default();
        }
        row.w -= 110.0;
        ui.note(row, &shot.camera, Align::Left);
        r.take_top(8.0);
        let mut kelvin = raw.kelvin.unwrap_or(shot.kelvin) as f32;
        let n = number(2000.0, 15000.0, shot.kelvin as f32).decimals(0);
        if ui.slider(r.take_top(28.0), "White (K)", "raw kelvin", &mut kelvin, &n) {
            raw.kelvin = Some(kelvin.round() as u32);
        }
        let mut tint = raw.tint.unwrap_or(shot.tint) as f32;
        let n = number(-50.0, 50.0, shot.tint as f32).decimals(0);
        if ui.slider(r.take_top(28.0), "Tint", "raw tint", &mut tint, &n) {
            raw.tint = Some(tint.round() as i16);
        }
        let mut exposure = raw.exposure.unwrap_or(shot.exposure);
        let n = number(-5.0, 5.0, shot.exposure);
        if ui.slider(
            r.take_top(28.0),
            "Exposure",
            "raw exposure",
            &mut exposure,
            &n,
        ) {
            raw.exposure = Some(exposure);
        }
        r.take_top(6.0);
        let mut row = r.take_top(24.0);
        ui.note(row.take_left(110.0), "ISO", Align::Left);
        let iso = raw.iso.unwrap_or(shot.iso);
        let options = || shot.isos.iter().map(u32::to_string).collect();
        let current = shot.isos.iter().position(|i| *i == iso);
        let menu = row.take_left(120.0);
        if let Some(i) = ui.dropdown(menu, "raw iso", &iso.to_string(), options, current) {
            raw.iso = Some(shot.isos[i]);
        }
        r.take_top(6.0);
        let mut recover = raw.highlight_recovery.unwrap_or(shot.highlight_recovery);
        if ui.check(r.take_top(28.0), "Highlight recovery", &mut recover) {
            raw.highlight_recovery = Some(recover);
        }
        if raw != before {
            let merge = App::merge_key(ui);
            if let Err(e) = s.set_raw(clip, raw, merge.as_deref()) {
                self.say(e);
            }
        }
    }

    fn sizing(&mut self, ui: &mut Ui, s: &mut Session, r: Rect, c: &mut Corrector) {
        let mut r = r;
        r.w = r.w.min(460.0);
        let row = r.take_top(24.0);
        let names = ["Clip", "Node", "Stabilizer", "Lens", "Stereo", "Distort"];
        for (i, name) in names.into_iter().enumerate() {
            if ui.toggle(row.column(i, 6, 6.0), name, self.framing == i) {
                self.framing = i;
            }
        }
        r.take_top(8.0);
        // Distortions scroll on their own, and the others are short.
        let least = if self.framing == 3 { ROOM - 32.0 } else { 0.0 };
        let mut r = ui.room(("sizing", self.framing), r, least);
        match self.framing {
            0 => self.clip_sizing(ui, s, r),
            1 => {
                let z = &mut c.sizing;
                if heading(ui, r.take_top(22.0), "Picture inside this node", "sizing") {
                    *z = NodeSizing::default();
                }
                placement(
                    ui,
                    &mut r,
                    "sizing",
                    [&mut z.pan, &mut z.tilt, &mut z.zoom, &mut z.rotation],
                    [&mut z.flip_x, &mut z.flip_y],
                );
            }
            2 => self.stabilizer(ui, s, r),
            3 => self.lens(ui, s, r),
            4 => self.stereo(ui, s, r),
            _ => distort(ui, r, &mut c.distort),
        }
        ui.d.pop_clip();
    }

    fn stereo(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect) {
        let Some(clip) = self.clip else { return };
        let Ok(before) = s.project().clip(clip).map(|c| c.stereo.clone()) else {
            return;
        };
        let row = r.take_top(24.0);
        if ui.button(row.column(0, 2, 6.0), "Choose right eye…") {
            self.ask(Ask::RightEye, String::new());
        }
        if ui.button_if(row.column(1, 2, 6.0), "Remove", before.is_some()) {
            self.act(move |_, s| s.set_stereo(clip, None, None));
        }
        r.take_top(4.0);
        let Some(mut eye) = before.clone() else {
            ui.note(
                r.take_top(20.0),
                "The clip is the left eye. Both eyes share its grade.",
                Align::Left,
            );
            return;
        };
        let name = eye.right.file_name().unwrap_or_default();
        ui.note(r.take_top(20.0), &name.to_string_lossy(), Align::Left);
        let now = EYES.iter().position(|e| e.1 == self.viewer.eyes);
        let now = now.unwrap_or(0);
        if let Some(i) = ui.dropdown(
            r.take_top(24.0),
            "eyes",
            EYES[now].0,
            || EYES.map(|e| e.0.to_owned()).to_vec(),
            Some(now),
        ) {
            self.viewer.eyes = EYES[i].1;
        }
        r.take_top(6.0);
        let shift = |limit: f32| number(-limit, limit, 0.0).decimals(4).speed(0.0002);
        for (name, value, range) in [
            ("Convergence", &mut eye.convergence, shift(0.1)),
            ("Vertical", &mut eye.vertical, shift(0.1)),
            ("Rotation", &mut eye.rotation, shift(5.0).decimals(2)),
            (
                "Zoom",
                &mut eye.zoom,
                number(0.9, 1.1, 1.0).decimals(3).speed(0.0002),
            ),
        ] {
            let path = format!("stereo {name}");
            ui.slider(r.take_top(28.0), name, &path, value, &range);
        }
        if before.as_ref() != Some(&eye) {
            let merge = App::merge_key(ui);
            if let Err(e) = s.set_stereo(clip, Some(eye), merge.as_deref()) {
                self.say(e);
            }
        }
    }

    fn lens(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect) {
        let Some(clip) = self.clip else { return };
        let Ok(before) = s.project().clip(clip).map(|c| c.lens) else {
            return;
        };
        let mut l = before;
        if heading(ui, r.take_top(22.0), "Lens correction", "lens") {
            l = Default::default();
        }
        let both = number(-1.0, 1.0, 0.0).speed(0.002);
        for (name, value, range) in [
            ("Distortion", &mut l.distortion, &both),
            ("Vignette", &mut l.vignette, &number(0.0, 1.0, 0.0)),
        ] {
            ui.slider(
                r.take_top(28.0),
                name,
                &format!("lens {name}"),
                value,
                range,
            );
        }
        for (name, all, edge) in [
            ("Red fringe", &mut l.red_fringe, &mut l.red_edge),
            ("Blue fringe", &mut l.blue_fringe, &mut l.blue_edge),
        ] {
            let row = r.take_top(28.0);
            let id = format!("lens {name}");
            ui.field(row.column(0, 2, 8.0), name, &id, all, &both);
            let id = format!("{id} at edges");
            ui.field(row.column(1, 2, 8.0), "At edges", &id, edge, &both);
        }
        if ui.button(r.take_top(26.0), "Find fringes") {
            self.playing = None;
            match s.find_fringes(clip) {
                Ok(f) if f.pixels > 0.0 => {
                    self.say(format!("Corrected by up to {:.1} pixels", f.pixels));
                }
                Ok(_) => self.say("This lens needs no correction"),
                Err(e) => self.say(e),
            }
            return;
        }
        r.take_top(8.0);
        let known = s.project().clip(clip).map_or(0, |c| c.dead_pixels.len());
        let forget = move |s: &mut Session| {
            s.edit(None, |p| {
                p.clip_mut(clip)?.dead_pixels.clear();
                Ok(())
            })
        };
        if heading(ui, r.take_top(22.0), "Dead pixels", "dead pixels") && known > 0 {
            self.act(move |_, s| forget(s));
        }
        let row = r.take_top(26.0);
        let button = row.column(0, 2, 6.0);
        if let Some(search) = &self.searching {
            let [seen, of] = search.progress();
            if ui.button(button, &format!("Stop ({seen} of {of})")) {
                self.searching = None;
            }
        } else if ui.button(button, "Find") {
            self.playing = None;
            match s.search_dead_pixels(clip) {
                Ok(search) => self.searching = Some(search),
                Err(e) => self.say(e),
            }
        }
        let marking = self.viewer.picker == Picker::DeadPixel;
        if ui.toggle(row.column(1, 2, 6.0), "Mark", marking) {
            self.viewer.picker = if marking {
                Picker::None
            } else {
                Picker::DeadPixel
            };
        }
        let note = match known {
            0 => "None covered".into(),
            1 => "One covered".into(),
            n => format!("{n} covered"),
        };
        ui.note(r.take_top(22.0), &note, Align::Left);
        if l != before {
            let merge = App::merge_key(ui);
            let done = s.edit(merge.as_deref(), |p| {
                p.clip_mut(clip)?.lens = l;
                Ok(())
            });
            if let Err(e) = done {
                self.say(e);
            }
        }
    }

    fn clip_sizing(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect) {
        let Some(clip) = self.clip else { return };
        let Ok(before) = s.project().clip(clip).map(|c| c.sizing) else {
            return;
        };
        let mut z = before;
        if heading(ui, r.take_top(22.0), "Clip framing", "clip sizing") {
            z = Default::default();
        }
        placement(
            ui,
            &mut r,
            "clip sizing",
            [&mut z.pan, &mut z.tilt, &mut z.zoom, &mut z.rotation],
            [&mut z.flip_x, &mut z.flip_y],
        );
        if z != before {
            let merge = App::merge_key(ui);
            let done = s.edit(merge.as_deref(), |p| {
                p.clip_mut(clip)?.sizing = z;
                Ok(())
            });
            if let Err(e) = done {
                self.say(e);
            }
        }
        let mut row = r.take_top(24.0);
        ui.note(row.take_left(110.0), "Blanking", Align::Left);
        let ratios = [
            None,
            Some(1.33),
            Some(1.66),
            Some(1.78),
            Some(1.85),
            Some(2.0),
        ];
        let ratios = [
            &ratios[..],
            &[Some(2.35), Some(2.39), Some(1.0), Some(0.5625)],
        ]
        .concat();
        let label = |r: &Option<f32>| match r {
            None => "None".to_owned(),
            Some(0.5625) => "9:16".to_owned(),
            Some(r) => format!("{r:.2}"),
        };
        let now = s.project().blanking;
        let current = ratios.iter().position(|r| *r == now);
        let options = || ratios.iter().map(label).collect();
        let menu = row.take_left(120.0);
        if let Some(i) = ui.dropdown(menu, "blanking", &label(&now), options, current) {
            let ratio = ratios[i];
            self.act(move |_, s| {
                s.edit(None, |p| {
                    p.blanking = ratio;
                    Ok(())
                })
            });
        }
    }

    fn stabilizer(&mut self, ui: &mut Ui, s: &mut Session, mut r: Rect) {
        let Some(clip) = self.clip else { return };
        let Ok(before) = s.project().clip(clip).map(|c| c.stabilizer.clone()) else {
            return;
        };
        let (known, frames) = s.analyzed(clip).map_or((0, 1), |a| (a.frames, a.of));
        let running = self.steadying.as_ref().is_some_and(|(c, _)| *c == clip);
        let text = match known {
            _ if frames < 2 => "A still picture does not shake.".to_owned(),
            0 => "Analyze the clip to steady it.".to_owned(),
            n if running || n < frames => format!("Analyzed {n} of {frames} frames"),
            _ => "The camera's movement is known.".to_owned(),
        };
        ui.note(r.take_top(22.0), &text, Align::Left);
        let row = r.take_top(24.0);
        let ready = !running && known < frames && frames > 1;
        if ui.button_if(row.column(0, 3, 6.0), "Analyze", ready) {
            self.playing = None;
            self.steadying = Some((clip, format!("steady {}", ui.s.press)));
        }
        if ui.button_if(row.column(1, 3, 6.0), "Stop", running) {
            self.steadying = None;
        }
        let mut next = before.clone();
        if ui.button_if(
            row.column(2, 3, 6.0),
            "Clear",
            before != Stabilizer::default(),
        ) {
            self.steadying = None;
            next = Stabilizer::default();
        }
        r.take_top(8.0);
        let row = r.take_top(24.0);
        if ui.toggle(row.column(0, 3, 6.0), "On", next.enabled) {
            next.enabled ^= true;
        }
        for (i, name, mode) in [
            (1, "Smooth", Steadiness::Smooth),
            (2, "Camera lock", Steadiness::Lock),
        ] {
            if ui.toggle(row.column(i, 3, 6.0), name, next.mode == mode) {
                next.mode = mode;
            }
        }
        r.take_top(6.0);
        if next.mode == Steadiness::Smooth {
            ui.slider(
                r.take_top(28.0),
                "Smoothing",
                "steady smoothing",
                &mut next.smoothing,
                &number(1.0, 250.0, 25.0).decimals(0).speed(0.2),
            );
        }
        ui.slider(
            r.take_top(28.0),
            "Strength",
            "steady strength",
            &mut next.strength,
            &number(0.0, 1.0, 1.0),
        );
        let row = r.take_top(26.0);
        ui.check(
            row.column(0, 2, 12.0),
            "Zoom to hide the edges",
            &mut next.fill,
        );
        if next.fill {
            let n = number(1.0, 4.0, 1.3).speed(0.002);
            let field = row.column(1, 2, 12.0);
            ui.field(field, "At most", "steady zoom", &mut next.most_zoom, &n);
        }
        if next != before {
            let merge = App::merge_key(ui);
            let done = s.edit(merge.as_deref(), |p| {
                p.clip_mut(clip)?.stabilizer = next;
                Ok(())
            });
            if let Err(e) = done {
                self.say(e);
            }
        }
    }
}

/// Pan, tilt, zoom, rotation and flips.
fn placement(
    ui: &mut Ui,
    r: &mut Rect,
    path: &str,
    [pan, tilt, zoom, rotation]: [&mut f32; 4],
    [flip_x, flip_y]: [&mut bool; 2],
) {
    let shift = || number(-1.0, 1.0, 0.0).decimals(3);
    for (label, name, v, n) in [
        ("Pan", "pan", pan, shift()),
        ("Tilt", "tilt", tilt, shift()),
        ("Zoom", "zoom", zoom, number(0.1, 4.0, 1.0).decimals(3)),
        (
            "Rotation",
            "rotation",
            rotation,
            number(-180.0, 180.0, 0.0).decimals(1).speed(0.1),
        ),
    ] {
        ui.slider(r.take_top(28.0), label, &format!("{path}.{name}"), v, &n);
    }
    let row = r.take_top(28.0);
    ui.check(row.column(0, 2, 8.0), "Flip horizontally", flip_x);
    ui.check(row.column(1, 2, 8.0), "Flip vertically", flip_y);
}

fn log(ui: &mut Ui, r: Rect, c: &mut Corrector) {
    let mut r = r;
    let row = r.take_top(26.0);
    let l = &mut c.log_wheels;
    fields(
        ui,
        rect(row.x, row.y, row.w * 0.6, row.h),
        "log_wheels",
        [
            (
                "Low range",
                "low_range",
                &mut l.low_range,
                number(0.0, 1.0, 0.333).decimals(3).speed(0.001),
            ),
            (
                "High range",
                "high_range",
                &mut l.high_range,
                number(0.0, 1.0, 0.55).decimals(3).speed(0.001),
            ),
        ],
    );
    if ui.button(rect(row.right() - 100.0, row.y, 100.0, 24.0), "Reset") {
        *l = LogWheels::default();
    }
    r.take_top(6.0);
    for (i, (label, path, w)) in [
        ("Shadow", "log_wheels.shadow", &mut l.shadow),
        ("Midtone", "log_wheels.midtone", &mut l.midtone),
        ("Highlight", "log_wheels.highlight", &mut l.highlight),
    ]
    .into_iter()
    .enumerate()
    {
        let mut cell = r.column(i, 3, 24.0);
        if heading(ui, cell.take_top(20.0), label, path) {
            *w = Default::default();
        }
        let row = cell.take_bottom(24.0);
        for (j, (name, color, v)) in [
            ("r", RED, &mut w.r),
            ("g", GREEN, &mut w.g),
            ("b", BLUE, &mut w.b),
        ]
        .into_iter()
        .enumerate()
        {
            let f = row.column(j, 3, 4.0);
            ui.value(
                rect(f.x, f.y, f.w, f.h - 3.0),
                &format!("{path}.{name}"),
                v,
                &LIFT,
            );
            ui.d.fill(
                rect(f.x + 4.0, f.bottom() - 2.0, f.w - 8.0, 2.0),
                1.0,
                alpha(color, 0.8),
            );
        }
        cell.take_bottom(3.0);
        let mut dial = cell.take_bottom(18.0);
        ui.value(
            dial.take_right(46.0),
            &format!("{path}.master"),
            &mut w.master,
            &LIFT,
        );
        dial.take_right(4.0);
        ui.jog(dial, &format!("{path}.master"), &mut w.master, &LIFT);
        cell.take_bottom(6.0);
        wheel(ui, cell, path, [&mut w.r, &mut w.g, &mut w.b], 0.25);
    }
}

fn hdr(ui: &mut Ui, r: Rect, h: &mut HdrWheels, added: &mut bool) {
    let mut r = r;
    let neutral = HdrWheels::default();
    let row = r.take_top(24.0);
    // All of the row becomes narrower if it does not fit.
    let k = (row.w / 590.0).min(1.0);
    ui.field(
        rect(row.x, row.y, 124.0 * k, 24.0),
        "Contrast",
        "hdr.contrast",
        &mut h.contrast,
        &number(0.0, 2.0, 1.0).speed(0.001),
    );
    ui.field(
        rect(row.x + 132.0 * k, row.y, 104.0 * k, 24.0),
        "Pivot",
        "hdr.pivot",
        &mut h.pivot,
        &number(-8.0, 8.0, 0.0).speed(0.02),
    );
    let (reset, wide) = (70.0 * k, 148.0 * k);
    if ui.button(rect(row.right() - reset, row.y, reset, 24.0), "Reset") {
        *h = HdrWheels::default();
    }
    ui.field(
        rect(row.right() - 226.0 * k, row.y, wide, 24.0),
        "Black offset",
        "hdr.black_offset",
        &mut h.black_offset,
        &number(-1.0, 1.0, 0.0).decimals(3).speed(0.001),
    );
    let pages = rect(row.right() - 338.0 * k, row.y, 104.0 * k, 24.0);
    if ui.toggle(pages, "Added zones", *added) {
        *added ^= true;
    }
    r.take_top(6.0);
    if *added {
        return extra_zones(ui, r, &mut h.extra);
    }
    let list: [(&str, &str, &mut HdrZone, HdrZone); 7] = [
        ("Black", "black", &mut h.black, neutral.black),
        ("Dark", "dark", &mut h.dark, neutral.dark),
        ("Shadow", "shadow", &mut h.shadow, neutral.shadow),
        ("Light", "light", &mut h.light, neutral.light),
        (
            "Highlight",
            "highlight",
            &mut h.highlight,
            neutral.highlight,
        ),
        ("Specular", "specular", &mut h.specular, neutral.specular),
        ("Global", "global", &mut h.global, neutral.global),
    ];
    for (i, (label, name, z, home)) in list.into_iter().enumerate() {
        let cell = r.column(i, 7, 8.0);
        if zone(ui, cell, label, &format!("hdr.{name}"), z, &home) {
            *z = home;
        }
    }
}

/// Zones the user has added, beside a column to add another.
fn extra_zones(ui: &mut Ui, r: Rect, zones: &mut Vec<ExtraZone>) {
    let room = 7;
    let mut gone = None;
    let count = zones.len().max(room - 1) + (zones.len() < MAX_EXTRA_ZONES) as usize;
    for (i, e) in zones.iter_mut().enumerate() {
        let mut cell = r.column(i, count, 8.0);
        let row = cell.take_top(22.0);
        if ui.button(
            row.column(0, 2, 4.0),
            if e.above { "Above" } else { "Below" },
        ) {
            e.above ^= true;
        }
        if ui.button(row.column(1, 2, 4.0), "Del") {
            gone = Some(i);
        }
        let home = HdrZone::at(0.0, 0.2);
        let path = format!("hdr.extra.{i}.zone");
        let label = format!("Zone {}", i + 1);
        let label = if e.name.is_empty() { &label } else { &e.name };
        if zone(ui, cell, label, &path, &mut e.zone, &home) {
            e.zone = HdrZone {
                range: e.zone.range,
                ..home
            };
        }
    }
    if let Some(i) = gone {
        zones.remove(i);
    }
    if zones.len() < MAX_EXTRA_ZONES {
        let mut cell = r.column(zones.len(), count, 8.0);
        if ui.button(cell.take_top(24.0), "Add zone") {
            zones.push(ExtraZone {
                name: String::new(),
                above: true,
                zone: HdrZone::at(0.0, 0.2),
            });
        }
    }
}

/// The controls of one zone; true when its name was double-clicked.
fn zone(
    ui: &mut Ui,
    mut cell: Rect,
    label: &str,
    path: &str,
    z: &mut HdrZone,
    home: &HdrZone,
) -> bool {
    let reset = heading(ui, cell.take_top(20.0), label, path);
    let stops = number(-6.0, 6.0, 0.0).speed(0.01);
    if path != "hdr.global" {
        ui.field(
            cell.take_bottom(23.0),
            "Fall",
            &format!("{path}.falloff"),
            &mut z.falloff,
            &number(0.0, 1.0, home.falloff).speed(0.002),
        );
        ui.field(
            cell.take_bottom(23.0),
            "Range",
            &format!("{path}.range"),
            &mut z.range,
            &number(-8.0, 8.0, home.range).speed(0.02),
        );
    } else {
        cell.take_bottom(46.0);
    }
    ui.field(
        cell.take_bottom(23.0),
        "Sat",
        &format!("{path}.saturation"),
        &mut z.saturation,
        &number(0.0, 2.0, 1.0).speed(0.003),
    );
    ui.field(
        cell.take_bottom(23.0),
        "Exp",
        &format!("{path}.exposure"),
        &mut z.exposure,
        &stops,
    );
    ui.jog(
        cell.take_bottom(16.0),
        &format!("{path}.exposure"),
        &mut z.exposure,
        &stops,
    );
    cell.take_bottom(5.0);
    // The puck edits the balance vector directly.
    let e = cell.w.min(cell.h);
    let c = cell.center();
    let disc = rect(c[0] - e * 0.5, c[1] - e * 0.5, e, e);
    ui.d.wheel(disc, 4.0, 1.0);
    let res = ui.interact(id(("hdr", path)), disc);
    let (inner, most) = (e * 0.42, HdrZone::MOST_BALANCE);
    if res.right {
        ui.s.context = Some(Asked {
            path: path.to_owned(),
            what: What::Wheel(most),
        });
    }
    if res.double {
        (z.x, z.y) = (0.0, 0.0);
    } else if res.held {
        let k = if ui.i.mods.shift { 0.1 } else { 0.5 } * most / inner;
        (z.x, z.y) = (z.x + res.drag[0] * k, z.y - res.drag[1] * k);
        let over = (z.x.hypot(z.y) / most).max(1.0);
        (z.x, z.y) = (z.x / over, z.y / over);
    }
    let at = [c[0] + z.x / most * inner, c[1] - z.y / most * inner];
    ui.d.disc(at, 5.0, [0.0, 0.0, 0.0, 0.8]);
    ui.d.disc(at, 3.6, BRIGHT);
    reset
}

fn mixer(ui: &mut Ui, r: Rect, m: &mut RgbMixer) {
    let mut r = r;
    let row = r.take_top(26.0);
    ui.check(
        rect(row.x, row.y, 130.0, row.h),
        "Monochrome",
        &mut m.monochrome,
    );
    ui.check(
        rect(row.x + 150.0, row.y, 170.0, row.h),
        "Preserve luminance",
        &mut m.preserve_luminance,
    );
    if ui.button(rect(row.right() - 100.0, row.y, 100.0, 24.0), "Reset") {
        *m = RgbMixer::default();
    }
    // Below the sliders if the row has no place left.
    let swaps = if row.w < 660.0 {
        rect(row.x, row.y + 160.0, row.w.min(280.0), 24.0)
    } else {
        rect(row.x + 330.0, row.y, row.w - 440.0, 24.0)
    };
    if ui.button(swaps.column(0, 3, 6.0), "Swap R G") {
        std::mem::swap(&mut m.red, &mut m.green);
    }
    if ui.button(swaps.column(1, 3, 6.0), "Swap G B") {
        std::mem::swap(&mut m.green, &mut m.blue);
    }
    if ui.button(swaps.column(2, 3, 6.0), "Swap R B") {
        std::mem::swap(&mut m.red, &mut m.blue);
    }
    r.take_top(8.0);
    let outputs = [
        ("Red output", "red", &mut m.red, RED),
        ("Green output", "green", &mut m.green, GREEN),
        ("Blue output", "blue", &mut m.blue, BLUE),
    ];
    for (i, (label, name, row, color)) in outputs.into_iter().enumerate() {
        let mut cell = r.column(i, 3, 24.0);
        ui.d.text(cell.take_top(24.0), label, NORMAL, color, Align::Left);
        for (j, from) in ["Red", "Green", "Blue"].into_iter().enumerate() {
            let neutral = if i == j { 1.0 } else { 0.0 };
            ui.slider(
                cell.take_top(30.0),
                from,
                &format!("mixer.{name}.{j}"),
                &mut row[j],
                &number(-2.0, 2.0, neutral),
            );
        }
    }
}

/// Linear light about as the picture shows it on a plain display.
fn to_screen(gamut: Gamut, color: [f32; 3]) -> [f32; 3] {
    let to = ColorSpace::SRGB;
    let m = to_f32(&gamut.convert_to(to.gamut));
    let light = apply(&m, color).map(|v| v.max(0.0));
    let shown = neutral_render(light, &ToneScale::new(100.0));
    shown.map(|v| to.transfer.encode(v.clamp(0.0, 1.0)))
}

fn slice(ui: &mut Ui, r: Rect, c: &mut ColorSlice) {
    let mut r = r;
    let row = r.take_top(26.0);
    let left = |row: Rect| rect(row.x, row.y, row.w - 112.0, row.h);
    let amount = number(0.0, 2.0, 1.0).speed(0.003);
    fields(
        ui,
        left(row),
        "slice",
        [
            ("Saturation", "saturation", &mut c.saturation, amount),
            ("Depth", "saturation_depth", &mut c.saturation_depth, SIGNED),
            (
                "Balance",
                "saturation_balance",
                &mut c.saturation_balance,
                SIGNED,
            ),
        ],
    );
    if ui.button(rect(row.right() - 100.0, row.y, 100.0, 24.0), "Reset") {
        *c = ColorSlice::default();
    }
    r.take_top(2.0);
    let turn = number(-180.0, 180.0, 0.0).decimals(1).speed(0.1);
    fields(
        ui,
        left(r.take_top(26.0)),
        "slice",
        [
            ("Density", "density", &mut c.density, SIGNED),
            ("Depth", "density_depth", &mut c.density_depth, SIGNED),
            ("Hue", "hue", &mut c.hue, turn),
        ],
    );
    r.take_top(6.0);
    let vectors = [
        ("Red", "red", &mut c.red),
        ("Skin", "skin", &mut c.skin),
        ("Yellow", "yellow", &mut c.yellow),
        ("Green", "green", &mut c.green),
        ("Cyan", "cyan", &mut c.cyan),
        ("Blue", "blue", &mut c.blue),
        ("Magenta", "magenta", &mut c.magenta),
    ];
    for (i, (label, name, v)) in vectors.into_iter().enumerate() {
        let mut cell = r.column(i, 7, 8.0);
        if heading(ui, cell.take_top(20.0), label, name) {
            *v = Default::default();
        }
        let hue = crispen::core::grade::SLICE_CENTERS[i] + v.center;
        ui.d.saturation_ramp(cell.take_top(16.0), 3.0, hue / 360.0);
        cell.take_top(6.0);
        let angle = |max: f32| number(-max, max, 0.0).decimals(1).speed(0.1);
        ui.field(
            cell.take_top(26.0),
            "Hue",
            &format!("slice.{name}.hue"),
            &mut v.hue,
            &angle(60.0),
        );
        ui.field(
            cell.take_top(26.0),
            "Sat",
            &format!("slice.{name}.saturation"),
            &mut v.saturation,
            &number(0.0, 2.0, 1.0).speed(0.003),
        );
        ui.field(
            cell.take_top(26.0),
            "Dens",
            &format!("slice.{name}.density"),
            &mut v.density,
            &SIGNED,
        );
        ui.field(
            cell.take_top(26.0),
            "Ctr",
            &format!("slice.{name}.center"),
            &mut v.center,
            &angle(10.0),
        );
    }
}

/// Returns the room that is left. `measure` becomes true if the strength for the noise
/// should be found.
fn detail(
    ui: &mut Ui,
    r: Rect,
    c: &mut Corrector,
    tool: &mut usize,
    texture_color: &mut bool,
    measure: &mut bool,
) -> Option<Rect> {
    let mut area = r;
    let mut left = area.take_left(r.w * 0.5 - 10.0);
    area.take_left(20.0);
    let mut right = area;
    // The rows below; some of them come and go.
    let n = &c.noise_reduction;
    let has_ai = n.ai > 0.0;
    let ai_over_time = has_ai && n.ai_fast;
    let over_time = n.temporal_frames > 0 && !ai_over_time;
    let mut height = 22.0 + 7.0 * 28.0 + 26.0 + 2.0 * (8.0 + 22.0) + 2.0 * 28.0 + 4.0 * 28.0;
    height += if ai_over_time { 0.0 } else { 28.0 };
    height += if over_time { 80.0 } else { 0.0 };
    let offset = ui.scroll("detail", left, height);
    ui.d.push_clip(left);
    let shown = if height > left.h { 8.0 } else { 0.0 };
    left = rect(left.x, left.y - offset, left.w - shown, height);
    if heading(ui, left.take_top(22.0), "Noise reduction", "nr") {
        c.noise_reduction = NoiseReduction::default();
    }
    let n = &mut c.noise_reduction;
    ui.slider(
        left.take_top(28.0),
        "Luma",
        "noise_reduction.luma",
        &mut n.luma,
        &number(0.0, 1.0, 0.0),
    );
    ui.slider(
        left.take_top(28.0),
        "Chroma",
        "noise_reduction.chroma",
        &mut n.chroma,
        &number(0.0, 1.0, 0.0),
    );
    // The network that sees other frames takes the place of this.
    if !ai_over_time {
        let mut frames = n.temporal_frames as f32;
        ui.slider(
            left.take_top(28.0),
            "Frames",
            "nr frames",
            &mut frames,
            &number(0.0, 5.0, 0.0).decimals(0),
        );
        n.temporal_frames = frames.round() as u32;
        if over_time {
            ui.slider(
                left.take_top(28.0),
                "Over time, luma",
                "noise_reduction.temporal_luma",
                &mut n.temporal_luma,
                &number(0.0, 1.0, 0.5),
            );
            ui.slider(
                left.take_top(28.0),
                "Over time, chroma",
                "noise_reduction.temporal_chroma",
                &mut n.temporal_chroma,
                &number(0.0, 1.0, 0.5),
            );
            let row = left.take_top(24.0);
            ui.check(row, "Follow motion", &mut n.temporal_motion);
        }
    }
    let mut radius = n.radius as f32;
    ui.slider(
        left.take_top(28.0),
        "Reach",
        "nr radius",
        &mut radius,
        &number(1.0, 5.0, 3.0).decimals(0),
    );
    n.radius = radius.round() as u32;
    ui.slider(
        left.take_top(28.0),
        "AI",
        "noise_reduction.ai",
        &mut n.ai,
        &number(0.0, 1.0, 0.0),
    );
    let mut row = left.take_top(26.0);
    *measure = ui.button(row.take_right(72.0).inset(1.0), "Measure");
    if has_ai {
        ui.check(row, "AI sees other frames", &mut n.ai_fast);
    }
    ui.slider(
        left.take_top(28.0),
        "Blend",
        "noise_reduction.blend",
        &mut n.blend,
        &number(0.0, 1.0, 1.0),
    );
    ui.slider(
        left.take_top(28.0),
        "Remove dirt",
        "repair.dirt",
        &mut c.repair.dirt,
        &number(0.0, 1.0, 0.0),
    );
    ui.slider(
        left.take_top(28.0),
        "Remove bands",
        "repair.bands",
        &mut c.repair.bands,
        &number(0.0, 0.05, 0.0).decimals(4).speed(0.00005),
    );
    left.take_top(8.0);
    if heading(ui, left.take_top(22.0), "Skin smoothing", "skin") {
        c.skin = SkinSmoothing::default();
    }
    ui.slider(
        left.take_top(28.0),
        "Amount",
        "skin.amount",
        &mut c.skin.amount,
        &number(0.0, 1.0, 0.0),
    );
    let row = left.take_top(28.0);
    ui.field(
        row.column(0, 2, 8.0),
        "Size",
        "skin.size",
        &mut c.skin.size,
        &number(0.0, 0.05, 0.012).decimals(3).speed(0.0001),
    );
    ui.field(
        row.column(1, 2, 8.0),
        "Texture",
        "skin.texture",
        &mut c.skin.texture,
        &number(0.0, 1.0, 1.0),
    );
    left.take_top(8.0);
    if heading(ui, left.take_top(22.0), "Original detail", "original") {
        c.original_detail = OriginalDetail::default();
    }
    let t = &mut c.original_detail;
    for (label, path, v, n) in [
        ("Bring back", "amount", &mut t.amount, number(0.0, 4.0, 0.0)),
        (
            "Size",
            "size",
            &mut t.size,
            number(0.0, 0.02, 0.002).decimals(4).speed(0.00005),
        ),
        ("Color", "color", &mut t.color, number(0.0, 1.0, 1.0)),
    ] {
        let path = format!("original_detail.{path}");
        ui.slider(left.take_top(28.0), label, &path, v, &n);
    }
    let row = left.take_top(28.0);
    let faint = number(0.0, 1.0, 0.0).decimals(3).speed(0.0003);
    let path = "original_detail.over";
    ui.field(row.column(0, 2, 8.0), "Over", path, &mut t.over, &faint);
    let n = number(0.0, 1.0, 0.0);
    let path = "original_detail.keep";
    ui.field(row.column(1, 2, 8.0), "Keep own", path, &mut t.keep, &n);
    ui.d.pop_clip();
    // The caller takes back this clip, after what it adds below.
    right = ui.room(("detail right", *tool), right, ROOM);
    let row = right.take_top(22.0);
    let names = rect(row.x, row.y, row.w - 26.0, row.h);
    for (i, name) in ["Blur", "Texture", "Camera", "Shake"]
        .into_iter()
        .enumerate()
    {
        if ui.toggle(names.column(i, 4, 6.0), name, *tool == i) {
            *tool = i;
        }
    }
    let reset = ui.reset([row.right() - 9.0, row.center()[1]], "blur");
    if *tool == 1 {
        if reset {
            c.texture = Texture::default();
        }
        right.take_top(4.0);
        texture(ui, right, &mut c.texture, texture_color);
        return None;
    }
    if *tool == 2 {
        if reset {
            c.camera_blur = CameraBlur::default();
            c.mosaic = Mosaic::default();
        }
        right.take_top(4.0);
        camera_blur(ui, right, c);
        return None;
    }
    if *tool == 3 {
        if reset {
            c.camera_shake = CameraShake::default();
        }
        right.take_top(4.0);
        camera_shake(ui, right, &mut c.camera_shake);
        return None;
    }
    if reset {
        c.blur = BlurSharpen::default();
    }
    let b = &mut c.blur;
    let size = number(0.0, 0.1, 0.0).decimals(3).speed(0.0001);
    let mut all = b.blur[0];
    if ui.slider(right.take_top(28.0), "Blur", "blur all", &mut all, &size) {
        b.blur = [all; 3];
    }
    let row = right.take_top(28.0);
    for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        ui.field(
            row.column(i, 3, 8.0),
            name,
            &format!("blur.blur.{i}"),
            &mut b.blur[i],
            &size,
        );
    }
    ui.slider(
        right.take_top(28.0),
        "Sharpen",
        "blur.sharpen",
        &mut b.sharpen,
        &number(0.0, 4.0, 0.0),
    );
    ui.slider(
        right.take_top(28.0),
        "Radius",
        "blur.sharpen_radius",
        &mut b.sharpen_radius,
        &number(0.0003, 0.01, 0.0015).decimals(4),
    );
    let row = right.take_top(28.0);
    ui.field(
        row.column(0, 3, 8.0),
        "Coring",
        "blur.coring",
        &mut b.coring,
        &number(0.0, 0.1, 0.0).decimals(3).speed(0.0001),
    );
    ui.field(
        row.column(1, 3, 8.0),
        "Mix",
        "blur.sharpen_mix",
        &mut b.sharpen_mix,
        &number(0.0, 1.0, 1.0).speed(0.002),
    );
    ui.field(
        row.column(2, 3, 8.0),
        "Edges",
        "blur.sharpen_edges",
        &mut b.sharpen_edges,
        &number(0.0, 0.3, 0.0).decimals(3).speed(0.0003),
    );
    right.take_top(8.0);
    if heading(ui, right.take_top(22.0), "Motion blur", "motion blur") {
        c.motion_blur = MotionBlur::default();
    }
    ui.slider(
        right.take_top(28.0),
        "Shutter",
        "motion_blur.shutter",
        &mut c.motion_blur.shutter,
        &number(0.0, 2.0, 0.0),
    );
    right.take_top(8.0);
    if heading(ui, right.take_top(22.0), "Flicker and drift", "flicker") {
        c.repair.flicker = 0.0;
        c.steady = SteadyLight::default();
    }
    ui.slider(
        right.take_top(28.0),
        "Remove",
        "repair.flicker",
        &mut c.repair.flicker,
        &number(0.0, 1.0, 0.0),
    );
    Some(right)
}

fn camera_blur(ui: &mut Ui, r: Rect, c: &mut Corrector) {
    let mut r = r;
    let m = &mut c.camera_blur;
    for (label, path, v, n) in [
        ("Length", "length", &mut m.length, number(0.0, 0.5, 0.0)),
        (
            "Angle",
            "angle",
            &mut m.angle,
            number(-180.0, 180.0, 0.0).decimals(1),
        ),
        ("Zoom", "zoom", &mut m.zoom, number(-0.5, 1.0, 0.0)),
        (
            "Roll",
            "roll",
            &mut m.roll,
            number(-90.0, 90.0, 0.0).decimals(1),
        ),
    ] {
        let path = format!("camera_blur.{path}");
        ui.slider(r.take_top(26.0), label, &path, v, &n);
    }
    let row = r.take_top(26.0);
    for (i, name) in ["X", "Y"].into_iter().enumerate() {
        let place = number(-4.0, 5.0, 0.5).decimals(3).speed(0.001);
        let path = format!("camera_blur.center.{i}");
        let v = &mut m.center[i];
        ui.field(row.column(i, 2, 10.0), name, &path, v, &place);
    }
    let row = r.take_top(24.0);
    ui.check(row.column(0, 2, 6.0), "At the window", &mut m.follow_window);
    ui.check(row.column(1, 2, 6.0), "Soft ends", &mut m.soft);
    let row = r.take_top(24.0);
    ui.check(row, "Starts at the picture", &mut m.from_here);
    r.take_top(8.0);
    if heading(ui, r.take_top(22.0), "Mosaic", "mosaic") {
        c.mosaic = Mosaic::default();
    }
    let m = &mut c.mosaic;
    let size = number(0.0, 0.2, 0.0).decimals(3).speed(0.0002);
    ui.slider(r.take_top(26.0), "Size", "mosaic.size", &mut m.size, &size);
    let row = r.take_top(24.0);
    for (i, (name, cells)) in [
        ("Squares", MosaicCells::Squares),
        ("Hexagons", MosaicCells::Hexagons),
    ]
    .into_iter()
    .enumerate()
    {
        if ui.toggle(row.column(i, 2, 6.0), name, m.cells == cells) {
            m.cells = cells;
        }
    }
}

const STYLES: [(&str, StylizeKind); 7] = [
    ("No style", StylizeKind::None),
    ("Paint", StylizeKind::Paint),
    ("Outlines", StylizeKind::Outlines),
    ("Relief", StylizeKind::Emboss),
    ("Pencil sketch", StylizeKind::Sketch),
    ("Scanlines", StylizeKind::Scanlines),
    ("Watercolor", StylizeKind::Watercolor),
];
/// A heading and five rows.
const STYLIZE_HEIGHT: f32 = 22.0 + 5.0 * 24.0;

fn stylize(ui: &mut Ui, mut r: Rect, t: &mut Stylize) {
    use StylizeKind as K;
    if heading(ui, r.take_top(22.0), "Stylize", "stylize") {
        *t = Stylize::default();
    }
    let now = STYLES.iter().position(|k| k.1 == t.kind).unwrap_or(0);
    let names = || STYLES.map(|k| k.0.to_owned()).to_vec();
    let row = r.take_top(24.0);
    if let Some(i) = ui.dropdown(row, "style", STYLES[now].0, names, Some(now)) {
        // Each style starts with what suits it.
        t.kind = STYLES[i].1;
        t.size = match t.kind {
            K::Paint | K::Watercolor => 0.008,
            _ => 0.004,
        };
        t.outline = if t.kind == K::Watercolor { 0.5 } else { 0.0 };
        t.angle = match t.kind {
            K::Emboss => 135.0,
            K::Sketch => 40.0,
            _ => 0.0,
        };
    }
    if t.kind == K::None {
        return;
    }
    let size = number(0.0005, 0.03, 0.004).decimals(4).speed(0.0001);
    for (label, path, v, n) in [
        (
            "Amount",
            "stylize.amount",
            &mut t.amount,
            number(0.0, 1.0, 1.0),
        ),
        ("Size", "stylize.size", &mut t.size, size),
        (
            "Strength",
            "stylize.strength",
            &mut t.strength,
            number(0.0, 1.0, 0.5),
        ),
    ] {
        ui.slider(r.take_top(24.0), label, path, v, &n);
    }
    let row = r.take_top(24.0);
    let (left, right) = (row.column(0, 2, 8.0), row.column(1, 2, 8.0));
    if matches!(t.kind, K::Paint | K::Watercolor) {
        let n = number(0.0, 1.0, 0.0);
        ui.field(left, "Outline", "stylize.outline", &mut t.outline, &n);
        if t.kind == K::Watercolor {
            return;
        }
        let mut steps = t.steps as f32;
        let n = number(0.0, 24.0, 0.0).decimals(0).speed(0.1);
        ui.field(right, "Steps", "stylize.steps", &mut steps, &n);
        t.steps = steps.round() as u32;
        return;
    }
    if t.kind != K::Outlines {
        let n = number(-180.0, 180.0, 0.0).decimals(0).speed(0.5);
        ui.field(left, "Angle", "stylize.angle", &mut t.angle, &n);
    }
    if t.kind != K::Scanlines {
        ui.check(right, "In color", &mut t.colored);
    }
}

const ACROSS_TIME: [(&str, TrailKind); 4] = [
    ("No other frames", TrailKind::None),
    ("Trails", TrailKind::Trails),
    ("Smear", TrailKind::Smear),
    ("Stop motion", TrailKind::Steps),
];
const TRAIL_BLENDS: [(&str, TrailBlend); 3] = [
    ("Mixed", TrailBlend::Mix),
    ("Lighter wins", TrailBlend::Lighter),
    ("Darker wins", TrailBlend::Darker),
];
/// A heading and six rows.
const TRAILS_HEIGHT: f32 = 22.0 + 6.0 * 24.0;

fn trails(ui: &mut Ui, mut r: Rect, t: &mut Trails) {
    use TrailKind as K;
    if heading(ui, r.take_top(22.0), "Across time", "trails") {
        *t = Trails::default();
    }
    let now = ACROSS_TIME.iter().position(|k| k.1 == t.kind).unwrap_or(0);
    let names = || ACROSS_TIME.map(|k| k.0.to_owned()).to_vec();
    let mut row = r.take_top(24.0);
    if matches!(t.kind, K::Trails | K::Smear) {
        let blend = TRAIL_BLENDS.iter().position(|b| b.1 == t.blend);
        let blend = blend.unwrap_or(0);
        let names = || TRAIL_BLENDS.map(|b| b.0.to_owned()).to_vec();
        let right = row.column(1, 2, 8.0);
        row = row.column(0, 2, 8.0);
        let chosen = ui.dropdown(
            right,
            "trail-blend",
            TRAIL_BLENDS[blend].0,
            names,
            Some(blend),
        );
        if let Some(i) = chosen {
            t.blend = TRAIL_BLENDS[i].1;
        }
    }
    if let Some(i) = ui.dropdown(row, "trail-kind", ACROSS_TIME[now].0, names, Some(now)) {
        t.kind = ACROSS_TIME[i].1;
    }
    if t.kind == K::None {
        return;
    }
    let mut frames = t.frames as f32;
    let n = number(1.0, 10.0, 4.0).decimals(0).speed(0.05);
    let label = match t.kind {
        K::Trails => "Copies",
        K::Smear => "Each side",
        _ => "Hold",
    };
    ui.slider(r.take_top(24.0), label, "trails.frames", &mut frames, &n);
    t.frames = frames.round().clamp(1.0, 10.0) as u32;
    let share = number(0.0, 1.0, 0.0);
    if t.kind == K::Steps {
        ui.slider(
            r.take_top(24.0),
            "Uneven",
            "trails.uneven",
            &mut t.uneven,
            &share,
        );
        let mut start = t.start as f32;
        let n = number(0.0, 1e6, 0.0).decimals(0).speed(0.1);
        let left = r.take_top(24.0).column(0, 2, 8.0);
        ui.field(left, "From frame", "trails.start", &mut start, &n);
        t.start = start.max(0.0).round() as u32;
        return;
    }
    if t.kind == K::Trails {
        let n = number(0.0, 1.0, 0.7);
        ui.slider(r.take_top(24.0), "Fade", "trails.fade", &mut t.fade, &n);
    }
    let row = r.take_top(24.0);
    let (left, right) = (row.column(0, 2, 8.0), row.column(1, 2, 8.0));
    ui.field(left, "Brighter", "trails.brighter", &mut t.brighter, &share);
    ui.field(
        right,
        "Colorful",
        "trails.colorful",
        &mut t.colorful,
        &share,
    );
    if t.kind == K::Smear {
        return;
    }
    let row = r.take_top(24.0);
    let n = number(0.0, 0.5, 0.0).decimals(3).speed(0.0005);
    ui.field(row.column(0, 3, 8.0), "Move", "trails.pan", &mut t.pan, &n);
    let degrees = number(-180.0, 180.0, 0.0).decimals(0).speed(0.5);
    let angle = &mut t.pan_angle;
    ui.field(
        row.column(1, 3, 8.0),
        "Way",
        "trails.pan_angle",
        angle,
        &degrees,
    );
    ui.check(row.column(2, 3, 8.0), "One frame", &mut t.same_frame);
    let row = r.take_top(24.0);
    let n = number(0.5, 2.0, 1.0).decimals(3).speed(0.001);
    ui.field(
        row.column(0, 2, 8.0),
        "Zoom",
        "trails.zoom",
        &mut t.zoom,
        &n,
    );
    let n = number(-180.0, 180.0, 0.0).decimals(1).speed(0.1);
    ui.field(
        row.column(1, 2, 8.0),
        "Turn",
        "trails.turn",
        &mut t.turn,
        &n,
    );
}

/// A heading and four rows.
const PRISM_HEIGHT: f32 = 22.0 + 4.0 * 24.0;

fn prism(ui: &mut Ui, mut r: Rect, t: &mut Prism) {
    if heading(ui, r.take_top(22.0), "Prism blur", "prism") {
        *t = Prism::default();
    }
    let small = |most, usual| number(0.0, most, usual).decimals(4).speed(0.0001);
    let distance = number(-0.1, 0.1, 0.0).decimals(4).speed(0.0002);
    for (label, path, v, n) in [
        ("Colors", "prism.distance", &mut t.distance, distance),
        ("Smear", "prism.smear", &mut t.smear, number(0.0, 1.0, 0.5)),
        ("Blur", "prism.blur", &mut t.blur, small(0.03, 0.0)),
    ] {
        ui.slider(r.take_top(24.0), label, path, v, &n);
    }
    let row = r.take_top(24.0);
    for (i, name) in ["X", "Y"].into_iter().enumerate() {
        let n = number(-4.0, 5.0, 0.5).decimals(3).speed(0.001);
        let path = format!("prism.center.{i}");
        ui.field(row.column(i, 2, 8.0), name, &path, &mut t.center[i], &n);
    }
}

/// Where a picture was broadcast, recorded or shown.
fn sets() -> [(&'static str, Television); 5] {
    let on = Television {
        enabled: true,
        ..Television::default()
    };
    [
        ("Off", Television::default()),
        ("Broadcast", on.clone()),
        (
            "Tape",
            Television {
                softness: 0.25,
                color_softness: 0.7,
                noise: 0.12,
                wobble: 0.25,
                tracking: 0.4,
                dropouts: 0.4,
                ..on.clone()
            },
        ),
        (
            "Weak aerial",
            Television {
                noise: 0.4,
                color_noise: 0.2,
                ghost: 0.35,
                roll_speed: 40.0,
                ..on.clone()
            },
        ),
        (
            "Old tube",
            Television {
                lines: 0.6,
                line_count: 240,
                curve: 0.5,
                ..on
            },
        ),
    ]
}

/// A heading and a row, and nine more while it is on. A little room follows.
fn tv_height(t: &Television) -> f32 {
    22.0 + 24.0 + 3.0 + if t.enabled { 9.0 * 24.0 } else { 0.0 }
}

fn television(ui: &mut Ui, mut r: Rect, t: &mut Television) {
    if heading(ui, r.take_top(22.0), "Old television", "tv") {
        *t = Television::default();
    }
    let sets = sets();
    let now = sets.iter().position(|s| s.1 == *t);
    let name = now.map_or("Own settings", |i| sets[i].0);
    let names = || sets.iter().map(|s| s.0.to_owned()).collect();
    if let Some(i) = ui.dropdown(r.take_top(24.0), "tv-set", name, names, now) {
        *t = sets[i].1.clone();
    }
    // The rows have no room before the next frame.
    if !t.enabled || r.h < 9.0 * 24.0 {
        return;
    }
    let mut count = t.line_count as f32;
    let mut seed = t.seed as f32;
    let share = |usual| number(0.0, 1.0, usual);
    let small = |most: f32, usual| number(-most, most, usual).decimals(3).speed(0.0005);
    let fine = number(0.0005, 0.1, 0.003).decimals(4).speed(0.0001);
    let whole = |least, most, usual| number(least, most, usual).decimals(0).speed(0.5);
    let rows = [
        ("Soft", "tv.softness", &mut t.softness, share(0.15)),
        (
            "Soft color",
            "tv.color_softness",
            &mut t.color_softness,
            share(0.4),
        ),
        ("Snow", "tv.noise", &mut t.noise, share(0.05)),
        (
            "In color",
            "tv.color_noise",
            &mut t.color_noise,
            share(0.05),
        ),
        ("Flakes", "tv.noise_size", &mut t.noise_size, fine),
        (
            "Color shift",
            "tv.color_shift",
            &mut t.color_shift,
            small(0.2, 0.003),
        ),
        ("Ghost", "tv.ghost", &mut t.ghost, share(0.0)),
        (
            "Ghost at",
            "tv.ghost_offset",
            &mut t.ghost_offset,
            small(0.5, 0.03),
        ),
        ("Wobble", "tv.wobble", &mut t.wobble, share(0.0)),
        ("Torn", "tv.tracking", &mut t.tracking, share(0.0)),
        ("Dropouts", "tv.dropouts", &mut t.dropouts, share(0.0)),
        ("Curve", "tv.curve", &mut t.curve, share(0.0)),
        ("Lines", "tv.lines", &mut t.lines, share(0.0)),
        (
            "Count",
            "tv.line_count",
            &mut count,
            whole(1.0, 4000.0, 480.0),
        ),
        (
            "Roll",
            "tv.roll",
            &mut t.roll,
            number(-1e4, 1e4, 0.0).decimals(3).speed(0.002),
        ),
        (
            "Speed",
            "tv.roll_speed",
            &mut t.roll_speed,
            number(-100.0, 100.0, 0.0).decimals(1).speed(0.1),
        ),
        ("Bar", "tv.bar", &mut t.bar, share(0.08)),
        ("Seed", "tv.seed", &mut seed, whole(0.0, 9999.0, 0.0)),
    ];
    let mut row = r;
    for (i, (label, path, v, n)) in rows.into_iter().enumerate() {
        if i % 2 == 0 {
            row = r.take_top(24.0);
        }
        ui.field(row.column(i % 2, 2, 8.0), label, path, v, &n);
    }
    t.line_count = count.round().max(1.0) as u32;
    t.seed = seed.round().max(0.0) as u32;
}

/// A heading and two rows. A little room follows.
const COMPRESSION_HEIGHT: f32 = 22.0 + 2.0 * 24.0 + 3.0;

fn compression(ui: &mut Ui, mut r: Rect, t: &mut Compression) {
    if heading(ui, r.take_top(22.0), "JPEG damage", "compression") {
        *t = Compression::default();
    }
    let row = r.take_top(24.0);
    ui.check(row.column(0, 2, 8.0), "Compressed", &mut t.enabled);
    let n = number(1.0, 100.0, 10.0).decimals(0).speed(0.2);
    let path = "compression.quality";
    ui.field(row.column(1, 2, 8.0), "Quality", path, &mut t.quality, &n);
    let row = r.take_top(24.0);
    let n = number(0.0, 0.5, 0.0075).decimals(4).speed(0.0002);
    let path = "compression.size";
    ui.field(row.column(0, 2, 8.0), "Squares", path, &mut t.size, &n);
    let path = "compression.width";
    let n = number(0.1, 10.0, 1.0);
    ui.field(row.column(1, 2, 8.0), "Width", path, &mut t.width, &n);
}

/// A heading and four rows.
const HALOS_HEIGHT: f32 = 22.0 + 4.0 * 24.0;

/// Color beside bright things that the lens put there.
fn halos(ui: &mut Ui, mut r: Rect, t: &mut Halos) {
    if heading(ui, r.take_top(22.0), "Purple halos", "halos") {
        *t = Halos::default();
    }
    let size = number(0.0, 0.02, 0.003).decimals(4).speed(0.00005);
    for (label, path, v, n) in [
        (
            "Purple",
            "halos.purple",
            &mut t.purple,
            number(0.0, 1.0, 0.0),
        ),
        ("Green", "halos.green", &mut t.green, number(0.0, 1.0, 0.0)),
        ("Size", "halos.size", &mut t.size, size),
    ] {
        ui.slider(r.take_top(24.0), label, path, v, &n);
    }
    let row = r.take_top(24.0);
    for (i, (label, path, v, n)) in [
        (
            "Edges over",
            "halos.step",
            &mut t.step,
            number(0.0, 1.0, 0.15),
        ),
        (
            "Keep areas",
            "halos.keep",
            &mut t.keep,
            number(0.0, 1.0, 1.0),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        ui.field(row.column(i, 2, 8.0), label, path, v, &n);
    }
}

/// Shapes of film, television and phones.
const SHAPES: [(&str, f32); 11] = [
    ("Shape of the clip", 0.0),
    ("Square", 1.0),
    ("4:3", 4.0 / 3.0),
    ("1.375 Academy", 1.375),
    ("1.66", 5.0 / 3.0),
    ("16:9", 16.0 / 9.0),
    ("1.85", 1.85),
    ("2.0", 2.0),
    ("2.39 Scope", 2.39),
    ("2.76 Ultra Panavision", 2.76),
    ("9:16", 9.0 / 16.0),
];
/// A heading and seven rows.
const GATE_HEIGHT: f32 = 22.0 + 7.0 * 24.0;

fn gate(ui: &mut Ui, mut r: Rect, t: &mut Gate) {
    if heading(ui, r.take_top(22.0), "Frame", "gate") {
        *t = Gate::default();
    }
    let mut pair = || {
        let row = r.take_top(24.0);
        [row.column(0, 2, 8.0), row.column(1, 2, 8.0)]
    };
    let share = |usual| number(0.0, 1.0, usual);
    let small = |most, usual| number(0.0, most, usual).decimals(3).speed(0.0005);
    let [left, right] = pair();
    ui.check(left, "In an opening", &mut t.enabled);
    let now = SHAPES.iter().position(|s| (s.1 - t.ratio).abs() < 0.001);
    let names = || SHAPES.map(|s| s.0.to_owned()).to_vec();
    let name = now.map_or("Other shape", |i| SHAPES[i].0);
    if let Some(i) = ui.dropdown(right, "gate-shape", name, names, now) {
        (t.ratio, t.enabled) = (SHAPES[i].1, true);
    }
    let [left, right] = pair();
    let n = number(0.0, 10.0, 0.0).decimals(3).speed(0.002);
    ui.field(left, "Ratio", "gate.ratio", &mut t.ratio, &n);
    let n = number(0.05, 1.0, 1.0);
    ui.field(right, "Size", "gate.scale", &mut t.scale, &n);
    let [left, right] = pair();
    ui.field(left, "Round", "gate.round", &mut t.round, &share(0.0));
    ui.field(right, "Soft", "gate.soft", &mut t.soft, &small(0.5, 0.0));
    let [left, right] = pair();
    let fills = [
        ("A color around it", GateFill::Color),
        ("Filled with the picture", GateFill::Picture),
    ];
    let now = (t.fill == GateFill::Picture) as usize;
    let names = || fills.map(|f| f.0.to_owned()).to_vec();
    if let Some(i) = ui.dropdown(left, "gate-fill", fills[now].0, names, Some(now)) {
        t.fill = fills[i].1;
    }
    if t.fill == GateFill::Picture {
        let (fade, blur) = (right.column(0, 2, 4.0), right.column(1, 2, 4.0));
        ui.field(fade, "Tint", "gate.fade", &mut t.fade, &share(0.3));
        ui.field(blur, "Blur", "gate.blur", &mut t.blur, &small(0.25, 0.03));
    }
    let row = r.take_top(24.0);
    for (i, name) in ["Red", "Green", "Blue"].into_iter().enumerate() {
        let n = number(0.0, 4.0, 0.0).decimals(3).speed(0.001);
        let path = format!("gate.color.{i}");
        ui.field(row.column(i, 3, 8.0), name, &path, &mut t.color[i], &n);
    }
    ui.slider(
        r.take_top(24.0),
        "Shadow",
        "gate.shadow",
        &mut t.shadow,
        &share(0.0),
    );
    let row = r.take_top(24.0);
    let way = number(-180.0, 180.0, -45.0).decimals(0).speed(0.5);
    for (i, (label, path, v, n)) in [
        ("Way", "gate.shadow_angle", &mut t.shadow_angle, way),
        (
            "Far",
            "gate.shadow_distance",
            &mut t.shadow_distance,
            small(0.5, 0.01),
        ),
        (
            "Soft",
            "gate.shadow_blur",
            &mut t.shadow_blur,
            small(0.5, 0.02),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        ui.field(row.column(i, 3, 8.0), label, path, v, &n);
    }
}

const DRAWN_SKY_HEIGHT: f32 = 15.0 * 24.0;

fn sky_height(t: &Sky) -> f32 {
    let first = 22.0 + 24.0;
    let rest = 8.0 * 24.0;
    match t.kind {
        SkyKind::None => first,
        SkyKind::Picture => first + 24.0 + 44.0 + 24.0 + rest,
        SkyKind::Drawn => first + DRAWN_SKY_HEIGHT + rest,
    }
}

fn drawn_sky(ui: &mut Ui, mut r: Rect, t: &mut Sky) {
    let share = |usual| number(0.0, 1.0, usual);
    let fine = |most, usual| number(0.0, most, usual).decimals(3).speed(0.001);
    for (title, path, color, usual) in [
        ("Above", "sky.color", &mut t.color, Sky::default().color),
        (
            "Horizon",
            "sky.horizon_color",
            &mut t.horizon_color,
            Sky::default().horizon_color,
        ),
        (
            "Clouds",
            "sky.cloud_color",
            &mut t.cloud_color,
            Sky::default().cloud_color,
        ),
        (
            "Sun",
            "sky.sun_color",
            &mut t.sun_color,
            Sky::default().sun_color,
        ),
    ] {
        let mut row = r.take_top(24.0);
        ui.note(row.take_left(52.0), title, Align::Left);
        for (i, name) in ["R", "G", "B"].into_iter().enumerate() {
            let path = format!("{path}.{i}");
            let n = fine(4.0, usual[i]);
            ui.field(row.column(i, 3, 6.0), name, &path, &mut color[i], &n);
        }
    }
    let usual = Sky::default();
    for (label, path, v, n) in [
        ("Cover", "sky.cover", &mut t.cover, share(usual.cover)),
        ("Clouds", "sky.clouds", &mut t.clouds, share(usual.clouds)),
        (
            "Softness",
            "sky.softness",
            &mut t.softness,
            share(usual.softness),
        ),
        ("Detail", "sky.detail", &mut t.detail, share(usual.detail)),
        (
            "Sun",
            "sky.sun",
            &mut t.sun,
            number(0.0, 50.0, 0.0).decimals(1),
        ),
        ("Glare", "sky.glare", &mut t.glare, fine(1.0, usual.glare)),
    ] {
        ui.slider(r.take_top(24.0), label, path, v, &n);
    }
    let [x, y] = &mut t.sun_center;
    let place = |usual| number(-1.0, 2.0, usual).decimals(3).speed(0.001);
    let slow = number(-1.0, 1.0, 0.0).decimals(4).speed(0.0002);
    let rows = [
        [
            ("Horizon", "sky.horizon", &mut t.horizon, place(0.7)),
            ("Haze", "sky.haze", &mut t.haze, number(0.01, 4.0, 0.25)),
        ],
        [
            (
                "Cloud size",
                "sky.cloud_size",
                &mut t.cloud_size,
                number(0.02, 20.0, 0.6),
            ),
            (
                "Stretch",
                "sky.stretch",
                &mut t.stretch,
                number(0.1, 10.0, 1.5),
            ),
        ],
        [
            ("Drift", "sky.drift", &mut t.drift, slow),
            ("Change", "sky.change", &mut t.change, slow),
        ],
        [
            (
                "Other clouds",
                "sky.time",
                &mut t.time,
                number(0.0, 1000.0, 0.0).decimals(1).speed(0.01),
            ),
            ("Sun size", "sky.sun_size", &mut t.sun_size, fine(1.0, 0.02)),
        ],
        [
            ("Sun X", "sky.sun_center.0", x, place(0.7)),
            ("Sun Y", "sky.sun_center.1", y, place(0.3)),
        ],
    ];
    for cells in rows {
        let row = r.take_top(24.0);
        for (i, (label, path, v, n)) in cells.into_iter().enumerate() {
            ui.field(row.column(i, 2, 8.0), label, path, v, &n);
        }
    }
}

const DISTORTIONS: [(&str, DistortKind); 7] = [
    ("Pins only", DistortKind::None),
    ("Bulge", DistortKind::Bulge),
    ("Twirl", DistortKind::Twirl),
    ("Ripples", DistortKind::Ripples),
    ("Waves", DistortKind::Waves),
    ("Mirror", DistortKind::Mirror),
    ("Kaleidoscope", DistortKind::Kaleidoscope),
];
const RIPPLES: [(&str, RippleShape); 6] = [
    ("Round", RippleShape::Round),
    ("Round, getting wider", RippleShape::Widening),
    ("Square", RippleShape::Square),
    ("Star", RippleShape::Star),
    ("Rays", RippleShape::Rays),
    ("Straight", RippleShape::Straight),
];
const BEYOND: [(&str, DistortEdge); 4] = [
    ("Beyond the edge: mirrored", DistortEdge::Mirror),
    ("Beyond the edge: repeated", DistortEdge::Repeat),
    ("Beyond the edge: stretched", DistortEdge::Stretch),
    ("Beyond the edge: black", DistortEdge::Black),
];

/// What a kind of distortion can be set to.
struct DistortRows {
    shape: bool,
    amount: bool,
    size: bool,
    angle: bool,
    /// Length, phase and speed.
    waves: bool,
    shine: bool,
    parts: bool,
    window: bool,
    lines: bool,
}

impl DistortRows {
    fn of(d: &Distort) -> DistortRows {
        use {DistortKind as K, RippleShape as S};
        let ripples = d.kind == K::Ripples;
        let waves = ripples || d.kind == K::Waves;
        let size = ripples || matches!(d.kind, K::Bulge | K::Twirl);
        DistortRows {
            shape: ripples,
            amount: size || waves,
            size,
            angle: matches!(d.kind, K::Waves | K::Mirror | K::Kaleidoscope)
                || ripples && !matches!(d.shape, S::Round | S::Widening),
            waves,
            shine: ripples,
            parts: d.kind == K::Kaleidoscope || ripples && matches!(d.shape, S::Star | S::Rays),
            window: !matches!(d.kind, K::None | K::Waves),
            lines: d.pins.iter().any(|p| p.joined),
        }
    }

    fn height(&self) -> f32 {
        let sliders = [self.amount, self.size, self.angle, self.shine, self.parts];
        let sliders = sliders.iter().filter(|on| **on).count() + 3 * usize::from(self.waves);
        let checks = usize::from(self.window) + usize::from(self.lines);
        // What is always there: a heading, two lists, the count of the pins and three notes.
        22.0 + 30.0
            + 28.0
            + 3.0 * 18.0
            + 28.0 * f32::from(u8::from(self.shape))
            + 26.0 * sliders as f32
            + 24.0 * checks as f32
    }
}

fn distort(ui: &mut Ui, all: Rect, d: &mut Distort) {
    use DistortKind as K;
    let height = DistortRows::of(d).height();
    let offset = ui.scroll("distort", all, height);
    ui.d.push_clip(all);
    let shown = if height > all.h { 8.0 } else { 0.0 };
    let mut r = rect(all.x, all.y - offset, all.w - shown, height.max(all.h));
    if heading(ui, r.take_top(22.0), "Distort the picture", "distort") {
        *d = Distort::default();
    }
    let row = r.take_top(26.0);
    let now = DISTORTIONS.iter().position(|k| k.1 == d.kind).unwrap_or(0);
    let names = || DISTORTIONS.map(|k| k.0.to_owned()).to_vec();
    let place = rect(row.x, row.y, row.w * 0.42, 24.0);
    if let Some(i) = ui.dropdown(place, "distort kind", DISTORTIONS[now].0, names, Some(now)) {
        d.kind = DISTORTIONS[i].1;
    }
    let now = BEYOND.iter().position(|k| k.1 == d.edge).unwrap_or(0);
    let names = || BEYOND.map(|k| k.0.to_owned()).to_vec();
    let place = rect(row.x + row.w * 0.42 + 8.0, row.y, row.w * 0.58 - 8.0, 24.0);
    if let Some(i) = ui.dropdown(place, "distort edge", BEYOND[now].0, names, Some(now)) {
        d.edge = BEYOND[i].1;
    }
    r.take_top(4.0);
    if d.kind == K::Ripples {
        let now = RIPPLES.iter().position(|s| s.1 == d.shape).unwrap_or(0);
        let names = || RIPPLES.map(|s| s.0.to_owned()).to_vec();
        let place = r.take_top(28.0);
        let place = rect(place.x, place.y, place.w, 24.0);
        if let Some(i) = ui.dropdown(place, "ripple shape", RIPPLES[now].0, names, Some(now)) {
            d.shape = RIPPLES[i].1;
        }
    }
    let on = DistortRows::of(d);
    let most = match d.kind {
        K::Twirl | K::Waves => 4.0,
        _ => 1.0,
    };
    for (shown, label, path, v, n) in [
        (
            on.amount,
            "Amount",
            "amount",
            &mut d.amount,
            number(-most, most, 0.5),
        ),
        (on.size, "Size", "size", &mut d.size, number(0.02, 2.0, 0.5)),
        (
            on.angle,
            "Angle",
            "angle",
            &mut d.angle,
            number(-180.0, 180.0, 0.0).decimals(1),
        ),
        (
            on.waves,
            "Length",
            "length",
            &mut d.length,
            number(0.005, 1.0, 0.1).decimals(3),
        ),
        (
            on.waves,
            "Phase",
            "phase",
            &mut d.phase,
            number(0.0, 1.0, 0.0),
        ),
        (
            on.waves,
            "Speed",
            "speed",
            &mut d.speed,
            number(-20.0, 20.0, 0.0).decimals(1),
        ),
        (on.shine, "Shine", "shine", &mut d.shine, UNIT),
    ] {
        if shown {
            let path = format!("distort.{path}");
            ui.slider(r.take_top(26.0), label, &path, v, &n);
        }
    }
    if on.parts {
        let mut parts = d.parts as f32;
        let n = number(2.0, 24.0, 6.0).decimals(0);
        ui.slider(r.take_top(26.0), "Parts", "distort.parts", &mut parts, &n);
        d.parts = parts.round() as u32;
    }
    if on.window {
        ui.check(r.take_top(24.0), "At the window", &mut d.follow_window);
    }
    r.take_top(4.0);
    let row = r.take_top(24.0);
    let count = format!("Pins: {} of {}", d.pins.len(), Distort::MAX_PINS);
    ui.note(row.column(0, 2, 6.0), &count, Align::Left);
    if ui.button_if(row.column(1, 2, 6.0), "Remove all pins", !d.pins.is_empty()) {
        d.pins.clear();
    }
    if on.lines {
        ui.check(r.take_top(24.0), "Round lines", &mut d.round);
    }
    for line in [
        "Drag in the picture to pull it. A click holds a place,",
        "Shift joins it to the last one by a line, and a right",
        "click removes it.",
    ] {
        ui.note(r.take_top(18.0), line, Align::Left);
    }
    ui.d.pop_clip();
}

fn camera_shake(ui: &mut Ui, r: Rect, s: &mut CameraShake) {
    let mut r = r;
    let far = || number(0.0, 0.1, 0.0).decimals(3).speed(0.0002);
    for (label, path, v, n) in [
        ("Sideways", "pan", &mut s.pan, far()),
        ("Up, down", "tilt", &mut s.tilt, far()),
        ("Roll", "roll", &mut s.roll, number(0.0, 10.0, 0.0)),
        ("Zoom", "zoom", &mut s.zoom, far()),
        (
            "Frames",
            "period",
            &mut s.period,
            number(2.0, 240.0, 48.0).decimals(0),
        ),
        ("Jolts", "jolts", &mut s.jolts, number(0.0, 1.0, 0.3)),
        ("Shutter", "shutter", &mut s.shutter, UNIT),
    ] {
        ui.slider(
            r.take_top(26.0),
            label,
            &format!("camera_shake.{path}"),
            v,
            &n,
        );
    }
    r.take_top(4.0);
    let row = r.take_top(24.0);
    ui.check(row.column(0, 2, 6.0), "Hide edges", &mut s.cover);
    if ui.button(row.column(1, 2, 6.0), "Another") {
        s.seed = s.seed.wrapping_add(1);
    }
}

fn texture(ui: &mut Ui, r: Rect, t: &mut Texture, of_color: &mut bool) {
    let mut r = r;
    let row = r.take_top(22.0);
    let shown = match (t.apart, *of_color) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    };
    for (i, name) in ["Together", "Brightness", "Color"].into_iter().enumerate() {
        if ui.toggle(row.column(i, 3, 6.0), name, shown == i) {
            (t.apart, *of_color) = (i > 0, i == 2);
        }
    }
    r.take_top(4.0);
    let color = t.apart && *of_color;
    let (name, strength, home) = match color {
        true => ("texture.color_strength", &mut t.color_strength, 0.1),
        false => ("texture.strength", &mut t.strength, 0.2),
    };
    let amount = number(0.0, 1.0, home);
    ui.slider(r.take_top(24.0), "Strength", name, strength, &amount);
    // All sizes move together and keep their differences.
    let sizes = if color { t.color } else { t.sizes() };
    let mean = sizes.iter().sum::<f32>() / 6.0;
    let mut all = mean;
    let moved = ui.slider(
        r.take_top(24.0),
        "All sizes",
        if color {
            "texture all color"
        } else {
            "texture all"
        },
        &mut all,
        &SIGNED,
    );
    let light = [
        &mut t.tiny,
        &mut t.fine,
        &mut t.small,
        &mut t.medium,
        &mut t.coarse,
        &mut t.rough,
    ];
    let names = ["Tiny", "Fine", "Small", "Medium", "Coarse", "Rough"];
    let of_size = light.into_iter().zip(&mut t.color);
    for (i, (label, (light, of_color))) in names.into_iter().zip(of_size).enumerate() {
        let (v, name) = match color {
            true => (of_color, format!("texture.color.{i}")),
            false => (light, format!("texture.{}", label.to_lowercase())),
        };
        if moved {
            *v = (*v + all - mean).clamp(-1.0, 1.0);
        }
        ui.slider(r.take_top(24.0), label, &name, v, &SIGNED);
    }
    r.take_top(4.0);
    let row = r.take_top(24.0);
    for (i, (label, name, v)) in [
        ("Shad", "shadows", &mut t.shadows),
        ("Mid", "midtones", &mut t.midtones),
        ("High", "highlights", &mut t.highlights),
    ]
    .into_iter()
    .enumerate()
    {
        let n = number(0.0, 1.0, 1.0);
        ui.field(
            row.column(i, 3, 8.0),
            label,
            &format!("texture.{name}"),
            v,
            &n,
        );
    }
    let row = r.take_top(24.0);
    for (i, (label, name, v, home)) in [
        ("Midtones from", "low", &mut t.low, 0.3),
        ("to", "high", &mut t.high, 0.7),
    ]
    .into_iter()
    .enumerate()
    {
        let n = number(0.0, 1.0, home);
        ui.field(
            row.column(i, 2, 8.0),
            label,
            &format!("texture.{name}"),
            v,
            &n,
        );
    }
}
