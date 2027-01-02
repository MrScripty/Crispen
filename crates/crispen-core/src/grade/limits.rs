//! The values a parameter may take when it is set from outside.
//!
//! They are at least as wide as the controls of the application, and end where
//! a tool stops doing anything sensible.

use serde_json::Value;

use super::animate::ParamError;

/// Paths of parameters and their lowest and highest value. `*` stands for one or
/// more names, and positions in lists are left out. The first match counts.
const LIMITS: &[(&str, f64, f64)] = &[
    ("sizing.pan", -4.0, 4.0),
    ("sizing.tilt", -4.0, 4.0),
    ("sizing.zoom", 0.05, 16.0),
    ("sizing.rotation", -360.0, 360.0),
    ("repair.bands", 0.0, 0.05),
    ("repair.dirt", 0.0, 1.0),
    ("repair.flicker", 0.0, 1.0),
    ("steady.exposure", 0.0, 1.0),
    ("steady.color", 0.0, 1.0),
    ("adaptation.*.kelvin", 1667.0, 50_000.0),
    ("adaptation.*.tint", -150.0, 150.0),
    ("adaptation.*.xy", 0.01, 0.9),
    ("contrast_pop.amount", -1.0, 1.0),
    ("contrast_pop.size", 0.0, 0.2),
    ("contrast_pop.*", 0.0, 1.0),
    ("texture.strength", 0.0, 1.0),
    ("texture.shadows", 0.0, 1.0),
    ("texture.midtones", 0.0, 1.0),
    ("texture.highlights", 0.0, 1.0),
    ("texture.low", 0.0, 1.0),
    ("texture.high", 0.0, 1.0),
    ("texture.color_strength", 0.0, 1.0),
    ("texture.color", -1.0, 1.0),
    ("texture.*", -1.0, 1.0),
    ("noise_reduction.temporal_frames", 0.0, 5.0),
    ("noise_reduction.radius", 1.0, 5.0),
    ("noise_reduction.*", 0.0, 1.0),
    ("motion_blur.shutter", 0.0, 2.0),
    ("screen.color", 0.0, 16.0),
    ("screen.shrink_grow", -0.25, 0.25),
    ("screen.blur", 0.0, 0.25),
    ("screen.*", 0.0, 1.0),
    ("despill.amount", 0.0, 1.0),
    ("despill.hue", -1.0, 2.0),
    ("patch.source", -1.0, 1.0),
    ("even_out.color", 0.0, 16.0),
    ("even_out.*", 0.0, 1.0),
    ("primaries.temperature", -4000.0, 4000.0),
    ("primaries.tint", -100.0, 100.0),
    ("primaries.lift.*", -4.0, 4.0),
    ("primaries.offset.*", -4.0, 4.0),
    ("primaries.gamma.*", 0.0, 8.0),
    ("primaries.gain.*", 0.0, 16.0),
    ("primaries.contrast", 0.0, 2.0),
    ("primaries.pivot", 0.0, 1.0),
    ("primaries.saturation", 0.0, 2.0),
    ("primaries.hue", -360.0, 360.0),
    ("primaries.lum_mix", 0.0, 1.0),
    ("primaries.tone_reach", 0.0, 0.1),
    ("primaries.*", -1.0, 1.0),
    ("log_wheels.low_range", 0.0, 1.0),
    ("log_wheels.high_range", 0.0, 1.0),
    ("log_wheels.*", -4.0, 4.0),
    ("hdr.black_offset", -1.0, 1.0),
    ("hdr.contrast", 0.0, 2.0),
    ("hdr.pivot", -8.0, 8.0),
    ("hdr.*.exposure", -10.0, 10.0),
    ("hdr.*.x", -1.0, 1.0),
    ("hdr.*.y", -1.0, 1.0),
    ("hdr.*.saturation", 0.0, 2.0),
    ("hdr.*.range", -8.0, 8.0),
    ("hdr.*.falloff", 0.0, 1.0),
    ("mixer.*", -4.0, 4.0),
    ("curves.intensity", 0.0, 1.0),
    ("curves.mirror", -1.0, 1.0),
    ("curves.soft_clip.low_soft", 0.0, 1.0),
    ("curves.soft_clip.high_soft", 0.0, 1.0),
    ("curves.*", -4.0, 4.0),
    ("hue_curves.*", -10.0, 10.0),
    ("warper.hue_steps", 3.0, 64.0),
    ("warper.sat_steps", 1.0, 32.0),
    ("warper.chroma_luma.axis", -360.0, 360.0),
    ("warper.points.hue", 0.0, 63.0),
    ("warper.points.sat", 0.0, 32.0),
    ("warper.points.lum", -6.0, 6.0),
    ("warper.pins.range", 0.0, 2.0),
    ("warper.pins.exposure", -6.0, 6.0),
    ("warper.pins.low", 0.0, 1.0),
    ("warper.pins.high", 0.0, 1.0),
    ("warper.pins.pivot", 0.0, 2.0),
    ("warper.chroma_luma.points.chroma", 0.0, 8.0),
    ("warper.chroma_luma.points.luma", 0.0, 6.0),
    ("warper.*", -2.0, 2.0),
    ("slice.*.center", -180.0, 180.0),
    ("slice.*.hue", -180.0, 180.0),
    ("slice.*.saturation", 0.0, 2.0),
    ("slice.saturation", 0.0, 2.0),
    ("slice.hue", -180.0, 180.0),
    ("slice.*", -1.0, 1.0),
    ("qualifier.hue_center", -1.0, 2.0),
    ("qualifier.finesse.shrink_grow", -0.25, 0.25),
    ("qualifier.finesse.open_close", -0.25, 0.25),
    ("qualifier.finesse.shadow", 0.0, 2.0),
    ("qualifier.finesse.midtone", 0.0, 2.0),
    ("qualifier.finesse.highlight", 0.0, 2.0),
    ("qualifier.finesse.blur", 0.0, 0.25),
    ("qualifier.finesse.in_out", -1.0, 1.0),
    ("qualifier.finesse.*", 0.0, 1.0),
    ("qualifier.hue_width", 0.0, 1.0),
    ("qualifier.hue_soft", 0.0, 1.0),
    ("qualifier.hue_symmetry", 0.0, 1.0),
    ("qualifier.tolerance", 0.0, 4.0),
    ("qualifier.softness", 0.0, 4.0),
    ("qualifier.luma_tolerance", 0.0, 4.0),
    ("qualifier.luma_softness", 0.0, 4.0),
    ("qualifier.luma_round", 0.0, 1.0),
    ("qualifier.*", -4.0, 4.0),
    ("windows.opacity", 0.0, 1.0),
    ("windows.size", 0.0, 16.0),
    ("windows.center", -16.0, 16.0),
    ("windows.shape.softness", 0.0, 16.0),
    ("windows.shape.inside", 0.0, 16.0),
    ("windows.shape.points", -100.0, 100.0),
    ("windows.poses.opacity", 0.0, 1.0),
    ("windows.poses.size", 0.0, 16.0),
    ("windows.poses.center", -16.0, 16.0),
    ("windows.poses.shape.softness", 0.0, 16.0),
    ("windows.poses.shape.inside", 0.0, 16.0),
    ("windows.poses.shape.points", -100.0, 100.0),
    ("windows.track.scale", 0.0, 1000.0),
    ("windows.track.stretch", -1.0, 1.0),
    ("windows.track.tilt", -100.0, 100.0),
    ("object.shrink_grow", -0.25, 0.25),
    ("object.blur", 0.0, 0.25),
    ("object.post_filter", 0.0, 1.0),
    ("depth.shrink_grow", -0.25, 0.25),
    ("depth.blur", 0.0, 0.25),
    ("depth.*", 0.0, 1.0),
    ("relight.position", -10.0, 10.0),
    ("relight.height", -10.0, 10.0),
    ("relight.color", 0.0, 16.0),
    ("relight.strength", 0.0, 100.0),
    ("relight.ambient", 0.0, 16.0),
    ("relight.reach", 0.01, 100.0),
    ("relight.shine", 0.0, 16.0),
    ("relight.relief", 0.0, 10.0),
    ("relight.smoothness", 0.0, 0.25),
    ("key.gain", 0.0, 16.0),
    ("key.offset", -1.0, 1.0),
    ("blur.sharpen", 0.0, 4.0),
    ("blur.sharpen_edges", 0.0, 1.0),
    ("blur.sharpen_mix", 0.0, 1.0),
    ("blur.sharpen_radius", 0.0001, 0.05),
    ("blur.coring", 0.0, 1.0),
    ("blur.blur", 0.0, 0.25),
    ("glow.threshold", -10.0, 10.0),
    ("glow.radius", 0.0, 0.25),
    ("glow.*", 0.0, 16.0),
    ("rays.threshold", -10.0, 10.0),
    ("rays.position", -4.0, 5.0),
    ("rays.angle", -360.0, 360.0),
    ("rays.length", 0.0, 3.0),
    ("rays.fade", 0.0, 1.0),
    ("rays.soften", 0.0, 0.25),
    ("rays.shimmer", 0.0, 1.0),
    ("rays.shimmer_size", 0.0005, 0.5),
    ("rays.haze", 0.0, 1.0),
    ("rays.haze_size", 0.01, 4.0),
    ("rays.*", 0.0, 16.0),
    ("starburst.amount", 0.0, 1000.0),
    ("starburst.threshold", -10.0, 10.0),
    ("starburst.length", 0.02, 1.0),
    ("starburst.width", 0.001, 0.2),
    ("starburst.faint", 0.0, 1.0),
    ("starburst.blades", 3.0, 18.0),
    ("starburst.curvature", -1.0, 1.0),
    ("starburst.rotation", -360.0, 360.0),
    ("starburst.oval", 0.2, 5.0),
    ("starburst.rainbow", 0.0, 1.0),
    ("starburst.*", 0.0, 16.0),
    ("reflections.amount", 0.0, 100.0),
    ("reflections.threshold", -10.0, 10.0),
    ("reflections.center", -1.0, 2.0),
    ("reflections.defocus", 0.0, 10.0),
    ("reflections.anamorphic", 0.2, 5.0),
    ("reflections.blades", 0.0, 9.0),
    ("reflections.rotation", -360.0, 360.0),
    ("reflections.elements.position", -5.0, 5.0),
    ("reflections.elements.brightness", 0.0, 100.0),
    ("reflections.elements.blur", 0.0, 0.5),
    ("reflections.elements.stretch", 0.0, 3.0),
    ("reflections.elements.fade", 0.0, 1.0),
    ("reflections.elements.rainbow", -1.0, 1.0),
    ("reflections.*", 0.0, 16.0),
    ("flare.position", -4.0, 5.0),
    ("flare.center", -1.0, 2.0),
    ("flare.size", 0.05, 10.0),
    ("flare.stretch", 0.2, 5.0),
    ("flare.uneven", 0.0, 1.0),
    ("flare.blades", 3.0, 18.0),
    ("flare.rotation", -360.0, 360.0),
    ("flare.ghosts.position", -4.0, 6.0),
    ("flare.ghosts.size", 0.001, 2.0),
    ("flare.ghosts.softness", 0.0, 1.0),
    ("flare.ghosts.rainbow", -1.0, 1.0),
    ("flare.ghosts.cut", -1.0, 1.0),
    ("flare.ghosts.*", 0.0, 100.0),
    ("flare.*", 0.0, 100.0),
    ("skin.amount", 0.0, 1.0),
    ("skin.size", 0.0, 0.05),
    ("skin.texture", 0.0, 1.0),
    ("dehaze.amount", -1.0, 1.0),
    ("dehaze.color", 0.0, 16.0),
    ("camera_blur.length", 0.0, 2.0),
    ("camera_blur.angle", -360.0, 360.0),
    ("camera_blur.zoom", -0.9, 4.0),
    ("camera_blur.roll", -360.0, 360.0),
    ("camera_blur.center", -4.0, 5.0),
    ("damage.dirt", 0.0, 1.0),
    ("damage.size", 0.0, 0.02),
    ("damage.scratches", 0.0, 1.0),
    ("damage.bright", 0.0, 1.0),
    ("compression.quality", 1.0, 100.0),
    ("compression.size", 0.0, 0.5),
    ("compression.width", 0.1, 10.0),
    ("tv.color_shift", -0.2, 0.2),
    ("tv.noise_size", 0.0005, 0.1),
    ("tv.ghost_offset", -0.5, 0.5),
    ("tv.roll", -1e4, 1e4),
    ("tv.roll_speed", -100.0, 100.0),
    ("tv.line_count", 1.0, 4000.0),
    ("tv.*", 0.0, 1.0),
    ("stylize.angle", -360.0, 360.0),
    ("stylize.size", 0.0005, 0.05),
    ("stylize.steps", 0.0, 64.0),
    ("stylize.*", 0.0, 1.0),
    ("trails.frames", 1.0, 10.0),
    ("trails.start", 0.0, 1e7),
    ("trails.pan", 0.0, 0.5),
    ("trails.pan_angle", -360.0, 360.0),
    ("trails.zoom", 0.5, 2.0),
    ("trails.turn", -180.0, 180.0),
    ("trails.*", 0.0, 1.0),
    ("prism.distance", -0.2, 0.2),
    ("prism.smear", 0.0, 1.0),
    ("prism.blur", 0.0, 0.1),
    ("prism.center", -4.0, 5.0),
    ("original_detail.amount", 0.0, 4.0),
    ("original_detail.size", 0.0, 0.02),
    ("original_detail.*", 0.0, 1.0),
    ("halos.size", 0.0, 0.02),
    ("halos.*", 0.0, 1.0),
    ("gate.ratio", 0.0, 10.0),
    ("gate.scale", 0.05, 1.0),
    ("gate.soft", 0.0, 0.5),
    ("gate.color", 0.0, 16.0),
    ("gate.blur", 0.0, 0.25),
    ("gate.shadow_angle", -360.0, 360.0),
    ("gate.shadow_distance", 0.0, 0.5),
    ("gate.shadow_blur", 0.0, 0.5),
    ("gate.*", 0.0, 1.0),
    ("sky.delay", -1e7, 1e7),
    ("sky.pan", -10.0, 10.0),
    ("sky.tilt", -10.0, 10.0),
    ("sky.zoom", 0.05, 20.0),
    ("sky.rotation", -360.0, 360.0),
    ("sky.color", 0.0, 100.0),
    ("sky.horizon_color", 0.0, 100.0),
    ("sky.cloud_color", 0.0, 100.0),
    ("sky.sun_color", 0.0, 100.0),
    ("sky.horizon", -4.0, 5.0),
    ("sky.haze", 0.01, 4.0),
    ("sky.cloud_size", 0.02, 20.0),
    ("sky.stretch", 0.1, 10.0),
    ("sky.drift", -1.0, 1.0),
    ("sky.time", -1e5, 1e5),
    ("sky.change", -1.0, 1.0),
    ("sky.sun", 0.0, 1000.0),
    ("sky.sun_center", -4.0, 5.0),
    ("sky.sun_size", 0.001, 1.0),
    ("sky.gaps", 0.0, 0.2),
    ("sky.*", 0.0, 1.0),
    ("distort.amount", -4.0, 4.0),
    ("distort.center", -1.0, 2.0),
    ("distort.size", 0.01, 4.0),
    ("distort.angle", -360.0, 360.0),
    ("distort.length", 0.005, 2.0),
    ("distort.phase", -1000.0, 1000.0),
    ("distort.speed", -100.0, 100.0),
    ("distort.parts", 2.0, 64.0),
    ("distort.shine", 0.0, 1.0),
    ("distort.pins.*", -1.0, 2.0),
    ("camera_shake.pan", 0.0, 0.5),
    ("camera_shake.tilt", 0.0, 0.5),
    ("camera_shake.roll", 0.0, 45.0),
    ("camera_shake.zoom", 0.0, 0.5),
    ("camera_shake.period", 2.0, 2000.0),
    ("camera_shake.jolts", 0.0, 1.0),
    ("camera_shake.shutter", 0.0, 1.0),
    ("mosaic.size", 0.0, 0.5),
    ("lens_blur.radius", 0.0, 0.1),
    ("lens_blur.highlights", 0.0, 1.0),
    ("lens_blur.blades", 0.0, 9.0),
    ("lens_blur.curvature", -1.0, 1.0),
    ("lens_blur.rotation", -360.0, 360.0),
    ("lens_blur.oval", 0.4, 2.5),
    ("lens_blur.rim", -1.0, 1.0),
    ("lens_blur.mirror", 0.0, 0.9),
    ("lens_blur.focus", 0.0, 1.0),
    ("lens_blur.sharp", 0.0, 1.0),
    ("lens_blur.tilt_center", -4.0, 5.0),
    ("lens_blur.tilt_angle", -360.0, 360.0),
    ("lens_blur.tilt_sharp", 0.0, 2.0),
    ("lens_blur.tilt_fade", 0.0, 4.0),
    ("mist.amount", 0.0, 1.0),
    ("mist.radius", 0.0, 0.25),
    ("film.richness", -1.0, 1.0),
    ("film.skin", -1.0, 1.0),
    ("film.vignette", -4.0, 4.0),
    ("film.*", 0.0, 1.0),
    ("grain.size", 0.0001, 0.05),
    ("grain.amount", 0.0, 2.0),
    ("grain.saturation", 0.0, 1.0),
    ("lut.intensity", 0.0, 1.0),
    ("transform.peak_nits", 100.0, 10_000.0),
];

/// For numbers without a limit of their own, such as frame numbers.
const ANY: (f64, f64) = (-4294967295.0, 4294967295.0);

fn matches(pattern: &[&str], path: &[&str]) -> bool {
    match (pattern, path) {
        ([], []) => true,
        (["*", rest @ ..], [_, tail @ ..]) => {
            matches(rest, tail) || (!tail.is_empty() && matches(pattern, tail))
        }
        ([a, rest @ ..], [b, tail @ ..]) => a == b && matches(rest, tail),
        _ => false,
    }
}

/// Lowest and highest value of the parameter at `path`, where it has any.
pub fn limits(path: &str) -> Option<(f64, f64)> {
    let path: Vec<_> = path
        .split('.')
        .filter(|p| p.parse::<usize>().is_err())
        .collect();
    LIMITS
        .iter()
        .find(|(p, ..)| matches(&p.split('.').collect::<Vec<_>>(), &path))
        .map(|(_, low, high)| (*low, *high))
}

/// The limits of one tool, by path within it.
pub fn tool_limits(tool: &str) -> impl Iterator<Item = (&'static str, [f64; 2])> {
    LIMITS.iter().filter_map(move |(path, low, high)| {
        let (t, rest) = path.split_once('.')?;
        (t == tool).then_some((rest, [*low, *high]))
    })
}

/// Refuse a value outside the limits of the parameter at `path`.
pub fn check(path: &str, value: f64) -> Result<(), ParamError> {
    let (low, high) = limits(path).unwrap_or(ANY);
    // 32-bit numbers lie next to their limit when they are written out.
    let slack = 1e-6 * low.abs().max(high.abs());
    if (low - slack..=high + slack).contains(&value) {
        Ok(())
    } else {
        Err(ParamError::OutOfRange {
            path: path.to_owned(),
            value,
            low,
            high,
        })
    }
}

/// [`check`] every number in a partial object of parameters.
pub(super) fn check_all(patch: &Value) -> Result<(), ParamError> {
    fn walk(v: &Value, path: &mut String) -> Result<(), ParamError> {
        let mut each = |name: &str, v: &Value| {
            let len = path.len();
            if len > 0 {
                path.push('.');
            }
            path.push_str(name);
            walk(v, path)?;
            path.truncate(len);
            Ok(())
        };
        match v {
            Value::Object(o) => o.iter().try_for_each(|(k, v)| each(k, v)),
            Value::Array(a) => a
                .iter()
                .enumerate()
                .try_for_each(|(i, v)| each(&i.to_string(), v)),
            Value::Number(n) => check(path, n.as_f64().unwrap_or(f64::NAN)),
            _ => Ok(()),
        }
    }
    walk(patch, &mut String::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grade::{Corrector, Window, animate::merge_params};
    use serde_json::json;

    #[test]
    fn defaults_are_within_the_limits() {
        let c = Corrector {
            windows: vec![Window::default()],
            lut: Some(Default::default()),
            transform: Some(Default::default()),
            ..Default::default()
        };
        check_all(&serde_json::to_value(c).unwrap()).unwrap();
    }

    #[test]
    fn every_limit_belongs_to_a_parameter() {
        fn paths(v: &Value, at: &str, out: &mut Vec<String>) {
            out.push(at.to_owned());
            if let Value::Object(o) = v {
                for (k, v) in o {
                    paths(v, &format!("{at}.{k}"), out);
                }
            }
        }
        let mut c = Corrector::default();
        merge_params(
            &mut c,
            &json!({"curves": {"soft_clip": {"low": 0.0, "high": 1.0, "low_soft": 0.0, "high_soft": 0.0}}}),
        )
        .unwrap();
        let mut known = Vec::new();
        paths(&serde_json::to_value(c).unwrap(), "", &mut known);
        // Within lists, only the list itself is known here.
        for (p, ..) in LIMITS {
            let list = [
                "windows",
                "flare.ghosts",
                "reflections.elements",
                "lut",
                "transform",
                "warper.points",
                "warper.pins",
                "warper.chroma_luma",
                "distort.pins",
            ];
            if list.iter().any(|l| p.starts_with(l)) {
                continue;
            }
            let found = known.iter().any(|k| {
                let k = k.trim_start_matches('.');
                matches(
                    &p.split('.').collect::<Vec<_>>(),
                    &k.split('.').collect::<Vec<_>>(),
                )
            });
            assert!(found, "{p}");
        }
    }

    #[test]
    fn values_out_of_range_are_refused_and_change_nothing() {
        for patch in [
            json!({"hdr": {"contrast": -5}}),
            json!({"hdr": {"shadow": {"falloff": 2.0}}}),
            json!({"primaries": {"gain": {"r": 1e39}}}),
            json!({"windows": [{"center": [0.5, 1e9]}]}),
            json!({"curves": {"master": [[0, 0], [0.5, 99], [1, 1]]}}),
        ] {
            let mut c = Corrector::default();
            let e = merge_params(&mut c, &patch).unwrap_err();
            assert!(matches!(e, ParamError::OutOfRange { .. }), "{patch}: {e}");
            assert!(c.is_neutral());
        }
        let mut c = Corrector::default();
        merge_params(
            &mut c,
            &json!({"hdr": {"contrast": 1.1, "shadow": {"exposure": -6}}}),
        )
        .unwrap();
        assert_eq!(c.hdr.shadow.exposure, -6.0);
    }
}
