use std::path::Path;

use crispen_core::Lut;
use crispen_core::color::transfer::decode_rgb;
use crispen_core::color::{ColorSpace, Gamut, Transfer};
use crispen_core::math::{apply, to_f32};
use crispen_ocio::OcioConfig;

use crate::{Error, Result, Session};

const SIZE: usize = 65;

fn open(config: Option<&Path>) -> Result<OcioConfig> {
    config
        .map_or_else(OcioConfig::from_env, OcioConfig::from_file)
        .map_err(|e| Error::Lut(format!("OpenColorIO: {e}")))
}

/// Displays of an OpenColorIO config with their views. Without a path, the
/// config named by the `OCIO` environment variable is used.
pub fn ocio_views(config: Option<&Path>) -> Result<Vec<(String, Vec<String>)>> {
    let c = open(config)?;
    Ok(c.displays()
        .into_iter()
        .map(|d| (d.clone(), c.views(&d)))
        .collect())
}

impl Session {
    /// Use a display and view of an OpenColorIO config as the output. The
    /// transform is baked over the timeline's log signal, so highlights far
    /// above 1.0 are covered. `encoding` states what the display expects.
    pub fn use_ocio_view(
        &mut self,
        config: Option<&Path>,
        display: &str,
        view: &str,
        encoding: ColorSpace,
    ) -> Result<String> {
        let fail = |e: crispen_ocio::OcioError| Error::Lut(format!("OpenColorIO: {e}"));
        let c = open(config)?;
        let source = c
            .role("aces_interchange")
            .map(|n| (n, Gamut::AcesAp0))
            .ok_or_else(|| {
                Error::Lut("the OpenColorIO config has no aces_interchange role".into())
            })?;
        let cpu = c
            .display_view_processor(&source.0, display, view)
            .and_then(|p| p.cpu_f32())
            .map_err(fail)?;
        let timeline = self.project().color.timeline;
        if !matches!(
            timeline.transfer,
            Transfer::DavinciIntermediate | Transfer::AcesCct
        ) {
            return Err(Error::Invalid(
                "OpenColorIO views need a log-encoded timeline space".into(),
            ));
        }
        let (tf, m) = (
            timeline.transfer.params(),
            to_f32(&timeline.gamut.convert_to(source.1)),
        );
        let mut lut = Lut::from_fn_3d(view, SIZE, |code| apply(&m, decode_rgb(&tf, code)));
        let mut px: Vec<[f32; 4]> = lut.data.iter().map(|v| [v[0], v[1], v[2], 1.0]).collect();
        cpu.apply_rgba(&mut px, (SIZE * SIZE) as u32, SIZE as u32);
        lut.data = px.iter().map(|v| [v[0], v[1], v[2]]).collect();
        let name = format!("OCIO {display} {view}");
        self.add_lut(&name, lut)?;
        self.edit(None, |p| {
            p.color.output_lut = Some(name.clone());
            p.color.output.space = encoding;
            Ok(())
        })?;
        Ok(name)
    }
}
