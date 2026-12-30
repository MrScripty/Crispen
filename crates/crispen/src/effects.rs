//! Runs the parts of a plan that need a whole picture at once: OpenFX plug-ins
//! and AI noise reduction.

use crispen_core::Image;
use crispen_core::engine::plan::{EffectCall, EffectError, EffectHost, EffectInput, EffectKind};

/// Denoised pictures are kept up to this many bytes, so that other changes to a
/// grade stay quick.
#[cfg(feature = "gpu")]
const KEPT_BYTES: usize = 1 << 30;

/// Opened when a grade first needs it.
#[cfg(feature = "gpu")]
#[derive(Default)]
pub(crate) struct Denoise {
    network: Option<std::sync::Arc<crispen_gpu::Denoiser>>,
    /// Noisy picture, level and result. Most recently used last.
    done: Vec<(Image, f32, Image)>,
}

#[cfg(feature = "gpu")]
impl Denoise {
    /// The same network, without the pictures.
    pub fn sibling(&self) -> Self {
        Self {
            network: self.network.clone(),
            done: Vec::new(),
        }
    }

    fn run(
        &mut self,
        ctx: &crispen_gpu::Context,
        image: Image,
        level: f32,
    ) -> Result<Image, crispen_gpu::DenoiseError> {
        let same = |(i, l, _): &(Image, f32, Image)| *l == level && *i == image;
        if let Some(i) = self.done.iter().position(same) {
            let hit = self.done.remove(i);
            let result = hit.2.clone();
            self.done.push(hit);
            return Ok(result);
        }
        let network = match &self.network {
            Some(n) => n.clone(),
            None => {
                let n = crispen_gpu::Denoiser::open(ctx, &crate::model_folder())?;
                self.network.insert(n.into()).clone()
            }
        };
        let result = network.run(&image, level)?;
        self.done.push((image, level, result.clone()));
        let size = |i: &Image| size_of_val(i.pixels.as_slice());
        while self.done.len() > 1
            && self.done.iter().map(|d| 2 * size(&d.0)).sum::<usize>() > KEPT_BYTES
        {
            self.done.remove(0);
        }
        Ok(result)
    }
}

/// Runs a plan's effects on frames of one clip.
pub(crate) struct Host<'a> {
    #[cfg(feature = "ofx")]
    pub plugins: &'a mut crispen_ofx::Effects,
    /// `None` without a GPU.
    #[cfg(feature = "gpu")]
    pub denoise: Option<(&'a mut Denoise, crispen_gpu::Context)>,
    #[cfg_attr(not(feature = "ofx"), expect(dead_code))]
    pub frames: u32,
    #[cfg_attr(not(feature = "ofx"), expect(dead_code))]
    pub fps: f64,
    pub unused: std::marker::PhantomData<&'a ()>,
}

impl EffectHost for Host<'_> {
    #[cfg_attr(not(any(feature = "ofx", feature = "gpu")), expect(unused_variables))]
    fn run(&mut self, call: &EffectCall, input: EffectInput) -> Result<Image, EffectError> {
        let failed = |message: String| EffectError {
            plugin: call.kind.name().to_owned(),
            message,
        };
        match &call.kind {
            #[cfg(feature = "ofx")]
            EffectKind::Plugin(effect) => {
                let mut image = input.picture;
                let job = crispen_ofx::Job {
                    size: [image.width, image.height],
                    scale: call.scale,
                    frame: call.frame,
                    frames: self.frames,
                    fps: self.fps,
                };
                let others = input.others.iter();
                let others: Vec<_> = others.map(|(f, i)| (*f, &i.pixels[..])).collect();
                let more = crispen_ofx::More {
                    key: input.key.as_ref().map(|k| &k.pixels[..]),
                    others: &others,
                };
                let (id, params) = (&effect.plugin, &effect.params);
                self.plugins
                    .run(id, params, &job, &more, &mut image.pixels)
                    .map_err(|e| failed(e.to_string()))?;
                Ok(image)
            }
            #[cfg(not(feature = "ofx"))]
            EffectKind::Plugin(_) => Err(failed("Crispen was built without OpenFX".into())),
            #[cfg(feature = "gpu")]
            EffectKind::Denoise(level) if self.denoise.is_some() => {
                let (denoise, ctx) = self.denoise.as_mut().expect("just checked");
                let result = denoise.run(ctx, input.picture, *level);
                result.map_err(|e| failed(e.to_string()))
            }
            EffectKind::Denoise(_) => Err(failed("it needs a GPU".into())),
        }
    }
}
