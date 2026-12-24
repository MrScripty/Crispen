//! Running effects on pictures.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_int;
use std::sync::{Arc, MutexGuard};

use rayon::prelude::*;
use serde_json::Value as Json;

use crate::OfxError;
use crate::props::Props;
use crate::registry::{Plugin, Registry, from_json};
use crate::suites::{Effect, ParamValue, Picture};

/// One picture to process.
#[derive(Debug, Clone, Copy)]
pub struct Job {
    pub size: [u32; 2],
    /// Size of the picture relative to its full resolution. Effects measure
    /// distances at full resolution, so previews match the final render.
    pub scale: f64,
    pub frame: u32,
    /// Length of the clip.
    pub frames: u32,
    pub fps: f64,
}

struct Instance {
    plugin: Arc<Plugin>,
    effect: Box<Effect>,
    params: BTreeMap<String, Json>,
    canonical: [f64; 2],
}

/// Running instances. Keep one per stream of work.
#[derive(Default)]
pub struct Effects {
    registry: Option<Arc<Registry>>,
    instances: HashMap<String, Vec<Instance>>,
}

/// Different settings of one plug-in that are kept ready.
const KEPT: usize = 4;

fn busy(p: &Plugin) -> MutexGuard<'_, ()> {
    p.busy.lock().unwrap_or_else(|e| e.into_inner())
}

impl Effects {
    /// Use other plug-ins than [`Registry::system`].
    pub fn new(registry: Arc<Registry>) -> Self {
        Self {
            registry: Some(registry),
            instances: HashMap::new(),
        }
    }

    pub fn registry(&self) -> &Arc<Registry> {
        self.registry.as_ref().unwrap_or_else(|| Registry::system())
    }

    /// Apply an effect to RGBA pixels, top row first. Alpha is left at 1.
    pub fn run(
        &mut self,
        id: &str,
        params: &BTreeMap<String, Json>,
        job: &Job,
        pixels: &mut [[f32; 4]],
    ) -> Result<(), OfxError> {
        let [w, h] = job.size.map(|v| v as usize);
        assert_eq!(pixels.len(), w * h, "the picture has the wrong size");
        let plugin = self.registry().plugin(id)?;
        let list = self.instances.entry(id.to_owned()).or_default();
        let canonical = job.size.map(|v| v as f64 / job.scale);
        let ready = list
            .iter()
            .position(|i| i.params == *params && i.canonical == canonical);
        let instance = match ready {
            Some(i) => list.remove(i),
            None if list.len() >= KEPT => {
                let mut i = list.remove(0);
                i.change(params, canonical, job)?;
                i
            }
            None => Instance::new(plugin, params, canonical, job)?,
        };
        let done = instance.render(job, pixels);
        // A failed instance may be in any state; make a new one next time.
        done.map(|()| list.push(instance))
    }
}

impl Registry {
    /// Check settings without running anything.
    pub fn check(&self, id: &str, params: &BTreeMap<String, Json>) -> Result<(), OfxError> {
        let plugin = self.plugin(id)?;
        values(&plugin.descriptor, params, [1.0; 2]).map(drop)
    }
}

/// Every parameter's value: the given ones, and defaults for the rest.
fn values(
    e: &Effect,
    params: &BTreeMap<String, Json>,
    size: [f64; 2],
) -> Result<Vec<ParamValue>, OfxError> {
    let names = e.params.each(|p| p.name.clone());
    if let Some(n) = params.keys().find(|n| !names.contains(n)) {
        return Err(OfxError::UnknownParam(n.clone()));
    }
    let value = |p: &crate::suites::Param| match params.get(&p.name) {
        Some(v) => from_json(p, v),
        None => Ok(p.default_value(size)),
    };
    e.params.each(value).into_iter().collect()
}

impl Instance {
    fn new(
        plugin: Arc<Plugin>,
        params: &BTreeMap<String, Json>,
        canonical: [f64; 2],
        job: &Job,
    ) -> Result<Self, OfxError> {
        let effect = plugin.descriptor.instance(plugin.context);
        let i = Self {
            plugin,
            effect,
            params: params.clone(),
            canonical,
        };
        i.describe_project(job);
        let new = values(&i.effect, params, canonical)?;
        let mut new = new.into_iter();
        i.effect.params.each(|p| {
            *p.value.lock().unwrap_or_else(|e| e.into_inner()) = new.next().expect("one each");
        });
        let _busy = busy(&i.plugin);
        i.plugin
            .action("OfxActionCreateInstance", Some(&i.effect), None, None)?;
        i.preferences()?;
        drop(_busy);
        Ok(i)
    }

    fn describe_project(&self, job: &Job) {
        let p = &self.effect.props;
        p.put("OfxImageEffectPropProjectSize", self.canonical);
        p.put("OfxImageEffectPropProjectExtent", self.canonical);
        p.put("OfxImageEffectPropProjectOffset", [0.0, 0.0]);
        p.put("OfxImageEffectPropFrameRate", [job.fps]);
        p.put(
            "OfxImageEffectInstancePropEffectDuration",
            [job.frames as f64],
        );
        for c in self.clips().iter() {
            let range = [0.0, job.frames.max(1) as f64 - 1.0];
            c.props.put("OfxImageEffectPropFrameRange", range);
            c.props.put("OfxImageEffectPropUnmappedFrameRange", range);
            c.props.put("OfxImageEffectPropFrameRate", [job.fps]);
            c.props
                .put("OfxImageEffectPropUnmappedFrameRate", [job.fps]);
        }
    }

    #[allow(clippy::vec_box)]
    fn clips(&self) -> MutexGuard<'_, Vec<Box<crate::suites::Clip>>> {
        self.effect.clips.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Give a running instance other settings.
    fn change(
        &mut self,
        params: &BTreeMap<String, Json>,
        canonical: [f64; 2],
        job: &Job,
    ) -> Result<(), OfxError> {
        let new = values(&self.effect, params, canonical)?;
        (self.params, self.canonical) = (params.clone(), canonical);
        self.describe_project(job);
        let mut new = new.into_iter();
        let changed = self.effect.params.each(|p| {
            let mut v = p.value.lock().unwrap_or_else(|e| e.into_inner());
            let n = new.next().expect("one each");
            let differs = *v != n;
            *v = n;
            differs.then(|| p.name.clone())
        });
        let _busy = busy(&self.plugin);
        let reason = || Props::default().with("OfxPropChangeReason", ["OfxChangeUserEdited"]);
        let act = |name, args: &Props| {
            self.plugin
                .action(name, Some(&self.effect), Some(args), None)
        };
        act("OfxActionBeginInstanceChanged", &reason())?;
        for name in changed.into_iter().flatten() {
            let args = reason()
                .with("OfxPropType", ["OfxTypeParameter"])
                .with("OfxPropName", [name.as_str()])
                .with("OfxPropTime", [job.frame as f64])
                .with("OfxImageEffectPropRenderScale", [job.scale; 2]);
            act("OfxActionInstanceChanged", &args)?;
        }
        act("OfxActionEndInstanceChanged", &reason())?;
        self.preferences()
    }

    /// Make sure the plug-in settles on the only format there is.
    fn preferences(&self) -> Result<(), OfxError> {
        let out = Props::default()
            .with("OfxImageEffectPropFrameRate", [24.0])
            .with("OfxImageEffectPropPreMultiplication", ["OfxImageOpaque"])
            .with("OfxImageClipPropFieldOrder", ["OfxFieldNone"])
            .with("OfxImageClipPropContinuousSamples", [0])
            .with("OfxImageEffectFrameVarying", [0]);
        let names: Vec<String> = self.clips().iter().map(|c| c.name.clone()).collect();
        for n in &names {
            let main = matches!(n.as_str(), "Source" | "Output");
            let kind = if main {
                "OfxImageComponentRGBA"
            } else {
                "OfxImageComponentNone"
            };
            out.put(&format!("OfxImageClipPropComponents_{n}"), [kind]);
            out.put(&format!("OfxImageClipPropDepth_{n}"), ["OfxBitDepthFloat"]);
            out.put(&format!("OfxImageClipPropPAR_{n}"), [1.0]);
        }
        self.plugin.action(
            "OfxImageEffectActionGetClipPreferences",
            Some(&self.effect),
            None,
            Some(&out),
        )?;
        for n in ["Source", "Output"] {
            let kind = out.text(&format!("OfxImageClipPropComponents_{n}"));
            if kind.as_deref() != Some("OfxImageComponentRGBA") {
                return Err(OfxError::Unusable(
                    "with these settings it does not produce RGBA".into(),
                ));
            }
        }
        Ok(())
    }

    fn render(&self, job: &Job, pixels: &mut [[f32; 4]]) -> Result<(), OfxError> {
        let [w, h] = job.size.map(|v| v as usize);
        // Plug-ins count rows from the bottom.
        let source: Vec<[f32; 4]> = (0..w * h)
            .into_par_iter()
            .with_min_len(1 << 14)
            .map(|i| pixels[(h - 1 - i / w) * w + i % w])
            .map(|[r, g, b, _]| [r, g, b, 1.0])
            .collect();
        let mut output = vec![[0.0f32; 4]; w * h];
        let time = job.frame as f64;
        let (from, to) = (source.as_ptr() as usize, output.as_mut_ptr() as usize);
        let show = |on: bool| {
            for c in self.clips().iter() {
                let data = match c.name.as_str() {
                    "Source" => from,
                    "Output" => to,
                    _ => continue,
                };
                *c.picture.lock().unwrap_or_else(|e| e.into_inner()) = on.then_some(Picture {
                    data,
                    size: job.size,
                    scale: job.scale,
                    time,
                });
            }
        };
        let _busy = busy(&self.plugin);
        show(true);
        let result = self.render_frame(job, time);
        show(false);
        let identity = result?;
        let result = if identity { &source } else { &output };
        let rows = pixels.par_chunks_exact_mut(w);
        rows.zip(result.par_chunks_exact(w).rev())
            .for_each(|(to, from)| {
                for (t, f) in to.iter_mut().zip(from) {
                    // A stray infinity would spread through every later blur.
                    let ok = |v: f32| if v.is_finite() { v } else { 0.0 };
                    *t = [ok(f[0]), ok(f[1]), ok(f[2]), 1.0];
                }
            });
        Ok(())
    }

    /// Whether the effect does nothing at this time.
    fn render_frame(&self, job: &Job, time: f64) -> Result<bool, OfxError> {
        let act = |name, args: &Props, out: Option<&Props>| {
            self.plugin
                .action(name, Some(&self.effect), Some(args), out)
        };
        let [w, h] = job.size.map(|v| v as c_int);
        let frame = || {
            Props::default()
                .with("OfxPropTime", [time])
                .with("OfxImageEffectPropFieldToRender", ["OfxFieldNone"])
                .with("OfxImageEffectPropRenderWindow", [0, 0, w, h])
                .with("OfxImageEffectPropRenderScale", [job.scale; 2])
        };
        let same = Props::default()
            .with("OfxPropName", [""])
            .with("OfxPropTime", [time]);
        if act("OfxImageEffectActionIsIdentity", &frame(), Some(&same))?
            && same.text("OfxPropName").as_deref() == Some("Source")
        {
            return Ok(true);
        }
        let sequence = || {
            Props::default()
                .with("OfxImageEffectPropFrameRange", [time, time])
                .with("OfxImageEffectPropFrameStep", [1.0])
                .with("OfxPropIsInteractive", [0])
                .with("OfxImageEffectPropRenderScale", [job.scale; 2])
                .with("OfxImageEffectPropSequentialRenderStatus", [0])
                .with("OfxImageEffectPropInteractiveRenderStatus", [0])
        };
        act("OfxImageEffectActionBeginSequenceRender", &sequence(), None)?;
        let args = frame()
            .with("OfxImageEffectPropSequentialRenderStatus", [0])
            .with("OfxImageEffectPropInteractiveRenderStatus", [0])
            .with("OfxImageEffectPropRenderQualityDraft", [0]);
        let drawn = act("OfxImageEffectActionRender", &args, None);
        act("OfxImageEffectActionEndSequenceRender", &sequence(), None)?;
        drawn?;
        Ok(false)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        let _busy = busy(&self.plugin);
        let _ = self
            .plugin
            .action("OfxActionDestroyInstance", Some(&self.effect), None, None);
    }
}
