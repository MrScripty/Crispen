//! Running effects on pictures.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_int;
use std::sync::{Arc, MutexGuard};

use rayon::prelude::*;
use serde_json::Value as Json;

use crate::OfxError;
use crate::props::Props;
use crate::registry::{KeyUse, Plugin, Registry, from_json};
use crate::suites::{Effect, ParamValue, Picture};

/// One picture to process.
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// What an effect gets besides its picture, in the same size, top row first.
#[derive(Clone, Copy, Default)]
pub struct More<'a> {
    /// The key that is connected to its node, in alpha.
    pub key: Option<&'a [[f32; 4]]>,
    /// The picture at the frames from [`Effects::frames`].
    pub others: &'a [(u32, &'a [[f32; 4]])],
}

/// Other frames that an effect may use for one of its own.
const MOST_FRAMES: usize = 32;

/// How color and transparency of results belong together.
#[derive(Clone, Copy, PartialEq)]
enum Alpha {
    Opaque,
    Separate,
    /// The color was multiplied by it.
    Multiplied,
}

struct Instance {
    plugin: Arc<Plugin>,
    effect: Box<Effect>,
    /// The clip that a key is connected to.
    key: Option<String>,
    alpha: Alpha,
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

fn too_many() -> OfxError {
    let why = format!("it wants to see more than {MOST_FRAMES} other frames");
    OfxError::Unusable(why)
}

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

    /// Apply an effect to RGBA pixels, top row first. What it gives as alpha is how much of
    /// the picture belongs to its subject, or 1 everywhere.
    pub fn run(
        &mut self,
        id: &str,
        params: &BTreeMap<String, Json>,
        job: &Job,
        more: &More,
        pixels: &mut [[f32; 4]],
    ) -> Result<(), OfxError> {
        let [w, h] = job.size.map(|v| v as usize);
        let others = more.others.iter().map(|o| o.1);
        for p in others.chain(more.key).chain([&*pixels]) {
            assert_eq!(p.len(), w * h, "a picture has the wrong size");
        }
        if more.others.is_empty() {
            // It may want more than it can have.
            self.frames(id, params, job, more.key.is_some())?;
        }
        self.with(id, params, job, more.key.is_some(), |i| {
            i.render(job, more, pixels)
        })
    }

    /// The other frames of the clip that an effect wants to see for `job`. `keyed` is
    /// whether a key is connected to its node.
    pub fn frames(
        &mut self,
        id: &str,
        params: &BTreeMap<String, Json>,
        job: &Job,
        keyed: bool,
    ) -> Result<Vec<u32>, OfxError> {
        if job.frames < 2 || !self.registry().plugin(id)?.info.other_frames {
            return Ok(Vec::new());
        }
        self.with(id, params, job, keyed, |i| i.frames(job))
    }

    /// Do something with an instance that has these settings.
    fn with<T>(
        &mut self,
        id: &str,
        params: &BTreeMap<String, Json>,
        job: &Job,
        keyed: bool,
        act: impl FnOnce(&Instance) -> Result<T, OfxError>,
    ) -> Result<T, OfxError> {
        let plugin = self.registry().plugin(id)?;
        if !keyed && plugin.info.key == KeyUse::Required {
            let why = "it needs a key, so connect one to its node";
            return Err(OfxError::Unusable(why.into()));
        }
        let key = plugin.descriptor.key_clip().filter(|_| keyed);
        let list = self.instances.entry(id.to_owned()).or_default();
        let canonical = job.size.map(|v| v as f64 / job.scale);
        let ready = list
            .iter()
            .position(|i| i.params == *params && i.canonical == canonical && i.key == key);
        let oldest = (list.len() >= KEPT).then(|| list[0].key == key);
        let instance = match (ready, oldest) {
            (Some(i), _) => list.remove(i),
            (None, Some(true)) => {
                let mut i = list.remove(0);
                i.change(params, canonical, job)?;
                i
            }
            (None, oldest) => {
                if oldest.is_some() {
                    list.remove(0);
                }
                Instance::new(plugin, key, params, canonical, job)?
            }
        };
        let done = act(&instance);
        // A failed instance may be in any state; make a new one next time.
        done.inspect(|_| list.push(instance))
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
        key: Option<String>,
        params: &BTreeMap<String, Json>,
        canonical: [f64; 2],
        job: &Job,
    ) -> Result<Self, OfxError> {
        let effect = plugin.descriptor.instance(plugin.context, key.as_deref());
        let mut i = Self {
            plugin,
            effect,
            key,
            alpha: Alpha::Opaque,
            params: params.clone(),
            canonical,
        };
        i.describe_project(job);
        let new = values(&i.effect, params, canonical)?;
        let mut new = new.into_iter();
        i.effect.params.each(|p| {
            *p.value.lock().unwrap_or_else(|e| e.into_inner()) = new.next().expect("one each");
        });
        let plugin = i.plugin.clone();
        let _busy = busy(&plugin);
        plugin.action("OfxActionCreateInstance", Some(&i.effect), None, None)?;
        i.alpha = i.preferences()?;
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
        let plugin = self.plugin.clone();
        let _busy = busy(&plugin);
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
        self.alpha = self.preferences()?;
        Ok(())
    }

    /// Make sure the plug-in settles on the only format there is, and learn what its alpha
    /// means.
    fn preferences(&self) -> Result<Alpha, OfxError> {
        let out = Props::default()
            .with("OfxImageEffectPropFrameRate", [24.0])
            .with("OfxImageEffectPropPreMultiplication", ["OfxImageOpaque"])
            .with("OfxImageClipPropFieldOrder", ["OfxFieldNone"])
            .with("OfxImageClipPropContinuousSamples", [0])
            .with("OfxImageEffectFrameVarying", [0]);
        let clips = self.clips();
        let clips = clips.iter().map(|c| (c.name.clone(), c.components()));
        for (n, components) in &clips.collect::<Vec<_>>() {
            let main = matches!(n.as_str(), "Source" | "Output");
            let kind = match main || self.key.as_ref() == Some(n) {
                true => components,
                false => "OfxImageComponentNone",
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
        let alpha = out.text("OfxImageEffectPropPreMultiplication");
        Ok(match alpha.as_deref() {
            Some("OfxImageAlphaUnPremultiplied") => Alpha::Separate,
            Some("OfxImageAlphaPremultiplied") => Alpha::Multiplied,
            _ => Alpha::Opaque,
        })
    }

    /// Other frames of the clip that it needs for this one.
    fn frames(&self, job: &Job) -> Result<Vec<u32>, OfxError> {
        let time = job.frame as f64;
        let out = Props::default();
        let name = |clip: &str| format!("OfxImageClipPropFrameRange_{clip}");
        for c in self.clips().iter() {
            out.put(&name(&c.name), [time, time]);
        }
        let args = Props::default().with("OfxPropTime", [time]);
        let _busy = busy(&self.plugin);
        self.plugin.action(
            "OfxImageEffectActionGetFramesNeeded",
            Some(&self.effect),
            Some(&args),
            Some(&out),
        )?;
        let last = job.frames.max(1) as f64 - 1.0;
        let mut frames = BTreeSet::new();
        for range in out.doubles(&name("Source")).as_chunks::<2>().0 {
            let [from, to] = [range[0].floor(), range[1].ceil()].map(|t| t.clamp(0.0, last));
            if to - from > MOST_FRAMES as f64 {
                return Err(too_many());
            }
            frames.extend(from as u32..=to as u32);
        }
        frames.remove(&job.frame);
        match frames.len() {
            0..=MOST_FRAMES => Ok(frames.into_iter().collect()),
            _ => Err(too_many()),
        }
    }

    fn render(&self, job: &Job, more: &More, pixels: &mut [[f32; 4]]) -> Result<(), OfxError> {
        let [w, h] = job.size.map(|v| v as usize);
        // Plug-ins count rows from the bottom.
        let turned = |from: &[[f32; 4]]| -> Vec<[f32; 4]> {
            let pixels = (0..w * h).into_par_iter().with_min_len(1 << 14);
            let pixels = pixels.map(|i| from[(h - 1 - i / w) * w + i % w]);
            pixels.map(|[r, g, b, _]| [r, g, b, 1.0]).collect()
        };
        let source = turned(pixels);
        let others = more.others.iter().map(|(f, p)| (*f, turned(p)));
        let others: Vec<_> = others.collect();
        let key = more.key.map(|k| -> Vec<f32> {
            let pixels = (0..w * h).into_par_iter().with_min_len(1 << 14);
            let alpha = pixels.map(|i| k[(h - 1 - i / w) * w + i % w][3]);
            alpha.collect()
        });
        let mut key_rgba = Vec::new();
        let mut output = vec![[0.0f32; 4]; w * h];
        let time = job.frame as f64;
        let to = output.as_mut_ptr() as usize;
        let picture = |data, time, alpha| Picture {
            data,
            size: job.size,
            scale: job.scale,
            time,
            alpha,
        };
        for c in self.clips().iter() {
            let pictures = match (c.name.as_str(), &key) {
                ("Output", _) => vec![picture(to, time, false)],
                ("Source", _) => {
                    let own = [picture(source.as_ptr() as usize, time, false)];
                    let others = others.iter();
                    let others =
                        others.map(|(f, p)| picture(p.as_ptr() as usize, *f as f64, false));
                    own.into_iter().chain(others).collect()
                }
                (n, Some(k)) if self.key.as_deref() == Some(n) => {
                    let alpha = c.components() == "OfxImageComponentAlpha";
                    if !alpha {
                        key_rgba = k.iter().map(|v| [*v; 4]).collect();
                    }
                    let data = match alpha {
                        true => k.as_ptr() as usize,
                        false => key_rgba.as_ptr() as usize,
                    };
                    vec![picture(data, time, alpha)]
                }
                _ => continue,
            };
            *c.pictures.lock().unwrap_or_else(|e| e.into_inner()) = pictures;
        }
        let _busy = busy(&self.plugin);
        let result = self.render_frame(job, time);
        for c in self.clips().iter() {
            c.pictures.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        let identity = result?;
        let (result, alpha) = match identity {
            true => (&source, Alpha::Opaque),
            false => (&output, self.alpha),
        };
        let rows = pixels.par_chunks_exact_mut(w);
        rows.zip(result.par_chunks_exact(w).rev())
            .for_each(|(to, from)| {
                for (t, f) in to.iter_mut().zip(from) {
                    // A stray infinity would spread through every later blur.
                    let ok = |v: f32| if v.is_finite() { v } else { 0.0 };
                    let [r, g, b, a] = f.map(ok);
                    *t = match alpha {
                        Alpha::Opaque => [r, g, b, 1.0],
                        Alpha::Separate => [r, g, b, a.clamp(0.0, 1.0)],
                        Alpha::Multiplied => {
                            let whole = if a > 1e-6 { 1.0 / a } else { 0.0 };
                            [r * whole, g * whole, b * whole, a.clamp(0.0, 1.0)]
                        }
                    };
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
