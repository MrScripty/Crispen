//! Runs the parts of a plan that need a whole picture at once: OpenFX plug-ins
//! and AI noise reduction. Results are kept, and can be worked out in the background.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use crispen_core::Image;
use crispen_core::engine::plan::{EffectCall, EffectError, EffectHost, EffectInput, EffectKind};
use rayon::prelude::*;

/// Results are kept up to this many bytes, so that other changes to a grade stay
/// quick.
const KEPT_BYTES: usize = 1 << 30;

/// Effects that take longer than this do not hold up a quick picture.
const PATIENCE: Duration = Duration::from_millis(40);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

type Outcome = Result<Image, String>;

/// The networks for noise reduction: the one for single pictures, and the one that sees
/// its neighbours as well. Opened when first needed.
#[cfg(feature = "gpu")]
#[derive(Clone, Default)]
struct Networks(Arc<Mutex<[Option<Arc<crispen_gpu::Denoiser>>; 2]>>);

#[cfg(feature = "gpu")]
impl Networks {
    fn get(
        &self,
        ctx: &crispen_gpu::Context,
        fast: bool,
    ) -> Result<Arc<crispen_gpu::Denoiser>, String> {
        let mut networks = lock(&self.0);
        let place = &mut networks[fast as usize];
        if let Some(n) = place {
            return Ok(n.clone());
        }
        let n = crispen_gpu::Denoiser::open(ctx, &crate::model_folder(), fast);
        Ok(place.insert(n.map_err(|e| e.to_string())?.into()).clone())
    }
}

struct Kept {
    key: u64,
    result: Outcome,
    /// When it was last used, in rendered pictures.
    used: u64,
}

#[derive(Default)]
struct Shelf {
    list: Vec<Kept>,
    clock: u64,
}

impl Shelf {
    fn get(&mut self, key: u64) -> Option<Outcome> {
        let i = self.list.iter().position(|k| k.key == key)?;
        self.list[i].used = self.clock;
        if self.list[i].result.is_err() {
            // The reason may be gone next time.
            return Some(self.list.remove(i).result);
        }
        Some(self.list[i].result.clone())
    }

    /// Keep a result. Those used within the last `recent` pictures stay, whatever
    /// their size.
    fn put(&mut self, key: u64, result: Outcome, recent: u64) {
        let used = self.clock;
        self.list.retain(|k| k.key != key);
        self.list.push(Kept { key, result, used });
        let size = |k: &Kept| {
            let pixels = k.result.as_ref().map(|i| i.pixels.as_slice());
            pixels.map_or(0, size_of_val)
        };
        while self.list.iter().map(size).sum::<usize>() > KEPT_BYTES {
            let others = self.list[..self.list.len() - 1].iter().enumerate();
            let oldest = others.min_by_key(|(_, k)| k.used);
            match oldest.filter(|(_, k)| k.used + recent <= used) {
                Some((i, _)) => self.list.remove(i),
                None => break,
            };
        }
    }
}

/// The other frames that a plug-in asked for, and what it was asked.
#[cfg(feature = "ofx")]
type Asked = (
    crispen_core::grade::Effect,
    crispen_ofx::Job,
    bool,
    Vec<u32>,
);

/// What effects need from one picture to the next. Everything is made when a grade
/// first needs it.
#[derive(Default)]
pub(crate) struct Effects {
    /// Shared with siblings.
    #[cfg(feature = "gpu")]
    networks: Networks,
    #[cfg(feature = "ofx")]
    registry: Option<Arc<crispen_ofx::Registry>>,
    #[cfg(feature = "ofx")]
    plugins: Arc<Mutex<crispen_ofx::Effects>>,
    #[cfg(feature = "ofx")]
    asked: Vec<Asked>,
    shelf: Arc<Mutex<Shelf>>,
    /// What is worked out in the background.
    running: Option<JoinHandle<()>>,
    /// Do not wait for slow effects.
    quick: bool,
    /// The last picture lacks an effect that is still being worked out.
    unfinished: bool,
    /// For work where no picture comes twice.
    passing: bool,
}

impl Drop for Effects {
    fn drop(&mut self) {
        // A plug-in must not run while the program ends.
        if let Some(r) = self.running.take() {
            let _ = r.join();
        }
    }
}

impl Effects {
    /// The same tools for work on another thread.
    pub fn sibling(&self) -> Self {
        let mut new = Self::default();
        #[cfg(feature = "gpu")]
        {
            new.networks = self.networks.clone();
        }
        #[cfg(feature = "ofx")]
        new.set_registry(self.registry().clone());
        new.passing = true;
        new
    }

    #[cfg(feature = "ofx")]
    pub fn set_registry(&mut self, registry: Arc<crispen_ofx::Registry>) {
        let plugins = crispen_ofx::Effects::new(registry.clone());
        self.plugins = Arc::new(Mutex::new(plugins));
        self.registry = Some(registry);
        self.asked.clear();
        self.shelf = Default::default();
    }

    #[cfg(feature = "ofx")]
    pub fn registry(&self) -> &Arc<crispen_ofx::Registry> {
        match &self.registry {
            Some(r) => r,
            None => crispen_ofx::Registry::system(),
        }
    }

    /// Prepare for another picture. A quick one leaves out what is not ready soon.
    pub fn begin(&mut self, quick: bool) {
        (self.quick, self.unfinished) = (quick, false);
        lock(&self.shelf).clock += 1;
    }

    pub fn unfinished(&self) -> bool {
        self.unfinished
    }

    /// Say that what was put together from several pictures lacks effects.
    pub fn lacks_some(&mut self) {
        self.unfinished = true;
    }

    pub fn busy(&self) -> bool {
        self.running.as_ref().is_some_and(|r| !r.is_finished())
    }

    /// Let go of everything on the graphics card.
    #[cfg(feature = "gpu")]
    pub fn let_go(&mut self) {
        *lock(&self.networks.0) = Default::default();
    }

    /// The other frames that a plug-in wants to see, none if it cannot run.
    #[cfg(feature = "ofx")]
    pub fn frames(
        &mut self,
        effect: &crispen_core::grade::Effect,
        job: &crispen_ofx::Job,
        keyed: bool,
    ) -> Vec<u32> {
        let same = |(e, j, k, _): &Asked| e == effect && j == job && *k == keyed;
        if let Some(i) = self.asked.iter().position(same) {
            let known = self.asked.remove(i);
            let frames = known.3.clone();
            self.asked.push(known);
            return frames;
        }
        let temporal = self.registry().info(&effect.plugin);
        if !temporal.is_ok_and(|i| i.other_frames) {
            return Vec::new();
        }
        if self.quick && self.busy() {
            self.unfinished = true;
            return Vec::new();
        }
        let mut plugins = lock(&self.plugins);
        let frames = plugins.frames(&effect.plugin, &effect.params, job, keyed);
        drop(plugins);
        // One that cannot run says so when it should.
        let Ok(frames) = frames else {
            return Vec::new();
        };
        if self.asked.len() >= 64 {
            self.asked.remove(0);
        }
        let answer = (effect.clone(), *job, keyed, frames.clone());
        self.asked.push(answer);
        frames
    }
}

/// One effect on one picture, with all that it needs.
struct Work {
    kind: EffectKind,
    scale: f64,
    frame: u32,
    frames: u32,
    fps: f64,
    /// Others are using the graphics card as well.
    #[cfg(feature = "gpu")]
    background: bool,
    #[cfg(feature = "gpu")]
    gpu: Option<crispen_gpu::Context>,
    #[cfg(feature = "gpu")]
    networks: Networks,
    #[cfg(feature = "ofx")]
    plugins: Arc<Mutex<crispen_ofx::Effects>>,
}

impl Work {
    /// Tells this from all other work.
    fn key(&self, input: &EffectInput) -> u64 {
        let mut all = DefaultHasher::new();
        match &self.kind {
            EffectKind::Plugin(e) => {
                e.plugin.hash(&mut all);
                for (name, value) in &e.params {
                    (name, value.to_string()).hash(&mut all);
                }
                let numbers = [self.scale.to_bits(), self.fps.to_bits()];
                (numbers, self.frame, self.frames).hash(&mut all);
            }
            EffectKind::Script(s, params) => {
                (s.key, self.frame, format!("{params:?}")).hash(&mut all);
            }
            EffectKind::Denoise(level) => level.to_bits().hash(&mut all),
        }
        let mut add = |image: &Image| {
            let parts = image.pixels.par_chunks(1 << 14).map(|part| {
                let mut h = DefaultHasher::new();
                h.write(bytemuck::cast_slice(part));
                h.finish()
            });
            let parts: Vec<u64> = parts.collect();
            (image.width, image.height, parts).hash(&mut all);
        };
        add(&input.picture);
        input.others.iter().for_each(|(_, i)| add(i));
        input.key.iter().for_each(&mut add);
        let others: Vec<u32> = input.others.iter().map(|o| o.0).collect();
        (others, input.key.is_some()).hash(&mut all);
        all.finish()
    }

    fn run(&self, input: &EffectInput) -> Outcome {
        match &self.kind {
            #[cfg(feature = "ofx")]
            EffectKind::Plugin(effect) => {
                let mut image = input.picture.clone();
                let job = crispen_ofx::Job {
                    size: [image.width, image.height],
                    scale: self.scale,
                    frame: self.frame,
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
                lock(&self.plugins)
                    .run(id, params, &job, &more, &mut image.pixels)
                    .map_err(|e| e.to_string())?;
                Ok(image)
            }
            EffectKind::Script(s, params) => {
                Ok(s.render(&input.picture, input.key.as_ref(), self.frame, params))
            }
            #[cfg(not(feature = "ofx"))]
            EffectKind::Plugin(_) => Err("Crispen was built without OpenFX".into()),
            #[cfg(feature = "gpu")]
            EffectKind::Denoise(level) if self.gpu.is_some() => {
                let ctx = self.gpu.as_ref().expect("just checked");
                let ready = self.networks.get(ctx, !input.others.is_empty())?;
                let mut pictures: Vec<_> = input.others.iter().map(|(_, i)| i).collect();
                pictures.insert(pictures.len() / 2, &input.picture);
                let result = match self.background {
                    true => ready.run_in_background(&pictures, *level),
                    false => ready.run(&pictures, *level),
                };
                result.map_err(|e| e.to_string())
            }
            EffectKind::Denoise(_) => Err("it needs a GPU".into()),
        }
    }
}

/// Runs a plan's effects on frames of one clip.
pub(crate) struct Host<'a> {
    pub effects: &'a mut Effects,
    #[cfg(feature = "gpu")]
    pub gpu: Option<crispen_gpu::Context>,
    pub frames: u32,
    pub fps: f64,
}

impl EffectHost for Host<'_> {
    fn run(&mut self, call: &EffectCall, input: EffectInput) -> Result<Image, EffectError> {
        let work = Work {
            kind: call.kind.clone(),
            scale: call.scale,
            frame: call.frame,
            frames: self.frames,
            fps: self.fps,
            #[cfg(feature = "gpu")]
            background: self.effects.quick,
            #[cfg(feature = "gpu")]
            gpu: self.gpu.clone(),
            #[cfg(feature = "gpu")]
            networks: self.effects.networks.clone(),
            #[cfg(feature = "ofx")]
            plugins: self.effects.plugins.clone(),
        };
        let failed = |message: String| EffectError {
            plugin: call.kind.name().to_owned(),
            message,
        };
        let e = &mut *self.effects;
        // Noise reduction is only here for stills, where it is worth a look.
        if e.passing && matches!(call.kind, EffectKind::Plugin(_)) {
            return work.run(&input).map_err(failed);
        }
        if e.quick && e.unfinished {
            // The input is not final either.
            return Ok(input.picture);
        }
        let key = work.key(&input);
        if let Some(known) = lock(&e.shelf).get(key) {
            return known.map_err(failed);
        }
        if !e.quick {
            let result = work.run(&input).map_err(failed)?;
            lock(&e.shelf).put(key, Ok(result.clone()), 0);
            return Ok(result);
        }
        if e.busy() {
            e.unfinished = true;
            return Ok(input.picture);
        }
        let input = Arc::new(input);
        let (done, ready) = sync_channel(1);
        let (shelf, given) = (e.shelf.clone(), input.clone());
        let thread = std::thread::Builder::new().name("effect".into());
        let thread = thread.spawn(move || {
            let result = catch_unwind(AssertUnwindSafe(|| work.run(&given)));
            let result = result.unwrap_or_else(|_| Err("it crashed".into()));
            // A picture with many effects needs all their results at once.
            lock(&shelf).put(key, result, 4);
            let _ = done.send(());
        });
        e.running = Some(thread.map_err(|e| failed(e.to_string()))?);
        if ready.recv_timeout(PATIENCE).is_ok()
            && let Some(result) = lock(&e.shelf).get(key)
        {
            return result.map_err(failed);
        }
        e.unfinished = true;
        Ok(input.picture.clone())
    }
}

#[cfg(feature = "gpu")]
impl crispen_gpu::GpuEffects for Host<'_> {
    fn run_here(
        &mut self,
        call: &EffectCall,
        pictures: &[&crispen_gpu::wgpu::TextureView],
        size: [u32; 2],
        to: &crispen_gpu::wgpu::TextureView,
    ) -> Option<Result<(), EffectError>> {
        let EffectKind::Denoise(level) = call.kind else {
            return None;
        };
        // Results that may be wanted again are kept as images.
        if !self.effects.passing || self.frames == 1 {
            return None;
        }
        let ctx = self.gpu.as_ref()?;
        let mut pictures = pictures.to_vec();
        let own = pictures.remove(0);
        pictures.insert(pictures.len() / 2, own);
        let network = self.effects.networks.get(ctx, pictures.len() > 1);
        let done = network.and_then(|n| {
            let done = n.run_here(&pictures, size, level, to);
            done.map_err(|e| e.to_string())
        });
        Some(done.map_err(|message| EffectError {
            plugin: call.kind.name().to_owned(),
            message,
        }))
    }
}
