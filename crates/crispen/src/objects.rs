//! Selecting an object in the picture and following it through a clip, and
//! working out how near everything is.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use crispen_core::color::OutputTransform;
use crispen_core::grade::{INPUT, NodeId, ObjectPoint};
use crispen_core::track::{Pyramid, estimate};
use crispen_core::{Depth, Image, Mask, Sizing};
use crispen_segment::{
    DepthModel, FACE_SIDE, Face, FaceModel, FacePart, FindFaces, Follower, GRID, Looks, Model,
    Network, Point, Recall, SIDE, SeeDepth, Segment, SegmentError, Tracker, View, select,
};
use serde::Serialize;

use crate::core::Corrector;
use crate::engine::{Engine, FrameOptions, FrameView};
use crate::export::{JobState, Worker};
use crate::masks::MaskLibrary;
use crate::project::{Clip, ClipId, Project, Scope, Target};
use crate::session::{Session, shot};
use crate::{Error, Result, not_found};

/// Pictures studied at the same time while following an object
/// (about half a gigabyte each).
const AT_ONCE: usize = 4;
/// Studied pictures that are kept, at 17 MB each.
const KEPT: usize = 16;

fn guard<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The model and what it has seen, shared by all jobs of a session.
#[derive(Default)]
pub(crate) struct Finder {
    /// One size at a time, since both would take up a lot of the graphics card. Without a
    /// size it is a stand-in for all.
    model: Mutex<Option<(Option<Network>, Arc<dyn Segment>)>>,
    depth: Mutex<Option<Arc<dyn SeeDepth>>>,
    faces: Mutex<Option<Arc<dyn FindFaces>>>,
    /// Most recent last.
    views: Mutex<Vec<(ViewKey, Arc<View>)>>,
}

fn opened<T: ?Sized>(
    slot: &Mutex<Option<Arc<T>>>,
    open: impl FnOnce() -> Result<Arc<T>>,
) -> Result<Arc<T>> {
    let mut slot = guard(slot);
    if let Some(m) = &*slot {
        return Ok(m.clone());
    }
    Ok(slot.insert(open()?).clone())
}

/// Everything about a clip that changes what the model sees.
#[derive(Clone, PartialEq)]
struct ViewKey {
    network: Network,
    /// Without grades.
    clip: Arc<Clip>,
    frame: u32,
}

impl Finder {
    /// Reads the model files the first time, and again after the other size was used.
    /// Pictures are then studied where `engine` renders.
    fn model(&self, engine: &Engine, network: Network) -> Result<Arc<dyn Segment>> {
        let mut slot = guard(&self.model);
        if let Some((size, model)) = &*slot
            && size.is_none_or(|s| s == network)
        {
            return Ok(model.clone());
        }
        let folder = crate::model_folder();
        let model = match (engine.runs_networks(), network) {
            (true, _) => {
                // The other one makes room, but stays if this one's file is missing.
                let run = |file: &[u8]| {
                    *slot = None;
                    engine.object_network(file)
                };
                Model::open_with(&folder, network, run)?
            }
            (false, Network::Small) => Model::open(&folder)?,
            (false, Network::Large) => return Err(SegmentError::NoRoom.into()),
        };
        let model: Arc<dyn Segment> = Arc::new(model);
        *slot = Some((Some(network), model.clone()));
        Ok(model)
    }

    fn face_model(&self) -> Result<Arc<dyn FindFaces>> {
        opened(&self.faces, || {
            Ok(Arc::new(FaceModel::open(&crate::model_folder())?))
        })
    }

    fn depth_model(&self, engine: &Engine) -> Result<Arc<dyn SeeDepth>> {
        opened(&self.depth, || {
            let other = |file: &[u8]| engine.depth_network(file);
            Ok(Arc::new(DepthModel::open_with(
                &crate::model_folder(),
                other,
            )?))
        })
    }

    /// What the model makes of a picture of a clip. `sharing` pictures are studied at
    /// the same time.
    fn view(
        &self,
        (network, model): (Network, &dyn Segment),
        sharing: usize,
        clip: &Arc<Clip>,
        frame: u32,
        picture: &Image,
    ) -> Result<Arc<View>> {
        let is_it = |k: &ViewKey| (k.network, k.frame) == (network, frame) && k.clip == *clip;
        let known = {
            let views = guard(&self.views);
            views.iter().find(|(k, _)| is_it(k)).map(|v| v.1.clone())
        };
        let view = match known {
            Some(v) => v,
            None => Arc::new(study(model, sharing, picture)?),
        };
        let mut views = guard(&self.views);
        views.retain(|(k, _)| !is_it(k));
        let clip = clip.clone();
        let key = ViewKey {
            network,
            clip,
            frame,
        };
        views.push((key, view.clone()));
        let extra = views.len().saturating_sub(KEPT);
        views.drain(..extra);
        Ok(view)
    }
}

/// Show a picture to the model. The model knows ordinary photographs, so dark
/// pictures are brightened first.
fn study(
    model: &dyn Segment,
    sharing: usize,
    picture: &Image,
) -> std::result::Result<View, SegmentError> {
    let pixel = square(picture, SIDE);
    model.view(sharing, &pixel)
}

/// A picture as a function of place, in fractions of its width and height,
/// brightened if it is dark.
fn bright(picture: &Image) -> impl Fn(f32, f32) -> [f32; 3] + Sync + '_ {
    let sum: f32 = picture.pixels.iter().map(|p| p[0] + p[1] + p[2]).sum();
    let mean = (sum / 3.0 / picture.pixels.len() as f32).clamp(1e-3, 1.0);
    let gamma = (0.35f32.ln() / mean.ln()).clamp(0.3, 1.0);
    let [w, h] = [picture.width, picture.height].map(|v| v as f32);
    move |x, y| {
        let p = picture.bilinear(x * w, y * h);
        [p[0], p[1], p[2]].map(|v| v.clamp(0.0, 1.0).powf(gamma))
    }
}

/// The same as a function of column and row of a model's square input.
fn square(picture: &Image, side: usize) -> impl Fn(usize, usize) -> [f32; 3] + Sync + '_ {
    let look = bright(picture);
    let at = move |i: usize| (i as f32 + 0.5) / side as f32;
    move |x, y| look(at(x), at(y))
}

/// Brings the model's numbers, whose scale wanders from frame to frame, to a
/// steady range from 0 to 1, and calms flicker.
#[derive(Default)]
struct Steady {
    range: Option<[f32; 2]>,
    last: Vec<f32>,
}

impl Steady {
    fn next(&mut self, near: &[f32]) -> Depth {
        let mut sorted = near.to_vec();
        sorted.sort_unstable_by(f32::total_cmp);
        let ends = [0.005, 0.995].map(|p| sorted[((sorted.len() - 1) as f32 * p) as usize]);
        let [low, high] = match self.range {
            None => ends,
            Some(r) => std::array::from_fn(|i| r[i] + (ends[i] - r[i]) * 0.1),
        };
        self.range = Some([low, high]);
        let span = (high - low).max(1e-4);
        let mut now: Vec<f32> = near
            .iter()
            .map(|v| ((v - low) / span).clamp(0.0, 1.0))
            .collect();
        for (v, last) in now.iter_mut().zip(&self.last) {
            // Small changes are mostly flicker; large ones are movement.
            let follow = (0.3 + (*v - last).abs() * 10.0).min(1.0);
            *v = last + (*v - last) * follow;
        }
        self.last = now;
        Depth::new(&self.last)
    }
}

/// Where an outline should be in the next frame, judging by how the picture
/// inside it moved.
fn moved(outline: &[f32], a: &Image, b: &Image) -> Vec<f32> {
    let cell = [a.width, a.height].map(|s| s as f32 / GRID as f32);
    let (mut center, mut total) = ([0.0f32; 2], 0.0f32);
    for (i, v) in outline.iter().enumerate() {
        center[0] += v * ((i % GRID) as f32 + 0.5) * cell[0];
        center[1] += v * ((i / GRID) as f32 + 0.5) * cell[1];
        total += v;
    }
    let center = center.map(|c| c / total.max(1e-6));
    let read = |x: f32, y: f32| {
        let (i, j) = ((x / cell[0]).floor(), (y / cell[1]).floor());
        let inside = |v: f32| (0.0..GRID as f32).contains(&v);
        if inside(i) && inside(j) {
            outline[j as usize * GRID + i as usize]
        } else {
            0.0
        }
    };
    let motion = estimate(&Pyramid::new(a), &Pyramid::new(b), center, |x, y| {
        read(x, y) >= 0.5
    });
    let Some(m) = motion.filter(|m| m.confidence > 0.3) else {
        return outline.to_vec();
    };
    let (sn, cs) = m.rotation.to_radians().sin_cos();
    let scale = m.scale.max(0.1);
    (0..GRID * GRID)
        .map(|i| {
            let x = ((i % GRID) as f32 + 0.5) * cell[0] - center[0] - m.dx;
            let y = ((i / GRID) as f32 + 0.5) * cell[1] - center[1] - m.dy;
            read(
                center[0] + (x * cs + y * sn) / scale,
                center[1] + (y * cs - x * sn) / scale,
            )
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Search {
    Object,
    /// The depth of a clip. It belongs to no node; `node` is 0.
    Depth,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ObjectStatus {
    pub id: u32,
    pub search: Search,
    pub clip: ClipId,
    pub scope: Scope,
    pub node: NodeId,
    pub done: u32,
    pub total: u32,
    /// The last frame that got an outline.
    pub reached: u32,
    /// Frames that were searched since then without finding the object.
    pub missed: u32,
    /// The object could not be found again after `reached`.
    pub lost: bool,
    #[serde(flatten)]
    pub state: JobState,
}

/// An object being selected or followed on its own thread. The outlines appear
/// in the picture as they are found.
pub struct ObjectJob {
    id: u32,
    search: Search,
    target: Target,
    node: NodeId,
    total: u32,
    done: AtomicU32,
    reached: AtomicU32,
    missed: AtomicU32,
    lost: AtomicBool,
    cancelled: AtomicBool,
    state: Mutex<JobState>,
    ended: Condvar,
    pub(crate) worker: Worker,
}

impl ObjectJob {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn status(&self) -> ObjectStatus {
        ObjectStatus {
            id: self.id,
            search: self.search,
            clip: self.target.clip,
            scope: self.target.scope,
            node: self.node,
            state: guard(&self.state).clone(),
            done: self.done.load(Ordering::Relaxed),
            total: self.total,
            reached: self.reached.load(Ordering::Relaxed),
            missed: self.missed.load(Ordering::Relaxed),
            lost: self.lost.load(Ordering::Relaxed),
        }
    }

    /// Block until the job has ended, or for this long.
    pub fn wait(&self, limit: Duration) -> ObjectStatus {
        let state = guard(&self.state);
        let running = |s: &mut JobState| *s == JobState::Running;
        drop(self.ended.wait_timeout_while(state, limit, running));
        self.status()
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    fn found(&self, frame: u32) {
        self.reached.store(frame, Ordering::Relaxed);
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

/// The name and settings of a node that retouches part of a face.
fn retouch(part: FacePart) -> (&'static str, Corrector) {
    let mut c = Corrector::default();
    c.object.blur = 0.003;
    let label = match part {
        FacePart::Skin | FacePart::Face => {
            c.skin.amount = 0.6;
            "Skin"
        }
        FacePart::Eyes => {
            c.primaries.gain.master = 1.08;
            c.primaries.contrast = 1.08;
            "Eyes"
        }
        FacePart::Lips => {
            c.primaries.saturation = 1.12;
            "Lips"
        }
        // Shine is what is brighter than the rest.
        FacePart::Forehead | FacePart::Chin => {
            c.primaries.highlights = -0.15;
            match part {
                FacePart::Chin => "Chin",
                _ => "Forehead",
            }
        }
        FacePart::Cheeks => {
            (c.primaries.gain.r, c.primaries.gain.g) = (1.05, 0.97);
            "Cheeks"
        }
        FacePart::Eyelids => {
            c.primaries.gain.master = 0.9;
            c.primaries.saturation = 1.1;
            "Eyelids"
        }
        FacePart::UnderEyes => {
            c.primaries.shadows = 0.15;
            c.skin.amount = 0.6;
            "Under the eyes"
        }
        FacePart::Teeth => {
            c.primaries.saturation = 0.7;
            c.primaries.gain.master = 1.05;
            "Teeth"
        }
    };
    (label, c)
}

/// What a job works with, independent of later edits.
struct Work {
    job: Arc<ObjectJob>,
    engine: Engine,
    finder: Arc<Finder>,
    project: Arc<Project>,
    masks: Arc<MaskLibrary>,
    clip: Arc<Clip>,
    mask: String,
}

impl Work {
    /// The ungraded source as it would look on an ordinary display.
    fn picture(&mut self, frame: u32) -> Result<Arc<Image>> {
        let o = FrameOptions {
            output: Some(OutputTransform::default()),
            unframed: true,
            ..FrameOptions::fit(SIDE as u32, SIDE as u32).view(FrameView::Ungraded)
        };
        let luts = Default::default();
        let mut shot = shot(&self.project, &luts, &self.masks, self.clip.id, frame)?;
        (shot.clip, shot.group) = (&self.clip, None);
        let out = self.engine.render(&shot, &o)?;
        self.engine.read(&out)
    }

    fn depth(&mut self, frames: &[u32]) -> Result<()> {
        let model = self.finder.depth_model(&self.engine)?;
        let mut steady = Steady::default();
        let judge =
            |sharing, _, picture: &Image| Ok(model.depth(sharing, &square(picture, model.side()))?);
        self.sibling().study(frames, &judge, &mut |frame, _, near| {
            let near = steady.next(&near);
            self.masks.insert_depth(&self.clip.path, frame, near);
            self.job.found(frame);
            Ok(true)
        })
    }

    /// Render pictures of the clip and `see` several of them at the same time. `each`
    /// gets the results in the order of the frames, until it returns `false` or the
    /// job is cancelled.
    fn study<T: Send>(
        &mut self,
        frames: &[u32],
        see: &(dyn Fn(usize, u32, &Image) -> Result<T> + Sync),
        each: &mut dyn FnMut(u32, Arc<Image>, T) -> Result<bool>,
    ) -> Result<()> {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let sharing = cores.div_ceil(2).min(AT_ONCE);
        let job = self.job.clone();
        std::thread::scope(|threads| {
            // One more is waited for, and one waits for its place here.
            let (send, studied) = std::sync::mpsc::sync_channel(sharing.saturating_sub(2));
            threads.spawn(move || {
                for f in frames {
                    let picture = self.picture(*f);
                    let failed = picture.is_err();
                    let seen = picture.map(|p| {
                        threads.spawn(move || see(sharing, *f, &p).map(|seen| (*f, p, seen)))
                    });
                    // Fails when nobody listens any more.
                    if send.send(seen).is_err() || failed {
                        return;
                    }
                }
            });
            for seen in studied {
                let crashed = |_| Err(SegmentError::Model("it crashed".into()).into());
                let (frame, picture, seen) = seen?.join().unwrap_or_else(crashed)?;
                if job.is_cancelled() || !each(frame, picture, seen)? {
                    break;
                }
            }
            Ok(())
        })
    }

    /// The face nearest to `near` in a picture, or the largest one.
    fn face(&mut self, picture: &Image, near: Option<&Face>) -> Result<Option<Face>> {
        let model = self.finder.face_model()?;
        let [w, h] = [picture.width, picture.height].map(|v| v as f32);
        let aspect = w / h;
        let color = bright(picture);
        // Look at a square of this size around a point, in picture heights.
        let look = |center: [f32; 2], size: f32| {
            let step = size / FACE_SIDE as f32;
            let corner = center.map(|c| c - size * 0.5);
            let faces = model.faces(&|x, y| {
                let [x, y] = [x, y].map(|v| (v as f32 + 0.5) * step);
                let [x, y] = [corner[0] + x, corner[1] + y];
                match (0.0..aspect).contains(&x) && (0.0..1.0).contains(&y) {
                    true => color(x / aspect, y),
                    false => [0.0; 3],
                }
            })?;
            let own = |f: Face| f.moved(|p| [0, 1].map(|k| corner[k] + p[k] * step));
            Ok::<_, SegmentError>(faces.into_iter().map(own).collect::<Vec<_>>())
        };
        let gap = |a: &Face, b: &Face| {
            let ([x, y], [u, v]) = (a.center(), b.center());
            (x - u).hypot(y - v) / b.size().max(1e-6)
        };
        let nearest = |faces: Vec<Face>, to: &Face| {
            let close = faces.into_iter().filter(|f| gap(f, to) < 0.7);
            close.min_by(|a, b| gap(a, to).total_cmp(&gap(b, to)))
        };
        let rough = match near {
            // Seldom does it leave this square between two frames.
            Some(n) => match nearest(look(n.center(), n.size() * 2.5)?, n) {
                Some(f) => return Ok(Some(f)),
                None => nearest(look([aspect * 0.5, 0.5], aspect.max(1.0))?, n),
            },
            None => {
                let faces = look([aspect * 0.5, 0.5], aspect.max(1.0))?;
                let sure = faces.into_iter().filter(|f| f.score > 0.6);
                sure.max_by(|a, b| a.size().total_cmp(&b.size()))
            }
        };
        let Some(rough) = rough else { return Ok(None) };
        let close = nearest(look(rough.center(), rough.size() * 2.5)?, &rough);
        Ok(Some(close.unwrap_or(rough)))
    }

    /// Store each part's outline in the mask named with it.
    fn draw(&self, frame: u32, picture: &Image, face: &Face, parts: &[(FacePart, String)]) {
        let aspect = picture.width as f32 / picture.height as f32;
        let color = bright(picture);
        for (part, mask) in parts {
            let outline = face.outline(*part, aspect, &|[x, y]| color(x / aspect, y));
            let outline = Mask::new(&outline);
            self.masks.insert(self.clip.id, mask, frame, outline);
        }
        self.job.found(frame);
    }

    /// Draw parts of the face at a place, or the largest, on frames `from` to `to`,
    /// starting at `frame`.
    fn follow_face(
        &mut self,
        parts: &[(FacePart, String)],
        at: Option<[f32; 2]>,
        frame: u32,
        [from, to]: [u32; 2],
    ) -> Result<()> {
        let picture = self.picture(frame)?;
        let aspect = picture.width as f32 / picture.height as f32;
        let first = match at {
            None => self.face(&picture, None)?,
            Some([x, y]) => {
                // Any size will do to find what is there.
                let there = |size: f32| {
                    let [x, y] = [x * aspect, y];
                    let area = [x - size, y - size, x + size, y + size];
                    Face {
                        score: 1.0,
                        area,
                        marks: [[x, y]; 5],
                    }
                };
                let mut found = None;
                for size in [0.05, 0.1, 0.2, 0.4] {
                    if found.is_none() {
                        found = self.face(&picture, Some(&there(size)))?;
                    }
                }
                found
            }
        };
        let first = first.ok_or_else(|| Error::Invalid("no face was found there".into()))?;
        self.draw(frame, &picture, &first, parts);
        let ahead: Vec<u32> = (frame + 1..=to).collect();
        for frames in [ahead, (from..frame).rev().collect()] {
            let mut last = first;
            // Frames on which it was not seen, for example behind a hand.
            let mut missed: Vec<(u32, Arc<Image>)> = Vec::new();
            for f in frames {
                if self.job.is_cancelled() {
                    return Ok(());
                }
                let picture = self.picture(f)?;
                let Some(new) = self.face(&picture, Some(&last))? else {
                    missed.push((f, picture));
                    if missed.len() > MISSES {
                        self.job.lost.store(true, Ordering::Relaxed);
                        break;
                    }
                    continue;
                };
                // Small changes are mostly jitter; large ones are movement.
                let moves = new.marks.iter().zip(&last.marks);
                let moves = moves.map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]));
                let moved = moves.fold(0.0, f32::max) / new.size().max(1e-6);
                let now = last.towards(&new, (0.35 + moved * 15.0).min(1.0));
                let steps = missed.len() as f32 + 1.0;
                for (i, (f, picture)) in missed.drain(..).enumerate() {
                    let between = last.towards(&now, (i + 1) as f32 / steps);
                    self.draw(f, &picture, &between, parts);
                }
                self.draw(f, &picture, &now, parts);
                last = now;
            }
        }
        Ok(())
    }

    fn select(&mut self, network: Network, frame: u32, points: &[Point]) -> Result<()> {
        let picture = self.picture(frame)?;
        let model = self.finder.model(&self.engine, network)?;
        let view = (self.finder).view((network, &*model), 1, &self.clip, frame, &picture)?;
        let outline = select(points, &mut |p| model.outlines(&view, p))?;
        let mask = Mask::new(&outline);
        if mask.coverage() == 0.0 {
            return Err(Error::Invalid("nothing was found at that point".into()));
        }
        if !self.job.is_cancelled() {
            self.masks.insert(self.clip.id, &self.mask, frame, mask);
            self.job.found(frame);
        }
        Ok(())
    }

    fn follow(&mut self, network: Network, from: u32, frames: &[u32]) -> Result<()> {
        let model = self.finder.model(&self.engine, network)?;
        let start = self.masks.get(self.clip.id, &self.mask, from);
        let outline = start.ok_or_else(|| no_outline(from))?.values();
        let mut last = self.picture(from)?;
        let mut done = Ok(());
        let mut remember = |recall: Recall| {
            done = self.recall((network, &*model), recall, from, frames, &outline);
        };
        if model.recall(&mut remember) {
            return done;
        }
        let look = |sharing, frame, picture: &Image| {
            let (finder, clip) = (&self.finder, &self.clip);
            let view = finder.view((network, &*model), sharing, clip, frame, picture)?;
            Ok((model.looks(&view), view))
        };
        let (looks, _) = look(1, from, &last)?;
        let mut follower = Follower::new(from, looks.as_ref(), outline);
        let mut find = |frame, picture: Arc<Image>, (looks, view): (Option<Looks>, Arc<View>)| {
            let found = follower.next(
                frame,
                looks.as_ref(),
                |outline| moved(outline, &last, &picture),
                &|p| model.outlines(&view, p),
            )?;
            for (f, outline) in found {
                let mask = Mask::new(&outline);
                self.masks.insert(self.clip.id, &self.mask, f, mask);
                self.job.found(f);
            }
            let missed = follower.missed();
            self.job.missed.store(missed as u32, Ordering::Relaxed);
            last = picture;
            // Without knowing its looks, there is no point in searching on.
            Ok(missed == 0 || looks.is_some())
        };
        self.sibling().study(frames, &look, &mut find)?;
        if follower.missed() > 0 {
            self.job.lost.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Follow with the model's own memory.
    fn recall(
        &self,
        model: (Network, &dyn Segment),
        recall: Recall,
        from: u32,
        frames: &[u32],
        outline: &[f32],
    ) -> Result<()> {
        let (finder, masks, job) = (&self.finder, &self.masks, &self.job);
        let (clip, mask) = (&self.clip, &self.mask);
        let look =
            |sharing, frame, picture: &Image| finder.view(model, sharing, clip, frame, picture);
        let first = look(1, from, &*self.sibling().picture(from)?)?;
        let mut tracker = Tracker::new(recall, from, &first, outline)?;
        let mut find = |frame, _: Arc<Image>, view: Arc<View>| {
            for (f, outline) in tracker.next(frame, &view)? {
                masks.insert(clip.id, mask, f, Mask::new(&outline));
                job.found(f);
            }
            let missed = tracker.missed();
            job.missed.store(missed as u32, Ordering::Relaxed);
            Ok(true)
        };
        self.sibling().study(frames, &look, &mut find)?;
        if tracker.missed() > 0 {
            job.lost.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The same work, to be done on another thread.
    fn sibling(&self) -> Self {
        Self {
            job: self.job.clone(),
            engine: self.engine.sibling(),
            finder: self.finder.clone(),
            project: self.project.clone(),
            masks: self.masks.clone(),
            clip: self.clip.clone(),
            mask: self.mask.clone(),
        }
    }
}

/// Frames in a row on which a face may be out of sight.
const MISSES: usize = 12;

/// The network that a node's object is found with.
fn network(better: bool) -> Network {
    if better {
        Network::Large
    } else {
        Network::Small
    }
}

fn no_outline(frame: u32) -> Error {
    Error::Invalid(format!("the node has no object outline at frame {frame}"))
}

impl Session {
    /// Use another model than the published one read from the model folder.
    pub fn with_object_model(self, model: Arc<dyn Segment>) -> Self {
        *guard(&self.finder.model) = Some((None, model));
        self
    }

    /// Use another depth model than the published one.
    pub fn with_depth_model(self, model: Arc<dyn SeeDepth>) -> Self {
        *guard(&self.finder.depth) = Some(model);
        self
    }

    /// Work out how near everything in a clip is, on frames `from` to `to`. The
    /// `depth` and `relight` tools of its nodes use the result. It belongs to the
    /// clip's picture, not to a grade, so undo does not remove it.
    pub fn find_depth(&mut self, clip: ClipId, from: u32, to: u32) -> Result<Arc<ObjectJob>> {
        let info = self.media_info(clip)?;
        self.check_frame(&info, from.max(to))?;
        if from > to {
            return Err(Error::Invalid(
                "the first frame comes after the last".into(),
            ));
        }
        self.finder.depth_model(&self.engine)?;
        for job in &self.objects {
            if job.search == Search::Depth && job.target.clip == clip {
                job.cancel();
            }
        }
        let frames: Vec<u32> = (from..=to).collect();
        let total = frames.len() as u32;
        let t = Target::clip(clip);
        self.start(
            Search::Depth,
            t,
            INPUT,
            String::new(),
            total,
            from,
            move |w| w.depth(&frames),
        )
    }

    /// Forget the depth of a clip's media.
    pub fn clear_depth(&mut self, clip: ClipId) -> Result<()> {
        self.masks.clear_depth(&self.project().clip(clip)?.path);
        Ok(())
    }

    /// Limit a node to the object at some points of a frame, given as fractions
    /// of the framed picture. With `add`, the points refine the object that the
    /// node already has: they join those placed on the same frame before, and
    /// other frames keep their outlines.
    pub fn select_object(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        points: &[ObjectPoint],
        add: bool,
    ) -> Result<Arc<ObjectJob>> {
        let better = self
            .project()
            .grade(t)?
            .graph
            .corrector(node)?
            .object
            .better;
        self.select_with(t, node, frame, points, add, better)
    }

    /// Choose whether a node's object is found with the larger network. One that was
    /// selected by points is found again on their frame. Other frames keep their outlines
    /// until it is followed again.
    pub fn select_better(
        &mut self,
        t: Target,
        node: NodeId,
        better: bool,
    ) -> Result<Option<Arc<ObjectJob>>> {
        let object = &self.project().grade(t)?.graph.corrector(node)?.object;
        if object.mask.is_empty() || object.points.is_empty() {
            self.edit_node(t, node, None, |c| c.object.better = better)?;
            return Ok(None);
        }
        let frame = object.frame;
        self.select_with(t, node, frame, &[], true, better)
            .map(Some)
    }

    fn select_with(
        &mut self,
        t: Target,
        node: NodeId,
        frame: u32,
        points: &[ObjectPoint],
        add: bool,
        better: bool,
    ) -> Result<Arc<ObjectJob>> {
        let info = self.media_info(t.clip)?;
        self.check_frame(&info, frame)?;
        let size = [info.width, info.height];
        let framing = self.project().clip(t.clip)?.framing(frame, size);
        let before = self
            .project()
            .grade(t)?
            .graph
            .corrector(node)?
            .object
            .clone();
        let network = network(better);
        let refines = add && !before.mask.is_empty();
        let mut all = if refines && before.frame == frame {
            before.points
        } else {
            Vec::new()
        };
        for p in points {
            let [x, y] = framing.to_source(size, [p.x, p.y]);
            // Written so that NaN is refused too.
            if !((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)) {
                return Err(Error::Invalid("the point is outside the picture".into()));
            }
            all.push(ObjectPoint { x, y, ..*p });
        }
        if all.iter().all(|p| p.exclude) {
            return Err(Error::Invalid("give a point on the object".into()));
        }
        self.finder.model(&self.engine, network)?;
        let mask = self
            .masks
            .fork(t.clip, refines.then_some(before.mask.as_str()));
        self.edit_node(t, node, None, |c| {
            let o = &mut c.object;
            (o.enabled, o.mask, o.frame) = (true, mask.clone(), frame);
            (o.points, o.better) = (all.clone(), better);
        })?;
        let points: Vec<_> = all
            .iter()
            .map(|p| Point {
                at: [p.x, p.y],
                exclude: p.exclude,
            })
            .collect();
        // Only the latest click on a node matters.
        for job in &self.objects {
            if job.search == Search::Object && (job.target, job.node) == (t, node) {
                job.cancel();
            }
        }
        self.start(Search::Object, t, node, mask, 1, frame, move |w| {
            w.select(network, frame, &points)
        })
    }

    /// Use another way of finding faces than the published one.
    pub fn with_face_model(self, model: Arc<dyn FindFaces>) -> Self {
        *guard(&self.finder.faces) = Some(model);
        self
    }

    /// Limit a node to part of a face, on frames `from` to `to`. Of several faces
    /// it is the one at a place of the framed picture on frame `at`, or the largest
    /// there. The result is an object like any other.
    pub fn select_face(
        &mut self,
        t: Target,
        node: NodeId,
        part: FacePart,
        at: u32,
        place: Option<[f32; 2]>,
        range: [u32; 2],
    ) -> Result<Arc<ObjectJob>> {
        let place = self.face_place(t.clip, at, place, range)?;
        let mask = self.masks.fork(t.clip, None);
        self.edit_node(t, node, None, |c| {
            let o = &mut c.object;
            (o.enabled, o.mask, o.frame) = (true, mask.clone(), at);
            o.points.clear();
        })?;
        for job in &self.objects {
            if job.search == Search::Object && (job.target, job.node) == (t, node) {
                job.cancel();
            }
        }
        self.start_face(t, node, vec![(part, mask)], place, at, range)
    }

    /// Retouch a face on frames `from` to `to`: adds a node for each of `parts` behind
    /// the others that changes it a little, such as smoother skin, brighter eyes, blush
    /// on the cheeks or less shine on the forehead. Returns the search, which belongs to
    /// the first of them, and all nodes.
    /// Of several faces it takes the one at `place` on frame `at`, or the largest.
    pub fn retouch_face(
        &mut self,
        t: Target,
        at: u32,
        place: Option<[f32; 2]>,
        range: [u32; 2],
        parts: &[FacePart],
    ) -> Result<(Arc<ObjectJob>, Vec<NodeId>)> {
        if parts.is_empty() {
            return Err(Error::Invalid("name at least one part of the face".into()));
        }
        let place = self.face_place(t.clip, at, place, range)?;
        self.project().grade(t)?;
        let forked = |part: &FacePart| (*part, self.masks.fork(t.clip, None));
        let parts: Vec<_> = parts.iter().map(forked).collect();
        let nodes = self.edit(None, |p| {
            let graph = &mut p.grade_mut(t)?.graph;
            let mut nodes = Vec::new();
            for (part, mask) in &parts {
                let (label, mut c) = retouch(*part);
                (c.object.enabled, c.object.mask) = (true, mask.clone());
                c.object.frame = at;
                let id = graph.append(c);
                graph.node_mut(id)?.label = label.into();
                nodes.push(id);
            }
            Ok(nodes)
        })?;
        let job = self.start_face(t, nodes[0], parts, place, at, range)?;
        Ok((job, nodes))
    }

    /// Check where to look for a face, and find that place in the source.
    fn face_place(
        &mut self,
        clip: ClipId,
        at: u32,
        place: Option<[f32; 2]>,
        [from, to]: [u32; 2],
    ) -> Result<Option<[f32; 2]>> {
        let info = self.media_info(clip)?;
        self.check_frame(&info, at.max(to))?;
        if !(from..=to).contains(&at) {
            let e = "the frame to start from must be one of those to select on";
            return Err(Error::Invalid(e.into()));
        }
        let size = [info.width, info.height];
        let framing = self.project().clip(clip)?.framing(at, size);
        let place = place.map(|p| framing.to_source(size, p));
        let inside = |p: &[f32; 2]| p.iter().all(|v| (0.0..=1.0).contains(v));
        if place.as_ref().is_some_and(|p| !inside(p)) {
            return Err(Error::Invalid("the point is outside the picture".into()));
        }
        self.finder.face_model()?;
        Ok(place)
    }

    fn start_face(
        &mut self,
        t: Target,
        node: NodeId,
        parts: Vec<(FacePart, String)>,
        place: Option<[f32; 2]>,
        at: u32,
        [from, to]: [u32; 2],
    ) -> Result<Arc<ObjectJob>> {
        let (mask, total) = (parts[0].1.clone(), to - from + 1);
        self.start(Search::Object, t, node, mask, total, at, move |w| {
            w.follow_face(&parts, place, at, [from, to])
        })
    }

    /// Follow a node's object from a frame that has its outline to another one,
    /// in either direction. Outlines on the way are replaced.
    pub fn track_object(
        &mut self,
        t: Target,
        node: NodeId,
        from: u32,
        to: u32,
    ) -> Result<Arc<ObjectJob>> {
        let info = self.media_info(t.clip)?;
        self.check_frame(&info, from.max(to))?;
        let object = &self.project().grade(t)?.graph.corrector(node)?.object;
        let (old, network) = (&object.mask, network(object.better));
        let start = self.masks.get(t.clip, old, from);
        if start.ok_or_else(|| no_outline(from))?.coverage() == 0.0 {
            return Err(Error::Invalid(format!(
                "the object is out of sight at frame {from}"
            )));
        }
        self.finder.model(&self.engine, network)?;
        let mask = self.masks.fork(t.clip, Some(old));
        self.edit_node(t, node, None, |c| c.object.mask = mask.clone())?;
        let frames: Vec<u32> = if to >= from {
            (from + 1..=to).collect()
        } else {
            (to..from).rev().collect()
        };
        let total = frames.len() as u32;
        self.start(Search::Object, t, node, mask, total, from, move |w| {
            w.follow(network, from, &frames)
        })
    }

    /// Objects being selected or followed, and those that ended.
    pub fn object_jobs(&self) -> &[Arc<ObjectJob>] {
        &self.objects
    }

    fn check_frame(&self, info: &crispen_io::MediaInfo, frame: u32) -> Result<()> {
        if frame >= info.frames {
            return Err(not_found("frame", frame));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn start(
        &mut self,
        search: Search,
        target: Target,
        node: NodeId,
        mask: String,
        total: u32,
        at: u32,
        run: impl FnOnce(&mut Work) -> Result<()> + Send + 'static,
    ) -> Result<Arc<ObjectJob>> {
        let id = self.objects.last().map_or(1, |j| j.id + 1);
        let job = Arc::new(ObjectJob {
            id,
            search,
            target,
            node,
            total,
            done: AtomicU32::new(0),
            reached: AtomicU32::new(at),
            missed: AtomicU32::new(0),
            lost: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            state: Mutex::new(JobState::Running),
            ended: Condvar::new(),
            worker: Worker::default(),
        });
        let mut clip = self.project().clip(target.clip)?.clone();
        // None of this changes what the source shows.
        clip.sizing = Sizing::default();
        clip.stabilizer = Default::default();
        clip.versions.truncate(1);
        clip.versions[0].grade = Default::default();
        (clip.active_version, clip.group) = (0, None);
        clip.name.clear();
        clip.versions[0].name.clear();
        let mut work = Work {
            job: job.clone(),
            engine: self.engine.sibling(),
            finder: self.finder.clone(),
            project: self.snapshot(),
            masks: self.masks.clone(),
            clip: Arc::new(clip),
            mask,
        };
        let thread = std::thread::Builder::new()
            .name(format!("object {id}"))
            .spawn(move || {
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut work)));
                let state = match result {
                    _ if work.job.is_cancelled() => JobState::Cancelled,
                    Ok(Ok(())) => JobState::Done,
                    Ok(Err(e)) => JobState::Failed {
                        message: e.to_string(),
                    },
                    Err(_) => JobState::Failed {
                        message: "the search crashed".into(),
                    },
                };
                *guard(&work.job.state) = state;
                work.job.ended.notify_all();
            })
            .map_err(|e| Error::Invalid(format!("could not start the search: {e}")))?;
        job.worker.started(thread);
        self.objects.push(job.clone());
        Ok(job)
    }
}
