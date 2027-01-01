use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use crispen_core::color::hdr::{LightLevel, LightMeter, Mastering};
use crispen_core::color::{ColorSpace, OutputTransform, Transfer};
use crispen_io::{
    Audio, MediaInfo, MediaKind, PixelBuffer, SoundPart, StillFormat, VideoFormat, VideoOptions,
    VideoWriter,
};
use serde::{Deserialize, Serialize};

use crispen_core::edl;
use crispen_core::engine::plan::Eyes;
use crispen_core::yuv::YuvFormat;

use crate::burn::{BurnIn, Burner, Facts};
use crate::engine::{Arrived, Engine, FrameOptions, Pending, Rendered, fit};
use crate::project::ClipId;
use crate::session::{Session, shot};
use crate::timeline::Timeline;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExportFormat {
    Still(StillFormat),
    Video(VideoFormat),
}

impl ExportFormat {
    /// Of a clip's export: one video, or numbered pictures.
    pub fn file_name(self, stem: &str) -> String {
        match self {
            Self::Video(v) => format!("{stem}.{}", v.extension()),
            Self::Still(f) => format!("{stem}.####.{}", f.extension()),
        }
    }
}

/// A frame on its way to the encoder.
enum Ready {
    Pixels(PixelBuffer),
    /// Finished ProRes.
    Coded(Vec<u8>),
    /// The same two, still on the GPU: planes in this layout, or ProRes.
    Pending(Option<YuvFormat>, Pending),
    Arrived(Option<YuvFormat>, Arrived),
}

impl Ready {
    /// Wait for the GPU.
    fn arrive(self) -> Result<Self> {
        Ok(match self {
            Self::Pending(layout, p) => Self::Arrived(layout, p()?),
            done => done,
        })
    }

    /// Wait for the GPU and copy the frame from it.
    fn settle(self) -> Result<Self> {
        Ok(match self.arrive()? {
            Self::Arrived(Some(layout), copy) => Self::Pixels(PixelBuffer::Yuv(layout, copy()?)),
            Self::Arrived(None, copy) => Self::Coded(copy()?),
            done => done,
        })
    }
}

/// What an HDR10 video says about the light in its pictures. It always names the
/// display it was made for: the peak and primaries of the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LightInfo {
    #[default]
    Unknown,
    /// Render everything once before, to measure it.
    Measure,
    Known(LightLevel),
}

#[derive(Debug, Clone)]
pub struct ExportRequest {
    pub clip: ClipId,
    /// Clips to put behind it in the same file, each with its
    /// [`placement`](crate::Clip::placement). They are fitted into the first one's
    /// size and play at the project's frame rate, or the first one's. Clips that
    /// play at their natural speed bring their first sound track. Numbered stills
    /// count from 0.
    pub followed_by: Vec<ClipId>,
    /// A video file, or a name with `####` for one file per frame.
    pub path: PathBuf,
    pub format: ExportFormat,
    /// First and last frame, inclusive; the whole clip by default.
    pub range: Option<[u32; 2]>,
    /// Render for another display than the project's.
    pub output: Option<OutputTransform>,
    /// Largest size; smaller sources are not enlarged.
    pub fit: Option<[u32; 2]>,
    /// What to write of stereoscopic shots.
    pub eyes: Eyes,
    /// For PQ videos in H.265 and ProRes 422 HQ.
    pub light: LightInfo,
    /// Text and a picture on top of every frame.
    pub burn_in: BurnIn,
    pub overwrite: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "state")]
pub enum JobState {
    /// Behind other exports, which run one after another.
    Waiting,
    Running,
    Done,
    Cancelled,
    Failed {
        message: String,
    },
}

impl JobState {
    /// Whether it still has work to do.
    pub fn is_open(&self) -> bool {
        matches!(self, Self::Waiting | Self::Running)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExportStatus {
    pub id: u32,
    pub path: PathBuf,
    pub done: u32,
    pub total: u32,
    /// The light in the pictures of an HDR10 video, once it is known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub light: Option<LightLevel>,
    #[serde(flatten)]
    pub state: JobState,
}

/// The thread of a background job.
#[derive(Debug, Default)]
pub(crate) struct Worker(Mutex<Option<std::thread::JoinHandle<()>>>);

impl Worker {
    pub fn started(&self, thread: std::thread::JoinHandle<()>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
    }

    /// Wait until the thread is gone. A job counts as done a little earlier,
    /// while it still holds GPU objects.
    pub fn join(&self) {
        let thread = self.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(t) = thread {
            let _ = t.join();
        }
    }
}

/// Of an export's first frame: as in the source, so that an editing program can put the
/// shot in its place, or the usual start of a film.
fn timecode(info: &MediaInfo, first: u32, joined: bool) -> Option<String> {
    if joined {
        return Some("01:00:00:00".into());
    }
    let start = info.timecode.as_deref()?;
    let n = edl::frames_at(start, info.fps)? + first;
    edl::timecode(n, info.fps, start.contains(';'))
}

/// A render running on its own thread. It ends early with [`ExportJob::cancel`],
/// or when its session is dropped.
#[derive(Debug)]
pub struct ExportJob {
    pub id: u32,
    pub(crate) path: PathBuf,
    total: u32,
    done: AtomicU32,
    light: Mutex<Option<LightLevel>>,
    cancelled: AtomicBool,
    state: Mutex<JobState>,
    pub(crate) worker: Worker,
}

impl ExportJob {
    pub(crate) fn start(
        id: u32,
        r: ExportRequest,
        info: MediaInfo,
        s: &mut Session,
        before: Option<Arc<Self>>,
    ) -> Result<Arc<Self>> {
        let joined = !r.followed_by.is_empty();
        if joined && r.range.is_some() {
            let e = "a range applies to a single clip; trim the clips instead";
            return Err(Error::Invalid(e.into()));
        }
        let mut timeline = Timeline::default();
        let mut sound = Vec::new();
        let fps = match s.project().frame_rate {
            Some(rate) if joined => rate,
            _ => info.fps,
        };
        if joined {
            for clip in std::iter::once(&r.clip).chain(&r.followed_by) {
                let own = s.media_info(*clip)?;
                let c = s.project().clip(*clip)?;
                timeline.push(*clip, c.span(own.frames), own.frames, c.placement);
                sound.push(own);
            }
        }
        let sound = joined.then(|| Sound {
            parts: sounds(&timeline, &sound, fps),
            seconds: timeline.length as f64 / fps,
        });
        let [first, last] = match r.range {
            _ if joined => [0, timeline.length - 1],
            Some(range) => range,
            None => s.project().clip(r.clip)?.span(info.frames),
        };
        if first > last || (!joined && last >= info.frames) {
            return Err(Error::Invalid(format!(
                "the range must lie within 0 to {}",
                info.frames - 1
            )));
        }
        let mut about = HashMap::new();
        for clip in std::iter::once(&r.clip).chain(&r.followed_by) {
            let own = s.media_info(*clip)?;
            let name = s.project().clip(*clip)?.name.clone();
            about.insert(*clip, (name, own.timecode, own.fps));
        }
        let space = r.output.as_ref().unwrap_or(&s.project().color.output).space;
        let total = last - first + 1;
        let output = r.output.clone();
        let output = output.unwrap_or_else(|| s.project().color.output.clone());
        if r.light != LightInfo::Unknown {
            use VideoFormat::{H265, ProRes422Hq};
            let carries = matches!(r.format, ExportFormat::Video(H265 | ProRes422Hq));
            if !carries || space.transfer != Transfer::Pq {
                let e = "only PQ videos in H.265 and ProRes 422 HQ hold light levels";
                return Err(Error::Invalid(e.into()));
            }
        }
        let measure = r.light == LightInfo::Measure;
        let burner = match r.burn_in.is_empty() {
            true => None,
            false => Some(RefCell::new(Burner::new(r.burn_in.clone(), space)?)),
        };
        s.guard_export(&r.path, r.format, [first, last], r.overwrite)?;
        let job = Arc::new(Self {
            id,
            path: r.path.clone(),
            total: if measure { total * 2 } else { total },
            done: AtomicU32::new(0),
            light: Mutex::new(match r.light {
                LightInfo::Known(l) => Some(l),
                _ => None,
            }),
            cancelled: AtomicBool::new(false),
            state: Mutex::new(match before {
                Some(_) => JobState::Waiting,
                None => JobState::Running,
            }),
            worker: Worker::default(),
        });
        let (handle, engine) = (job.clone(), s.engine.sibling());
        let (project, luts, masks) = s.parts();
        let thread = std::thread::Builder::new()
            .name(format!("export {id}"))
            .spawn(move || {
                if let Some(before) = before {
                    before.worker.join();
                }
                if !handle.begin() {
                    return;
                }
                let mut engine = engine;
                let encoder = engine.sibling();
                let size = [info.width, info.height];
                let canvas = joined.then(|| r.fit.map_or(size, |f| fit(size, f)));
                let bits = match r.format {
                    ExportFormat::Still(s) => s.bits(),
                    ExportFormat::Video(_) => 16,
                };
                let layout = match r.format {
                    ExportFormat::Video(v) => v.layout(space),
                    ExportFormat::Still(_) => None,
                };
                let coded = match r.format {
                    ExportFormat::Video(v) => v.prores(space),
                    ExportFormat::Still(_) => None,
                };
                let colors = crispen_io::code_points(space);
                // Whether the last frame has its text already.
                let drawn = Cell::new(false);
                // What burned-in text tells about a frame of the export, and where it is from.
                let facts = |f: u32, source: Option<(ClipId, u32)>| {
                    let film = (f - first, fps);
                    let known = source.and_then(|(clip, at)| Some((about.get(&clip)?, at)));
                    match known {
                        Some(((clip, start, fps), frame)) => Facts {
                            clip,
                            frame,
                            start: start.as_deref(),
                            fps: *fps,
                            film,
                        },
                        // Between two clips.
                        None => Facts {
                            fps,
                            film,
                            ..Facts::default()
                        },
                    }
                };
                // Pictures that are mixed with others stay RGBA, and get their text later.
                #[cfg_attr(not(feature = "gpu"), expect(unused_variables))]
                let mut render = |f: u32, clip, at, mixed: bool| {
                    let o = FrameOptions {
                        eyes: r.eyes,
                        fit: r.fit,
                        canvas,
                        output: r.output.clone(),
                        ..Default::default()
                    };
                    let out = engine.render(&shot(&project, &luts, &masks, clip, at)?, &o)?;
                    #[cfg(feature = "gpu")]
                    let out = match burner.as_ref().filter(|_| !mixed) {
                        Some(b) => {
                            let mut b = b.borrow_mut();
                            let mut all = b.patches(out.size(), &facts(f, Some((clip, at))));
                            let laid = engine.lay_over(&out, &mut all, bits < 32)?;
                            drawn.set(laid.is_some());
                            laid.unwrap_or(out)
                        }
                        None => out,
                    };
                    if let Some(l) = coded.as_ref().filter(|_| !mixed)
                        && let Some(code) = engine.start_prores(&out, l, colors)?
                    {
                        return Ok::<_, Error>((out.size(), Ready::Pending(None, code)));
                    }
                    if let Some(l) = layout.as_ref().filter(|_| !mixed)
                        && let Some(planes) = engine.start_yuv(&out, l)?
                    {
                        return Ok((out.size(), Ready::Pending(Some(*l), planes)));
                    }
                    let px = pixels(&engine, &out, bits)?;
                    Ok((out.size(), Ready::Pixels(px)))
                };
                // `plain` frames are pixels, to be looked at.
                let mut frame = |f: u32, plain: bool| {
                    drawn.set(false);
                    let (size, mut picture, source) = match canvas {
                        None => {
                            let (size, picture) = render(f, r.clip, f, plain)?;
                            (size, picture, Some((r.clip, f)))
                        }
                        Some(size) => {
                            let now = timeline.at(f);
                            let mixed = plain || now.under.is_some();
                            let mut show = |source: Option<(ClipId, u32)>| match source {
                                Some((clip, at)) => Ok::<_, Error>(render(f, clip, at, mixed)?.1),
                                None => Ok(Ready::Pixels(black(size, bits))),
                            };
                            let mut picture = show(now.picture)?;
                            if let Some((under, part)) = now.under
                                && let (Ready::Pixels(over), Ready::Pixels(under)) =
                                    (&mut picture, &show(under)?)
                            {
                                dissolve(over, under, part);
                            }
                            (size, picture, now.picture)
                        }
                    };
                    if let (Some(b), Ready::Pixels(pixels)) = (&burner, &mut picture)
                        && !drawn.get()
                    {
                        b.borrow_mut().draw(pixels, size, &facts(f, source));
                    }
                    if !plain
                        && let (Some(l), Ready::Pixels(PixelBuffer::U16(pixels))) =
                            (&coded, &picture)
                        && let Some(code) = encoder.encode_pixels(size, pixels, l, colors)?
                    {
                        picture = Ready::Coded(code);
                    }
                    Ok((size, picture))
                };
                let info = MediaInfo { fps, ..info };
                let range = first..=last;
                let measured = match measure {
                    true => handle.measure(range.clone(), &mut |f| frame(f, true)),
                    false => Ok(()),
                };
                let result = measured.and_then(|()| {
                    let light = *handle.light.lock().unwrap_or_else(|e| e.into_inner());
                    let looks = Looks {
                        space,
                        mastering: Mastering::of(&output, light),
                    };
                    let mut frame = |f| frame(f, false);
                    handle.run(&r, &info, sound.as_ref(), looks, range, &mut frame)
                });
                let state = match result {
                    _ if handle.cancelled.load(Ordering::Relaxed) => JobState::Cancelled,
                    Ok(()) => JobState::Done,
                    Err(e) => JobState::Failed {
                        message: e.to_string(),
                    },
                };
                *handle.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
            })
            .map_err(|e| Error::Invalid(format!("could not start the export: {e}")))?;
        job.worker.started(thread);
        Ok(job)
    }

    /// Render every frame to find the light in them.
    fn measure(
        &self,
        range: std::ops::RangeInclusive<u32>,
        frame: &mut dyn FnMut(u32) -> Result<([u32; 2], Ready)>,
    ) -> Result<()> {
        let mut meter = LightMeter::default();
        for f in range {
            if self.cancelled.load(Ordering::Relaxed) {
                return Ok(());
            }
            if let (_, Ready::Pixels(PixelBuffer::U16(pixels))) = frame(f)? {
                meter.add(&pixels);
            }
            self.done.fetch_add(1, Ordering::Relaxed);
        }
        *self.light.lock().unwrap_or_else(|e| e.into_inner()) = Some(meter.level());
        Ok(())
    }

    /// Render on this thread while another one encodes.
    fn run(
        &self,
        r: &ExportRequest,
        info: &MediaInfo,
        sound: Option<&Sound>,
        looks: Looks,
        range: std::ops::RangeInclusive<u32>,
        frame: &mut dyn FnMut(u32) -> Result<([u32; 2], Ready)>,
    ) -> Result<()> {
        let first = *range.start();
        let seconds = (range.end() - first + 1) as f64 / info.fps;
        let (tx, rx) = mpsc::sync_channel::<(u32, [u32; 2], Ready)>(3);
        std::thread::scope(|threads| {
            let encoder = threads.spawn(move || -> Result<()> {
                let mut video = None;
                while let Ok((f, [width, height], px)) = rx.recv() {
                    match (r.format, px.settle()?) {
                        (ExportFormat::Still(format), Ready::Pixels(px)) => {
                            crispen_io::save(
                                &numbered(&r.path, f),
                                format,
                                width,
                                height,
                                &px,
                                looks.space,
                            )?;
                        }
                        (ExportFormat::Video(format), px) => {
                            if video.is_none() {
                                let start = first as f64 / info.fps;
                                let audio = match sound {
                                    Some(s) => Some(Audio::Mix(&s.parts, s.seconds)),
                                    None => (info.kind == MediaKind::Video)
                                        .then_some(Audio::File(&info.path, start, seconds)),
                                };
                                let o = VideoOptions {
                                    format,
                                    width,
                                    height,
                                    fps: info.fps,
                                    space: looks.space,
                                    audio,
                                    timecode: timecode(info, first, sound.is_some()),
                                    mastering: looks.mastering,
                                    coded: matches!(px, Ready::Coded(_)),
                                };
                                video = Some(VideoWriter::create(&r.path, &o)?);
                            }
                            let video = video.as_mut().expect("just created");
                            match px {
                                Ready::Coded(frame) => video.write_coded(&frame)?,
                                Ready::Pixels(PixelBuffer::U16(px)) => {
                                    video.write(px.as_flattened())?
                                }
                                Ready::Pixels(PixelBuffer::Yuv(layout, planes)) => {
                                    video.write_planes(&layout, planes)?
                                }
                                _ => unreachable!("video frames are read back as 16 bit"),
                            }
                        }
                        _ => unreachable!("only video is coded on the way"),
                    }
                    self.done.fetch_add(1, Ordering::Relaxed);
                }
                // A cancelled video is discarded with its writer.
                match video {
                    Some(v) if !self.cancelled.load(Ordering::Relaxed) => Ok(v.finish()?),
                    _ => Ok(()),
                }
            });
            let mut failure = None;
            // Waits on the GPU only once the next frame has started there, so it
            // always has work.
            let mut started = None;
            for f in range.map(Some).chain([None]) {
                if self.cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let next = f.map(|f| frame(f).map(|(size, px)| (f, size, px)));
                let ready = next.transpose().and_then(|next| {
                    let last = std::mem::replace(&mut started, next);
                    last.map(|(f, size, px)| Ok((f, size, px.arrive()?)))
                        .transpose()
                });
                match ready {
                    // The encoder only hangs up after an error of its own.
                    Ok(Some(ready)) => {
                        if tx.send(ready).is_err() {
                            break;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        // Stops the encoder from finishing a short file.
                        self.cancelled.store(true, Ordering::Relaxed);
                        failure = Some(e);
                        break;
                    }
                }
            }
            drop(tx);
            let encoded = encoder
                .join()
                .unwrap_or_else(|_| Err(Error::Invalid("the encoder crashed".into())));
            if let Some(e) = failure {
                self.cancelled.store(false, Ordering::Relaxed);
                return Err(e);
            }
            encoded
        })
    }

    /// Its turn has come, unless it was cancelled before.
    fn begin(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if *state == JobState::Waiting {
            *state = JobState::Running;
        }
        *state == JobState::Running
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if *state == JobState::Waiting {
            *state = JobState::Cancelled;
        }
    }

    pub(crate) fn is_open(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.is_open()
    }

    pub fn status(&self) -> ExportStatus {
        ExportStatus {
            id: self.id,
            path: self.path.clone(),
            done: self.done.load(Ordering::Relaxed),
            total: self.total,
            light: *self.light.lock().unwrap_or_else(|e| e.into_inner()),
            state: self.state.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }
}

/// How a file describes its pictures.
#[derive(Clone, Copy)]
struct Looks {
    space: ColorSpace,
    mastering: Option<Mastering>,
}

/// The sound of a joined export.
struct Sound {
    parts: Vec<SoundPart>,
    seconds: f64,
}

/// `infos` describe the media of the timeline's parts.
fn sounds(timeline: &Timeline, infos: &[MediaInfo], fps: f64) -> Vec<SoundPart> {
    let seconds = |frames: u32| frames as f64 / fps;
    let mut parts = Vec::new();
    for (i, (p, info)) in timeline.parts.iter().zip(infos).enumerate() {
        let natural = p.placement.speed * fps / info.fps;
        if info.kind != MediaKind::Video || (natural - 1.0).abs() > 0.005 {
            continue;
        }
        let tail = p.tail(timeline.parts.get(i + 1));
        parts.push(SoundPart {
            path: info.path.clone(),
            from: p.range[0] as f64 / info.fps,
            at: seconds(p.start),
            length: seconds(p.length + tail),
            fades: [p.placement.dissolve.min(p.length), tail].map(seconds),
        });
    }
    parts
}

fn black([w, h]: [u32; 2], bits: u32) -> PixelBuffer {
    let n = w as usize * h as usize;
    match bits {
        8 => PixelBuffer::U8(vec![[0, 0, 0, u8::MAX]; n]),
        16 => PixelBuffer::U16(vec![[0, 0, 0, u16::MAX]; n]),
        _ => PixelBuffer::F32(vec![[0.0, 0.0, 0.0, 1.0]; n]),
    }
}

/// Let `part` of `under` show through a picture of the same kind and size.
fn dissolve(picture: &mut PixelBuffer, under: &PixelBuffer, part: f32) {
    let mix = |a: f32, b: f32| a + (b - a) * part;
    match (picture, under) {
        (PixelBuffer::U8(a), PixelBuffer::U8(b)) => {
            let all = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
            all.for_each(|(a, b)| *a = mix(*a as f32, *b as f32).round() as u8);
        }
        (PixelBuffer::U16(a), PixelBuffer::U16(b)) => {
            let all = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
            all.for_each(|(a, b)| *a = mix(*a as f32, *b as f32).round() as u16);
        }
        (PixelBuffer::F32(a), PixelBuffer::F32(b)) => {
            let all = a.as_flattened_mut().iter_mut().zip(b.as_flattened());
            all.for_each(|(a, b)| *a = mix(*a, *b));
        }
        _ => unreachable!("both were read back alike"),
    }
}

/// Replace a run of `#` in the file name with the frame number.
pub(crate) fn numbered(path: &Path, frame: u32) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let Some(start) = name.find('#') else {
        return path.to_owned();
    };
    let digits = name[start..].chars().take_while(|c| *c == '#').count();
    path.with_file_name(format!(
        "{}{frame:0digits$}{}",
        &name[..start],
        &name[start + digits..]
    ))
}

/// Numbers as pixels, without a copy where the memory allows.
fn grouped<T: bytemuck::Pod>(v: Vec<T>) -> Vec<[T; 4]> {
    bytemuck::allocation::try_cast_vec(v).unwrap_or_else(|(_, v)| v.as_chunks::<4>().0.to_vec())
}

fn pixels(engine: &Engine, out: &Rendered, bits: u32) -> Result<PixelBuffer> {
    Ok(match bits {
        8 => PixelBuffer::U8(grouped(engine.read_rgba8(out)?)),
        16 => PixelBuffer::U16(grouped(engine.read_rgba16(out)?)),
        _ => PixelBuffer::F32(Arc::unwrap_or_clone(engine.read(out)?).pixels),
    })
}

pub(crate) fn write_still(
    engine: &Engine,
    out: &Rendered,
    path: &Path,
    format: StillFormat,
    space: ColorSpace,
) -> Result<()> {
    let [width, height] = out.size();
    let px = pixels(engine, out, format.bits())?;
    Ok(crispen_io::save(path, format, width, height, &px, space)?)
}
