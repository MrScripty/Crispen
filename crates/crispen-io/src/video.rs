use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use crispen_core::color::hdr::Mastering;
use crispen_core::color::{ColorSpace, Gamut, Transfer};
use crispen_core::spare;
use crispen_core::yuv::YuvFormat;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::hdr;
use crate::mov::{Fragments, Frames, Groups, rate};
use crate::nvdec::{Decoder, Kind};
use crate::nvenc::{self, Codec};
use crate::running::{POOL, Slot};
use crate::sound::{self, SoundPart};
use crate::split::{self, LANES, Split};
use crate::still::partial_path;
use crate::{IoError, Picture, PixelBuffer, decode_error, encode_error, file_error};

pub(crate) fn tool(program: &'static str, variable: &'static str) -> Command {
    let mut c = Command::new(std::env::var_os(variable).unwrap_or_else(|| program.into()));
    c.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    c
}

pub(crate) fn ffmpeg() -> Command {
    let mut c = tool("ffmpeg", "CRISPEN_FFMPEG");
    c.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
    c
}

/// Whether video files can be read and written on this machine.
pub fn ffmpeg_available() -> bool {
    let works = |mut c: Command| c.arg("-version").output().is_ok_and(|o| o.status.success());
    works(tool("ffmpeg", "CRISPEN_FFMPEG")) && works(tool("ffprobe", "CRISPEN_FFPROBE"))
}

/// Local files only: a container must not make FFmpeg open anything else.
pub(crate) fn local(path: &Path) -> std::ffi::OsString {
    let mut s = std::ffi::OsString::from("file:");
    s.push(std::path::absolute(path).unwrap_or_else(|_| path.to_owned()));
    s
}

#[derive(Debug, Clone)]
pub(crate) struct Probe {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: f64,
    times: Times,
    pub timecode: Option<String>,
    pub codec: String,
    pub bits: u32,
    pub space: ColorSpace,
    /// Set when the planes can be converted as they are.
    layout: Option<YuvFormat>,
    /// How other planes are laid out once FFmpeg has unpacked them, turned them and
    /// put alpha behind them. `None` for RGB.
    unpacked: Option<YuvFormat>,
    /// What the planes of the colors in a ProRes frame mean.
    prores: Option<YuvFormat>,
}

/// When the frames of a file are shown.
#[derive(Debug, Clone, Copy)]
struct Times {
    /// The time in the file that belongs to its first frame.
    start: f64,
    /// Every frame lasts equally long. If not, frames are repeated or left out so
    /// that they do.
    even: bool,
    /// Seconds to go back from a place to be sure of a complete frame, for files that
    /// do not tell where those are.
    back: f64,
}

/// Ask `ffprobe` about a file.
pub(crate) fn describe(path: &Path, arguments: &[&str]) -> Result<serde_json::Value, IoError> {
    let out = tool("ffprobe", "CRISPEN_FFPROBE")
        .args(["-v", "error", "-protocol_whitelist", "file"])
        .args(arguments)
        .args(["-of", "json", "-i"])
        .arg(local(path))
        .output()
        .map_err(|_| IoError::MissingTool("ffprobe", "CRISPEN_FFPROBE"))?;
    if !out.status.success() {
        return Err(decode_error(
            path,
            String::from_utf8_lossy(&out.stderr).trim(),
        ));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| decode_error(path, e))
}

/// Times of the frames in a part of a file that can be shown, and whether each needs
/// no others. `part` is in the words of `ffprobe`.
fn frame_times(path: &Path, part: &str) -> Result<Vec<(f64, bool)>, IoError> {
    let wanted = "packet=pts_time,flags";
    let arguments = ["-select_streams", "v:0", "-read_intervals", part];
    let json = describe(path, &[&arguments[..], &["-show_entries", wanted]].concat())?;
    let packets = json["packets"].as_array().map_or(&[][..], |p| p);
    let frame = |p: &serde_json::Value| {
        let flags = p["flags"].as_str()?;
        let time = p["pts_time"].as_str()?.parse().ok()?;
        (!flags.contains('D')).then_some((time, flags.contains('K')))
    };
    Ok(packets.iter().filter_map(frame).collect())
}

/// The longest time between two frames that need no others, in seconds, near the
/// beginning of a file.
fn longest_group(path: &Path) -> Result<f64, IoError> {
    const LOOK: f64 = 15.0;
    let frames = frame_times(path, &format!("%+{LOOK}"))?;
    let keys: Vec<f64> = frames.iter().filter(|f| f.1).map(|f| f.0).collect();
    let longest = keys.windows(2).map(|k| k[1] - k[0]).fold(0.0, f64::max);
    Ok(if longest > 0.0 { longest } else { LOOK })
}

pub(crate) fn probe(path: &Path) -> Result<Probe, IoError> {
    let json = describe(
        path,
        &[
            &["-select_streams", "v:0", "-show_streams", "-show_format"][..],
            // Enough to see how the file begins.
            &["-show_packets", "-read_intervals", "%+#64"],
        ]
        .concat(),
    )?;
    let s = &json["streams"][0];
    let text = |k: &str| s[k].as_str().unwrap_or("");
    let ratio = |k: &str| {
        let (a, b) = text(k).split_once('/')?;
        let v = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    };
    let size = |k: &str| {
        s[k].as_u64()
            .filter(|v| (1..=1 << 16).contains(v))
            .map(|v| v as u32)
    };
    let (Some(mut width), Some(mut height)) = (size("width"), size("height")) else {
        return Err(decode_error(path, "the file has no video stream"));
    };
    let turned = s["side_data_list"].as_array().is_some_and(|l| {
        l.iter().any(|d| {
            d["rotation"]
                .as_f64()
                .is_some_and(|r| (r.abs() - 90.0).abs() < 1.0)
        })
    });
    if turned {
        (width, height) = (height, width);
    }
    let (mean, finest) = (ratio("avg_frame_rate"), ratio("r_frame_rate"));
    let (fps, mut even) = steady_rate(mean, finest);
    // A part cut out of a longer file without encoding it again. It begins with frames
    // that are not shown, and lacks some at its end.
    let cut = json["packets"].as_array().is_some_and(|all| {
        let hidden = |p: &serde_json::Value| Some(p["flags"].as_str()?.contains('D'));
        all.iter().any(|p| hidden(p) == Some(true))
    });
    let seconds = text("duration")
        .parse::<f64>()
        .ok()
        .or_else(|| clock(s["tags"]["DURATION"].as_str()?))
        .or_else(|| json["format"]["duration"].as_str()?.parse().ok());
    let start = text("start_time").parse().unwrap_or(0.0);
    let length = seconds.map(|d| d * fps);
    let slots = length.map(|d| d.round() as u32);
    let listed = text("nb_frames").parse::<u32>().ok();
    let frames = match (even, listed, slots) {
        // Either the file leaves out some of its frames, or the length is wrong.
        (true, Some(n), _) if cut || length.is_some_and(|l| (l - n as f64).abs() > 0.1) => {
            let end = start + seconds.unwrap_or(0.0);
            let last = frame_times(path, &format!("{:.3}%", (end - 1.0).max(0.0)))?;
            let last = last.iter().map(|f| f.0).reduce(f64::max);
            let shown = last.map_or(n, |t| ((t - start) * fps).round() as u32 + 1);
            even = !cut && shown <= n;
            shown
        }
        (true, Some(n), _) => n,
        // The last frame of some files has hardly any length.
        (false, Some(n), Some(m)) if mean > Some(fps) => n.max(m),
        (_, n, m) => m.or(n).unwrap_or(1),
    }
    .max(1);
    let container = json["format"]["format_name"].as_str().unwrap_or("");
    let times = Times {
        start,
        even,
        back: match container {
            "mpegts" | "mpeg" => longest_group(path)? * 1.5 + 1.0,
            _ => 0.0,
        },
    };
    let timecode = [&s["tags"], &json["format"]["tags"]]
        .into_iter()
        .find_map(|t| Some(t["timecode"].as_str()?.to_owned()));
    let notes = crate::camera::read(path);
    let format = text("pix_fmt");
    let bits = [("16", 16), ("14", 14), ("12", 12), ("10", 10)]
        .into_iter()
        .find(|(t, _)| format.trim_end_matches(['l', 'b', 'e']).ends_with(t))
        .map_or(8, |(_, b)| b);
    let gamut = match text("color_primaries") {
        "bt2020" => Gamut::Rec2020,
        "smpte432" => Gamut::P3D65,
        _ => Gamut::Rec709,
    };
    let transfer = match text("color_transfer") {
        "smpte2084" => Transfer::Pq,
        "arib-std-b67" => Transfer::Hlg,
        "iec61966-2-1" => Transfer::Srgb,
        "linear" => Transfer::Linear,
        _ => Transfer::Gamma24,
    };
    let matrix = match text("color_space") {
        "bt2020nc" | "bt2020c" => "bt2020",
        "smpte170m" | "bt470bg" => "smpte170m",
        "bt709" => "bt709",
        // Untagged standard definition predates Rec.709.
        _ if height <= 576 && width <= 1024 => "smpte170m",
        _ => "bt709",
    };
    // FFmpeg turns rotated video itself, which changes the planes.
    let planes = YuvFormat::parse(
        &format.replacen("yuva", "yuv", 1),
        text("color_range"),
        text("chroma_location"),
        weights(matrix),
    )
    .filter(|_| !turned);
    let layout = planes.filter(|_| !format.starts_with("yuva"));
    let prores = planes.filter(|_| text("codec_name") == "prores");
    const YUV: [&str; 11] = [
        "yuv", "nv", "p0", "p2", "p4", "uyvy", "yuyv", "y2", "ayuv", "vuy", "xv",
    ];
    let unpacked = YUV
        .iter()
        .any(|n| format.starts_with(n))
        .then(|| {
            let jpeg = format.starts_with("yuvj");
            let range = if jpeg { "pc" } else { text("color_range") };
            YuvFormat::parse("yuv444p16le", range, "", weights(matrix))
        })
        .flatten();
    Ok(Probe {
        layout,
        unpacked,
        prores,
        width,
        height,
        frames,
        fps,
        times,
        timecode: timecode.or(notes.timecode),
        bits,
        codec: text("codec_name").to_owned(),
        space: notes.space.unwrap_or(ColorSpace { gamut, transfer }),
    })
}

/// Seconds from hours, minutes and seconds with colons between them.
fn clock(text: &str) -> Option<f64> {
    text.split(':').try_fold(0.0, |sum, part| {
        Some(sum * 60.0 + part.trim().parse::<f64>().ok()?)
    })
}

/// The frame rate to show a file at, and whether all of its frames follow it, from
/// their mean rate and the coarsest one that would meet the time of every frame.
fn steady_rate(mean: Option<f64>, finest: Option<f64>) -> (f64, bool) {
    let near = |a: f64, b: f64, by: f64| (a / b - 1.0).abs() < by;
    match (mean, finest) {
        (Some(mean), Some(finest)) if !near(mean, finest, 1e-3) => {
            const USUAL: [f64; 9] = [24.0, 25.0, 30.0, 48.0, 50.0, 60.0, 100.0, 120.0, 240.0];
            // Frames that are missing here and there lower the mean.
            let rate = if near(mean, finest, 0.2) {
                finest
            } else {
                let usual = USUAL.iter().flat_map(|r| [*r, r / 1.001]);
                let close = |r: &f64| (mean - r).abs();
                usual
                    .filter(|r| near(mean, *r, 0.05))
                    .min_by(|a, b| close(a).total_cmp(&close(b)))
                    .unwrap_or(mean)
            };
            (rate, false)
        }
        (mean, finest) => (mean.or(finest).unwrap_or(24.0), true),
    }
}

/// FFmpeg's names for the primaries and matrix of a video in this gamut.
fn tags(gamut: Gamut) -> (&'static str, &'static str) {
    match gamut {
        Gamut::Rec2020 => ("bt2020", "bt2020nc"),
        Gamut::P3D65 => ("smpte432", "bt709"),
        _ => ("bt709", "bt709"),
    }
}

fn transfer_tag(transfer: Transfer) -> &'static str {
    match transfer {
        Transfer::Pq => "smpte2084",
        Transfer::Hlg => "arib-std-b67",
        Transfer::Srgb => "iec61966-2-1",
        _ => "bt709",
    }
}

/// The numbers (ITU-T H.273) that name the primaries, transfer function and
/// matrix of a video written here.
pub fn code_points(space: ColorSpace) -> [u8; 3] {
    let number = |tag| match tag {
        "bt2020" | "bt2020nc" => 9,
        "smpte432" => 12,
        "iec61966-2-1" => 13,
        "smpte2084" => 16,
        "arib-std-b67" => 18,
        _ => 1,
    };
    let (primaries, matrix) = tags(space.gamut);
    [primaries, transfer_tag(space.transfer), matrix].map(number)
}

/// How much red and blue contribute to luma.
fn weights(matrix: &str) -> [f32; 2] {
    match matrix {
        "bt2020" | "bt2020nc" => [0.2627, 0.0593],
        "smpte170m" => [0.299, 0.114],
        _ => [0.2126, 0.0722],
    }
}

/// Kills FFmpeg when dropped, so abandoned readers do not linger.
pub(crate) struct Process {
    pub child: Child,
    messages: Option<JoinHandle<String>>,
}

impl Process {
    pub fn spawn(mut command: Command) -> Result<Self, IoError> {
        let mut child = command
            .spawn()
            .map_err(|_| IoError::MissingTool("ffmpeg", "CRISPEN_FFMPEG"))?;
        let mut stderr = child.stderr.take().expect("stderr is piped");
        // Drained on its own thread so a chatty decoder cannot block the pipe.
        let messages = std::thread::spawn(move || {
            let mut kept = Vec::new();
            let mut chunk = [0; 4096];
            while let Ok(n @ 1..) = stderr.read(&mut chunk) {
                if kept.len() < 4096 {
                    kept.extend_from_slice(&chunk[..n]);
                }
            }
            String::from_utf8_lossy(&kept).trim().to_owned()
        });
        Ok(Self {
            child,
            messages: Some(messages),
        })
    }

    pub fn message(&mut self) -> String {
        let text = self
            .messages
            .take()
            .and_then(|m| m.join().ok())
            .unwrap_or_default();
        if text.is_empty() {
            "FFmpeg stopped unexpectedly".into()
        } else {
            text
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// FFmpeg's decoders that run on the graphics card. Each takes up to a gigabyte of its
/// memory there, so the others run on the processor.
static ON_CARD: AtomicUsize = AtomicUsize::new(0);
const MOST_ON_CARD: usize = 2;

/// Pictures with more pixels are decoded on the graphics card. For others the processor
/// is quick enough, and quicker to start.
const LARGE: u32 = 1920 * 1088;

/// Whether the card has decoded anything yet, and how many files it could not decode
/// before. After some of them, it is not asked any more.
static WORKS: AtomicBool = AtomicBool::new(false);
static MISSES: AtomicUsize = AtomicUsize::new(0);
const MOST_MISSES: usize = 3;

/// A place on the graphics card, given back when dropped.
struct Place;

impl Place {
    fn take() -> Option<Self> {
        // Counted first, and given back if there were too many.
        let taken = ON_CARD.fetch_add(1, Relaxed) < MOST_ON_CARD;
        let place = Self;
        taken.then_some(place)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        ON_CARD.fetch_sub(1, Relaxed);
    }
}

/// Frames decoded ahead of the one being shown.
const AHEAD: usize = 4;

/// A decoded frame.
struct Kept {
    frame: u32,
    layout: Option<YuvFormat>,
    bytes: Vec<u8>,
}

/// A running decoder. A thread keeps the next frames ready.
struct Stream {
    /// Closes when the video ends or fails.
    frames: Option<Receiver<Vec<u8>>>,
    source: Source,
    next: u32,
    /// Of the frames that come from it.
    layout: Option<YuvFormat>,
    /// Frames that are not read from it any more, in their order, for reading backward.
    behind: Vec<Kept>,
}

enum Source {
    FFmpeg {
        process: Process,
        thread: Option<JoinHandle<()>>,
        /// Set if it runs on the graphics card.
        place: Option<Place>,
    },
    Card {
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<Direct>>,
    },
}

/// A decoder of the graphics card without FFmpeg, and the file it reads.
struct Direct {
    decoder: Decoder,
    file: Groups,
}

impl Direct {
    /// Send the frames from this one on until nobody wants more or something is wrong.
    fn run(&mut self, first: u32, frames: &SyncSender<Vec<u8>>, stop: &AtomicBool) {
        let count = self.file.len();
        let begin = self.file.start(first);
        let mut data = Vec::new();
        self.decoder.restart(first);
        for coded in begin..count {
            // Shown before the key frame, these may need some from before it.
            let early = self.file.shows(coded) < self.file.shows(begin);
            if early && first >= self.file.shows(begin) {
                continue;
            }
            if stop.load(Relaxed) || self.file.read(coded, coded == begin, &mut data).is_none() {
                return;
            }
            self.decoder.feed(&data, self.file.shows(coded));
            if !self.send(frames) {
                return;
            }
        }
        self.decoder.finish();
        self.send(frames);
    }

    fn send(&mut self, frames: &SyncSender<Vec<u8>>) -> bool {
        loop {
            match self.decoder.next() {
                Ok(Some(frame)) => {
                    if frames.send(frame).is_err() {
                        return false;
                    }
                }
                Ok(None) => return true,
                Err(_) => return false,
            }
        }
    }
}

impl Stream {
    fn start(
        command: Command,
        size: usize,
        next: u32,
        ahead: usize,
        layout: Option<YuvFormat>,
        place: Option<Place>,
    ) -> Result<Self, IoError> {
        let mut process = Process::spawn(command)?;
        let mut out = process.child.stdout.take().expect("stdout is piped");
        let (send, frames) = sync_channel(ahead);
        let thread = std::thread::spawn(move || {
            loop {
                let mut frame = spare::take(size);
                if out.read_exact(&mut frame).is_err() || send.send(frame).is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            frames: Some(frames),
            source: Source::FFmpeg {
                process,
                thread: Some(thread),
                place,
            },
            next,
            layout,
            behind: Vec::new(),
        })
    }

    fn on_card(mut card: Direct, next: u32, ahead: usize, layout: YuvFormat) -> Self {
        let (send, frames) = sync_channel(ahead);
        let stop = Arc::new(AtomicBool::new(false));
        let told = stop.clone();
        let thread = std::thread::spawn(move || {
            card.run(next, &send, &told);
            card
        });
        Self {
            frames: Some(frames),
            source: Source::Card {
                stop,
                thread: Some(thread),
            },
            next,
            layout: Some(layout),
            behind: Vec::new(),
        }
    }

    fn take(&mut self) -> Option<Vec<u8>> {
        let frame = self.frames.as_ref()?.recv().ok()?;
        self.next += 1;
        Some(frame)
    }

    /// End it, but keep a decoder that can go on elsewhere in the file.
    fn into_card(mut self) -> Option<Direct> {
        self.frames = None;
        match &mut self.source {
            Source::FFmpeg { .. } => None,
            Source::Card { stop, thread } => {
                stop.store(true, Relaxed);
                thread.take()?.join().ok()
            }
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Both ends must go before the thread can be sure to finish.
        match &mut self.source {
            Source::FFmpeg {
                process, thread, ..
            } => {
                let _ = process.child.kill();
                self.frames = None;
                if let Some(t) = thread.take() {
                    let _ = t.join();
                }
            }
            // Nobody waits for it, since the card takes its time to free a decoder.
            Source::Card { stop, .. } => stop.store(true, Relaxed),
        }
    }
}

/// Decodes frames in order, starting over only for real jumps.
pub(crate) struct VideoReader {
    path: PathBuf,
    probe: Probe,
    stream: Arc<Slot<Stream>>,
    /// Set for ProRes whose frames can be read as they are.
    coded: Option<Frames>,
    /// What the graphics card would make of this file through FFmpeg, until it fails to.
    card: Option<YuvFormat>,
    /// The same for a decoder without FFmpeg.
    direct: Option<YuvFormat>,
    /// The frame that was read last, and how many steps back led there.
    last: Option<u32>,
    steps_back: u32,
}

/// Skipping this many frames is faster than starting over at a keyframe.
const SKIP: u32 = 24;
/// The same for a decoder without FFmpeg.
const SKIP_ON_CARD: u32 = 6;

/// Going back, a decoder has to start over at a keyframe, which can be seconds before. So
/// it then keeps a stretch of frames, up to this many bytes, and another decoder is at
/// work on the stretch before.
const STRETCH: usize = 256 << 20;
const LONGEST_STRETCH: usize = 32;

impl VideoReader {
    pub fn new(path: &Path, probe: Probe) -> Self {
        let coded = probe
            .prores
            .filter(|_| probe.times.even)
            .and_then(|_| Frames::open(path))
            .filter(|f| f.len() == probe.frames as usize);
        Self {
            path: path.to_owned(),
            card: on_card(&probe).filter(|l| {
                let usual = l.depth == 8 || l.depth == 10 && probe.codec == "hevc";
                usual && l.half[1] && probe.width * probe.height > LARGE
            }),
            direct: on_card(&probe),
            probe,
            stream: POOL.slot(),
            coded,
            last: None,
            steps_back: 0,
        }
    }

    /// A ProRes frame as it is in the file, and what its colors mean.
    pub fn coded(&mut self, frame: u32) -> Option<(YuvFormat, Vec<u8>)> {
        Some((self.probe.prores?, self.coded.as_mut()?.read(frame)?))
    }

    /// Bytes of a decoded frame.
    fn size(&self) -> usize {
        let (w, h) = (self.probe.width as usize, self.probe.height as usize);
        self.probe.layout.map_or(w * h * 8, |l| l.bytes(w, h))
    }

    fn start(&mut self, frame: u32, ahead: usize, card: Option<Direct>) -> Result<Stream, IoError> {
        if let Some(layout) = self.direct {
            if let Some(card) = card.or_else(|| self.open_card(layout)) {
                return Ok(Stream::on_card(card, frame, ahead, layout));
            }
            self.direct = None;
        }
        self.start_ffmpeg(frame, ahead)
    }

    fn kind(&self, layout: YuvFormat) -> Kind {
        Kind {
            hevc: self.probe.codec == "hevc",
            width: self.probe.width,
            height: self.probe.height,
            tall: !layout.half[1],
            depth: layout.depth,
        }
    }

    fn open_card(&self, layout: YuvFormat) -> Option<Direct> {
        if !self.probe.times.even {
            return None;
        }
        let file = Groups::open(&self.path, self.probe.fps)?;
        if file.len() != self.probe.frames as usize {
            return None;
        }
        let decoder = Decoder::open(self.kind(layout))?;
        Some(Direct { decoder, file })
    }

    fn start_ffmpeg(&self, frame: u32, ahead: usize) -> Result<Stream, IoError> {
        let mut c = ffmpeg();
        let hopeful = WORKS.load(Relaxed) || MISSES.load(Relaxed) < MOST_MISSES;
        let card = self.card.filter(|_| hopeful);
        let card = card.and_then(|l| Some((l, Place::take()?)));
        if card.is_some() {
            c.args(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]);
            // More have nothing to do, but take time to start and memory on the card.
            c.args(["-threads", "1"]);
        } else if matches!(self.probe.codec.as_str(), "h264" | "hevc") {
            // The first frame only comes out when every thread has one, so many of them
            // make a jump slow.
            let most = if self.probe.width > 4096 { 16 } else { 8 };
            let all = std::thread::available_parallelism().map_or(4, usize::from);
            c.args(["-threads", &all.min(most).to_string()]);
        }
        let (fps, times) = (self.probe.fps, self.probe.times);
        // Between frames, so that rounding cannot select a neighbor.
        let from = (frame as f64 - 0.5) / fps;
        // A frame that stands on its own must not be taken for one too late.
        let near = match times.even {
            true => (frame as f64 + 0.25) / fps,
            false => from,
        };
        let place = times.start + near - times.back;
        if frame > 0 && place > 0.0 {
            // To a complete frame ahead of it. The filters below drop those between.
            c.args(["-seek_timestamp", "1", "-noaccurate_seek"]);
            c.args(["-ss", &format!("{place:.6}")]);
        }
        c.arg("-copyts");
        let mut filters = Vec::new();
        if frame > 0 || !times.even {
            filters.push(format!("setpts=PTS-({:.6})/TB", times.start));
        }
        // Fails if FFmpeg went back to the processor by itself, whose planes differ.
        let fetch = card.as_ref().map(|(l, _)| match l.depth {
            8 => "hwdownload,format=nv12".to_owned(),
            _ => "hwdownload,format=p010le".to_owned(),
        });
        if !times.even {
            filters.extend(fetch.clone());
            let [second, long] = rate(fps);
            filters.push(format!("fps={second}/{long}"));
            filters.push("tpad=stop=-1:stop_mode=clone".to_owned());
        }
        if frame > 0 {
            filters.push(format!("select='gte(t,{from:.6})'"));
        }
        if times.even {
            // Only frames that are wanted are fetched.
            filters.extend(fetch);
        }
        c.args(["-protocol_whitelist", "file,pipe", "-i"])
            .arg(local(&self.path));
        c.args(["-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough"]);
        match (self.probe.layout, self.probe.unpacked) {
            (Some(_), _) => {}
            // FFmpeg's own conversion to RGB is off by two steps of 10 bits.
            (None, Some(l)) => {
                let range = if l.full_range { "pc" } else { "tv" };
                filters.push(format!("{SCALE}:in_range={range}:out_range={range}"));
                c.args(["-pix_fmt", "yuva444p16le"]);
            }
            (None, None) => {
                filters.push(format!("{SCALE}:out_range=full"));
                c.args(["-pix_fmt", "rgba64le"]);
            }
        }
        if !filters.is_empty() {
            c.args(["-vf", &filters.join(",")]);
        }
        c.args(["-f", "rawvideo", "pipe:1"]);
        let (layout, place) = match card {
            Some((layout, place)) => (Some(layout), Some(place)),
            None => (self.probe.layout, None),
        };
        Stream::start(c, self.size(), frame, ahead, layout, place)
    }

    pub fn read(&mut self, frame: u32) -> Result<Picture, IoError> {
        let back = self.last.and_then(|last| last.checked_sub(frame));
        match back {
            Some(0) => {}
            Some(1..=SKIP) => self.steps_back += 1,
            _ => self.steps_back = 0,
        }
        self.last = Some(frame);
        // A single jump back may be a look at a neighbour.
        let backward = back == Some(1) || self.steps_back > 1;
        self.fetch(frame, backward)
    }

    fn fetch(&mut self, frame: u32, backward: bool) -> Result<Picture, IoError> {
        let stretch = (STRETCH / self.size()).clamp(1, LONGEST_STRETCH) as u32;
        let skip = match self.direct {
            Some(_) => SKIP_ON_CARD,
            None => SKIP,
        };
        let (ahead, skip) = match backward {
            true => (stretch as usize, skip.max(stretch)),
            false => (AHEAD, skip),
        };
        let near = |s: &Stream| (s.next..=s.next + skip).contains(&frame);
        let kept = |s: &Stream| s.behind.iter().any(|k| k.frame == frame);
        let slot = self.stream.clone();
        let mut running = slot.lock();
        if !running.as_ref().is_some_and(|s| near(s) || kept(s)) {
            let from = frame.saturating_sub(if backward { stretch - 1 } else { 0 });
            self.restart(&mut running, from, ahead)?;
        }
        let stream = running.as_mut().expect("just started");
        // Those after this one are not needed any more.
        stream.behind.retain(|k| k.frame <= frame);
        if let Some(kept) = stream.behind.pop_if(|k| k.frame == frame) {
            return Ok(self.picture(kept.layout, kept.bytes));
        }
        let (layout, bytes) = loop {
            let Some(bytes) = stream.take() else {
                // Such as a card whose memory is full. The processor can do the same.
                let message = match &mut stream.source {
                    Source::Card { .. } => {
                        self.direct = None;
                        None
                    }
                    Source::FFmpeg { place: Some(_), .. } => {
                        self.card = None;
                        MISSES.fetch_add(1, Relaxed);
                        None
                    }
                    Source::FFmpeg { process, .. } => Some(process.message()),
                };
                *running = None;
                let Some(message) = message else {
                    drop(running);
                    return self.fetch(frame, backward);
                };
                let message = format!("frame {frame}: {message}");
                return Err(decode_error(&self.path, message));
            };
            if matches!(stream.source, Source::FFmpeg { place: Some(_), .. }) {
                WORKS.store(true, Relaxed);
            }
            let layout = stream.layout;
            if stream.next > frame {
                break (layout, bytes);
            }
            if backward {
                stream.behind.push(Kept {
                    frame: stream.next - 1,
                    layout,
                    bytes,
                });
            }
        };
        let first = stream.behind.first().map_or(frame, |k| k.frame);
        if backward && stretch > 1 && first > 0 {
            let behind = std::mem::take(&mut stream.behind);
            // If it fails, the next frame tells why.
            let from = first.saturating_sub(stretch);
            if self.restart(&mut running, from, ahead).is_ok() {
                running.as_mut().expect("just started").behind = behind;
            }
        }
        drop(running);
        Ok(self.picture(layout, bytes))
    }

    /// Begin at another frame, with the same decoder if it can.
    fn restart(
        &mut self,
        running: &mut Option<Stream>,
        from: u32,
        ahead: usize,
    ) -> Result<(), IoError> {
        let card = running.take().and_then(Stream::into_card);
        let waiting = if ahead > AHEAD { 2 * ahead } else { AHEAD };
        let bytes = match self.direct {
            // Of this machine, and of the card.
            Some(layout) => [self.size() * waiting, self.kind(layout).memory()],
            // FFmpeg was seen to keep up to 76 frames of HEVC.
            None => [self.size() * (64 + waiting), 0],
        };
        let slot = self.stream.clone();
        slot.start(running, bytes, || self.start(from, ahead, card))
    }

    /// A frame as it came from the decoder.
    fn picture(&self, layout: Option<YuvFormat>, bytes: Vec<u8>) -> Picture {
        let (width, height) = (self.probe.width, self.probe.height);
        let pixels = match (layout, self.probe.unpacked) {
            (Some(l), _) => PixelBuffer::Yuv(l, bytes),
            (None, Some(l)) => {
                let (planes, alpha) = bytes.split_at(l.bytes(width as usize, height as usize));
                let mut image = l.to_image(planes, width, height);
                // Depending on the format, all bits are set for opaque pixels or only
                // those that the file has.
                let bits = self.probe.bits;
                let top = ((1u32 << bits) - 1) as f32;
                let alpha = alpha.as_chunks::<2>().0.par_iter();
                image.pixels.par_iter_mut().zip(alpha).for_each(|(p, a)| {
                    p[3] = (u16::from_le_bytes(*a) >> (16 - bits)) as f32 / top;
                });
                PixelBuffer::F32(image.pixels)
            }
            (None, None) => {
                let word = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
                let pixel = |p: &[u8; 8]| [word(p), word(&p[2..]), word(&p[4..]), word(&p[6..])];
                PixelBuffer::U16(bytes.as_chunks::<8>().0.par_iter().map(pixel).collect())
            }
        };
        Picture {
            width,
            height,
            pixels,
            space: Some(self.probe.space),
        }
    }
}

/// The planes that an NVIDIA card makes of a file. Not every card knows all of these.
fn on_card(p: &Probe) -> Option<YuvFormat> {
    let known = match p.codec.as_str() {
        "h264" => p.bits <= 10,
        "hevc" => p.bits <= 12,
        _ => false,
    };
    let even = p.width.is_multiple_of(2) && p.height.is_multiple_of(2);
    let layout = p.layout.filter(|l| known && even && l.half[0])?;
    Some(YuvFormat {
        paired: true,
        ..layout
    })
}

/// How FFmpeg resamples chroma.
const SCALE: &str = "scale=flags=lanczos+accurate_rnd+full_chroma_int+full_chroma_inp";

/// Codecs for finished clips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VideoFormat {
    #[serde(rename = "prores-422-hq")]
    ProRes422Hq,
    #[serde(rename = "prores-4444")]
    ProRes4444,
    DnxhrHqx,
    H264,
    /// 10-bit HEVC.
    H265,
}

impl VideoFormat {
    pub const ALL: [Self; 5] = [
        Self::ProRes422Hq,
        Self::ProRes4444,
        Self::DnxhrHqx,
        Self::H264,
        Self::H265,
    ];

    pub fn extension(self) -> &'static str {
        match self {
            Self::H264 | Self::H265 => "mp4",
            _ => "mov",
        }
    }

    /// How [`VideoWriter::write_planes`] takes frames whose code values are in
    /// `space`. `None` when the format also keeps alpha.
    pub fn layout(self, space: ColorSpace) -> Option<YuvFormat> {
        (!self.has_alpha()).then(|| self.coding(space))
    }

    /// How [`VideoWriter::write_coded`] takes frames: as ProRes made of planes like
    /// these. `None` for other codecs.
    pub fn prores(self, space: ColorSpace) -> Option<YuvFormat> {
        matches!(self, Self::ProRes422Hq | Self::ProRes4444).then(|| self.coding(space))
    }

    fn has_alpha(self) -> bool {
        self == Self::ProRes4444
    }

    /// Planes of the colors.
    fn coding(self, space: ColorSpace) -> YuvFormat {
        let (half, depth) = match self {
            Self::ProRes4444 => ([false, false], 10),
            Self::ProRes422Hq | Self::DnxhrHqx => ([true, false], 10),
            Self::H264 => ([true, true], 8),
            Self::H265 => ([true, true], 10),
        };
        YuvFormat {
            half,
            depth,
            full_range: false,
            on_luma: [true, false],
            weights: weights(tags(space.gamut).1),
            paired: self == Self::H265,
        }
    }

    /// Planes sent to the encoder.
    fn planes(self) -> &'static str {
        match self {
            Self::ProRes4444 => "yuva444p10le",
            Self::ProRes422Hq | Self::DnxhrHqx => "yuv422p10le",
            Self::H264 => "yuv420p",
            Self::H265 => "p010le",
        }
    }

    /// Encoding on an NVIDIA card, at the quality of [`Self::arguments`]. Without
    /// frames that refer to later ones, streams can be joined.
    fn on_card(self) -> Option<Card> {
        match self {
            Self::H264 => Some(Card {
                stream: "h264",
                codec: Codec::H264,
                // Parameter sets and delimiters, which MP4 keeps elsewhere.
                remove: "7-9",
                tag: "avc1",
            }),
            Self::H265 => Some(Card {
                stream: "hevc",
                codec: Codec::H265,
                remove: "32-35",
                tag: "hvc1",
            }),
            _ => None,
        }
    }

    fn arguments(self) -> &'static [&'static str] {
        match self {
            Self::ProRes422Hq => &[
                "-c:v",
                "prores_aw",
                "-profile:v",
                "3",
                "-vendor",
                "apl0",
                "-pix_fmt",
                "yuv422p10le",
            ],
            // The faster `prores_aw` stores opaque pixels as slightly transparent.
            Self::ProRes4444 => &[
                "-c:v",
                "prores_ks",
                "-profile:v",
                "4",
                "-alpha_bits",
                "16",
                "-vendor",
                "apl0",
                "-pix_fmt",
                "yuva444p10le",
            ],
            Self::DnxhrHqx => &[
                "-c:v",
                "dnxhd",
                "-profile:v",
                "dnxhr_hqx",
                "-pix_fmt",
                "yuv422p10le",
            ],
            Self::H264 => &[
                "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p",
            ],
            Self::H265 => &[
                "-c:v",
                "libx265",
                "-preset",
                "medium",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p10le",
                "-tag:v",
                "hvc1",
                "-x265-params",
                "log-level=error",
            ],
        }
    }
}

/// A video encoder of an NVIDIA card.
#[derive(Clone, Copy)]
struct Card {
    /// FFmpeg's name of the bare stream.
    stream: &'static str,
    codec: Codec,
    remove: &'static str,
    tag: &'static str,
}

/// Where a writer's frames go.
enum Input {
    Whole(Feeder),
    Split(Split),
}

pub struct VideoOptions<'a> {
    pub format: VideoFormat,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// How the frames' code values are encoded; written into the file's tags.
    pub space: ColorSpace,
    pub audio: Option<Audio<'a>>,
    /// Of the first frame, like `01:00:00:00`.
    pub timecode: Option<String>,
    /// Written into H.265 and ProRes 422 HQ files.
    pub mastering: Option<Mastering>,
    /// Frames come as finished ProRes of this format, for [`VideoWriter::write_coded`].
    pub coded: bool,
}

/// The sound of a video.
pub enum Audio<'a> {
    /// All tracks of a file, from a second of its picture on and for as many seconds.
    File(&'a Path, f64, f64),
    /// Parts of several files, mixed into one track of this many seconds.
    Mix(&'a [SoundPart], f64),
}

/// A file that is removed with its owner.
struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Hands frames to the encoder on its own thread, so that the next one can be
/// converted meanwhile.
pub(crate) struct Feeder {
    frames: Option<SyncSender<Vec<u8>>>,
    /// Tells whether FFmpeg took everything.
    thread: Option<JoinHandle<bool>>,
}

impl Feeder {
    /// Up to `waiting` frames are taken before FFmpeg is ready for them.
    pub fn start(mut stdin: ChildStdin, waiting: usize) -> Self {
        let (send, frames) = sync_channel::<Vec<u8>>(waiting);
        let thread = std::thread::spawn(move || {
            frames.iter().all(|f| {
                let written = stdin.write_all(&f).is_ok();
                spare::give(f);
                written
            })
        });
        Self {
            frames: Some(send),
            thread: Some(thread),
        }
    }

    /// False once FFmpeg has stopped taking frames.
    pub fn send(&self, frame: Vec<u8>) -> bool {
        self.frames.as_ref().is_some_and(|f| f.send(frame).is_ok())
    }

    /// Wait until FFmpeg has everything, and close its input.
    pub fn finish(&mut self) -> bool {
        self.frames = None;
        self.thread
            .take()
            .is_some_and(|t| t.join().unwrap_or(false))
    }
}

impl Drop for Feeder {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Encodes 16-bit RGBA frames. The file appears under its name in `finish`.
pub struct VideoWriter {
    /// Ahead of `input`: stopping FFmpeg is what frees a waiting feeder.
    process: Process,
    input: Input,
    path: PathBuf,
    partial: PathBuf,
    _sound: Option<Temporary>,
    size: [u32; 2],
    layout: YuvFormat,
    /// Behind the planes of the colors comes one of transparency.
    alpha: bool,
    stream: Option<Fragments>,
}

impl VideoWriter {
    pub fn create(path: &Path, o: &VideoOptions) -> Result<Self, IoError> {
        if (o.width | o.height) & 1 == 1 {
            return Err(encode_error(path, "video needs an even width and height"));
        }
        let (primaries, matrix) = tags(o.space.gamut);
        let transfer = transfer_tag(o.space.transfer);
        let partial = partial_path(path);
        let mut c = ffmpeg();
        c.stdin(Stdio::piped()).stdout(Stdio::null());
        let layout = o.format.coding(o.space);
        let [second, long] = rate(o.fps);
        let bytes = layout.bytes(o.width as usize, o.height as usize);
        let group = split::group(bytes);
        let mut sessions = Vec::new();
        let card = o.format.on_card().filter(|card| {
            let settings = nvenc::Settings {
                codec: card.codec,
                width: o.width,
                height: o.height,
                rate: [second, long],
                group,
                points: code_points(o.space),
            };
            sessions = nvenc::open(&settings, LANES);
            !sessions.is_empty()
        });
        let raw = |c: &mut Command| {
            c.args([
                "-f",
                "rawvideo",
                "-pix_fmt",
                o.format.planes(),
                "-s",
                &format!("{}x{}", o.width, o.height),
            ]);
            // Tagged as it will be written, so nothing converts it again.
            c.args(["-color_range", "tv", "-colorspace", matrix]);
            c.args(["-r", &format!("{second}/{long}"), "-i", "pipe:0"]);
        };
        let tagged = |c: &mut Command| {
            c.args([
                "-color_primaries",
                primaries,
                "-color_trc",
                transfer,
                "-colorspace",
                matrix,
                "-color_range",
                "tv",
            ]);
        };
        if o.coded {
            c.args(["-f", "mov", "-i", "pipe:0"]);
        } else if let Some(card) = &card {
            let rate = format!("{second}/{long}");
            c.args(["-f", card.stream, "-framerate", &rate, "-i", "pipe:0"]);
        } else {
            raw(&mut c);
        }
        let mut sound = None;
        match &o.audio {
            Some(Audio::File(source, start, seconds)) => {
                let start = start + sound::ahead(source)?.unwrap_or(0.0);
                c.args(["-ss", &format!("{start:.6}")])
                    .args(["-t", &format!("{seconds:.6}")])
                    .args(["-protocol_whitelist", "file", "-i"])
                    .arg(local(source));
            }
            Some(Audio::Mix(parts, seconds)) => {
                let mut name = partial.clone().into_os_string();
                name.push(".sound");
                let file = Temporary(name.into());
                if sound::mix(parts, *seconds, &file.0)? {
                    c.args(["-f", "f32le", "-ar", &sound::RATE.to_string(), "-ac", "2"])
                        .args(["-protocol_whitelist", "file", "-i"])
                        .arg(local(&file.0));
                    sound = Some(file);
                }
            }
            None => {}
        }
        if sound.is_some() || matches!(o.audio, Some(Audio::File(..))) {
            // Sound that ends early must not end the picture.
            c.args(["-map", "0:v", "-map", "1:a?"]);
            let codec = if o.format.extension() == "mp4" {
                ["-c:a", "aac", "-b:a", "320k"].as_slice()
            } else {
                &["-c:a", "pcm_s24le"]
            };
            c.args(codec);
        }
        // Bare streams carry no times, and the last frame of a stream in fragments would
        // last for only a moment.
        let times = format!("setts=ts=N:duration=1:time_base={long}/{second}");
        if o.coded {
            c.args(["-c:v", "copy", "-bsf:v", &times]);
        } else if let Some(card) = &card {
            let filters = format!("filter_units=remove_types={},{times}", card.remove);
            c.args(["-c:v", "copy", "-bsf:v", &filters, "-tag:v", card.tag]);
        } else {
            let mut arguments: Vec<_> =
                o.format.arguments().iter().map(|a| a.to_string()).collect();
            if o.format == VideoFormat::H265
                && let (Some(m), Some(last)) = (&o.mastering, arguments.last_mut())
            {
                *last += &hdr::x265(m);
            }
            c.args(arguments);
            tagged(&mut c);
        }
        if let Some(t) = &o.timecode {
            c.args(["-timecode", t]);
        }
        c.args([
            "-movflags",
            "+write_colr",
            "-f",
            if o.format.extension() == "mp4" {
                "mp4"
            } else {
                "mov"
            },
        ]);
        c.arg(local(&partial));
        let mut process = Process::spawn(c)?;
        let stdin = process.child.stdin.take().expect("stdin is piped");
        let input = if sessions.is_empty() {
            Input::Whole(Feeder::start(stdin, 1))
        } else {
            Input::Split({
                let message = o.mastering.filter(|_| o.format == VideoFormat::H265);
                let message = message.as_ref().map(hdr::hevc_message);
                Split::start(sessions, group, message, stdin)
            })
        };
        let stream = o.coded.then(|| Fragments::new(o.fps, o.format.has_alpha()));
        let mut writer = Self {
            process,
            input,
            path: path.to_owned(),
            partial,
            _sound: sound,
            size: [o.width, o.height],
            layout,
            alpha: o.format.has_alpha(),
            stream,
        };
        if let Some(s) = &writer.stream {
            writer.send(s.start(
                [o.width, o.height],
                code_points(o.space),
                o.mastering.as_ref(),
            ))?;
        }
        Ok(writer)
    }

    /// Write a finished ProRes frame.
    pub fn write_coded(&mut self, frame: &[u8]) -> Result<(), IoError> {
        let Some(s) = &mut self.stream else {
            return Err(encode_error(&self.path, "the frame is already encoded"));
        };
        let part = s.frame(frame);
        self.send(part)
    }

    pub fn write(&mut self, rgba: &[u16]) -> Result<(), IoError> {
        let [w, h] = self.size;
        if self.stream.is_some() || rgba.len() != w as usize * h as usize * 4 {
            return Err(encode_error(&self.path, "the frame has the wrong size"));
        }
        let mut bytes = self.layout.encode(rgba, w, h);
        if self.alpha {
            let top = (1u32 << self.layout.depth) - 1;
            let start = bytes.len();
            bytes.resize(start + w as usize * h as usize * 2, 0);
            let to = bytes[start..].par_chunks_mut(2);
            to.zip(rgba.par_chunks(4)).for_each(|(to, p)| {
                let code = (p[3] as u32 * top + 32767) / 65535;
                to.copy_from_slice(&(code as u16).to_le_bytes());
            });
        }
        self.send(bytes)
    }

    /// Write a frame that already is in the format's [`VideoFormat::layout`].
    pub fn write_planes(&mut self, layout: &YuvFormat, planes: Vec<u8>) -> Result<(), IoError> {
        let [w, h] = self.size.map(|v| v as usize);
        if self.stream.is_some()
            || self.alpha
            || self.layout != *layout
            || planes.len() != layout.bytes(w, h)
        {
            return Err(encode_error(&self.path, "the frame has the wrong layout"));
        }
        self.send(planes)
    }

    fn send(&mut self, frame: Vec<u8>) -> Result<(), IoError> {
        let taken = match &mut self.input {
            Input::Whole(f) => f.send(frame),
            Input::Split(s) => s.send(frame),
        };
        if taken { Ok(()) } else { Err(self.failure()) }
    }

    fn failure(&mut self) -> IoError {
        let message = match &mut self.input {
            Input::Split(s) => s.message(),
            Input::Whole(_) => None,
        };
        let message = message.unwrap_or_else(|| self.process.message());
        encode_error(&self.path, message)
    }

    pub fn finish(mut self) -> Result<(), IoError> {
        let taken = match &mut self.input {
            Input::Whole(f) => f.finish(),
            Input::Split(s) => s.finish(),
        };
        let status = self
            .process
            .child
            .wait()
            .map_err(|e| file_error(&self.path, e))?;
        if !status.success() || !taken {
            return Err(self.failure());
        }
        std::fs::rename(&self.partial, &self.path).map_err(|e| file_error(&self.path, e))
    }
}

impl Drop for VideoWriter {
    fn drop(&mut self) {
        spare::clear();
        // After a successful finish this no longer exists.
        let _ = std::fs::remove_file(&self.partial);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// There are few places on the graphics card, so tests that need one take turns.
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A short film whose every frame differs.
    fn film(name: &str, arguments: &str) -> Option<PathBuf> {
        let path = std::env::temp_dir().join(format!("crispen-{}-{name}", std::process::id()));
        let mut c = ffmpeg();
        c.args(["-f", "lavfi", "-i", "testsrc2=s=2560x1440:r=25:d=1"]);
        let made = c.args(arguments.split(' ')).arg(&path).output();
        made.is_ok_and(|o| o.status.success()).then_some(path)
    }

    /// Bits of a frame, and whether the graphics card decoded it.
    fn frame(r: &mut VideoReader, n: u32) -> (Vec<[u32; 4]>, bool) {
        let picture = r.read(n).unwrap();
        let card = matches!(&picture.pixels, PixelBuffer::Yuv(l, _) if l.paired);
        let pixels = picture.to_image().pixels;
        (pixels.iter().map(|p| p.map(f32::to_bits)).collect(), card)
    }

    /// A reader that only uses the processor.
    fn plain(path: &Path, probe: &Probe) -> VideoReader {
        let mut r = VideoReader::new(path, probe.clone());
        (r.card, r.direct) = (None, None);
        r
    }

    #[test]
    fn every_frame_is_found_without_ffmpeg() {
        let _turn = TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        const H264: &str = "-c:v libx264 -preset veryfast";
        const H265: &str = "-c:v libx265 -preset ultrafast -x265-params log-level=error";
        for (name, arguments) in [
            // Frames that refer to later ones, also across a key frame.
            (
                "open.mov",
                format!("{H265}:keyint=8:bframes=3:open-gop=1 -pix_fmt yuv420p10le"),
            ),
            (
                "closed.mp4",
                format!("{H265}:keyint=8:bframes=3:open-gop=0 -pix_fmt yuv420p"),
            ),
            ("wide.mov", format!("{H265}:keyint=9 -pix_fmt yuv422p10le")),
            ("deep.mp4", format!("{H265}:keyint=9 -pix_fmt yuv420p12le")),
            (
                "pyramid.mp4",
                format!("{H264} -g 12 -bf 3 -pix_fmt yuv420p"),
            ),
            (
                "open4.mp4",
                format!("{H264} -g 6 -bf 2 -x264-params open-gop=1 -pix_fmt yuv420p"),
            ),
            ("keys.mov", format!("{H264} -g 1 -pix_fmt yuv420p")),
            ("single.mp4", format!("{H264} -frames:v 1 -pix_fmt yuv420p")),
        ] {
            let Some(path) = film(name, &arguments) else {
                eprintln!("skipped: FFmpeg cannot make {name}");
                continue;
            };
            let probe = probe(&path).unwrap();
            let file = Groups::open(&path, probe.fps).expect(name);
            assert_eq!(file.len(), probe.frames as usize, "{name}");
            let mut direct = VideoReader::new(&path, probe.clone());
            let kind = direct.kind(direct.direct.expect(name));
            if Decoder::open(kind).is_none() {
                eprintln!("skipped: no card that decodes {name}");
                continue;
            }
            let all = probe.frames;
            let mut processor = plain(&path, &probe);
            let known: Vec<_> = (0..all).map(|n| frame(&mut processor, n).0).collect();
            // On, far ahead, back, onto key frames and next to them, and to the end.
            let jumps = [
                0, 1, 2, 17, 5, 24, 8, 7, 9, 23, 22, 21, 20, 0, 16, 6, 12, 11, 24,
            ];
            for n in jumps.into_iter().filter(|n| *n < all).chain(0..all) {
                let (found, on_card) = frame(&mut direct, n);
                assert!(direct.direct.is_some(), "{name}: gave up at frame {n}");
                assert!(on_card && found == known[n as usize], "{name}: frame {n}");
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn a_damaged_file_is_left_to_ffmpeg() {
        let _turn = TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let arguments = "-c:v libx264 -preset ultrafast -pix_fmt yuv420p -g 10 -movflags faststart";
        let Some(path) = film("damaged.mp4", arguments) else {
            eprintln!("skipped: FFmpeg cannot make it");
            return;
        };
        let probe = probe(&path).unwrap();
        let good = std::fs::read(&path).unwrap();
        // The data of the last frames is missing.
        std::fs::write(&path, &good[..good.len() * 9 / 10]).unwrap();
        let mut r = VideoReader::new(&path, probe.clone());
        assert!(!frame(&mut r, 3).0.is_empty());
        let _ = r.read(24);
        assert!(r.direct.is_none(), "it noticed nothing");
        // It still shows what is there.
        let found = frame(&mut r, 3).0;
        assert!(found == frame(&mut plain(&path, &probe), 3).0);
        // Wrong lengths and places in the tables must never do harm.
        let at = |kind: &[u8]| good.windows(4).position(|w| w == kind).unwrap();
        for kind in [
            b"stts", b"ctts", b"stss", b"stsz", b"stsc", b"stco", b"stsd", b"avcC",
        ] {
            let Some(at) = good.windows(4).position(|w| w == kind) else {
                continue;
            };
            for (skip, value) in [(4, 0xff), (8, 0xff), (11, 0x7f), (12, 0xff), (17, 0xff)] {
                let mut bad = good.clone();
                bad[at + skip..][..4].fill(value);
                std::fs::write(&path, bad).unwrap();
                if let Some(mut g) = Groups::open(&path, probe.fps) {
                    let mut data = Vec::new();
                    for n in 0..g.len() {
                        assert!(g.start(g.shows(n)) < g.len());
                        let _ = g.read(n, true, &mut data);
                    }
                }
            }
        }
        // Another rate, a part of the file only, and several parts.
        std::fs::write(&path, &good).unwrap();
        assert!(Groups::open(&path, probe.fps).is_some());
        assert!(Groups::open(&path, probe.fps * 1.5).is_none());
        let edits = at(b"elst");
        for (skip, value) in [(4, 1), (11, 2), (12, 0), (19, 77)] {
            let mut other = good.clone();
            other[edits + skip] = value;
            if skip == 12 {
                other[edits + 12..][..4].copy_from_slice(&500u32.to_be_bytes());
            }
            std::fs::write(&path, other).unwrap();
            assert!(Groups::open(&path, probe.fps).is_none(), "edit {skip}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_graphics_card_decodes_the_same_frames() {
        let _turn = TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (name, arguments) in [
            (
                "8.mp4",
                "-c:v libx264 -preset ultrafast -pix_fmt yuv420p -g 10 -bf 2",
            ),
            (
                "10.mp4",
                "-c:v libx265 -preset ultrafast -pix_fmt yuv420p10le -x265-params log-level=error:keyint=10",
            ),
        ] {
            let Some(path) = film(name, arguments) else {
                eprintln!("skipped: FFmpeg cannot make {name}");
                continue;
            };
            let probe = probe(&path).unwrap();
            let mut card = VideoReader::new(&path, probe.clone());
            assert!(card.card.is_some());
            card.direct = None;
            let mut processor = plain(&path, &probe);
            for n in [0, 1, 2, 17, 5, 24] {
                let ((a, on_card), (b, _)) = (frame(&mut card, n), frame(&mut processor, n));
                assert!(a == b, "{name}: frame {n} differs, on the card: {on_card}");
            }
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn frames_read_backward_are_those_read_forward() {
        let _turn = TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(path) = film(
            "back.mp4",
            "-c:v libx264 -preset ultrafast -pix_fmt yuv420p -g 25",
        ) else {
            eprintln!("skipped: FFmpeg cannot make it");
            return;
        };
        let probe = probe(&path).unwrap();
        let mut forward = VideoReader::new(&path, probe.clone());
        let frames: Vec<_> = (0..25).map(|n| frame(&mut forward, n).0).collect();
        let mut r = VideoReader::new(&path, probe);
        // Back from the middle, on by a few, back in larger steps and to the start.
        let back = (0..=12).rev().chain(3..8).chain([24, 21, 18, 15, 12]);
        for n in back.chain((0..12).rev()) {
            assert!(frame(&mut r, n).0 == frames[n as usize], "frame {n}");
        }
        // Started by steps back, it goes on forward without leaving any out.
        for n in 0..25 {
            assert!(frame(&mut r, n).0 == frames[n as usize], "frame {n}");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn what_the_graphics_card_cannot_decode_comes_from_the_processor() {
        let _turn = TURN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let arguments = "-c:v ffv1 -pix_fmt yuv420p -g 1";
        let Some(path) = film("other.mkv", arguments) else {
            eprintln!("skipped: FFmpeg is not there");
            return;
        };
        let probe = probe(&path).unwrap();
        assert!(on_card(&probe).is_none());
        let mut plain = VideoReader::new(&path, probe.clone());
        let mut hopeful = VideoReader::new(&path, probe.clone());
        hopeful.direct = None;
        hopeful.card = probe.layout.map(|l| YuvFormat { paired: true, ..l });
        for n in [3, 4, 0] {
            let (found, on_card) = frame(&mut hopeful, n);
            assert!(!on_card && found == frame(&mut plain, n).0);
        }
        // Without any card it is not even tried after a few failures, here those of other tests.
        let given_up = !WORKS.load(Relaxed) && MISSES.load(Relaxed) >= MOST_MISSES;
        assert!(hopeful.card.is_none() || given_up);
        std::fs::remove_file(path).unwrap();
    }
}
