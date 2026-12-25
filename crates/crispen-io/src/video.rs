use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use crispen_core::color::hdr::Mastering;
use crispen_core::color::{ColorSpace, Gamut, Transfer};
use crispen_core::spare;
use crispen_core::yuv::YuvFormat;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::hdr;
use crate::mov::{Fragments, Frames, rate};
use crate::nvenc::{self, Codec};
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

pub(crate) fn probe(path: &Path) -> Result<Probe, IoError> {
    let out = tool("ffprobe", "CRISPEN_FFPROBE")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "v:0",
        ])
        .args(["-show_streams", "-show_format", "-of", "json", "-i"])
        .arg(local(path))
        .output()
        .map_err(|_| IoError::MissingTool("ffprobe", "CRISPEN_FFPROBE"))?;
    if !out.status.success() {
        return Err(decode_error(
            path,
            String::from_utf8_lossy(&out.stderr).trim(),
        ));
    }
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| decode_error(path, e))?;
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
    let fps = ratio("avg_frame_rate")
        .or_else(|| ratio("r_frame_rate"))
        .unwrap_or(24.0);
    let seconds = text("duration")
        .parse::<f64>()
        .ok()
        .or_else(|| json["format"]["duration"].as_str()?.parse().ok());
    let frames = text("nb_frames")
        .parse::<u32>()
        .ok()
        .or_else(|| seconds.map(|d| (d * fps).round() as u32))
        .unwrap_or(1)
        .max(1);
    let timecode = [&s["tags"], &json["format"]["tags"]]
        .into_iter()
        .find_map(|t| Some(t["timecode"].as_str()?.to_owned()));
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
        timecode,
        bits,
        codec: text("codec_name").to_owned(),
        space: ColorSpace { gamut, transfer },
    })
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

/// Frames decoded ahead of the one being shown.
const AHEAD: usize = 4;

/// A running decoder. A thread keeps the next frames ready.
struct Stream {
    process: Process,
    /// Closes when the video ends or fails.
    frames: Option<Receiver<Vec<u8>>>,
    thread: Option<JoinHandle<()>>,
    next: u32,
}

impl Stream {
    fn start(command: Command, size: usize, next: u32) -> Result<Self, IoError> {
        let mut process = Process::spawn(command)?;
        let mut out = process.child.stdout.take().expect("stdout is piped");
        let (send, frames) = sync_channel(AHEAD);
        let thread = std::thread::spawn(move || {
            loop {
                let mut frame = spare::take(size);
                if out.read_exact(&mut frame).is_err() || send.send(frame).is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            process,
            frames: Some(frames),
            thread: Some(thread),
            next,
        })
    }

    fn take(&mut self) -> Option<Vec<u8>> {
        let frame = self.frames.as_ref()?.recv().ok()?;
        self.next += 1;
        Some(frame)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Both ends must go before the thread can be sure to finish.
        let _ = self.process.child.kill();
        self.frames = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Decodes frames in order, restarting FFmpeg only for real jumps.
pub(crate) struct VideoReader {
    path: PathBuf,
    probe: Probe,
    stream: Option<Stream>,
    /// Set for ProRes whose frames can be read as they are.
    coded: Option<Frames>,
}

/// Skipping this many frames is faster than starting over at a keyframe.
const SKIP: u32 = 24;

impl VideoReader {
    pub fn new(path: &Path, probe: Probe) -> Self {
        let coded = probe
            .prores
            .and_then(|_| Frames::open(path))
            .filter(|f| f.len() == probe.frames as usize);
        Self {
            path: path.to_owned(),
            probe,
            stream: None,
            coded,
        }
    }

    /// A ProRes frame as it is in the file, and what its colors mean.
    pub fn coded(&mut self, frame: u32) -> Option<(YuvFormat, Vec<u8>)> {
        Some((self.probe.prores?, self.coded.as_mut()?.read(frame)?))
    }

    fn start(&self, frame: u32) -> Result<Stream, IoError> {
        let mut c = ffmpeg();
        if frame > 0 {
            // Aim between frames so rounding cannot select a neighbor.
            let t = (frame as f64 - 0.5) / self.probe.fps;
            c.args(["-ss", &format!("{t:.6}")]);
        }
        c.args(["-protocol_whitelist", "file,pipe", "-i"])
            .arg(local(&self.path));
        c.args(["-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough"]);
        let (w, h) = (self.probe.width as usize, self.probe.height as usize);
        let size = match (self.probe.layout, self.probe.unpacked) {
            (Some(l), _) => l.bytes(w, h),
            // FFmpeg's own conversion to RGB is off by two steps of 10 bits.
            (None, Some(l)) => {
                let range = if l.full_range { "pc" } else { "tv" };
                let filter = format!("{SCALE}:in_range={range}:out_range={range}");
                c.args(["-vf", &filter, "-pix_fmt", "yuva444p16le"]);
                w * h * 8
            }
            (None, None) => {
                let filter = format!("{SCALE}:out_range=full");
                c.args(["-vf", &filter, "-pix_fmt", "rgba64le"]);
                w * h * 8
            }
        };
        c.args(["-f", "rawvideo", "pipe:1"]);
        Stream::start(c, size, frame)
    }

    pub fn read(&mut self, frame: u32) -> Result<Picture, IoError> {
        let near = |s: &Stream| (s.next..=s.next + SKIP).contains(&frame);
        if !self.stream.as_ref().is_some_and(near) {
            self.stream = None;
            self.stream = Some(self.start(frame)?);
        }
        let stream = self.stream.as_mut().expect("just started");
        let bytes = loop {
            let Some(bytes) = stream.take() else {
                let message = format!("frame {frame}: {}", stream.process.message());
                self.stream = None;
                return Err(decode_error(&self.path, message));
            };
            if stream.next > frame {
                break bytes;
            }
        };
        let (width, height) = (self.probe.width, self.probe.height);
        let pixels = match (self.probe.layout, self.probe.unpacked) {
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
        Ok(Picture {
            width,
            height,
            pixels,
            space: Some(self.probe.space),
        })
    }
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
    /// Written into H.265 and ProRes 422 HQ files.
    pub mastering: Option<Mastering>,
    /// Frames come as finished ProRes of this format, for [`VideoWriter::write_coded`].
    pub coded: bool,
}

/// The sound of a video.
pub enum Audio<'a> {
    /// All tracks of a file, from a second on and for as many seconds.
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
