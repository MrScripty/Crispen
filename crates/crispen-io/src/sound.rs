//! The sound of several clips as one track.

use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use crate::video::{Process, describe, ffmpeg, local};
use crate::{IoError, decode_error, file_error};

pub(crate) const RATE: u32 = 48_000;
/// Two channels of 32-bit floats.
const FRAME: usize = 8;

/// A piece of a file's first sound track. Times are in seconds.
#[derive(Debug, Clone)]
pub struct SoundPart {
    pub path: PathBuf,
    /// Where it starts, counted from the file's first picture, and in the mix.
    pub from: f64,
    pub at: f64,
    pub length: f64,
    /// It gets louder over the first and quieter over the last seconds.
    pub fades: [f64; 2],
}

/// How much earlier than its picture the file starts, in seconds. `None` if it has no
/// sound.
pub(crate) fn ahead(path: &Path) -> Result<Option<f64>, IoError> {
    let wanted = "stream=codec_type,start_time:stream_disposition=attached_pic:format=start_time";
    let json = describe(path, &["-show_entries", wanted])?;
    let time = |v: &serde_json::Value| v["start_time"].as_str()?.parse::<f64>().ok();
    let streams = json["streams"].as_array().map_or(&[][..], |s| s);
    let of = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind);
    if of("audio").is_none() {
        return Ok(None);
    }
    let picture = of("video").filter(|s| s["disposition"]["attached_pic"] != 1);
    let start = picture.and_then(time).zip(time(&json["format"]));
    Ok(Some(start.map_or(0.0, |(v, all)| (v - all).max(0.0))))
}

/// Write the parts into `path`, 48 kHz stereo floats, `seconds` long. Returns
/// false, and writes nothing, if none of them has sound.
pub(crate) fn mix(parts: &[SoundPart], seconds: f64, path: &Path) -> Result<bool, IoError> {
    let mut known = std::collections::HashMap::new();
    let mut file = None;
    for p in parts {
        let ahead = match known.get(&p.path) {
            Some(a) => *a,
            None => *known.entry(&p.path).or_insert(ahead(&p.path)?),
        };
        let Some(ahead) = ahead else { continue };
        if file.is_none() {
            let create = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path);
            file = Some(create.map_err(|e| file_error(path, e))?);
        }
        add(p, ahead, file.as_mut().expect("just opened"), path)?;
    }
    if let Some(f) = &file {
        let samples = (seconds * RATE as f64).round() as u64;
        f.set_len(samples * FRAME as u64)
            .map_err(|e| file_error(path, e))?;
    }
    Ok(file.is_some())
}

fn add(p: &SoundPart, ahead: f64, mix: &mut File, path: &Path) -> Result<(), IoError> {
    let mut c = ffmpeg();
    c.stdout(Stdio::piped());
    c.args(["-protocol_whitelist", "file,pipe"]);
    c.args(["-ss", &format!("{:.6}", p.from.max(0.0) + ahead), "-i"]);
    c.arg(local(&p.path));
    c.args(["-map", "0:a:0", "-t", &format!("{:.6}", p.length)]);
    // Sound that starts late, or has gaps, stays in its place.
    c.args(["-af", "aresample=async=1:first_pts=0"]);
    c.args([
        "-ac",
        "2",
        "-ar",
        &RATE.to_string(),
        "-f",
        "f32le",
        "pipe:1",
    ]);
    let mut process = Process::spawn(c)?;
    let mut out = process.child.stdout.take().expect("it is piped");
    let failed = |e| file_error(path, e);
    let mut place = (p.at * RATE as f64).round() as u64 * FRAME as u64;
    let mut done = 0;
    loop {
        let mut new = Vec::with_capacity(1 << 20);
        let read = (&mut out).take(1 << 20).read_to_end(&mut new);
        read.map_err(|e| decode_error(&p.path, e))?;
        new.truncate(new.len() / FRAME * FRAME);
        if new.is_empty() {
            break;
        }
        // Other parts may have written here.
        let mut old = Vec::with_capacity(new.len());
        mix.seek(SeekFrom::Start(place)).map_err(failed)?;
        let read = mix.take(new.len() as u64).read_to_end(&mut old);
        read.map_err(failed)?;
        old.resize(new.len(), 0);
        let float = |b: &[u8; 4]| f32::from_le_bytes(*b);
        let pairs = old.as_chunks_mut().0.iter_mut().zip(new.as_chunks().0);
        for (i, (o, n)) in pairs.enumerate() {
            let t = (done + i / 2) as f64 / RATE as f64;
            let [first, last] = [(t, p.fades[0]), (p.length - t, p.fades[1])].map(|(t, of)| {
                if of > 0.0 {
                    (t / of).clamp(0.0, 1.0)
                } else {
                    1.0
                }
            });
            let sum = float(o) + float(n) * (first * last) as f32;
            o.copy_from_slice(&sum.to_le_bytes());
        }
        mix.seek(SeekFrom::Start(place)).map_err(failed)?;
        mix.write_all(&old).map_err(failed)?;
        place += old.len() as u64;
        done += old.len() / FRAME;
    }
    let status = process.child.wait().map_err(|e| file_error(&p.path, e))?;
    if !status.success() {
        return Err(decode_error(&p.path, process.message()));
    }
    Ok(())
}
