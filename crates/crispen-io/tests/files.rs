use std::path::PathBuf;

use crispen_core::color::ColorSpace;
use crispen_io::*;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("crispen-io-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const W: u32 = 64;
const H: u32 = 48;

fn deep(shift: u32) -> Vec<[u16; 4]> {
    (0..W * H)
        .map(|i| {
            let (x, y) = ((i + shift) % W, i / W);
            [
                (x * 1040) as u16,
                (y * 1390) as u16,
                ((x + y) * 590) as u16,
                u16::MAX,
            ]
        })
        .collect()
}

#[test]
fn stills_round_trip_with_their_color_space() {
    let d = Dir::new("stills");
    let p3: ColorSpace = "display-p3".parse().unwrap();
    let u16s = deep(0);
    let u8s: Vec<[u8; 4]> = u16s.iter().map(|p| p.map(|v| (v >> 8) as u8)).collect();
    let floats: Vec<[f32; 4]> = u16s
        .iter()
        .map(|p| [p[0] as f32 / 256.0, -0.5, p[2] as f32 / 65535.0, 1.0])
        .collect();
    for f in StillFormat::ALL {
        let path = d.0.join(format!("{f:?}.{}", f.extension()));
        let px = match f.bits() {
            8 => PixelBuffer::U8(u8s.clone()),
            16 => PixelBuffer::U16(u16s.clone()),
            _ => PixelBuffer::F32(floats.clone()),
        };
        save(&path, f, W, H, &px, p3).unwrap();
        let got = load(&path).unwrap();
        assert_eq!((got.width, got.height), (W, H));
        match f {
            StillFormat::Jpeg => assert_eq!(got.space, Some(p3)),
            StillFormat::Dpx10 => assert!(got.space.is_none()),
            StillFormat::Exr16 | StillFormat::Exr32 => {
                assert_eq!(got.space.unwrap().gamut, p3.gamut);
                let PixelBuffer::F32(g) = got.pixels else {
                    panic!()
                };
                for (a, b) in floats.iter().zip(&g) {
                    assert!((0..4).all(|c| (a[c] - b[c]).abs() <= a[c].abs() * 1e-3 + 1e-6));
                }
            }
            _ => {
                assert_eq!(got.space, Some(p3), "{f:?}");
                assert!(got.pixels == px, "{f:?} changed the pixels");
            }
        }
    }
    let left: Vec<_> = std::fs::read_dir(&d.0).unwrap().collect();
    assert_eq!(
        left.len(),
        StillFormat::ALL.len(),
        "unfinished files were left behind"
    );
}

#[test]
fn sequences_are_opened_by_pattern_in_numeric_order() {
    let d = Dir::new("sequence");
    for n in [9u32, 10, 11] {
        let px = PixelBuffer::U16(vec![[n as u16 * 1000; 4]; 4]);
        save(
            &d.0.join(format!("a.{n:04}.png")),
            StillFormat::Png16,
            2,
            2,
            &px,
            ColorSpace::SRGB,
        )
        .unwrap();
    }
    std::fs::write(d.0.join("a.notes.png"), "").unwrap();
    for pattern in ["a.####.png", "a.%04d.png"] {
        let mut m = Media::open(&d.0.join(pattern)).unwrap();
        assert_eq!((m.info().kind, m.info().frames), (MediaKind::Sequence, 3));
        let level = |p: Picture| p.to_image().pixels[0][0];
        assert!(level(m.read(0).unwrap()) < level(m.read(1).unwrap()));
        assert!(matches!(m.read(3), Err(IoError::NoSuchFrame { .. })));
    }
    assert!(Media::open(&d.0.join("b.####.png")).is_err());
}

#[test]
fn damaged_and_unknown_files_are_errors() {
    let d = Dir::new("bad");
    for name in ["x.png", "x.exr", "x.dpx", "x.tif", "x.jpg", "x.xyz"] {
        let p = d.0.join(name);
        std::fs::write(&p, b"not an image").unwrap();
        assert!(Media::open(&p).is_err(), "{name}");
    }
}

#[test]
fn video_frames_survive_encoding_and_seeking() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("video");
    for format in VideoFormat::ALL {
        // DNxHR has a minimum frame size.
        let (w, h) = (256u32, 144u32);
        let path = d.0.join(format!("{format:?}.{}", format.extension()));
        let space = "rec709".parse().unwrap();
        let o = VideoOptions {
            format,
            width: w,
            height: h,
            fps: 25.0,
            space,
            audio: None,
            timecode: Some("02:51:09:07".into()),
            mastering: None,
            coded: false,
        };
        let mut v = VideoWriter::create(&path, &o).unwrap();
        let level = |n: u32| 8000 + n * 1500;
        for n in 0..30 {
            let px = [level(n) as u16, 30000, (60000 - level(n)) as u16, u16::MAX];
            v.write(&vec![px; (w * h) as usize].concat()).unwrap();
        }
        v.finish().unwrap();
        let mut m = Media::open(&path).unwrap();
        assert_eq!((m.info().frames, m.info().width), (30, w), "{format:?}");
        assert_eq!(m.info().tagged_space, Some(space));
        assert_eq!(m.info().timecode.as_deref(), Some("02:51:09:07"));
        for n in [0, 1, 2, 20, 7, 29] {
            let p = m.read(n).unwrap().to_image().at(100, 70);
            let want = [level(n) as f32, 30000.0, 60000.0 - level(n) as f32].map(|v| v / 65535.0);
            for c in 0..3 {
                assert!(
                    (p[c] - want[c]).abs() < 0.012,
                    "{format:?} frame {n}: {p:?} want {want:?}"
                );
            }
        }
    }
}

/// Run FFmpeg with these arguments, separated by spaces, and a file to write.
fn ffmpeg(arguments: &str, to: &std::path::Path) {
    let done = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(arguments.split(' '))
        .arg(to)
        .status();
    assert!(done.unwrap().success(), "{arguments}");
}

#[test]
fn transparent_and_turned_video_keeps_its_exact_colors() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("exact");
    let (w, h) = (256u32, 64u32);
    let path = d.0.join("ramp.mov");
    let o = VideoOptions {
        format: VideoFormat::ProRes4444,
        width: w,
        height: h,
        fps: 25.0,
        space: "rec709".parse().unwrap(),
        audio: None,
        timecode: None,
        mastering: None,
        coded: false,
    };
    let ramp = |x: u32| (x * 65535 / (w - 1)) as u16;
    let pixel = |i: u32| [ramp(i % w), ramp(i % w), ramp(i % w), ramp(w - 1 - i % w)];
    let mut v = VideoWriter::create(&path, &o).unwrap();
    v.write(&(0..w * h).flat_map(pixel).collect::<Vec<_>>())
        .unwrap();
    v.finish().unwrap();
    // Luma as other programs see it.
    let raw = d.0.join("ramp.raw");
    let from = format!("-i {} -pix_fmt yuva444p10le -f rawvideo", path.display());
    ffmpeg(&from, &raw);
    let bytes = std::fs::read(&raw).unwrap();
    let code = |i: u32| u16::from_le_bytes([bytes[i as usize * 2], bytes[i as usize * 2 + 1]]);
    let mean = |f: &dyn Fn(u32) -> f32| (0..w).map(|x| f(w * 20 + x)).sum::<f32>() / w as f32;
    let bias = mean(&|i| code(i) as f32 - 64.0 - 876.0 * ramp(i % w) as f32 / 65535.0);
    assert!(bias.abs() < 0.2, "luma is off by {bias}");

    let got = Media::open(&path).unwrap().read(0).unwrap().to_image();
    let off =
        |c: usize| mean(&|i| got.pixels[i as usize][c] - pixel(i)[c] as f32 / 65535.0) * 1023.0;
    assert!(off(1).abs() < 0.2, "colors are off by {}", off(1));
    assert!(off(3).abs() < 0.2, "alpha is off by {}", off(3));

    // As phones write it: the rows of the file are columns of the picture.
    let [flat, turned] = ["flat.mp4", "turned.mp4"].map(|n| d.0.join(n));
    let grey = "-f lavfi -i color=black:s=128x64:r=25:d=0.2,format=yuv420p,geq=lum=126:cb=128:cr=128 \
                -c:v libx264 -qp 0 -colorspace bt709";
    ffmpeg(grey, &flat);
    let turn = format!("-display_rotation 90 -i {} -c copy", flat.display());
    ffmpeg(&turn, &turned);
    let read = |path| Media::open(path).unwrap().read(0).unwrap().to_image();
    let (want, got) = (read(&flat).at(60, 30), read(&turned));
    assert_eq!((got.width, got.height), (64, 128));
    let p = got.at(30, 60);
    let off = p.iter().zip(want).map(|(a, b)| (a - b).abs());
    assert!(
        off.fold(0.0, f32::max) < 0.0003,
        "{p:?} instead of {want:?}"
    );
    assert_eq!(p[3], 1.0);
}

#[test]
fn jumps_show_the_same_frames_as_playing() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("jumps");
    // Two bars tell the number of a frame: tens on the left, ones on the right.
    let numbered = d.0.join("numbered.mp4");
    let bars = "geq=lum='if(lt(X,32),40+16*floor(N/10),40+16*mod(N,10))':cb=128:cr=128";
    let from = format!(
        "-f lavfi -i color=black:s=64x64:r=24000/1001:d=4,format=yuv420p,{bars} \
         -c:v libx264 -qp 4 -g 30 -bf 2"
    );
    ffmpeg(&from, &numbered);
    let number = |i: &crispen_core::image::Image| {
        let digit = |x| ((i.at(x, 30)[1] * 219.0 + 16.0 - 40.0) / 16.0).round() as u32;
        digit(16) * 10 + digit(48)
    };
    let file = numbered.display();
    let tone = "-f lavfi -i sine=duration=4";
    let again = "-c:v libx264 -qp 4 -bf 2";
    // The sound comes first, a camcorder's file, one with a single complete frame, a
    // clock as coarse as the frames, and frames missing where a phone was busy.
    let files = [
        // Cut without encoding again: frames ahead of the cut are stored, but not shown.
        ("cut.mp4", format!("-ss 2.1 -i {file} -c copy")),
        (
            "late.mp4",
            format!("-itsoffset 0.25 -i {file} {tone} -map 0:v -map 1:a -c:v copy -c:a aac"),
        ),
        (
            "camera.mts",
            format!("-i {file} {tone} -map 0:v -map 1:a {again} -g 12 -c:a ac3"),
        ),
        ("long.ts", format!("-i {file} {again} -g 500")),
        (
            "coarse.avi",
            format!("-i {file} -c:v mjpeg -q:v 2 -pix_fmt yuvj420p"),
        ),
        (
            "uneven.mp4",
            format!("-i {file} -vf select='mod(n+3,7)' -fps_mode vfr {again}"),
        ),
    ];
    for (name, arguments) in files {
        let path = d.0.join(name);
        ffmpeg(&arguments, &path);
        let mut played = Media::open(&path).unwrap();
        let count = played.info().frames;
        let first = number(&played.read(0).unwrap().to_image());
        assert_eq!(first > 45, name == "cut.mp4", "{name} starts with {first}");
        assert!(
            (95..=96).contains(&(count + first)),
            "{name}: {count} frames"
        );
        assert!(
            (played.info().fps - 24000.0 / 1001.0).abs() < 1e-3,
            "{name}"
        );
        for n in 0..count {
            let got = number(&played.read(n).unwrap().to_image());
            // The one before stands in for a missing frame.
            let missing = name == "uneven.mp4" && (n + 3).is_multiple_of(7);
            assert_eq!(got, first + n - missing as u32, "{name} while playing");
            if [1, 11, 29, 31, 45, 67, 90, 94].contains(&n) {
                let alone = Media::open(&path).unwrap().read(n).unwrap().to_image();
                assert_eq!(number(&alone), got, "{name} after a jump to {n}");
            }
        }
    }
}

/// Cutting a file without encoding it again leaves out frames just before the last one.
#[test]
fn every_frame_of_a_cut_file_can_be_read() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("part");
    let (whole, part) = (d.0.join("whole.mp4"), d.0.join("part.mp4"));
    let brighter = "geq=lum='40+2*N':cb=128:cr=128";
    let from = format!(
        "-f lavfi -i color=black:s=64x64:r=24000/1001:d=4,format=yuv420p,{brighter} \
         -c:v libx264 -qp 4 -g 30 -bf 2"
    );
    ffmpeg(&from, &whole);
    let cut = format!("-ss 2.1 -i {} -t 0.9 -c copy", whole.display());
    ffmpeg(&cut, &part);
    let number = |i: &crispen_core::image::Image| {
        ((i.at(30, 30)[1] * 219.0 + 16.0 - 40.0) / 2.0).round() as u32
    };
    let mut played = Media::open(&part).unwrap();
    let count = played.info().frames;
    let mut numbers = Vec::new();
    for n in 0..count {
        let got = number(&played.read(n).unwrap().to_image());
        let alone = Media::open(&part).unwrap().read(n).unwrap().to_image();
        assert_eq!(number(&alone), got, "after a jump to {n}");
        numbers.push(got);
    }
    let first = numbers[0];
    assert!(numbers.is_sorted(), "{numbers:?}");
    assert_eq!(
        numbers[count as usize - 1],
        first + count - 1,
        "{numbers:?}"
    );
    let repeated = numbers.windows(2).filter(|n| n[0] == n[1]).count();
    assert!((1..=3).contains(&repeated), "{numbers:?}");
}

#[test]
fn sound_stays_with_its_picture() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("sync");
    // A beep half a second after the first picture, which comes a quarter of a second
    // after the first sound; and sound that starts with the beep.
    let video = "-f lavfi -i color=black:s=256x144:r=25:d=2";
    let beep = |at: f32| {
        format!("-f lavfi -i sine=frequency=1000:duration=3,volume='gte(t,{at})':eval=frame")
    };
    let copy = "-map 0:v -map 1:a -fps_mode passthrough -c:v prores_ks -c:a pcm_s16le";
    let [early, late] = ["early.mov", "late.mov"].map(|n| d.0.join(n));
    ffmpeg(
        &format!("-itsoffset 0.25 {video} {} {copy}", beep(0.75)),
        &early,
    );
    ffmpeg(
        &format!("{video} -itsoffset 0.5 {} {copy}", beep(0.0)),
        &late,
    );
    let space = "rec709".parse().unwrap();
    for source in [&early, &late] {
        let part = SoundPart {
            path: source.clone(),
            from: 0.2,
            at: 0.4,
            length: 1.0,
            fades: [0.0; 2],
        };
        // The beep belongs 0.3 seconds after the start of the part.
        for (audio, want) in [
            (Audio::File(source, 0.2, 1.6), 0.3),
            (Audio::Mix(std::slice::from_ref(&part), 1.6), 0.7),
        ] {
            let path = d.0.join("out.mov");
            let o = VideoOptions {
                format: VideoFormat::ProRes422Hq,
                width: 256,
                height: 144,
                fps: 25.0,
                space,
                audio: Some(audio),
                timecode: None,
                mastering: None,
                coded: false,
            };
            let mut v = VideoWriter::create(&path, &o).unwrap();
            for _ in 0..40 {
                v.write(&vec![30000; 256 * 144 * 4]).unwrap();
            }
            v.finish().unwrap();
            let raw = d.0.join("out.raw");
            let from = format!(
                "-i {} -af aresample=async=1:first_pts=0 -ac 1 -ar 8000 -f s16le",
                path.display()
            );
            ffmpeg(&from, &raw);
            let bytes = std::fs::read(&raw).unwrap();
            let loud = bytes.as_chunks::<2>().0.iter();
            let first = loud
                .map(|b| i16::from_le_bytes(*b))
                .position(|v| v.abs() > 500);
            let got = first.unwrap() as f32 / 8000.0;
            assert!(
                (got - want).abs() < 0.03,
                "{source:?}: {got} instead of {want}"
            );
        }
    }
}

#[test]
fn sound_that_ends_early_does_not_end_the_picture() {
    if !ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    let d = Dir::new("short");
    let sound = d.0.join("tone.wav");
    ffmpeg("-f lavfi -i sine=duration=0.5", &sound);
    let long = d.0.join("long.wav");
    ffmpeg("-f lavfi -i sine=duration=9", &long);
    for format in VideoFormat::ALL {
        // Sound for the start, none that is left, and too much.
        for (file, start) in [(&sound, 0.0), (&sound, 3.0), (&long, 0.0)] {
            let path = d.0.join(format!("{format:?}.{}", format.extension()));
            let o = VideoOptions {
                format,
                width: 256,
                height: 144,
                fps: 25.0,
                space: "rec709".parse().unwrap(),
                audio: Some(Audio::File(file, start, 1.6)),
                timecode: None,
                mastering: None,
                coded: false,
            };
            let mut v = VideoWriter::create(&path, &o).unwrap();
            for _ in 0..40 {
                v.write(&vec![30000; 256 * 144 * 4]).unwrap();
            }
            v.finish().unwrap();
            let frames = Media::open(&path).unwrap().info().frames;
            assert_eq!(frames, 40, "{format:?} from {start}");
            let length = std::process::Command::new("ffprobe")
                .args(["-v", "error", "-show_entries", "format=duration"])
                .args(["-of", "csv=p=0"])
                .arg(&path)
                .output()
                .unwrap();
            let length: f32 = String::from_utf8_lossy(&length.stdout)
                .trim()
                .parse()
                .unwrap();
            assert!((length - 1.6).abs() < 0.05, "{format:?} lasts {length}");
        }
    }
}

#[test]
fn primaries_of_an_openexr_file_are_followed() {
    use crispen_core::math::{apply, to_f32};
    use exr::prelude::*;
    let dir = Dir::new("primaries");
    let light = [0.8f32, 0.3, 0.1];
    let read = |name: &str, primaries: [[f32; 2]; 4]| {
        let path = dir.0.join(name);
        let mut image = Image::from_channels(
            (4, 2),
            SpecificChannels::rgb(|_: Vec2<usize>| (light[0], light[1], light[2])),
        );
        let [red, green, blue, white] = primaries.map(|p| Vec2(p[0], p[1]));
        let named = attribute::Chromaticities {
            red,
            green,
            blue,
            white,
        };
        image.attributes.chromaticities = Some(named);
        image.write().to_file(&path).unwrap();
        let picture = load(&path).unwrap();
        let space = picture.space.unwrap();
        // As Rec.709 light.
        let m = space.gamut.convert_to(crispen_core::color::Gamut::Rec709);
        let p = picture.to_image().at(1, 1);
        assert_eq!(space.transfer, crispen_core::color::Transfer::Linear);
        apply(&to_f32(&m), [p[0], p[1], p[2]])
    };
    let white = [0.3127, 0.3290];
    let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
    // Those of Rec.709 in another order, which no color space has.
    let turned = read(
        "turned.exr",
        [[0.30, 0.60], [0.15, 0.06], [0.64, 0.33], white],
    );
    assert!(near(turned, [light[2], light[0], light[1]]), "{turned:?}");
    let usual = read(
        "usual.exr",
        [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], white],
    );
    assert!(near(usual, light), "{usual:?}");
    // Nonsense is ignored.
    let none = read("none.exr", [[0.0; 2]; 4]);
    assert!(near(none, light), "{none:?}");
}

#[test]
fn layers_of_an_openexr_file_can_be_read_alone() {
    use exr::prelude::*;
    let dir = Dir::new("layers");
    let path = dir.0.join("comp.exr");
    let samples = |k: f32| FlatSamples::F32((0..8).map(|i| i as f32 * 0.1 + k).collect());
    let channel = |name: &str, k: f32| AnyChannel::new(name, samples(k));
    let part = |name: &str, list: Vec<AnyChannel<FlatSamples>>| {
        Layer::new(
            (4, 2),
            LayerAttributes::named(name),
            Encoding::UNCOMPRESSED,
            AnyChannels::sort(list.into()),
        )
    };
    let main = part(
        "rgba",
        vec![
            channel("R", 0.0),
            channel("G", 0.0),
            channel("B", 0.0),
            channel("hero.R", 1.0),
            channel("hero.G", 2.0),
            channel("Z", 9.0),
        ],
    );
    let masks = part("masks", vec![channel("left", 5.0), channel("A", 6.0)]);
    let attributes = ImageAttributes::new(IntegerBounds::from_dimensions((4, 2)));
    let image = Image::from_layers(attributes, vec![main, masks]);
    image.write().to_file(&path).unwrap();

    let layers = Media::layers(&path).unwrap();
    for name in ["rgba.hero", "rgba.Z", "masks.left", "masks"] {
        assert!(layers.iter().any(|l| l == name), "{name} in {layers:?}");
    }
    let first = |layer: &str| {
        let mut m = Media::open_layer(&path, layer).unwrap();
        m.read(0).unwrap().to_image().at(1, 0)
    };
    let near = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
    assert!(near(first(""), [0.1, 0.1, 0.1, 1.0]));
    assert!(near(first("rgba.hero"), [1.1, 2.1, 0.0, 1.0]));
    assert!(near(first("masks.left"), [5.1; 4]));
    assert!(near(first("masks"), [0.0, 0.0, 0.0, 6.1]));
    let e = Media::open_layer(&path, "villain")
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("hero"), "{e}");
}

#[test]
fn renders_tell_which_object_covers_which_pixel() {
    use exr::prelude::*;
    let dir = Dir::new("cryptomatte");
    let (ball, floor) = (0x3f80_1234_u32, 0x4120_abcd_u32);
    // Ball alone, both, floor alone, nothing.
    let first = [ball, floor, floor, 0].map(f32::from_bits).to_vec();
    let second = [0, ball, 0, 0].map(f32::from_bits).to_vec();
    let channel = |name: &str, v: Vec<f32>| AnyChannel::new(name, FlatSamples::F32(v));
    let mut attributes = LayerAttributes::default();
    let mut tell = |key: &str, value: &str| {
        let key = Text::from(format!("cryptomatte/abc1234/{key}").as_str());
        attributes
            .other
            .insert(key, AttributeValue::Text(value.into()));
    };
    tell("name", "View.CryptoObject");
    tell("hash", "MurmurHash3_32");
    tell("conversion", "uint32_to_float32");
    tell("manifest", r#"{"Big/Ball":"3f801234","Floor":"4120abcd"}"#);
    let list = vec![
        channel("R", vec![0.5; 4]),
        channel("G", vec![0.5; 4]),
        channel("B", vec![0.5; 4]),
        channel("View.CryptoObject00.r", first),
        channel("View.CryptoObject00.g", vec![1.0, 0.75, 1.0, 0.0]),
        channel("View.CryptoObject00.b", second),
        channel("View.CryptoObject00.a", vec![0.0, 0.25, 0.0, 0.0]),
    ];
    let part = Layer::new(
        (4, 1),
        attributes,
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(list.into()),
    );
    let path = dir.0.join("render.exr");
    Image::from_layer(part).write().to_file(&path).unwrap();

    let layers = Media::layers(&path).unwrap();
    let ball = "View.CryptoObject/Big/Ball";
    assert!(layers.iter().any(|l| l == ball), "{layers:?}");
    let matte = |layer: &str| {
        let mut m = Media::open_layer(&path, layer).unwrap();
        let i = m.read(0).unwrap().to_image();
        [0, 1, 2, 3].map(|x| i.at(x, 0)[0])
    };
    assert_eq!(matte(ball), [1.0, 0.25, 0.0, 0.0]);
    assert_eq!(matte("View.CryptoObject/Floor"), [0.0, 0.75, 1.0, 0.0]);
    let seen = |x: f32| Media::objects_at(&path, 0, [x, 0.5]).unwrap();
    assert_eq!(seen(0.1), [ball]);
    assert_eq!(seen(0.3), ["View.CryptoObject/Floor"]);
    assert!(seen(0.9).is_empty());
}
