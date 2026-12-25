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
