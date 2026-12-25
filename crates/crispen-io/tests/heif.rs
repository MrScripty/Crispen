//! Pictures as phones store them: many tiles, turned, with transparency beside them.

use std::io::Write;
use std::process::{Command, Stdio};

use crispen_core::color::{Gamut, Transfer};
use crispen_core::yuv::YuvFormat;
use crispen_io::load;

const TILE: usize = 64;
const COLUMNS: usize = 3;
const ROWS: usize = 2;
const W: usize = 150;
const H: usize = 100;

/// Compress planes without loss.
fn hevc(format: &str, w: usize, h: usize, planes: &[u8]) -> Vec<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "rawvideo", "-pix_fmt", format])
        .args(["-s", &format!("{w}x{h}"), "-i", "pipe:0", "-c:v", "libx265"])
        .args(["-x265-params", "lossless=1:log-level=error"])
        .args(["-f", "hevc", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(planes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    // Split at the start codes.
    let b = out.stdout;
    let starts: Vec<usize> = (0..b.len() - 3)
        .filter(|i| b[*i..*i + 3] == [0, 0, 1])
        .collect();
    let ends = starts.iter().skip(1).copied().chain([b.len()]);
    let part = |(from, to): (&usize, usize)| {
        let end = b[..to].iter().rposition(|v| *v != 0).unwrap() + 1;
        b[from + 3..end].to_vec()
    };
    starts.iter().zip(ends).map(part).collect()
}

fn named(name: &[u8; 4], content: &[u8]) -> Vec<u8> {
    [&(content.len() as u32 + 8).to_be_bytes(), name, content].concat()
}

fn kind(nal: &[u8]) -> u8 {
    nal[0] >> 1 & 63
}

fn settings(nals: &[Vec<u8>]) -> Vec<u8> {
    let sets: Vec<_> = nals
        .iter()
        .filter(|n| (32..=34).contains(&kind(n)))
        .collect();
    let mut b = vec![1; 21];
    b.extend([3, sets.len() as u8]);
    for n in sets {
        b.extend([kind(n), 0, 1]);
        b.extend((n.len() as u16).to_be_bytes());
        b.extend(n);
    }
    named(b"hvcC", &b)
}

fn slices(nals: &[Vec<u8>]) -> Vec<u8> {
    let slices = nals.iter().filter(|n| kind(n) < 32);
    slices
        .flat_map(|n| [&(n.len() as u32).to_be_bytes()[..], n].concat())
        .collect()
}

#[test]
fn tiles_are_joined_turned_and_transparent() {
    if !crispen_io::ffmpeg_available() {
        eprintln!("skipped: FFmpeg is not installed");
        return;
    }
    // One large picture that is more than the tiles show.
    let layout = YuvFormat::parse("yuv420p", "pc", "left", [0.299, 0.114]).unwrap();
    let luma = |x: usize, y: usize| (40 + x + y / 2) as u8;
    let blue = |x: usize, y: usize| (110 + x / 4 + y / 8) as u8;
    let red = |x: usize, y: usize| (140 - x / 5 + y / 4) as u8;
    let plane = |w: usize, h: usize, at: [usize; 2], f: &dyn Fn(usize, usize) -> u8| {
        let all = (0..w * h).map(|i| f(at[0] + i % w, at[1] + i / w));
        all.collect::<Vec<_>>()
    };
    let part = |w: usize, h: usize, [x, y]: [usize; 2]| {
        let half = [x / 2, y / 2];
        let [cw, ch] = layout.chroma_size(w, h);
        let [cb, cr] = [&blue as &dyn Fn(_, _) -> _, &red].map(|f| plane(cw, ch, half, f));
        [plane(w, h, [x, y], &luma), cb, cr].concat()
    };
    let whole = layout.to_image(&part(W, H, [0, 0]), W as u32, H as u32);

    let mut data = Vec::new();
    let mut items = Vec::new();
    let mut add = |name: &[u8; 4], bytes: Vec<u8>| {
        items.push((*name, data.len(), bytes.len()));
        data.extend(bytes);
    };
    let mut set = Vec::new();
    for i in 0..COLUMNS * ROWS {
        let at = [i % COLUMNS * TILE, i / COLUMNS * TILE];
        let nals = hevc("yuv420p", TILE, TILE, &part(TILE, TILE, at));
        set = settings(&nals);
        add(b"hvc1", slices(&nals));
    }
    let clear = |x: usize, y: usize| (255 - x - y / 2) as u8;
    let alpha = hevc("gray", W, H, &plane(W, H, [0, 0], &clear));
    let grid = [
        0,
        0,
        ROWS as u8 - 1,
        COLUMNS as u8 - 1,
        0,
        W as u8,
        0,
        H as u8,
    ];
    add(b"grid", grid.to_vec());
    add(b"hvc1", slices(&alpha));
    let (grid, transparency) = (items.len() as u16 - 1, items.len() as u16);

    let mut iinf = [&[0; 4][..], &(items.len() as u16).to_be_bytes()].concat();
    let mut iloc = [
        &[1, 0, 0, 0, 0x44, 0][..],
        &(items.len() as u16).to_be_bytes(),
    ]
    .concat();
    for (i, (name, from, length)) in items.iter().enumerate() {
        let id = (i as u16 + 1).to_be_bytes();
        let entry = [&[2, 0, 0, 0][..], &id, &[0, 0], name, &[0]].concat();
        iinf.extend(named(b"infe", &entry));
        iloc.extend([&id[..], &[0, 1, 0, 0, 0, 1]].concat());
        iloc.extend((*from as u32).to_be_bytes());
        iloc.extend((*length as u32).to_be_bytes());
    }
    let aux = b"\0\0\0\0urn:mpeg:hevc:2015:auxid:1\0";
    let properties = [
        set,
        settings(&alpha),
        // Display P3 with the curve of sRGB and full range.
        named(
            b"colr",
            &[&b"nclx"[..], &[0, 12, 0, 13, 0, 6, 0x80]].concat(),
        ),
        named(b"irot", &[1]),
        named(b"auxC", aux),
    ];
    let tiles = COLUMNS * ROWS;
    let mut ipma = [&[0; 4][..], &(items.len() as u32).to_be_bytes()].concat();
    for id in 1..=tiles as u8 {
        ipma.extend([0, id, 1, 0x81]);
    }
    ipma.extend([0, grid as u8, 2, 3, 0x84]);
    ipma.extend([0, transparency as u8, 2, 0x82, 5]);
    let iprp = [named(b"ipco", &properties.concat()), named(b"ipma", &ipma)].concat();
    let link = |name, from: u16, to: Vec<u16>| {
        let numbers = [from, to.len() as u16].into_iter().chain(to);
        named(
            name,
            &numbers.flat_map(u16::to_be_bytes).collect::<Vec<_>>(),
        )
    };
    let iref = [
        vec![0; 4],
        link(b"dimg", grid, (1..=tiles as u16).collect()),
        link(b"auxl", transparency, vec![grid]),
    ];
    let meta = [
        vec![0; 4],
        named(b"pitm", &[&[0; 4][..], &grid.to_be_bytes()].concat()),
        named(b"iinf", &iinf),
        named(b"iloc", &iloc),
        named(b"iprp", &iprp),
        named(b"iref", &iref.concat()),
        named(b"idat", &data),
    ];
    let file = [
        named(b"ftyp", b"heic\0\0\0\0mif1heic"),
        named(b"meta", &meta.concat()),
    ]
    .concat();
    let path = std::env::temp_dir().join(format!("crispen-heif-{}.heic", std::process::id()));
    std::fs::write(&path, &file).unwrap();
    let got = load(&path);
    // Without its end.
    std::fs::write(&path, &file[..file.len() - 9]).unwrap();
    let short = load(&path);
    std::fs::remove_file(&path).unwrap();
    assert!(short.is_err());

    let got = got.unwrap();
    // A quarter turn to the left.
    assert_eq!((got.width as usize, got.height as usize), (H, W));
    let space = got.space.unwrap();
    assert_eq!(
        (space.gamut, space.transfer),
        (Gamut::P3D65, Transfer::Srgb)
    );
    let got = got.to_image();
    for y in 0..H {
        for x in 0..W {
            let mut want = whole.at(x as u32, y as u32).map(|v| v.clamp(0.0, 1.0));
            want[3] = clear(x, y) as f32 / 255.0;
            let have = got.at(y as u32, (W - 1 - x) as u32);
            let near = |c: usize| (have[c] - want[c]).abs() < 2e-5;
            assert!((0..4).all(near), "{x} {y}: {have:?} instead of {want:?}");
        }
    }
}
