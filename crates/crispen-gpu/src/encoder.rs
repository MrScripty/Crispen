//! The image encoder of SAM 2.1: what the network that outlines objects makes of a
//! picture before anyone points at something in it. It takes nearly all of the time.
//!
//! The network is Hiera, a transformer in four stages. Each has half the grid
//! and twice the channels of the one before. There are several sizes of it.

use rayon::prelude::*;

use crate::context::{Context, GpuError};
use crate::layers::{Kind, Layers, Machine, Pad, Step};
use crate::network::Numbers;

/// Rows and columns of the picture that it looks at.
pub const PICTURE_SIDE: usize = 1024;

/// Rows and columns of tokens in the first stage.
const GRID: u32 = 256;
/// Groups of four channels in the last result, and in all.
const COARSE_GROUPS: u32 = 64 * 64 * 64;
pub(crate) const VIEW_GROUPS: u32 = 256 * 256 * 8 + 128 * 128 * 16 + COARSE_GROUPS;
/// Channels and sides of the three results, finest first.
const RESULTS: [(usize, usize); 3] = [(32, 256), (64, 128), (256, 64)];
/// The side of the squares that share what is known about places.
const KNOWN_SQUARE: usize = 8;

/// One of the sizes that the network comes in.
struct Size {
    /// Channels of the first stage, and of each head in all of them.
    channels: u32,
    head: u32,
    /// How many blocks each stage has, and the sides of the squares that tokens look
    /// around in.
    blocks: [u32; 4],
    squares: [u32; 4],
    /// Blocks whose tokens look at the whole picture.
    everywhere: [u32; 3],
    /// Rows and columns of what is known about places in the whole picture.
    known: usize,
}

/// Small and large.
const SIZES: [Size; 2] = [
    Size {
        channels: 96,
        head: 96,
        blocks: [1, 2, 11, 2],
        squares: [8, 4, 14, 7],
        everywhere: [7, 10, 13],
        known: 7,
    },
    Size {
        channels: 144,
        head: 72,
        blocks: [2, 6, 36, 4],
        squares: [8, 4, 16, 8],
        everywhere: [23, 33, 43],
        known: 7,
    },
];

impl Size {
    /// Heads get room for channels that come in whole sixteens, as matrix units need them.
    fn pad(&self) -> Pad {
        Pad {
            own: self.head,
            room: self.head.next_multiple_of(16),
        }
    }

    fn places(&self) -> Places {
        let area = GRID * GRID;
        let next = area * self.channels / 4;
        // What attention finds has room to spare in every head, too.
        let work = next + area * self.pad().all(self.channels) / 4;
        // Tokens by themselves become four times as wide. Queries, keys and values are
        // less, but their scores are behind them. Those of squares are for all heads.
        let mut most = area * self.channels;
        let (mut side, mut square, mut channels) = (GRID, self.squares[0], self.channels);
        for (stage, now) in self.squares.into_iter().enumerate() {
            for (side, square, to, shrink) in [
                (side, square, self.channels << stage, stage.min(1) as u32),
                (GRID >> stage, now, self.channels << stage, 0),
            ] {
                let filled = side.next_multiple_of(square);
                let heads = to / self.head;
                let tokens = filled * filled;
                let fours = ((square >> shrink).pow(2)).div_ceil(4);
                let keys = (square * square).div_ceil(4);
                let scores = (filled / square).pow(2) * fours * keys * 4 * heads;
                most = most.max(tokens * heads * self.pad().room * 3 / 4 + scores);
            }
            (side, square, channels) = (GRID >> stage, now, self.channels << stage);
        }
        // Those of the whole grid are for one head after the other.
        let whole = 64 * 64;
        let room = channels / 2 / self.head * self.pad().room;
        let found = whole * (room + 64);
        most = most.max(whole * room * 3 / 4 + whole * whole / 4 + found);
        Places {
            next,
            work,
            result: work + most,
        }
    }
}

/// Places for values, in groups of four channels. Tokens are at the start.
#[derive(Clone, Copy)]
struct Places {
    next: u32,
    work: u32,
    result: u32,
}

const TOKENS: u32 = 0;

impl Places {
    /// Where each result starts.
    fn starts(&self) -> [u32; 3] {
        let middle = self.result + 256 * 256 * 8;
        [self.result, middle, middle + 128 * 128 * 16]
    }

    fn total(&self) -> u32 {
        self.result + VIEW_GROUPS
    }
}

/// What the network made of a picture. It stays on the GPU, since the others need it there.
#[derive(Debug, Clone)]
pub struct Studied {
    /// The two finer results, one after the other.
    pub(crate) fine: wgpu::Buffer,
    pub(crate) coarse: wgpu::Buffer,
}

impl Studied {
    /// Whether this is of a network with the same numbers.
    pub(crate) fn fits(&self, numbers: Numbers) -> bool {
        let sizes = [VIEW_GROUPS - COARSE_GROUPS, COARSE_GROUPS];
        [&self.fine, &self.coarse].map(|b| b.size())
            == sizes.map(|s| u64::from(s) * numbers.group())
    }

    /// All results, each place by place with all its channels.
    #[cfg(test)]
    pub(crate) fn read(&self, ctx: &Context, numbers: Numbers) -> Vec<f32> {
        let read = |b: &wgpu::Buffer| {
            let groups = (b.size() / numbers.group()) as usize;
            numbers.read(ctx, b, 0, groups).unwrap().into_flattened()
        };
        [read(&self.fine), read(&self.coarse)].concat()
    }

    #[cfg(test)]
    pub(crate) fn of(ctx: &Context, numbers: Numbers, fine: &[f32], coarse: &[f32]) -> Self {
        let [fine, coarse] = [fine, coarse].map(|v| {
            let bytes = numbers.pack(v);
            let b = crate::layers::keeping(&ctx.device, bytes.len() as u64);
            ctx.queue.write_buffer(&b, 0, &bytes);
            b
        });
        Self { fine, coarse }
    }
}

pub struct ObjectEncoder {
    machine: Machine,
    places: Places,
}

impl ObjectEncoder {
    /// From the safetensors file of the whole network. `None` if it is not one of those
    /// that this was written for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, file: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), file)
    }

    pub(crate) fn with_numbers(ctx: &Context, numbers: Numbers, file: &[u8]) -> Option<Self> {
        let mut layers = Layers::of_safetensors(file)?;
        let first = format!("{BACKBONE}.patch_embed.projection.bias");
        let size = SIZES
            .iter()
            .find(|s| layers.named(&first, s.channels as usize).is_some())?;
        let places = size.places();
        if !Machine::fits(ctx, numbers, places.total()) {
            return None;
        }
        network(&mut layers, size, places)?;
        let parts = layers.finish()?;
        let mut machine = Machine::new(ctx, numbers, parts, size.pad(), places.total())?;
        // Pictures are studied ahead while the object is followed on earlier ones.
        machine.patient = true;
        Some(Self { machine, places })
    }

    /// Study a picture of [`PICTURE_SIDE`]² pixels, scaled as the network expects.
    pub fn run(&self, picture: &[[f32; 4]]) -> Result<Studied, GpuError> {
        if picture.len() != PICTURE_SIDE * PICTURE_SIDE {
            return Err(GpuError::BadPixels);
        }
        let Places { work, result, .. } = self.places;
        let fine = VIEW_GROUPS - COARSE_GROUPS;
        let results = [(result, fine), (result + fine, COARSE_GROUPS)];
        let [fine, coarse] = (self.machine).run_to_keep(&[(work, picture)], &[], results)?;
        Ok(Studied { fine, coarse })
    }
}

const BACKBONE: &str = "vision_encoder.backbone";

fn network(l: &mut Layers, size: &Size, at: Places) -> Option<()> {
    let first = size.channels as usize;
    let mut before = (GRID, size.channels);
    let patch = format!("{BACKBONE}.patch_embed.projection");
    let kernel = l.named(&format!("{patch}.weight"), first * 3 * 49)?;
    let known = known_places(l, size)?;
    let s = Step {
        size: [GRID; 2],
        from: [PICTURE_SIDE as u32; 2],
        groups_out: size.channels / 4,
        weights: l.blocks(first, 3, 49, |o, i, tap| kernel[(o * 3 + i) * 49 + tap]),
        offsets: l.offsets(&format!("{patch}.bias"), first)?,
        src: at.work,
        dst: TOKENS,
        plus: l.vectors(&known),
        heads: 3,
        queries: 4,
        keys: 7,
        ..Step::default()
    };
    l.steps.push((Kind::Patches, s));
    let mut number = 0;
    for (stage, blocks) in size.blocks.into_iter().enumerate() {
        let now = (GRID >> stage, size.channels << stage);
        for i in 0..blocks {
            let square = match (size.everywhere.contains(&number), i) {
                (true, _) => None,
                // The first block still has the squares of the stage before.
                (_, 0) => Some(size.squares[stage.saturating_sub(1)]),
                _ => Some(size.squares[stage]),
            };
            let name = format!("{BACKBONE}.blocks.{number}");
            block(l, &name, size.pad(), at, before, now, square)?;
            before = now;
            number += 1;
        }
        result(l, stage, at, now)?;
    }
    Some(())
}

/// What the network knows about each place of the grid: something about the whole
/// picture, which is enlarged, and something that repeats in every square.
fn known_places(l: &Layers, size: &Size) -> Option<Vec<f32>> {
    let (channels, side) = (size.channels as usize, size.known);
    let whole = l.named(&format!("{BACKBONE}.pos_embed"), channels * side * side)?;
    let square = channels * KNOWN_SQUARE * KNOWN_SQUARE;
    let square = l.named(&format!("{BACKBONE}.pos_embed_window"), square)?;
    let grid = GRID as usize;
    // Four places around each and their shares, by the cubic curve of Keys with -0.75,
    // which is what the network was trained with.
    let around: Vec<[(usize, f32); 4]> = (0..grid)
        .map(|i| {
            let at = (i as f32 + 0.5) * side as f32 / grid as f32 - 0.5;
            let near = at.floor();
            std::array::from_fn(|k| {
                let place = near + k as f32 - 1.0;
                let d = (at - place).abs();
                let share = if d <= 1.0 {
                    (1.25 * d - 2.25) * d * d + 1.0
                } else {
                    ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0
                };
                (place.clamp(0.0, side as f32 - 1.0) as usize, share)
            })
        })
        .collect();
    let value = |i: usize| {
        let (c, x, y) = (i % channels, i / channels % grid, i / channels / grid);
        let row = |r: usize| {
            let row = &whole[(c * side + r) * side..][..side];
            around[x].iter().map(|(n, s)| row[*n] * s).sum::<f32>()
        };
        let wide: f32 = around[y].iter().map(|(n, s)| row(*n) * s).sum();
        let [x, y] = [x, y].map(|v| v % KNOWN_SQUARE);
        wide + square[(c * KNOWN_SQUARE + y) * KNOWN_SQUARE + x]
    };
    Some(
        (0..grid * grid * channels)
            .into_par_iter()
            .map(value)
            .collect(),
    )
}

/// Attention, and two layers for each token by itself. Both are added to what
/// went in. `square` is `None` when tokens look at the whole grid.
fn block(
    l: &mut Layers,
    name: &str,
    pad: Pad,
    Places { next, work, .. }: Places,
    (side, channels): (u32, u32),
    (new_side, new_channels): (u32, u32),
    square: Option<u32>,
) -> Option<()> {
    let shrinks = new_side != side;
    // The grid is filled up to whole squares.
    let filled = square.map_or(side, |s| side.next_multiple_of(s));
    let part = |p: &str| format!("{name}.{p}");
    let norm = part("layer_norm1");
    let grids = [[side; 2], [filled; 2]];
    let mut normed = next;
    if shrinks {
        // The shortcut takes the grid as it is.
        l.norm(&norm, channels, [[side; 2]; 2], [TOKENS, next])?;
        if filled != side {
            normed = next + side * side * channels / 4;
            l.norm(&norm, channels, grids, [TOKENS, normed])?;
        }
        let to = [channels, new_channels];
        l.named_linear(&part("proj"), [side; 2], to, [next, work])?;
        let s = Step {
            size: [new_side; 2],
            from: [side; 2],
            groups_out: new_channels / 4,
            src: work,
            dst: TOKENS,
            ..Step::default()
        };
        l.steps.push((Kind::Pool, s));
    } else {
        l.norm(&norm, channels, grids, [TOKENS, next])?;
    }
    let three = [channels, new_channels * 3];
    l.linear_to_heads(&part("attn.qkv"), pad, [filled; 2], three, [normed, work])?;
    let whole = square.is_none();
    let square = square.unwrap_or(side);
    let heads = new_channels / pad.own;
    let s = Step {
        size: [new_side; 2],
        from: [filled; 2],
        special: shrinks as u32,
        heads,
        queries: square,
        keys: square,
        count: square * square,
        // Behind the queries, keys and values.
        scores: work + filled * filled * heads * pad.room * 3 / 4,
        together: if whole { 1 } else { heads },
        src: work,
        dst: next,
        ..Step::default()
    };
    l.attention(s);
    let size = [new_side; 2];
    let same = [new_channels; 2];
    l.linear_from_heads(&part("attn.proj"), pad, size, same, [next, TOKENS])?;
    l.last().plus = TOKENS;

    let norm = part("layer_norm2");
    l.norm(&norm, new_channels, [size; 2], [TOKENS, next])?;
    let wide = [new_channels, new_channels * 4];
    l.named_linear(&part("mlp.proj_in"), size, wide, [next, work])?;
    l.last().special = 1;
    let back = [wide[1], wide[0]];
    l.named_linear(&part("mlp.proj_out"), size, back, [work, TOKENS])?;
    l.last().plus = TOKENS;
    Some(())
}

/// What is kept of a stage.
fn result(l: &mut Layers, stage: usize, at: Places, (side, channels): (u32, u32)) -> Option<()> {
    let neck = format!("vision_encoder.neck.convs.{}", 3 - stage);
    let (work, starts) = (at.work, at.starts());
    let dst = if stage == 2 { starts[2] } else { work };
    l.named_linear(&neck, [side; 2], [channels, 256], [TOKENS, dst])?;
    if stage < 2 {
        let name = format!("mask_decoder.conv_s{stage}");
        let to = RESULTS[stage].0 as u32;
        l.named_linear(&name, [side; 2], [256, to], [work, starts[stage]])?;
    }
    if stage == 3 {
        let s = Step {
            size: [side * 2; 2],
            from: [side; 2],
            groups_out: 64,
            offsets: l.offsets("no_memory_embedding", 256)?,
            src: work,
            dst: starts[2],
            ..Step::default()
        };
        l.steps.push((Kind::Join, s));
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_files_are_refused() {
        let Ok(ctx) = Context::headless() else {
            return;
        };
        assert!(ObjectEncoder::new(&ctx, &[]).is_none());
        assert!(ObjectEncoder::new(&ctx, b"something else").is_none());
    }

    #[test]
    fn every_size_gives_the_right_results() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let folder = std::path::Path::new(&folder);
        let side = PICTURE_SIDE;
        let picture: Vec<[f32; 4]> = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side, i / side);
                let (u, v) = (x as f32, y as f32);
                let check = ((x / 64 + y / 64) % 2) as f32;
                let red = (u / 37.0).sin() + 0.3 * check;
                let green = (v / 51.0).cos() * (u / 90.0).sin();
                [red, green, (u + v) / 1024.0 - 1.0, 0.0]
            })
            .collect();
        let ctx = Context::headless().unwrap();
        for (name, wanted) in REFERENCE {
            let Ok(file) = std::fs::read(folder.join(name).join("model.safetensors")) else {
                eprintln!("skipped: {name} is not there");
                continue;
            };
            for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
                let e = ObjectEncoder::with_numbers(&ctx, numbers, &file).unwrap();
                assert!(matches!(e.run(&picture[1..]), Err(GpuError::BadPixels)));
                let out = e.run(&picture).unwrap();
                assert!(out.fits(numbers));
                let out = out.read(&ctx, numbers);
                for ((part, [channel, y, x]), want) in PLACES.into_iter().zip(wanted) {
                    let start: usize = RESULTS[..part].iter().map(|(c, s)| c * s * s).sum();
                    let (channels, side) = RESULTS[part];
                    let got = out[start + (y * side + x) * channels + channel];
                    assert!(
                        (got - want).abs() < 0.015,
                        "{name} {part} {channel} {y} {x}: {got} {want}"
                    );
                }
            }
        }
    }

    /// Result, then channel, row and column in it.
    const PLACES: [(usize, [usize; 3]); 9] = [
        (0, [0, 0, 0]),
        (0, [31, 255, 255]),
        (0, [17, 85, 128]),
        (1, [0, 0, 0]),
        (1, [63, 127, 127]),
        (1, [33, 42, 64]),
        (2, [0, 0, 0]),
        (2, [255, 63, 63]),
        (2, [129, 21, 32]),
    ];
    /// From ONNX Runtime for the small network, and for all from a separate program in
    /// double precision.
    const REFERENCE: [(&str, [f32; 9]); 2] = [
        (
            "sam2.1_small",
            [
                0.02183, 0.11841, 0.09646, 0.10342, 0.03328, 0.03061, -0.18941, -1.10727, 0.53727,
            ],
        ),
        (
            "sam2.1_large",
            [
                0.38215, -0.02986, -0.06358, 0.39954, 0.15404, 0.07621, -0.90324, 0.16489, -0.40983,
            ],
        ),
    ];
}
