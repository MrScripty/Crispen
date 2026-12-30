//! The image encoder of SAM 2.1 (small): what the network that outlines objects
//! makes of a picture before anyone points at something in it. It takes nearly
//! all of the time, and there is a lot less of it on the GPU.
//!
//! The network is Hiera, a transformer in four stages. Each has half the grid
//! and twice the channels of the one before.

use crate::context::{Context, GpuError};
use crate::layers::{Kind, Layers, Machine, Step};
use crate::network::Numbers;

/// Rows and columns of the picture that it looks at.
pub const PICTURE_SIDE: usize = 1024;

/// Rows and columns of tokens, channels and blocks of the stages.
const STAGES: [(u32, u32, u32); 4] = [(256, 96, 1), (128, 192, 2), (64, 384, 11), (32, 768, 2)];
/// Sides of the squares that tokens look around in, by stage.
const SQUARES: [u32; 4] = [8, 4, 14, 7];
/// Blocks whose tokens look at the whole picture.
const EVERYWHERE: [u32; 3] = [7, 10, 13];
/// Channels of each head.
const HEAD: u32 = 96;
/// Groups of four channels in all results.
pub(crate) const VIEW_GROUPS: u32 = TOTAL - RESULT;
/// Channels and sides of the three results, finest first.
const RESULTS: [(usize, usize); 3] = [(32, 256), (64, 128), (256, 64)];

/// Places for values, in groups of four channels.
const TOKENS: u32 = 0;
const NEXT: u32 = 256 * 256 * 24;
const WORK: u32 = NEXT + 256 * 256 * 24;
/// Behind the most queries, keys and values, and their scores: in 32² squares, two heads
/// score 4×4 queries by 8×8 keys.
const RESULT: u32 = WORK + 256 * 256 * 144 + 32 * 32 * 2 * 4 * 64;
/// Where each result starts.
const STARTS: [u32; 3] = [
    RESULT,
    RESULT + 256 * 256 * 8,
    RESULT + 256 * 256 * 8 + 128 * 128 * 16,
];
const TOTAL: u32 = STARTS[2] + 64 * 64 * 64;

pub struct ObjectEncoder(Machine);

impl ObjectEncoder {
    /// From the encoder's ONNX file and the one with its weights. `None` if they
    /// are not of the network that this was written for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, structure: &[u8], weights: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), structure, weights)
    }

    fn with_numbers(
        ctx: &Context,
        numbers: Numbers,
        structure: &[u8],
        weights: &[u8],
    ) -> Option<Self> {
        if !Machine::fits(ctx, numbers, TOTAL) {
            return None;
        }
        let mut layers = Layers::new(structure, weights)?;
        network(&mut layers)?;
        let parts = layers.finish()?;
        let mut machine = Machine::new(ctx, numbers, parts, HEAD, TOTAL)?;
        // Pictures are studied ahead while the object is followed on earlier ones.
        machine.patient = true;
        Some(Self(machine))
    }

    /// Study a picture of [`PICTURE_SIDE`]² pixels, scaled as the network expects.
    /// The three results follow each other, each place by place with all its channels.
    pub fn run(&self, picture: &[[f32; 4]]) -> Result<Vec<f32>, GpuError> {
        if picture.len() != PICTURE_SIDE * PICTURE_SIDE {
            return Err(GpuError::BadPixels);
        }
        let out = self.0.run(&[(WORK, picture)], RESULT..TOTAL)?;
        Ok(out.into_flattened())
    }
}

fn network(l: &mut Layers) -> Option<()> {
    const BACKBONE: &str = "model.vision_encoder.backbone";
    let mut before = STAGES[0];
    let patch = format!("{BACKBONE}.patch_embed.projection");
    let kernel = l.named(&format!("{patch}.weight"), 96 * 3 * 49)?;
    let known = "/vision_encoder/backbone/Transpose_output_0";
    let s = Step {
        size: [256; 2],
        from: [PICTURE_SIDE as u32; 2],
        groups_out: 24,
        weights: l.blocks(96, 3, 49, |o, i, tap| kernel[(o * 3 + i) * 49 + tap]),
        offsets: l.offsets(&format!("{patch}.bias"), 96)?,
        src: WORK,
        dst: TOKENS,
        plus: l.offsets(known, 256 * 256 * 96)?,
        heads: 3,
        queries: 4,
        keys: 7,
        ..Step::default()
    };
    l.steps.push((Kind::Patches, s));
    let mut number = 0;
    for (stage, now) in STAGES.into_iter().enumerate() {
        for i in 0..now.2 {
            let square = match (EVERYWHERE.contains(&number), i) {
                (true, _) => None,
                // The first block still has the squares of the stage before.
                (_, 0) => Some(SQUARES[stage.saturating_sub(1)]),
                _ => Some(SQUARES[stage]),
            };
            block(
                l,
                &format!("{BACKBONE}.blocks.{number}"),
                before,
                now,
                square,
            )?;
            before = now;
            number += 1;
        }
        result(l, stage, now)?;
    }
    Some(())
}

/// Attention, and two layers for each token by itself. Both are added to what
/// went in. `square` is `None` when tokens look at the whole grid.
fn block(
    l: &mut Layers,
    name: &str,
    (side, channels, _): (u32, u32, u32),
    (new_side, new_channels, _): (u32, u32, u32),
    square: Option<u32>,
) -> Option<()> {
    let shrinks = new_side != side;
    // The grid is filled up to whole squares.
    let filled = square.map_or(side, |s| side.next_multiple_of(s));
    let norm = format!("{name}.layer_norm1");
    let grids = [[side; 2], [filled; 2]];
    let mut normed = NEXT;
    if shrinks {
        // The shortcut takes the grid as it is.
        l.norm(&norm, channels, [[side; 2]; 2], [TOKENS, NEXT])?;
        if filled != side {
            normed = NEXT + side * side * channels / 4;
            l.norm(&norm, channels, grids, [TOKENS, normed])?;
        }
        let bias = format!("{name}.proj.bias");
        let to = [channels, new_channels];
        l.linear(&bias, None, [side; 2], to, [NEXT, WORK])?;
        let s = Step {
            size: [new_side; 2],
            from: [side; 2],
            groups_out: new_channels / 4,
            src: WORK,
            dst: TOKENS,
            ..Step::default()
        };
        l.steps.push((Kind::Pool, s));
    } else {
        l.norm(&norm, channels, grids, [TOKENS, NEXT])?;
    }
    let bias = format!("{name}.attn.qkv.bias");
    let three = [channels, new_channels * 3];
    l.linear(&bias, None, [filled; 2], three, [normed, WORK])?;
    let whole = square.is_none();
    let square = square.unwrap_or(side);
    let heads = new_channels / HEAD;
    let s = Step {
        size: [new_side; 2],
        from: [filled; 2],
        special: shrinks as u32,
        heads,
        queries: square,
        keys: square,
        count: square * square,
        // Behind the queries, keys and values. Those of the whole grid take most of the
        // room up to the results.
        scores: WORK + filled * filled * new_channels * 3 / 4,
        together: if whole { 1 } else { heads },
        src: WORK,
        dst: NEXT,
        ..Step::default()
    };
    l.attention(s);
    let size = [new_side; 2];
    let bias = format!("{name}.attn.proj.bias");
    l.linear(&bias, None, size, [new_channels; 2], [NEXT, TOKENS])?;
    l.last().plus = TOKENS;

    let norm = format!("{name}.layer_norm2");
    l.norm(&norm, new_channels, [size; 2], [TOKENS, NEXT])?;
    let wide = [new_channels, new_channels * 4];
    let bias = format!("{name}.mlp.proj_in.bias");
    l.linear(&bias, None, size, wide, [NEXT, WORK])?;
    l.last().special = 1;
    let bias = format!("{name}.mlp.proj_out.bias");
    l.linear(&bias, None, size, [wide[1], wide[0]], [WORK, TOKENS])?;
    l.last().plus = TOKENS;
    Some(())
}

/// What is kept of a stage.
fn result(l: &mut Layers, stage: usize, (side, channels, _): (u32, u32, u32)) -> Option<()> {
    let neck = format!("model.vision_encoder.neck.convs.{}", 3 - stage);
    let dst = if stage == 2 { STARTS[2] } else { WORK };
    l.named_linear(&neck, [side; 2], [channels, 256], [TOKENS, dst])?;
    if stage < 2 {
        let name = format!("model.mask_decoder.conv_s{stage}");
        let to = RESULTS[stage].0 as u32;
        l.named_linear(&name, [side; 2], [256, to], [WORK, STARTS[stage]])?;
    }
    if stage == 3 {
        let s = Step {
            size: [side * 2; 2],
            from: [side; 2],
            groups_out: 64,
            offsets: l.offsets("model.no_memory_embedding", 256)?,
            src: WORK,
            dst: STARTS[2],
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
        assert!(ObjectEncoder::new(&ctx, &[], &[]).is_none());
        assert!(ObjectEncoder::new(&ctx, b"something else", &[]).is_none());
    }

    #[test]
    fn results_are_those_of_onnx_runtime() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let folder = std::path::Path::new(&folder).join("sam2.1_small");
        let read = |name| std::fs::read(folder.join(name)).unwrap();
        let (structure, weights) = (
            read("vision_encoder.onnx"),
            read("vision_encoder.onnx_data"),
        );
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
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let e = ObjectEncoder::with_numbers(&ctx, numbers, &structure, &weights).unwrap();
            assert!(matches!(e.run(&picture[1..]), Err(GpuError::BadPixels)));
            let out = e.run(&picture).unwrap();
            for (part, [channel, y, x], want) in REFERENCE {
                let start: usize = RESULTS[..part].iter().map(|(c, s)| c * s * s).sum();
                let (channels, side) = RESULTS[part];
                let got = out[start + (y * side + x) * channels + channel];
                assert!(
                    (got - want).abs() < 0.015,
                    "{part} {channel} {y} {x}: {got} {want}"
                );
            }
        }
    }

    /// Result, then channel, row and column in it.
    const REFERENCE: [(usize, [usize; 3], f32); 9] = [
        (0, [0, 0, 0], 0.02183),
        (0, [31, 255, 255], 0.11841),
        (0, [17, 85, 128], 0.09646),
        (1, [0, 0, 0], 0.10342),
        (1, [63, 127, 127], 0.03328),
        (1, [33, 42, 64], 0.03061),
        (2, [0, 0, 0], -0.18941),
        (2, [255, 63, 63], -1.10727),
        (2, [129, 21, 32], 0.53727),
    ];
}
