//! Depth Anything V2 (small): how near everything in a picture is.
//!
//! A vision transformer looks at squares of 14 pixels. What it knows after every
//! third block is brought to four sizes and joined from the coarsest to the finest.

use crate::context::{Context, GpuError};
use crate::layers::{Kind, Layers, Machine, Step};
use crate::network::Numbers;

/// Rows and columns of the picture that it looks at, the size it was trained with.
pub const DEPTH_PICTURE_SIDE: usize = 518;

const SIDE: u32 = 37;
const CHANNELS: u32 = 384;
const HEAD: u32 = 64;
/// One token for each square of the picture, and one that stands for all of it.
const TOKENS: u32 = SIDE * SIDE + 1;
/// Tokens are worked on in fours. The last two mean nothing.
const ROW: [u32; 2] = [TOKENS.next_multiple_of(4), 1];
/// Channels and side of the four sizes, finest first.
const SIZES: [(u32, u32); 4] = [(48, 148), (96, 74), (192, 37), (384, 19)];
/// Channels of all sizes while they are joined.
const JOINED: u32 = 64;

/// Places for values, in groups of four channels.
const NOW: u32 = 0;
const NEXT: u32 = NOW + ROW[0] * CHANNELS / 4;
/// The four sizes.
const KEPT: [u32; 4] = [
    NEXT + ROW[0] * CHANNELS / 4,
    NEXT + ROW[0] * CHANNELS / 4 + 148 * 148 * 16,
    NEXT + ROW[0] * CHANNELS / 4 + (148 * 148 + 74 * 74) * 16,
    NEXT + ROW[0] * CHANNELS / 4 + (148 * 148 + 74 * 74 + 37 * 37) * 16,
];
const WORK: u32 = KEPT[3] + 19 * 19 * 16;
const WORK_SIZE: u32 = (DEPTH_PICTURE_SIDE * DEPTH_PICTURE_SIDE) as u32 * 8;
const MORE: u32 = WORK + WORK_SIZE;
const TOTAL: u32 = MORE + WORK_SIZE;

pub struct DepthNetwork {
    machine: Machine,
    /// The tokens after those of the picture.
    rest: Vec<[f32; 4]>,
}

impl DepthNetwork {
    /// From its ONNX file. `None` if it is not of the network that this was written
    /// for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, file: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), file)
    }

    fn with_numbers(ctx: &Context, numbers: Numbers, file: &[u8]) -> Option<Self> {
        if !Machine::fits(ctx, numbers, TOTAL) {
            return None;
        }
        let mut l = Layers::new(file, &[])?;
        network(&mut l)?;
        let count = CHANNELS as usize;
        let mut rest = l.named("pretrained.cls_token", count)?;
        let place = l.named("onnx::Concat_1747", count)?;
        rest.iter_mut().zip(place).for_each(|(r, p)| *r += p);
        rest.resize((ROW[0] - SIDE * SIDE) as usize * count, 0.0);
        let parts = l.finish()?;
        Some(Self {
            machine: Machine::new(ctx, numbers, parts, HEAD, TOTAL)?,
            rest: rest.as_chunks().0.to_vec(),
        })
    }

    /// Judge a picture of [`DEPTH_PICTURE_SIDE`]² pixels, scaled as the network
    /// expects. Returns as many numbers, higher is nearer.
    pub fn run(&self, picture: &[[f32; 4]]) -> Result<Vec<f32>, GpuError> {
        if picture.len() != DEPTH_PICTURE_SIDE * DEPTH_PICTURE_SIDE {
            return Err(GpuError::BadPixels);
        }
        let rest = NOW + SIDE * SIDE * CHANNELS / 4;
        let inputs = [(WORK, picture), (rest, &self.rest)];
        let result = MORE..MORE + picture.len() as u32;
        let out = self.machine.run(&inputs, result)?;
        Ok(out.iter().map(|v| v[0].max(0.0)).collect())
    }
}

fn network(l: &mut Layers) -> Option<()> {
    let count = CHANNELS as usize;
    let tokens = (SIDE * SIDE) as usize;
    let patch = "pretrained.patch_embed.proj";
    let kernel = l.named(&format!("{patch}.weight"), count * 3 * 196)?;
    let known = l.named("/Transpose_output_0", count * tokens)?;
    let known: Vec<f32> = (0..tokens * count)
        .map(|i| known[i % count * tokens + i / count])
        .collect();
    let s = Step {
        size: [SIDE; 2],
        from: [DEPTH_PICTURE_SIDE as u32; 2],
        groups_out: CHANNELS / 4,
        weights: l.blocks(count, 3, 196, |o, i, tap| kernel[(o * 3 + i) * 196 + tap]),
        offsets: l.offsets(&format!("{patch}.bias"), count)?,
        src: WORK,
        dst: NOW,
        plus: l.vectors(&known),
        queries: 14,
        keys: 14,
        ..Step::default()
    };
    l.steps.push((Kind::Patches, s));
    for number in 0..12 {
        block(l, &format!("pretrained.blocks.{number}"))?;
        if number % 3 == 2 {
            keep(l, number / 3)?;
        }
    }
    join(l)
}

/// Attention, and two layers for each token by itself. Both are added to what
/// went in.
fn block(l: &mut Layers, name: &str) -> Option<()> {
    let part = |p: &str| format!("{name}.{p}");
    l.norm(&part("norm1"), CHANNELS, [ROW; 2], [NOW, NEXT])?;
    let three = [CHANNELS, CHANNELS * 3];
    l.linear(&part("attn.qkv.bias"), None, ROW, three, [NEXT, WORK])?;
    let s = Step {
        size: ROW,
        from: ROW,
        heads: CHANNELS / HEAD,
        queries: ROW[0],
        keys: ROW[1],
        count: TOKENS,
        scores: WORK + ROW[0] * CHANNELS * 3 / 4,
        together: CHANNELS / HEAD,
        src: WORK,
        dst: NEXT,
        ..Step::default()
    };
    l.attention(s);
    let scale = part("ls1.gamma");
    let bias = part("attn.proj.bias");
    l.linear(&bias, Some(&scale), ROW, [CHANNELS; 2], [NEXT, NOW])?;
    l.last().plus = NOW;

    l.norm(&part("norm2"), CHANNELS, [ROW; 2], [NOW, NEXT])?;
    let wide = [CHANNELS, CHANNELS * 4];
    l.linear(&part("mlp.fc1.bias"), None, ROW, wide, [NEXT, WORK])?;
    l.last().special = 1;
    let (scale, back) = (part("ls2.gamma"), [wide[1], wide[0]]);
    l.linear(&part("mlp.fc2.bias"), Some(&scale), ROW, back, [WORK, NOW])?;
    l.last().plus = NOW;
    Some(())
}

/// Bring what is known so far to one of the four sizes.
fn keep(l: &mut Layers, i: usize) -> Option<()> {
    let (channels, side) = SIZES[i];
    l.norm("pretrained.norm", CHANNELS, [ROW; 2], [NOW, NEXT])?;
    let project = format!("depth_head.projects.{i}");
    l.named_linear(&project, ROW, [CHANNELS, channels], [NEXT, WORK])?;
    let resize = format!("depth_head.resize_layers.{i}");
    let same = [channels; 2];
    let mut at = MORE;
    match i {
        0 => l.enlarge(&resize, 4, SIDE, same, [WORK, MORE])?,
        1 => l.enlarge(&resize, 2, SIDE, same, [WORK, MORE])?,
        2 => at = WORK,
        _ => l.conv(&resize, 2, SIDE, same, [WORK, MORE])?,
    }
    let name = format!("depth_head.scratch.layer{}_rn", i + 1);
    l.conv(&name, 1, side, [channels, JOINED], [at, KEPT[i]])
}

/// Join the four sizes, and turn the result into one number for each pixel.
fn join(l: &mut Layers) -> Option<()> {
    for i in (0..4).rev() {
        let name = format!("depth_head.scratch.refinenet{}", i + 1);
        let side = SIZES[i].1;
        if i < 3 {
            refine(l, &format!("{name}.resConfUnit1"), side, KEPT[i])?;
            // What came from the coarser size waits in `WORK`.
            let above = format!("depth_head.scratch.refinenet{}.out_conv", i + 2);
            l.named_linear(&above, [side; 2], [JOINED; 2], [WORK, KEPT[i]])?;
            l.last().plus = KEPT[i];
        }
        refine(l, &format!("{name}.resConfUnit2"), side, KEPT[i])?;
        let next = if i == 0 { side * 2 } else { SIZES[i - 1].1 };
        l.stretch([side, next], JOINED, [KEPT[i], WORK]);
    }
    let side = SIZES[0].1 * 2;
    let whole = DEPTH_PICTURE_SIDE as u32;
    let scratch = "depth_head.scratch";
    let out = format!("{scratch}.refinenet1.out_conv");
    l.named_linear(&out, [side; 2], [JOINED; 2], [WORK, MORE])?;
    let first = format!("{scratch}.output_conv1");
    l.conv(&first, 1, side, [JOINED, 32], [MORE, WORK])?;
    l.stretch([side, whole], 32, [WORK, MORE]);
    let second = format!("{scratch}.output_conv2.0");
    l.conv(&second, 1, whole, [32; 2], [MORE, WORK])?;
    l.last().special = 2;
    let third = format!("{scratch}.output_conv2.2");
    l.named_linear(&third, [whole; 2], [32, 1], [WORK, MORE])
}

/// Two layers whose result is added to what went in.
fn refine(l: &mut Layers, name: &str, side: u32, at: u32) -> Option<()> {
    for (part, places) in [("conv1", [at, MORE]), ("conv2", [MORE, at])] {
        l.conv(&format!("{name}.{part}"), 1, side, [JOINED; 2], places)?;
        l.last().special = 1;
    }
    l.last().plus = at;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_are_those_of_onnx_runtime() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let file = std::path::Path::new(&folder).join("depth_anything_v2_small.onnx");
        let file = std::fs::read(file).unwrap();
        // A floor with squares, and a ball over it.
        let side = DEPTH_PICTURE_SIDE;
        let picture: Vec<[f32; 4]> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as f32, (i / side) as f32);
                let (u, v) = (x - 260.0, y - 230.0);
                let shade = 1.0 - (u * u + v * v) / 10000.0;
                if shade > 0.0 {
                    return [2.0 * shade - 0.5, shade - 0.8, shade - 1.0, 0.0];
                }
                if y < 200.0 {
                    return [-0.5, 0.1, 0.9, 0.0];
                }
                let far = 20.0 / (y - 190.0);
                let odd = ((u * far / 4.0).floor() + (far * 30.0).floor()).rem_euclid(2.0);
                [odd - 0.7, odd - 0.6, odd - 0.8, 0.0]
            })
            .collect();
        let ctx = Context::headless().unwrap();
        assert!(DepthNetwork::new(&ctx, &[]).is_none());
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let d = DepthNetwork::with_numbers(&ctx, numbers, &file).unwrap();
            assert!(matches!(d.run(&picture[1..]), Err(GpuError::BadPixels)));
            let out = d.run(&picture).unwrap();
            for ([x, y], want) in REFERENCE {
                let got = out[y * side + x];
                assert!((got - want).abs() < 0.05, "{x} {y}: {got} {want}");
            }
        }
    }

    /// Column and row, and how near it is.
    const REFERENCE: [([usize; 2], f32); 7] = [
        ([0, 0], 0.0),
        ([400, 60], 0.0),
        ([260, 230], 5.1508),
        ([165, 230], 4.4483),
        ([30, 300], 2.6586),
        ([517, 517], 8.1783),
        ([250, 400], 5.2810),
    ];
}
