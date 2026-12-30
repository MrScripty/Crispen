//! The second half of SAM 2.1: draws the outline of what someone points at,
//! from what the encoder made of the picture.
//!
//! A few tokens stand for the points and for the answers. In two rounds they look at
//! each other and at the picture, and the picture looks at them. Then the picture is
//! enlarged, and each answer tells which of its places belong to the object.

use std::f32::consts::TAU;

use crate::context::{Context, GpuError};
use crate::encoder::{PICTURE_SIDE, Studied, VIEW_GROUPS};
use crate::layers::{Kind, Layers, Machine, NOTHING, Step};
use crate::network::Numbers;

/// Rows and columns of an outline.
pub const OUTLINE_SIDE: usize = 256;
/// Outlines that are suggested for each question.
const OUTLINES: usize = 3;
/// Points that one question can have.
pub const MOST_POINTS: usize = TOKENS as usize - OWN - 1;

/// Tokens that there is room for. The first are the network's own: whether there is an
/// object, how good the outlines are, and one for each of four outlines.
const TOKENS: u32 = 64;
const OWN: usize = 6;
const CHANNELS: u32 = 256;
/// Rows and columns of the coarsest view of the picture.
const SIDE: u32 = 64;
const HEADS: u32 = 8;

/// Places for values, in groups of four channels. The view comes first: the fine, the
/// middle and the coarse one.
const FINE: u32 = 0;
const MIDDLE: u32 = 256 * 256 * 8;
const PICTURE: u32 = MIDDLE + 128 * 128 * 16;
/// The tokens as they were given, which tell their places, and as they are now.
const GIVEN: u32 = VIEW_GROUPS;
const NOW: u32 = GIVEN + TOKENS * 64;
/// How many tokens there are.
const COUNT: u32 = NOW + TOKENS * 64;
/// Both with their places added.
const PLACED: u32 = COUNT + 4;
const PICTURE_PLACED: u32 = PLACED + TOKENS * 64;
const QUERIES: u32 = PICTURE_PLACED + SIDE * SIDE * 64;
const KEYS: u32 = QUERIES + SIDE * SIDE * 32;
const VALUES: u32 = KEYS + SIDE * SIDE * 32;
const FOUND: u32 = VALUES + SIDE * SIDE * 32;
/// Between two layers for each token by itself.
const BETWEEN: u32 = FOUND + SIDE * SIDE * 32;
const LARGE: u32 = BETWEEN + TOKENS * 512;
const LARGER: u32 = LARGE + 128 * 128 * 16;
/// What each outline looks for. All four tokens go through the layers of each.
const WANTED: u32 = LARGER + 256 * 256 * 8;
/// How good the outlines are, in the second of four tokens, and then the outlines.
const RESULT: u32 = WANTED + 4 * 4 * 8;
const OUTLINES_AT: u32 = RESULT + 4;
/// What became of the network's own tokens, of which there are [`OWN`].
const OWN_AT: u32 = OUTLINES_AT + (OUTLINE_SIDE * OUTLINE_SIDE) as u32;
const TOTAL: u32 = OWN_AT + 8 * 64;

/// Rows and columns, which only count together.
const ALL_TOKENS: [u32; 2] = [TOKENS, 1];
const WHOLE: [u32; 2] = [SIDE; 2];

pub struct OutlineNetwork {
    numbers: Numbers,
    machine: Machine,
    own: Vec<f32>,
    /// For the places of points: how the waves run, and what is added for each kind.
    waves: Vec<f32>,
    kinds: Vec<f32>,
    no_point: Vec<f32>,
}

/// Outlines of [`OUTLINE_SIDE`]² numbers one after the other, positive on the object,
/// and how good the network thinks they are, 0 to 1.
pub struct Outlines {
    pub scores: Vec<f32>,
    pub outlines: Vec<f32>,
    /// What the network says about whether something is there at all, and then what it
    /// says about each outline: 256 numbers each. [`crate::ObjectMemory`] reads them.
    pub notes: Vec<f32>,
}

impl OutlineNetwork {
    /// From the safetensors file of the whole network. `None` if it is not one of those
    /// that this was written for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, file: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), file)
    }

    pub(crate) fn with_numbers(ctx: &Context, numbers: Numbers, file: &[u8]) -> Option<Self> {
        if !Machine::fits(ctx, numbers, TOTAL) {
            return None;
        }
        let mut l = Layers::of_safetensors(file)?;
        network(&mut l)?;
        let count = CHANNELS as usize;
        let mut own = Vec::new();
        for (name, tokens) in [("obj_score_token", 1), ("iou_token", 1), ("mask_tokens", 4)] {
            own.extend(l.named(&format!("mask_decoder.{name}.weight"), tokens * count)?);
        }
        let prompt = "prompt_encoder";
        let waves = l.named(
            &format!("{prompt}.shared_embedding.positional_embedding"),
            count,
        )?;
        let kinds = l.named(&format!("{prompt}.point_embed.weight"), 4 * count)?;
        let no_point = l.named(&format!("{prompt}.not_a_point_embed.weight"), count)?;
        let parts = l.finish()?;
        Some(Self {
            numbers,
            machine: Machine::new(ctx, numbers, parts, CHANNELS / HEADS, TOTAL)?,
            own,
            waves,
            kinds,
            no_point,
        })
    }

    /// Outlines for points in a picture that the encoder has studied. Points are places
    /// in that picture and their kinds: 0 not on the object, 1 on it, 2 and 3 the top
    /// left and bottom right corner of an area around it.
    pub fn run(&self, view: &Studied, points: &[([f32; 2], u32)]) -> Result<Outlines, GpuError> {
        let fits = view.fits(self.numbers)
            && points.len() <= MOST_POINTS
            && points.iter().all(|p| p.1 < 4);
        if !fits {
            return Err(GpuError::BadPixels);
        }
        let mut tokens = self.own.clone();
        for (at, kind) in points {
            let place = wave(&self.waves, at.map(|v| (v + 0.5) / PICTURE_SIDE as f32));
            let kind = &self.kinds[*kind as usize * CHANNELS as usize..];
            tokens.extend(place.iter().zip(kind).map(|(p, k)| p + k));
        }
        // The network was trained with one that means nothing at the end, and with another
        // one where nobody asks and it goes by its memory.
        for _ in 0..1 + points.is_empty() as usize {
            tokens.extend(&self.no_point);
        }
        let count = [[(tokens.len() / CHANNELS as usize) as f32, 0.0, 0.0, 0.0]];
        tokens.resize((TOKENS * CHANNELS) as usize, 0.0);
        let inputs = [(GIVEN, tokens.as_chunks().0), (COUNT, &count)];
        let view = [(FINE, &view.fine), (PICTURE, &view.coarse)];
        let out = self.machine.run_with(&inputs, &view, RESULT..TOTAL)?;
        let (scores, places) = out.split_at(4);
        let (places, own) = places.split_at(OUTLINE_SIDE * OUTLINE_SIDE);
        let own = own.as_flattened().as_chunks::<{ CHANNELS as usize }>().0;
        // Not the one about the scores, nor that of the first of four outlines.
        let notes = own
            .iter()
            .take(OWN)
            .enumerate()
            .filter(|(i, _)| ![1, 2].contains(i));
        // The first of four is meant for questions with a single answer.
        Ok(Outlines {
            scores: scores[1][1..]
                .iter()
                .map(|v| 1.0 / (1.0 + (-v).exp()))
                .collect(),
            outlines: (1..=OUTLINES)
                .flat_map(|k| places.iter().map(move |p| p[k]))
                .collect(),
            notes: notes.flat_map(|(_, n)| n).copied().collect(),
        })
    }
}

/// Describes a place in the picture, given as shares of its sides, to the network.
fn wave(waves: &[f32], at: [f32; 2]) -> Vec<f32> {
    let (across, down) = waves.split_at(waves.len() / 2);
    let [x, y] = at.map(|v| v * 2.0 - 1.0);
    let angles = across.iter().zip(down).map(|(a, d)| (x * a + y * d) * TAU);
    let angles: Vec<f32> = angles.collect();
    let sines = angles.iter().map(|a| a.sin());
    sines.chain(angles.iter().map(|a| a.cos())).collect()
}

fn network(l: &mut Layers) -> Option<()> {
    const DECODER: &str = "mask_decoder";
    let cells = (SIDE * SIDE) as usize;
    let count = CHANNELS as usize;
    let nothing_drawn = l.named("prompt_encoder.no_mask_embed.weight", count)?;
    let nothing_drawn = l.vectors(&nothing_drawn.repeat(cells));
    let waves = l.named("shared_image_embedding.positional_embedding", count)?;
    let places = (0..cells).flat_map(|i| {
        let at = [i % SIDE as usize, i / SIDE as usize];
        wave(&waves, at.map(|v| (v as f32 + 0.5) / SIDE as f32))
    });
    let places = l.vectors(&places.collect::<Vec<_>>());
    l.sum(WHOLE, CHANNELS, [PICTURE, NOTHING, nothing_drawn], PICTURE);

    let transformer = format!("{DECODER}.transformer");
    for round in 0..2 {
        let name = format!("{transformer}.layers.{round}");
        let part = |p: &str| format!("{name}.{p}");
        let norm = |l: &mut Layers, n, size, at| {
            l.norm(
                &part(&format!("layer_norm{n}")),
                CHANNELS,
                [size; 2],
                [at; 2],
            )
        };
        // Tokens look at each other. At first they are nothing but their places.
        let (mut from, mut now) = (Side::tokens(GIVEN), GIVEN);
        if round > 0 {
            l.sum(ALL_TOKENS, CHANNELS, [NOW, GIVEN, NOTHING], PLACED);
            (from, now) = (Side::tokens(PLACED), NOW);
        }
        look(
            l,
            &part("self_attn"),
            CHANNELS,
            from,
            [from.at, now],
            from,
            NOW,
        )?;
        l.last().plus = if round > 0 { NOW } else { NOTHING };
        norm(l, 1, ALL_TOKENS, NOW)?;

        l.sum(ALL_TOKENS, CHANNELS, [NOW, GIVEN, NOTHING], PLACED);
        l.sum(WHOLE, CHANNELS, [PICTURE, NOTHING, places], PICTURE_PLACED);
        let (tokens, picture) = (Side::tokens(PLACED), Side::picture());
        let cross = part("cross_attn_token_to_image");
        look(
            l,
            &cross,
            CHANNELS / 2,
            tokens,
            [PICTURE_PLACED, PICTURE],
            picture,
            NOW,
        )?;
        l.last().plus = NOW;
        norm(l, 2, ALL_TOKENS, NOW)?;

        let wide = [CHANNELS, CHANNELS * 8];
        l.named_linear(&part("mlp.proj_in"), ALL_TOKENS, wide, [NOW, BETWEEN])?;
        l.last().special = 2;
        l.named_linear(
            &part("mlp.proj_out"),
            ALL_TOKENS,
            [wide[1], wide[0]],
            [BETWEEN, NOW],
        )?;
        l.last().plus = NOW;
        norm(l, 3, ALL_TOKENS, NOW)?;

        l.sum(ALL_TOKENS, CHANNELS, [NOW, GIVEN, NOTHING], PLACED);
        let cross = part("cross_attn_image_to_token");
        look(
            l,
            &cross,
            CHANNELS / 2,
            picture,
            [PLACED, NOW],
            tokens,
            PICTURE,
        )?;
        l.last().plus = PICTURE;
        norm(l, 4, WHOLE, PICTURE)?;
    }
    l.sum(ALL_TOKENS, CHANNELS, [NOW, GIVEN, NOTHING], PLACED);
    l.sum(WHOLE, CHANNELS, [PICTURE, NOTHING, places], PICTURE_PLACED);
    let last = format!("{transformer}.final_attn_token_to_image");
    let (tokens, picture) = (Side::tokens(PLACED), Side::picture());
    look(
        l,
        &last,
        CHANNELS / 2,
        tokens,
        [PICTURE_PLACED, PICTURE],
        picture,
        NOW,
    )?;
    l.last().plus = NOW;
    let last = format!("{transformer}.layer_norm_final_attn");
    l.norm(&last, CHANNELS, [ALL_TOKENS; 2], [NOW; 2])?;

    let first = format!("{DECODER}.upscale_conv1");
    l.enlarge(&first, 2, SIDE, [CHANNELS, 64], [PICTURE, LARGE])?;
    let (large, larger) = ([SIDE * 2; 2], [SIDE * 4; 2]);
    l.sum(large, 64, [LARGE, MIDDLE, NOTHING], LARGE);
    let norm = format!("{DECODER}.upscale_layer_norm");
    l.norm(&norm, 64, [large; 2], [LARGE; 2])?;
    l.sum(large, 64, [LARGE, NOTHING, NOTHING], LARGE);
    l.last().special = 1;
    let second = format!("{DECODER}.upscale_conv2");
    l.enlarge(&second, 2, SIDE * 2, [64, 32], [LARGE, LARGER])?;
    l.sum(larger, 32, [LARGER, FINE, NOTHING], LARGER);
    l.last().special = 1;

    // Three layers for each answer.
    let mut answer = |name: &str, src: u32, to: u32, dst: u32| {
        let part = |p: &str| format!("{DECODER}.{name}.{p}");
        let (four, same) = ([4, 1], [CHANNELS; 2]);
        let next = BETWEEN + 4 * 64;
        l.named_linear(&part("proj_in"), four, same, [src, BETWEEN])?;
        l.last().special = 2;
        l.named_linear(&part("layers.0"), four, same, [BETWEEN, next])?;
        l.last().special = 2;
        l.named_linear(&part("proj_out"), four, [CHANNELS, to], [next, dst])
    };
    for i in 0..4 {
        let name = format!("output_hypernetworks_mlps.{i}");
        answer(&name, NOW + 2 * 64, 32, WANTED + i * 4 * 8)?;
    }
    answer("iou_prediction_head", NOW, 4, RESULT)?;
    let s = Step {
        size: larger,
        groups_in: 8,
        src: LARGER,
        plus: WANTED,
        dst: OUTLINES_AT,
        ..Step::default()
    };
    l.steps.push((Kind::Compare, s));
    l.sum([8, 1], CHANNELS, [NOW, NOTHING, NOTHING], OWN_AT);
    Some(())
}

/// One side of a look: tokens or the picture.
#[derive(Clone, Copy)]
struct Side {
    size: [u32; 2],
    at: u32,
    /// Where it is kept how many of them mean something.
    count: u32,
}

impl Side {
    fn tokens(at: u32) -> Self {
        Self {
            size: ALL_TOKENS,
            at,
            count: COUNT,
        }
    }

    fn picture() -> Self {
        Self {
            size: WHOLE,
            at: PICTURE_PLACED,
            count: NOTHING,
        }
    }
}

/// `asking` looks at `other`, whose keys and values are made of what is at two places.
fn look(
    l: &mut Layers,
    name: &str,
    channels: u32,
    asking: Side,
    [keys, values]: [u32; 2],
    other: Side,
    dst: u32,
) -> Option<()> {
    let part = |p: &str| format!("{name}.{p}_proj");
    let to = [CHANNELS, channels];
    let places = |src, dst| [src, dst];
    l.named_linear(&part("q"), asking.size, to, places(asking.at, QUERIES))?;
    l.named_linear(&part("k"), other.size, to, places(keys, KEYS))?;
    l.named_linear(&part("v"), other.size, to, places(values, VALUES))?;
    let s = Step {
        size: asking.size,
        groups_in: channels / 4 / HEADS,
        heads: HEADS,
        src: QUERIES,
        plus: KEYS,
        scores: VALUES,
        offsets: other.count,
        count: other.size[0] * other.size[1],
        dst: FOUND,
        ..Step::default()
    };
    let kind = match other.count {
        NOTHING => Kind::ManyKeys,
        _ => Kind::FewKeys,
    };
    l.steps.push((kind, s));
    l.named_linear(&part("o"), asking.size, [channels, CHANNELS], [FOUND, dst])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crispen_segment::{Drawn, Elsewhere, GRID, Model, Network, Prompt, SIDE, Segment, View};

    use super::*;
    use crate::encoder::ObjectEncoder;

    #[test]
    fn outlines_are_those_of_the_cpu() {
        let Some(folder) = std::env::var_os("CRISPEN_MODELS") else {
            eprintln!("skipped: CRISPEN_MODELS is not set");
            return;
        };
        let folder = std::path::Path::new(&folder);
        // Two discs on a wall, one of which has a hole.
        let pixel = |x: usize, y: usize| {
            let away =
                |cx: f32, cy: f32| (x as f32 / SIDE as f32 - cx).hypot(y as f32 / SIDE as f32 - cy);
            match (away(0.35, 0.4), away(0.7, 0.65)) {
                (r, _) if r < 0.15 && r > 0.05 => [0.8, 0.3, 0.2],
                (_, r) if r < 0.12 => [0.2, 0.5, 0.8],
                _ => [0.3 + y as f32 * 1e-4, 0.4, 0.45],
            }
        };
        let some = |points: &[[f32; 2]], area| Prompt {
            points: points.to_vec(),
            area,
        };
        let questions = [
            some(&[[0.35, 0.3]], None),
            some(&[[0.35, 0.3], [0.45, 0.4]], None),
            some(&[[0.7, 0.65]], Some([0.56, 0.5, 0.84, 0.8])),
            some(&[[0.21, 0.4]; 30], None),
            some(&[[0.9, 0.1]], None),
        ];
        let answers = |m: &Model| {
            let view = m.view(1, &pixel).unwrap();
            questions.each_ref().map(|q| m.outlines(&view, q).unwrap())
        };
        let ctx = Context::headless().unwrap();
        assert!(OutlineNetwork::new(&ctx, &[]).is_none());
        let on_cpu = answers(&Model::open(folder).unwrap());
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let model = Model::open_with(folder, Network::Small, |f| {
                let study = ObjectEncoder::with_numbers(&ctx, numbers, f).unwrap();
                let outline = OutlineNetwork::with_numbers(&ctx, numbers, f).unwrap();
                let bad = outline.run(&Studied::of(&ctx, numbers, &[0.0; 8], &[0.0; 8]), &[]);
                assert!(matches!(bad, Err(GpuError::BadPixels)));
                Some(Elsewhere {
                    study: Box::new(move |p| Ok(View::There(Arc::new(study.run(p).unwrap())))),
                    outline: Box::new(move |view, points| {
                        let View::There(view) = view else { panic!() };
                        let o = outline.run(view.downcast_ref().unwrap(), points).unwrap();
                        Ok(Drawn {
                            scores: o.scores,
                            outlines: o.outlines,
                            notes: o.notes,
                        })
                    }),
                    memory: None,
                })
            });
            for (n, (a, b)) in on_cpu.iter().zip(answers(&model.unwrap())).enumerate() {
                assert_eq!((a.len(), b.len()), (OUTLINES, OUTLINES));
                for (a, b) in a.iter().zip(&b) {
                    let pairs = a.outline.iter().zip(&b.outline);
                    let off = pairs.map(|(a, b)| (a - b).abs()).sum::<f32>();
                    let off = off / (GRID * GRID) as f32;
                    assert!(
                        (a.score - b.score).abs() < 0.01,
                        "{n}: {} {}",
                        a.score,
                        b.score
                    );
                    assert!(off < 0.005, "{n}: {off}");
                }
            }
        }
    }
}
