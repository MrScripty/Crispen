//! The memory of SAM 2.1: keeps what an object looked like and where it was in
//! some pictures, and shows a new picture to the network that draws outlines in the
//! light of that.
//!
//! A remembered picture is a grid of places with a few numbers each, and a pointer, which
//! describes the object by itself. Every place of a new picture looks at the others of
//! it and at all that is remembered, four times.

use std::f32::consts::TAU;

use crate::context::{Context, GpuError};
use crate::encoder::{PICTURE_SIDE, Studied};
use crate::layers::{Keys, Kind, Layers, Machine, NOTHING, PART, PARTS, Step};
use crate::network::Numbers;
use crate::outline::OUTLINE_SIDE;

/// Pictures that a new one can be compared with, and pointers.
pub const MOST_PICTURES: usize = 7;
pub const MOST_POINTERS: usize = 16;

/// Rows and columns of the coarsest view of a picture, and its channels.
const SIDE: u32 = 64;
const PLACES: u32 = SIDE * SIDE;
const CHANNELS: u32 = 256;
const GROUPS: u32 = CHANNELS / 4;
/// Channels of what is remembered. A pointer is cut into as many tokens as it takes.
const KEPT: u32 = 64;
const TOKENS_EACH: usize = (CHANNELS / KEPT) as usize;
const KEYS: u32 =
    MOST_PICTURES as u32 * PLACES + (MOST_POINTERS * TOKENS_EACH).next_multiple_of(8) as u32;
const GRIDS: u32 = MOST_PICTURES as u32 + 1;

const WHOLE: [u32; 2] = [SIDE; 2];
const ALL_KEYS: [u32; 2] = [KEYS, 1];

/// Places for values when looking back, in groups of four channels.
const NOW: u32 = 0;
const NORMED: u32 = NOW + PLACES * GROUPS;
const QUERIES: u32 = NORMED + PLACES * GROUPS;
const FOUND: u32 = QUERIES + PLACES * GROUPS;
const KEYS_AT: u32 = FOUND + PLACES * GROUPS;
const VALUES: u32 = KEYS_AT + KEYS * GROUPS;
const MEMORY: u32 = VALUES + KEYS * GROUPS;
/// The same with the place and age of each added.
const PLACED: u32 = MEMORY + KEYS * KEPT / 4;
/// How many pictures and tokens of pointers there are.
const COUNT: u32 = PLACED + KEYS * KEPT / 4;
/// What is added for the age of each picture.
const AGES: u32 = COUNT + 4;
/// How well places fit those of one grid. Matrix units need it at an even place.
const FITS: u32 = AGES + GRIDS * KEPT / 4;
/// What was found in each part of the grids, of which the last holds pointers.
const FOUND_IN: u32 = FITS + PLACES * PLACES / 4;
/// What is remembered of whole pictures, and which places of them are looked at: column, row,
/// picture, and the logarithm of how many places it stands for.
const WHOLE_PICTURES: u32 = FOUND_IN + PLACES * GRIDS * PARTS * PART;
const LIST: u32 = WHOLE_PICTURES + MOST_PICTURES as u32 * PLACES * KEPT / 4;
const BACK_TOTAL: u32 = LIST + KEYS;

/// Places for values when a picture is remembered.
const COARSE_AT: u32 = 0;
const FUSED: u32 = COARSE_AT + PLACES * GROUPS;
const NEXT: u32 = FUSED + PLACES * GROUPS;
const WIDE: u32 = NEXT + PLACES * GROUPS;
const NOTE: u32 = WIDE + PLACES * GROUPS * 4;
/// What is added to it where the object is out of sight.
const HIDDEN: u32 = NOTE + PLACES * KEPT / 4;
/// The outline, whether the user gave it, and the same at the size of the picture.
const OUTLINE: u32 = HIDDEN + KEPT / 4;
const GIVEN: u32 = OUTLINE + (OUTLINE_SIDE * OUTLINE_SIDE) as u32 / 4;
const DRAWN: u32 = GIVEN + 4;
const SMALLER: u32 = DRAWN + (PICTURE_SIDE * PICTURE_SIDE) as u32;
const NOTE_TOTAL: u32 = SMALLER + 512 * 512 + 256 * 256 * 4 + 128 * 128 * 16;

/// Three layers that the processor is quick enough for.
struct Answer([(Vec<f32>, Vec<f32>); 3]);

impl Answer {
    fn new(l: &Layers, name: &str, to: usize) -> Option<Self> {
        let count = CHANNELS as usize;
        let layer = |part: &str, to: usize| {
            let w = l.named(&format!("{name}.{part}.weight"), to * count)?;
            Some((w, l.named(&format!("{name}.{part}.bias"), to)?))
        };
        Some(Self([
            layer("proj_in", count)?,
            layer("layers.0", count)?,
            layer("proj_out", to)?,
        ]))
    }

    fn of(&self, note: &[f32]) -> Vec<f32> {
        let mut v = note.to_vec();
        for (i, (weights, offsets)) in self.0.iter().enumerate() {
            let rows = weights.chunks_exact(v.len()).zip(offsets);
            let next = rows.map(|(w, o)| w.iter().zip(&v).map(|(w, v)| w * v).sum::<f32>() + o);
            v = match i {
                2 => next.collect(),
                _ => next.map(|v| v.max(0.0)).collect(),
            };
        }
        v
    }
}

/// What is kept of an object in a picture.
#[derive(Debug, Clone)]
pub struct Remembered {
    /// Place by place, on the GPU.
    places: wgpu::Buffer,
    pointer: Vec<f32>,
    looked_at: Vec<Look>,
}

/// A place that is looked at, and how many it stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    at: [u8; 2],
    places: u8,
}

/// How far around an object every place is looked at, and how far one of four. Beyond that,
/// one of sixteen is.
const REACH: [usize; 2] = [4, 10];

/// The places of a picture that are looked at, whose number is a whole four. Next to the
/// object that is all of them. Farther away, one stands for the block around it, which takes
/// far less time. `outline` is positive on the object.
fn looks(outline: &[f32], reach: Option<[usize; 2]>) -> Vec<Look> {
    let side = SIDE as usize;
    let step = OUTLINE_SIDE / side;
    let mut on = vec![reach.is_none(); side * side];
    for (i, v) in outline.iter().enumerate() {
        on[i / OUTLINE_SIDE / step * side + i % OUTLINE_SIDE / step] |= *v > 0.0;
    }
    let [near, close] = reach.unwrap_or_default().map(|reach| grown(&on, reach));
    let mut out = Vec::new();
    let mut open = Vec::new();
    for y in (0..side).step_by(4) {
        open.extend((0..side).step_by(4).map(|x| (x, y, 4)));
    }
    // Blocks that are too large for where they are fall apart into four.
    let parts = |(x, y, size): (usize, usize, usize)| {
        let half = size / 2;
        [(0, 0), (half, 0), (0, half), (half, half)].map(|(i, j)| (x + i, y + j, half))
    };
    while let Some(block) = open.pop() {
        let (x, y, size) = block;
        let holds =
            |grid: &[bool]| (y..y + size).any(|j| grid[j * side + x..][..size].contains(&true));
        if size == 4 && holds(&close) || size == 2 && holds(&near) {
            open.extend(parts(block));
        } else {
            out.push(block);
        }
    }
    while !out.len().is_multiple_of(4)
        && let Some(large) = out.iter().position(|b| b.2 > 1)
    {
        let block = out.swap_remove(large);
        out.extend(parts(block));
    }
    let look = |(x, y, size): (usize, usize, usize)| Look {
        at: [x as u8, y as u8],
        places: (size * size) as u8,
    };
    out.into_iter().map(look).collect()
}

/// All places that are at most `reach` rows and columns away from those that are marked.
fn grown(on: &[bool], reach: usize) -> Vec<bool> {
    let side = SIDE as usize;
    let mut out = on.to_vec();
    for stride in [1, side] {
        let before = out.clone();
        for (i, o) in out.iter_mut().enumerate() {
            let at = i / stride % side;
            let start = i - at * stride;
            let around = at.saturating_sub(reach)..=(at + reach).min(side - 1);
            *o = around.into_iter().any(|a| before[start + a * stride]);
        }
    }
    out
}

pub struct ObjectMemory {
    numbers: Numbers,
    back: Machine,
    note: Machine,
    there: Answer,
    pointer: Answer,
    /// What is added where the object is out of sight, and its pointer.
    hidden: Vec<f32>,
    no_pointer: Vec<f32>,
    /// What is added for the age of a picture. The last one is for those where the user
    /// said what the object is.
    ages: Vec<f32>,
    /// Takes the age of a pointer to the channels that are kept.
    pointer_ages: (Vec<f32>, Vec<f32>),
    /// `None` looks at every place.
    reach: Option<[usize; 2]>,
}

impl ObjectMemory {
    /// From the safetensors file of the whole network. `None` if it is not of the network
    /// that this was written for, or the GPU cannot hold it.
    pub fn new(ctx: &Context, file: &[u8]) -> Option<Self> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device), file)
    }

    fn with_numbers(ctx: &Context, numbers: Numbers, file: &[u8]) -> Option<Self> {
        if !Machine::fits(ctx, numbers, BACK_TOTAL.max(NOTE_TOTAL)) {
            return None;
        }
        let mut l = Layers::of_safetensors(file)?;
        let (count, kept) = (CHANNELS as usize, KEPT as usize);
        let there = Answer::new(&l, "mask_decoder.pred_obj_score_head", 1)?;
        let pointer = Answer::new(&l, "object_pointer_proj", count)?;
        // The encoder adds this to every picture, as if there were no memory.
        let no_memory = l.named("no_memory_embedding", count)?;
        let bare = |place: &[f32], share: f32| -> Vec<f32> {
            let both = place.iter().zip(no_memory.iter().cycle());
            both.map(|(p, n)| share * p - n).collect()
        };
        let hidden = l.named("occlusion_spatial_embedding_parameter", kept)?;
        let no_pointer = l.named("no_object_pointer", count)?;
        let ages = l.named("memory_temporal_positional_encoding", MOST_PICTURES * kept)?;
        let layer = "temporal_positional_encoding_projection_layer";
        let pointer_ages = (
            l.named(&format!("{layer}.weight"), kept * count)?,
            l.named(&format!("{layer}.bias"), kept)?,
        );
        let places = places(count);
        look_back(&mut l, &bare(&places, 0.1))?;
        let back = l.finish()?;
        let mut l = Layers::of_safetensors(file)?;
        take_note(&mut l, &bare(&places, 0.0))?;
        let note = l.finish()?;
        Some(Self {
            numbers,
            back: Machine::new(ctx, numbers, back, CHANNELS, BACK_TOTAL)?,
            note: Machine::new(ctx, numbers, note, CHANNELS, NOTE_TOTAL)?,
            there,
            pointer,
            hidden,
            no_pointer,
            ages,
            pointer_ages,
            reach: Some(REACH),
        })
    }

    /// Whether the object is in sight, from the first of the notes that come with
    /// [`crate::Outlines`]. Above 0 it is.
    pub fn presence(&self, notes: &[f32]) -> f32 {
        let first = notes.get(..CHANNELS as usize);
        first.map_or(f32::MIN, |n| self.there.of(n)[0])
    }

    /// Remember a picture and the object in it. `outline` has [`OUTLINE_SIDE`]² numbers
    /// that are positive on the object, and `note` is what the network said about it;
    /// without one, the object is out of sight. `given` outlines come from the user.
    pub fn remember(
        &self,
        view: &Studied,
        outline: &[f32],
        note: Option<&[f32]>,
        given: bool,
    ) -> Result<Remembered, GpuError> {
        if !view.fits(self.numbers)
            || outline.len() != OUTLINE_SIDE * OUTLINE_SIDE
            || note.is_some_and(|n| n.len() != CHANNELS as usize)
        {
            return Err(GpuError::BadPixels);
        }
        // Nothing at all is far outside of the object everywhere.
        let (nothing, seen) = (vec![-1e3; outline.len()], vec![0.0; KEPT as usize]);
        let (outline, hidden) = match note {
            Some(_) => (outline, &seen),
            None => (&nothing[..], &self.hidden),
        };
        let inputs = [
            (OUTLINE, outline.as_chunks().0),
            (GIVEN, &[[given as u8 as f32; 4]]),
            (HIDDEN, hidden.as_chunks().0),
        ];
        let kept = [(COARSE_AT, &view.coarse)];
        let results = [(NOTE, PLACES * KEPT / 4)];
        let [places] = self.note.run_to_keep(&inputs, &kept, results)?;
        let pointer = note.map_or_else(|| self.no_pointer.clone(), |n| self.pointer.of(n));
        Ok(Remembered {
            places,
            pointer,
            looked_at: looks(outline, self.reach),
        })
    }

    /// `view` in the light of what is remembered: the picture and pointer of `given`, where
    /// the user said what the object is, and others with their age in frames. Pictures
    /// have to be in the order of time.
    pub fn recall(
        &self,
        view: &Studied,
        given: (&Remembered, u32),
        pictures: &[&Remembered],
        pointers: &[(&Remembered, u32)],
    ) -> Result<Studied, GpuError> {
        if !view.fits(self.numbers)
            || pictures.len() >= MOST_PICTURES
            || pointers.len() >= MOST_POINTERS
        {
            return Err(GpuError::BadPixels);
        }
        let kept = KEPT as usize;
        let mut ages = self.ages[(MOST_PICTURES - 1) * kept..].to_vec();
        for age in (0..pictures.len()).rev() {
            ages.extend(&self.ages[age * kept..][..kept]);
        }
        let remembered = std::iter::once(given.0).chain(pictures.iter().copied());
        let list = remembered.clone().enumerate().flat_map(|(n, r)| {
            let looks = r.looked_at.iter();
            looks.map(move |l| {
                let [x, y] = l.at.map(f32::from);
                [x, y, n as f32, f32::from(l.places).ln()]
            })
        });
        let mut list: Vec<[f32; 4]> = list.collect();
        let listed = list.len();
        let remembered = (0..)
            .map(|i| WHOLE_PICTURES + i * PLACES * KEPT / 4)
            .zip(remembered.map(|r| &r.places));
        let kept: Vec<_> = remembered.chain([(NOW, &view.coarse)]).collect();
        let (mut memory, mut placed) = (Vec::new(), Vec::new());
        for (r, age) in std::iter::once(&given).chain(pointers) {
            let age = self.pointer_age(*age);
            memory.extend(&r.pointer);
            let tokens = r.pointer.iter().zip(age.iter().cycle());
            placed.extend(tokens.map(|(v, a)| v + a));
        }
        // Pointers come after the pictures, and stand for themselves.
        let behind = listed as u32 * KEPT / 4;
        list.resize(listed + (pointers.len() + 1) * TOKENS_EACH, [0.0; 4]);
        let all = list.len();
        let whole = PLACES as usize;
        let count = [[all / whole, all % whole, listed / 1024, listed % 1024].map(|v| v as f32)];
        let inputs = [
            (MEMORY + behind, memory.as_chunks().0),
            (PLACED + behind, placed.as_chunks().0),
            (AGES, ages.as_chunks().0),
            (COUNT, &count),
            (LIST, &list),
        ];
        let results = [(NOW, PLACES * GROUPS)];
        let keys = Keys {
            count: all as u32,
            room: KEYS,
        };
        let [coarse] = self.back.run_keys(&inputs, &kept, results, Some(keys))?;
        let fine = view.fine.clone();
        Ok(Studied { fine, coarse })
    }

    fn pointer_age(&self, age: u32) -> Vec<f32> {
        let half = CHANNELS as usize / 2;
        let age = age as f32 / (MOST_POINTERS - 1) as f32;
        let angles = (0..half).map(|k| age / wave(k, half));
        let waves: Vec<f32> = angles
            .clone()
            .map(f32::sin)
            .chain(angles.map(f32::cos))
            .collect();
        let (weights, offsets) = &self.pointer_ages;
        let rows = weights.chunks_exact(waves.len()).zip(offsets);
        rows.map(|(w, o)| w.iter().zip(&waves).map(|(w, v)| w * v).sum::<f32>() + o)
            .collect()
    }
}

/// How long the waves are that tell places apart; two channels share one.
fn wave(channel: usize, count: usize) -> f32 {
    1e4f32.powf((channel / 2 * 2) as f32 / count as f32)
}

/// Numbers that tell the places of the grid apart: rows in the first half, columns in
/// the second.
fn places(channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let at = |i: usize, c: usize| {
        let v = (i + 1) as f32 / SIDE as f32 * TAU / wave(c, half);
        if c.is_multiple_of(2) {
            v.sin()
        } else {
            v.cos()
        }
    };
    let side = SIDE as usize;
    let place = |i: usize| {
        let rows = (0..half).map(move |c| at(i / side, c));
        rows.chain((0..half).map(move |c| at(i % side, c)))
    };
    (0..side * side).flat_map(place).collect()
}

/// Turns that tell the places of the grid apart: columns in the first half of the
/// channels, rows in the second. Pairs of channels turn together.
fn turns() -> Vec<f32> {
    let pairs = CHANNELS as usize / 4;
    let angle = move |at: u32, k: usize| at as f32 / 1e4f32.powf(k as f32 / pairs as f32);
    let place = move |i: u32| {
        let columns = (0..pairs).map(move |k| angle(i % SIDE, k));
        columns.chain((0..pairs).map(move |k| angle(i / SIDE, k)))
    };
    let all = (0..PLACES).flat_map(place);
    all.flat_map(|a| [a.cos(), a.sin()]).collect()
}

/// `added` goes to the new picture.
fn look_back(l: &mut Layers, added: &[f32]) -> Option<()> {
    let added = l.vectors(added);
    l.sum(WHOLE, CHANNELS, [NOW, NOTHING, added], NOW);
    let turns = l.vectors(&turns()) / 4;
    // Pictures are remembered without their places and ages.
    let s = Step {
        size: ALL_KEYS,
        groups_out: KEPT / 4,
        weights: l.vectors(&places(KEPT as usize)),
        offsets: COUNT,
        src: WHOLE_PICTURES,
        plus: AGES,
        dst: MEMORY,
        scores: PLACED,
        keys: PLACES,
        from: WHOLE,
        list: LIST,
        ..Step::default()
    };
    l.steps.push((Kind::Pick, s));
    for i in 0..4 {
        let name = format!("memory_attention.layers.{i}");
        let part = |p: &str| format!("{name}.{p}");
        for (n, attention) in ["self_attn", "cross_attn_image"].into_iter().enumerate() {
            let norm = part(&format!("layer_norm{}", n + 1));
            l.norm(&norm, CHANNELS, [WHOLE; 2], [NOW, NORMED])?;
            // Keys and values are of the same picture, or of what is remembered.
            let (size, channels, keys, values, count) = match n {
                0 => (WHOLE, CHANNELS, NORMED, NORMED, NOTHING),
                _ => (ALL_KEYS, KEPT, PLACED, MEMORY, COUNT),
            };
            let layer = |p: &str| part(&format!("{attention}.{p}_proj"));
            let same = [CHANNELS; 2];
            l.named_linear(&layer("q"), WHOLE, same, [NORMED, QUERIES])?;
            l.named_linear(&layer("k"), size, [channels, CHANNELS], [keys, KEYS_AT])?;
            l.named_linear(&layer("v"), size, [channels, CHANNELS], [values, VALUES])?;
            for (size, dst, offsets) in [(WHOLE, QUERIES, NOTHING), (size, KEYS_AT, count)] {
                let s = Step {
                    size,
                    groups_out: GROUPS,
                    weights: turns,
                    keys: PLACES,
                    from: WHOLE,
                    list: LIST,
                    offsets,
                    dst,
                    ..Step::default()
                };
                l.steps.push((Kind::Turn, s));
            }
            let grids = if n == 0 { 1 } else { GRIDS };
            let s = Step {
                size: WHOLE,
                groups_in: GROUPS,
                groups_out: GROUPS,
                src: QUERIES,
                plus: KEYS_AT,
                scores: FOUND_IN,
                offsets: count,
                head: FITS,
                together: grids * PARTS,
                list: LIST,
                dst: FOUND,
                ..Step::default()
            };
            for count in 0..grids {
                l.steps.push((Kind::Weigh, Step { count, ..s }));
                let plus = VALUES;
                l.steps.push((Kind::Collect, Step { count, plus, ..s }));
            }
            l.steps.push((Kind::Blend, s));
            l.named_linear(&layer("o"), WHOLE, same, [FOUND, NOW])?;
            l.last().plus = NOW;
        }
        l.norm(&part("layer_norm3"), CHANNELS, [WHOLE; 2], [NOW, NORMED])?;
        // What the fits took is free now.
        let wide = [CHANNELS, CHANNELS * 8];
        l.named_linear(&part("linear1"), WHOLE, wide, [NORMED, FITS])?;
        l.last().special = 2;
        l.named_linear(&part("linear2"), WHOLE, [wide[1], wide[0]], [FITS, NOW])?;
        l.last().plus = NOW;
    }
    l.norm(
        "memory_attention.layer_norm",
        CHANNELS,
        [WHOLE; 2],
        [NOW; 2],
    )
}

/// `added` goes to the picture.
fn take_note(l: &mut Layers, added: &[f32]) -> Option<()> {
    let added = l.vectors(added);
    l.sum(WHOLE, CHANNELS, [COARSE_AT, NOTHING, added], COARSE_AT);
    let bend = |l: &mut Layers, size, channels, at| {
        l.sum(size, channels, [at, NOTHING, NOTHING], at);
        l.last().special = 1;
    };
    let s = Step {
        size: [PICTURE_SIDE as u32; 2],
        from: [OUTLINE_SIDE as u32; 2],
        src: OUTLINE,
        plus: GIVEN,
        dst: DRAWN,
        ..Step::default()
    };
    l.steps.push((Kind::WriteDown, s));
    // The outline shrinks to the grid.
    let (mut side, mut channels, mut src) = (PICTURE_SIDE as u32, 1, DRAWN);
    let mut dst = SMALLER;
    for i in 0..4 {
        let name = format!("memory_encoder.mask_downsampler.layers.{i}");
        let to = [channels, channels * 4];
        if i == 3 {
            dst = NEXT;
        }
        l.conv(&format!("{name}.conv"), 2, side, to, [src, dst])?;
        (side, channels) = (side / 2, channels * 4);
        let norm = format!("{name}.layer_norm");
        l.norm(&norm, channels, [[side; 2]; 2], [dst; 2])?;
        bend(l, [side; 2], channels, dst);
        src = dst;
        dst += side * side * channels / 4;
    }
    let same = [CHANNELS; 2];
    let last = "memory_encoder.mask_downsampler.final_conv";
    l.named_linear(last, WHOLE, same, [NEXT, FUSED])?;
    let picture = "memory_encoder.feature_projection";
    l.named_linear(picture, WHOLE, same, [COARSE_AT, NEXT])?;
    l.sum(WHOLE, CHANNELS, [NEXT, FUSED, NOTHING], FUSED);
    for i in 0..2 {
        let name = format!("memory_encoder.memory_fuser.layers.{i}");
        let part = |p: &str| format!("{name}.{p}");
        l.around_each(&part("depthwise_conv"), WHOLE, CHANNELS, [FUSED, NEXT])?;
        l.norm(&part("layer_norm"), CHANNELS, [WHOLE; 2], [NEXT; 2])?;
        let wide = [CHANNELS, CHANNELS * 4];
        l.named_linear(&part("pointwise_conv1"), WHOLE, wide, [NEXT, WIDE])?;
        l.last().special = 1;
        let back = [wide[1], wide[0]];
        let (narrow, scale) = (part("pointwise_conv2"), part("scale"));
        l.scaled_linear(&narrow, &scale, WHOLE, back, [WIDE, FUSED])?;
        l.last().plus = FUSED;
    }
    let last = "memory_encoder.projection";
    l.named_linear(last, WHOLE, [CHANNELS, KEPT], [FUSED, NOTE])?;
    let s = Step {
        size: WHOLE,
        groups_out: KEPT / 4,
        weights: NOTHING,
        offsets: NOTHING,
        src: NOTE,
        plus: HIDDEN,
        dst: NOTE,
        keys: PLACES,
        ..Step::default()
    };
    l.steps.push((Kind::Place, s));
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::VIEW_GROUPS;

    const COARSE: usize = (PLACES * CHANNELS) as usize;

    #[test]
    fn other_files_are_refused() {
        let Ok(ctx) = Context::headless() else {
            return;
        };
        assert!(ObjectMemory::new(&ctx, &[]).is_none());
        assert!(ObjectMemory::new(&ctx, &[0xff; 40]).is_none());
        assert!(ObjectMemory::new(&ctx, b"\x02\0\0\0\0\0\0\0{}").is_none());
    }

    #[test]
    fn places_far_from_an_object_stand_for_others() {
        let side = SIDE as usize;
        // The first and last place that the object covers, along rows and columns.
        for (object, most) in [
            (Some([[20, 30], [25, 44]]), 1700),
            (Some([[0, 0], [0, 0]]), 400),
            (Some([[63, 63], [7, 9]]), 500),
            (Some([[0, 0], [63, 63]]), 4096),
            (None, 256),
        ] {
            let covers = |x: usize, y: usize| {
                object
                    .is_some_and(|[a, b]| (a[0]..=b[0]).contains(&x) && (a[1]..=b[1]).contains(&y))
            };
            let outline = (0..OUTLINE_SIDE * OUTLINE_SIDE).map(|i| {
                let [x, y] = [i % OUTLINE_SIDE, i / OUTLINE_SIDE];
                // Only one corner of each place is on the object.
                let on = x % 4 == 3 && y % 4 == 0 && covers(x / 4, y / 4);
                if on { 0.5 } else { -3.0 }
            });
            let looked_at = looks(&outline.collect::<Vec<_>>(), Some([4, 10]));
            assert!(looked_at.len() <= most, "{}", looked_at.len());
            assert!(looked_at.len().is_multiple_of(4));
            let mut seen = vec![0; side * side];
            for l in &looked_at {
                let size = [(1, 1), (4, 2), (16, 4)]
                    .into_iter()
                    .find(|s| s.0 == l.places);
                let size = size.unwrap().1;
                let [x, y] = l.at.map(usize::from);
                for (i, j) in (0..size * size).map(|n| (x + n % size, y + n / size)) {
                    seen[j * side + i] += 1;
                    let near = (0..side * side).filter(|n| covers(n % side, n / side));
                    let away = near.map(|n| (n % side).abs_diff(i).max((n / side).abs_diff(j)));
                    let away = away.min().unwrap_or(side);
                    let largest = if away <= 4 {
                        1
                    } else if away <= 10 {
                        2
                    } else {
                        4
                    };
                    assert!(size <= largest, "{x} {y}: {size}, {away} away");
                }
            }
            assert!(seen.iter().all(|n| *n == 1));
        }
        assert_eq!(
            looks(&[-1.0; OUTLINE_SIDE * OUTLINE_SIDE], None).len(),
            side * side
        );
    }

    /// The numbers to compare with come from a separate program in double precision.
    #[test]
    fn it_remembers_as_the_network_was_trained_to() {
        let file = std::env::var_os("CRISPEN_MODELS").and_then(|folder| {
            let folder = std::path::Path::new(&folder).join("sam2.1_small");
            std::fs::read(folder.join("model.safetensors")).ok()
        });
        let Some(file) = file else {
            eprintln!("skipped: the file for the memory is not there");
            return;
        };
        let view = |t: f32| {
            let coarse = (0..COARSE).map(|i| {
                let (p, c) = (i / 256, (i % 256) as f32);
                let (x, y) = ((p % 64) as f32, (p / 64) as f32);
                0.8 * (0.09 * x + c + t).sin() * (0.07 * y + 0.3 * c).cos()
            });
            coarse.collect::<Vec<f32>>()
        };
        let fine = vec![0.0; VIEW_GROUPS as usize * 4 - COARSE];
        let disc = |more: f32| {
            let at = |i: usize| ((i % 256) as f32 - 100.0, (i / 256) as f32 - 120.0);
            let value = move |i| 8.0 + more - 0.2 * at(i).0.hypot(at(i).1);
            (0..256 * 256).map(value).collect::<Vec<f32>>()
        };
        let note: Vec<f32> = (0..256).map(|c| (0.1 * c as f32).sin()).collect();
        let half: Vec<f32> = note.iter().map(|v| v * 0.5).collect();
        let ctx = Context::headless().unwrap();
        for (numbers, limit) in [(Numbers::of(&ctx.device), 0.03), (Numbers::Single, 0.002)] {
            let mut m = ObjectMemory::with_numbers(&ctx, numbers, &file).unwrap();
            let usual = m.reach.take();
            let view = |t| Studied::of(&ctx, numbers, &fine, &view(t));
            let a = m.remember(&view(0.0), &disc(0.0), Some(&note), true);
            let b = m.remember(&view(0.2), &disc(0.0), None, false);
            let c = m.remember(&view(0.3), &disc(1.7), Some(&half), false);
            let (a, b, c) = (a.unwrap(), b.unwrap(), c.unwrap());
            let out = m.recall(&view(0.5), (&a, 3), &[&b, &c], &[(&c, 1), (&b, 2)]);
            let out = &out.unwrap().read(&ctx, numbers)[fine.len()..];
            let read = |r: &Remembered| {
                let groups = (PLACES * KEPT / 4) as usize;
                let places = numbers.read(&ctx, &r.places, 0, groups).unwrap();
                places.into_flattened()
            };
            let places = [read(&a), read(&b), read(&c)];
            let check = |name: &str, got: f32, want: f32| {
                assert!((got - want).abs() < limit, "{name}: {got} {want}");
            };
            for (name, got, channels, want) in [
                (
                    "given",
                    &places[0][..],
                    64,
                    [-0.05524, 0.69123, -0.10099, -0.34874],
                ),
                (
                    "hidden",
                    &places[1],
                    64,
                    [0.26419, 1.34368, -0.09887, -0.67276],
                ),
                (
                    "followed",
                    &places[2],
                    64,
                    [-0.08876, 0.56162, 0.05272, -0.27529],
                ),
                ("recalled", out, 256, [1.7822, 1.18367, 2.32767, 0.09358]),
            ] {
                let places = [(0, 0), (1945, channels - 1), (2020, 17), (4095, 33)];
                for ((p, c), want) in places.into_iter().zip(want) {
                    check(name, got[p * channels + c], want);
                }
            }
            for (c, want) in [(0, -0.1579), (100, -0.03729), (255, -0.37232)] {
                check("pointer", a.pointer[c], want);
            }
            check("presence", m.presence(&note), 0.61429);
            // Places that stand for others find nearly the same.
            m.reach = usual;
            let a = m
                .remember(&view(0.0), &disc(0.0), Some(&note), true)
                .unwrap();
            let c = m
                .remember(&view(0.3), &disc(1.7), Some(&half), false)
                .unwrap();
            assert!(a.looked_at.len() < PLACES as usize / 2);
            let few = m.recall(&view(0.5), (&a, 3), &[&b, &c], &[(&c, 1), (&b, 2)]);
            let few = &few.unwrap().read(&ctx, numbers)[fine.len()..];
            let off = out
                .iter()
                .zip(few)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            let all = out.iter().map(|v| v * v).sum::<f32>();
            let off = (off / all).sqrt();
            // Without their weights it would be 0.44.
            assert!(off < 0.12, "{off}");
            let short = Studied::of(&ctx, numbers, &fine, &[0.0; 4]);
            let short = m.remember(&short, &disc(0.0), None, false);
            assert!(matches!(short, Err(GpuError::BadPixels)));
        }
    }
}
