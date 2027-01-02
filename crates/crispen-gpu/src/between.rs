//! Finds the picture between two others, for clips that play slower or faster than they
//! were recorded.
//!
//! A plain search finds roughly how far things went. Then five small networks look at the
//! pictures at a growing size, each with what the one before found out: where every pixel
//! was in the first picture, where it will be in the last, and which of the two shows it
//! better. `docs/between-network.md` tells how they were
//! made.

use std::sync::{Mutex, PoisonError};

use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::context::{Context, GpuError};
use crate::network::Numbers;
use crate::trouble::DeviceExt as _;
use crate::unet::{Kind, Plan, Slot, Unet};

/// Weights in half precision, layer after layer.
const WEIGHTS: &[u8] = include_bytes!("../data/between.bin");

struct Size {
    /// How much smaller than the largest the pictures are.
    smaller: u32,
    channels: usize,
    /// Shifts that are compared, to each side, and how far apart they are in pixels.
    reach: u32,
    stride: f32,
}

/// A step of the search for the start, in which each cell has one movement.
struct Search {
    /// How much smaller than the largest the pictures are, and the side of a cell in them.
    smaller: u32,
    cell: u32,
    /// Shifts that are tried, to each side, and how far apart they are in pixels.
    reach: u32,
    stride: f32,
    /// How many cells around one help, to each side.
    around: u32,
}

const COARSE: u32 = BLOCKS[0].smaller;

/// Each way ends with the same step. Near movements of up to 170 pixels of the largest size
/// are found exactly. Far ones, of over 500 pixels, could be a chance match.
const NEAR: [Search; 2] = [Search::new(COARSE, 9, 1.0, 1), LAST];
const FAR: [Search; 3] = [
    Search::new(2 * COARSE, 10, 1.5, 3),
    Search::new(COARSE, 3, 1.5, 1),
    LAST,
];
const LAST: Search = Search::new(COARSE / 2, 3, 1.0, 0);

impl Search {
    const fn new(smaller: u32, reach: u32, stride: f32, around: u32) -> Self {
        Self {
            smaller,
            cell: CELL / smaller,
            reach,
            stride,
            around,
        }
    }
}
/// Side of their cells at the largest size.
const CELL: u32 = BLOCKS[0].smaller * STEP;

const BLOCKS: [Size; 5] = [
    Size::new(16, 160, 6, 1.5),
    Size::new(8, 128, 3, 1.0),
    Size::new(4, 128, 3, 1.0),
    Size::new(2, 96, 3, 1.0),
    Size::new(1, 64, 3, 1.0),
];

impl Size {
    const fn new(smaller: u32, channels: usize, reach: u32, stride: f32) -> Self {
        Self {
            smaller,
            channels,
            reach,
            stride,
        }
    }
}
/// Layers in each block between the first and the last one.
const LAYERS: usize = 6;
/// Numbers for each pixel that a block reads.
const INPUTS: usize = 18;
/// Movement from both pictures, and which one is better.
const RESULTS: usize = 5;
/// Sides of the smallest pictures are multiples of this.
const STEP: u32 = 4;
/// Pictures with longer sides are searched at a smaller size.
const LARGEST: u32 = 2048;

/// Matches `Work` in `between.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Work {
    size: [u32; 2],
    whole: [u32; 2],
    input: u32,
    output: u32,
    moment: f32,
    scale: f32,
    light: u32,
    limited: u32,
    cell: u32,
    around: u32,
    reach: u32,
    stride: f32,
    costs: u32,
    rest: u32,
}

/// Entry points of `between.wgsl` with the bindings that each uses.
const STEPS: [(&str, &[u32]); 12] = [
    ("take", &[0, 1, 6]),
    ("halve", &[0, 1, 6]),
    ("fill", &[0, 1, 2, 3, 4, 5]),
    ("improve", &[0, 3, 4, 5, 6, 7]),
    ("finish", &[0, 1, 2, 3, 4, 6]),
    ("blend", &[0, 1, 2, 6]),
    ("compare", &[0, 1, 2, 3, 5]),
    ("black", &[0, 6]),
    ("search", &[0, 1, 2, 3, 8]),
    ("settle", &[0, 3, 6, 8]),
    ("agree", &[0, 3, 6]),
    ("prefer", &[0, 1, 2, 3, 4, 6]),
];
const TAKE: usize = 0;
const HALVE: usize = 1;
const FILL: usize = 2;
const IMPROVE: usize = 3;
const FINISH: usize = 4;
const BLEND: usize = 5;
const COMPARE: usize = 6;
const BLACK: usize = 7;
const SEARCH: usize = 8;
const SETTLE: usize = 9;
const AGREE: usize = 10;
const PREFER: usize = 11;

struct Block {
    net: Unet,
    input: Slot,
    costs: Slot,
    output: Slot,
}

/// What lies between the steps for pictures of one size.
struct Places {
    size: [u32; 2],
    /// Both pictures, from the smallest size on.
    pictures: Vec<[wgpu::TextureView; 2]>,
    /// The same for the first search.
    small: [wgpu::TextureView; 2],
    /// Movement and choice: at the start, and of each block.
    found: Vec<[wgpu::TextureView; 2]>,
    /// What each cell found by itself, near and far ways in turns, and how well shifts fit.
    own: wgpu::TextureView,
    ways: [[wgpu::TextureView; 2]; 2],
    fits: wgpu::Buffer,
}

pub(crate) struct Between {
    steps: [wgpu::ComputePipeline; 12],
    blocks: Mutex<Option<[Block; 5]>>,
    places: Mutex<Option<Places>>,
    numbers: Numbers,
}

/// Two pictures, and where and when the one between them is wanted.
pub(crate) struct Gap<'a> {
    pub first: &'a wgpu::TextureView,
    pub last: &'a wgpu::TextureView,
    pub size: [u32; 2],
    /// From 0 to 1.
    pub moment: f32,
    /// The values are light, and not the codes of a display or a camera.
    pub light: bool,
    pub to: &'a wgpu::TextureView,
}

impl Between {
    pub fn new(ctx: &Context) -> Result<Self, GpuError> {
        Self::with_numbers(ctx, Numbers::of(&ctx.device))
    }

    fn with_numbers(ctx: &Context, numbers: Numbers) -> Result<Self, GpuError> {
        let watch = ctx.watch();
        let units = ctx.matrix_units().filter(|_| numbers == Numbers::Half);
        let source = [
            &crate::unet::place(units.is_some() as usize),
            include_str!("../shaders/between.wgsl"),
        ];
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("between"),
                source: wgpu::ShaderSource::Wgsl(numbers.shader(&source.concat()).into()),
            });
        let steps = STEPS.map(|(name, _)| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        ctx.check(watch)?;
        Ok(Self {
            steps,
            blocks: Mutex::default(),
            places: Mutex::default(),
            numbers,
        })
    }

    /// Hand in the work for a black picture.
    pub fn black(&self, ctx: &Context, size: [u32; 2], to: &wgpu::TextureView) {
        let work = Work {
            size,
            whole: size,
            ..Zeroable::zeroed()
        };
        self.step(ctx, BLACK, work, &[(6, to)], None);
    }

    /// Hand in the work for a picture that shows some of both. `limited` pictures end at
    /// black and white before.
    pub fn blend(&self, ctx: &Context, gap: &Gap, limited: bool) {
        let work = Work {
            size: gap.size,
            whole: gap.size,
            moment: gap.moment,
            limited: limited as u32,
            ..Zeroable::zeroed()
        };
        let views = [(1, gap.first), (2, gap.last), (6, gap.to)];
        self.step(ctx, BLEND, work, &views, None);
    }

    /// Hand in the work for a picture in which everything is on its way.
    pub fn run(&self, ctx: &Context, gap: &Gap) -> Result<(), GpuError> {
        let mut blocks = self.blocks.lock().unwrap_or_else(PoisonError::into_inner);
        let blocks = match &mut *blocks {
            Some(b) => b,
            none => none.insert(build(ctx, self.numbers)?),
        };
        let longest = gap.size[0].max(gap.size[1]);
        let smaller = longest.div_ceil(LARGEST).next_power_of_two();
        // The sizes at which the last block works.
        let largest = gap.size.map(|n| n.div_ceil(smaller).next_multiple_of(CELL));
        let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
        let places = match &mut *places {
            Some(p) if p.size == largest => p,
            other => other.insert(Places::new(ctx, largest)),
        };
        let base = Work {
            size: largest,
            whole: gap.size,
            moment: gap.moment,
            light: gap.light as u32,
            ..Zeroable::zeroed()
        };
        let n = BLOCKS.len();
        for (i, picture) in [gap.first, gap.last].into_iter().enumerate() {
            let work = Work {
                scale: smaller as f32,
                ..base
            };
            let to = &places.pictures[n - 1][i];
            self.step(ctx, TAKE, work, &[(1, picture), (6, to)], None);
            for k in (0..n - 1).rev() {
                let work = Work {
                    size: largest.map(|s| s / BLOCKS[k].smaller),
                    ..base
                };
                let views = [(1, &places.pictures[k + 1][i]), (6, &places.pictures[k][i])];
                self.step(ctx, HALVE, work, &views, None);
            }
            let work = Work {
                size: largest.map(|s| s / FAR[0].smaller),
                ..base
            };
            let views = [(1, &places.pictures[0][i]), (6, &places.small[i])];
            self.step(ctx, HALVE, work, &views, None);
        }
        let pictures = |s: &Search| match BLOCKS.iter().position(|b| b.smaller == s.smaller) {
            Some(k) => &places.pictures[k],
            None => &places.small,
        };
        let work = |s: &Search, scale: f32| Work {
            size: largest.map(|n| n / CELL),
            cell: s.cell,
            around: s.around,
            reach: s.reach,
            stride: s.stride,
            scale,
            ..base
        };
        // Where each way ends.
        let ends = [&NEAR[..], &FAR].into_iter().zip(&places.ways);
        let [near, far] = [0, 1].map(|i| {
            let (searches, ways) = ends.clone().nth(i).expect("two");
            for (n, s) in searches.iter().enumerate() {
                let [first, last] = pictures(s);
                // The first one starts from nothing, and does not look at what it is given.
                let work = work(s, if n == 0 { 0.0 } else { s.cell as f32 });
                let [known, to] = [&ways[(n + 1) % 2], &ways[n % 2]];
                let (fits, own) = (Some((8, &places.fits)), &places.own);
                let views = [(1, first), (2, last), (3, known)];
                self.step(ctx, SEARCH, work, &views, fits);
                self.step(ctx, SETTLE, work, &[(3, known), (6, own)], fits);
                self.step(ctx, AGREE, work, &[(3, own), (6, to)], None);
            }
            &ways[(searches.len() - 1) % 2]
        });
        let [first, last] = pictures(&LAST);
        let views = [
            (1, first),
            (2, last),
            (3, near),
            (4, far),
            (6, &places.found[0][0]),
        ];
        let work = work(&LAST, LAST.cell as f32);
        self.step(ctx, PREFER, work, &views, None);
        for (k, block) in blocks.iter().enumerate() {
            let size = largest.map(|s| s / BLOCKS[k].smaller);
            let tile = size.map(|s| s as usize / 2);
            let work = Work {
                size,
                input: block.net.start(block.input, tile) as u32,
                output: block.net.start(block.output, tile) as u32,
                costs: block.net.start(block.costs, tile) as u32,
                reach: BLOCKS[k].reach,
                stride: BLOCKS[k].stride,
                scale: if k == 0 { STEP as f32 } else { 2.0 },
                ..base
            };
            let [first, last] = &places.pictures[k];
            let [moved, choice] = &places.found[k];
            let [better, chosen] = &places.found[k + 1];
            block.net.with_values(tile, |values| {
                let views = [(1, first), (2, last), (3, moved), (4, choice)];
                self.step(ctx, FILL, work, &views, Some((5, &values.buffer)));
                let views = [(1, first), (2, last), (3, moved)];
                self.step(ctx, COMPARE, work, &views, Some((5, &values.buffer)));
                block.net.run(0, values, false)?;
                let views = [(3, moved), (4, choice), (6, better), (7, chosen)];
                self.step(ctx, IMPROVE, work, &views, Some((5, &values.buffer)));
                Ok(())
            })?;
        }
        let work = Work {
            size: gap.size,
            scale: smaller as f32,
            ..base
        };
        let [moved, choice] = &places.found[n];
        let views = [
            (1, gap.first),
            (2, gap.last),
            (3, moved),
            (4, choice),
            (6, gap.to),
        ];
        self.step(ctx, FINISH, work, &views, None);
        Ok(())
    }

    fn step(
        &self,
        ctx: &Context,
        step: usize,
        work: Work,
        views: &[(u32, &wgpu::TextureView)],
        values: Option<(u32, &wgpu::Buffer)>,
    ) {
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("between"),
                contents: bytemuck::bytes_of(&work),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![entry(0, uniform.as_entire_binding())];
        let views = views
            .iter()
            .map(|(b, v)| entry(*b, wgpu::BindingResource::TextureView(v)));
        entries.extend(views);
        entries.extend(values.map(|(b, v)| entry(b, v.as_entire_binding())));
        debug_assert_eq!(entries.len(), STEPS[step].1.len());
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("between"),
            layout: &self.steps[step].get_bind_group_layout(0),
            entries: &entries,
        });
        let pixels = match step {
            FILL => 16,
            COMPARE => 32,
            _ => 8,
        };
        let [x, y] = work.size.map(|n| n.div_ceil(pixels));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.steps[step]);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
        drop(pass);
        ctx.queue.submit([encoder.finish()]);
    }
}

impl Places {
    fn new(ctx: &Context, largest: [u32; 2]) -> Self {
        let view = |[width, height]: [u32; 2], format| {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("between"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            texture.create_view(&Default::default())
        };
        let (four, one) = (
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::R32Float,
        );
        let sizes = BLOCKS.map(|b| largest.map(|s| s / b.smaller));
        let found = |s| [view(s, four), view(s, one)];
        let cells = largest.map(|s| s / CELL);
        let small = largest.map(|s| s / FAR[0].smaller);
        let shifts = (2 * FAR[0].reach as u64 + 1).pow(2);
        Self {
            size: largest,
            small: [view(small, four), view(small, four)],
            own: view(cells, four),
            ways: [(); 2].map(|()| [(); 2].map(|()| view(cells, four))),
            fits: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("between"),
                size: cells[0] as u64 * cells[1] as u64 * shifts * 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            pictures: sizes.map(|s| [view(s, four), view(s, four)]).into(),
            found: std::iter::once(cells).chain(sizes).map(found).collect(),
        }
    }
}

fn build(ctx: &Context, numbers: Numbers) -> Result<[Block; 5], GpuError> {
    let weights = WEIGHTS.as_chunks().0.iter();
    let weights: Vec<f32> = weights.map(|b| f16::from_le_bytes(*b).to_f32()).collect();
    let mut left = &weights[..];
    let mut blocks = Vec::new();
    for size in BLOCKS {
        let mut ends = None;
        let net = Unet::new(ctx, numbers, |p| {
            ends = Some(lay_out(p, &mut left, &size));
        })?;
        let [input, costs, output] = ends.expect("just built");
        blocks.push(Block {
            net,
            input,
            costs,
            output,
        });
    }
    assert!(left.is_empty(), "the file fits the layers");
    let blocks: Result<[Block; 5], _> = blocks.try_into();
    Ok(blocks.ok().expect("one for each size"))
}

/// The first and the last layer have 4×4 weights. Here four pixels next to each other count
/// as one with four times the channels, so that 2×2 are enough.
fn lay_out(plan: &mut Plan, left: &mut &[f32], size: &Size) -> [Slot; 3] {
    let inputs = INPUTS;
    let channels = size.channels;
    let shifts = (2 * size.reach as usize + 1).pow(2);
    let all = shifts.next_multiple_of(16);
    let costs = plan.slot(1, all);
    // Matrix units take sixteen channels at once.
    let wide = (inputs * 4).next_multiple_of(16);
    let (input, output) = (plan.slot(0, wide), plan.slot(0, RESULTS * 4));
    let (a, b) = (plan.slot(1, channels), plan.slot(1, channels));
    let mut take = |n: usize| {
        let (now, rest) = left.split_at(n);
        *left = rest;
        now
    };
    // Where a weight of 4×4 is, for one of 2×2 and one of four pixels.
    let inner = |pixel: usize, tap: usize| {
        let (x, y) = (pixel % 2 + tap % 2 * 2, pixel / 2 + tap / 2 * 2);
        y * 4 + x
    };
    let (weights, offsets) = (take(channels * inputs * 16), take(channels));
    plan.layer(Kind::Shrink, [wide, channels], input, a, |i, o, tap| {
        if i >= inputs * 4 {
            return 0.0;
        }
        weights[(o * inputs + i / 4) * 16 + inner(i % 4, tap)]
    });
    plan.offsets(offsets);
    let (weights, offsets) = (take(channels * shifts * 9), take(channels));
    plan.layer(Kind::Same, [all, channels], costs, b, |i, o, tap| {
        if i >= shifts {
            return 0.0;
        }
        weights[(o * shifts + i) * 9 + tap]
    });
    let step = plan.offsets(offsets);
    step.plus = Some(a);
    step.cut = true;
    let mut now = b;
    for i in 0..LAYERS {
        let to = [a, b][i % 2];
        let (weights, offsets) = (take(channels * channels * 9), take(channels));
        plan.layer(Kind::Same, [channels; 2], now, to, |i, o, tap| {
            weights[(o * channels + i) * 9 + tap]
        });
        plan.offsets(offsets).cut = true;
        now = to;
    }
    let (weights, offsets) = (take(RESULTS * channels * 16), take(RESULTS));
    let results = [channels, RESULTS * 4];
    plan.layer(Kind::Enlarge, results, now, output, |i, o, tap| {
        weights[(o / 4 * channels + i) * 16 + inner(o % 4, tap)]
    });
    let offsets: Vec<f32> = offsets.iter().flat_map(|v| [*v; 4]).collect();
    plan.offsets(&offsets);
    plan.end();
    [input, costs, output]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Frame, Pixels, Renderer};
    use crispen_core::Image;

    const SIZE: [u32; 2] = [800, 480];

    /// Waves that move to the right behind a disc that falls.
    fn scene(t: f32) -> Image {
        Image::from_fn(SIZE[0], SIZE[1], |x, y| {
            let (x, y) = (x as f32 / 4.0, y as f32 / 4.0);
            let u = x - 9.0 * t;
            let back = [
                0.5 + 0.4 * (u * 0.21).sin() * (y * 0.13).cos(),
                0.45 + 0.35 * (u * 0.11 + y * 0.07).sin(),
                0.4 + 0.3 * (u * 0.05 - y * 0.19).cos(),
            ];
            let d = 30.0 - (x - 90.0).hypot(y - 40.0 - 14.0 * t);
            let d = (d * 4.0).clamp(0.0, 1.0);
            let disc = [0.9, 0.7, 0.2];
            let c: [f32; 3] = std::array::from_fn(|i| back[i] * (1.0 - d) + disc[i] * d);
            [c[0], c[1], c[2], 1.0]
        })
    }

    fn off(a: &[[f32; 4]], b: &Image) -> f32 {
        let all = a.iter().flatten().zip(b.pixels.iter().flatten());
        all.map(|(a, b)| (a - b).abs()).sum::<f32>() / (a.len() * 3) as f32
    }

    fn frame(r: &Renderer, image: &Image) -> Frame {
        let source = r.upload(SIZE[0], SIZE[1], Pixels::F32(&image.pixels));
        r.lay_over(&r.blank(SIZE), &[(&source.unwrap(), [0, 0])], false)
            .unwrap()
    }

    /// With half precision, and with single precision, which never uses matrix units.
    #[test]
    fn things_move_on_their_way() {
        let ctx = Context::headless().unwrap();
        for numbers in [Numbers::of(&ctx.device), Numbers::Single] {
            let r = Renderer::new(&ctx);
            let between = Between::with_numbers(&ctx, numbers).unwrap();
            let [first, last] = [0.0, 1.0].map(|t| frame(&r, &scene(t)));
            let to = r.blank(SIZE);
            let gap = Gap {
                first: first.view(),
                last: last.view(),
                size: SIZE,
                moment: 0.375,
                light: false,
                to: to.view(),
            };
            between.run(&ctx, &gap).unwrap();
            let found = r.read(&to).unwrap();
            // What the same network makes of them in PyTorch.
            for (x, y, want) in REFERENCE {
                let got = found.at(x, y);
                for c in 0..3 {
                    assert!((got[c] - want[c]).abs() < 4e-3, "{x},{y}: {got:?} {want:?}");
                }
            }
            between.blend(&ctx, &gap, false);
            let blend = r.read(&to).unwrap();
            let wanted = scene(0.375);
            let [found, blend] = [&found, &blend].map(|i| off(&i.pixels, &wanted));
            assert!(found < blend * 0.3, "{found} {blend}");
        }
    }

    /// How long the work takes: `cargo test --release -p crispen-gpu speed_of_between -- --ignored --nocapture`.
    #[test]
    #[ignore = "measures time"]
    fn speed_of_between() {
        let ctx = Context::headless().unwrap();
        let r = Renderer::new(&ctx);
        let between = Between::new(&ctx).unwrap();
        for size in [[1920, 1080], [3840, 2160]] {
            let [a, b, c] = [(); 3].map(|()| r.blank(size));
            let gap = Gap {
                first: a.view(),
                last: b.view(),
                size,
                moment: 0.5,
                light: false,
                to: c.view(),
            };
            let mut times = Vec::new();
            for _ in 0..30 {
                let start = std::time::Instant::now();
                between.run(&ctx, &gap).unwrap();
                r.wait().unwrap();
                times.push(start.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!("{size:?}: {:.1} ms, fastest {:.1} ms", times[15], times[0]);
        }
    }

    const REFERENCE: [(u32, u32, [f32; 3]); 4] = [
        (0, 0, [0.26950, 0.33681, 0.69599]),
        (360, 264, [0.90000, 0.70000, 0.20000]),
        (472, 208, [0.90000, 0.70000, 0.20000]),
        (799, 479, [0.44264, 0.11223, 0.66641]),
    ];
}
