//! Frame times for representative grades: `cargo run --release -p crispen-gpu --example bench`.
//!
//! Each figure is the median of 60 frames, from planning to the GPU reporting
//! completion, with the source already uploaded. A word after `--` limits the run to
//! the grades with it in their name.

use std::time::Instant;

use crispen_core::color::ColorSpace;
use crispen_core::engine::plan::{NoEffects, plan};
use crispen_core::grade::*;
use crispen_core::*;
use crispen_gpu::{Context, Pixels, Renderer};

fn median(mut run: impl FnMut()) -> f64 {
    for _ in 0..5 {
        run();
    }
    let mut t: Vec<f64> = (0..60)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn typical(g: &mut NodeGraph) {
    let c = g.corrector_mut(1).unwrap();
    (
        c.primaries.contrast,
        c.primaries.saturation,
        c.primaries.lift.b,
    ) = (1.2, 1.1, 0.02);
    c.primaries.temperature = 400.0;
    let mut second = Corrector::default();
    second.curves.master = Curve::new([[0.0, 0.0], [0.3, 0.27], [0.7, 0.74], [1.0, 1.0]]);
    second.hdr.light.exposure = 0.3;
    g.append(second);
    let mut third = Corrector::default();
    third.qualifier.enabled = true;
    third.qualifier.hue_width = 0.2;
    third.hue_curves.hue_vs_sat = Curve::new([[0.1, 1.2], [0.6, 0.9]]);
    third.windows.push(Window {
        shape: WindowShape::Circle { softness: 0.1 },
        ..Default::default()
    });
    g.append(third);
}

struct Disc(Mask);

impl MaskSource for Disc {
    fn mask(&self, _: &str, _: u32) -> Option<Mask> {
        Some(self.0.clone())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let only = std::env::args().nth(1).unwrap_or_default();
    let ctx = Context::headless()?;
    let mut r = Renderer::new(&ctx);
    println!("{}", ctx.name());
    let mut grades = vec![("color management only", NodeGraph::default())];
    let mut g = NodeGraph::default();
    typical(&mut g);
    grades.push(("3 nodes: primaries, curves+HDR, key+window", g.clone()));
    let mut many = g.clone();
    for i in 0..17 {
        let mut c = Corrector::default();
        (c.primaries.gain.r, c.primaries.contrast) = (1.0 + i as f32 * 0.001, 1.01);
        many.append(c);
    }
    grades.push(("20 nodes", many));
    let mut masked = g.clone();
    let mut c = Corrector::default();
    (c.primaries.gain.master, c.object.mask) = (1.3, "disc".into());
    masked.append(c);
    grades.push(("3 nodes + object mask", masked));
    let mut spatial = g;
    let mut c = Corrector::default();
    (c.noise_reduction.luma, c.noise_reduction.chroma) = (0.4, 0.5);
    (c.blur.sharpen, c.glow.amount) = (0.4, 0.3);
    spatial.append(c);
    grades.push(("3 nodes + noise reduction, sharpen, glow", spatial));

    for (name, set) in [
        (
            "shadows and highlights",
            (|c| (c.primaries.shadows, c.primaries.highlights) = (0.3, -0.3)) as fn(&mut Corrector),
        ),
        ("same, each pixel by itself", |c| {
            (c.primaries.shadows, c.primaries.highlights) = (0.3, -0.3);
            c.primaries.tone_reach = 0.0;
        }),
        ("skin smoothing", |c| c.skin.amount = 0.6),
        ("dehaze", |c| c.dehaze.amount = 0.6),
        ("lens blur", |c| c.lens_blur.radius = 0.02),
        ("mist", |c| c.mist.amount = 0.4),
        ("light rays", |c| {
            (c.rays.amount, c.rays.threshold) = (1.0, 0.0)
        }),
        ("starburst", |c| {
            (c.starburst.amount, c.starburst.threshold) = (20.0, 0.0)
        }),
        ("starburst, curved", |c| {
            (c.starburst.amount, c.starburst.curvature) = (20.0, 0.5)
        }),
        ("reflections", |c| c.reflections.amount = 1.0),
        ("reflections, streaks", |c| {
            c.reflections.amount = 1.0;
            c.reflections.elements = Reflections::looks()[3].1.clone();
        }),
        ("camera blur", |c| c.camera_blur.length = 0.1),
        ("film damage", |c| {
            (c.damage.dirt, c.damage.scratches) = (0.5, 0.5)
        }),
        ("camera blur, zoom", |c| c.camera_blur.zoom = 0.3),
        ("mosaic", |c| c.mosaic.size = 0.03),
        ("lens flare", |c| c.flare.amount = 1.0),
        ("despill", |c| c.despill.amount = 1.0),
        ("contrast pop", |c| c.contrast_pop.amount = 0.3),
        ("bands", |c| c.repair.bands = 0.004),
        ("stylize, paint", |c| c.stylize.kind = StylizeKind::Paint),
        ("stylize, sketch", |c| c.stylize.kind = StylizeKind::Sketch),
        ("original detail", |c| c.original_detail.amount = 1.0),
        ("halos", |c| c.halos.purple = 1.0),
        ("compression", |c| c.compression.enabled = true),
        ("old television", |c| c.tv.enabled = true),
        ("stylize, watercolor", |c| {
            c.stylize.kind = StylizeKind::Watercolor
        }),
        ("prism", |c| c.prism.distance = 0.02),
        ("sky, drawn", |c| {
            (c.sky.kind, c.sky.match_light) = (SkyKind::Drawn, 0.5);
            c.qualifier.enabled = true;
            c.qualifier.luminance.low = 0.5;
        }),
        ("sky, light from close by", |c| {
            (c.sky.kind, c.sky.match_light) = (SkyKind::Drawn, 0.5);
            c.sky.match_near = 1.0;
            c.qualifier.enabled = true;
            c.qualifier.luminance.low = 0.5;
        }),
        ("gate, filled", |c| {
            (c.gate.enabled, c.gate.ratio, c.gate.fill) = (true, 1.33, GateFill::Picture)
        }),
        ("trails, 4 copies of one frame", |c| {
            (c.trails.kind, c.trails.same_frame) = (TrailKind::Trails, true)
        }),
        ("distort, ripples", |c| {
            c.distort.kind = DistortKind::Ripples
        }),
        ("distort, a line", |c| {
            c.distort.pins = [0.1, 0.9]
                .map(|x| DistortPin {
                    from: [x, 0.5],
                    to: [x, 0.4],
                    joined: x > 0.5,
                })
                .to_vec();
        }),
        ("distort, 8 pins", |c| {
            c.distort.pins = (0..8)
                .map(|i| {
                    let at = [0.1 + 0.1 * i as f32, 0.5];
                    DistortPin {
                        from: [at[0], 0.45],
                        to: at,
                        joined: false,
                    }
                })
                .collect();
        }),
        ("texture, one size", |c| c.texture.small = -0.5),
        ("texture, all sizes, color apart", |c| {
            let t = &mut c.texture;
            t.apart = true;
            (t.tiny, t.fine, t.small) = (-0.5, 0.3, -0.2);
            (t.medium, t.coarse, t.rough) = (0.3, 0.2, 0.3);
            t.color = [-1.0, -0.8, -0.6, -0.4, -0.3, -0.2];
        }),
        ("texture, all sizes", |c| {
            let t = &mut c.texture;
            (t.tiny, t.fine, t.small) = (0.3, 0.3, 0.3);
            (t.medium, t.coarse, t.rough) = (0.3, 0.3, 0.3);
        }),
        ("patch", |c| {
            c.patch.enabled = true;
            c.windows.push(Default::default());
        }),
        ("even out", |c| {
            c.even_out.color = [0.4, 0.2, 0.12];
            (c.even_out.hue, c.even_out.saturation) = (0.7, 0.6);
        }),
        ("screen key", |c| c.screen.enabled = true),
        ("object mask", |c| c.object.mask = "disc".into()),
        ("object mask with hair", |c| {
            (c.object.mask, c.object.hair) = ("disc".into(), true);
        }),
        ("motion blur", |c| c.motion_blur.shutter = 0.5),
        ("circle window", |c| c.windows.push(Window::default())),
        ("curve window", |c| {
            let k = 0.55;
            let points = vec![
                [0.0, -1.0, -k, 0.0, k, 0.0],
                [1.0, 0.0, 0.0, -k, 0.0, k],
                [0.0, 1.0, k, 0.0, -k, 0.0],
                [-1.0, 0.0, 0.0, k, 0.0, -k],
            ];
            c.windows.push(Window {
                shape: WindowShape::Curve {
                    points,
                    softness: 0.1,
                    inside: 0.1,
                },
                size: [0.4, 0.4],
                ..Default::default()
            });
        }),
    ] {
        let mut g = NodeGraph::default();
        set(g.corrector_mut(1).expect("the first node"));
        grades.push((name, g));
    }

    let disc = Disc(Mask::new(
        &(0..mask::MASK_SIZE.pow(2))
            .map(|i| {
                let at = |v: usize| v as f32 / mask::MASK_SIZE as f32 - 0.5;
                let (x, y) = (at(i % mask::MASK_SIZE), at(i / mask::MASK_SIZE));
                (0.3 - x.hypot(y)) * 100.0 + 0.5
            })
            .collect::<Vec<_>>(),
    ));
    let (luts, out) = (LutLibrary::default(), OutputTransform::default());
    for (label, w, h) in [
        ("1080p", 1920, 1080),
        ("UHD", 3840, 2160),
        ("8K", 7680, 4320),
    ] {
        let px: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                [
                    (i % w) as f32 / w as f32,
                    (i / w) as f32 / h as f32,
                    0.4,
                    1.0,
                ]
            })
            .collect();
        let source = r.upload(w, h, Pixels::F32(&px))?;
        // The next frame, moved by a hundredth of the height, over a fine pattern.
        let step = h / 100;
        let moving = [0, step].map(|by| {
            let px: Vec<[f32; 4]> = (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w + by) as f32 / h as f32, (i / w) as f32 / h as f32);
                    let c = 0.4 + 0.1 * (x * 71.0 + (y * 23.0).sin()).sin() * (y * 57.0).cos();
                    [c, c, c, 1.0]
                })
                .collect();
            r.upload(w, h, Pixels::F32(&px))
        });
        let [now, next] = moving;
        let moving = [now?, next?];
        for (name, g) in grades.iter().filter(|(name, _)| name.contains(&only)) {
            let moves = name.ends_with("motion blur");
            let rq = RenderRequest {
                reach: &[],
                graphs: &[g],
                luts: &luts,
                source_size: [w, h],
                output_size: [w, h],
                source_space: "arri-logc4".parse()?,
                timeline: ColorSpace::DAVINCI,
                output: &out,
                output_lut: None,
                dead: &[],
                lens: Lens::default(),
                sizing: Sizing::default(),
                stabilizer: None,
                blanking: None,
                mattes: &Default::default(),
                masks: &disc,
                frame: 0,
                view: View::Final,
                frames: 1 + moves as u32,
                keep_timeline: false,
            };
            let ms = median(|| {
                let plan = plan(&rq).unwrap();
                if moves {
                    let both = [&moving[0], &moving[1]];
                    r.render_with(&plan, &both, &mut NoEffects).unwrap();
                } else {
                    r.render(&plan, &source).unwrap();
                }
                r.wait().unwrap();
            });
            println!("{label:>6}  {ms:7.2} ms  {name}");
            if name.starts_with("20") {
                let frame = r.render(&plan(&rq)?, &source)?;
                let ms = median(|| {
                    r.measure(&frame, out.space);
                    r.wait().unwrap();
                });
                println!("{label:>6}  {ms:7.2} ms  all scopes");
            }
        }
    }
    Ok(())
}
