//! Color scripts must give the same on the graphics card as on the processor.

use std::path::{Path, PathBuf};

use crispen_core::engine::cpu;
use crispen_core::engine::plan::plan;
use crispen_core::grade::{Effect, SCRIPT};
use crispen_core::script::{Script, Sources};
use crispen_core::*;
use crispen_gpu::{Context, Pixels, Renderer};

const SIZE: [u32; 2] = [41, 33];

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../crispen-core/tests/scripts")
}

/// Different numbers at every place, the same each time.
fn picture() -> Image {
    let mut p = Image::new(SIZE[0], SIZE[1]);
    let mut seed = 7u32;
    for c in p.pixels.iter_mut() {
        *c = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.0
        });
    }
    p
}

fn text(name: &str, text: &str) -> (String, Script) {
    let script = Script::build(Sources::text(name, text));
    (name.into(), script.unwrap_or_else(|e| panic!("{e}")))
}

/// Everything but the given function of colors.
fn plain(body: &str) -> String {
    format!(
        "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, \
         float p_R, float p_G, float p_B)\n{{ {body} }}"
    )
}

#[test]
fn scripts_match_the_cpu() {
    let ctx = match Context::headless() {
        Ok(c) => c,
        Err(e) if std::env::var_os("CRISPEN_REQUIRE_GPU").is_some() => panic!("{e}"),
        Err(e) => return eprintln!("skipped: {e}"),
    };
    let mut gpu = Renderer::new(&ctx);
    let own = ["arithmetic", "flow", "memory", "functions", "neighbours"].map(|n| {
        let script = Script::open(&folder().join(format!("{n}.dctl")));
        (n.to_string(), script.unwrap())
    });
    let mut scripts = Vec::from(own);
    let cube: String = (0..27)
        .map(|i| {
            let v = [i % 3, i / 3 % 3, i / 9].map(|v| (v * v) as f32 * 0.3 - 0.1);
            format!("{} {} {}\n", v[1], v[0], v[2])
        })
        .collect();
    scripts.push(text(
        "tables",
        &format!(
            "DEFINE_CUBE_LUT(t)\n{{\nLUT_1D_SIZE 3\nLUT_1D_INPUT_RANGE -0.5 1.25\n\
             LUT_3D_SIZE 3\n0 0 0\n0.75 0.5 0.25\n1 1 1\n{cube}}}\n{}",
            plain("float r = p_R * 1.5f - 0.2f; return APPLY_LUT(r, p_G, p_B, t);")
        ),
    ));
    scripts.push(text(
        "random",
        &plain(
            "uint s = p_X + p_Y * p_Width + TIMELINE_FRAME_INDEX * 977; \
             return make_float3(p_R + RAND(s), p_G, p_B);",
        ),
    ));
    scripts.push(text(
        "odd numbers",
        &plain(
            "float n = _sqrtf(-1.0f - p_R), i = 1.0f / (p_G - p_G); \
             float a = _isnan(n) + 2 * _isinf(i) + _fmaxf(n, 3.0f) + _clampf(n, 0.25f, 1.0f); \
             int big = (int)(i * 2.0f), none = (int)n; \
             if (n < 1.0f || n >= 1.0f || n == n) a = 99.0f; \
             float3 v = make_float3(1e30f, 2.0f, -1.0f) * 1e30f; \
             if (p_X == 3) return make_float3(a, i, p_B); \
             return make_float3(a + none, big == 2147483647, v.y > 1.0f && _isinf(v.x));",
        ),
    ));
    scripts.push(text(
        "endless",
        &plain(
            "while (p_X == 7 && p_Y == 5) p_R += 0.0f; \
             do { p_G *= 0.5f; } while (p_G > 0.1f); return make_float3(p_R, p_G, p_B);",
        ),
    ));
    let sum = " + p_R".repeat(900);
    scripts.push(text(
        "long",
        &plain(&format!("p_R = 1{sum}; return make_float3(p_R, 0, 0);")),
    ));
    let nested = format!("{}p_G{}", "_sqrtf(1.0f + ".repeat(30), ")".repeat(30));
    scripts.push(text(
        "deep",
        &plain(&format!("return make_float3({nested}, 0, 0);")),
    ));
    let ifs = "if (p_R > 0.01f) { p_R *= 0.9f; ".repeat(40) + &"}".repeat(40);
    scripts.push(text(
        "ifs",
        &plain(&format!("{ifs} return make_float3(p_R, p_G, 0);")),
    ));
    let chain: String = (0..90)
        .map(|i| format!("if (p_X == {i}) p_G = {i} * 0.1f; else "))
        .collect();
    scripts.push(text(
        "chain",
        &plain(&format!(
            "{chain} p_G = 0; return make_float3(p_R, p_G, 0);"
        )),
    ));
    for tag in ["DEFINE_DCTL_ALPHA_MODE_STRAIGHT", ""] {
        scripts.push(text(
            &format!("key {tag}"),
            &format!(
                "{tag}\n__DEVICE__ float4 transform(int p_Width, int p_Height, int p_X, int p_Y, \
                 float p_R, float p_G, float p_B, float p_A)
{{ return make_float4(p_R + 0.25f * p_A, p_G, p_B, 0.25f + 0.5f * p_A); }}"
            ),
        ));
    }

    let input = picture();
    for (name, script) in scripts {
        let mut luts = LutLibrary::default();
        luts.insert_script("s", script);
        let mut g = NodeGraph::default();
        let effect = Effect {
            plugin: format!("{SCRIPT}s"),
            ..Default::default()
        };
        let node = g.insert_effect(1, effect).unwrap();
        let window = &mut g.corrector_mut(1).unwrap().qualifier;
        window.enabled = true;
        window.luminance.high = 0.5;
        window.luminance.high_soft = 0.4;
        g.connect_key(Some(1), node).unwrap();
        g.connect_alpha(Some(node)).unwrap();
        let rq = RenderRequest {
            reach: &[],
            graphs: &[&g],
            luts: &luts,
            source_size: SIZE,
            output_size: SIZE,
            source_space: ColorSpace::DAVINCI,
            timeline: ColorSpace::DAVINCI,
            output: &OutputTransform::default(),
            output_lut: None,
            dead: &[],
            lens: Lens::default(),
            sizing: Sizing::default(),
            stabilizer: None,
            blanking: None,
            mattes: &Default::default(),
            masks: &NoMasks,
            frame: 4,
            frames: 6,
            view: View::Final,
            keep_timeline: true,
        };
        let p = plan(&rq).unwrap();
        let wanted = cpu::render(&p, &input);
        let source = gpu.upload(SIZE[0], SIZE[1], Pixels::F32(&input.pixels));
        let done = gpu.render(&p, &source.unwrap());
        let done = done.unwrap_or_else(|e| panic!("{name}: {e}"));
        let found = gpu.read(&done).unwrap();
        let mut worst = (0.0f32, String::new());
        for (i, (a, b)) in found.pixels.iter().zip(&wanted.pixels).enumerate() {
            for c in 0..4 {
                let off = (a[c] - b[c]).abs() / (1.0 + b[c].abs());
                if off.is_nan() || off > worst.0 {
                    let (x, y) = (i as u32 % SIZE[0], i as u32 / SIZE[0]);
                    worst = (off, format!("at {x}, {y}: {a:?} instead of {b:?}"));
                }
            }
        }
        eprintln!("{name}: {:.2e} {}", worst.0, worst.1);
        assert!(worst.0 < 2e-5, "{name}: {} {}", worst.0, worst.1);
        if name == "endless" {
            let at = (5 * SIZE[0] + 7) as usize;
            assert_eq!(wanted.pixels[at][..3], [0.0; 3]);
            assert_ne!(wanted.pixels[at + 1][..3], [0.0; 3]);
        }
    }
}
