use std::collections::BTreeMap;

use serde_json::json;

use super::*;

const HEAD: &str = "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, \
                    float p_R, float p_G, float p_B)\n";

fn build(files: &[(&str, &str)]) -> Result<Script, ScriptError> {
    Script::build(Sources {
        main: files[0].0.into(),
        files: files
            .iter()
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect(),
        path: None,
    })
}

/// A script with these statements in its main function, which starts in line 2.
fn body(text: &str) -> Result<Script, ScriptError> {
    build(&[("a.dctl", &format!("{HEAD}{{ {text} }}"))])
}

fn refused(text: &str) -> (u32, String) {
    let e = build(&[("a.dctl", text)]).expect_err(text);
    assert_eq!(e.file, "a.dctl");
    (e.line, e.message)
}

fn refused_body(text: &str) -> String {
    let e = body(text).expect_err(text);
    assert_eq!(e.line, 2, "{e}");
    e.message
}

#[test]
fn mistakes_are_named_with_their_line() {
    let line = |n: u32, text: &str| (n, text.to_string());
    assert_eq!(
        refused("\n\nfloat3 nothing() { return 1; }"),
        line(1, "there is no function named `transform`")
    );
    assert_eq!(
        refused(&format!("{HEAD}{{\n  float a = p_R\n  return a;\n}}")),
        line(4, "expected `;`, found `return`")
    );
    assert_eq!(
        refused(&format!("{HEAD}{{\n\n return p_Q; }}")),
        line(4, "unknown name `p_Q`")
    );
    for (text, message) in [
        ("return p_R;", "expected float3, found float"),
        (
            "float a[p_X];",
            "the size of an array has to be a fixed number",
        ),
        ("float a[0];", "an array cannot have 0 elements"),
        ("return _nothing(p_R);", "unknown function `_nothing`"),
        ("return _powf(p_R);", "`_powf` takes 2 values"),
        (
            "float a = p_R % 2.0f;",
            "this needs whole numbers; use _fmod",
        ),
        ("p_Width = 3; int a = 5 / 0;", "division by zero"),
        ("const float a = 1.0f; a = 2.0f;", "`a` is constant"),
        ("break;", "`break` outside of a loop"),
        ("float3 c; return c.q;", "float3 has no part `q`"),
        ("int a = 1; a->x = 2;", "expected a pointer"),
        (
            "float *p;",
            "a pointer has to point to something from the start",
        ),
        (
            "switch (p_X) { case 1: case 1: break; }",
            "the case 1 is there twice",
        ),
        (
            "switch (p_X) { default: break; case 1: default: break; }",
            "`default` is there twice",
        ),
        ("goto end;", "`goto` cannot stand here"),
    ] {
        assert_eq!(refused_body(text), message, "{text}");
    }
}

#[test]
fn endless_and_huge_scripts_are_refused() {
    let endless = "a loop does not end, or takes too many turns";
    let first = |text: &str| body(text).expect_err(text).message;
    assert_eq!(first("while (true) { p_R += 1.0f; }"), endless);
    assert_eq!(first("for (int i = 0; i >= 0; i = 0) {}"), endless);
    let many = "for (int i = 0; i < 1000000; i++) for (int j = 0; j < 1000000; j++) p_R += i;";
    assert_eq!(first(many), endless);
    let own = format!("__DEVICE__ int f(int a) {{ return f(a); }} {HEAD}{{ f(1); }}");
    assert_eq!(refused(&own).1, "`f` calls itself");

    // Each line doubles the last one.
    let mut bomb = String::from("#define A0 1 +\n");
    for i in 1..40 {
        bomb += &format!("#define A{i} A{0} A{0}\n", i - 1);
    }
    let bomb = format!("{bomb}{HEAD}{{ return A39 1; }}");
    assert_eq!(refused(&bomb).1, "the script is too long");

    let deep = format!(
        "{HEAD}{{ return {}1{}; }}",
        "(".repeat(5000),
        ")".repeat(5000)
    );
    assert_eq!(refused(&deep).1, "this is nested too deeply");
    let wide = format!("{HEAD}{{ p_R = 1{}; }}", " + p_R".repeat(5000));
    assert_eq!(refused(&wide).1, "this value has too many parts");
    let again = build(&[("a.dctl", "#include \"a.dctl\"\n")]).unwrap_err();
    assert_eq!(again.message, "files include each other");
}

#[test]
fn a_loop_that_only_sometimes_ends_gives_black() {
    // Only this color makes it turn forever, which building does not notice.
    let s = body("while (p_R == 0.625f) { p_G += 1.0f; } return make_float3(p_R, p_G, 1.0f);");
    let s = s.unwrap();
    let none = BTreeMap::new();
    assert_eq!(s.color([0.5, 0.25, 0.0], &none), [0.5, 0.25, 1.0]);
    assert_eq!(s.color([0.625, 0.25, 0.0], &none), [0.0; 3]);
}

#[test]
fn controls_become_settings() {
    let text = format!(
        "DEFINE_UI_PARAMS(gain, Gain, DCTLUI_SLIDER_FLOAT, 1.5, 0.0, 4.0, 0.1)
DEFINE_UI_PARAMS(steps, Number of steps, DCTLUI_SLIDER_INT, 3, 1, 9, 1)
DEFINE_UI_PARAMS(turn, Swap, DCTLUI_CHECK_BOX, 0)
DEFINE_UI_PARAMS(mode, Mode, DCTLUI_COMBO_BOX, 1, {{ ADD, TIMES }}, {{ Add it, Multiply }})
DEFINE_UI_PARAMS(tint, Tint, DCTLUI_COLOR_PICKER, 1.0, 0.5, 0.25)
DEFINE_UI_PARAMS(more, More, DCTLUI_VALUE_BOX, -2.5)
DEFINE_UI_TOOLTIP(Gain, \"How bright, if at all\")
{HEAD}{{
    float g = mode == TIMES ? p_R * gain : p_R + gain;
    float3 c = make_float3(g, p_G * steps, more) * 1.0f;
    c = make_float3(c.x * tint.x, c.y * tint.y, c.z * tint.z);
    return turn ? make_float3(c.z, c.y, c.x) : c;
}}"
    );
    let s = build(&[("a.dctl", &text)]).unwrap();
    let kinds: Vec<_> = s
        .params
        .iter()
        .map(|p| (p.label.as_str(), p.kind))
        .collect();
    use ParamKind::*;
    let wanted = [
        ("Gain", Number),
        ("Number of steps", Integer),
        ("Swap", Boolean),
        ("Mode", Choice),
        ("Tint", Color),
        ("More", Number),
    ];
    assert_eq!(kinds, wanted);
    assert_eq!(s.params[0].hint, "How bright, if at all");
    assert_eq!(s.params[0].range, Some([0.0, 4.0]));
    assert_eq!(s.params[3].options, ["Add it", "Multiply"]);
    assert!(s.color_only);
    let c = [0.5, 0.25, 0.0];
    assert_eq!(s.color(c, &BTreeMap::new()), [0.75, 0.375, -0.625]);
    let set = json!({"mode": "Add it", "turn": true, "gain": 2.0, "steps": 4,
                     "tint": [1.0, 1.0, 1.0]});
    let set: BTreeMap<_, _> = serde_json::from_value(set).unwrap();
    s.check(&set).unwrap();
    assert_eq!(s.color(c, &set), [-2.5, 1.0, 2.5]);
    let bad = |v| s.check(&serde_json::from_value(v).unwrap()).unwrap_err();
    let text = bad(json!({"mode": "Divide"})).to_string();
    assert_eq!(text, "parameter `mode` needs one of its options");
    let text = bad(json!({"gian": 1.0})).to_string();
    assert_eq!(text, "there is no parameter `gian`");
}

#[test]
fn tables_are_read_and_mixed_between_entries() {
    let cube: String = (0..8)
        .map(|i| format!("{} {} {}\n", i & 1, (i >> 1 & 1) * 2, i >> 2))
        .collect();
    let both = format!(
        "LUT_1D_SIZE 3\nLUT_1D_INPUT_RANGE 0 2\nLUT_3D_SIZE 2\n\
                        0 0 0\n0.25 0.25 0.25\n1 1 1\n{cube}"
    );
    let text = format!(
        "DEFINE_LUT(outer, tables/both.cube)
DEFINE_CUBE_LUT(inner)
{{
LUT_3D_SIZE 2
{cube}
}}
{HEAD}{{ float3 a = APPLY_LUT(p_R, p_G, p_B, outer), b = APPLY_LUT(p_R, p_G, p_B, inner);
    return p_R > 0.9f ? b : a; }}"
    );
    let s = build(&[("a.dctl", &text), ("tables/both.cube", &both)]).unwrap();
    assert!(s.color_only);
    let none = BTreeMap::new();
    assert_eq!(s.color([0.5, 1.0, 1.5], &none), [0.125, 0.5, 0.625]);
    assert_eq!(s.color([1.0, 0.75, 0.25], &none), [1.0, 1.5, 0.25]);
    let missing = build(&[("a.dctl", &text)]).unwrap_err();
    assert_eq!(missing.message, "`tables/both.cube` is missing");
    assert_eq!(missing.line, 1);
}

#[test]
fn keys_are_multiplied_in_unless_the_script_wants_them_straight() {
    let text = "__DEVICE__ float4 transform(int p_Width, int p_Height, int p_X, int p_Y, \
                float p_R, float p_G, float p_B, float p_A)
{ return make_float4(p_R + 0.25f * p_A, p_G, p_B, p_A * 0.5f); }";
    let mut p = Image::new(1, 1);
    p.pixels[0] = [0.5, 0.25, 1.0, 1.0];
    let mut key = Image::new(1, 1);
    key.pixels[0][3] = 0.5;
    let run = |text: &str, key| {
        let s = build(&[("a.dctl", text)]).unwrap();
        assert!(s.uses_key && !s.color_only);
        s.render(&p, key, 1, &BTreeMap::new()).pixels[0]
    };
    assert_eq!(run(text, None), [1.5, 0.5, 2.0, 0.5]);
    assert_eq!(run(text, Some(&key)), [1.5, 0.5, 2.0, 0.25]);
    let straight = format!("DEFINE_DCTL_ALPHA_MODE_STRAIGHT\n{text}");
    assert_eq!(run(&straight, Some(&key)), [0.625, 0.25, 1.0, 0.25]);
}

#[test]
fn only_scripts_that_see_nothing_else_can_go_into_a_table() {
    for (text, only) in [
        ("return make_float3(p_G, p_B, p_R);", true),
        ("return make_float3(p_X, 0.0f, 0.0f);", false),
        (
            "return make_float3(TIMELINE_FRAME_INDEX, 0.0f, 0.0f);",
            false,
        ),
        (
            "uint s = 5; return make_float3(RAND(s), 0.0f, 0.0f);",
            false,
        ),
    ] {
        assert_eq!(body(text).unwrap().color_only, only, "{text}");
    }
}

#[test]
fn random_numbers_are_even_and_unrelated() {
    let text = format!(
        "{HEAD}{{ uint s = p_X + p_Y * p_Width; float a = RAND(s); \
         uint t = s + 1; return make_float3(a, RAND(t), a); }}"
    );
    let s = build(&[("a.dctl", &text)]).unwrap();
    let out = s.render(&Image::new(256, 256), None, 1, &BTreeMap::new());
    let n = out.pixels.len() as f32;
    let mean = |f: &dyn Fn(&[f32; 4]) -> f32| out.pixels.iter().map(f).sum::<f32>() / n;
    let m = mean(&|p| p[0]);
    let spread = mean(&|p| (p[0] - 0.5).powi(2));
    let related = mean(&|p| (p[0] - 0.5) * (p[1] - 0.5));
    assert!((m - 0.5).abs() < 0.005, "{m}");
    assert!((spread - 1.0 / 12.0).abs() < 0.001, "{spread}");
    assert!(related.abs() < 0.001, "{related}");
}

#[test]
fn a_mistake_in_a_called_function_is_named() {
    let text = format!(
        "__DEVICE__ float f(float a) {{ return b; }}\n{HEAD}{{\nfor (int i = 0; i < 3; i++) p_R += f(p_G);\nreturn make_float3(p_R, p_G, p_B); }}"
    );
    let (line, message) = refused(&text);
    assert_eq!(line, 1);
    assert!(message.contains("`b`"), "{message}");
}
