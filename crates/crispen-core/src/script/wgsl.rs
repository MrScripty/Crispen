//! Writes a script as a shader. The numbers are those of [`super::machine`], as far as a
//! graphics card can give them.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::lower::{Arg, Checked, E, K, MOST_TURNS, Place, Root, S, Step, part};
use super::machine::{Fun, Grid, Table};
use super::parse::{Base, BinOp, Struct, Ty, UnOp};

/// Parts of a value within each other before it is split up. The shader compiler takes
/// about 200, of which one part may need several.
const DEEPEST: u32 = 24;

const FRAME: &str = "
struct Info {
    size: vec2<u32>,
    frame: i32,
    // Always 0, which the compiler does not know.
    zero: u32,
    keyed: vec4<u32>,
    params: array<vec4<u32>, PARAMS>,
}
@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> data: array<u32>;
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var key: texture_2d<f32>;
@group(0) @binding(4) var output: texture_storage_2d<rgba32float, write>;

var<private> turns: u32;

fn odd(bits: u32) -> f32 { return bitcast<f32>(bits ^ info.zero); }
fn nan() -> f32 { return odd(0x7fc00000u); }
fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u; }
fn is_finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
fn least(a: f32, b: f32) -> f32 {
    return select(select(min(a, b), a, is_nan(b)), b, is_nan(a));
}
fn most(a: f32, b: f32) -> f32 {
    return select(select(max(a, b), a, is_nan(b)), b, is_nan(a));
}
fn to_int(x: f32) -> i32 {
    let r = select(i32(clamp(x, -2147483648.0, 2147483520.0)), 2147483647, x >= 2147483648.0);
    return select(r, 0, is_nan(x));
}
fn to_uint(x: f32) -> u32 {
    let r = select(u32(clamp(x, 0.0, 4294967040.0)), 4294967295u, x >= 4294967296.0);
    return select(r, 0u, is_nan(x));
}
fn word(i: i32) -> u32 {
    if (u32(i) >= WORDSu) { return 0u; }
    return data[i];
}
fn pixel(x: i32, y: i32) -> vec4<f32> {
    let at = clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(info.size) - 1);
    let c = textureLoad(picture, at, 0);
    return c * COVERS;
}
fn pixel_key(x: i32, y: i32) -> f32 {
    if (info.keyed.x == 0u) { return 1.0; }
    let at = clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(info.size) - 1);
    return textureLoad(key, at, 0).a;
}
";

/// Functions that shaders do not have, or not for all numbers.
fn helper(fun: Fun) -> (&'static str, &'static str) {
    use Fun::*;
    match fun {
        Abs => ("abs", ""),
        WholeAbs => ("abs", ""),
        Exp => ("exp", ""),
        Exp2 => ("exp2", ""),
        Ceil => ("ceil", ""),
        Floor => ("floor", ""),
        Trunc => ("trunc", ""),
        Cos => ("cos", ""),
        Sin => ("sin", ""),
        Tan => ("tan", ""),
        Atan => ("atan", ""),
        WholeMin | UintMin => ("min", ""),
        WholeMax | UintMax => ("max", ""),
        Min => ("least", ""),
        Max => ("most", ""),
        IsNan => ("is_nan", ""),
        Log => (
            "c_log",
            "fn c_log(x: f32) -> f32 { return select(log(x), nan(), x < 0.0); }",
        ),
        Log2 => (
            "c_log2",
            "fn c_log2(x: f32) -> f32 { return select(log2(x), nan(), x < 0.0); }",
        ),
        Log10 => (
            "c_log10",
            "fn c_log10(x: f32) -> f32 {
    return select(log2(x) * 0.30102999566398120, nan(), x < 0.0);
}",
        ),
        // The exact power of two times a small rest.
        Exp10 => (
            "c_exp10",
            "fn c_exp10(x: f32) -> f32 {
    if (!(abs(x) < 38.0)) { return exp2(x * 3.32192809488736235); }
    let n = round(x * 3.32192809488736235);
    let rest = (x - n * 0.301025390625) - n * 4.60503898119521e-6;
    return exp(rest * 2.302585092994046) * exp2(n);
}",
        ),
        Sqrt => (
            "c_sqrt",
            "fn c_sqrt(x: f32) -> f32 { return select(sqrt(x), nan(), x < 0.0); }",
        ),
        Cbrt => (
            "c_cbrt",
            "fn c_cbrt(x: f32) -> f32 {
    if (x == 0.0 || !is_finite(x)) { return x; }
    let a = abs(x);
    var r = exp2(log2(a) / 3.0);
    r = r - (r * r * r - a) / (3.0 * r * r);
    return select(r, -r, x < 0.0);
}",
        ),
        Rsqrt => (
            "c_rsqrt",
            "fn c_rsqrt(x: f32) -> f32 {
    return select(select(inverseSqrt(x), odd(0x7f800000u), x == 0.0), nan(), x < 0.0);
}",
        ),
        // `round` takes halves to the even number.
        Round => (
            "c_round",
            "fn c_round(x: f32) -> f32 {
    let t = trunc(x);
    return select(t, t + sign(x), abs(x - t) >= 0.5);
}",
        ),
        CosPi => (
            "c_cospi",
            "fn c_cospi(x: f32) -> f32 {
    return cos((x - 2.0 * trunc(x * 0.5)) * 3.14159265358979323);
}",
        ),
        SinPi => (
            "c_sinpi",
            "fn c_sinpi(x: f32) -> f32 {
    return sin((x - 2.0 * trunc(x * 0.5)) * 3.14159265358979323);
}",
        ),
        // Those of graphics cards are coarse near the ends.
        Acos => (
            "c_acos",
            "fn c_acos(x: f32) -> f32 {
    let y = sqrt((1.0 - x) * (1.0 + x));
    return select(c_atan2(y, x), nan(), !(abs(x) <= 1.0));
}",
        ),
        Asin => (
            "c_asin",
            "fn c_asin(x: f32) -> f32 {
    let y = sqrt((1.0 - x) * (1.0 + x));
    return select(c_atan2(x, y), nan(), !(abs(x) <= 1.0));
}",
        ),
        Acosh => (
            "c_acosh",
            "fn c_acosh(x: f32) -> f32 {
    if (!(x >= 1.0)) { return nan(); }
    if (x > 1.0e9) { return log(x) + 0.693147180559945; }
    return log(x + sqrt((x - 1.0) * (x + 1.0)));
}",
        ),
        Asinh => (
            "c_asinh",
            "fn c_asinh(x: f32) -> f32 {
    let a = abs(x);
    if (a < 0.05) { return x * (1.0 - a * a * (1.0 / 6.0 - a * a * (0.075 - a * a / 22.4))); }
    var r = log(a) + 0.693147180559945;
    if (a < 1.0e9) { r = log(a + sqrt(a * a + 1.0)); }
    return select(r, -r, x < 0.0);
}",
        ),
        Atanh => (
            "c_atanh",
            "fn c_atanh(x: f32) -> f32 {
    let a = abs(x);
    if (!(a <= 1.0)) { return nan(); }
    if (a < 0.05) { return x * (1.0 + a * a * (1.0 / 3.0 + a * a * (0.2 + a * a / 7.0))); }
    let r = 0.5 * log((1.0 + a) / (1.0 - a));
    return select(r, -r, x < 0.0);
}",
        ),
        Cosh => (
            "c_cosh",
            "fn c_cosh(x: f32) -> f32 { let e = exp(abs(x) * 0.5); return 0.5 * e * e + 0.5 / e / e; }",
        ),
        Sinh => (
            "c_sinh",
            "fn c_sinh(x: f32) -> f32 {
    let a = abs(x);
    if (a < 0.2) { return x * (1.0 + a * a / 6.0 * (1.0 + a * a / 20.0 * (1.0 + a * a / 42.0))); }
    let e = exp(a * 0.5);
    let r = 0.5 * e * e - 0.5 / e / e;
    return select(r, -r, x < 0.0);
}",
        ),
        Tanh => (
            "c_tanh",
            "fn c_tanh(x: f32) -> f32 {
    let a = abs(x);
    if (a < 0.1) { return x * (1.0 - a * a * (1.0 / 3.0 - a * a * (2.0 / 15.0 - a * a * 17.0 / 315.0))); }
    let r = 1.0 - 2.0 / (exp(2.0 * a) + 1.0);
    return select(r, -r, x < 0.0);
}",
        ),
        IsInf => (
            "c_isinf",
            "fn c_isinf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }",
        ),
        SignBit => (
            "c_signbit",
            "fn c_signbit(x: f32) -> bool { return (bitcast<u32>(x) >> 31u) != 0u; }",
        ),
        Pow => (
            "c_pow",
            "fn c_pow(x: f32, y: f32) -> f32 {
    if (y == 0.0 || x == 1.0) { return 1.0; }
    if (is_nan(x) || is_nan(y) || x < 0.0) { return nan(); }
    if (x == 0.0) { return select(0.0, odd(0x7f800000u), y < 0.0); }
    return pow(x, y);
}",
        ),
        CopySign => (
            "c_copysign",
            "fn c_copysign(x: f32, y: f32) -> f32 {
    return bitcast<f32>((bitcast<u32>(x) & 0x7fffffffu) | (bitcast<u32>(y) & 0x80000000u));
}",
        ),
        Mod => (
            "c_mod",
            "fn c_mod(x: f32, y: f32) -> f32 {
    if (y == 0.0 || !is_finite(x) || is_nan(y)) { return nan(); }
    if (!is_finite(y)) { return x; }
    let b = abs(y);
    var a = abs(x);
    // Large quotients lose digits, so they are taken away in steps.
    for (var i = 0; i < 48 && a >= b; i += 1) {
        let q = floor(a / b);
        if (q < 4194304.0) {
            a = fma(-q, b, a);
            if (a < 0.0) { a += b; }
        } else {
            let part = floor(q / 4194304.0) * 4194304.0;
            a = abs(fma(-part, b, a));
        }
    }
    return select(a, -a, x < 0.0);
}",
        ),
        Atan2 => (
            "c_atan2",
            "",
        ),
        Ldexp => (
            "c_ldexp",
            "fn c_ldexp(x: f32, by: i32) -> f32 {
    let n = clamp(by, -300, 300);
    var r = x;
    var left = n;
    for (var i = 0; i < 4; i += 1) {
        let k = clamp(left, -100, 100);
        r *= bitcast<f32>(u32(k + 127) << 23u);
        left -= k;
    }
    return r;
}",
        ),
        Rand => (
            "c_rand",
            "fn c_rand(seed: u32) -> f32 {
    var h = seed * 0x9e3779b1u + 0x85ebca77u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}",
        ),
        Exponent => (
            "c_exponent",
            "fn c_exponent(x: f32) -> i32 {
    if (x == 0.0 || !is_finite(x)) { return 0; }
    return i32((bitcast<u32>(x) >> 23u) & 255u) - 126;
}",
        ),
        Mantissa => (
            "c_mantissa",
            "fn c_mantissa(x: f32) -> f32 {
    if (x == 0.0 || !is_finite(x)) { return x; }
    return bitcast<f32>((bitcast<u32>(x) & 0x807fffffu) | 0x3f000000u);
}",
        ),
    }
}

/// A polynomial, as what graphics cards have may be off by a thousandth.
const ATAN2: &str = "fn c_atan2(y: f32, x: f32) -> f32 {
    if (is_nan(x) || is_nan(y)) { return nan(); }
    let a = abs(x);
    let b = abs(y);
    let high = max(a, b);
    var r = 0.0;
    if (high > 0.0) {
        var t = min(a, b) / high;
        if (!is_finite(high)) { t = select(0.0, 1.0, a == b); }
        var base = 0.0;
        if (t > 0.41421356) {
            t = (t - 1.0) / (t + 1.0);
            base = 0.785398163397448;
        }
        let s = t * t;
        r = base + t + t * s * (-0.333329491539 + s * (0.199777106478
            + s * (-0.138776856032 + s * 0.0805374449538)));
    }
    if (b > a) { r = 1.57079632679489662 - r; }
    if ((bitcast<u32>(x) >> 31u) != 0u) { r = 3.14159265358979323 - r; }
    return select(r, -r, (bitcast<u32>(y) >> 31u) != 0u);
}";

struct Writer<'a> {
    structs: &'a [Struct],
    /// Types of the variables of this function.
    vars: &'a [Ty],
    out: String,
    depth: usize,
    next: usize,
    used: BTreeSet<&'static str>,
    helpers: String,
}

/// The shader for a checked script with so many words of settings and constants.
pub fn write(
    checked: &Checked,
    tables: &[Table],
    params: usize,
    data: usize,
    premultiplied: bool,
) -> String {
    let mut w = Writer {
        structs: &checked.structs,
        vars: &[],
        out: String::new(),
        depth: 0,
        next: 0,
        used: BTreeSet::new(),
        helpers: String::new(),
    };
    for (i, s) in checked.structs.iter().enumerate() {
        let _ = write!(w.out, "struct S{i} {{ ");
        for (k, (_, ty)) in s.fields.iter().enumerate() {
            let _ = write!(w.out, "m{k}: {}, ", w.ty(ty));
        }
        w.out.push_str("}\n");
    }
    for (i, t) in tables.iter().enumerate() {
        w.table(i, t);
    }
    for (i, f) in checked.functions.iter().enumerate() {
        let mut head = Vec::new();
        for (v, by_ref) in f.params.iter().enumerate() {
            let ty = w.ty(&f.vars[v]);
            head.push(match by_ref {
                true => format!("v{v}: ptr<function, {ty}>"),
                false => format!("p{v}: {ty}"),
            });
        }
        let result = match &f.result {
            Ty::Void => String::new(),
            ty => format!(" -> {}", w.ty(ty)),
        };
        w.line(&format!("fn f{i}({}){result} {{", head.join(", ")));
        w.depth = 1;
        w.vars = &f.vars;
        for (v, ty) in f.vars.iter().enumerate() {
            match f.params.get(v) {
                Some(true) => {}
                Some(false) => w.line(&format!("var v{v} = p{v};")),
                None => {
                    let ty = w.ty(ty);
                    w.line(&format!("var v{v}: {ty};"));
                }
            }
        }
        w.block(&f.body);
        w.depth = 0;
        w.line("}");
    }
    let mut color = String::new();
    if !checked.textures {
        for c in ["c.r", "c.g", "c.b", "k"].iter().take(checked.takes) {
            let _ = write!(color, ", {c}");
        }
    }
    let alpha = if checked.gives == 4 { "r.a" } else { "1.0" };
    let undo = match premultiplied && checked.gives == 4 {
        true => "\n    if (o.a > 0.0) { o = vec4<f32>(o.rgb / o.a, o.a); }",
        false => "",
    };
    let covers = match premultiplied {
        true => "pixel_key(x, y)",
        false => "1.0",
    };
    let main = format!(
        "@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (any(id.xy >= info.size)) {{ return; }}
    let c = pixel(i32(id.x), i32(id.y));
    let k = pixel_key(i32(id.x), i32(id.y));
    let size = vec2<i32>(info.size);
    let r = f{}(size.x, size.y, i32(id.x), i32(id.y){color});
    var o = vec4<f32>(r.rgb, {alpha});
    for (var i = 0; i < 4; i += 1) {{
        if (!is_finite(o[i]) || turns > {MOST_TURNS}u) {{ o[i] = 0.0; }}
    }}{undo}
    textureStore(output, id.xy, o);
}}
",
        checked.entry,
    );
    let frame = FRAME
        .replace("PARAMS", &params.div_ceil(4).max(1).to_string())
        .replace("COVERS", covers)
        .replace("WORDS", &data.to_string());
    [&frame, &w.helpers, "\n", &w.out, &main].concat()
}

const LETTERS: [&str; 4] = ["x", "y", "z", "w"];

fn literal(b: Base, v: u32) -> String {
    match b {
        Base::Bool => (v != 0).to_string(),
        Base::Uint => format!("{v}u"),
        Base::Int if v == 1 << 31 => "(-2147483647i - 1i)".into(),
        Base::Int if (v as i32) < 0 => format!("({}i)", v as i32),
        Base::Int => format!("{v}i"),
        Base::Float => {
            let x = f32::from_bits(v);
            if !(x.is_normal() || v == 0) {
                format!("odd({v}u)")
            } else if x < 0.0 {
                format!("({x:?}f)")
            } else {
                format!("{x:?}f")
            }
        }
    }
}

fn name(b: Base) -> &'static str {
    match b {
        Base::Bool => "bool",
        Base::Int => "i32",
        Base::Uint => "u32",
        Base::Float => "f32",
    }
}

fn from_word(b: Base, word: &str) -> String {
    match b {
        Base::Bool => format!("({word} != 0u)"),
        Base::Uint => word.into(),
        _ => format!("bitcast<{}>({word})", name(b)),
    }
}

fn all_zero(e: &E) -> bool {
    match &e.kind {
        K::Lit(v) => *v == 0,
        K::Make(parts) => parts.iter().all(all_zero),
        _ => false,
    }
}

impl Writer<'_> {
    fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.out.push_str("  ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn ty(&self, ty: &Ty) -> String {
        match ty {
            Ty::One(b) => name(*b).into(),
            Ty::Vec(b, n) => format!("vec{n}<{}>", name(*b)),
            Ty::Struct(i) => format!("S{i}"),
            Ty::Array(of, n) => format!("array<{}, {n}>", self.ty(of)),
            Ty::Void | Ty::Ptr(..) | Ty::Texture => "u32".into(),
        }
    }

    fn block(&mut self, list: &[S]) {
        for s in list {
            self.statement(s);
        }
    }

    fn inner(&mut self, list: &[S]) {
        self.depth += 1;
        self.block(list);
        self.depth -= 1;
    }

    fn statement(&mut self, s: &S) {
        match s {
            S::Var(v, None) => {
                let ty = self.ty(&self.vars[*v as usize]);
                self.line(&format!("v{v} = {ty}();"));
            }
            S::Var(v, Some(e)) => {
                let e = self.value(e);
                self.line(&format!("v{v} = {e};"));
            }
            S::Store(p, e) => {
                let e = self.value(e);
                let p = self.place(p);
                self.line(&format!("{p} = {e};"));
            }
            S::Call { to, function, args } => {
                let list: Vec<String> = args
                    .iter()
                    .map(|a| match a {
                        Arg::Value(e) => self.value(e),
                        Arg::Ref(Root::Var(v)) => format!("&v{v}"),
                        Arg::Ref(Root::Ref(v)) => format!("v{v}"),
                    })
                    .collect();
                let to = to.map(|v| format!("v{v} = ")).unwrap_or_default();
                self.line(&format!("{to}f{function}({});", list.join(", ")));
            }
            S::If(test, yes, no) => {
                let t = self.value(test);
                self.line(&format!("if ({t}) {{"));
                self.inner(yes);
                if !no.is_empty() {
                    self.line("} else {");
                    self.inner(no);
                }
                self.line("}");
            }
            S::Loop {
                body,
                next,
                until,
                counted,
            } => {
                self.line("loop {");
                if *counted {
                    self.depth += 1;
                    self.line("turns += 1u;");
                    self.line(&format!("if (turns > {MOST_TURNS}u) {{ break; }}"));
                    self.depth -= 1;
                }
                self.inner(body);
                if !next.is_empty() || until.is_some() {
                    self.depth += 1;
                    self.line("continuing {");
                    self.inner(next);
                    if let Some(e) = until {
                        self.depth += 1;
                        let e = self.value(e);
                        self.line(&format!("break if {e};"));
                        self.depth -= 1;
                    }
                    self.line("}");
                    self.depth -= 1;
                }
                self.line("}");
            }
            S::Switch(of, choices) => {
                let of = self.value(of);
                self.line(&format!("switch ({of}) {{"));
                for c in choices {
                    let labels = c.labels.iter().map(|l| literal(Base::Int, *l as u32));
                    let mut labels: Vec<String> = labels.collect();
                    if c.default {
                        labels.push("default".into());
                    }
                    self.line(&format!("case {}: {{", labels.join(", ")));
                    self.inner(&c.body);
                    self.line("}");
                }
                self.line("}");
            }
            S::Break => self.line("break;"),
            S::Continue => self.line("continue;"),
            S::Return(None) => self.line("return;"),
            S::Return(Some(e)) => {
                let e = self.value(e);
                self.line(&format!("return {e};"));
            }
        }
    }

    fn place(&mut self, p: &Place) -> String {
        let (mut text, v) = match p.root {
            Root::Var(v) => (format!("v{v}"), v),
            Root::Ref(v) => (format!("(*v{v})"), v),
        };
        let mut ty = self.vars[v as usize].clone();
        for step in &p.path {
            match step {
                Step::Part(i) => {
                    let _ = match ty {
                        Ty::Vec(..) => write!(text, ".{}", LETTERS[*i as usize]),
                        _ => write!(text, ".m{i}"),
                    };
                    ty = part(self.structs, &ty, *i).0;
                }
                Step::Index(i) => {
                    ty = part(self.structs, &ty, 0).0;
                    let i = self.value(i);
                    let _ = write!(text, "[{i}]");
                }
            }
        }
        text
    }

    fn value(&mut self, e: &E) -> String {
        self.nested(e).0
    }

    /// The text of a value and how deep it is.
    fn nested(&mut self, e: &E) -> (String, u32) {
        let mut deep = 0;
        let text = self.text(e, &mut deep);
        if deep < DEEPEST {
            return (text, deep + 1);
        }
        self.next += 1;
        let name = format!("t{}", self.next);
        self.line(&format!("let {name} = {text};"));
        (name, 1)
    }

    fn sub(&mut self, e: &E, deep: &mut u32) -> String {
        let (text, d) = self.nested(e);
        *deep = d.max(*deep);
        text
    }

    /// A value whose words are given by their number.
    fn built(&self, ty: &Ty, word: &dyn Fn(usize) -> String) -> String {
        let count = match ty {
            Ty::One(b) => return from_word(*b, &word(0)),
            Ty::Vec(_, n) => *n as usize,
            Ty::Struct(i) => self.structs[*i].fields.len(),
            Ty::Array(_, n) => *n,
            _ => 0,
        };
        let parts: Vec<String> = (0..count)
            .map(|i| {
                let (ty, before) = part(self.structs, ty, i as u32);
                self.built(&ty, &|k| word(before + k))
            })
            .collect();
        format!("{}({})", self.ty(ty), parts.join(", "))
    }

    fn each(&mut self, ty: &Ty, from: &str, f: impl Fn(&str) -> String) -> String {
        let Ty::Vec(_, n) = ty else {
            return f(from);
        };
        self.next += 1;
        let t = format!("t{}", self.next);
        self.line(&format!("let {t} = {from};"));
        let letters = LETTERS[..*n as usize].iter();
        let parts: Vec<String> = letters.map(|l| f(&format!("{t}.{l}"))).collect();
        format!("{}({})", self.ty(ty), parts.join(", "))
    }

    fn text(&mut self, e: &E, deep: &mut u32) -> String {
        match &e.kind {
            K::Lit(v) => {
                let Ty::One(b) = e.ty else {
                    unreachable!("only single numbers are literal");
                };
                literal(b, *v)
            }
            K::Load(p) => self.place(p),
            K::Data(at) => {
                let at = match at.kind {
                    K::Lit(v) => {
                        return self.built(&e.ty, &|k| format!("word({}i)", v as usize + k));
                    }
                    _ => self.sub(at, deep),
                };
                self.built(&e.ty, &|k| match k {
                    0 => format!("word({at})"),
                    k => format!("word({at} + {k}i)"),
                })
            }
            K::Param(slot) => self.built(&e.ty, &|k| {
                let i = *slot as usize + k;
                format!("info.params[{}].{}", i / 4, LETTERS[i % 4])
            }),
            K::Frame => "info.frame".into(),
            // There is no minus for these in shaders.
            K::Un(UnOp::Neg, a) if matches!(a.ty, Ty::One(Base::Uint) | Ty::Vec(Base::Uint, _)) => {
                format!("(~{} + 1u)", self.sub(a, deep))
            }
            K::Un(op, a) => {
                let sign = match op {
                    UnOp::Neg => "-",
                    UnOp::Flip => "~",
                    _ => "!",
                };
                format!("({sign}{})", self.sub(a, deep))
            }
            K::Bin(op, a, b) => {
                use BinOp::*;
                let mut x = self.sub(a, deep);
                let mut y = self.sub(b, deep);
                if !matches!(op, Add | Sub | Mul | Div | Rem) {
                    for (text, of, other) in [(&mut x, a, b), (&mut y, b, a)] {
                        if let (Ty::One(t), Ty::Vec(_, n)) = (&of.ty, &other.ty) {
                            *text = format!("vec{n}<{}>({text})", name(*t));
                        }
                    }
                }
                let sign = match op {
                    Add => "+",
                    Sub => "-",
                    Mul => "*",
                    Div => "/",
                    Rem => "%",
                    Shl => "<<",
                    Shr => ">>",
                    Lt => "<",
                    Gt => ">",
                    Le => "<=",
                    Ge => ">=",
                    Eq => "==",
                    Ne => "!=",
                    And => "&",
                    Or => "|",
                    Xor => "^",
                    Both => "&&",
                    Either => "||",
                };
                format!("({x} {sign} {y})")
            }
            K::Cast(a) => {
                let text = self.sub(a, deep);
                let (Ty::One(from) | Ty::Vec(from, _), Ty::One(to) | Ty::Vec(to, _)) =
                    (&a.ty, &e.ty)
                else {
                    unreachable!("only numbers are converted");
                };
                match (from, to) {
                    (Base::Float, Base::Int) => self.each(&e.ty, &text, |x| format!("to_int({x})")),
                    (Base::Float, Base::Uint) => {
                        self.each(&e.ty, &text, |x| format!("to_uint({x})"))
                    }
                    (_, Base::Bool) => {
                        self.each(&e.ty, &text, |x| format!("({x} != {})", literal(*from, 0)))
                    }
                    _ => format!("{}({text})", self.ty(&e.ty)),
                }
            }
            K::Select(parts) => {
                let [test, yes, no] = &**parts;
                let (yes, no) = (self.sub(yes, deep), self.sub(no, deep));
                let test = self.sub(test, deep);
                format!("select({no}, {yes}, {test})")
            }
            K::Math(fun, args) => {
                let args: Vec<String> = args.iter().map(|a| self.sub(a, deep)).collect();
                let (name, text) = helper(*fun);
                if matches!(fun, Fun::Atan2 | Fun::Acos | Fun::Asin) && self.used.insert("c_atan2")
                {
                    self.helpers.push_str(ATAN2);
                    self.helpers.push('\n');
                }
                if !text.is_empty() && self.used.insert(name) {
                    self.helpers.push_str(text);
                    self.helpers.push('\n');
                }
                format!("{name}({})", args.join(", "))
            }
            K::Make(_) if all_zero(e) => format!("{}()", self.ty(&e.ty)),
            K::Make(parts) => {
                let parts: Vec<String> = parts.iter().map(|p| self.sub(p, deep)).collect();
                format!("{}({})", self.ty(&e.ty), parts.join(", "))
            }
            K::Part(of, i) => {
                let text = self.sub(of, deep);
                match of.ty {
                    Ty::Vec(..) => format!("{text}.{}", LETTERS[*i as usize]),
                    _ => format!("{text}.m{i}"),
                }
            }
            K::Within(a, len) => format!("clamp({}, 0i, {}i)", self.sub(a, deep), len - 1),
            K::Pixel(c, at) => {
                let (x, y) = (self.sub(&at[0], deep), self.sub(&at[1], deep));
                match c {
                    3 => format!("pixel_key({x}, {y})"),
                    c => format!("pixel({x}, {y}).{}", LETTERS[*c as usize]),
                }
            }
            K::Table(t, c) => {
                let c: Vec<String> = c.iter().map(|c| self.sub(c, deep)).collect();
                format!("table{t}(vec3<f32>({}))", c.join(", "))
            }
        }
    }

    fn table(&mut self, i: usize, t: &Table) {
        let place = |g: &Grid| {
            let v = |v: [f32; 3]| {
                let v = v.map(|v| literal(Base::Float, v.to_bits()));
                format!("vec3<f32>({}, {}, {})", v[0], v[1], v[2])
            };
            let (low, wide) = (g.low, [0, 1, 2].map(|k| g.high[k] - g.low[k]));
            format!(
                "x = (c - {}) / {} * {last}.0;
  x = vec3<f32>(least(most(x.x, 0.0), {last}.0), least(most(x.y, 0.0), {last}.0), \
                 least(most(x.z, 0.0), {last}.0));
  i = min(vec3<u32>(x), vec3<u32>({}u));
  f = x - vec3<f32>(i);",
                v(low),
                v(wide),
                g.size - 2,
                last = g.size - 1,
            )
        };
        let mut text = format!(
            "fn table{i}(color: vec3<f32>) -> vec3<f32> {{
  var c = color;
  var x: vec3<f32>;
  var i: vec3<u32>;
  var f: vec3<f32>;"
        );
        if let Some(g) = &t.shaper {
            let _ = write!(
                text,
                "
  {}
  let a = vec3<u32>({}u, {}u, {}u) + i * 3u;
  let low = vec3<f32>(bitcast<f32>(data[a.x]), bitcast<f32>(data[a.y]), bitcast<f32>(data[a.z]));
  let next = vec3<f32>(bitcast<f32>(data[a.x + 3u]), bitcast<f32>(data[a.y + 3u]), \
                 bitcast<f32>(data[a.z + 3u]));
  c = low + (next - low) * f;",
                place(g),
                g.start,
                g.start + 1,
                g.start + 2,
            );
        }
        if let Some(g) = &t.cube {
            let n = g.size;
            let _ = write!(
                text,
                "
  {}
  let at = {}u + 3u * (i.x + {n}u * (i.y + {n}u * i.z));
  let near = mix(cube(at, f.x), cube(at + {}u, f.x), f.y);
  let far = mix(cube(at + {}u, f.x), cube(at + {}u, f.x), f.y);
  c = mix(near, far, f.z);",
                place(g),
                g.start,
                3 * n,
                3 * n * n,
                3 * n * n + 3 * n,
            );
            if self.used.insert("cube") {
                self.helpers.push_str(
                    "// Two entries next to each other in red, mixed.
fn cube(at: u32, f: f32) -> vec3<f32> {
    let a = vec3<f32>(bitcast<f32>(data[at]), bitcast<f32>(data[at + 1u]), bitcast<f32>(data[at + 2u]));
    let b = vec3<f32>(bitcast<f32>(data[at + 3u]), bitcast<f32>(data[at + 4u]), bitcast<f32>(data[at + 5u]));
    return mix(a, b, f);
}
",
                );
            }
        }
        text.push_str("\n  return c;\n}");
        self.line(&text);
    }
}
