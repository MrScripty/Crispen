//! Runs a script on the processor, one pixel at a time. This is the reference for the
//! graphics card, and also works out what is known before anything runs.

use super::lower::{Arg, Checked, E, K, Place, Root, S, Step, words};
use super::parse::{Base, BinOp, Struct, Ty, UnOp};

/// Functions of single numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fun {
    Abs,
    WholeAbs,
    Log,
    Log2,
    Log10,
    Exp,
    Exp2,
    Exp10,
    Sqrt,
    Cbrt,
    Rsqrt,
    Ceil,
    Floor,
    Trunc,
    Round,
    Cos,
    Sin,
    CosPi,
    SinPi,
    Tan,
    Acos,
    Asin,
    Atan,
    Acosh,
    Asinh,
    Atanh,
    Cosh,
    Sinh,
    Tanh,
    IsInf,
    IsNan,
    SignBit,
    WholeMin,
    WholeMax,
    UintMin,
    UintMax,
    Min,
    Max,
    Pow,
    CopySign,
    Mod,
    Atan2,
    Ldexp,
    Rand,
    Exponent,
    Mantissa,
}

pub fn math(fun: Fun, args: &[u32]) -> u32 {
    use Fun::*;
    let a = args[0];
    let b = args.get(1).copied().unwrap_or(0);
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    let turns = |x: f32| (x % 2.0) * std::f32::consts::PI;
    let done = match fun {
        WholeAbs => return (a as i32).wrapping_abs() as u32,
        IsInf => return x.is_infinite() as u32,
        IsNan => return x.is_nan() as u32,
        SignBit => return x.is_sign_negative() as u32,
        WholeMin => return (a as i32).min(b as i32) as u32,
        WholeMax => return (a as i32).max(b as i32) as u32,
        UintMin => return a.min(b),
        UintMax => return a.max(b),
        Exponent => return split(x).1 as u32,
        Mantissa => split(x).0,
        Rand => (scramble(a) >> 8) as f32 / (1u32 << 24) as f32,
        Abs => x.abs(),
        Log => x.ln(),
        Log2 => x.log2(),
        Log10 => x.log10(),
        Exp => x.exp(),
        Exp2 => x.exp2(),
        Exp10 => 10f32.powf(x),
        Sqrt => x.sqrt(),
        Cbrt => x.cbrt(),
        Rsqrt => 1.0 / x.sqrt(),
        Ceil => x.ceil(),
        Floor => x.floor(),
        Trunc => x.trunc(),
        Round => x.round(),
        Cos => x.cos(),
        Sin => x.sin(),
        CosPi => turns(x).cos(),
        SinPi => turns(x).sin(),
        Tan => x.tan(),
        Acos => x.acos(),
        Asin => x.asin(),
        Atan => x.atan(),
        Acosh => x.acosh(),
        Asinh => x.asinh(),
        Atanh => x.atanh(),
        Cosh => x.cosh(),
        Sinh => x.sinh(),
        Tanh => x.tanh(),
        Min => x.min(y),
        Max => x.max(y),
        // Graphics cards have no result for negative ones.
        Pow if x < 0.0 => f32::NAN,
        Pow => x.powf(y),
        CopySign => x.copysign(y),
        Mod => x % y,
        Atan2 => x.atan2(y),
        Ldexp => {
            let n = (b as i32).clamp(-300, 300);
            // In two parts, as one of them may not fit.
            x * 2f32.powi(n / 2) * 2f32.powi(n - n / 2)
        }
    };
    done.to_bits()
}

/// A number between a half and one, and the power of two that it is multiplied with.
fn split(x: f32) -> (f32, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    // Numbers too small for a full exponent are made larger first.
    let small = x.abs() < f32::MIN_POSITIVE;
    let bits = if small { x * 16_777_216.0 } else { x }.to_bits();
    let exponent = (bits >> 23 & 255) as i32 - 126 - if small { 24 } else { 0 };
    (f32::from_bits(bits & 0x807f_ffff | 126 << 23), exponent)
}

/// Numbers next to each other give very different ones.
fn scramble(seed: u32) -> u32 {
    let mut h = seed.wrapping_mul(0x9e37_79b1).wrapping_add(0x85eb_ca77);
    h = (h ^ h >> 16).wrapping_mul(0x7feb_352d);
    h = (h ^ h >> 15).wrapping_mul(0x846c_a68b);
    h ^ h >> 16
}

pub fn cast(from: Base, to: Base, v: u32) -> u32 {
    use Base::*;
    match (from, to) {
        (Float, Bool) => (f32::from_bits(v) != 0.0) as u32,
        (_, Bool) => (v != 0) as u32,
        (Float, Int) => f32::from_bits(v) as i32 as u32,
        (Float, Uint) => f32::from_bits(v) as u32,
        (Int, Float) => (v as i32 as f32).to_bits(),
        (Bool | Uint, Float) => (v as f32).to_bits(),
        _ => v,
    }
}

pub fn unary(op: UnOp, base: Base, v: u32) -> u32 {
    match (op, base) {
        (UnOp::Neg, Base::Float) => v ^ 1 << 31,
        (UnOp::Neg, _) => v.wrapping_neg(),
        (UnOp::Flip, _) => !v,
        (UnOp::Not, _) => (v == 0) as u32,
        (UnOp::Deref | UnOp::Addr, _) => v,
    }
}

pub fn binary(op: BinOp, base: Base, a: u32, b: u32) -> u32 {
    use BinOp::*;
    match op {
        And => return a & b,
        Or => return a | b,
        Xor => return a ^ b,
        Shl => return a << (b & 31),
        Both => return a & b,
        Either => return a | b,
        _ => {}
    }
    match base {
        Base::Float => {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            let done = match op {
                Add => x + y,
                Sub => x - y,
                Mul => x * y,
                Div => x / y,
                Lt => return (x < y) as u32,
                Gt => return (x > y) as u32,
                Le => return (x <= y) as u32,
                Ge => return (x >= y) as u32,
                Eq => return (x == y) as u32,
                _ => return (x != y) as u32,
            };
            done.to_bits()
        }
        // Dividing by zero is not defined in C; shaders do this.
        Base::Int => {
            let (x, y) = (a as i32, b as i32);
            let done = match op {
                Add => x.wrapping_add(y),
                Sub => x.wrapping_sub(y),
                Mul => x.wrapping_mul(y),
                Div if y == 0 => x,
                Div => x.wrapping_div(y),
                Rem if y == 0 => 0,
                Rem => x.wrapping_rem(y),
                Shr => x >> (b & 31),
                Lt => (x < y) as i32,
                Gt => (x > y) as i32,
                Le => (x <= y) as i32,
                Ge => (x >= y) as i32,
                Eq => (x == y) as i32,
                _ => (x != y) as i32,
            };
            done as u32
        }
        Base::Uint | Base::Bool => match op {
            Add => a.wrapping_add(b),
            Sub => a.wrapping_sub(b),
            Mul => a.wrapping_mul(b),
            Div => a.checked_div(b).unwrap_or(a),
            Rem => a.checked_rem(b).unwrap_or(0),
            Shr => a >> (b & 31),
            Lt => (a < b) as u32,
            Gt => (a > b) as u32,
            Le => (a <= b) as u32,
            Ge => (a >= b) as u32,
            Eq => (a == b) as u32,
            _ => (a != b) as u32,
        },
    }
}

/// Where a table lies among the constants, for one or both of its parts.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub shaper: Option<Grid>,
    pub cube: Option<Grid>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub start: usize,
    pub size: usize,
    pub low: [f32; 3],
    pub high: [f32; 3],
}

impl Table {
    pub fn sample(&self, data: &[u32], mut c: [f32; 3]) -> [f32; 3] {
        let at = |g: &Grid, i: usize, ch: usize| f32::from_bits(data[g.start + i * 3 + ch]);
        // Which entry is below, and how far it is to the next one.
        let place = |g: &Grid, c: [f32; 3]| {
            let last = (g.size - 1) as f32;
            [0, 1, 2].map(|k| {
                let x = (c[k] - g.low[k]) / (g.high[k] - g.low[k]) * last;
                let x = x.max(0.0).min(last);
                let i = (x as usize).min(g.size - 2);
                (i, x - i as f32)
            })
        };
        if let Some(g) = &self.shaper {
            let p = place(g, c);
            c = [0, 1, 2].map(|k| {
                let (i, f) = p[k];
                let (a, b) = (at(g, i, k), at(g, i + 1, k));
                a + (b - a) * f
            });
        }
        if let Some(g) = &self.cube {
            let [(x, fx), (y, fy), (z, fz)] = place(g, c);
            let base = x + g.size * (y + g.size * z);
            c = [0, 1, 2].map(|k| {
                let v = |dy: usize, dz: usize| {
                    let i = base + g.size * (dy + g.size * dz);
                    let (a, b) = (at(g, i, k), at(g, i + 1, k));
                    a + (b - a) * fx
                };
                let low = v(0, 0) + (v(1, 0) - v(0, 0)) * fy;
                let high = v(0, 1) + (v(1, 1) - v(0, 1)) * fy;
                low + (high - low) * fz
            });
        }
        c
    }
}

/// Registers are counted from where those of the running function start.
type Reg = u32;

#[derive(Debug, Clone, Copy)]
enum Op {
    Set(Reg, u32),
    Zero(Reg, u32),
    Copy(Reg, Reg, u32),
    /// Where a register really is.
    Address(Reg, Reg),
    /// Adds an index times a size.
    Move(Reg, Reg, u32),
    /// To, address, further, count.
    Fetch(Reg, Reg, u32, u32),
    /// Address, further, from, count.
    Put(Reg, u32, Reg, u32),
    Data(Reg, Reg, u32),
    Param(Reg, u32, u32),
    Frame(Reg),
    Un(UnOp, Base, Reg, Reg, u32),
    Bin(BinOp, Base, Reg, Reg, Reg),
    Cast(Base, Base, Reg, Reg, u32),
    Math(Fun, Reg, Reg, Reg),
    Within(Reg, Reg, u32),
    Pixel(u8, Reg, Reg, Reg),
    Table(u32, Reg, Reg),
    Jump(u32),
    Unless(Reg, u32),
    /// Jumps if the register has this value.
    Same(Reg, u32, u32),
    Call(u32, Reg),
    Return,
    /// One more turn of a loop.
    Count,
}

#[derive(Debug, Clone, Copy)]
struct Function {
    start: u32,
    /// Registers, with those of all functions that it calls.
    all: u32,
}

#[derive(Debug)]
pub struct Machine {
    code: Vec<Op>,
    functions: Vec<Function>,
    entry: usize,
    pub data: Vec<u32>,
    pub tables: Vec<Table>,
    pub takes: usize,
    pub gives: usize,
    pub textures: bool,
}

/// What a script sees besides its own color.
pub struct Around<'a> {
    pub size: [u32; 2],
    pub frame: i32,
    pub params: &'a [u32],
    /// A channel of the picture; the place is inside of it.
    pub pixel: &'a (dyn Fn(u8, u32, u32) -> f32 + Sync),
    /// Turns of loops that a pixel may take.
    pub turns: u64,
}

/// Memory for one pixel after another.
pub struct Memory {
    regs: Vec<u32>,
    calls: Vec<(u32, u32)>,
}

/// The pixel took more turns than allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Endless;

impl Machine {
    pub fn new(checked: &Checked, data: Vec<u32>, tables: Vec<Table>) -> Self {
        let mut code = Vec::new();
        let mut functions: Vec<Function> = Vec::new();
        for f in &checked.functions {
            let mut places = Vec::new();
            let mut top = 0;
            for (i, ty) in f.vars.iter().enumerate() {
                places.push(top);
                let by_ref = f.params.get(i) == Some(&true);
                top += if by_ref {
                    1
                } else {
                    words(&checked.structs, ty)
                } as u32;
            }
            let mut b = Builder {
                structs: &checked.structs,
                functions: &functions,
                code: &mut code,
                types: &f.vars,
                places,
                top,
                most: top,
                calls: 0,
                fixes: Vec::new(),
                breaks: Vec::new(),
                continues: Vec::new(),
            };
            let start = b.code.len() as u32;
            b.block(&f.body);
            b.code.push(Op::Return);
            // Calls use what lies behind everything else.
            let (own, calls, fixes) = (b.most, b.calls, b.fixes);
            for i in fixes {
                match &mut code[i] {
                    Op::Call(_, base) => *base = own,
                    Op::Copy(a, b, _) | Op::Address(a, b) => {
                        for r in [a, b] {
                            if *r >= CALLED {
                                *r = *r - CALLED + own;
                            }
                        }
                    }
                    _ => unreachable!("only these reach into other functions"),
                }
            }
            let all = own + calls;
            functions.push(Function { start, all });
        }
        Self {
            code,
            functions,
            entry: checked.entry,
            data,
            tables,
            takes: checked.takes,
            gives: checked.gives,
            textures: checked.textures,
        }
    }

    pub fn memory(&self) -> Memory {
        Memory {
            regs: vec![0; self.functions[self.entry].all as usize + 8],
            calls: Vec::new(),
        }
    }

    pub fn run(
        &self,
        memory: &mut Memory,
        around: &Around,
        at: [u32; 2],
        color: [f32; 4],
    ) -> Result<[f32; 4], Endless> {
        let regs = &mut memory.regs[..];
        let [w, h] = around.size;
        for (r, v) in regs.iter_mut().zip([w, h, at[0], at[1]]) {
            *r = v;
        }
        if !self.textures {
            for (r, v) in regs[4..].iter_mut().zip(&color[..self.takes]) {
                *r = v.to_bits();
            }
        }
        let calls = &mut memory.calls;
        calls.clear();
        let mut pc = self.functions[self.entry].start as usize;
        let mut b = 0usize;
        let mut turns = 0;
        loop {
            let op = self.code[pc];
            pc += 1;
            let reg = |r: Reg| b + r as usize;
            match op {
                Op::Set(d, v) => regs[reg(d)] = v,
                Op::Zero(d, n) => regs[reg(d)..][..n as usize].fill(0),
                Op::Copy(d, s, 1) => regs[reg(d)] = regs[reg(s)],
                Op::Copy(d, s, n) => regs.copy_within(reg(s)..reg(s) + n as usize, reg(d)),
                Op::Address(d, r) => regs[reg(d)] = reg(r) as u32,
                Op::Move(d, i, size) => {
                    let by = regs[reg(i)].wrapping_mul(size);
                    regs[reg(d)] = regs[reg(d)].wrapping_add(by);
                }
                Op::Fetch(d, a, more, n) => {
                    let from = (regs[reg(a)] + more) as usize;
                    regs.copy_within(from..from + n as usize, reg(d));
                }
                Op::Put(a, more, s, n) => {
                    let to = (regs[reg(a)] + more) as usize;
                    regs.copy_within(reg(s)..reg(s) + n as usize, to);
                }
                Op::Data(d, at, n) => {
                    let at = regs[reg(at)];
                    for k in 0..n {
                        let from = at.wrapping_add(k) as usize;
                        regs[reg(d + k)] = self.data.get(from).copied().unwrap_or(0);
                    }
                }
                Op::Param(d, slot, n) => {
                    for k in 0..n {
                        let from = around.params.get((slot + k) as usize);
                        regs[reg(d + k)] = from.copied().unwrap_or(0);
                    }
                }
                Op::Frame(d) => regs[reg(d)] = around.frame as u32,
                Op::Un(op, base, d, a, n) => {
                    for k in 0..n {
                        regs[reg(d + k)] = unary(op, base, regs[reg(a + k)]);
                    }
                }
                Op::Bin(op, base, d, x, y) => {
                    regs[reg(d)] = binary(op, base, regs[reg(x)], regs[reg(y)]);
                }
                Op::Cast(from, to, d, a, n) => {
                    for k in 0..n {
                        regs[reg(d + k)] = cast(from, to, regs[reg(a + k)]);
                    }
                }
                Op::Math(fun, d, x, y) => {
                    regs[reg(d)] = math(fun, &[regs[reg(x)], regs[reg(y)]]);
                }
                Op::Within(d, a, len) => {
                    let i = regs[reg(a)] as i32;
                    regs[reg(d)] = i.clamp(0, len as i32 - 1) as u32;
                }
                Op::Pixel(c, d, x, y) => {
                    let inside = |r, size: u32| (regs[reg(r)] as i32).clamp(0, size as i32 - 1);
                    let (x, y) = (inside(x, w), inside(y, h));
                    regs[reg(d)] = (around.pixel)(c, x as u32, y as u32).to_bits();
                }
                Op::Table(t, d, s) => {
                    let c = [0, 1, 2].map(|k| f32::from_bits(regs[reg(s + k)]));
                    let c = self.tables[t as usize].sample(&self.data, c);
                    for k in 0..3 {
                        regs[reg(d + k)] = c[k as usize].to_bits();
                    }
                }
                Op::Jump(to) => pc = to as usize,
                Op::Unless(r, to) if regs[reg(r)] == 0 => pc = to as usize,
                Op::Same(r, v, to) if regs[reg(r)] == v => pc = to as usize,
                Op::Unless(..) | Op::Same(..) => {}
                Op::Call(f, base) => {
                    calls.push((pc as u32, b as u32));
                    b = reg(base);
                    pc = self.functions[f as usize].start as usize;
                }
                Op::Return => match calls.pop() {
                    Some((to, base)) => (pc, b) = (to as usize, base as usize),
                    None => break,
                },
                Op::Count => {
                    turns += 1;
                    if turns > around.turns {
                        return Err(Endless);
                    }
                }
            }
        }
        let mut out = [0.0, 0.0, 0.0, 1.0];
        for (o, r) in out.iter_mut().zip(&regs[..self.gives]) {
            *o = f32::from_bits(*r);
        }
        Ok(out)
    }
}

/// Registers from here on belong to the function that is called.
const CALLED: u32 = 1 << 30;

struct Builder<'a> {
    structs: &'a [Struct],
    functions: &'a [Function],
    code: &'a mut Vec<Op>,
    types: &'a [Ty],
    places: Vec<Reg>,
    top: Reg,
    most: Reg,
    /// The most registers that a called function needs.
    calls: Reg,
    /// Operations that reach into a called function.
    fixes: Vec<usize>,
    breaks: Vec<Vec<usize>>,
    continues: Vec<Vec<usize>>,
}

enum Where {
    Here(Reg),
    /// A register with an address, and how much further.
    Far(Reg, u32),
}

impl Builder<'_> {
    fn words(&self, ty: &Ty) -> u32 {
        words(self.structs, ty) as u32
    }

    fn spare(&mut self, n: u32) -> Reg {
        let r = self.top;
        self.top += n;
        self.most = self.most.max(self.top);
        r
    }

    fn here(&self) -> u32 {
        self.code.len() as u32
    }

    fn land(&mut self, jumps: Vec<usize>) {
        let here = self.here();
        for i in jumps {
            match &mut self.code[i] {
                Op::Jump(to) | Op::Unless(_, to) | Op::Same(_, _, to) => {
                    *to = here;
                }
                _ => unreachable!("only jumps land"),
            }
        }
    }

    fn jump(&mut self, op: Op) -> usize {
        self.code.push(op);
        self.code.len() - 1
    }

    fn block(&mut self, list: &[S]) {
        for s in list {
            let top = self.top;
            self.statement(s);
            self.top = top;
        }
    }

    fn statement(&mut self, s: &S) {
        match s {
            S::Var(v, None) => {
                let at = self.places[*v as usize];
                self.code.push(Op::Zero(at, self.size_of(*v)));
            }
            S::Var(v, Some(e)) => {
                let at = self.places[*v as usize];
                self.into(e, at);
            }
            S::Store(p, e) => {
                let n = self.words(&p.ty);
                match self.place(p) {
                    // Lists may use what is there now, so they are not made in place.
                    Where::Here(r) => {
                        let v = self.value(e);
                        self.code.push(Op::Copy(r, v, n));
                    }
                    Where::Far(a, more) => {
                        let v = self.value(e);
                        self.code.push(Op::Put(a, more, v, n));
                    }
                }
            }
            S::Call { to, function, args } => {
                let mut next = CALLED;
                for a in args {
                    match a {
                        Arg::Value(e) => {
                            let v = self.value(e);
                            let n = self.words(&e.ty);
                            self.fixes.push(self.code.len());
                            self.code.push(Op::Copy(next, v, n));
                            next += n;
                        }
                        Arg::Ref(root) => {
                            self.fixes.push(self.code.len());
                            self.code.push(match root {
                                Root::Var(v) => Op::Address(next, self.places[*v as usize]),
                                Root::Ref(v) => Op::Copy(next, self.places[*v as usize], 1),
                            });
                            next += 1;
                        }
                    }
                }
                self.calls = self.calls.max(self.functions[*function].all);
                self.fixes.push(self.code.len());
                self.code.push(Op::Call(*function as u32, 0));
                if let Some(v) = to {
                    self.fixes.push(self.code.len());
                    let at = self.places[*v as usize];
                    self.code.push(Op::Copy(at, CALLED, self.size_of(*v)));
                }
            }
            S::If(test, yes, no) => {
                let t = self.value(test);
                let skip = self.jump(Op::Unless(t, 0));
                self.block(yes);
                if no.is_empty() {
                    self.land(vec![skip]);
                } else {
                    let end = self.jump(Op::Jump(0));
                    self.land(vec![skip]);
                    self.block(no);
                    self.land(vec![end]);
                }
            }
            S::Loop {
                body,
                next,
                until,
                counted,
            } => {
                let start = self.here();
                if *counted {
                    self.code.push(Op::Count);
                }
                self.breaks.push(Vec::new());
                self.continues.push(Vec::new());
                self.block(body);
                let continues = self.continues.pop().expect("pushed above");
                self.land(continues);
                self.block(next);
                match until {
                    Some(e) => {
                        let t = self.value(e);
                        self.code.push(Op::Unless(t, start));
                    }
                    None => self.code.push(Op::Jump(start)),
                }
                let breaks = self.breaks.pop().expect("pushed above");
                self.land(breaks);
            }
            S::Switch(of, choices) => {
                let v = self.value(of);
                let mut jumps = Vec::new();
                for c in choices {
                    let labels = c.labels.iter();
                    let to: Vec<Op> = labels.map(|l| Op::Same(v, *l as u32, 0)).collect();
                    jumps.push(to.into_iter().map(|op| self.jump(op)).collect::<Vec<_>>());
                }
                let default = self.jump(Op::Jump(0));
                self.breaks.push(Vec::new());
                for (c, mut to) in choices.iter().zip(jumps) {
                    if c.default {
                        to.push(default);
                    }
                    self.land(to);
                    self.block(&c.body);
                    let end = self.jump(Op::Jump(0));
                    self.breaks.last_mut().expect("pushed above").push(end);
                }
                let breaks = self.breaks.pop().expect("pushed above");
                self.land(breaks);
            }
            S::Break => {
                let i = self.jump(Op::Jump(0));
                self.breaks.last_mut().expect("checked before").push(i);
            }
            S::Continue => {
                let i = self.jump(Op::Jump(0));
                self.continues.last_mut().expect("checked before").push(i);
            }
            S::Return(value) => {
                if let Some(e) = value {
                    let v = self.value(e);
                    self.code.push(Op::Copy(0, v, self.words(&e.ty)));
                }
                self.code.push(Op::Return);
            }
        }
    }

    fn size_of(&self, v: u32) -> u32 {
        self.words(&self.types[v as usize])
    }

    fn place(&mut self, p: &Place) -> Where {
        let (Root::Var(v) | Root::Ref(v)) = p.root;
        let mut at = self.places[v as usize];
        let mut far = matches!(p.root, Root::Ref(_)).then_some(at);
        if far.is_some() {
            at = 0;
        }
        let mut ty = self.types[v as usize].clone();
        for step in &p.path {
            match step {
                Step::Part(i) => {
                    let (inner, before) = super::lower::part(self.structs, &ty, *i);
                    at += before as u32;
                    ty = inner;
                }
                Step::Index(i) => {
                    ty = super::lower::part(self.structs, &ty, 0).0;
                    let size = self.words(&ty);
                    if let K::Lit(i) = i.kind {
                        at += i * size;
                        continue;
                    }
                    let i = self.value(i);
                    let to = self.spare(1);
                    self.code.push(match far {
                        Some(a) => Op::Copy(to, a, 1),
                        None => {
                            let whole = std::mem::take(&mut at);
                            Op::Address(to, whole)
                        }
                    });
                    self.code.push(Op::Move(to, i, size));
                    far = Some(to);
                }
            }
        }
        match far {
            Some(a) => Where::Far(a, at),
            None => Where::Here(at),
        }
    }

    /// The first of the registers that hold this value now.
    fn value(&mut self, e: &E) -> Reg {
        match &e.kind {
            K::Load(p) => match self.place(p) {
                Where::Here(r) => r,
                Where::Far(a, more) => {
                    let n = self.words(&e.ty);
                    let r = self.spare(n);
                    self.code.push(Op::Fetch(r, a, more, n));
                    r
                }
            },
            K::Part(of, i) => {
                let before = super::lower::part(self.structs, &of.ty, *i).1;
                self.value(of) + before as u32
            }
            _ => {
                let r = self.spare(self.words(&e.ty));
                self.into(e, r);
                r
            }
        }
    }

    /// Work a value out into registers that it does not use itself.
    fn into(&mut self, e: &E, to: Reg) {
        let top = self.top;
        let n = self.words(&e.ty);
        let op = match &e.kind {
            K::Lit(v) => Op::Set(to, *v),
            K::Load(_) | K::Part(..) => Op::Copy(to, self.value(e), n),
            K::Data(at) => Op::Data(to, self.value(at), n),
            K::Param(slot) => Op::Param(to, *slot, n),
            K::Frame => Op::Frame(to),
            K::Un(op, a) => Op::Un(*op, base(&a.ty), to, self.value(a), n),
            K::Bin(op, a, b) => {
                let (x, y) = (self.value(a), self.value(b));
                let one = |e: &E| matches!(e.ty, Ty::One(_));
                let (one_a, one_b, of) = (one(a), one(b), base(&a.ty));
                for k in 0..n {
                    let x = if one_a { x } else { x + k };
                    let y = if one_b { y } else { y + k };
                    self.code.push(Op::Bin(*op, of, to + k, x, y));
                }
                self.top = top;
                return;
            }
            K::Cast(a) => Op::Cast(base(&a.ty), base(&e.ty), to, self.value(a), n),
            K::Select(parts) => {
                let [test, yes, no] = &**parts;
                let t = self.value(test);
                let skip = self.jump(Op::Unless(t, 0));
                self.into(yes, to);
                let end = self.jump(Op::Jump(0));
                self.land(vec![skip]);
                self.into(no, to);
                self.land(vec![end]);
                self.top = top;
                return;
            }
            K::Math(fun, args) => {
                let x = self.value(&args[0]);
                let y = args.get(1).map_or(x, |a| self.value(a));
                Op::Math(*fun, to, x, y)
            }
            K::Make(parts) => {
                let mut at = to;
                for p in parts {
                    self.into(p, at);
                    at += self.words(&p.ty);
                }
                return;
            }
            K::Within(a, len) => Op::Within(to, self.value(a), *len),
            K::Pixel(c, at) => {
                let (x, y) = (self.value(&at[0]), self.value(&at[1]));
                Op::Pixel(*c, to, x, y)
            }
            K::Table(t, c) => {
                let from = self.spare(3);
                for (k, c) in c.iter().enumerate() {
                    self.into(c, from + k as u32);
                }
                Op::Table(*t, to, from)
            }
        };
        self.code.push(op);
        self.top = top;
    }
}

fn base(ty: &Ty) -> Base {
    match ty {
        Ty::One(b) | Ty::Vec(b, _) => *b,
        _ => Base::Uint,
    }
}
