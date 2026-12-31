//! From the syntax tree to a small language without side effects inside of values, which
//! both the graphics card and the processor can run.
//!
//! Every function is made anew for each way in which its pointers and textures are used,
//! because shaders can neither point into constant tables nor choose textures.

use std::collections::{HashMap, HashSet, VecDeque};

use super::ScriptError;
use super::machine::{self, Fun};
use super::parse::*;
use super::source::{At, Name};

/// Turns of loops for one pixel that end by themselves. Others are counted while running.
pub const MOST_TURNS: u64 = 1 << 18;
/// Statements for one pixel, as far as they can be counted beforehand.
const MOST_WORK: u64 = 1 << 26;
/// Statements of the whole program, with functions counted for each way they are used.
const MOST_STATEMENTS: usize = 1 << 17;
const MOST_TABLE_WORDS: usize = 1 << 22;
const DEEPEST_CALL: usize = 64;

pub type Var = u32;

/// A value. Working it out changes nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct E {
    pub ty: Ty,
    pub kind: K,
}

#[derive(Debug, Clone, PartialEq)]
pub enum K {
    /// The bits of a single number.
    Lit(u32),
    Load(Place),
    /// What lies at this word of the script's constants.
    Data(Box<E>),
    /// A setting, by the first of its words.
    Param(u32),
    Frame,
    Un(UnOp, Box<E>),
    /// One of the two may be a single number for all parts of the other.
    Bin(BinOp, Box<E>, Box<E>),
    Cast(Box<E>),
    /// Test, then, else.
    Select(Box<[E; 3]>),
    Math(Fun, Vec<E>),
    Make(Vec<E>),
    Part(Box<E>, u32),
    /// Position in an array of this length, kept inside of it.
    Within(Box<E>, u32),
    /// A channel of the picture at a place.
    Pixel(u8, Box<[E; 2]>),
    Table(u32, Box<[E; 3]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Root {
    Var(Var),
    /// What a parameter points to.
    Ref(Var),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// A field of a struct or a part of a vector.
    Part(u32),
    Index(E),
}

/// Something that can be changed.
#[derive(Debug, Clone, PartialEq)]
pub struct Place {
    pub root: Root,
    pub path: Vec<Step>,
    pub ty: Ty,
}

#[derive(Debug, Clone)]
pub enum Arg {
    Value(E),
    Ref(Root),
}

#[derive(Debug, Clone)]
pub struct Choice {
    pub labels: Vec<i32>,
    pub default: bool,
    pub body: Vec<S>,
}

#[derive(Debug, Clone)]
pub enum S {
    /// Starts at zero if nothing else is given.
    Var(Var, Option<E>),
    Store(Place, E),
    Call {
        to: Option<Var>,
        function: usize,
        args: Vec<Arg>,
    },
    If(E, Vec<S>, Vec<S>),
    Loop {
        body: Vec<S>,
        /// Runs after the body and after `continue`.
        next: Vec<S>,
        /// Looked at after `next`.
        until: Option<E>,
        /// Whether its turns have to be counted.
        counted: bool,
    },
    Switch(E, Vec<Choice>),
    Break,
    Continue,
    Return(Option<E>),
}

#[derive(Debug, Clone)]
pub struct Made {
    /// The first variables, and whether each is handed over by reference.
    pub params: Vec<bool>,
    pub vars: Vec<Ty>,
    pub result: Ty,
    pub body: Vec<S>,
    work: u64,
}

/// A checked script.
pub struct Checked {
    pub structs: Vec<Struct>,
    pub functions: Vec<Made>,
    pub entry: usize,
    pub data: Vec<u32>,
    /// Channels that the entry takes and gives.
    pub takes: usize,
    pub gives: usize,
    /// It takes the picture itself instead of the pixel.
    pub textures: bool,
    /// Every pixel depends only on its own color.
    pub color_only: bool,
}

/// How a parameter of a function is used in one of its versions.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Bind {
    Value,
    Pixel(u8),
    /// A pointer to constants.
    Data,
    /// A pointer to a variable, or into an array of this length.
    Var(Option<usize>),
}

#[derive(Debug, Clone)]
struct Ptr {
    to: Ty,
    fixed: bool,
    of: Of,
    /// In elements.
    offset: Option<E>,
}

#[derive(Debug, Clone)]
enum Of {
    Data(E),
    Place(Place, Option<usize>),
}

#[derive(Debug, Clone)]
enum Val {
    Is(E),
    Place(Place),
    Data(Ty, E),
    Ptr(Ptr),
    Pixel(u8),
}

/// The function being made.
#[derive(Default)]
struct Body {
    vars: Vec<Ty>,
    names: Vec<HashMap<Name, (Val, bool)>>,
    out: Vec<S>,
    result: Option<Ty>,
    loops: usize,
    breaks: usize,
    /// How often the current statement runs, as far as that is known.
    turns: u64,
    work: u64,
    /// The first variables tell where the pixel is.
    entry: bool,
}

type Outcome<T> = Result<T, (At, String)>;

fn fail<T>(at: At, message: impl Into<String>) -> Outcome<T> {
    Err((at, message.into()))
}

struct Lower<'a> {
    program: &'a Program,
    /// Settings by name with their type and first word.
    params: &'a HashMap<Name, (Ty, u32)>,
    tables: &'a HashMap<Name, u32>,
    data: Vec<u32>,
    globals: HashMap<Name, Vec<u32>>,
    /// Where arrays among them lie in `data`.
    stored: HashMap<Name, usize>,
    made: Vec<Made>,
    known: HashMap<(Name, Vec<Bind>), usize>,
    busy: Vec<Name>,
    body: Body,
    statements: usize,
    color_only: bool,
}

pub fn lower(
    program: &Program,
    params: &HashMap<Name, (Ty, u32)>,
    tables: &HashMap<Name, u32>,
    names: &[String],
) -> Result<Checked, ScriptError> {
    let mut l = Lower {
        program,
        params,
        tables,
        data: Vec::new(),
        globals: HashMap::new(),
        stored: HashMap::new(),
        made: Vec::new(),
        known: HashMap::new(),
        busy: Vec::new(),
        body: Body::default(),
        statements: 0,
        color_only: true,
    };
    let done = l.entry();
    let (entry, takes, gives, textures) =
        done.map_err(|(at, message)| ScriptError::new(names, at, message))?;
    Ok(Checked {
        structs: program.structs.clone(),
        functions: l.made,
        entry,
        data: l.data,
        takes,
        gives,
        textures,
        color_only: l.color_only && !textures,
    })
}

/// How many words a value takes.
pub fn words(structs: &[Struct], ty: &Ty) -> usize {
    match ty {
        Ty::Void | Ty::Texture | Ty::Ptr(..) => 0,
        Ty::One(_) => 1,
        Ty::Vec(_, n) => *n as usize,
        Ty::Struct(i) => {
            let fields = structs[*i].fields.iter();
            fields.map(|f| words(structs, &f.1)).sum()
        }
        Ty::Array(of, n) => words(structs, of).saturating_mul(*n),
    }
}

/// The type of a part, and the words in front of it.
pub fn part(structs: &[Struct], ty: &Ty, i: u32) -> (Ty, usize) {
    match ty {
        Ty::Vec(b, _) => (Ty::One(*b), i as usize),
        Ty::Struct(s) => {
            let fields = &structs[*s].fields;
            let before = fields[..i as usize].iter();
            let before = before.map(|f| words(structs, &f.1)).sum();
            (fields[i as usize].1.clone(), before)
        }
        Ty::Array(of, _) => (Ty::clone(of), words(structs, of) * i as usize),
        t => (t.clone(), 0),
    }
}

fn lit(base: Base, bits: u32) -> E {
    E {
        ty: Ty::One(base),
        kind: K::Lit(bits),
    }
}

fn int(v: i32) -> E {
    lit(Base::Int, v as u32)
}

fn float(v: f32) -> E {
    lit(Base::Float, v.to_bits())
}

fn base(ty: &Ty) -> Option<Base> {
    match ty {
        Ty::One(b) | Ty::Vec(b, _) => Some(*b),
        _ => None,
    }
}

fn with_base(ty: &Ty, b: Base) -> Ty {
    match ty {
        Ty::Vec(_, n) => Ty::Vec(b, *n),
        _ => Ty::One(b),
    }
}

fn bits(e: &E) -> Option<u32> {
    match e.kind {
        K::Lit(v) => Some(v),
        _ => None,
    }
}

/// All parts of a number or vector that is known now.
fn known(e: &E) -> Option<Vec<u32>> {
    match (&e.kind, &e.ty) {
        (K::Lit(v), _) => Some(vec![*v]),
        (K::Make(parts), Ty::Vec(..)) => parts.iter().map(bits).collect(),
        _ => None,
    }
}

fn math(fun: Fun, args: Vec<E>, ty: Ty) -> E {
    let known: Option<Vec<u32>> = args.iter().map(bits).collect();
    if let (Some(known), Ty::One(b)) = (known, &ty) {
        return lit(*b, machine::math(fun, &known));
    }
    E {
        ty,
        kind: K::Math(fun, args),
    }
}

/// Whether the value of a name may change here.
fn changes(e: &Expr, name: &Name) -> bool {
    use ExprKind::*;
    let is = |e: &Expr| matches!(&e.kind, Name(n) if n == name);
    let c = |e: &Expr| changes(e, name);
    match &e.kind {
        Int(_) | Uint(_) | Float(_) | Name(_) => false,
        Unary(UnOp::Addr, a) => is(a) || c(a),
        Unary(_, a) | Member(a, _) | Cast(_, a) => c(a),
        Step(_, _, a) => is(a) || c(a),
        Assign(_, a, b) => is(a) || c(a) || c(b),
        Binary(_, a, b) | Index(a, b) | Comma(a, b) => c(a) || c(b),
        Cond(x, a, b) => c(x) || c(a) || c(b),
        Call(_, l) | List(l) | Make(_, l) => l.iter().any(c),
    }
}

fn changed_in(s: &Stmt, name: &Name) -> bool {
    let c = |e: &Expr| changes(e, name);
    let all = |l: &[Stmt]| l.iter().any(|s| changed_in(s, name));
    match s {
        // A new variable of the same name is not worth telling apart.
        Stmt::Decl(d) => d.name == *name || d.init.as_ref().is_some_and(c),
        Stmt::Expr(e) => c(e),
        Stmt::If(e, a, b) => {
            c(e) || changed_in(a, name) || b.as_ref().is_some_and(|b| changed_in(b, name))
        }
        Stmt::For {
            first,
            test,
            step,
            body,
            ..
        } => all(first) || test.iter().chain(step).any(c) || changed_in(body, name),
        Stmt::Do(b, e) => c(e) || changed_in(b, name),
        Stmt::Switch(e, cases) => c(e) || cases.iter().any(|x| all(&x.body)),
        Stmt::Return(_, e) => e.as_ref().is_some_and(c),
        Stmt::Block(b) => all(b),
        Stmt::Break(_) | Stmt::Continue(_) => false,
    }
}

/// Whether a pointer is used for more than the one thing that it points to.
fn walks(e: &Expr, name: &Name) -> bool {
    use ExprKind::*;
    let w = |e: &Expr| walks(e, name);
    match &e.kind {
        Int(_) | Uint(_) | Float(_) => false,
        Name(n) => n == name,
        Unary(UnOp::Deref, a) if matches!(&a.kind, Name(n) if n == name) => false,
        Unary(_, a) | Member(a, _) | Cast(_, a) | Step(_, _, a) => w(a),
        Assign(_, a, b) | Binary(_, a, b) | Index(a, b) | Comma(a, b) => w(a) || w(b),
        Cond(x, a, b) => w(x) || w(a) || w(b),
        Call(_, l) | List(l) | Make(_, l) => l.iter().any(w),
    }
}

fn walked_in(s: &Stmt, name: &Name) -> bool {
    let w = |e: &Expr| walks(e, name);
    let all = |l: &[Stmt]| l.iter().any(|s| walked_in(s, name));
    match s {
        Stmt::Decl(d) => d.init.as_ref().is_some_and(w),
        Stmt::Expr(e) => w(e),
        Stmt::If(e, a, b) => {
            w(e) || walked_in(a, name) || b.as_ref().is_some_and(|b| walked_in(b, name))
        }
        Stmt::For {
            first,
            test,
            step,
            body,
            ..
        } => all(first) || test.iter().chain(step).any(w) || walked_in(body, name),
        Stmt::Do(b, e) => w(e) || walked_in(b, name),
        Stmt::Switch(e, cases) => w(e) || cases.iter().any(|x| all(&x.body)),
        Stmt::Return(_, e) => e.as_ref().is_some_and(w),
        Stmt::Block(b) => all(b),
        Stmt::Break(_) | Stmt::Continue(_) => false,
    }
}

/// Whether nothing after this statement can be reached.
fn leaves(s: &Stmt) -> bool {
    match s {
        Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(..) => true,
        Stmt::Block(b) => b.last().is_some_and(leaves),
        _ => false,
    }
}

impl Lower<'_> {
    fn entry(&mut self) -> Outcome<(usize, usize, usize, bool)> {
        let start = At { file: 0, line: 1 };
        let Some(f) = self.program.functions.get("transform") else {
            return match self.program.functions.get("transition") {
                Some(f) => fail(f.at, "transitions between clips are not supported"),
                None => fail(start, "there is no function named `transform`"),
            };
        };
        let wrong = "`transform` has to take the size and place as four int, and then three or \
                     four float or __TEXTURE__, and to give float3 or float4";
        let types: Vec<&Ty> = f.params.iter().map(|p| &p.1).collect();
        let channels = types.len().saturating_sub(4);
        let textures = types.get(4) == Some(&&Ty::Texture);
        let color = if textures { &Ty::Texture } else { &FLOAT };
        let fits = (3..=4).contains(&channels)
            && types[..4].iter().all(|t| **t == INT)
            && types[4..].iter().all(|t| *t == color);
        let gives = match f.result {
            Ty::Vec(Base::Float, n @ 3..=4) => n as usize,
            _ => 0,
        };
        if !fits || gives == 0 {
            return fail(f.at, wrong);
        }
        let binds = (0..types.len()).map(|i| match i {
            4.. if textures => Bind::Pixel(i as u8 - 4),
            _ => Bind::Value,
        });
        let entry = self.version(f, binds.collect(), true)?;
        if self.made[entry].work > MOST_WORK {
            return fail(f.at, "the script does too much for every pixel");
        }
        Ok((entry, channels, gives, textures))
    }

    fn describe(&self, ty: &Ty) -> String {
        let name = |b: &Base| match b {
            Base::Bool => "bool",
            Base::Int => "int",
            Base::Uint => "uint",
            Base::Float => "float",
        };
        match ty {
            Ty::Void => "void".into(),
            Ty::One(b) => name(b).into(),
            Ty::Vec(b, n) => format!("{}{n}", name(b)),
            Ty::Struct(i) => self.program.structs[*i].name.to_string(),
            Ty::Array(of, n) => format!("{}[{n}]", self.describe(of)),
            Ty::Ptr(of, _) => format!("{}*", self.describe(of)),
            Ty::Texture => "__TEXTURE__".into(),
        }
    }

    fn words(&self, ty: &Ty) -> usize {
        words(&self.program.structs, ty)
    }

    // ── Functions ───────────────────────────────────────────────────────────

    /// The version of a function for these uses of its parameters.
    fn version(&mut self, f: &Function, binds: Vec<Bind>, entry: bool) -> Outcome<usize> {
        let key = (f.name.clone(), binds);
        if let Some(i) = self.known.get(&key) {
            return Ok(*i);
        }
        if self.busy.contains(&f.name) {
            return fail(f.at, format!("`{}` calls itself", f.name));
        }
        if self.busy.len() >= DEEPEST_CALL {
            return fail(f.at, "functions call each other too deeply");
        }
        self.busy.push(f.name.clone());
        let fresh = Body {
            names: vec![HashMap::new()],
            result: Some(f.result.clone()),
            turns: 1,
            entry,
            ..Default::default()
        };
        let outer = std::mem::replace(&mut self.body, fresh);
        let mut params = Vec::new();
        for ((name, ty), bind) in f.params.iter().zip(&key.1) {
            let mut var = |l: &mut Self, ty: Ty, by_ref: bool| {
                params.push(by_ref);
                l.body.vars.push(ty);
                l.body.vars.len() as Var - 1
            };
            let to = |ty: &Ty| match ty {
                Ty::Ptr(to, fixed) => (Ty::clone(to), *fixed),
                t => (t.clone(), true),
            };
            let val = match bind {
                Bind::Value => {
                    let v = var(self, ty.clone(), false);
                    Val::Place(self.whole(Root::Var(v)))
                }
                Bind::Pixel(c) => Val::Pixel(*c),
                Bind::Data => {
                    let v = var(self, INT, false);
                    Val::Ptr(Ptr {
                        to: to(ty).0,
                        fixed: true,
                        of: Of::Data(self.load(Root::Var(v))),
                        offset: None,
                    })
                }
                Bind::Var(count) => {
                    let (to, fixed) = to(ty);
                    let whole = match count {
                        Some(n) => Ty::Array(Box::new(to.clone()), *n),
                        None => to.clone(),
                    };
                    let v = var(self, whole, true);
                    let offset = count.map(|_| {
                        let o = var(self, INT, false);
                        self.load(Root::Var(o))
                    });
                    Val::Ptr(Ptr {
                        to,
                        fixed,
                        of: Of::Place(self.whole(Root::Ref(v)), *count),
                        offset,
                    })
                }
            };
            self.body.names[0].insert(name.clone(), (val, false));
        }
        let built = self.block(&f.body);
        if built.is_ok()
            && f.result != Ty::Void
            && !matches!(self.body.out.last(), Some(S::Return(_)))
        {
            let nothing = self.zero(&f.result);
            self.body.out.push(S::Return(Some(nothing)));
        }
        let done = std::mem::replace(&mut self.body, outer);
        self.busy.pop();
        // The caller's state is back in place, also when this function has a mistake.
        built?;
        self.made.push(Made {
            params,
            vars: done.vars,
            result: f.result.clone(),
            body: done.out,
            work: done.work,
        });
        let i = self.made.len() - 1;
        self.known.insert(key, i);
        Ok(i)
    }

    fn whole(&self, root: Root) -> Place {
        let (Root::Var(v) | Root::Ref(v)) = root;
        Place {
            root,
            path: Vec::new(),
            ty: self.body.vars[v as usize].clone(),
        }
    }

    fn load(&self, root: Root) -> E {
        self.read(self.whole(root))
    }

    fn read(&self, p: Place) -> E {
        E {
            ty: p.ty.clone(),
            kind: K::Load(p),
        }
    }

    fn variable(&mut self, ty: Ty) -> Var {
        self.body.vars.push(ty);
        self.body.vars.len() as Var - 1
    }

    /// Work a value out now, so that what follows cannot change it and it can be used
    /// more than once.
    fn keep(&mut self, e: E) -> Outcome<E> {
        if matches!(e.kind, K::Lit(_)) {
            return Ok(e);
        }
        let v = self.variable(e.ty.clone());
        self.emit(S::Var(v, Some(e)))?;
        Ok(self.load(Root::Var(v)))
    }

    fn emit(&mut self, s: S) -> Outcome<()> {
        self.statements += 1;
        if self.statements > MOST_STATEMENTS {
            return fail(At::default(), "the script is too long");
        }
        self.body.work = self.body.work.saturating_add(self.body.turns);
        self.body.out.push(s);
        Ok(())
    }

    /// The statements that `f` makes.
    fn apart<T>(&mut self, f: impl FnOnce(&mut Self) -> Outcome<T>) -> Outcome<(T, Vec<S>)> {
        let outer = std::mem::take(&mut self.body.out);
        let done = f(self);
        let made = std::mem::replace(&mut self.body.out, outer);
        Ok((done?, made))
    }

    // ── Statements ──────────────────────────────────────────────────────────

    fn block(&mut self, list: &[Stmt]) -> Outcome<()> {
        self.body.names.push(HashMap::new());
        for s in list {
            self.statement(s)?;
            if matches!(
                self.body.out.last(),
                Some(S::Break | S::Continue | S::Return(_))
            ) {
                break;
            }
        }
        self.body.names.pop();
        Ok(())
    }

    fn one(&mut self, s: &Stmt) -> Outcome<Vec<S>> {
        let list = std::slice::from_ref(s);
        Ok(self.apart(|l| l.block(list))?.1)
    }

    fn statement(&mut self, s: &Stmt) -> Outcome<()> {
        match s {
            Stmt::Decl(d) => self.declare(d),
            Stmt::Expr(e) => self.effect(e),
            Stmt::Block(b) => self.block(b),
            Stmt::If(test, yes, no) => {
                let test = self.test(test)?;
                let yes = self.one(yes)?;
                let no = no.as_ref().map(|n| self.one(n)).transpose()?;
                self.emit(S::If(test, yes, no.unwrap_or_default()))
            }
            Stmt::For {
                first,
                test,
                step,
                body,
                ..
            } => {
                self.body.names.push(HashMap::new());
                for s in first {
                    self.statement(s)?;
                }
                let turns = self.turns(first, test.as_ref(), step.as_ref(), body);
                let turns = turns.filter(|t| {
                    let all = t.saturating_mul(self.body.turns);
                    all <= MOST_TURNS
                });
                let ((), body) = self.inside(turns, |l| {
                    if let Some(test) = test {
                        let test = l.test(test)?;
                        let not = l.not(test);
                        if bits(&not) != Some(0) {
                            l.emit(S::If(not, vec![S::Break], Vec::new()))?;
                        }
                    }
                    l.block(std::slice::from_ref(body))
                })?;
                let ((), next) = self.inside(turns, |l| match step {
                    Some(step) => l.effect(step),
                    None => Ok(()),
                })?;
                self.body.names.pop();
                self.emit(S::Loop {
                    body,
                    next,
                    until: None,
                    counted: turns.is_none(),
                })
            }
            Stmt::Do(body, test) => {
                let ((), body) = self.inside(None, |l| l.block(std::slice::from_ref(body)))?;
                let (test, next) = self.inside(None, |l| l.test(test))?;
                let until = Some(self.not(test));
                self.emit(S::Loop {
                    body,
                    next,
                    until,
                    counted: true,
                })
            }
            Stmt::Switch(of, cases) => self.switch(of, cases),
            Stmt::Break(at) => match self.body.breaks {
                0 => fail(*at, "`break` outside of a loop"),
                _ => self.emit(S::Break),
            },
            Stmt::Continue(at) => match self.body.loops {
                0 => fail(*at, "`continue` outside of a loop"),
                _ => self.emit(S::Continue),
            },
            Stmt::Return(at, value) => {
                let ty = self.body.result.clone().expect("inside of a function");
                let value = match (value, &ty) {
                    (None, Ty::Void) => None,
                    (Some(e), t) if *t != Ty::Void => {
                        let v = self.value(e)?;
                        Some(self.convert(v, t, e.at)?)
                    }
                    (None, _) => return fail(*at, "a value has to be returned"),
                    (Some(_), _) => return fail(*at, "this function returns nothing"),
                };
                self.emit(S::Return(value))
            }
        }
    }

    /// The statements of a loop that runs this often, if that is known.
    fn inside<T>(
        &mut self,
        turns: Option<u64>,
        f: impl FnOnce(&mut Self) -> Outcome<T>,
    ) -> Outcome<(T, Vec<S>)> {
        let outer = self.body.turns;
        self.body.turns = outer.saturating_mul(turns.unwrap_or(1));
        self.body.loops += 1;
        self.body.breaks += 1;
        let done = self.apart(f);
        self.body.loops -= 1;
        self.body.breaks -= 1;
        self.body.turns = outer;
        done
    }

    /// How often a loop runs at most, where it plainly counts from one number to another.
    fn turns(
        &mut self,
        first: &[Stmt],
        test: Option<&Expr>,
        step: Option<&Expr>,
        body: &Stmt,
    ) -> Option<u64> {
        let (name, start) = match first {
            [Stmt::Decl(d)] if d.ty == INT => (&d.name, d.init.as_ref()?),
            [Stmt::Expr(e)] => match &e.kind {
                ExprKind::Assign(None, to, from) => match &to.kind {
                    ExprKind::Name(n) => (n, &**from),
                    _ => return None,
                },
                _ => return None,
            },
            _ => return None,
        };
        let is = |e: &Expr| matches!(&e.kind, ExprKind::Name(n) if n == name);
        let ExprKind::Binary(op, a, end) = &test?.kind else {
            return None;
        };
        let step = step?;
        let by = match &step.kind {
            ExprKind::Step(by, _, of) if is(of) => *by,
            ExprKind::Assign(Some(op @ (BinOp::Add | BinOp::Sub)), to, by) if is(to) => {
                let by = self.fixed(by)?;
                match op {
                    BinOp::Add => by,
                    _ => by.checked_neg()?,
                }
            }
            _ => return None,
        };
        let up = matches!(op, BinOp::Lt | BinOp::Le);
        let down = matches!(op, BinOp::Gt | BinOp::Ge);
        if !is(a) || !(up && by > 0 || down && by < 0) {
            return None;
        }
        if changed_in(body, name) || changes(end, name) {
            return None;
        }
        let (start, end) = (self.fixed(start)? as i64, self.fixed(end)? as i64);
        let way = if up { end - start } else { start - end };
        Some(way.max(0) as u64 / by.unsigned_abs() as u64 + 1)
    }

    /// A whole number that is known now.
    fn fixed(&mut self, e: &Expr) -> Option<i32> {
        let words = self.constant(&INT, e).ok()??;
        Some(words[0] as i32)
    }

    fn switch(&mut self, of: &Expr, cases: &[Case]) -> Outcome<()> {
        let value = self.value(of)?;
        let value = self.convert(value, &INT, of.at)?;
        let mut choices = Vec::new();
        let mut seen = HashSet::new();
        for (i, c) in cases.iter().enumerate() {
            let mut labels = Vec::new();
            let mut default = false;
            for l in &c.labels {
                let Some(l) = l else {
                    default = true;
                    continue;
                };
                let Some(v) = self.fixed(l) else {
                    return fail(l.at, "a case has to be a fixed number");
                };
                if !seen.insert(v) {
                    return fail(l.at, format!("the case {v} is there twice"));
                }
                labels.push(v);
            }
            // Go on with the next cases until one leaves.
            let mut list = Vec::new();
            for c in &cases[i..] {
                list.extend(c.body.iter().cloned());
                if c.body.iter().any(leaves) {
                    break;
                }
            }
            self.body.breaks += 1;
            let done = self.apart(|l| l.block(&list));
            self.body.breaks -= 1;
            let mut body = done?.1;
            if matches!(body.last(), Some(S::Break)) {
                body.pop();
            }
            choices.push(Choice {
                labels,
                default,
                body,
            });
        }
        if !choices.iter().any(|c| c.default) {
            choices.push(Choice {
                labels: Vec::new(),
                default: true,
                body: Vec::new(),
            });
        }
        self.emit(S::Switch(value, choices))
    }

    fn declare(&mut self, d: &Decl) -> Outcome<()> {
        let val = if let Ty::Ptr(to, fixed) = &d.ty {
            let Some(init) = &d.init else {
                return fail(d.at, "a pointer has to point to something from the start");
            };
            let mut p = self.pointer(init)?;
            if p.to != **to {
                return fail(d.at, "this points to something else");
            }
            p.fixed |= *fixed;
            // What it points to stays the same from here on.
            if let Some(o) = p.offset.take() {
                p.offset = Some(self.keep(o)?);
            }
            if let Of::Data(at) = p.of {
                p.of = Of::Data(self.keep(at)?);
            } else if let Of::Place(place, _) = &mut p.of {
                for step in &mut place.path {
                    if let Step::Index(i) = step {
                        *i = self.keep(i.clone())?;
                    }
                }
            }
            (Val::Ptr(p), true)
        } else {
            // Tables of numbers are read faster from where the constants are.
            if let (true, Ty::Array(..), Some(init)) = (d.constant, &d.ty, &d.init)
                && let Some(words) = self.constant(&d.ty, init)?
            {
                let start = self.store(words, d.at)?;
                let val = Val::Data(d.ty.clone(), int(start as i32));
                self.name(d, (val, true));
                return Ok(());
            }
            let init = match &d.init {
                Some(init) => Some(self.initial(&d.ty, init)?),
                None => None,
            };
            let v = self.variable(d.ty.clone());
            self.emit(S::Var(v, init))?;
            (Val::Place(self.whole(Root::Var(v))), d.constant)
        };
        self.name(d, val);
        Ok(())
    }

    fn name(&mut self, d: &Decl, val: (Val, bool)) {
        let names = self.body.names.last_mut().expect("inside of a block");
        names.insert(d.name.clone(), val);
    }

    /// Put constants where both kinds of devices can read them.
    fn store(&mut self, words: Vec<u32>, at: At) -> Outcome<usize> {
        let start = self.data.len();
        if start + words.len() > MOST_TABLE_WORDS {
            return fail(at, "the constants of the script are too long");
        }
        self.data.extend(words);
        Ok(start)
    }

    // ── Constants and lists ─────────────────────────────────────────────────

    /// The words of a value that does not depend on anything.
    fn constant(&mut self, ty: &Ty, init: &Expr) -> Outcome<Option<Vec<u32>>> {
        let (work, vars) = (self.body.work, self.body.vars.len());
        let (value, made) = self.apart(|l| l.initial(ty, init))?;
        self.body.work = work;
        fn collect(e: &E, out: &mut Vec<u32>) -> bool {
            match &e.kind {
                K::Lit(v) => out.push(*v),
                K::Make(parts) => return parts.iter().all(|p| collect(p, out)),
                _ => return false,
            }
            true
        }
        let mut words = Vec::new();
        let known = made.is_empty() && collect(&value, &mut words);
        if made.is_empty() {
            self.body.vars.truncate(vars);
        }
        Ok(known.then_some(words))
    }

    fn zero(&self, ty: &Ty) -> E {
        self.made_of(ty, &mut std::iter::repeat(0))
    }

    fn made_of(&self, ty: &Ty, words: &mut dyn Iterator<Item = u32>) -> E {
        let parts = match ty {
            Ty::One(b) => return lit(*b, words.next().unwrap_or(0)),
            Ty::Vec(b, n) => (0..*n)
                .map(|_| lit(*b, words.next().unwrap_or(0)))
                .collect(),
            Ty::Struct(i) => {
                let fields = self.program.structs[*i].fields.iter();
                fields.map(|f| self.made_of(&f.1, words)).collect()
            }
            Ty::Array(of, n) => (0..*n).map(|_| self.made_of(of, words)).collect(),
            Ty::Void | Ty::Ptr(..) | Ty::Texture => Vec::new(),
        };
        E {
            ty: ty.clone(),
            kind: K::Make(parts),
        }
    }

    fn initial(&mut self, ty: &Ty, init: &Expr) -> Outcome<E> {
        match &init.kind {
            ExprKind::List(list) => self.listed(ty, list, init.at),
            _ => {
                let v = self.value(init)?;
                self.convert(v, ty, init.at)
            }
        }
    }

    fn listed(&mut self, ty: &Ty, list: &[Expr], at: At) -> Outcome<E> {
        let mut items: VecDeque<Item> = list.iter().map(Item::Tree).collect();
        let e = match (ty, items.len()) {
            (_, 0) => self.zero(ty),
            (Ty::One(_), _) => self.item(ty, &mut items)?,
            _ => self.parts(ty, &mut items)?,
        };
        match items.is_empty() {
            true => Ok(e),
            false => fail(at, format!("too many values for {}", self.describe(ty))),
        }
    }

    /// Everything that a value is made of, from the front of a list.
    fn parts(&mut self, ty: &Ty, items: &mut VecDeque<Item>) -> Outcome<E> {
        let types: Vec<Ty> = match ty {
            Ty::Vec(b, n) => vec![Ty::One(*b); *n as usize],
            Ty::Array(of, n) => vec![Ty::clone(of); *n],
            Ty::Struct(i) => {
                let fields = self.program.structs[*i].fields.iter();
                fields.map(|f| f.1.clone()).collect()
            }
            _ => Vec::new(),
        };
        let mut parts = Vec::with_capacity(types.len());
        for t in &types {
            parts.push(match items.is_empty() {
                true => self.zero(t),
                false => self.item(t, items)?,
            });
        }
        Ok(E {
            ty: ty.clone(),
            kind: K::Make(parts),
        })
    }

    fn item(&mut self, ty: &Ty, items: &mut VecDeque<Item>) -> Outcome<E> {
        let (e, at) = match items.pop_front().expect("the caller looked") {
            Item::Tree(Expr {
                at,
                kind: ExprKind::List(list),
                ..
            }) => return self.listed(ty, list, *at),
            Item::Tree(e) => (self.value(e)?, e.at),
            Item::Value(e, at) => (e, at),
        };
        // Inner braces may be left out.
        let many = !matches!(ty, Ty::One(_));
        if many && e.ty != *ty {
            items.push_front(Item::Value(e, at));
            return self.parts(ty, items);
        }
        self.convert(e, ty, at)
    }

    // ── Values ──────────────────────────────────────────────────────────────

    /// Work something out for what it does.
    fn effect(&mut self, e: &Expr) -> Outcome<()> {
        match &e.kind {
            ExprKind::Step(by, _, of) => self.step(*by, of, e.at).map(drop),
            ExprKind::Comma(a, b) => {
                self.effect(a)?;
                self.effect(b)
            }
            ExprKind::Call(name, args) => self.call(name, args, e.at).map(drop),
            _ => self.val(e).map(drop),
        }
    }

    fn value(&mut self, e: &Expr) -> Outcome<E> {
        let v = self.val(e)?;
        self.settle(v, e.at)
    }

    fn settle(&mut self, v: Val, at: At) -> Outcome<E> {
        match v {
            Val::Is(e) if e.ty == Ty::Void => fail(at, "this gives no value"),
            Val::Is(e) => Ok(e),
            Val::Place(p) => Ok(self.read(p)),
            Val::Data(ty, at) => {
                let at = match self.words(&ty) {
                    1 => at,
                    _ => self.keep(at)?,
                };
                Ok(E {
                    ty,
                    kind: K::Data(Box::new(at)),
                })
            }
            Val::Ptr(_) => fail(at, "a pointer cannot be used like this"),
            Val::Pixel(_) => fail(at, "a texture can only be read with _tex2D"),
        }
    }

    /// A whole or fractional number.
    fn single(&mut self, e: &Expr) -> Outcome<E> {
        let v = self.value(e)?;
        match v.ty {
            Ty::One(_) => Ok(v),
            _ => fail(
                e.at,
                format!("expected a number, found {}", self.describe(&v.ty)),
            ),
        }
    }

    fn test(&mut self, e: &Expr) -> Outcome<E> {
        let v = self.single(e)?;
        self.convert(v, &BOOL, e.at)
    }

    /// A number or vector from its parts.
    fn same(&self, ty: &Ty, mut parts: Vec<E>) -> E {
        match ty {
            Ty::One(_) => parts.remove(0),
            _ => E {
                ty: ty.clone(),
                kind: K::Make(parts),
            },
        }
    }

    fn not(&self, e: E) -> E {
        match e.kind {
            K::Lit(v) => lit(Base::Bool, (v == 0) as u32),
            K::Un(UnOp::Not, inner) => *inner,
            _ => E {
                ty: BOOL,
                kind: K::Un(UnOp::Not, Box::new(e)),
            },
        }
    }

    fn convert(&mut self, e: E, to: &Ty, at: At) -> Outcome<E> {
        if e.ty == *to {
            return Ok(e);
        }
        let fits = match (&e.ty, to) {
            (Ty::One(_), Ty::One(_)) => true,
            (Ty::Vec(_, a), Ty::Vec(_, b)) => a == b,
            _ => false,
        };
        if !fits {
            let (a, b) = (self.describe(&e.ty), self.describe(to));
            return fail(at, format!("expected {b}, found {a}"));
        }
        if let (Some(v), Some(from), Some(b)) = (known(&e), base(&e.ty), base(to)) {
            let one = |v: &u32| lit(b, machine::cast(from, b, *v));
            return Ok(self.same(to, v.iter().map(one).collect()));
        }
        Ok(E {
            ty: to.clone(),
            kind: K::Cast(Box::new(e)),
        })
    }

    fn val(&mut self, e: &Expr) -> Outcome<Val> {
        let at = e.at;
        Ok(match &e.kind {
            ExprKind::Int(v) => Val::Is(int(*v)),
            ExprKind::Uint(v) => Val::Is(lit(Base::Uint, *v)),
            ExprKind::Float(v) => Val::Is(float(*v)),
            ExprKind::Name(n) => self.lookup(n, at)?.0,
            ExprKind::Unary(op, a) => return self.unary(*op, a, at),
            ExprKind::Binary(op @ (BinOp::Both | BinOp::Either), a, b) => {
                let a = self.test(a)?;
                let (b, made) = self.apart(|l| l.test(b))?;
                let both = *op == BinOp::Both;
                if let Some(a) = bits(&a)
                    && made.is_empty()
                {
                    let settled = (a == 0) == both;
                    let known = lit(Base::Bool, !both as u32);
                    return Ok(Val::Is(if settled { known } else { b }));
                }
                if made.is_empty() {
                    let kind = K::Bin(*op, Box::new(a), Box::new(b));
                    return Ok(Val::Is(E { ty: BOOL, kind }));
                }
                // The second has effects, which only happen if it is looked at.
                let v = self.variable(BOOL);
                self.emit(S::Var(v, Some(a)))?;
                let place = self.whole(Root::Var(v));
                let known = self.read(place.clone());
                let look = if both { known.clone() } else { self.not(known) };
                let mut made = made;
                made.push(S::Store(place.clone(), b));
                self.emit(S::If(look, made, Vec::new()))?;
                Val::Place(place)
            }
            ExprKind::Binary(op, a, b) => {
                if let Some(p) = self.moved(*op, a, b)? {
                    return Ok(Val::Ptr(p));
                }
                let (a, b) = (self.value(a)?, self.value(b)?);
                Val::Is(self.binary(*op, a, b, at)?)
            }
            ExprKind::Assign(op, to, from) => {
                let mut place = self.place(to)?;
                let mut value = match &from.kind {
                    ExprKind::List(_) => self.initial(&place.ty.clone(), from)?,
                    _ => self.value(from)?,
                };
                if let Some(op) = op {
                    for step in &mut place.path {
                        if let Step::Index(i) = step {
                            *i = self.keep(i.clone())?;
                        }
                    }
                    let old = self.read(place.clone());
                    value = self.binary(*op, old, value, at)?;
                }
                let value = self.convert(value, &place.ty, from.at)?;
                self.emit(S::Store(place.clone(), value))?;
                Val::Place(place)
            }
            ExprKind::Step(by, false, of) => Val::Place(self.step(*by, of, at)?),
            ExprKind::Step(by, true, of) => {
                let place = self.place(of)?;
                let old = self.read(place);
                let old = self.keep(old)?;
                self.step(*by, of, at)?;
                Val::Is(old)
            }
            ExprKind::Cond(test, a, b) => return self.choose(test, a, b, at),
            ExprKind::Call(name, args) => Val::Is(self.call(name, args, at)?),
            ExprKind::Index(of, i) => {
                let of_val = self.val(of)?;
                let i = {
                    let v = self.single(i)?;
                    if v.ty == FLOAT {
                        return fail(at, "a position in an array has to be a whole number");
                    }
                    self.convert(v, &INT, at)?
                };
                return self.element(of_val, i, at);
            }
            ExprKind::Member(of, name) => {
                let v = self.val(of)?;
                return self.member(v, name, at);
            }
            ExprKind::Cast(ty, a) => {
                let v = self.value(a)?;
                if let (Ty::Vec(b, n), Ty::One(_)) = (ty, &v.ty) {
                    let one = self.convert(v, &Ty::One(*b), at)?;
                    let one = self.keep(one)?;
                    let kind = K::Make(vec![one; *n as usize]);
                    return Ok(Val::Is(E {
                        ty: ty.clone(),
                        kind,
                    }));
                }
                Val::Is(self.convert(v, ty, at)?)
            }
            ExprKind::List(_) => return fail(at, "a list cannot stand here"),
            ExprKind::Make(ty, list) => match (ty, list.as_slice()) {
                // One number for all parts.
                (Ty::Vec(b, n), [one]) if !matches!(one.kind, ExprKind::List(_)) => {
                    let v = self.value(one)?;
                    if v.ty == *ty {
                        return Ok(Val::Is(v));
                    }
                    let one = self.convert(v, &Ty::One(*b), at)?;
                    let one = self.keep(one)?;
                    let kind = K::Make(vec![one; *n as usize]);
                    let ty = ty.clone();
                    Val::Is(E { ty, kind })
                }
                _ => Val::Is(self.listed(ty, list, at)?),
            },
            ExprKind::Comma(a, b) => {
                self.effect(a)?;
                return self.val(b);
            }
        })
    }

    fn lookup(&mut self, name: &Name, at: At) -> Outcome<(Val, bool)> {
        let known = self.body.names.iter().rev().find_map(|n| n.get(name));
        if let Some((val, fixed)) = known {
            if let Val::Place(p) = val
                && self.body.entry
                && matches!(p.root, Root::Var(0..4))
            {
                self.color_only = false;
            }
            return Ok((val.clone(), *fixed));
        }
        if let Some((ty, slot)) = self.params.get(name) {
            let kind = K::Param(*slot);
            let ty = ty.clone();
            return Ok((Val::Is(E { ty, kind }), true));
        }
        if let Some(d) = self.program.globals.iter().rev().find(|g| g.name == *name) {
            return Ok((self.global(d)?, true));
        }
        if let Some(v) = self.program.numbers.get(name) {
            return Ok((Val::Is(int(*v)), true));
        }
        let e = match &**name {
            "TIMELINE_FRAME_INDEX" => {
                self.color_only = false;
                E {
                    ty: INT,
                    kind: K::Frame,
                }
            }
            "TRANSITION_PROGRESS" => {
                return fail(at, "transitions between clips are not supported");
            }
            "true" => lit(Base::Bool, 1),
            "false" => lit(Base::Bool, 0),
            "M_PI" | "M_PI_F" => float(std::f32::consts::PI),
            "M_PI_2" | "M_PI_2_F" => float(std::f32::consts::FRAC_PI_2),
            "M_PI_4" | "M_PI_4_F" => float(std::f32::consts::FRAC_PI_4),
            "M_1_PI" | "M_1_PI_F" => float(std::f32::consts::FRAC_1_PI),
            "M_2_PI" | "M_2_PI_F" => float(std::f32::consts::FRAC_2_PI),
            "M_E" | "M_E_F" => float(std::f32::consts::E),
            "M_SQRT2" | "M_SQRT2_F" => float(std::f32::consts::SQRT_2),
            "M_LN2" | "M_LN2_F" => float(std::f32::consts::LN_2),
            "M_LN10" | "M_LN10_F" => float(std::f32::consts::LN_10),
            "FLT_MAX" | "MAXFLOAT" => float(f32::MAX),
            "FLT_MIN" => float(f32::MIN_POSITIVE),
            "FLT_EPSILON" => float(f32::EPSILON),
            "INFINITY" => float(f32::INFINITY),
            "NAN" => float(f32::NAN),
            "INT_MAX" => int(i32::MAX),
            "INT_MIN" => int(i32::MIN),
            "UINT_MAX" => lit(Base::Uint, u32::MAX),
            n if self.tables.contains_key(n) => {
                return fail(at, format!("`{n}` is a table; use it with APPLY_LUT"));
            }
            n => return fail(at, format!("unknown name `{n}`")),
        };
        Ok((Val::Is(e), true))
    }

    fn global(&mut self, d: &Decl) -> Outcome<Val> {
        if !self.globals.contains_key(&d.name) {
            let Some(init) = &d.init else {
                return fail(d.at, format!("`{}` has no value", d.name));
            };
            if self.busy.contains(&d.name) {
                return fail(d.at, format!("`{}` depends on itself", d.name));
            }
            // It does not see the names of the function that uses it.
            self.busy.push(d.name.clone());
            let names = std::mem::take(&mut self.body.names);
            let words = self.constant(&d.ty, init);
            self.body.names = names;
            self.busy.pop();
            let Some(words) = words? else {
                return fail(d.at, format!("the value of `{}` is not constant", d.name));
            };
            if matches!(d.ty, Ty::Array(..)) {
                let start = self.store(words.clone(), d.at)?;
                self.stored.insert(d.name.clone(), start);
            }
            self.globals.insert(d.name.clone(), words);
        }
        if let Some(start) = self.stored.get(&d.name) {
            return Ok(Val::Data(d.ty.clone(), int(*start as i32)));
        }
        let mut words = self.globals[&d.name].iter().copied();
        Ok(Val::Is(self.made_of(&d.ty, &mut words)))
    }

    fn unary(&mut self, op: UnOp, a: &Expr, at: At) -> Outcome<Val> {
        match op {
            UnOp::Addr => return self.pointer_to(a).map(Val::Ptr),
            UnOp::Deref => {
                let p = self.pointer(a)?;
                return self.follow(p, None, at);
            }
            UnOp::Not => {
                let v = self.test(a)?;
                return Ok(Val::Is(self.not(v)));
            }
            UnOp::Neg | UnOp::Flip => {}
        }
        let mut v = self.value(a)?;
        let Some(mut b) = base(&v.ty) else {
            return fail(at, format!("{} is not a number", self.describe(&v.ty)));
        };
        if b == Base::Bool {
            b = Base::Int;
            v = self.convert(v, &INT, at)?;
        }
        if op == UnOp::Flip && b == Base::Float {
            return fail(at, "`~` needs a whole number");
        }
        if let Some(x) = known(&v) {
            let one = |x: &u32| lit(b, machine::unary(op, b, *x));
            return Ok(Val::Is(self.same(&v.ty, x.iter().map(one).collect())));
        }
        let ty = v.ty.clone();
        let kind = K::Un(op, Box::new(v));
        Ok(Val::Is(E { ty, kind }))
    }

    fn binary(&mut self, op: BinOp, a: E, b: E, at: At) -> Outcome<E> {
        use BinOp::*;
        let (Some(ba), Some(bb)) = (base(&a.ty), base(&b.ty)) else {
            let (a, b) = (self.describe(&a.ty), self.describe(&b.ty));
            return fail(at, format!("cannot combine {a} and {b}"));
        };
        let shape = match (&a.ty, &b.ty) {
            (Ty::Vec(_, n), Ty::Vec(_, m)) if n != m => {
                let (a, b) = (self.describe(&a.ty), self.describe(&b.ty));
                return fail(at, format!("cannot combine {a} and {b}"));
            }
            (Ty::Vec(..), _) => a.ty.clone(),
            _ => b.ty.clone(),
        };
        let shift = matches!(op, Shl | Shr);
        // As in C, numbers become int at least, and then the wider of the two.
        let common = match shift {
            true => ba.max(Base::Int),
            false => ba.max(bb).max(Base::Int),
        };
        let whole = shift || matches!(op, Rem | And | Or | Xor);
        if whole && (common == Base::Float || bb == Base::Float) {
            let hint = if op == Rem { "; use _fmod" } else { "" };
            return fail(at, format!("this needs whole numbers{hint}"));
        }
        if op.compares() && matches!(shape, Ty::Vec(..)) {
            return fail(at, "only single numbers can be compared");
        }
        let to = with_base(&a.ty, common);
        let a = self.convert(a, &to, at)?;
        let to = with_base(&b.ty, if shift { Base::Uint } else { common });
        let mut b = self.convert(b, &to, at)?;
        if shift {
            b = self.binary(And, b, lit(Base::Uint, 31), at)?;
        }
        if matches!(op, Div | Rem) && common != Base::Float && bits(&b) == Some(0) {
            return fail(at, "division by zero");
        }
        let ty = match op.compares() {
            true => BOOL,
            false => with_base(&shape, common),
        };
        if let (Some(a), Some(b), Ty::One(out)) = (bits(&a), bits(&b), &ty) {
            return Ok(lit(*out, machine::binary(op, common, a, b)));
        }
        // Shader compilers refuse vectors that are known and overflow.
        if let (Some(x), Some(y), Ty::Vec(..)) = (known(&a), known(&b), &ty) {
            let parts = (0..x.len().max(y.len())).map(|i| {
                let one = |l: &[u32]| if l.len() == 1 { l[0] } else { l[i] };
                lit(common, machine::binary(op, common, one(&x), one(&y)))
            });
            let kind = K::Make(parts.collect());
            return Ok(E { ty, kind });
        }
        let kind = K::Bin(op, Box::new(a), Box::new(b));
        Ok(E { ty, kind })
    }

    fn choose(&mut self, test: &Expr, a: &Expr, b: &Expr, at: At) -> Outcome<Val> {
        let test = self.test(test)?;
        if let Some(t) = bits(&test) {
            // The other one still has to make sense, but does nothing.
            self.apart(|l| l.value(if t == 0 { a } else { b }))?;
            return self.val(if t == 0 { b } else { a });
        }
        let (x, mut in_a) = self.apart(|l| l.value(a))?;
        let (y, mut in_b) = self.apart(|l| l.value(b))?;
        let ty = match (&x.ty, &y.ty) {
            (a, b) if a == b => a.clone(),
            (Ty::One(a), Ty::One(b)) => Ty::One(*a.max(b).max(&Base::Int)),
            (a, b) => {
                let (a, b) = (self.describe(a), self.describe(b));
                return fail(at, format!("both sides of `:` differ: {a} and {b}"));
            }
        };
        let x = self.convert(x, &ty, at)?;
        let y = self.convert(y, &ty, at)?;
        let simple = matches!(ty, Ty::One(_) | Ty::Vec(..));
        if in_a.is_empty() && in_b.is_empty() && simple {
            let kind = K::Select(Box::new([test, x, y]));
            return Ok(Val::Is(E { ty, kind }));
        }
        let v = self.variable(ty);
        self.emit(S::Var(v, None))?;
        let place = self.whole(Root::Var(v));
        in_a.push(S::Store(place.clone(), x));
        in_b.push(S::Store(place.clone(), y));
        self.emit(S::If(test, in_a, in_b))?;
        Ok(Val::Place(place))
    }

    fn step(&mut self, by: i32, of: &Expr, at: At) -> Outcome<Place> {
        let place = self.place(of)?;
        let old = self.read(place.clone());
        let new = self.binary(BinOp::Add, old, int(by), at)?;
        let new = self.convert(new, &place.ty, at)?;
        self.emit(S::Store(place.clone(), new))?;
        Ok(place)
    }

    /// Something that may be changed.
    fn place(&mut self, e: &Expr) -> Outcome<Place> {
        let mut root = e;
        while let ExprKind::Member(of, _) | ExprKind::Index(of, _) = &root.kind {
            root = of;
        }
        if let ExprKind::Name(n) = &root.kind {
            let (val, fixed) = self.lookup(n, root.at)?;
            if fixed && !matches!(val, Val::Ptr(_)) {
                return fail(root.at, format!("`{n}` is constant"));
            }
        }
        if let Some(p) = self.pointed(e)?
            && p.fixed
        {
            return fail(e.at, "what this points to is constant");
        }
        match self.val(e)? {
            Val::Place(p) => Ok(p),
            Val::Ptr(_) => fail(e.at, "a pointer cannot be changed"),
            _ => fail(e.at, "this cannot be changed"),
        }
    }

    /// The pointer through which `e` is reached.
    fn pointed(&mut self, e: &Expr) -> Outcome<Option<Ptr>> {
        let mut root = e;
        loop {
            root = match &root.kind {
                ExprKind::Member(of, _) | ExprKind::Index(of, _) => of,
                ExprKind::Unary(UnOp::Deref, of) => of,
                ExprKind::Name(n) => {
                    return Ok(match self.lookup(n, root.at)?.0 {
                        Val::Ptr(p) => Some(p),
                        _ => None,
                    });
                }
                _ => return Ok(None),
            }
        }
    }

    // ── Parts and pointers ──────────────────────────────────────────────────

    /// `i`, kept inside of an array of this length.
    fn within(&self, i: E, len: usize) -> E {
        match bits(&i).map(|v| v as i32) {
            Some(v) => int(v.clamp(0, len as i32 - 1)),
            None => E {
                ty: INT,
                kind: K::Within(Box::new(i), len as u32),
            },
        }
    }

    fn sum(&mut self, a: E, b: E) -> E {
        match (bits(&a), bits(&b)) {
            (Some(0), _) => b,
            (_, Some(0)) => a,
            _ => {
                let done = self.binary(BinOp::Add, a, b, At::default());
                done.expect("both are whole")
            }
        }
    }

    fn times(&mut self, a: E, n: usize) -> E {
        match n {
            1 => a,
            _ => {
                let done = self.binary(BinOp::Mul, a, int(n as i32), At::default());
                done.expect("both are whole")
            }
        }
    }

    fn element(&mut self, of: Val, i: E, at: At) -> Outcome<Val> {
        match of {
            Val::Ptr(p) => self.follow(p, Some(i), at),
            Val::Place(mut p) => match p.ty.clone() {
                Ty::Array(of, n) => {
                    p.path.push(Step::Index(self.within(i, n)));
                    p.ty = *of;
                    Ok(Val::Place(p))
                }
                Ty::Vec(b, n) => match bits(&i) {
                    Some(k) if k < n as u32 => {
                        p.path.push(Step::Part(k));
                        p.ty = Ty::One(b);
                        Ok(Val::Place(p))
                    }
                    _ => fail(at, "parts of a vector need a fixed position"),
                },
                t => fail(at, format!("{} is not an array", self.describe(&t))),
            },
            Val::Data(Ty::Array(of, n), start) => {
                let i = self.within(i, n);
                let i = self.times(i, self.words(&of));
                Ok(Val::Data(*of, self.sum(start, i)))
            }
            Val::Pixel(_) => fail(at, "a texture can only be read with _tex2D"),
            Val::Is(e) => {
                let v = self.variable(e.ty.clone());
                self.emit(S::Var(v, Some(e)))?;
                let place = self.whole(Root::Var(v));
                self.element(Val::Place(place), i, at)
            }
            Val::Data(ty, start) => {
                let e = self.settle(Val::Data(ty, start), at)?;
                self.element(Val::Is(e), i, at)
            }
        }
    }

    fn member(&mut self, of: Val, name: &Name, at: At) -> Outcome<Val> {
        let ty = match &of {
            Val::Is(e) => &e.ty,
            Val::Place(p) => &p.ty,
            Val::Data(ty, _) => ty,
            Val::Ptr(_) => return fail(at, "use `->` for the parts of what a pointer points to"),
            Val::Pixel(_) => return fail(at, "a texture has no parts"),
        }
        .clone();
        let letter = |c: char| match c {
            'x' | 'r' => Some(0),
            'y' | 'g' => Some(1),
            'z' | 'b' => Some(2),
            'w' | 'a' => Some(3),
            _ => None,
        };
        let i = match &ty {
            Ty::Struct(s) => {
                let fields = &self.program.structs[*s].fields;
                fields.iter().position(|f| f.0 == *name).map(|i| i as u32)
            }
            Ty::Vec(b, n) => {
                let parts: Option<Vec<u32>> = name.chars().map(letter).collect();
                let parts = parts.filter(|p| p.iter().all(|i| i < &(*n as u32)));
                match parts.as_deref() {
                    Some([i]) => Some(*i),
                    // Several at once make a new vector.
                    Some(list) if (2..=4).contains(&list.len()) => {
                        let whole = self.settle(of, at)?;
                        let whole = self.keep(whole)?;
                        let part = |i: &u32| E {
                            ty: Ty::One(*b),
                            kind: K::Part(Box::new(whole.clone()), *i),
                        };
                        return Ok(Val::Is(E {
                            ty: Ty::Vec(*b, list.len() as u8),
                            kind: K::Make(list.iter().map(part).collect()),
                        }));
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        let Some(i) = i else {
            return fail(at, format!("{} has no part `{name}`", self.describe(&ty)));
        };
        let (inner, before) = part(&self.program.structs, &ty, i);
        Ok(match of {
            Val::Place(mut p) => {
                p.path.push(Step::Part(i));
                p.ty = inner;
                Val::Place(p)
            }
            Val::Data(_, start) => Val::Data(inner, self.sum(start, int(before as i32))),
            Val::Is(E {
                kind: K::Make(mut parts),
                ..
            }) => Val::Is(parts.swap_remove(i as usize)),
            Val::Is(e) => Val::Is(E {
                ty: inner,
                kind: K::Part(Box::new(e), i),
            }),
            Val::Ptr(_) | Val::Pixel(_) => unreachable!("looked at above"),
        })
    }

    /// What a pointer points to, `i` elements further.
    fn follow(&mut self, p: Ptr, i: Option<E>, at: At) -> Outcome<Val> {
        let i = match (p.offset, i) {
            (Some(a), Some(b)) => Some(self.sum(a, b)),
            (a, b) => a.or(b),
        };
        match p.of {
            Of::Data(start) => {
                let start = match i {
                    Some(i) => {
                        let i = self.times(i, self.words(&p.to));
                        self.sum(start, i)
                    }
                    None => start,
                };
                Ok(Val::Data(p.to, start))
            }
            Of::Place(place, None) => match i.as_ref().map_or(Some(0), bits) {
                Some(0) => Ok(Val::Place(place)),
                _ => fail(at, "this points to a single value, not into an array"),
            },
            Of::Place(place, Some(_)) => self.element(Val::Place(place), i.unwrap_or(int(0)), at),
        }
    }

    /// `&a`.
    fn pointer_to(&mut self, a: &Expr) -> Outcome<Ptr> {
        let fixed = match &a.kind {
            ExprKind::Name(n) => self.lookup(n, a.at)?.1,
            _ => self.pointed(a)?.is_some_and(|p| p.fixed),
        };
        match self.val(a)? {
            v @ (Val::Place(_) | Val::Data(..)) => self.aimed(v, fixed, a.at),
            Val::Ptr(_) => fail(a.at, "pointers to pointers are not supported"),
            _ => fail(a.at, "only variables have an address"),
        }
    }

    fn aimed(&mut self, v: Val, fixed: bool, at: At) -> Outcome<Ptr> {
        let ptr = |to: Ty, fixed, of, offset| Ptr {
            to,
            fixed,
            of,
            offset,
        };
        match v {
            Val::Data(Ty::Array(to, _), start) => Ok(ptr(*to, true, Of::Data(start), None)),
            Val::Data(to, start) => Ok(ptr(to, true, Of::Data(start), None)),
            Val::Place(mut p) => {
                if let Ty::Array(to, n) = p.ty.clone() {
                    return Ok(ptr(*to, fixed, Of::Place(p, Some(n)), Some(int(0))));
                }
                let to = p.ty.clone();
                if let Some(Step::Index(i)) = p.path.last().cloned() {
                    p.path.pop();
                    // The array that it is part of.
                    let (Root::Var(v) | Root::Ref(v)) = p.root;
                    let mut ty = self.body.vars[v as usize].clone();
                    for step in &p.path {
                        let i = if let Step::Part(i) = step { *i } else { 0 };
                        ty = part(&self.program.structs, &ty, i).0;
                    }
                    let Ty::Array(_, n) = ty else {
                        return fail(at, "only parts of arrays have an address");
                    };
                    p.ty = ty;
                    return Ok(ptr(to, fixed, Of::Place(p, Some(n)), Some(i)));
                }
                Ok(ptr(to, fixed, Of::Place(p, None), None))
            }
            _ => fail(at, "only variables have an address"),
        }
    }

    /// A value that has to be a pointer, or an array, which turns into one.
    fn pointer(&mut self, e: &Expr) -> Outcome<Ptr> {
        let fixed = match &e.kind {
            ExprKind::Name(n) => self.lookup(n, e.at)?.1,
            _ => false,
        };
        match self.val(e)? {
            Val::Ptr(p) => Ok(p),
            v @ (Val::Place(Place {
                ty: Ty::Array(..), ..
            })
            | Val::Data(Ty::Array(..), _)) => self.aimed(v, fixed, e.at),
            _ => fail(e.at, "expected a pointer"),
        }
    }

    /// A pointer and a number, added.
    fn moved(&mut self, op: BinOp, a: &Expr, b: &Expr) -> Outcome<Option<Ptr>> {
        if !matches!(op, BinOp::Add | BinOp::Sub) {
            return Ok(None);
        }
        let ExprKind::Name(n) = &a.kind else {
            return Ok(None);
        };
        let points = |v: &Val| match v {
            Val::Ptr(_) | Val::Data(Ty::Array(..), _) => true,
            Val::Place(p) => matches!(p.ty, Ty::Array(..)),
            _ => false,
        };
        if !points(&self.lookup(n, a.at)?.0) {
            return Ok(None);
        }
        let mut p = self.pointer(a)?;
        let by = self.single(b)?;
        let mut by = self.convert(by, &INT, b.at)?;
        if op == BinOp::Sub {
            by = self.binary(BinOp::Sub, int(0), by, b.at)?;
        }
        p.offset = Some(match p.offset.take() {
            Some(o) => self.sum(o, by),
            None => by,
        });
        Ok(Some(p))
    }

    // ── Calls ───────────────────────────────────────────────────────────────

    fn call(&mut self, name: &Name, args: &[Expr], at: At) -> Outcome<E> {
        if let Some(f) = self.program.functions.get(name) {
            return self.own(f, args, at);
        }
        self.built_in(name, args, at)
    }

    fn own(&mut self, f: &Function, args: &[Expr], at: At) -> Outcome<E> {
        if args.len() != f.params.len() {
            let (name, n) = (&f.name, f.params.len());
            return fail(at, format!("`{name}` takes {n} values"));
        }
        let mut binds = Vec::new();
        let mut list = Vec::new();
        // What to copy back afterwards.
        let mut back = Vec::new();
        let mut lent: Vec<Root> = Vec::new();
        for (e, (name, ty)) in args.iter().zip(&f.params) {
            match ty {
                Ty::Texture => match self.val(e)? {
                    Val::Pixel(c) => binds.push(Bind::Pixel(c)),
                    _ => return fail(e.at, "expected a texture"),
                },
                Ty::Ptr(to, reads) => {
                    let mut p = self.pointer(e)?;
                    if p.to != **to {
                        let (a, b) = (self.describe(&p.to), self.describe(to));
                        return fail(e.at, format!("expected {b}*, found {a}*"));
                    }
                    if p.fixed && !reads {
                        return fail(e.at, "a constant cannot be handed over to be changed");
                    }
                    if let Of::Data(start) = &p.of {
                        let start = start.clone();
                        let i = p.offset.take().unwrap_or(int(0));
                        let i = self.times(i, self.words(to));
                        binds.push(Bind::Data);
                        list.push(Arg::Value(self.sum(start, i)));
                        continue;
                    }
                    // Only one element is meant if nothing is done with the pointer itself.
                    let whole = f.body.iter().any(|s| walked_in(s, name));
                    if !whole && let Val::Place(one) = self.follow(p.clone(), None, e.at)? {
                        p.of = Of::Place(one, None);
                        p.offset = None;
                    }
                    let Of::Place(place, count) = p.of else {
                        unreachable!("constants are done above");
                    };
                    binds.push(Bind::Var(count));
                    let free = !lent.contains(&place.root);
                    if place.path.is_empty() && free {
                        lent.push(place.root);
                        list.push(Arg::Ref(place.root));
                    } else if count.is_some() && !free {
                        return fail(e.at, "the same array cannot be handed over twice");
                    } else {
                        let mut place = place;
                        for step in &mut place.path {
                            if let Step::Index(i) = step {
                                *i = self.keep(i.clone())?;
                            }
                        }
                        let v = self.variable(place.ty.clone());
                        let now = self.read(place.clone());
                        self.emit(S::Var(v, Some(now)))?;
                        list.push(Arg::Ref(Root::Var(v)));
                        if !reads {
                            back.push((place, v));
                        }
                    }
                    if count.is_some() {
                        list.push(Arg::Value(p.offset.unwrap_or(int(0))));
                    }
                }
                _ => {
                    let v = self.value(e)?;
                    binds.push(Bind::Value);
                    list.push(Arg::Value(self.convert(v, ty, e.at)?));
                }
            }
        }
        let function = self.version(f, binds, false)?;
        let work = self.made[function].work.saturating_mul(self.body.turns);
        self.body.work = self.body.work.saturating_add(work);
        let to = (f.result != Ty::Void).then(|| self.variable(f.result.clone()));
        self.emit(S::Call {
            to,
            function,
            args: list,
        })?;
        for (place, v) in back {
            let new = self.load(Root::Var(v));
            self.emit(S::Store(place, new))?;
        }
        Ok(match to {
            Some(v) => self.load(Root::Var(v)),
            None => E {
                ty: Ty::Void,
                kind: K::Make(Vec::new()),
            },
        })
    }

    fn built_in(&mut self, name: &Name, args: &[Expr], at: At) -> Outcome<E> {
        let count = |n: usize| match args.len() == n {
            true => Ok(()),
            false => fail(at, format!("`{name}` takes {n} values")),
        };
        if let Some(rest) = name.strip_prefix("make_") {
            let ty = match (rest.strip_suffix(['2', '3', '4']), rest.as_bytes().last()) {
                (Some("float"), Some(n)) => Ty::Vec(Base::Float, n - b'0'),
                (Some("int"), Some(n)) => Ty::Vec(Base::Int, n - b'0'),
                (Some("uint"), Some(n)) => Ty::Vec(Base::Uint, n - b'0'),
                _ => return fail(at, format!("unknown function `{name}`")),
            };
            count(self.words(&ty))?;
            return self.listed(&ty, args, at);
        }
        match &**name {
            "_tex2D" | "_tex2DVecN" => {
                count(3)?;
                let Val::Pixel(c) = self.val(&args[0])? else {
                    return fail(at, "expected a texture");
                };
                self.color_only = false;
                let mut place = Vec::new();
                for a in &args[1..] {
                    let v = self.single(a)?;
                    place.push(self.convert(v, &INT, a.at)?);
                }
                let [x, y] = place.try_into().expect("counted above");
                return Ok(E {
                    ty: FLOAT,
                    kind: K::Pixel(c, Box::new([x, y])),
                });
            }
            "APPLY_LUT" => {
                count(4)?;
                let table = match &args[3].kind {
                    ExprKind::Name(n) => self.tables.get(n),
                    _ => None,
                };
                let Some(table) = table.copied() else {
                    return fail(args[3].at, "expected the name of a table");
                };
                let mut color = Vec::new();
                for a in &args[..3] {
                    let v = self.single(a)?;
                    let v = self.convert(v, &FLOAT, a.at)?;
                    color.push(self.keep(v)?);
                }
                let color: [E; 3] = color.try_into().expect("counted above");
                return Ok(E {
                    ty: Ty::Vec(Base::Float, 3),
                    kind: K::Table(table, Box::new(color)),
                });
            }
            "RAND" => {
                count(1)?;
                self.color_only = false;
                let v = self.single(&args[0])?;
                let v = self.convert(v, &Ty::One(Base::Uint), at)?;
                return Ok(math(Fun::Rand, vec![v], FLOAT));
            }
            _ => {}
        }
        let short = name.strip_prefix('_').unwrap_or(name);
        let short = match short {
            "isinf" => short,
            s => s.strip_suffix('f').unwrap_or(s),
        };
        if short == "frexp" {
            count(2)?;
            let x = self.single(&args[0])?;
            let x = self.convert(x, &FLOAT, at)?;
            let x = self.keep(x)?;
            let to = match self.val(&args[1])? {
                Val::Ptr(p) => self.follow(p, None, at)?,
                v => v,
            };
            let Val::Place(to) = to else {
                return fail(at, "the exponent needs a variable to go to");
            };
            let exponent = math(Fun::Exponent, vec![x.clone()], INT);
            let exponent = self.convert(exponent, &to.ty, at)?;
            self.emit(S::Store(to, exponent))?;
            return Ok(math(Fun::Mantissa, vec![x], FLOAT));
        }
        let mut list = Vec::new();
        for a in args {
            list.push(self.value(a)?);
        }
        if matches!(short, "mix" | "lerp") {
            count(3)?;
            let a = list.pop().expect("counted above");
            let [x, y] = <[E; 2]>::try_from(list).expect("counted above");
            let a = self.convert(a, &FLOAT, at)?;
            let x = self.keep(x)?;
            let way = self.binary(BinOp::Sub, y, x.clone(), at)?;
            let way = self.binary(BinOp::Mul, way, a, at)?;
            return self.binary(BinOp::Add, x, way, at);
        }
        if let Some(v) = list.iter().find(|v| !matches!(v.ty, Ty::One(_))) {
            let found = self.describe(&v.ty);
            return fail(at, format!("`{name}` takes numbers, found {found}"));
        }
        // These come for whole numbers, too.
        let highest = list.iter().filter_map(|v| base(&v.ty)).max();
        let common = highest.unwrap_or(Base::Float).max(Base::Int);
        let whole = matches!(short, "abs" | "min" | "max" | "clamp") && common != Base::Float;
        let to = Ty::One(if whole { common } else { Base::Float });
        let mut all = Vec::new();
        for (i, v) in list.into_iter().enumerate() {
            let to = if short == "ldexp" && i == 1 {
                &INT
            } else {
                &to
            };
            all.push(self.convert(v, to, at)?);
        }
        use Fun::*;
        let one = match short {
            "abs" if common == Base::Int => Some(WholeAbs),
            "abs" if whole => return Ok(all.remove(0)),
            "abs" | "fabs" => Some(Abs),
            "log" => Some(Log),
            "log2" => Some(Log2),
            "log10" => Some(Log10),
            "exp" => Some(Exp),
            "exp2" => Some(Exp2),
            "exp10" => Some(Exp10),
            "sqrt" => Some(Sqrt),
            "cbrt" => Some(Cbrt),
            "rsqrt" => Some(Rsqrt),
            "ceil" => Some(Ceil),
            "floor" => Some(Floor),
            "trunc" => Some(Trunc),
            "round" => Some(Round),
            "cos" => Some(Cos),
            "sin" => Some(Sin),
            "cospi" => Some(CosPi),
            "sinpi" => Some(SinPi),
            "tan" => Some(Tan),
            "acos" => Some(Acos),
            "asin" => Some(Asin),
            "atan" => Some(Atan),
            "acosh" => Some(Acosh),
            "asinh" => Some(Asinh),
            "atanh" => Some(Atanh),
            "cosh" => Some(Cosh),
            "sinh" => Some(Sinh),
            "tanh" => Some(Tanh),
            "isinf" => Some(IsInf),
            "isnan" => Some(IsNan),
            "signbit" => Some(SignBit),
            _ => None,
        };
        if let Some(fun) = one {
            count(1)?;
            let ty = match fun {
                IsInf | IsNan | SignBit => BOOL,
                WholeAbs => INT,
                _ => FLOAT,
            };
            return Ok(math(fun, all, ty));
        }
        let (least, most) = match common {
            Base::Int if whole => (WholeMin, WholeMax),
            Base::Uint if whole => (UintMin, UintMax),
            _ => (Min, Max),
        };
        let two = match short {
            "pow" => Some(Pow),
            "copysign" => Some(CopySign),
            "fmax" | "max" => Some(most),
            "fmin" | "min" => Some(least),
            "fmod" => Some(Mod),
            "atan2" => Some(Atan2),
            "ldexp" => Some(Ldexp),
            _ => None,
        };
        if let Some(fun) = two {
            count(2)?;
            return Ok(math(fun, all, to));
        }
        let mut next = |l: &mut Self| -> Outcome<E> {
            let v = all.remove(0);
            l.keep(v)
        };
        match short {
            "saturate" => {
                count(1)?;
                let x = math(Max, vec![all.remove(0), float(0.0)], FLOAT);
                Ok(math(Min, vec![x, float(1.0)], FLOAT))
            }
            "clamp" => {
                count(3)?;
                let high = all.pop().expect("counted above");
                let x = math(most, all, to.clone());
                Ok(math(least, vec![x, high], to))
            }
            "hypot" => {
                count(2)?;
                let (x, y) = (next(self)?, next(self)?);
                let x = self.binary(BinOp::Mul, x.clone(), x, at)?;
                let y = self.binary(BinOp::Mul, y.clone(), y, at)?;
                let sum = self.binary(BinOp::Add, x, y, at)?;
                Ok(math(Sqrt, vec![sum], FLOAT))
            }
            "fdim" => {
                count(2)?;
                let (x, y) = (next(self)?, next(self)?);
                let more = self.binary(BinOp::Gt, x.clone(), y.clone(), at)?;
                let way = self.binary(BinOp::Sub, x, y, at)?;
                let kind = K::Select(Box::new([more, way, float(0.0)]));
                Ok(E { ty: FLOAT, kind })
            }
            "fma" | "mad" => {
                count(3)?;
                let z = all.pop().expect("counted above");
                let [x, y] = <[E; 2]>::try_from(all).expect("counted above");
                let xy = self.binary(BinOp::Mul, x, y, at)?;
                self.binary(BinOp::Add, xy, z, at)
            }
            "fdivide" => {
                count(2)?;
                let [x, y] = <[E; 2]>::try_from(all).expect("counted above");
                self.binary(BinOp::Div, x, y, at)
            }
            "frecip" => {
                count(1)?;
                self.binary(BinOp::Div, float(1.0), all.remove(0), at)
            }
            _ => fail(at, format!("unknown function `{name}`")),
        }
    }
}

enum Item<'a> {
    Tree(&'a Expr),
    Value(E, At),
}
