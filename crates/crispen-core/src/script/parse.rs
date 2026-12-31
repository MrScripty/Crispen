//! From tokens to a syntax tree. Names are looked up later, except those of types.

use std::collections::HashMap;

use super::ScriptError;
use super::source::{At, Name, Tok, Token};

/// Nesting that is still taken, so that a script cannot use up the stack.
const DEEPEST: usize = 200;
const DEEPEST_VALUE: usize = 1000;
/// Elements that one array may have.
const LONGEST: i64 = 1 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Base {
    Bool,
    Int,
    Uint,
    Float,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Void,
    One(Base),
    /// Two to four numbers.
    Vec(Base, u8),
    /// By position in [`Program::structs`].
    Struct(usize),
    Array(Box<Ty>, usize),
    /// Whether what it points to stays as it is.
    Ptr(Box<Ty>, bool),
    Texture,
}

pub const INT: Ty = Ty::One(Base::Int);
pub const FLOAT: Ty = Ty::One(Base::Float);
pub const BOOL: Ty = Ty::One(Base::Bool);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    Flip,
    Deref,
    Addr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Xor,
    /// These two leave out the second operand if the first settles the result.
    Both,
    Either,
}

impl BinOp {
    pub fn compares(self) -> bool {
        use BinOp::*;
        matches!(self, Lt | Gt | Le | Ge | Eq | Ne)
    }
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub at: At,
    pub kind: ExprKind,
    /// Levels below this one.
    deep: usize,
}

impl Expr {
    fn new(at: At, kind: ExprKind) -> Outcome<Self> {
        use ExprKind::*;
        let list = |l: &[Expr]| l.iter().map(|e| e.deep).max().unwrap_or(0);
        let below = match &kind {
            Int(_) | Uint(_) | Float(_) | Name(_) => 0,
            Unary(_, a) | Step(_, _, a) | Member(a, _) | Cast(_, a) => a.deep,
            Binary(_, a, b) | Assign(_, a, b) | Index(a, b) | Comma(a, b) => a.deep.max(b.deep),
            Cond(a, b, c) => a.deep.max(b.deep).max(c.deep),
            Call(_, l) | List(l) | Make(_, l) => list(l),
        };
        if below >= DEEPEST_VALUE {
            return Err((at, "this value has too many parts".into()));
        }
        let deep = below + 1;
        Ok(Self { at, kind, deep })
    }
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Int(i32),
    Uint(u32),
    Float(f32),
    Name(Name),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Assign(Option<BinOp>, Box<Expr>, Box<Expr>),
    /// `++` and `--`, and whether the value is that from before.
    Step(i32, bool, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(Name, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Member(Box<Expr>, Name),
    Cast(Ty, Box<Expr>),
    List(Vec<Expr>),
    /// A type in parentheses in front of a list.
    Make(Ty, Vec<Expr>),
    Comma(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub struct Decl {
    pub at: At,
    pub name: Name,
    pub ty: Ty,
    pub constant: bool,
    pub init: Option<Expr>,
}

#[derive(Debug, Clone)]
pub struct Case {
    /// `None` stands for `default`.
    pub labels: Vec<Option<Expr>>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Decl(Decl),
    Expr(Expr),
    If(Expr, Box<Stmt>, Option<Box<Stmt>>),
    For {
        first: Vec<Stmt>,
        test: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    Do(Box<Stmt>, Expr),
    Switch(Expr, Vec<Case>),
    Break(At),
    Continue(At),
    Return(At, Option<Expr>),
    Block(Vec<Stmt>),
}

#[derive(Debug, Clone)]
pub struct Struct {
    pub name: Name,
    pub fields: Vec<(Name, Ty)>,
}

#[derive(Debug)]
pub struct Function {
    pub at: At,
    pub name: Name,
    pub result: Ty,
    pub params: Vec<(Name, Ty)>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Default)]
pub struct Program {
    pub structs: Vec<Struct>,
    pub globals: Vec<Decl>,
    pub functions: HashMap<Name, Function>,
    /// Names with a value that is known here, such as those of an `enum`.
    pub numbers: HashMap<Name, i32>,
}

type Outcome<T> = Result<T, (At, String)>;

struct Parser {
    tokens: Vec<Token>,
    next: usize,
    depth: usize,
    types: HashMap<Name, Ty>,
    program: Program,
    /// Names of constants inside functions, which may stand for something else elsewhere.
    local: Vec<(Name, Option<i32>)>,
}

pub fn parse(
    tokens: Vec<Token>,
    options: &[(Name, i32)],
    names: &[String],
) -> Result<Program, ScriptError> {
    let mut p = Parser {
        tokens,
        next: 0,
        depth: 0,
        types: HashMap::new(),
        program: Program::default(),
        local: Vec::new(),
    };
    p.program.numbers.extend(options.iter().cloned());
    let done = p.file();
    done.map_err(|(at, message)| ScriptError::new(names, at, message))?;
    Ok(p.program)
}

/// Built-in types by name.
fn builtin(name: &str) -> Option<Ty> {
    use Base::*;
    let (base, count) = match name.as_bytes().last()? {
        n @ b'2'..=b'4' => (&name[..name.len() - 1], n - b'0'),
        _ => (name, 1),
    };
    let base = match base {
        "bool" if count == 1 => Bool,
        "char" | "short" | "long" if count == 1 => Int,
        "int" => Int,
        "uint" => Uint,
        "uchar" | "ushort" | "ulong" | "size_t" if count == 1 => Uint,
        "float" => Float,
        "double" | "half" if count == 1 => Float,
        "void" => return (count == 1).then_some(Ty::Void),
        "__TEXTURE__" | "__TEXTURE2D__" => return (count == 1).then_some(Ty::Texture),
        _ => return None,
    };
    Some(match count {
        1 => Ty::One(base),
        n => Ty::Vec(base, n),
    })
}

const QUALIFIERS: [&str; 14] = [
    "__DEVICE__",
    "__CONSTANT__",
    "__CONSTANTREF__",
    "__PRIVATE__",
    "__PRIVATEREF__",
    "__THREAD__",
    "__GLOBAL__",
    "const",
    "static",
    "inline",
    "volatile",
    "restrict",
    "register",
    "extern",
];

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.next].0
    }

    fn ahead(&self, n: usize) -> &Tok {
        let last = self.tokens.len() - 1;
        &self.tokens[(self.next + n).min(last)].0
    }

    fn at(&self) -> At {
        self.tokens[self.next].1
    }

    fn take(&mut self) -> Tok {
        let t = self.peek().clone();
        if t != Tok::End {
            self.next += 1;
        }
        t
    }

    fn sign(&mut self, s: &'static str) -> bool {
        let found = *self.peek() == Tok::Sign(s);
        self.next += found as usize;
        found
    }

    fn need(&mut self, s: &'static str) -> Outcome<()> {
        match self.sign(s) {
            true => Ok(()),
            false => self.unexpected(&format!("`{s}`")),
        }
    }

    fn unexpected<T>(&self, wanted: &str) -> Outcome<T> {
        let found = match self.peek() {
            Tok::Name(n) => format!("`{n}`"),
            Tok::Int(v) => v.to_string(),
            Tok::Uint(v) => v.to_string(),
            Tok::Float(v) => v.to_string(),
            Tok::Sign(s) => format!("`{s}`"),
            Tok::End => "the end".into(),
        };
        Err((self.at(), format!("expected {wanted}, found {found}")))
    }

    fn fail<T>(&self, message: impl Into<String>) -> Outcome<T> {
        Err((self.at(), message.into()))
    }

    fn name(&mut self) -> Outcome<Name> {
        match self.peek().clone() {
            Tok::Name(n) => {
                self.next += 1;
                Ok(n)
            }
            _ => self.unexpected("a name"),
        }
    }

    fn word(&mut self, w: &str) -> bool {
        let found = matches!(self.peek(), Tok::Name(n) if **n == *w);
        self.next += found as usize;
        found
    }

    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> Outcome<T>) -> Outcome<T> {
        self.depth += 1;
        if self.depth > DEEPEST {
            return self.fail("this is nested too deeply");
        }
        let done = f(self);
        self.depth -= 1;
        done
    }

    /// Whether a type starts `n` tokens ahead.
    fn type_ahead(&self, n: usize) -> bool {
        match self.ahead(n) {
            Tok::Name(w) => {
                QUALIFIERS.contains(&&**w)
                    || ["unsigned", "signed", "struct"].contains(&&**w)
                    || self.types.contains_key(w)
                    || builtin(w).is_some()
            }
            _ => false,
        }
    }

    /// A type without what belongs to a name, and whether it is constant.
    fn base_type(&mut self) -> Outcome<(Ty, bool)> {
        let mut constant = false;
        let mut found = None;
        loop {
            let Tok::Name(w) = self.peek().clone() else {
                break;
            };
            if QUALIFIERS.contains(&&*w) {
                constant |= matches!(&*w, "const" | "__CONSTANT__" | "__CONSTANTREF__");
            } else if found.is_some() {
                // As in `unsigned int`.
                let more = matches!(&*w, "int" | "long" | "short" | "char");
                if !(more && matches!(found, Some(Ty::One(Base::Int | Base::Uint)))) {
                    break;
                }
            } else {
                found = Some(match &*w {
                    "unsigned" => Ty::One(Base::Uint),
                    "signed" => INT,
                    "struct" => {
                        self.next += 1;
                        let name = self.peek().clone();
                        match name {
                            Tok::Name(n) if self.types.contains_key(&n) => self.types[&n].clone(),
                            _ => return self.unexpected("the name of a struct"),
                        }
                    }
                    _ => match self.types.get(&w).cloned().or_else(|| builtin(&w)) {
                        Some(t) => t,
                        None => break,
                    },
                });
            }
            self.next += 1;
        }
        match found {
            Some(t) => Ok((t, constant)),
            None => self.unexpected("a type"),
        }
    }

    fn stars(&mut self, mut ty: Ty, constant: bool) -> Outcome<Ty> {
        while self.sign("*") || self.sign("&") {
            if matches!(ty, Ty::Ptr(..)) {
                return self.fail("pointers to pointers are not supported");
            }
            ty = Ty::Ptr(Box::new(ty), constant);
            while self.word("const") || self.word("restrict") {}
        }
        Ok(ty)
    }

    /// Sizes in brackets. One that is left out is 0 here.
    fn sizes(&mut self, ty: Ty) -> Outcome<Ty> {
        let mut sizes = Vec::new();
        while self.sign("[") {
            if self.sign("]") {
                sizes.push(0);
                continue;
            }
            let at = self.at();
            let size = self.ternary()?;
            self.need("]")?;
            match self.number(&size) {
                Some(n) if (1..=LONGEST).contains(&(n as i64)) => sizes.push(n as usize),
                Some(n) => return Err((at, format!("an array cannot have {n} elements"))),
                None => return Err((at, "the size of an array has to be a fixed number".into())),
            }
        }
        let array = |ty, n: usize| Ty::Array(Box::new(ty), n);
        Ok(sizes.into_iter().rev().fold(ty, array))
    }

    /// The value of a whole number that is known now.
    fn number(&self, e: &Expr) -> Option<i32> {
        use BinOp::*;
        match &e.kind {
            ExprKind::Int(v) => Some(*v),
            ExprKind::Uint(v) => i32::try_from(*v).ok(),
            ExprKind::Name(n) => match self.local.iter().rev().find(|l| l.0 == *n) {
                Some(l) => l.1,
                None => self.program.numbers.get(n).copied(),
            },
            ExprKind::Unary(UnOp::Neg, a) => self.number(a)?.checked_neg(),
            ExprKind::Cast(INT, a) => self.number(a),
            ExprKind::Binary(op, a, b) => {
                let (a, b) = (self.number(a)?, self.number(b)?);
                match op {
                    Add => a.checked_add(b),
                    Sub => a.checked_sub(b),
                    Mul => a.checked_mul(b),
                    Div => a.checked_div(b),
                    Rem => a.checked_rem(b),
                    Shl => a.checked_shl(b.try_into().ok()?),
                    Shr => a.checked_shr(b.try_into().ok()?),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    // ── Files ───────────────────────────────────────────────────────────────

    fn file(&mut self) -> Outcome<()> {
        while *self.peek() != Tok::End {
            if self.sign(";") {
                continue;
            }
            if self.word("typedef") {
                let ty = match self.peek() {
                    Tok::Name(w) if &**w == "struct" => self.structure()?,
                    Tok::Name(w) if &**w == "enum" => self.enumeration()?,
                    _ => {
                        let (ty, constant) = self.base_type()?;
                        self.stars(ty, constant)?
                    }
                };
                let name = self.name()?;
                let ty = self.sizes(ty)?;
                if let Ty::Struct(i) = ty {
                    self.program.structs[i].name = name.clone();
                }
                self.types.insert(name, ty);
                self.need(";")?;
                continue;
            }
            let list = |t: &Tok| *t == Tok::Sign("{");
            let word = matches!(self.peek(), Tok::Name(w) if &**w == "struct" || &**w == "enum");
            if word && (list(self.ahead(1)) || list(self.ahead(2))) {
                match self.peek() {
                    Tok::Name(w) if &**w == "enum" => self.enumeration()?,
                    _ => self.structure()?,
                };
                self.need(";")?;
                continue;
            }
            self.outer()?;
        }
        Ok(())
    }

    fn structure(&mut self) -> Outcome<Ty> {
        self.next += 1;
        let tag = match self.peek() {
            Tok::Name(_) => Some(self.name()?),
            _ => None,
        };
        if let Some(t) = tag.iter().find_map(|t| self.types.get(t))
            && *self.peek() != Tok::Sign("{")
        {
            return Ok(t.clone());
        }
        self.need("{")?;
        let mut fields: Vec<(Name, Ty)> = Vec::new();
        while !self.sign("}") {
            let (base, constant) = self.base_type()?;
            loop {
                let at = self.at();
                let ty = self.stars(base.clone(), constant)?;
                let name = self.name()?;
                let ty = self.sizes(ty)?;
                if matches!(ty, Ty::Ptr(..) | Ty::Void | Ty::Texture) {
                    return Err((at, "a struct can only hold numbers and structs".into()));
                }
                if has_open_size(&ty) {
                    return Err((at, "an array in a struct needs its size".into()));
                }
                fields.push((name, ty));
                if !self.sign(",") {
                    break;
                }
            }
            self.need(";")?;
        }
        if fields.is_empty() {
            return self.fail("a struct needs something to hold");
        }
        let ty = Ty::Struct(self.program.structs.len());
        let name = tag.clone().unwrap_or_else(|| "struct".into());
        self.program.structs.push(Struct { name, fields });
        if let Some(t) = tag {
            self.types.insert(t, ty.clone());
        }
        Ok(ty)
    }

    fn enumeration(&mut self) -> Outcome<Ty> {
        self.next += 1;
        if let Tok::Name(_) = self.peek() {
            let tag = self.name()?;
            self.types.insert(tag, INT);
        }
        self.need("{")?;
        let mut value = 0i32;
        while !self.sign("}") {
            let name = self.name()?;
            if self.sign("=") {
                let e = self.ternary()?;
                value = match self.number(&e) {
                    Some(v) => v,
                    None => return self.fail("the value of a name has to be a fixed number"),
                };
            }
            self.program.numbers.insert(name, value);
            value = value.wrapping_add(1);
            if !self.sign(",") {
                self.need("}")?;
                break;
            }
        }
        Ok(INT)
    }

    /// A function or constants.
    fn outer(&mut self) -> Outcome<()> {
        let (base, constant) = self.base_type()?;
        let at = self.at();
        let ty = self.stars(base.clone(), constant)?;
        let name = self.name()?;
        if !self.sign("(") {
            for d in self.declared(base, constant, ty, name, at)? {
                if !d.constant {
                    let why = format!("`{}` has to be __CONSTANT__ to stand here", d.name);
                    return Err((d.at, why));
                }
                if let Some(v) = d.init.as_ref().and_then(|e| self.number(e))
                    && matches!(d.ty, Ty::One(Base::Int | Base::Uint))
                {
                    self.program.numbers.insert(d.name.clone(), v);
                }
                self.program.globals.push(d);
            }
            return Ok(());
        }
        let mut params = Vec::new();
        if self.word("void") {
            self.need(")")?;
        } else if !self.sign(")") {
            loop {
                let (base, constant) = self.base_type()?;
                let ty = self.stars(base, constant)?;
                let name = match self.peek() {
                    Tok::Name(_) => self.name()?,
                    _ => "".into(),
                };
                let open = self.at();
                // An array is handed over as a pointer to its first element.
                let ty = match self.sizes(ty)? {
                    Ty::Array(of, _) => Ty::Ptr(of, constant),
                    t => t,
                };
                if ty == Ty::Void {
                    return Err((open, "a value cannot be void".into()));
                }
                params.push((name, ty));
                if !self.sign(",") {
                    break;
                }
            }
            self.need(")")?;
        }
        if self.sign(";") {
            return Ok(());
        }
        if matches!(ty, Ty::Ptr(..)) {
            return Err((at, "functions cannot return pointers".into()));
        }
        if self.program.functions.contains_key(&name) {
            return Err((at, format!("the function `{name}` is defined twice")));
        }
        self.need("{")?;
        let hidden = params.iter().map(|p| (p.0.clone(), None));
        self.local.extend(hidden);
        let body = self.block()?;
        self.local.clear();
        let function = Function {
            at,
            name: name.clone(),
            result: ty,
            params,
            body,
        };
        self.program.functions.insert(name, function);
        Ok(())
    }

    /// The rest of a declaration whose first name was read.
    fn declared(
        &mut self,
        base: Ty,
        constant: bool,
        mut ty: Ty,
        mut name: Name,
        mut at: At,
    ) -> Outcome<Vec<Decl>> {
        let mut all = Vec::new();
        loop {
            ty = self.sizes(ty)?;
            let mut init = None;
            if self.sign("=") {
                init = Some(self.initial()?);
            }
            // A size that was left out is that of the list.
            if let Ty::Array(_, n @ 0) = &mut ty {
                match init.as_ref().map(|i: &Expr| &i.kind) {
                    Some(ExprKind::List(l)) if !l.is_empty() => *n = l.len(),
                    _ => return Err((at, format!("the array `{name}` needs a size"))),
                }
            }
            if has_open_size(&ty) || ty == Ty::Void || ty == Ty::Texture {
                return Err((at, format!("`{name}` cannot be of this type")));
            }
            // A pointer to something constant can still be set itself.
            let constant = constant && !matches!(ty, Ty::Ptr(..));
            all.push(Decl {
                at,
                name,
                ty,
                constant,
                init,
            });
            if !self.sign(",") {
                break;
            }
            at = self.at();
            ty = self.stars(base.clone(), constant)?;
            name = self.name()?;
        }
        self.need(";")?;
        Ok(all)
    }

    fn initial(&mut self) -> Outcome<Expr> {
        let at = self.at();
        if self.sign("{") {
            let kind = ExprKind::List(self.list()?);
            return Expr::new(at, kind);
        }
        self.assignment()
    }

    /// The rest of a list in braces.
    fn list(&mut self) -> Outcome<Vec<Expr>> {
        self.deeper(|p| {
            let mut all = Vec::new();
            while !p.sign("}") {
                all.push(p.initial()?);
                if !p.sign(",") {
                    p.need("}")?;
                    break;
                }
            }
            Ok(all)
        })
    }

    // ── Statements ──────────────────────────────────────────────────────────

    /// The rest of a block.
    fn block(&mut self) -> Outcome<Vec<Stmt>> {
        let outer = self.local.len();
        let mut all = Vec::new();
        while !self.sign("}") {
            if *self.peek() == Tok::End {
                return self.unexpected("`}`");
            }
            self.statement(&mut all)?;
        }
        self.local.truncate(outer);
        Ok(all)
    }

    fn one(&mut self) -> Outcome<Stmt> {
        let mut all = Vec::new();
        self.deeper(|p| p.statement(&mut all))?;
        Ok(match all.len() {
            1 => all.remove(0),
            _ => Stmt::Block(all),
        })
    }

    fn declaration(&mut self, out: &mut Vec<Stmt>) -> Outcome<()> {
        let (base, constant) = self.base_type()?;
        let at = self.at();
        let ty = self.stars(base.clone(), constant)?;
        let name = self.name()?;
        for d in self.declared(base, constant, ty, name, at)? {
            let whole = d.constant && matches!(d.ty, Ty::One(Base::Int | Base::Uint));
            let value = d.init.as_ref().filter(|_| whole);
            let value = value.and_then(|e| self.number(e));
            self.local.push((d.name.clone(), value));
            out.push(Stmt::Decl(d));
        }
        Ok(())
    }

    fn statement(&mut self, out: &mut Vec<Stmt>) -> Outcome<()> {
        let at = self.at();
        if self.sign(";") {
            return Ok(());
        }
        if self.sign("{") {
            let block = self.deeper(Self::block)?;
            out.push(Stmt::Block(block));
            return Ok(());
        }
        // A name of a type in front of another name.
        let called = *self.ahead(1) == Tok::Sign("(");
        if self.type_ahead(0) && !called {
            return self.declaration(out);
        }
        let word = match self.peek() {
            Tok::Name(w) => w.clone(),
            _ => "".into(),
        };
        let keyword = [
            "if", "for", "while", "do", "switch", "break", "continue", "return", "goto", "else",
            "case", "default",
        ];
        if !keyword.contains(&&*word) {
            let e = self.expression()?;
            self.need(";")?;
            out.push(Stmt::Expr(e));
            return Ok(());
        }
        self.next += 1;
        let done = match &*word {
            "if" => {
                self.need("(")?;
                let test = self.expression()?;
                self.need(")")?;
                let yes = self.one()?;
                let no = match self.word("else") {
                    true => Some(Box::new(self.one()?)),
                    false => None,
                };
                Stmt::If(test, Box::new(yes), no)
            }
            "for" => {
                self.need("(")?;
                let outer = self.local.len();
                let mut first = Vec::new();
                if !self.sign(";") {
                    if self.type_ahead(0) {
                        self.declaration(&mut first)?;
                    } else {
                        first.push(Stmt::Expr(self.expression()?));
                        self.need(";")?;
                    }
                }
                let test = match self.sign(";") {
                    true => None,
                    false => {
                        let e = self.expression()?;
                        self.need(";")?;
                        Some(e)
                    }
                };
                let step = match self.sign(")") {
                    true => None,
                    false => {
                        let e = self.expression()?;
                        self.need(")")?;
                        Some(e)
                    }
                };
                let body = Box::new(self.one()?);
                self.local.truncate(outer);
                Stmt::For {
                    first,
                    test,
                    step,
                    body,
                }
            }
            "while" => {
                self.need("(")?;
                let test = Some(self.expression()?);
                self.need(")")?;
                Stmt::For {
                    first: Vec::new(),
                    test,
                    step: None,
                    body: Box::new(self.one()?),
                }
            }
            "do" => {
                let body = self.one()?;
                if !self.word("while") {
                    return self.unexpected("`while`");
                }
                self.need("(")?;
                let test = self.expression()?;
                self.need(")")?;
                self.need(";")?;
                Stmt::Do(Box::new(body), test)
            }
            "switch" => {
                self.need("(")?;
                let of = self.expression()?;
                self.need(")")?;
                self.need("{")?;
                let outer = self.local.len();
                let mut cases: Vec<Case> = Vec::new();
                while !self.sign("}") {
                    let at = self.at();
                    let label = if self.word("case") {
                        let e = self.ternary()?;
                        self.need(":")?;
                        Some(e)
                    } else if self.word("default") {
                        if cases.iter().any(|c| c.labels.iter().any(Option::is_none)) {
                            return Err((at, "`default` is there twice".into()));
                        }
                        self.need(":")?;
                        None
                    } else if let Some(c) = cases.last_mut() {
                        let mut body = std::mem::take(&mut c.body);
                        self.deeper(|p| p.statement(&mut body))?;
                        cases.last_mut().expect("just seen").body = body;
                        continue;
                    } else {
                        return self.unexpected("`case`");
                    };
                    match cases.last_mut().filter(|c| c.body.is_empty()) {
                        Some(c) => c.labels.push(label),
                        None => cases.push(Case {
                            labels: vec![label],
                            body: Vec::new(),
                        }),
                    }
                }
                self.local.truncate(outer);
                Stmt::Switch(of, cases)
            }
            "break" | "continue" => {
                self.need(";")?;
                match &*word {
                    "break" => Stmt::Break(at),
                    _ => Stmt::Continue(at),
                }
            }
            "return" => {
                let value = match *self.peek() == Tok::Sign(";") {
                    true => None,
                    false => Some(self.expression()?),
                };
                self.need(";")?;
                Stmt::Return(at, value)
            }
            w => return Err((at, format!("`{w}` cannot stand here"))),
        };
        out.push(done);
        Ok(())
    }

    // ── Expressions ─────────────────────────────────────────────────────────

    fn expression(&mut self) -> Outcome<Expr> {
        let mut e = self.assignment()?;
        while *self.peek() == Tok::Sign(",") {
            let at = self.at();
            self.next += 1;
            let kind = ExprKind::Comma(Box::new(e), Box::new(self.assignment()?));
            e = Expr::new(at, kind)?;
        }
        Ok(e)
    }

    fn assignment(&mut self) -> Outcome<Expr> {
        use BinOp::*;
        self.deeper(|p| {
            let to = p.ternary()?;
            let at = p.at();
            let op = match p.peek() {
                Tok::Sign("=") => None,
                Tok::Sign("+=") => Some(Add),
                Tok::Sign("-=") => Some(Sub),
                Tok::Sign("*=") => Some(Mul),
                Tok::Sign("/=") => Some(Div),
                Tok::Sign("%=") => Some(Rem),
                Tok::Sign("<<=") => Some(Shl),
                Tok::Sign(">>=") => Some(Shr),
                Tok::Sign("&=") => Some(And),
                Tok::Sign("|=") => Some(Or),
                Tok::Sign("^=") => Some(Xor),
                _ => return Ok(to),
            };
            p.next += 1;
            let kind = ExprKind::Assign(op, Box::new(to), Box::new(p.assignment()?));
            Expr::new(at, kind)
        })
    }

    fn ternary(&mut self) -> Outcome<Expr> {
        let test = self.binary(0)?;
        let at = self.at();
        if !self.sign("?") {
            return Ok(test);
        }
        self.deeper(|p| {
            let yes = p.expression()?;
            p.need(":")?;
            let no = p.ternary()?;
            let kind = ExprKind::Cond(Box::new(test), Box::new(yes), Box::new(no));
            Expr::new(at, kind)
        })
    }

    fn binary(&mut self, least: u8) -> Outcome<Expr> {
        use BinOp::*;
        let mut a = self.unary()?;
        loop {
            let Tok::Sign(sign) = *self.peek() else {
                return Ok(a);
            };
            let (op, rank) = match sign {
                "||" => (Either, 1),
                "&&" => (Both, 2),
                "|" => (Or, 3),
                "^" => (Xor, 4),
                "&" => (And, 5),
                "==" => (Eq, 6),
                "!=" => (Ne, 6),
                "<" => (Lt, 7),
                ">" => (Gt, 7),
                "<=" => (Le, 7),
                ">=" => (Ge, 7),
                "<<" => (Shl, 8),
                ">>" => (Shr, 8),
                "+" => (Add, 9),
                "-" => (Sub, 9),
                "*" => (Mul, 10),
                "/" => (Div, 10),
                "%" => (Rem, 10),
                _ => return Ok(a),
            };
            if rank <= least {
                return Ok(a);
            }
            let at = self.at();
            self.next += 1;
            let b = self.deeper(|p| p.binary(rank))?;
            let kind = ExprKind::Binary(op, Box::new(a), Box::new(b));
            a = Expr::new(at, kind)?;
        }
    }

    fn unary(&mut self) -> Outcome<Expr> {
        self.deeper(|p| {
            let at = p.at();
            let op = match p.peek() {
                Tok::Sign("-") => UnOp::Neg,
                Tok::Sign("!") => UnOp::Not,
                Tok::Sign("~") => UnOp::Flip,
                Tok::Sign("*") => UnOp::Deref,
                Tok::Sign("&") => UnOp::Addr,
                Tok::Sign("+") => {
                    p.next += 1;
                    return p.unary();
                }
                Tok::Sign(s @ ("++" | "--")) => {
                    let by = if *s == "++" { 1 } else { -1 };
                    p.next += 1;
                    let kind = ExprKind::Step(by, false, Box::new(p.unary()?));
                    return Expr::new(at, kind);
                }
                Tok::Sign("(") if p.type_ahead(1) && *p.ahead(2) != Tok::Sign("(") => {
                    p.next += 1;
                    let (ty, constant) = p.base_type()?;
                    let ty = p.stars(ty, constant)?;
                    let ty = p.sizes(ty)?;
                    p.need(")")?;
                    if p.sign("{") {
                        let kind = ExprKind::Make(ty, p.list()?);
                        return p.after(Expr::new(at, kind)?);
                    }
                    let kind = ExprKind::Cast(ty, Box::new(p.unary()?));
                    return Expr::new(at, kind);
                }
                _ => return p.primary(),
            };
            p.next += 1;
            let kind = ExprKind::Unary(op, Box::new(p.unary()?));
            Expr::new(at, kind)
        })
    }

    fn primary(&mut self) -> Outcome<Expr> {
        let at = self.at();
        let kind = match self.take() {
            Tok::Int(v) => ExprKind::Int(v),
            Tok::Uint(v) => ExprKind::Uint(v),
            Tok::Float(v) => ExprKind::Float(v),
            Tok::Sign("(") => {
                let e = self.expression()?;
                self.need(")")?;
                return self.after(e);
            }
            Tok::Name(n) if self.sign("(") => {
                let mut args = Vec::new();
                if !self.sign(")") {
                    loop {
                        args.push(self.assignment()?);
                        if !self.sign(",") {
                            break;
                        }
                    }
                    self.need(")")?;
                }
                // As C++ writes a cast.
                match self.types.get(&n).cloned().or_else(|| builtin(&n)) {
                    Some(ty @ Ty::One(_)) if args.len() == 1 => {
                        ExprKind::Cast(ty, Box::new(args.remove(0)))
                    }
                    Some(ty) => ExprKind::Make(ty, args),
                    None => ExprKind::Call(n, args),
                }
            }
            Tok::Name(n) => ExprKind::Name(n),
            _ => {
                self.next = self
                    .next
                    .saturating_sub((*self.peek() != Tok::End) as usize);
                return self.unexpected("a value");
            }
        };
        self.after(Expr::new(at, kind)?)
    }

    /// What may follow a value.
    fn after(&mut self, mut e: Expr) -> Outcome<Expr> {
        loop {
            let at = self.at();
            let kind = if self.sign("[") {
                let i = self.expression()?;
                self.need("]")?;
                ExprKind::Index(Box::new(e), Box::new(i))
            } else if self.sign(".") {
                ExprKind::Member(Box::new(e), self.name()?)
            } else if self.sign("->") {
                let kind = ExprKind::Unary(UnOp::Deref, Box::new(e));
                ExprKind::Member(Box::new(Expr::new(at, kind)?), self.name()?)
            } else if self.sign("++") {
                ExprKind::Step(1, true, Box::new(e))
            } else if self.sign("--") {
                ExprKind::Step(-1, true, Box::new(e))
            } else {
                return Ok(e);
            };
            e = Expr::new(at, kind)?;
        }
    }
}

fn has_open_size(ty: &Ty) -> bool {
    match ty {
        Ty::Array(of, n) => *n == 0 || has_open_size(of),
        _ => false,
    }
}
