//! From files to tokens: comments, macros, `#include`, and the statements that describe
//! controls and tables, which are not C.

use std::collections::HashMap;
use std::rc::Rc;

use serde_json::{Value, json};

use super::ScriptError;
use crate::grade::{ParamInfo, ParamKind};

/// Tokens that a script may grow to, so that macros cannot fill the memory.
const MOST_TOKENS: usize = 1 << 21;
const DEEPEST: usize = 64;

/// A line of one of the files, by its position in [`Read::names`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct At {
    pub file: u16,
    pub line: u32,
}

pub type Name = Rc<str>;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Name(Name),
    Int(i32),
    Uint(u32),
    Float(f32),
    Sign(&'static str),
    End,
}

pub type Token = (Tok, At);

/// A table as it was written down: a path, or the text of a `.cube` file.
pub enum TableText {
    File(String),
    Inline(String),
}

/// What reading a script gives.
#[derive(Default)]
pub struct Read {
    pub names: Vec<String>,
    pub tokens: Vec<Token>,
    pub params: Vec<ParamInfo>,
    /// Names that a script gives to the entries of its menus.
    pub options: Vec<(Name, i32)>,
    pub tables: Vec<(Name, TableText, At)>,
    pub straight: bool,
}

#[derive(Clone)]
struct Macro {
    /// `None` for one that takes no parentheses.
    takes: Option<Vec<Name>>,
    body: Vec<Token>,
}

type Outcome<T> = Result<T, ScriptError>;

/// Gives the text of a file by its path from the script.
pub type Loader<'a> = dyn FnMut(&str) -> Result<String, String> + 'a;

struct Reader<'a> {
    load: &'a mut Loader<'a>,
    macros: HashMap<Name, Macro>,
    read: Read,
    /// Tokens whose macros are still to be replaced.
    waiting: Vec<Token>,
    used: usize,
}

/// Read a script and all that it includes.
pub fn read<'a>(name: &str, text: &str, load: &'a mut Loader<'a>) -> Outcome<Read> {
    let mut r = Reader {
        load,
        macros: HashMap::new(),
        read: Read::default(),
        waiting: Vec::new(),
        used: 0,
    };
    // Of the three kinds of devices, this one's dialect is plain C.
    for (name, value) in [
        ("__RESOLVE_VER_MAJOR__", 20),
        ("__RESOLVE_VER_MINOR__", 0),
        ("DEVICE_IS_CUDA", 1),
    ] {
        let body = vec![(Tok::Int(value), At::default())];
        r.macros.insert(name.into(), Macro { takes: None, body });
    }
    r.file(name, "", text, 0)?;
    r.flush()?;
    let end = r.read.tokens.last().map_or(At::default(), |t| t.1);
    r.read.tokens.push((Tok::End, end));
    Ok(r.read)
}

/// `path` as seen from `folder`, without needless steps up and down.
pub fn join(folder: &str, path: &str) -> String {
    let path = path.replace('\\', "/");
    let whole = path.starts_with('/') || path.get(1..3) == Some(":/");
    let full = match whole || folder.is_empty() {
        true => path,
        false => format!("{folder}/{path}"),
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in full.split('/') {
        match part {
            "." => {}
            "" if !parts.is_empty() => {}
            ".." if parts.last().is_some_and(|p| *p != ".." && !p.is_empty()) => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// Replace comments by spaces and join continued lines. Every line stays where it was.
fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().filter(|c| *c != '\r').peekable();
    let mut lost = 0;
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('\\', Some('\n')) => {
                chars.next();
                lost += 1;
            }
            ('\n', _) => {
                quoted = false;
                (0..=lost).for_each(|_| out.push('\n'));
                lost = 0;
            }
            ('"', _) => {
                quoted = !quoted;
                out.push(c);
            }
            ('/', Some('/')) if !quoted => {
                while chars.peek().is_some_and(|c| *c != '\n') {
                    chars.next();
                }
            }
            ('/', Some('*')) if !quoted => {
                chars.next();
                let mut last = ' ';
                for c in chars.by_ref() {
                    if (last, c) == ('*', '/') {
                        break;
                    }
                    if c == '\n' {
                        lost += 1;
                    }
                    last = c;
                }
                out.push(' ');
            }
            _ => out.push(c),
        }
    }
    out
}

const SIGNS: [&str; 45] = [
    "<<=", ">>=", "...", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "##", "+", "-", "*", "/", "%", "<", ">", "=", "!",
    "&", "|", "^", "~", "?", ":", ";", ",", ".", "(", ")", "[", "]",
];

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn number(word: &str) -> Option<Tok> {
    let lower = word.to_ascii_lowercase();
    if let Some(hex) = lower.strip_prefix("0x") {
        let digits = hex.trim_end_matches(['u', 'l']);
        let v = u32::from_str_radix(digits, 16).ok()?;
        return Some(match i32::try_from(v) {
            Ok(i) if !hex.contains('u') => Tok::Int(i),
            _ => Tok::Uint(v),
        });
    }
    if lower.contains(['.', 'e']) || lower.ends_with('f') {
        let digits = lower.strip_suffix(['f', 'l']).unwrap_or(&lower);
        let v: f32 = digits.parse().ok()?;
        return v.is_finite().then_some(Tok::Float(v));
    }
    let digits = lower.trim_end_matches(['u', 'l']);
    let eight = digits.len() > 1 && digits.starts_with('0');
    let v = u32::from_str_radix(digits, if eight { 8 } else { 10 }).ok()?;
    Some(match i32::try_from(v) {
        Ok(i) if !lower.contains('u') => Tok::Int(i),
        _ => Tok::Uint(v),
    })
}

impl Reader<'_> {
    fn error(&self, at: At, message: impl Into<String>) -> ScriptError {
        let file = self.read.names.get(at.file as usize);
        ScriptError {
            file: file.cloned().unwrap_or_default(),
            line: at.line,
            message: message.into(),
        }
    }

    fn lex(&self, line: &str, at: At) -> Outcome<Vec<Token>> {
        let mut out = Vec::new();
        let mut rest = line.trim_start();
        while let Some(c) = rest.chars().next() {
            let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
            let (tok, len) = if digit(Some(c)) || (c == '.' && digit(rest.chars().nth(1))) {
                let hex = rest.starts_with("0x") || rest.starts_with("0X");
                let mut last = ' ';
                let end = rest.find(|c: char| {
                    let sign = !hex && matches!(last, 'e' | 'E') && matches!(c, '+' | '-');
                    last = c;
                    !(is_word(c) || c == '.' || sign)
                });
                let word = &rest[..end.unwrap_or(rest.len())];
                let bad = || self.error(at, format!("`{word}` is not a number"));
                (number(word).ok_or_else(bad)?, word.len())
            } else if is_word(c) {
                let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
                (Tok::Name(rest[..end].into()), end)
            } else if c == '{' || c == '}' {
                (Tok::Sign(if c == '{' { "{" } else { "}" }), 1)
            } else {
                let sign = SIGNS.iter().find(|s| rest.starts_with(**s));
                let bad = || self.error(at, format!("unexpected `{c}`"));
                let sign = sign.ok_or_else(bad)?;
                (Tok::Sign(sign), sign.len())
            };
            out.push((tok, at));
            rest = rest[len..].trim_start();
        }
        Ok(out)
    }

    fn file(&mut self, name: &str, folder: &str, text: &str, depth: usize) -> Outcome<()> {
        let file = self.read.names.len().min(u16::MAX as usize) as u16;
        self.read.names.push(name.to_owned());
        let clean = without_comments(text);
        let mut lines = clean.lines().enumerate().peekable();
        // For every open #if: whether this part counts, and whether one has been taken.
        let mut parts: Vec<(bool, bool)> = Vec::new();
        let mut at = At { file, line: 0 };
        while let Some((i, line)) = lines.next() {
            at.line = i as u32 + 1;
            let line = line.trim();
            let active = parts.iter().all(|p| p.0);
            if let Some(rest) = line.strip_prefix('#') {
                let rest = rest.trim_start();
                let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
                let (word, rest) = (&rest[..end], rest[end..].trim());
                self.flush()?;
                match word {
                    "if" | "ifdef" | "ifndef" => {
                        let on = active
                            && match word {
                                "if" => self.condition(rest, at)?,
                                w => self.macros.contains_key(rest) == (w == "ifdef"),
                            };
                        // Below a part that does not count, none is taken.
                        parts.push((on, on || !active));
                    }
                    "elif" | "else" => {
                        let Some((_, taken)) = parts.pop() else {
                            return Err(self.error(at, format!("#{word} without #if")));
                        };
                        let on = !taken && (word == "else" || self.condition(rest, at)?);
                        parts.push((on, on || taken));
                    }
                    "endif" => {
                        if parts.pop().is_none() {
                            return Err(self.error(at, "#endif without #if"));
                        }
                    }
                    _ if !active => {}
                    "define" => self.define(rest, at)?,
                    "undef" => {
                        self.macros.remove(rest);
                    }
                    "include" => {
                        if rest.starts_with('<') {
                            // The functions of C's own headers are always there.
                            continue;
                        }
                        let path = join(folder, rest.trim_matches('"'));
                        if depth >= DEEPEST {
                            return Err(self.error(at, "files include each other"));
                        }
                        let known = [".h", ".hpp", ".inc", ".dctl"];
                        let lower = path.to_lowercase();
                        if !known.iter().any(|k| lower.ends_with(k)) {
                            let kinds = "only .h, .hpp, .inc and .dctl files can be included";
                            return Err(self.error(at, kinds));
                        }
                        let text = (self.load)(&path).map_err(|e| self.error(at, e))?;
                        let folder = path.rsplit_once('/').map_or("", |p| p.0);
                        self.file(&path, folder, &text, depth + 1)?;
                    }
                    "error" => return Err(self.error(at, rest)),
                    "pragma" | "line" | "warning" | "" => {}
                    w => return Err(self.error(at, format!("unknown directive #{w}"))),
                }
                continue;
            }
            if !active {
                continue;
            }
            let mut line = line.to_owned();
            // These are not C, so they are taken as text.
            while line.starts_with("DEFINE_") {
                self.flush()?;
                let end = line.find(|c| !is_word(c)).unwrap_or(line.len());
                let word = line[..end].to_owned();
                match word.as_str() {
                    "DEFINE_DCTL_ALPHA_MODE_STRAIGHT" => self.read.straight = true,
                    "DEFINE_DCTL_ALPHA_MODE_PREMULTIPLY" => self.read.straight = false,
                    _ => {}
                }
                if word.starts_with("DEFINE_DCTL_ALPHA_MODE") {
                    line = line[end..].trim_start_matches([';', ' ']).to_owned();
                    continue;
                }
                // Take in lines until the parentheses, and braces after them, are closed.
                let inline = word == "DEFINE_CUBE_LUT";
                let (inside, body, rest) = loop {
                    let after = closed(&line[end..], '(', ')');
                    let done = match (after, inline) {
                        (Some((a, rest)), false) => Some((a, String::new(), rest)),
                        (Some((a, rest)), true) => {
                            closed(&rest, '{', '}').map(|(b, rest)| (a, b, rest))
                        }
                        (None, _) => None,
                    };
                    if let Some(done) = done {
                        break done;
                    }
                    let Some((_, next)) = lines.next() else {
                        return Err(self.error(at, format!("{word} is not closed")));
                    };
                    line.push('\n');
                    line.push_str(next);
                };
                self.describe(&word, &inside, body, folder, at)?;
                line = rest.trim_start_matches([';', ' ', '\n']).to_owned();
            }
            let tokens = self.lex(&line, at)?;
            self.waiting.extend(tokens);
        }
        if !parts.is_empty() {
            return Err(self.error(at, "#if without #endif"));
        }
        Ok(())
    }

    /// `DEFINE_UI_PARAMS` and its like.
    fn describe(
        &mut self,
        word: &str,
        inside: &str,
        body: String,
        folder: &str,
        at: At,
    ) -> Outcome<()> {
        let parts = split(inside);
        let part = |i: usize| parts.get(i).map_or("", |p| p.as_str());
        match word {
            "DEFINE_UI_PARAMS" => {
                let param = self.param(&parts, at)?;
                if self.read.params.iter().any(|p| p.name == param.name) {
                    let twice = format!("the control `{}` is defined twice", param.name);
                    return Err(self.error(at, twice));
                }
                self.read.params.push(param);
            }
            "DEFINE_UI_TOOLTIP" => {
                let (label, hint) = inside.split_once(',').unwrap_or((inside, ""));
                let label = plain(label);
                for p in &mut self.read.params {
                    if p.label == label {
                        p.hint = plain(hint);
                    }
                }
            }
            "DEFINE_LUT" => {
                let path = inside.split_once(',').map_or("", |p| p.1);
                let path = join(folder, &plain(path));
                if !path.to_lowercase().ends_with(".cube") {
                    return Err(self.error(at, "tables have to be .cube files"));
                }
                let table = TableText::File(path);
                self.read.tables.push((part(0).into(), table, at));
            }
            "DEFINE_CUBE_LUT" => {
                let table = TableText::Inline(body);
                self.read.tables.push((part(0).into(), table, at));
            }
            "DEFINE_ACES_PARAM" | "DEFINE_ACES_V2_PARAM" => {
                let own = inside.split_whitespace().collect::<String>();
                if !own.starts_with("IS_PARAMETRIC_ACES_TRANSFORM:0") {
                    let why = "transforms built from ACES parameters are not supported; the \
                               output transforms of the project do this";
                    return Err(self.error(at, why));
                }
            }
            w => return Err(self.error(at, format!("unknown statement {w}"))),
        }
        Ok(())
    }

    fn param(&mut self, parts: &[String], at: At) -> Outcome<ParamInfo> {
        let number = |i: usize| -> Outcome<f64> {
            let missing = || self.error(at, "a control lacks a number");
            let text = parts.get(i).ok_or_else(missing)?;
            let tokens = self.expand(self.lex(text, at)?, &mut Vec::new(), &mut 0)?;
            let (minus, value) = match tokens.as_slice() {
                [(Tok::Sign("-"), _), (v, _)] => (-1.0, v),
                [(Tok::Sign("+"), _), (v, _)] | [(v, _)] => (1.0, v),
                _ => return Err(self.error(at, format!("`{text}` is not a number"))),
            };
            match value {
                Tok::Int(v) => Ok(minus * *v as f64),
                Tok::Uint(v) => Ok(minus * *v as f64),
                // The shortest number that stands for the same float.
                Tok::Float(v) => Ok(minus * v.to_string().parse().unwrap_or(*v as f64)),
                _ => Err(self.error(at, format!("`{text}` is not a number"))),
            }
        };
        let list = |i: usize| -> Vec<String> {
            let text = parts.get(i).map_or("", |p| p.as_str());
            let text = text.trim().trim_start_matches('{').trim_end_matches('}');
            let all = split(text).into_iter().map(|p| plain(&p));
            all.filter(|p| !p.is_empty()).collect()
        };
        let ordered = |a: f64, b: f64| match a < b {
            true => Ok([a, b]),
            false => Err(self.error(at, "a slider has no range")),
        };
        let kind = parts.get(2).map_or("", |p| p.as_str());
        let mut names = Vec::new();
        let mut range = None;
        let mut options = Vec::new();
        let (kind, default): (ParamKind, Value) = match kind {
            "DCTLUI_SLIDER_FLOAT" => {
                range = Some(ordered(number(4)?, number(5)?)?);
                (ParamKind::Number, json!(number(3)?))
            }
            "DCTLUI_SLIDER_INT" => {
                range = Some(ordered(number(4)?, number(5)?)?.map(f64::trunc));
                (ParamKind::Integer, json!(number(3)? as i32))
            }
            "DCTLUI_VALUE_BOX" => (ParamKind::Number, json!(number(3)?)),
            "DCTLUI_CHECK_BOX" => (ParamKind::Boolean, json!(number(3)? != 0.0)),
            "DCTLUI_COLOR_PICKER" => {
                let color = [number(3)?, number(4)?, number(5)?];
                (ParamKind::Color, json!(color))
            }
            "DCTLUI_COMBO_BOX" => {
                names = list(4);
                options = list(5);
                if names.is_empty() || names.len() != options.len() {
                    return Err(self.error(at, "a menu needs as many labels as names"));
                }
                let default = match names.iter().position(|n| Some(n) == parts.get(3)) {
                    Some(i) => i,
                    None => number(3)? as usize,
                };
                (ParamKind::Choice, json!(default.min(options.len() - 1)))
            }
            k => return Err(self.error(at, format!("unknown kind of control `{k}`"))),
        };
        let name = parts.first().filter(|n| {
            n.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') && n.chars().all(is_word)
        });
        let Some(name) = name.cloned() else {
            return Err(self.error(at, "a control needs a name"));
        };
        let names = names.into_iter().enumerate();
        self.read
            .options
            .extend(names.map(|(i, n)| (n.into(), i as i32)));
        Ok(ParamInfo {
            name,
            label: plain(&parts[1]),
            kind,
            default,
            range,
            options,
            group: String::new(),
            hint: String::new(),
        })
    }

    fn define(&mut self, rest: &str, at: At) -> Outcome<()> {
        let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
        let (name, rest) = rest.split_at(end);
        if name.is_empty() {
            return Err(self.error(at, "#define needs a name"));
        }
        let (takes, body) = match rest.strip_prefix('(') {
            Some(rest) => {
                let Some((names, body)) = rest.split_once(')') else {
                    return Err(self.error(at, "#define with an open parenthesis"));
                };
                let names = names.split(',').map(str::trim).filter(|n| !n.is_empty());
                (Some(names.map(Name::from).collect()), body)
            }
            None => (None, rest),
        };
        let body = self.lex(body, at)?;
        self.macros.insert(name.into(), Macro { takes, body });
        Ok(())
    }

    /// Replace the macros in what was read so far.
    fn flush(&mut self) -> Outcome<()> {
        let waiting = std::mem::take(&mut self.waiting);
        if waiting.is_empty() {
            return Ok(());
        }
        let mut used = self.used;
        let done = self.expand(waiting, &mut Vec::new(), &mut used)?;
        self.used = used;
        self.read.tokens.extend(done);
        Ok(())
    }

    /// `inside` are the macros being replaced, which do not replace themselves again.
    fn expand(
        &self,
        tokens: Vec<Token>,
        inside: &mut Vec<Name>,
        used: &mut usize,
    ) -> Outcome<Vec<Token>> {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        while i < tokens.len() {
            let (tok, at) = &tokens[i];
            i += 1;
            *used += 1;
            if *used > MOST_TOKENS {
                return Err(self.error(*at, "the script is too long"));
            }
            let known = match tok {
                Tok::Name(n) if !inside.contains(n) => self.macros.get(n).map(|m| (n, m)),
                _ => None,
            };
            let Some((name, mac)) = known else {
                out.push((tok.clone(), *at));
                continue;
            };
            let mut body = mac.body.clone();
            if let Some(takes) = &mac.takes {
                if tokens.get(i).map(|t| &t.0) != Some(&Tok::Sign("(")) {
                    out.push((tok.clone(), *at));
                    continue;
                }
                i += 1;
                let mut args: Vec<Vec<Token>> = vec![Vec::new()];
                let mut depth = 0;
                loop {
                    let Some(t) = tokens.get(i) else {
                        return Err(self.error(*at, format!("`{name}(` is not closed")));
                    };
                    i += 1;
                    match t.0 {
                        Tok::Sign("(" | "[" | "{") => depth += 1,
                        Tok::Sign(")") if depth == 0 => break,
                        Tok::Sign(")" | "]" | "}") => depth -= 1,
                        Tok::Sign(",") if depth == 0 => {
                            args.push(Vec::new());
                            continue;
                        }
                        _ => {}
                    }
                    args.last_mut().expect("starts with one").push(t.clone());
                }
                if takes.is_empty() && args.len() == 1 && args[0].is_empty() {
                    args.clear();
                }
                if args.len() != takes.len() {
                    let count = format!("`{name}` takes {} values", takes.len());
                    return Err(self.error(*at, count));
                }
                body = self.fill(&mac.body, takes, &args, inside, used)?;
            }
            for t in &mut body {
                t.1 = *at;
            }
            if inside.len() >= DEEPEST {
                return Err(self.error(*at, "macros are nested too deeply"));
            }
            inside.push(name.clone());
            let done = self.expand(body, inside, used);
            inside.pop();
            out.extend(done?);
        }
        Ok(out)
    }

    /// The body of a macro with its values put in.
    fn fill(
        &self,
        body: &[Token],
        takes: &[Name],
        args: &[Vec<Token>],
        inside: &mut Vec<Name>,
        used: &mut usize,
    ) -> Outcome<Vec<Token>> {
        let place = |t: Option<&Token>| match t {
            Some((Tok::Name(n), _)) => takes.iter().position(|t| t == n),
            _ => None,
        };
        let joins = |t: Option<&Token>| matches!(t, Some((Tok::Sign("##"), _)));
        let mut out: Vec<Token> = Vec::new();
        let mut i = 0;
        while i < body.len() {
            let glued = joins(body.get(i));
            i += glued as usize;
            let Some(t) = body.get(i) else { break };
            let next = match place(Some(t)) {
                // Next to ## a value is taken as it was written.
                Some(a) if glued || joins(body.get(i + 1)) => args[a].clone(),
                Some(a) => self.expand(args[a].clone(), inside, used)?,
                None => vec![t.clone()],
            };
            i += 1;
            let mut next = next.into_iter();
            if glued
                && let Some((Tok::Name(a), at)) = out.last().cloned()
                && let Some((b, _)) = next.next()
            {
                let b = match b {
                    Tok::Name(b) => b.to_string(),
                    Tok::Int(b) => b.to_string(),
                    _ => return Err(self.error(at, "## can only join names")),
                };
                out.pop();
                out.push((Tok::Name(format!("{a}{b}").into()), at));
            }
            out.extend(next);
        }
        Ok(out)
    }

    fn condition(&mut self, text: &str, at: At) -> Outcome<bool> {
        let mut tokens = Vec::new();
        let mut line = self.lex(text, at)?.into_iter().peekable();
        while let Some(t) = line.next() {
            if t.0 != Tok::Name("defined".into()) {
                tokens.push(t);
                continue;
            }
            let open = line.next_if(|t| t.0 == Tok::Sign("(")).is_some();
            let Some((Tok::Name(n), _)) = line.next() else {
                return Err(self.error(at, "`defined` needs a name"));
            };
            if open {
                line.next();
            }
            tokens.push((Tok::Int(self.macros.contains_key(&n) as i32), at));
        }
        let tokens = self.expand(tokens, &mut Vec::new(), &mut 0)?;
        let mut left = tokens.as_slice();
        let value = whole(&mut left, 0, 0).filter(|_| left.is_empty());
        let bad = || self.error(at, format!("cannot work out `{text}`"));
        Ok(value.ok_or_else(bad)? != 0)
    }
}

/// A whole number from tokens, for `#if`.
fn whole(left: &mut &[Token], least: u8, depth: usize) -> Option<i64> {
    if depth > DEEPEST {
        return None;
    }
    let ((first, _), rest) = left.split_first()?;
    *left = rest;
    let mut a = match first {
        Tok::Int(v) => *v as i64,
        Tok::Uint(v) => *v as i64,
        Tok::Name(_) => 0,
        Tok::Sign("!") => (whole(left, 9, depth + 1)? == 0) as i64,
        Tok::Sign("-") => whole(left, 9, depth + 1)?.wrapping_neg(),
        Tok::Sign("+") => whole(left, 9, depth + 1)?,
        Tok::Sign("(") => {
            let v = whole(left, 0, depth + 1)?;
            let ((close, _), rest) = left.split_first()?;
            *left = rest;
            (*close == Tok::Sign(")")).then_some(v)?
        }
        _ => return None,
    };
    while let Some(((Tok::Sign(sign), _), rest)) = left.split_first() {
        let rank = match *sign {
            "||" => 1,
            "&&" => 2,
            "==" | "!=" => 3,
            "<" | ">" | "<=" | ">=" => 4,
            "+" | "-" => 5,
            "*" | "/" | "%" => 6,
            _ => break,
        };
        if rank <= least {
            break;
        }
        *left = rest;
        let b = whole(left, rank, depth + 1)?;
        a = match *sign {
            "||" => (a != 0 || b != 0) as i64,
            "&&" => (a != 0 && b != 0) as i64,
            "==" => (a == b) as i64,
            "!=" => (a != b) as i64,
            "<" => (a < b) as i64,
            ">" => (a > b) as i64,
            "<=" => (a <= b) as i64,
            ">=" => (a >= b) as i64,
            "+" => a.wrapping_add(b),
            "-" => a.wrapping_sub(b),
            "*" => a.wrapping_mul(b),
            "/" => a.checked_div(b)?,
            _ => a.checked_rem(b)?,
        };
    }
    Some(a)
}

/// What stands between the first `open` and the `close` that belongs to it, and the rest.
fn closed(text: &str, open: char, close: char) -> Option<(String, String)> {
    let start = text.find(|c: char| !c.is_whitespace())?;
    let inner = text[start..].strip_prefix(open)?;
    let (mut depth, mut quoted) = (0, false);
    for (i, c) in inner.char_indices() {
        match c {
            '"' => quoted = !quoted,
            _ if quoted => {}
            c if c == close && depth == 0 => {
                return Some((inner[..i].to_owned(), inner[i + 1..].to_owned()));
            }
            c if c == close => depth -= 1,
            c if c == open => depth += 1,
            _ => {}
        }
    }
    None
}

/// Split at commas that are not inside of braces, parentheses or quotes.
fn split(text: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let (mut depth, mut quoted) = (0i32, false);
    for c in text.chars() {
        match c {
            '"' => quoted = !quoted,
            '{' | '(' if !quoted => depth += 1,
            '}' | ')' if !quoted => depth -= 1,
            ',' if depth == 0 && !quoted => {
                parts.push(String::new());
                continue;
            }
            _ => {}
        }
        parts.last_mut().expect("starts with one").push(c);
    }
    parts.iter().map(|p| p.trim().to_owned()).collect()
}

/// A label without its quotes.
fn plain(text: &str) -> String {
    text.trim().trim_matches('"').trim().to_owned()
}
