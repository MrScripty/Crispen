//! Settings that effects describe themselves, such as those of plug-ins and scripts.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParamKind {
    Integer,
    Number,
    Boolean,
    /// One of `options`, by position or name.
    Choice,
    Color,
    /// Two or three numbers, such as a position in pixels from the bottom left.
    Vector,
    Text,
    /// Runs something in the plug-in. Cannot be used from here.
    Button,
    /// Heading for the parameters that name it as their `group`.
    Group,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ParamInfo {
    pub name: String,
    pub label: String,
    pub kind: ParamKind,
    pub default: Value,
    /// Range that is useful on a slider, if there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub group: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub hint: String,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SettingError {
    #[error("there is no parameter `{0}`")]
    Unknown(String),
    #[error("parameter `{name}` needs {wanted}")]
    Wrong { name: String, wanted: &'static str },
}

impl ParamInfo {
    pub fn is_number(&self) -> bool {
        use ParamKind::*;
        matches!(self.kind, Integer | Number | Color | Vector)
    }

    /// The position of a choice.
    pub fn choice(&self, v: &Value) -> Option<usize> {
        let i = match v {
            Value::String(s) => self.options.iter().position(|o| o == s),
            v => v.as_u64().map(|i| i as usize),
        };
        i.filter(|i| *i < self.options.len())
    }

    pub fn check(&self, v: &Value) -> Result<(), SettingError> {
        let list = |n: std::ops::RangeInclusive<usize>| {
            let list = v.as_array().filter(|l| n.contains(&l.len()));
            list.is_some_and(|l| l.iter().all(Value::is_number))
        };
        let (fits, wanted) = match self.kind {
            ParamKind::Integer => (v.is_i64() || v.is_f64(), "a whole number"),
            ParamKind::Number => (v.is_number(), "a number"),
            ParamKind::Boolean => (v.is_boolean(), "true or false"),
            ParamKind::Choice => (self.choice(v).is_some(), "one of its options"),
            ParamKind::Color => (list(3..=4), "a list of numbers"),
            ParamKind::Vector => (list(2..=3), "a list of numbers"),
            ParamKind::Text => (v.is_string(), "text"),
            ParamKind::Button | ParamKind::Group => (false, "no value"),
        };
        if !fits {
            let name = self.name.clone();
            return Err(SettingError::Wrong { name, wanted });
        }
        Ok(())
    }

    /// Fractional parameters are always written with a fraction, which is how
    /// animation tells them from whole numbers.
    pub fn settled(&self, v: Value) -> Value {
        match (self.kind, v) {
            (ParamKind::Integer, v) => v,
            (_, Value::Array(list)) => list.into_iter().map(|v| self.settled(v)).collect(),
            (_, Value::Number(n)) if self.is_number() => n.as_f64().into(),
            (_, v) => v,
        }
    }
}

/// Whether these values fit what is described.
pub fn check(info: &[ParamInfo], params: &BTreeMap<String, Value>) -> Result<(), SettingError> {
    for (name, v) in params {
        let known = info.iter().find(|p| p.name == *name);
        known
            .ok_or_else(|| SettingError::Unknown(name.clone()))?
            .check(v)?;
    }
    Ok(())
}

/// The names of values that do not fit what is described.
pub fn stale(info: &[ParamInfo], params: &BTreeMap<String, Value>) -> Vec<String> {
    let fits = |name: &str, v: &Value| {
        let known = info.iter().find(|p| p.name == *name);
        known.is_some_and(|p| p.check(v).is_ok())
    };
    let wrong = params.iter().filter(|(n, v)| !fits(n, v));
    wrong.map(|(n, _)| n.clone()).collect()
}
