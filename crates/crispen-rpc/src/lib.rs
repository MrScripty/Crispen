//! Remote control of a [`crispen::Session`].
//!
//! [`methods`] is the single definition of every operation: its name, typed
//! parameters and description. JSON-RPC over HTTP and MCP expose that table.

mod mcp;
pub mod methods;
mod server;

pub use mcp::{handle as handle_mcp, serve_stdio};
pub use server::{Server, call};

use std::sync::{Arc, Mutex, MutexGuard};

use base64::Engine as _;
use crispen::Session;
use serde_json::{Value, json};

/// A session shared between the server and, for example, a user interface.
pub type Shared = Arc<Mutex<Session>>;

/// Edits are transactional, so a panic elsewhere leaves a usable session.
pub fn lock(s: &Shared) -> MutexGuard<'_, Session> {
    s.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a method returns.
#[derive(Debug, Clone)]
pub enum Reply {
    Data(Value),
    /// An encoded picture and facts about it.
    Picture {
        mime: &'static str,
        bytes: Vec<u8>,
        facts: Value,
    },
}

impl Reply {
    /// Pictures become a base64 `data` field next to their facts.
    pub fn into_json(self) -> Value {
        match self {
            Self::Data(v) => v,
            Self::Picture {
                mime,
                bytes,
                mut facts,
            } => {
                facts["mime_type"] = mime.into();
                facts["data"] = base64::engine::general_purpose::STANDARD
                    .encode(bytes)
                    .into();
                facts
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
}

impl RpcError {
    pub const PARSE: i32 = -32700;
    pub const INVALID_REQUEST: i32 = -32600;
    pub const UNKNOWN_METHOD: i32 = -32601;
    pub const INVALID_PARAMS: i32 = -32602;
    /// The request was understood but could not be carried out.
    pub const FAILED: i32 = -32000;

    pub fn new(code: i32, message: impl ToString) -> Self {
        Self {
            code,
            message: message.to_string(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"code": self.code, "message": self.message})
    }
}

impl From<crispen::Error> for RpcError {
    fn from(e: crispen::Error) -> Self {
        let bad_input = matches!(
            e,
            crispen::Error::Param(_)
                | crispen::Error::Invalid(_)
                | crispen::Error::NotFound { .. }
                | crispen::Error::TooMany(_)
        );
        Self::new(
            if bad_input {
                Self::INVALID_PARAMS
            } else {
                Self::FAILED
            },
            e,
        )
    }
}

/// Handle one JSON-RPC 2.0 request. `None` for notifications.
pub fn handle_rpc(session: &Shared, text: &[u8]) -> Option<Value> {
    let respond = |id: Value, r: Result<Reply, RpcError>| match r {
        Ok(v) => json!({"jsonrpc": "2.0", "id": id, "result": v.into_json()}),
        Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e.to_json()}),
    };
    let request: Value = match serde_json::from_slice(text) {
        Ok(v) => v,
        Err(e) => return Some(respond(Value::Null, Err(RpcError::new(RpcError::PARSE, e)))),
    };
    let id = request.get("id").cloned();
    let valid_id = matches!(
        id,
        None | Some(Value::Null | Value::String(_) | Value::Number(_))
    );
    let method = request["method"]
        .as_str()
        .filter(|_| request["jsonrpc"] == "2.0" && valid_id);
    let Some(method) = method else {
        let e = RpcError::new(
            RpcError::INVALID_REQUEST,
            "expected a JSON-RPC 2.0 request object",
        );
        return Some(respond(Value::Null, Err(e)));
    };
    let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
    let result = methods::call(session, method, params);
    id.map(|id| respond(id, result))
}
