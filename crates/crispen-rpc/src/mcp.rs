//! Model Context Protocol: the method table as tools.

use std::io::{BufRead as _, Read as _, Write as _};

use base64::Engine as _;
use serde_json::{Value, json};

use crate::{Reply, RpcError, Shared, methods};

const VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];
const INSTRUCTIONS: &str = "Crispen grades images and video. Typical flow: import_media, view_frame and \
measure_frame to judge the picture, describe_tools once, then adjust_node and view_frame again (compare: true \
shows before and after). Every change can be undone. export_frame or start_export writes the result.";

/// Handle one message. `None` when no answer is expected.
pub fn handle(session: &Shared, message: &Value) -> Option<Value> {
    let id = message.get("id").filter(|v| !v.is_null()).cloned()?;
    let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
    let result = match message["method"].as_str() {
        Some("initialize") => {
            let asked = params["protocolVersion"].as_str().unwrap_or_default();
            let version = VERSIONS
                .iter()
                .find(|v| **v == asked)
                .unwrap_or(&VERSIONS[0]);
            Ok(json!({
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "crispen", "version": env!("CARGO_PKG_VERSION")},
                "instructions": INSTRUCTIONS,
            }))
        }
        Some("ping") => Ok(json!({})),
        Some("tools/list") => Ok(json!({"tools": methods::listing()})),
        Some("tools/call") => call(session, &params),
        Some(m) => Err(RpcError::new(
            RpcError::UNKNOWN_METHOD,
            format!("there is no method `{m}`"),
        )),
        // A response to a request we never make.
        None if message.get("result").is_some() || message.get("error").is_some() => return None,
        None => Err(RpcError::new(
            RpcError::INVALID_REQUEST,
            "expected a JSON-RPC 2.0 request",
        )),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e.to_json()}),
    })
}

fn call(session: &Shared, params: &Value) -> Result<Value, RpcError> {
    let name = params["name"].as_str().unwrap_or_default();
    let arguments = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let text = |v: &Value| json!({"type": "text", "text": v.to_string()});
    match methods::call(session, name, arguments) {
        Ok(Reply::Data(v)) => Ok(json!({"content": [text(&v)]})),
        Ok(Reply::Picture { mime, bytes, facts }) => {
            let data = base64::engine::general_purpose::STANDARD.encode(bytes);
            Ok(
                json!({"content": [{"type": "image", "mimeType": mime, "data": data}, text(&facts)]}),
            )
        }
        Err(e) if e.code == RpcError::UNKNOWN_METHOD => Err(e),
        // Reported as a result, so the model sees it and can correct itself.
        Err(e) => Ok(json!({"isError": true, "content": [{"type": "text", "text": e.message}]})),
    }
}

/// Serve newline-delimited messages until standard input closes.
pub fn serve_stdio(session: &Shared) -> std::io::Result<()> {
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    loop {
        let mut line = Vec::new();
        let limit = crate::server::MAX_BODY as u64;
        if (&mut input).take(limit).read_until(b'\n', &mut line)? == 0 {
            return Ok(());
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let answer = match serde_json::from_slice(&line) {
            Ok(m) => handle(session, &m),
            Err(e) => {
                let e = RpcError::new(RpcError::PARSE, e);
                Some(json!({"jsonrpc": "2.0", "id": null, "error": e.to_json()}))
            }
        };
        if let Some(a) = answer {
            writeln!(output, "{a}")?;
            output.flush()?;
        }
    }
}
