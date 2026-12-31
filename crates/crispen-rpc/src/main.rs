use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use crispen::Session;
use crispen_rpc::{Server, Shared, call, methods, serve_stdio};

const USAGE: &str = "Color grading for programs and agents

crispen-rpc serve [--port N] [--project FILE]   JSON-RPC on http://127.0.0.1:N/rpc and MCP on /mcp
crispen-rpc mcp [--project FILE]                MCP over standard input and output
crispen-rpc call METHOD [JSON] [--port N] [--out FILE]
                                                Call a running server; pictures go to FILE
crispen-rpc methods [METHOD]                    List methods, or show one's parameters

The port defaults to 7340.";

#[derive(Default)]
struct Options {
    port: Option<u16>,
    project: Option<PathBuf>,
    out: Option<PathBuf>,
    rest: Vec<String>,
}

fn options(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut o = Options::default();
    let mut args = args;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--port" => {
                o.port = Some(
                    value()?
                        .parse()
                        .map_err(|_| "--port needs a number up to 65535")?,
                )
            }
            "--project" => o.project = Some(value()?.into()),
            "--out" => o.out = Some(value()?.into()),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => o.rest.push(a),
        }
    }
    Ok(o)
}

fn session(project: Option<&Path>) -> Result<Shared, String> {
    let mut s = Session::new();
    if let Some(p) = project {
        s.open(p).map_err(|e| e.to_string())?;
    }
    Ok(Arc::new(Mutex::new(s)))
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let o = options(args)?;
    let port = o.port.unwrap_or(7340);
    match command.as_str() {
        "serve" => {
            let server = Server::start(session(o.project.as_deref())?, port)
                .map_err(|e| format!("port {port}: {e}"))?;
            println!("crispen-rpc listening on http://{}", server.address());
            server.wait();
            Ok(())
        }
        "mcp" => serve_stdio(&session(o.project.as_deref())?).map_err(|e| e.to_string()),
        "call" => {
            let method = o
                .rest
                .first()
                .ok_or("which method? See `crispen-rpc methods`")?;
            let params = o.rest.get(1).map_or("{}", String::as_str);
            let params = serde_json::from_str(params)
                .map_err(|e| format!("the parameters are not JSON: {e}"))?;
            let mut v = call(port, method, &params).map_err(|e| e.message)?;
            if let Some(out) = o.out {
                let data = v["data"].take();
                let data = data
                    .as_str()
                    .ok_or("this method did not return a picture")?;
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(data)
                    .map_err(|e| e.to_string())?;
                std::fs::write(&out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
                v["data"] = out.display().to_string().into();
            }
            say(format_args!("{v:#}"));
            Ok(())
        }
        "methods" => {
            let one = o.rest.first();
            let found: Vec<_> = methods::all()
                .filter(|m| one.is_none_or(|n| n == m.name))
                .collect();
            if found.is_empty() {
                return Err("there is no such method".into());
            }
            for m in found {
                say(format_args!("{:22} {}", m.name, m.description.trim()));
                if one.is_some() {
                    say(format_args!("{:#}", m.schema()));
                }
            }
            Ok(())
        }
        "" | "help" | "--help" | "-h" => {
            say(format_args!("{USAGE}"));
            Ok(())
        }
        "--version" | "-V" => {
            say(format_args!("crispen-rpc {}", env!("CARGO_PKG_VERSION")));
            Ok(())
        }
        other => Err(format!("unknown command {other}\n\n{USAGE}")),
    }
}

/// Print a line. A reader that stops early, such as `head`, is no error.
fn say(line: std::fmt::Arguments) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stdout(), "{line}");
}

fn main() -> ExitCode {
    // Standard output belongs to the protocol.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "warn,wgpu_hal=error".into());
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
