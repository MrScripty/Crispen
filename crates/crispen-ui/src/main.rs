use std::process::ExitCode;

const USAGE: &str = "Crispen, color grading for film and images

crispen [--rpc [PORT]] [FILE...]

FILE is a project, picture, video, or numbered sequence such as shot.####.exr.
--rpc lets agents on this machine work on the open project (default port 7340).";

fn main() -> ExitCode {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "warn,wgpu_hal=error".into());
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
    let mut options = crispen_ui::Options {
        files: Vec::new(),
        rpc: None,
    };
    let mut args = std::env::args_os().skip(1).peekable();
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--help" | "-h") => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            Some("--version" | "-V") => {
                println!("crispen {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            Some("--rpc") => {
                let port = args.peek().and_then(|p| p.to_str()?.parse().ok());
                if port.is_some() {
                    args.next();
                }
                options.rpc = Some(port.unwrap_or(7340));
            }
            Some(o) if o.starts_with("--") => {
                eprintln!("unknown option {o}\n\n{USAGE}");
                return ExitCode::FAILURE;
            }
            _ => options.files.push(a.into()),
        }
    }
    match crispen_ui::run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
