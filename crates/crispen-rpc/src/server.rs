use std::io::{Read as _, Write as _};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::sync::{Semaphore, oneshot};

use crate::{RpcError, Shared};

pub(crate) const MAX_BODY: usize = 8 << 20;
/// Requests take turns on the session anyway; more would only pile up.
const MAX_WAITING: usize = 64;
const BODY_TIME: Duration = Duration::from_secs(20);

#[derive(Clone)]
struct App {
    session: Shared,
    slots: Arc<Semaphore>,
}

/// How long connections may take to end after the server was stopped.
const GRACE: Duration = Duration::from_millis(500);

/// A running server. It stops when dropped, without waiting for requests that
/// are being worked on; [`Server::close`] waits.
pub struct Server {
    address: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Server {
    /// Listen on the loopback interface. Port 0 picks a free one.
    pub fn start(session: Shared, port: u16) -> std::io::Result<Self> {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port))?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let (stop, stopped) = oneshot::channel::<()>();
        let app = App {
            session,
            slots: Arc::new(Semaphore::new(MAX_WAITING)),
        };
        let thread = std::thread::Builder::new()
            .name("crispen-rpc".into())
            .spawn(move || {
                let (stopping, stops) = oneshot::channel::<()>();
                let serve = async {
                    let listener = tokio::net::TcpListener::from_std(listener)?;
                    let router = Router::new()
                        .route(
                            "/health",
                            get(|| async { axum_json(StatusCode::OK, &json!({"status": "ok"})) }),
                        )
                        .route("/rpc", post(rpc))
                        .route("/mcp", post(mcp))
                        .layer(axum::middleware::from_fn(only_local))
                        .with_state(app);
                    axum::serve(listener, router)
                        .with_graceful_shutdown(async {
                            drop(stopped.await);
                            drop(stopping);
                        })
                        .await
                };
                let served = runtime.block_on(async {
                    tokio::select! {
                        r = serve => r,
                        // Slow clients must not delay shutdown.
                        () = async { drop(stops.await); tokio::time::sleep(GRACE).await } => Ok(()),
                    }
                });
                if let Err(e) = served {
                    tracing::error!("the RPC server stopped: {e}");
                }
                // Returns as soon as the requests being worked on are finished.
                runtime.shutdown_timeout(Duration::from_secs(10));
            })?;
        Ok(Self {
            address,
            stop: Some(stop),
            thread: Some(thread),
        })
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// Stop, and return once nothing uses the session anymore. Do not hold the
    /// session's lock, or requests cannot finish.
    pub fn close(mut self) {
        drop(self.stop.take());
        self.join();
    }

    /// Block until the server ends on its own.
    pub fn wait(mut self) {
        self.join();
    }

    fn join(&mut self) {
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        drop(self.stop.take());
    }
}

fn axum_json(status: StatusCode, v: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        v.to_string(),
    )
        .into_response()
}

/// Browsers can reach loopback servers on behalf of any web page. Checking
/// Host defeats DNS rebinding and checking Origin defeats cross-site requests.
async fn only_local(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let text = |name| headers.get(name).map(|v| v.to_str().unwrap_or(""));
    let host_ok = text(header::HOST).is_some_and(is_local_authority);
    let origin_ok = text(header::ORIGIN).is_none_or(|o| {
        o.strip_prefix("http://")
            .or_else(|| o.strip_prefix("https://"))
            .is_some_and(is_local_authority)
    });
    if !host_ok || !origin_ok {
        let e = RpcError::new(RpcError::INVALID_REQUEST, "only local clients are accepted");
        return axum_json(StatusCode::FORBIDDEN, &json!({"error": e.to_json()}));
    }
    next.run(request).await
}

fn is_local_authority(a: &str) -> bool {
    let host = match a.rsplit_once(':') {
        Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) => h,
        _ => a,
    };
    matches!(host, "localhost" | "127.0.0.1" | "[::1]")
}

/// Read the request and run a session operation on it without blocking the
/// network threads.
async fn run(
    app: App,
    headers: HeaderMap,
    body: Body,
    f: fn(&Shared, &[u8]) -> Option<Value>,
) -> Response {
    let refuse = |status, message: &str| {
        let e = RpcError::new(RpcError::INVALID_REQUEST, message);
        axum_json(
            status,
            &json!({"jsonrpc": "2.0", "id": null, "error": e.to_json()}),
        )
    };
    // A form post from a web page cannot carry this type.
    let kind = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !kind.starts_with("application/json") {
        return refuse(StatusCode::UNSUPPORTED_MEDIA_TYPE, "send application/json");
    }
    let announced = headers
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok()?.parse::<usize>().ok());
    if announced.is_some_and(|n| n > MAX_BODY) {
        return refuse(StatusCode::PAYLOAD_TOO_LARGE, "the request is too large");
    }
    // A client that stops sending must not hold its slot for ever.
    let body = match tokio::time::timeout(BODY_TIME, to_bytes(body, MAX_BODY)).await {
        Ok(Ok(b)) => b,
        Ok(Err(_)) => {
            return refuse(
                StatusCode::PAYLOAD_TOO_LARGE,
                "the request is too large or was cut short",
            );
        }
        Err(_) => {
            return refuse(
                StatusCode::REQUEST_TIMEOUT,
                "the request took too long to arrive",
            );
        }
    };
    let Ok(_slot) = app.slots.clone().try_acquire_owned() else {
        return refuse(
            StatusCode::SERVICE_UNAVAILABLE,
            "too many requests are waiting",
        );
    };
    match tokio::task::spawn_blocking(move || f(&app.session, &body)).await {
        Ok(Some(v)) => axum_json(StatusCode::OK, &v),
        Ok(None) => StatusCode::ACCEPTED.into_response(),
        Err(_) => {
            let e = RpcError::new(-32603, "the operation failed unexpectedly");
            axum_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({"jsonrpc": "2.0", "id": null, "error": e.to_json()}),
            )
        }
    }
}

async fn rpc(State(app): State<App>, headers: HeaderMap, body: Body) -> Response {
    run(app, headers, body, crate::handle_rpc).await
}

async fn mcp(State(app): State<App>, headers: HeaderMap, body: Body) -> Response {
    run(app, headers, body, |s, body| {
        match serde_json::from_slice(body) {
            Ok(m) => crate::handle_mcp(s, &m),
            Err(e) => {
                let e = RpcError::new(RpcError::PARSE, e);
                Some(json!({"jsonrpc": "2.0", "id": null, "error": e.to_json()}))
            }
        }
    })
    .await
}

/// Call a method of a server on this machine.
pub fn call(port: u16, method: &str, params: &Value) -> Result<Value, RpcError> {
    let failed = |e: String| RpcError::new(RpcError::FAILED, e);
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let exchange = || -> std::io::Result<Vec<u8>> {
        let mut s = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
        write!(
            s,
            "POST /rpc HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )?;
        let mut answer = Vec::new();
        s.read_to_end(&mut answer)?;
        Ok(answer)
    };
    let answer =
        exchange().map_err(|e| failed(format!("no Crispen server on port {port}: {e}")))?;
    // Answers carry a Content-Length, so the body is everything after the head.
    let head = answer
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| failed("malformed answer".into()))?;
    let v: Value =
        serde_json::from_slice(&answer[head + 4..]).map_err(|e| failed(e.to_string()))?;
    match v.get("error") {
        Some(e) => Err(RpcError::new(
            e["code"].as_i64().unwrap_or(0) as i32,
            e["message"].as_str().unwrap_or("unknown error"),
        )),
        None => Ok(v["result"].clone()),
    }
}
