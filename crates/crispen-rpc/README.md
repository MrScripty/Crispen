# crispen-rpc

Lets agents and other programs use a `Session`.

## Responsibility

- One table of typed methods (`methods.rs`), served as JSON-RPC, MCP and a command line

## Invariants

- Parameters are checked against closed types; unknown fields are errors.
- Listens on the loopback address only, checks Host and Origin, and limits request size and number.
- Logs go to standard error; with `mcp`, standard output carries only the protocol.

## Entry points

`Server::start`, `serve_stdio`, `methods::all`; guide in [docs/agents.md](../../docs/agents.md)
