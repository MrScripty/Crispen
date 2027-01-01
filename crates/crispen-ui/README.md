# crispen-ui

The desktop application. Optional: no other crate depends on it.

## Responsibility

- The window, and a small immediate-mode toolkit drawn with wgpu (`gfx.rs`, `ui.rs`)
- Viewer, node graph, palettes, curves, scopes, stills and export panels
- MIDI control surfaces (`surface.rs`): devices are read as files in `/dev/snd`, without a library. `CRISPEN_MIDI=path` adds a file or pipe, for tests without a device

## Invariants

- No color math: pictures come finished from `Session` as textures on the same device.
- The surface is not an sRGB one, so code values reach the screen unchanged. With the HDR viewer on it is scRGB, and the shader turns code values into light.
- `Shell::frame` runs without a window, which is how `tests/interface.rs` drives it. Set `CRISPEN_SHOTS=dir` to keep its screenshots.

## Entry points

`run`, `Shell`; program `crispen [--rpc [PORT]] [FILE…]`
