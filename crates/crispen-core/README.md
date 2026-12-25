# crispen-core

Color science and grading without files, windows or devices.

## Responsibility

- `color`: gamuts, transfer functions, white balance, tone mapping, ACES 1.3 output
- `grade`: tool parameters, node graphs, keyframes
- `engine`: turns graphs into a plan of passes; `cpu` runs it and defines the result
- `analyze`, `chart`, `track`, `stabilize`, `scopes`, `lut`, `cdl`, `edl`, `yuv`

## Invariants

- Neutral parameters change nothing.
- Values outside 0–1 survive until the output transform.
- A tool added here needs its shader in `crispen-gpu` and a case in that crate's parity test.

## Entry points

`engine::plan::plan`, `engine::cpu::render`, `grade::NodeGraph`, `color::ColorSpace`
