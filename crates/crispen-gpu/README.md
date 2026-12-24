# crispen-gpu

Runs the plans of `crispen-core` as wgpu compute shaders.

## Responsibility

- Uploading pictures, running passes, reusing textures
- Measuring scopes and reading results back

## Invariants

- Results agree with the CPU engine; `tests/parity.rs` proves it for every tool.
- Shaders hold no color constants of their own: they arrive as parameters.

## Entry points

`Context::headless` or a device of your own, `Renderer::{upload, render, measure, read}`
