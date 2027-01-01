# crispen-gpu

Runs the plans of `crispen-core` as wgpu compute shaders.

## Responsibility

- Uploading pictures, running passes, reusing textures
- Measuring scopes and reading results back
- Running neural networks: `Denoiser` (Crispen's own for video, and DRUNet),
  `ObjectEncoder` (the first half of SAM 2.1), `DepthNetwork` (Depth Anything V2) and
  Crispen's own for hair. All use half precision where the graphics card has it

## Invariants

- Results agree with the CPU engine; `tests/parity.rs` proves it for every tool.
- Shaders hold no color constants of their own: they arrive as parameters.

## Entry points

`Context::headless` or a device of your own, `Renderer::{upload, render, measure, read}`
