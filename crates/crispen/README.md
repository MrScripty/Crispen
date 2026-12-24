# crispen

The library that other programs embed.

## Responsibility

- `Session`: the project, undo, media cache, analysis, rendering and exports
- Project files

## Invariants

- All changes to a project go through `Session`, which validates them and records undo.
- It knows nothing of the API or the application.
- Exports work on a copy of the project, so editing can go on.

## Entry points

`Session`, `FrameOptions`, `Target`; see `examples/grade.rs`
