# crispen-braw

Reads Blackmagic RAW clips through Blackmagic's own library, which is loaded at
run time. Nothing of Blackmagic's is included or needed to build; without the
library, opening a clip returns `BrawError::NotInstalled`.

```rust
let mut clip = crispen_braw::Clip::open(path, crispen_braw::Device::Fastest)?;
let pixels = clip.read(0, &RawSettings { exposure: Some(1.0), ..Default::default() })?;
```

- Frames arrive as 16-bit RGBA in Blackmagic Design Film Generation 5 and wide
  gamut. `None` in `RawSettings` means as the camera recorded it.
- Decoding uses CUDA when the library offers it, otherwise the CPU. A few frames
  are read ahead during playback.
- `abi.rs` describes the library's interfaces. Their layout differs between
  releases, so it is chosen by interface id, and unknown releases are refused.
  The 2025 layout is tested; the 2026 one follows the published header only.
- Linux only. `CRISPEN_BRAW` names the folder of the library if it is not in one
  of the usual places. `CRISPEN_BRAW_CLIP=clip.braw cargo test` runs the tests
  that need a clip.
