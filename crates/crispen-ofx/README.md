# crispen-ofx

An OpenFX 1.4 host for image effects.

```rust
let mut effects = crispen_ofx::Effects::default();
for plugin in effects.registry().list() {
    println!("{} {:?}", plugin.id, plugin.params);
}
effects.run("com.example.blur", &settings, &job, &mut rgba)?;
```

It looks in `OFX_PLUGIN_PATH` and the system's plug-in folder. A plug-in can be
used if it has the filter context, or the general one with a single required
input, and renders RGBA float on the CPU. `Registry::refused` says why others
cannot.

- Plug-ins get whole frames, bottom row first, in the timeline's color space.
- Parameters are JSON values. They are checked and limited to the plug-in's own
  range before it sees them. There are no keyframes.
- All calls into one plug-in take turns, so several `Effects` may share it.
- Plug-ins are native code inside this process: one that crashes takes the
  program with it.

`cargo run -p crispen-ofx --example plugins -- [FOLDER]` tries every plug-in in a
folder. `csrc/variadic.c` exists because stable Rust cannot define the C variadic
functions the standard requires.
