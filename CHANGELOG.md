# Changes

What users of Crispen notice, by version.

## 0.2.0

The first version with packages to install, for Linux on x86_64.

- Crispen is now under the Apache License 2.0. Earlier versions came under the MIT license.
- `crispen` is the application, `crispen-rpc` serves its tools to programs and agents
  without a window, and `crispen-models` downloads the optional networks.
- The [README](README.md) describes the tools, and what was compared with DaVinci
  Resolve.
- Object masks have a **Hair** switch, a small network that finds single strands and
  other fine edges.
- **AI** noise reduction for video is built in, with a network of Crispen's own that is
  more than four times as fast as the one before. `crispen-models noise` is only needed for
  stills. **Measure** and `measure_noise` find the strength that a shot needs.
- **Auto color** keeps what is plausible: fog, night and stage lights stay what they are,
  and other pictures come out nearer to a good exposure than before.
- **MIDI control surfaces** on Linux: right-click a number or a color wheel to give it a
  knob, and assign buttons in the new *Surface* tab.
- **Burned-in text** for exports: timecode, clip name, any text across the picture, and
  for agents also a logo. The Export tab shows it over the picture before.
- **Flags** on clips and **markers** with notes on frames, also read from EDL files, and a
  filter for the clips that are shown.
- **Slow motion** with new frames: a clip that plays at another speed can repeat frames,
  blend them, or follow the movement, for which Crispen has a small network of its own.
- **Edit** beside *Play* shows the clips one after another as a joined export writes
  them, with speeds, dissolves and fades. Agents use `view_edit`.
