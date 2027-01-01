// What one layer works on: a convolution, optional additions, and a cut at zero. Channels
// come in groups of four.

// Groups of channels that go in and come out. Distances in memory depend on them, and matrix
// units read nearly twice as fast at distances that the shader knows when it is translated.
override GROUPS_IN: u32 = 1u;
override GROUPS_OUT: u32 = 1u;

struct Layer {
    // Size of the result.
    size: vec2<u32>,
    first_weight: u32,
    src: u32,
    dst: u32,
    // Where to find what is added, or NOTHING.
    plus: u32,
    cut: u32,
    // Numbers to add to each channel, or NOTHING, counted like weights.
    offsets: u32,
}

const NOTHING: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> L: Layer;
