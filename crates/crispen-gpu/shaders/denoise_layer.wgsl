// What one layer works on: a convolution, optional additions, and a cut at zero. Channels
// come in groups of four.

struct Layer {
    // Size of the result.
    size: vec2<u32>,
    groups_in: u32,
    groups_out: u32,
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
