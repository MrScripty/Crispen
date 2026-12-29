// What one layer of DRUNet works on: convolutions without offsets, followed by an
// optional addition and cut at zero. Channels come in groups of four.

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
    unused: u32,
}

const NOTHING: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> L: Layer;

// Where a group of channels of a pixel lies in a layer. For matrix units the channels of a
// pixel lie next to each other, and the picture has a border of one pixel where everything
// is 0. For other cards the groups of the whole picture follow each other.
fn place(size: vec2<u32>, groups: u32, at: vec2<u32>, group: u32) -> u32 {
    if FOR_UNITS { return ((at.y + 1u) * (size.x + 2u) + at.x + 1u) * groups + group; }
    return (group * size.y + at.y) * size.x + at.x;
}
