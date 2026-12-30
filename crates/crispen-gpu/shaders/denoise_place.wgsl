// Where a group of channels of a pixel lies in a layer. For matrix units the channels of a
// pixel lie next to each other, and the picture has a border of one pixel where everything
// is 0. For other cards the groups of the whole picture follow each other.
fn place(size: vec2<u32>, groups: u32, at: vec2<u32>, group: u32) -> u32 {
    if FOR_UNITS { return ((at.y + 1u) * (size.x + 2u) + at.x + 1u) * groups + group; }
    return (group * size.y + at.y) * size.x + at.x;
}
