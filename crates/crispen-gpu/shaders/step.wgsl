// What one step of a neural network works on, for all shaders with layers.

struct Step {
    // Grid of the result, and of what goes in.
    size: vec2<u32>,
    before: vec2<u32>,
    // Groups of four channels. Attention with many keys: from one token to the next.
    groups_in: u32,
    groups_out: u32,
    // First block of weights, and first vector of what is added to the result.
    weights: u32,
    offsets: u32,
    src: u32,
    dst: u32,
    // Where to find what else is added, or NOTHING.
    plus: u32,
    // Linear: 1 bends the result, 2 cuts off what is negative. Sum: bend it. Attention: queries are the largest of 2×2. Conv:
    // cut off what is negative, 1 before and 2 after.
    special: u32,
    heads: u32,
    // Attention: width and height of the rectangles of keys. Layers with places:
    // the step between them, and their side.
    queries: u32,
    keys: u32,
    // Attention: how many keys of a rectangle mean something, where scores are kept,
    // the first head to work on or where shares are kept, and how many together.
    count: u32,
    scores: u32,
    head: u32,
    together: u32,
    // Which keys are looked at, and how many others each stands for.
    list: u32,
}

const NOTHING: u32 = 0xffffffffu;

@group(0) @binding(0) var<uniform> S: Step;

// x times the normal distribution up to x (Abramowitz and Stegun 7.1.26).
fn bend(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let tail = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = sign(x) * (1.0 - tail * exp(-z * z));
    return x * 0.5 * (1.0 + erf);
}
