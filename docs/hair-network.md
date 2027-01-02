# The hair network

`object.hair` corrects the matte of an object mask along its outline with a small
network. Its weights are in `crates/crispen-core/data/edges.bin` and belong to
Crispen, under Crispen's license.

## What it does

It reads five numbers per pixel: red, green and blue as the clip stores them, the share
of the area around the pixel that lies within the object's rough outline, and the matte
that Crispen finds from the colors nearby. What it gives is added to that matte. It goes
over strips of the full-size picture near the outline, up to eight cells of the
256 by 256 outline away from it. It has only 3×3 weights, 2×2 weights to halve and
double the size, and sums, so the shaders are short, and the CPU version in
`engine/edges.rs` gives the same results to a hundredth.

It cannot find what the outline missed. If a hat or an arm is left out, add a click.

## What it was trained with

No photographs or footage of real people were used, and nothing from Resolve.

- Heads with six styles of hair, drawn in Blender for this purpose. Their transparency
  is known exactly.
- Generated pictures of people in front of a green or blue screen, made on this
  project's own computer with [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
  (Apache 2.0). Crispen's screen key cut them out. Pictures where that went wrong
  were left out.
- Backgrounds from both sources, among them many with twigs, wires and fences.

Each example puts a person on a background, with different light, color, blur, noise,
sharpening and compression. Most use an outline that Crispen's own object selection made
of such a picture, so the network learns the mistakes that really occur.
The error counts most near the outline, and three times as much for marks where nothing
is and holes in what is solid: a mark that comes and goes is more disturbing than a
missing strand.

## How well it does

Measured in the band where the edge is, in percent of full, lower is better:

| | Crispen without Hair | with Hair | Resolve, Better |
|---|---|---|---|
| 10 drawn heads, mean | 8.2 | 5.0 | 7.3 |
| 17 people, mean | 5.7 | 4.5 | 6.0 |
| 17 people, middle | 3.6 | 2.5 | 2.7 |

All got the same clicks. None of these pictures was used in training, but the 17 people
come from the same generator as those that were, and the limits below which a result
counts as empty were chosen with them. One picture has an error of about a third in both
programs, as they left out large headphones. In 13 real clips the
flicker of the edge, judged by how far a frame lies from the middle of its neighbors, was
12.8 with Hair, 13.1 without and 14.6 in Resolve.

The network alone also marks faint lines far from the object. So what it adds only counts
if it is connected to the object: in blocks of a few pixels, a strand is as strong as the
faintest block on its way there. In 130 selections from 30 real shots this took away nine
tenths of what was added away from the outline. On the 17 pictures with known transparency
it cost at most 0.04 percent of the key.

What still goes wrong: lines that touch a person, such as twigs or a tent's edge, are
sometimes taken for hair, and dark sunglasses or even sky can get a hole. That is why it is off
unless you turn it on.
