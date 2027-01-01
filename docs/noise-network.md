# The network for noise in video

**AI** in the Detail tab cleans video with a network of Crispen's own. Its weights are in
`crates/crispen-gpu/data/noise.bin` and belong to Crispen, under Crispen's license.
Stills use DRUNet, which is a separate download.

## What it does

It reads sixteen numbers per pixel: red, green and blue of five pictures, two before and
two after the one to clean, and how strong the noise is at this brightness. What it gives
is the noise, which is subtracted. Crispen measures from the picture how the noise
depends on brightness, and the slider sets its strength on average.

It works at four sizes, from half to a sixteenth, with 64 to 256 channels: 2×2 weights to
halve and double the size, 3×3 weights in between, and sums of what each size had on the
way down with what comes back on the way up. Nothing but the first and the last step
touches the full size, where most of the time would go. Sixteen numbers in, and
multiples of 64 after that, are what the matrix units of graphics cards take at once.
There is no search for motion: the network finds by itself what moved where. It was
trained with movement up to about 18 pixels from one picture to the next, and goes by the
single picture where it cannot follow.

## What it was trained with

No photographs or footage were used, and nothing from Resolve. The pictures are the
sceneries and people that were generated for the [hair network](hair-network.md), on
this project's own computer.

Each example is a small piece of a scenery, mostly with a person in front. Both move on
their own over five pictures: they shift, turn, grow and bend. The result is stored like
finished video, like a camera's log or linear, with any contrast. Some have fine regular
patterns, or values below black and above white. Then noise is added:

- Its strength depends on brightness in a random way, from less than a level of 8 bits to a
  ninth of the full range.
- It is often coarser than a pixel, and of several sizes at once. In real 4K footage the
  grain of one pixel is much like that of the next.
- It is often nearly the same in red, green and blue, with coarser and weaker color. That is
  how recorded video has it, since cameras store color at a lower resolution.
- Some of it goes through a rounding of small waves as video compression does it, and some
  is rounded to 8 or 10 bits.

The network learns to give back the middle picture without noise.

## How well it does

Averages over five real shots of moving people with noise added, in dB, higher is closer to
the clean picture. They were not used for training, but to choose between versions of the
network. The strength is the best for each shot, and Crispen measures the noise itself:

| | FastDVDnet, used before | Crispen's own |
|---|---|---|
| Fine noise, strong and mild | 37.2, 41.6 | 37.4, 42.0 |
| The same, twice the movement | | 37.0, 41.8 |
| Coarse noise | | 35.2, 40.4 |
| Noise that went through H.264 | | 33.2, 37.2 |

FastDVDnet was trained for noise that differs from pixel to pixel. Given the exact strength of
the noise, outside of Crispen, it reaches 31.1 and 38.3 on coarse noise, where Crispen's own
reaches 35.4 and 40.5. On real 4K footage it left a fine grid and let strong colors run, which
Crispen's own does not do. The [readme](../README.md) has the comparison with Resolve.

A frame in UHD takes 35 ms on an RTX 5090 Laptop, without reading and writing files.

Things that were tried and are not used:

- Two networks in a row, as in FastDVDnet: 0.1 dB closer on fine noise, and much slower.
- Nine more layers at the two smallest sizes, and longer training with recorded noise: not
  closer on any of the tests, and 14 % slower.
- Weights in 8 bits, for a smaller program: 0.4 to 0.65 dB further away.
