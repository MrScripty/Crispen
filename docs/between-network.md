# The network for frames between frames

A clip that plays slower than it was recorded needs pictures that the camera never took.
**Follow movement** beside a clip's speed makes them with a network of Crispen's
own. Its weights are in `crates/crispen-gpu/data/between.bin` and belong to Crispen,
under Crispen's license. It is developed in
[Crispen-Models](https://github.com/MrScripty/Crispen-Models).

## What it does

It gets two pictures and a moment between them, and finds three things for each pixel:
where it was in the first picture, where it will be in the last, and which of the two shows
it better. The new picture is then put together from the pixels of both at full quality,
with curves between them that keep fine detail. The network never draws anything itself,
so it cannot invent details, and colors and noise stay those of the camera.

1. A search without any learning finds roughly how far things went, for cells of 64 × 64
   pixels. Near movements, up to 170 pixels in each direction, and far ones, over 500
   pixels, are searched apart. A far one has to fit better, or else patterns that repeat,
   such as a fence, could jump. Each cell then takes the movement that it and the cells
   around it agree on best.
2. Five small networks work on from there, at a sixteenth of the size up to the full
   size. Each one gets both pictures, both moved by what is known so far, and a table of
   how well 49 to 169 other shifts would fit at each place. It answers with a correction.

Pictures wider than 2048 pixels are searched at half the size or less. Only the last step,
which moves the pixels, works at full size.

The pictures are finished ones, after the grade. So a grade is worked out once for each
frame of the file, however slow the clip is.

## What it was trained with

No photographs or footage were used, and nothing from Resolve. The pictures are the
sceneries and people that were generated for the [hair network](hair-network.md), on
this project's own computer.

Each example is a scenery with up to three things in front: people, or shapes filled
with other sceneries. Some have stripes, waves or grids. All move on their own by up to
390 pixels: they shift along a line or a curve, turn, grow and bend. Half of them are
blurred by their movement. Some become brighter or darker on the way, and some have
noise, as from a camera or from compression. Since the scene is drawn, the picture
at any moment in between is known exactly, and so is the way of each pixel, which the
network is told while it learns.

## How well it does

Of three pictures in a row, the middle one was left out and made from the other two. It
was then compared with the true one. The 40 moments come from ten private clips that
played no part while the network was made. Resolve is Studio 20.3.2.

| | Nearness, all | Slow | Medium | Fast | Fine detail |
|---|---|---|---|---|---|
| Both pictures mixed | 31.3 dB | 35.0 | 28.5 | 25.4 | 0.81, double edges |
| Resolve, Standard Better | 33.1 dB | 36.1 | 31.5 | 27.8 | 0.67 |
| Resolve, Enhanced Better | 33.6 dB | 36.4 | 32.7 | 28.3 | 0.68 |
| Resolve, Speed Warp Better | 33.8 dB | 36.5 | 33.0 | 28.4 | 0.84 |
| Crispen | 33.6 dB | 36.2 | 32.5 | 28.7 | 0.79 |

Fine detail is measured against the true picture, which has 1. On 36 other moments, by which
the network was chosen, Speed Warp was also ahead by 0.1 dB.

A classical method without learning, OpenCV's dense inverse search with both pictures mixed,
comes to 33.8 dB here, as much as Speed Warp. It keeps less fine detail, 0.68, and mixing
also averages noise away, which this measure rewards.

Where it goes wrong:

- Something large and close that crosses the picture very fast can break into blocks.
- Wide patterns that repeat and move slowly, such as waves over the whole picture, can come
  out worse than mixed pictures.
- Pictures below about 400 x 240 pixels have too few cells for the search.

## What was tried

- Without the tables, the network learned no movement at all. It blended both
  pictures, even when it was told the true way of each pixel.
- Without the search, it found the direction of fast movement but not how far it went: 42
  instead of 211 pixels in one shot, although its tables held the right answer.
- A single search over the whole distance took a pattern of 120 pixels that had moved by 36
  for one that had moved by 500.
- A larger network that also got told which picture to take was worse on real moments and
  drew grids where it was unsure. Most of its coarse layers had gone silent in training.
  Repaired, it drew fewer grids but still came out behind.
- The first of the five networks hardly moves anything, since it knows no more than the
  search before it.
- A stronger preference for short ways, or for staying near the first step's result, loses
  the movement in dark shots.
