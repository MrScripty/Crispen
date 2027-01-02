# Architecture

```
crispen-ui ──► crispen-rpc ──► crispen ──► crispen-gpu ─┐
 (window)       (HTTP, MCP)    (Session) ─► crispen-io ─┼─► crispen-core
                                        └► ocio, oiio, ofx, scene, segment
```

`Session` is the only place that changes a project. The API and the application
are layers over it, so both can do the same things, and an agent can work on the
project that is open in the window: they share one session behind a mutex.

## Color pipeline

Every frame takes the same path, in 32-bit float:

1. **Input** Code values are decoded from the clip's color space to linear light
   and converted to the project's timeline space (DaVinci Wide Gamut
   Intermediate unless changed). Nothing is clipped; video is converted
   from YUV with its values above white and below black intact.
2. **Grade** The group, clip, group and timeline graphs run in that order, in the
   timeline space. Log-encoded tools see the log signal; tools defined
   on light (temperature, exposure, blur, glow) decode it themselves.
   Inside a node, the per-pixel tools run in a fixed order: white balance,
   shadows, highlights and midtone detail, color boost, HDR wheels,
   lift/gamma/gain/offset,
   contrast, curves, log wheels, saturation and hue, RGB mixer, color slice, then
   the other hue-based tools and soft clip. DaVinci Resolve has the same order,
   only its white balance follows color boost.
3. **Output** A tone mapping suited to the display, then its gamut and transfer
   function. This happens **once**. The window presents these code
   values unchanged on a surface without sRGB conversion, and exports write the
   same values. An HDR window takes linear light instead, so its shader decodes
   the same code values: nits / 80 for PQ and HLG, with SDR white and the
   interface at 203 nits unless changed.

Rules that keep it correct:

- Color spaces are pairs of a gamut and a transfer function. Matrices are derived
  from published primaries, never typed in.
- Tools are applied analytically per pixel. Lookup tables are used only for
  curves and imported LUTs; 3D tables are interpolated tetrahedrally.
- A neutral tool leaves pixels exactly alone and costs nothing.
- `crispen-core/src/engine/cpu.rs` defines the result. The shaders mirror it and
  `crispen-gpu/tests/parity.rs` compares every tool and color space.
- `crispen-ocio/tests/color_science.rs` checks color spaces and ACES output
  against OpenColorIO, an independent implementation. The installed version
  2.1.3 has no ARRI LogC4 or Apple Log; those are tested only against the
  published formulas.
- `crispen-core/tests/resolve.rs` compares the primary controls with values
  measured in DaVinci Resolve, and ACES 2.0 with values from OpenColorIO 2.6.

## Rendering

`engine::plan` turns the graphs into a list of passes. Consecutive tools that
only look at one pixel, across nodes, become a single pass, so a long chain of
primaries and curves costs little more than one node. Blurs, noise reduction and
matte finesse add passes of their own. The plan is data: the CPU and GPU run the
same one.

Noise reduction over time makes the plan ask for neighbouring frames. Whatever
comes before the tool is applied to each of them, their movement is estimated,
and only blocks that agree are averaged. The engine loads the frames in order and
keeps them, so playback decodes one new frame per step.

Dirt removal asks for the frames before and after in the same way, and replaces
what is brighter or darker than both.

The lens is corrected first, at the size of the source. The next pass places the
source in the picture: it undoes the camera's shake, then applies the clip's
sizing. What lies outside the source stays black whatever the grade. The stabilizer
stores the measured path of the camera, not the corrections, so its settings can change
without a new analysis. Only the frames in use are measured, and only they count for
what is smooth or how far the picture is enlarged.
Mattes from other files are extra sources of the plan and get the same placement.

An object mask is a small grid, 256 cells square, for each frame. It is a rough
guide: along the outline the renderer compares each pixel with the colors that are surely
on the object and surely off it nearby, so hair and other soft edges come from the
full-size picture. How the matte follows from the colors changes slowly from place to
place, so that is worked out in a small picture and costs little. With `hair` on, a small
network (`edges.rs` in both crates) then corrects the matte in strips of the full-size
picture near the outline. Its weights are part of the program;
[hair-network.md](hair-network.md) tells how it was trained. Finding the grids takes a
neural network and a fraction of a second a frame, so it happens once, on threads
of its own, and rendering only reads the result. The network's first half studies a
picture and takes most of the time; the second half answers clicks. Both have shaders
in `crispen-gpu` (`encoder.rs` and `outline.rs`) and fall back to the CPU together.
Several pictures are in the works at the same time, so that the graphics card does not
wait for the CPU.

While an object is followed, each frame is compared with earlier ones by the memory that
the network was trained with (`recall.rs` in `crispen-segment`, `memory.rs` in
`crispen-gpu`). It keeps the frame where the user chose the object, the six before the
present one, and a short description of the object from fifteen. Every place of the new
frame looks at all of these before the second half draws the outline, and says whether
the object is in sight. Tests compare it with a separate program in double precision.
Of earlier frames, it looks at all places on and around the object. Farther away, one
place stands for four, and then for sixteen, and counts as much as they would together.
That halved the time for looking back, and the outlines of 80 test clips stayed as good.
Doing the same where the places of one frame look at each other made them worse.
Only frames in which the network is sure of the object are remembered. After the object
was hidden, a doubtful outline waits for up to twelve frames until a sure one follows.
Otherwise the network would talk itself into something similar.
What is remembered stays on the graphics card. Pictures ahead are studied meanwhile, a
little at a time, so that following never waits long.

`layers.rs` in `crispen-gpu` runs the layers of all these networks. Where the graphics
card has units that multiply matrices, large layers and attention to a whole grid take
the shaders in `matrices.wgsl`, which do the same as those in `layers.wgsl`.

Networks for noise reduction have layers of their own (`unet.rs`), since they work at
the picture's full size, tile by tile. `denoise.rs` lays out the two networks, and
`denoise_ends.wgsl` holds what happens around them: a histogram of how much pixels differ
from their neighbours at each brightness tells how strong the noise is there, and the
network gets that as an input. The network for video is Crispen's own, see
`noise-network.md`.

`between.rs` and `between.wgsl` make the frames between two others for slow clips: a search
for the best match gives the start, and small networks improve it at a growing size. See
`between-network.md`. `film.rs` in `crispen` puts clips together as an edit plays them,
for exports, the viewer and agents alike.

Without the file for that, or without a graphics card, `memory.rs` in `crispen-segment`
does the work with less. It keeps what the first half found at some places on it, and at the places elsewhere that resemble it most. If the
object goes out of sight, these tell where in the next frames it may be back. That
counts only when enough of it has been seen for a few frames, and is as close to the
object as it was before; until then nothing is stored. Frames in between get an empty
outline, unlike frames that were never reached, which have none.

Masks are kept beside the project, belong to
one clip, and are saved with it. A new selection gets a new name, which is what
makes undo work.

Parts of a face are masks too, drawn as ovals around the eyes, nose and mouth that
a small network finds on each frame.

A tool has to look the same in a small preview as at full size. Lengths are therefore
fractions of the picture's height, and filters for noise, which has the size of the
source's pixels, skip the steps that a smaller picture has already averaged away.

Dehazing takes the color of the haze from the brightest large area that is even, since
lamps and lit things can be brighter than haze but are small or uneven.

Flicker removal compares the light of each area with up to five frames on each side,
lined up along the motion, and brings it to their average. Taking as many frames
before as after leaves steady changes such as fades alone. Neighbouring frames are
brought to about the same light before the search for motion, which would otherwise
find places of equal brightness and hide the flicker.

Lens blur gathers discs in linear light from a picture shrunk so far that no disc is
wider than 24 pixels. What is in front of the focus and the rest are gathered
separately, so a sharp thing does not smear into the blur behind it and a blurred
thing in front spreads over what is sharp.

Depth is a grid of 512 cells square, found the same way, and its edges are fitted to
the picture too. It belongs to the media file, since it says nothing about a
grade. Relighting takes the lean of each surface from it. Where depth jumps, one
thing ends in front of another and there is no surface to light, so jumps count as
flat.

A 3D scene is a clip whose frames are drawn instead of decoded. `crispen-scene`
draws them with four samples a pixel, in linear Rec.709 and half float, into a
texture that enters the plan like any other source. Next to the color, each sample
keeps the number of the object it shows. An object's matte counts those samples, so
it fits the picture's smooth edges exactly; it is requested like a matte from a
file, with the scene as the file and the object as the layer. `Scope::Textures`
holds an object's texture grade: the engine runs each of its color maps through the
ordinary renderer, from sRGB to linear light and without tone mapping, and the scene
is drawn with the result. Drawn frames are cached by everything that decides what
they look like. Color textures are decoded from sRGB by our own table, because
graphics cards only do it to within 0.3 percent.

Light follows the glTF specification's metallic-roughness model. Tests hold it to a
"white furnace": in even light all around, a white surface must not be brighter or
darker than its surroundings.

A host's own picture enters at the same place (`live.rs`): a path that starts with
`live:` stands for the latest one, and object mattes are counted from the numbers
that came with it.

An OpenFX node hands the picture to its plug-in through `EffectHost`, a trait the
renderers know nothing more about. On the GPU this costs a copy to the CPU and back,
except for AI noise reduction in an export, which stays there (`GpuEffects`). Before a
frame is planned, plug-ins are asked which other frames they need, and the plan then
has them rendered up to that node. A key that is connected to the node goes along, and
the alpha that comes back is the node's own key.

Color scripts (`crispen_core::script`) are the exception: both engines run them as part of
a plan. A script is read into tokens, parsed, checked, and turned into a small language
without side effects inside of values. From that come a compute shader and steps for a
simple machine, which is the reference on the CPU. Functions are made anew for every way
in which their pointers and textures are used, because shaders have neither pointers into
constant data nor textures as values. Loops whose end is not plain are counted, so that no
script can stop the graphics card. Tests compile the same scripts with a C++ compiler,
which decides what they mean. The sources live in the project's `LutLibrary`, next to its
tables.

Results of effects are kept, up to 1 GB, and found again by what went in, so a change
after an effect does not run it again. With `FrameOptions::quick`, which the window uses,
slow effects run on a thread of their own: the picture comes without them, and
`Engine::unfinished` says that it should be rendered again. AI noise reduction then hands
its work to the GPU in small portions, so that drawing gets its turn in between. The API
and exports always wait.

Blackmagic RAW is developed by Blackmagic's library, loaded when the first clip is
opened, into its own wide-gamut log encoding. From there it is a clip like any
other. Raw settings are part of the clip, not of a grade.

Video is decoded by a decoder of the graphics card (below) or an FFmpeg process, which
stays a few frames ahead. Its YUV planes go straight to the GPU and are converted there. Exports go the other way:
the GPU packs the planes for the encoder (`to_yuv`, tested against
`YuvFormat::encode`), and rendering, reading back and encoding overlap.
Camera files store most frames as changes from earlier ones, so going back would start
at a key frame for each. Instead a stretch of frames is kept and handed out in reverse,
while the decoder works on the stretch before.

An FFmpeg process of 4K HEVC keeps one to two gigabytes. All decoders of a program
share a budget of a sixteenth of the memory (`crispen-io/src/running.rs`): the ones
unused for longest end when another needs the room, and all after half a minute
without use. The next frame starts one again. Those on the graphics card also share a
budget of its memory.

Log curves have no tag in video files. `crispen-io/src/camera.rs` reads them, and
Sony's timecode, from the notes that Sony and Panasonic cameras add.

Shot match (`crispen-core/src/matching.rs`) was measured on shots of seven shoots,
each changed by random camera settings and matched to another part of the same shot.
On shoots left out of its regression the mean error in OKLab (×100) was 5.4; it was
7.4 without a match and 8.8 with levels alone, the method before. Where colors vary much
from place to place, as under stage lights, it changes less.

Progressive ProRes, 422 and 4444, skips FFmpeg's codec. `crispen-io/src/mov.rs` reads the
coded frames from the file, `crispen-core/src/prores.rs` finds their slices, and
shaders decode them; anything the parser does not accept goes to FFmpeg. The
encoder is a shader as well. It picks the quantizer of each slice so that the
frame fits its size, starting from the choice for the frame before, and FFmpeg
only puts the frames into the file and adds the sound.

H.264 and H.265 in MP4 and QuickTime files also do without FFmpeg where an NVIDIA card can
decode them. `mov.rs` finds the coded frames, which frame each one shows, and the ones
that need no others. `nvdec.rs` hands them to the decoder library of the driver. So a jump
only costs the frames since the last key frame, of which just the wanted ones leave the
card. Starting FFmpeg and its decoder took most of the time before. Files that are
fragmented, edited or uneven, a frame that is missing or damaged, and cards without room
all lead back to FFmpeg. The card is set up once for decoding and encoding (`cuda.rs`).

H.264 and H.265 are encoded by the library of NVIDIA's driver, which
`crispen-io/src/nvenc.rs` calls directly. Going through FFmpeg took up to two
seconds to start three encoders. Groups of frames go to three sessions in turn
(`split.rs`), each starting with a key frame, so the results are joined without
encoding again. FFmpeg puts the stream into the file, and does the encoding on the
CPU where there is no such card.

Frames are found by their times in the file, so that a jump shows the same frame as
playing up to it, also when the sound starts before the picture. Files with an uneven
rate, as phones record them, are shown at a steady one: the frame before stands in for
one that is missing. Sound is placed relative to the first picture.

An export starts each frame on the GPU before it waits for the one before
(`Renderer::start_yuv`, `Pending`), and copies results on the encoder's thread, so
the GPU always has work. Frame memory is reused (`spare.rs` and the texture pool of
the renderer), because allocating it anew for each one caused stalls.

## Edits

A clip can use part of its file (`Clip::range`). Everything stored by frame,
such as keyframes, tracks and object masks, counts from the start of the file, so
trimming never moves it, and ColorTrace can carry it to another trim of the shot.
`edl` and `edit` in the core read lists into one form, in which higher tracks have
already covered lower ones; `conform` in the library finds the files. A clip's
`placement` holds its speed, gap and dissolve. `timeline` turns these into what a
joined export shows on each frame; dissolves mix finished pictures.

## Animation

A track is a parameter's JSON path and its keys. `at_frame` writes the values
into a copy of the graph before it is planned, so neither renderers nor plug-ins
know about keyframes. `Grade::change_node` is the one place where an edit at a
frame turns into keys.

## When things go wrong

`Keeper` writes a copy of unsaved work on another thread, at most every ten seconds.
Each program holds a lock on a folder of its own in `~/.local/state/crispen/recovery`.
The system lets go of it however the program ends, so the next start finds what was
left behind and offers it. Saving or quitting deletes the copy. Host programs can use
`Keeper` in the same way.

wgpu reports a full graphics card outside of the call that caused it, and would end the
program. `Context` notes such errors, and `watch` and `check` tell whether any came up
in between, so that calls can return them. A renderer then lets go of all that it keeps,
since what could not be made cannot be used, and the engine tries the frame once more.
Do not use wgpu's own `create_buffer_init`, which panics; `crispen_gpu::DeviceExt` has
one that does not.

## Shared nodes

A shared node is an ordinary corrector that carries a name. After every edit the
project brings all correctors of a name in line with the one that changed, in the
same undo step. Renderers and project files need to know nothing about it. What
belongs to one shot, namely object outlines and window tracks, stays apart.

## Files

A project is a JSON document (`.crispen`) that refers to media by path. Saving
and exporting write a temporary file and rename it, so a crash cannot leave a
damaged one under the real name.
