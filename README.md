# Crispen

Color grading for film and images, in the manner of the DaVinci Resolve(TM)
color page. Crispen is a library first: other programs embed it, agents drive it
over JSON-RPC or MCP, and the desktop application is optional.

Serves as the color module for Studio Whip.

![The Crispen window with a graded desert sunset: viewer, node graph, clips, color wheels, curves and scopes](docs/images/crispen.jpg)

*The desktop application. Pictures cut from CC0 panoramas by [Poly Haven](https://polyhaven.com).*

| Crate | What it is |
|---|---|
| `crispen` | **The library to embed.** Projects, undo, media, analysis, tracking, rendering, export. |
| `crispen-core` | Color science, grading tools, node graphs, scopes and the CPU reference renderer. |
| `crispen-gpu` | The same renderer as wgpu compute shaders, tested against the CPU one. |
| `crispen-braw` | Blackmagic RAW, through Blackmagic's own library if it is installed. |
| `crispen-scene` | Reads 3D scenes and draws them in scene-linear light, knowing which object covers which pixel. |
| `crispen-segment` | Finds the outline of a clicked object, and the depth of a picture, with small neural networks. |
| `crispen-io` | OpenEXR, DPX, TIFF, PNG, JPEG, sequences, and through FFmpeg video, HEIC and AVIF. |
| `crispen-rpc` | Library and program: JSON-RPC, MCP and a command line. |
| `crispen-ui` | The desktop application `crispen`. Nothing else depends on it. |
| `crispen-ocio`, `crispen-oiio` | Optional bridges to OpenColorIO and OpenImageIO (camera raw). |
| `crispen-ofx` | Runs OpenFX plug-ins as nodes. On by default in the programs. |

[docs/architecture.md](docs/architecture.md) explains the color pipeline and how
the parts fit; [docs/agents.md](docs/agents.md) is the guide to the API.

## Run

You need [Rust](https://rustup.rs/) 1.92 or later, a Vulkan, Metal or DirectX 12
GPU (without one, rendering falls back to the much slower CPU engine), a C
compiler, and `ffmpeg` with `ffprobe` on the `PATH` for video.

```bash
git clone https://github.com/MrScripty/Crispen.git && cd Crispen
./launcher.sh                    # build and open the application
./launcher.sh -- --rpc shot.mov  # … with the agent API on, and a file loaded
cargo run --release -p crispen-rpc -- serve   # no window at all
```

### Install

`make package` builds a Debian package and an archive for Linux on x86_64 in
`target/package`:

```bash
sudo apt install ./target/package/crispen_*_amd64.deb
# or, for one user and on other distributions:
tar -xzf target/package/crispen-*-linux-x86_64.tar.gz -C ~/.local --strip-components=1
```

Both hold the application `crispen`, `crispen-rpc` for programs and agents, and
`crispen-models`, which downloads the networks below. They run on systems whose C
library is at least as new as that of the one they were built on, and leave out the
optional OpenColorIO and OpenImageIO bridges.

## Embed

```rust
use crispen::{FrameOptions, Session, Target};

let mut session = Session::new();
let clip = session.import("shot.exr".as_ref(), None)?;
let look = serde_json::json!({"primaries": {"contrast": 1.15, "saturation": 1.1}});
session.set_params(Target::clip(clip), 1, &look, None)?;
let frame = session.render(clip, 0, &FrameOptions::fit(1920, 1080))?;
let rgba8 = session.read_rgba8(&frame)?;
```

`cargo run -p crispen --example grade -- in.exr out.tif` is a complete program.
A host with its own wgpu device can share it and use frames as textures without
copying (`Engine::on_gpu`). It can also hand over pictures it rendered itself, as a
texture or in memory, with a number for the object in each pixel:
`Session::set_live` returns a path to import, and `grade_layer` then grades one
object of the live view. With `default-features = false` there is no GPU code
and everything runs on the CPU.

## Tools

- **Primaries** wheels, bars, printer points and log wheels; temperature, tint, contrast, pivot,
  color boost, shadows, highlights, midtone detail; contrast pop by range of brightness;
  texture in six sizes, softer or stronger, with edges left alone, for brightness and
  color together or apart;
  adaptation from one light to another by name, temperature or CIE x and y; HDR zones,
  also your own; RGB mixer
- **Curves** per channel and luminance, also mirrored; six hue/luma/saturation
  curves; color warper for hue and saturation or chroma and luma, with a mesh or free
  pins; color slice with balance and depth; evening out, which pulls blotchy skin or a
  product in uneven light toward a picked color; LUTs
- **Secondaries** HSL, RGB, luma and 3D qualifiers; circle, rectangle, polygon,
  curve and gradient windows, soft inside and outside by different widths where drawn,
  that follow what is under them, also in perspective, and change their outline over
  time; objects selected with a click and
  followed through the shot, also after they were hidden, with a network for the edge of
  hair; the skin, eyes, lips, forehead, cheeks, chin, eyelids or teeth of a face, or what
  is under its eyes, one at a time or several retouched in one step; mattes from other
  files, OpenEXR layers and Cryptomattes; keys and matte finesse with pre- and post-filter; an edge fit that brings back sharp edges
  in keys, objects and depth; a key as the transparency of the finished picture; a
  range of depth
- **Light** a sun or a lamp that follows the shapes in the picture; rays of light out of
  bright places or what a key selects, from a place or parallel, that shimmer and show
  drifting haze; stars around
  lights, worked out from the iris and the wavelengths of light; reflections of
  everything bright between the lenses; lens flares with glare, star, streak and up to 16 reflections, which follow a
  tracked window and go out with their light
- **Framing** finding and covering dead pixels of the camera; lens correction (distortion,
  color fringes, which are also measured and removed by themselves, vignette); removal of purple
  and green halos beside bright things; stabilizer
  (smooth or locked, with a limit to how far it enlarges); pan, zoom and rotation for a clip or inside one node;
  blanking; pins and lines that pull the picture like rubber; bulge, twirl, ripples, waves, mirror
  and kaleidoscope
- **Detail** noise reduction, spatial, over time with motion compensation, and
  optionally with a neural network;
  the return of fine detail that these took, in the color and contrast of the finished grade;
  dirt and flicker removal; turning bands in skies back into gradients; taking back a camera's automatic exposure and white balance;
  patches that cover what a window, object or key selects and
  follow its track, with a place that Crispen finds or you drag; skin smoothing that keeps pores and edges; motion blur; sharpening,
  also of edges alone so that grain stays as it is; blur, also as through a prism, glow and halation, mist, grain;
  dehaze, also with a picked haze color; lens blur with the discs of round, bladed,
  anamorphic and mirror lenses, also by depth or with a tilted focus that makes a view look like a small model; the blur of a camera that moves, zooms or
  rolls; a shaken camera, from a slow sway to jolts, whose edges stay out of sight; a mosaic of squares or hexagons that hides faces and number plates
- **Styles** paint in pools of color with outlines, edges alone, a relief, a pencil sketch,
  watercolor and the lines of an old screen
- **Old television** soft and shifted color, snow, ghosts, a tape that wobbles, tears and has
  lost its coating in places, a rolling picture, and the lines and bulge of a tube;
  and the squares and ripples of strong JPEG compression
- **Across time** trails of earlier frames, which can move, grow and turn, smears over several
  frames, lights that draw lines, and the uneven steps of stop motion
- **Frame** the gates of film formats with round corners, black bars filled with the blurred
  picture, and pictures that float above a background and throw a shadow
- **Sky** another sky where a window, key or object selects the old one: a picture, a video or
  a drawn one with clouds, haze and a sun. It moves with a tracked window or the camera, the
  old sky's light goes from hair and leaves, and the scene can take on the new one's light
- **Film look** subtractive richness, rosier or more golden skin, bleach bypass, fade, split tone, vignette, light
  flicker, gate weave, dirt and scratches, with looks to start from
- **Screens** a key for green, blue and other screens that finds the screen itself, also
  where it is lit unevenly, keeps hair, glass, smoke and motion blur transparent and
  takes the screen's light out of the picture; despill on its own
- **Recovery** copies of unsaved work every few seconds, offered at the next start after
  a crash or a power cut
- **Stereoscopic 3D** a second eye with convergence and alignment, seen and exported
  as one eye, side by side, top and bottom, anaglyph or difference
- **3D scenes** seen from any side or through their cameras; graded as a whole, or object by
  object in the picture or in the textures
- **Lightbox** all clips at once next to the live viewer
- **Flags and markers** in eight colors (G and M), with notes on frames; markers of EDL
  files are read; the strip and the lightbox show only graded, flagged or marked clips, or
  those of one color or group
- **Camera raw** Blackmagic RAW with white balance, exposure, ISO and highlight
  recovery; DNG and other stills
- **Nodes** serial, parallel, layer, outside, splitter-combiner, compound, OpenFX
  plug-ins and color scripts (`.dctl`); per-node channels and 26 blend modes; nodes shared between clips; groups
  and a timeline grade; versions, stills, keyframes; grades saved for every project
- **Analysis** waveform, parade, vectorscope, histogram, CIE, with 1024 levels and
  the color matrix of the output (Rec.709 or Rec.2020); false color of the output's level
  or of the exposure in stops from middle grey, with a legend; auto balance, auto
  color, black, white and neutral pickers, shot match, 24-patch color chart match
- **Edits** trimmed clips; import from EDL (CMX 3600), AAF and Final Cut XML,
  old and new, matched by path, name and timecode; speeds, slow motion with new
  frames between those of the file, gaps, dissolves and sound in a
  joined export, which can be watched before;
  exports keep the camera's timecode;
  grades copied to the same shots of another project; a finished film split at its
  cuts; export a clip, each clip as its own file, or all as one, in a queue, with
  timecode, clip name, a watermark or a logo burned in if wanted
- **Interchange** `.cube` import and export, ASC CDL (`.cc`, `.ccc`, `.cdl`, EDL)
- **Color management** camera log spaces, ACES 2.0 and 1.3 output transforms for
  SDR and HDR, or views from an OpenColorIO config; nodes that work in another space, or
  leave the picture in one, for instance in Cineon for a film print LUT
- **HDR** PQ and HLG output and export, also with only the colors of P3 or Rec.709 inside
  Rec.2020, as streaming services ask for; HDR10 metadata: the mastering display,
  and MaxCLL and MaxFALL as measured from the finished pictures. The viewer shows them at their real
  brightness where the system gives windows an HDR (scRGB) surface: Windows, and
  Linux desktops that support it. Elsewhere it shows them converted to sRGB.

### 3D scenes

Import a glTF scene (`.gltf`, `.glb`) like any other media. Drag in the picture to
look around, with Shift to move sideways, and turn the wheel to come closer. The
Scene tab holds cameras, light, animations and the list of objects.

- The clip's nodes grade the whole picture, with every tool.
- **Grade in picture** adds a node for the selected object. Its matte is exactly
  what can be seen of the object, also in motion.
- **Grade textures** gives the object's color textures, or its plain colors, a
  grade of their own before the scene is lit, so highlights and reflections keep
  the color of the light. Maps that hold no color, such as normals and roughness,
  are left alone. **Export textures** writes the result as 16-bit PNG files; the
  scene's own files are never changed.

Click an object in the picture or in the list to select it; a double click in the
list goes there. Grades belong to the object's name, so they survive a new version
of the scene.

Blender files, FBX, OBJ, USD and Alembic open too if [Blender](https://www.blender.org/)
is installed, which converts them in the background. Set `CRISPEN_BLENDER` to its
path if it is not on the `PATH`. Scripts inside files are not run.

Finished renders work the same way when they are OpenEXR files with Cryptomattes,
which Blender, Arnold, V-Ray and others write: **Pick object** in the Key tab limits
a node to what was clicked.

### Objects, faces and depth

Selecting objects needs [SAM 2.1 Small](https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX)
(Apache 2.0, 156 MB), and following them works best with the memory of
[the same network](https://huggingface.co/facebook/sam2.1-hiera-small) (Apache 2.0,
184 MB). Depth and relighting need
[Depth Anything V2 Small](https://huggingface.co/onnx-community/depth-anything-v2-small)
(Apache 2.0, 95 MB). Face parts need
[YuNet](https://huggingface.co/opencv/face_detection_yunet) (MIT, 0.2 MB). None is
part of this repository. `make models`, or `crispen-models` where Crispen is installed,
downloads all of these to `~/.local/share/crispen/models` and checks them. To keep them
elsewhere, set `CRISPEN_MODELS` to the folder for both the download and Crispen.

**Better** in the Object tab selects and follows with
[SAM 2.1 Large](https://huggingface.co/facebook/sam2.1-hiera-large) (Apache 2.0, 898 MB),
which is optional: `make better-model` or `crispen-models better` downloads it. It needs a graphics card. Of 48
people selected with the same clicks, about three were outlined badly, against six with
the small one. It is slower, and finds hidden people again about as well as the small one,
so it can pay to select with it and turn it off to follow.

**Hair** in the Object tab finds single strands and other fine edges with a small network
that is part of Crispen; [docs/hair-network.md](docs/hair-network.md) tells how it was
made. It adds about 7 ms to a frame at HD and 20 ms at UHD.

Selecting objects and finding depth run on the graphics card if there is one, and
faces on the CPU. On a laptop with an RTX 5090, busy with other programs, the first
click took about 0.6 seconds, a click on another frame 0.2 and further clicks on the
same one a few hundredths. With little else on the card, following a person went through 23
to 24 frames of a UHD clip per second, or 7 with the larger network, while Resolve's Magic
Mask did 27, or about 13 when set to Better. Objects that fill much of the picture take
longer, since following looks at fewer places far away from the object. Depth took a twentieth of a second a
frame, and a face a tenth. Following uses the matrix units of
the card, which needs Vulkan and its extension `VK_KHR_cooperative_matrix`; without them
it went through 4 to 5 frames per second. Without a graphics card the first click takes
five seconds or more, so does each frame while following, and depth takes one to one
and a half and is less fine.

### AI noise reduction

**AI** in the Detail tab removes noise with a neural network that keeps more fine
structure than the other methods. There are two:

- Crispen's own for video. It also looks at two frames on each side, so it does the work
  of the temporal part as well. It is built in. [How it was made](docs/noise-network.md).
- [DRUNet](https://github.com/cszn/DPIR) sees one picture alone. It is used for stills,
  and for video if you turn off "AI sees other frames", which takes many times as long.
  `make denoise-model` or `crispen-models noise` downloads the
  [130 MB](https://huggingface.co/synthscript/drunet-color-onnx) file (MIT) and checks it.

Both run on the graphics card and need up to 1.4 GB of its memory. The result is kept, so
the other tools stay quick while you grade a still frame.

A camera's noise is not the same in dark and bright parts. Crispen measures from the
picture how it depends on brightness and tells the network, so one strength suits
most footage. **Measure** beside the slider finds it, from how the frame differs from those
next to it where nothing moves. On five shots with fine, coarse and compressed noise, weak
and strong, the result was 0.06 dB from that of the best strength on average, and 0.23 at most.
A still has no such frames, so there it is a rougher guide: 0.45 dB on average, 3.4 at most.

By hand, start at 0.15 for light noise and 0.4 for strong noise. Files in H.264
and H.265 often need half as much again or more, since compression leaves the noise uneven.

DRUNet's authors trained it on public collections. They include DIV2K, which is
offered for academic research only. The published network itself carries no such limit.
Judge for yourself whether that matters for your work. Crispen's own was trained with
pictures generated for it, and no footage.

### Color scripts

Scripts written for DaVinci Resolve (`.dctl`) run as nodes, on the graphics card, where
most take 1 to 3 ms for a UHD frame: Add,
then *Load a script…*. The sliders, menus and colors that a script defines appear in its
panel and can be keyframed. *Reload* reads a changed file again. A project and a saved
grade keep a copy of the script with all headers and tables that it uses.

- Everything in Resolve's language description works for scripts that change a picture:
  textures, tables (`DEFINE_LUT`, `DEFINE_CUBE_LUT`), key channels, `RAND`,
  `TIMELINE_FRAME_INDEX`, and the C that such scripts are written in, with structs,
  arrays, pointers and macros. Mistakes are shown with their line.
- Not supported are transitions, transforms built from ACES parameters
  (`DEFINE_ACES_PARAM`), encrypted `.dctle` files, recursion, and pointers that change
  what they point to. A script gets no more than 262,144 turns of its loops for a pixel;
  one that never ends is refused, or leaves the pixel black. Their 3D tables are always
  mixed trilinearly, which is Resolve's default.
- A script sees the picture in the timeline's color space, as in Resolve. Other than there,
  `RAND` gives other numbers, `_powf(0, 0)` is 1 as in C, and a result that is not a number
  becomes black.

### Control surfaces

Knobs, faders, wheels and buttons of MIDI controllers grade, on Linux. Right-click a
number and choose *Turn with a knob* or *Reset with a button*, then move the knob or press
the button. Right-click a color wheel to give it two knobs, as the ball of a grading panel
has two directions. The *Surface* tab beside the scopes lists the assignments, and has
buttons for undo, playing, the next node, clip or frame, adding nodes and more, and a
knob that moves through the clip.

Knobs act on the selected node, and window settings on the selected window. Values never
jump: an endless knob moves them in steps, and a knob with two ends moves them by the same
part of what is left on that side. Shift, or a button for it, makes steps finer.
Animated parameters get keyframes. The assignments are kept in
`~/.config/crispen/surface.json`.

It was tested with simulated MIDI data only, not with a real controller yet. Motor faders
and lights do not follow the values, and panels that do not speak MIDI, such as those of
Blackmagic Design and Tangent, do not work.

### Blackmagic RAW

Clips open when Blackmagic's library is installed, which comes with DaVinci
Resolve and with Blackmagic RAW Player. Crispen looks in their usual folders on
Linux; `CRISPEN_BRAW` names another one.

### Limits worth knowing

- Starbursts and reflections do what Resolve's Aperture Diffraction and Lens Reflections
  do, but work in linear light and have units of their own, so settings cannot be copied
  and lights keep more of their own color.
- 3D scenes need a GPU. They are drawn for grading, not as a final render: light
  comes from a picture of the surroundings, a sun, and the lamps in the file, but
  does not bounce from object to object, and only the brightest sun casts a shadow.
  Of glTF's material extensions, `unlit`, `emissive_strength` and
  `texture_transform` are used; clear coat, transmission and others are not, and
  compressed files (Draco, meshopt, KTX2) are refused.
- See-through objects are selected where they are more than half opaque. The
  object matte does not tell apart what lies behind them.
- Blender takes a moment to convert a scene, and more than a minute for thousands
  of objects, each time the project is opened. Save such scenes as `.glb`. Area
  lights become wide spots.
- OpenFX plug-ins get their pictures from normal memory and run inside the program, one
  frame at a time. They can look at up to 32 other frames, use a key that is connected to
  their node, and give a key of their own, such as the transparency from a keyer. Those
  that need OpenGL, CUDA or a second picture from the program are listed as unusable.
  While a slow one works, the window shows the picture without it.
- Blackmagic RAW works on Linux only. R3D is not supported.
- Other camera raw means what LibRaw reads (DNG, CR2, NEF, ARW …), one file per
  frame, in builds with the `oiio` feature.
- An object that goes out of sight is looked for in the frames after that, and gets no
  outline until it is back. That works well with the network's memory, which needs a
  graphics card, and less well without. A click on a head may
  select the whole person; exclude a point on the body, and the outline stays with the
  head, also when more of the person comes into view. What was hidden can still
  come back as something similar, such as another person's hat or an arm. Where one goes
  wrong, click again there and continue.
- Face parts are ovals placed by the eyes, nose and mouth, fitted to the edges in
  the picture. They hold while both eyes can be seen. Retouching smooths skin,
  brightens eyes, colors lips, cheeks and eyelids, takes off shine and whitens teeth; it
  does not reshape a face or remove single marks,
  and something in front of the face, such as a microphone, can be smoothed too.
- Depth is an estimate from single pictures. It has no unit, can be wrong, and
  misses thin things such as hair. Relighting casts no shadows, and a bright
  light can show marks along outlines.
- Drifting exposure is measured in what the camera saw. Lights that change on a stage
  count as drift too; limit the node to something in steady light
- A patch needs another place in the same frame that looks like what is around the
  covered thing. In front of a varied background there is none, and the patch shows
- Dehaze guesses the haze from the picture, so a plain, pale wall can count as haze
  too. Limit the node or lower the amount there, or pick the haze's color, which
  helps most with dim haze.
- Speeds in an edit are constant; wipes and other transitions become dissolves; compound clips and
  titles are left out. A joined export takes the first sound track of clips at
  their natural speed, in stereo.
- Cut detection finds hard cuts only, not dissolves or fades. In a test film joined
  from 187 shots of real footage it found 184 of the 186 joins and took a sudden
  change within a shot for a cut 3 times.
- HDR10 metadata goes into H.265 and ProRes 422 HQ files. There is no Dolby Vision
  or HDR10+.
- Band removal, on a picture rounded to 8 bits whose true values are known: the error in
  the sky falls from 0.29 to 0.03 steps, and grain and texture stay. Resolve's Deband
  reaches 0.12 by default and 0.06 at the best of eight settings, where 5 % of the
  grain is left. The height of the steps has to be set by hand. Blocks from strong
  compression get weaker, but do not go away.
- Dirt removal compares three frames. It leaves the first and last frame of a
  file, and dirt that stays in place for longer, as they are.
- Dead pixels are found only where the camera moves, and never if they stand close together
  or next to writing over the picture. In real clips with planted defects it found 23 to 28
  of 30 and nothing else; single colored pixels are the ones it misses. Click those.
- Flicker removal reads ten more frames, so a UHD export ran at about 16 frames a
  second with it. It does not remove narrow dark bars that roll through the picture.
- There is no HDR viewer on macOS or X11.
- The HDR viewer has not been checked on a real HDR display yet.
- Motion blur cannot tell which of two things is nearer, so a still person in
  front of a moving background gets a soft edge. In very dark, noisy areas the
  movement is a guess and can leave specks.
- Both eyes of a stereoscopic shot share one grade. Object outlines and depth come
  from the left eye. Pick colors while a single eye is shown.
- H.264 and H.265 are encoded on NVIDIA graphics cards, and otherwise on the CPU,
  which takes many times longer.
- Transparent pictures are written with straight alpha: colors are not multiplied
  by it. Choose that when a program asks.
- Of HEIC photos the ordinary picture is read. The extra brightness for HDR screens
  that phones store beside it is ignored.

## Accuracy

The controls were measured against DaVinci Resolve Studio 20.3.2 with a chart of
about half a million colors, one node, float OpenEXR in and out. Differences are
shares of the 0 to 1 signal range, for colors inside it. From -0.5 to 2, lift, gamma,
gain, saturation, hue and the RGB mixer still agree to below 0.0001.

| | Typical | Largest |
|---|---|---|
| Lift, gamma, gain, offset, their Y controls, luminance mix, saturation, hue, RGB mixer | below 0.0001 | below 0.0001 |
| Shadows, highlights and midtone detail, alone and together, on a chart with noise and hard edges in three picture sizes | 0.0002 to 0.0008 | 0.005 |
| Adaptation from the light of a bulb to D65 with CAT02, Bradford (linear), CMCCAT2000, von Kries and XYZ scaling, by their matrices, in linear light | 0.0001 | 0.0005 |
| Log wheels, at any strength and together | 0.0005 to 0.0016 | 0.002 |
| Contrast, up to 1.5 | 0.0009 | 0.002 |
| Contrast from 1.5 to 1.8 | 0.001 | 0.006 |
| Color boost, apart from Resolve's dither of up to 0.001 | below 0.0001 | 0.0002 |
| Up to nine color tools in one node, without curves | 0.002 | 0.007 for 99 percent of colors |
| HDR wheels: exposure and black offset | 0.0004 | 0.003 |
| HDR wheels: contrast from 0.5 to 2, for visible colors | below 0.0001 | 0.001 for 99 percent of colors |
| HDR wheels: balance of any strength, saturation up to 1, for colors without a channel near black | below 0.0001 | 0.0013 for 99 percent of colors |
| HDR wheels: saturation from 1.1 to 3, for such colors below 7,000 nits | below 0.0001 | 0.006 for 99 percent of colors |
| Soft clip | 0.002 | 0.002 |
| Curves | 0.001 to 0.006 | 0.022 |
| Qualifier, the key itself: HSL, RGB and Luma, also with edges that meet | 0.0001 | 0.0003 |
| 3D qualifier, inside the selection: one picked color, close to grey or far from it | below 0.001 | 0.002 to 0.008; up to 0.02 if its luminance lies between two steps |
| 3D qualifier, inside the selection: Soft and Luma shapes | below 0.001 | 0.013 |
| 3D qualifier, inside the selection: Tight shape | 0.01 | 0.04 |
| 3D qualifier, strokes added and taken away | 0.001 | 0.002; 0.02 for an outline across the steps |
| Matte: every slider, alone and combined | 0.0001 to 0.0004 | 0.004; with a strong blur 0.06 beside the frame's edge |
| Windows: circle, polygon, gradient, their opacity, inversion and rotation, and two of them added or subtracted, with the settings converted | below 0.0001 | 0.0012 |
| Keys joined from a window, a qualifier, a connected node and a key mixer, each with gain, offset, inversion and Add | below 0.0001 | below 0.0001 |
| Object mask joined with a window, a qualifier, or both | below 0.0001 | below 0.0001 |
| Layers in all 26 blend modes, and parallel nodes | below 0.00001 | below 0.0001 for colors inside the range |
| Color scripts: arithmetic, loops, textures, the mathematical functions and samples that come with Resolve | below 0.000001 | 0.00004, but where zero is divided by or compared with: Resolve's black is not quite zero |
| Tables in color scripts, as Resolve mixes entries with 8-bit weights | 0.0001 to 0.0009 | 0.0083 |
| Color slice: every control, alone and combined | below 0.0001 | 0.0015 |
| Light rays, parallel and fading, with the settings converted | 0.01 of the brightest | 0.04 |
| Light rays from a place, also converted | 0.02 to 0.03 of the brightest | 0.12 |
| Contrast pop of a photo at its strongest, in 720p, HD, UHD and upright HD, and in seven ranges of brightness, where the result stays above black | below 0.0001 | 0.0008; up to 0.26 at an end of the range with softness 0 |
| Blur, sharpening and mist, away from the border, with the settings converted | 0.0002 | 0.003 |

Camera and display encodings agree to within 0.01 percent, apart from the choices
below. The ACES 2.0 output matches OpenColorIO 2.6 with an average difference of 0.000003 or less;
Resolve's own differs from both by 0.0001 to 0.0006 on average.
`cargo test -p crispen-core --test resolve` repeats a sample of these comparisons.

Shot match has no settings to compare, only results. 56 pictures from seven shoots got
a random exposure, balance, contrast and saturation, and were matched to another moment
or part of the same shot. The mean error to the picture before that, in OKLab × 100:

| | no match | Resolve's Shot Match | Crispen |
|---|---|---|---|
| Log pictures | 7.2 | 9.9 | 5.7 |
| Rec.709 pictures | 6.7 | 7.7 | 5.3 |

Crispen learned from shots of the same shoots. With the tested shoot left out it came to
6.4 on log pictures, closer than Resolve in 71 percent of the pairs. Neither is sure to
help: 36 percent of the log pictures ended further away with Crispen, 59 percent with
Resolve.

Auto color was tested the same way, on 28 of these pictures:

| | no change | Resolve's Auto Color | Crispen |
|---|---|---|---|
| Log pictures | 6.9 | 12.7 | 5.8 |
| Rec.709 pictures | 6.2 | 10.0 | 5.8 |
| Log pictures that were right before | 0 | 11.8 | 2.8 |

Here too Crispen's limits were chosen on these shoots. Resolve also gives pictures more
contrast, which is a matter of taste and counts against it in this measure. 36 percent of the
log pictures ended further away with Crispen, 79 percent with Resolve.

Slow motion was tested by leaving out every middle picture of three and making it again, at
40 moments from ten clips that were not used while it was made. Nearness to the true
picture, and how much of its fine detail is there:

| | Crispen | Resolve, Speed Warp | Resolve, Enhanced Better | mixed |
|---|---|---|---|---|
| All | 33.6 dB | 33.8 dB | 33.6 dB | 31.3 dB |
| Fast movement | 28.7 dB | 28.4 dB | 28.3 dB | 25.4 dB |
| Slow movement | 36.2 dB | 36.5 dB | 36.4 dB | 35.0 dB |
| Fine detail | 0.79 | 0.84 | 0.68 | double edges |

[Where it goes wrong](docs/between-network.md#how-well-it-does) is known as well.

Crispen differs from Resolve on purpose here:

- An object mask and a connected key limit each other, as all selections of a node do,
  unless Add is on. Resolve adds them when the node has no window.
- Polygon windows are soft inside and outside the line by widths of their own, as in
  Resolve. With the same widths, five of them differed by up to 0.012 inside the soft
  edges, corners included. Its softness 1 is 0.164 here.
- The soft edge of a curve window is equally wide all round and smooth. Resolve fades
  between two outlines, so the width changes along the edge, and it follows the pixel
  grid; that makes a difference of about 0.02 inside the soft edge.
  Without softness, a drawn curve of 71,899 pixels differed in 65 of them, with its
  handles fitted to Resolve's picture.
- Temperature and tint work on linear light, as a filter on the lens would.
  Resolve scales the encoded signal. Tint also reaches about three times as far.
- A positive hue angle turns red toward yellow, as in the other hue tools.
- Canon Log 2 and 3 put middle grey where Canon documents it; Resolve is 10
  percent off.
- ACES and P3-DCI whites are adapted with Bradford, as the Academy does. Resolve
  uses CAT02.
- Shadows, highlights and midtone detail are computed exactly. Resolve reads them
  from a table that is shifted by half a step, which makes dark areas up to 0.001
  darker, also with midtone detail alone; that is the difference in the table above.
  `tone_reach` sets how far the three look around. 0 judges each pixel by itself,
  which is also what an exported LUT has to do.
- HDR balance and saturation work in the JzAzBz color space, like Resolve's. In
  linear light every balance tested was within 0.15 percent for every color, in
  Rec.2020, DaVinci Wide Gamut and eleven camera and ACES color spaces. Resolve
  cuts off colors above 10,000 nits (linear 100) in the saturation; Crispen keeps
  them.
- HDR contrast in Resolve also cuts off colors that no eye can see, 4 percent of
  the test colors in DaVinci Wide Gamut. Crispen keeps them.
- The hue curves work on perceptual lightness, chroma and hue. Resolve's shift
  hue, saturation and lightness of the encoded signal, so the same curve gives
  different numbers.
- Contrast and the log wheels follow the same curves as in Resolve, which reads
  them half a step too low from a table of 1024 values. That darkens by about
  0.0005 times the slope, also where a wheel does nothing. Crispen leaves it out;
  without it the wheels differ by 0.0001 for 99 percent of colors.
- Evening out leaves hues on the other side of the color wheel and neutral greys as they
  are. Resolve's Color Compressor pulls every color, and its saturation gives greys
  random hues.
- Patches: with the same source, blending came as close to the covered original as
  Resolve's Patch Replacer, on nine places in real frames. Resolve leaves finding the
  source to the user.
- Texture uses the same filter as Resolve's Texture Pop, with the same curve. Softening all
  sizes leaves a difference of 0.0025 on average on a test picture, where the effect is
  about 0.016. Strengthening is about a quarter stronger than in Resolve, which mixes 20
  levels of brightness instead of working for each pixel. Near black the two differ
  more.
- Texture of color alone removes the same as Resolve's Luma/Chroma mode at full amount:
  91 % of a small colored dot in both. At a quarter of the amount and for differences
  up to 0.03 it removes more, 64 to 89 % where Resolve removes 47 to 81 %, and it
  strengthens the faintest ones less. The sizes of color were compared for one size only.
- Skin in the film look moves the same hues as Skin Bias in Resolve's Film Look Creator, and
  no others. For colors of middle brightness and saturation the two agree within about 0.1
  stops. In dark colors Crispen does up to twice as much or more, and it changes the blue of
  strong ones further. Resolve's five named looks have no counterpart.
- **Find fringes** measures how far a lens spreads red and blue apart. Resolve's Chromatic
  Aberration Removal is set by hand. Real UHD and 6K frames whose colors were spread by
  another 3 to 9 pixels in the corners were measured to within a tenth of a pixel. It takes about a second
  per frame and looks at up to three. Purple halos around bright things have
  another cause and a tool of their own (**Purple halos**). It was only tried on halos that
  were added to pictures, not on real lenses or against Resolve.
- Styles cover the same ground as Resolve's Abstraction, Edge Detect, Emboss, Pencil Sketch,
  Scanlines and Watercolor with fewer settings. The results were not compared.
- **Original detail** is like Resolve's Detail Recovery, but always takes the detail from the
  picture as it came into the grade, not from any other. It finds the contrast that the grade
  has in each place from what both pictures share, which is only about right where a curve is
  steep and the surroundings are even. The results were not compared.
- The old television covers the signal, rolling, scan lines and tube of Resolve's Analog
  Damage. It adds the faults of tape, and leaves brightness, tint, vignette and weave to the
  other tools. It has no glow of a tube that is off, no colored lines and no mask of its own
  shape. The results were not compared.
- JPEG damage uses the transform and the tables of the standard. On a photo it is on average
  within 1 of 255 levels of a file that libjpeg saved with the same quality. It has no setting
  for the frequencies, as Resolve's JPEG Damage has.
- Sky replacement follows the settings of Resolve's; the results were not compared. Ours
  takes the new sky from a file without extra nodes, and the old sky's light out of edges. It
  sizes a picture for the whole movement, and matches the scene to the whole sky or to the
  part close by, whose reach is fixed where Resolve's can be set. Near the edge of the
  selection, gaps between leaves that have the old sky's color count as sky. Lens blur, distortion and
  grain of the new sky are the node's other tools.
- The frame tool covers Resolve's Film Gate, Drop Shadow and Blanking Fill, apart from
  stretching the edges of a picture into its bars. Prism Blur has its settings but the
  vignette, which is in the Film palette. The results were not compared.
- Trails, smears and stop motion have the main settings of Resolve's Motion Trails, Smear and
  Stop Motion. Copies that leave the picture end at its edge, where Resolve can also repeat
  or mirror it. The results were not compared.
- Pins and the lines between them pull the picture as in Resolve's Warper. Lines have corners
  or are round, but no handles, and what a closed one surrounds is held nearly, not exactly.
  The shine on ripples has no setting for its size, and ripples that overlap take a node each,
  where Resolve has five in one.
  The results were not compared.
- Contrast pop takes its size as a fraction of the picture: 0.12 · s^1.5 for Resolve's
  setting s, so 0.042 for its 0.5. The other settings are the same. The two sizes are
  rounded differently, which shows most in small pictures.
- Adaptation leaves out Resolve's two methods with a curve for blue, and its Sharp
  method, which does not follow the published matrix. It adds CAT16.
- White balance comes first in a node and works on light. In Resolve it follows color
  boost and works on the signal. Every other color tool measured here, from shadows and
  highlights to the color slice, runs in Resolve's order.
- Curves are evaluated exactly. Resolve reads them from a table that is stretched
  by 3 percent, which is most of the difference above; a sharp curve through four
  points differs by up to 0.095.
- Linear windows: a soft edge is centered on the drawn line and even on all sides.
  Resolve's reaches further out than in, by a different share on each side, though
  its guide lines are drawn evenly. The same softness therefore differs by up to
  0.38 inside the soft edge.
- Several windows: soft edges that meet are rounded off with Resolve's formula.
  Resolve applies it once more when the windows have different shapes, so changing
  one window's shape alters the edge of another; Crispen does not.
- The saturation blend mode leaves pure greys grey, where Resolve turns them red.
  Linear dodge is called Add.
- Object masks, mattes from files and depth ranges limit the rest of a node's key by
  plain multiplication, so that their edges stay exact. How Resolve joins its Magic
  Mask has not been measured.
- A 3D key looks colors up between the points of a grid of 256 steps, as Resolve
  does. Colors outside of the grid, with a channel below −0.055, have no key in
  Resolve; Crispen lets it continue.
- Color slice: Resolve leaves out changes of saturation below 0.001, Crispen makes
  them. Its hue slider at h turns colors by 180 h² degrees; Crispen takes degrees.
- Qualifier: the symmetry of the hue range shifts its softness gradually, while in
  Resolve any value but 50 makes one side hard.
- Matte: Resolve's post-filter evens out a matte, but makes a blurred edge no
  sharper. Crispen has the same one, and Edge fit beside it, which brings back
  sharp edges from the picture. A sharp key was blurred by two pixels to see how
  much of its edge comes back: the average error fell from 0.027 to 0.015 with Edge
  fit at full strength, while Resolve's post-filter raised it to 0.041. That is
  one key in one shot. The post-filter of objects and depth ranges is Edge fit.
- Hair: on ten drawn heads with loose hair, whose exact transparency is known, a matte
  along the edge was off by 8.2 percent on average with Crispen's smaller network and
  7.3 with Resolve's Magic Mask in its Better mode. With Hair turned on it came to 5.0.
  On 17 generated pictures of people that the network had not seen, the middle error was
  3.6 percent without Hair, 2.5 with it and 2.7 in Resolve, and Crispen came closer than
  Resolve on 12 of them. In 13 real clips the edges flickered a little less than in
  Resolve. Only what is connected to the object counts as its hair, but twigs or a tent's
  edge that touch a person are sometimes taken for it, and dark sunglasses can get a hole.
- Resolve's mist is Crispen's sharpening with a `sharpen_mix` below 1. The tool
  called mist spreads light instead, like a filter in front of the lens.
- Motion blur averages linear light along the path, as a camera does; Resolve
  averages the encoded signal. Both follow the same path: a shutter of 1 is one
  frame of movement, 2 is about Resolve's 100.
- The warper's web lies on perceptual hue and chroma, Resolve's on HSP, HSV, HSL
  or HSY. Judged with CIELAB on the chart of colors, pulling all saturation down
  by 30 percent changes lightness by 0.4 on average here and by 1.5 in Resolve's
  HSP; turning all hues by 10 degrees changes it by 0.15 and 0.6. Pins, the
  counterpart of Resolve's Chroma Warp, lie on the same perceptual plane, and
  their distances are measured there.
- The screen key works out how much of the screen shines through each pixel, where a
  qualifier selects a range of colors. On a rendered shot with hair, wires, glass and motion blur,
  whose transparency is known, its key is off by 0.05 on average along the edges, after a
  single command. The best 3D qualifier with despill was off by 0.14. It takes half
  transparent orange for solid yellow, as other keys of this kind do, and a subject lit
  strongly by the screen gets holes.
- Despill takes away what leans toward the screen's hue and keeps the lightness.
  Resolve lowers green to the average of red and blue, which removes all of it but
  darkens strong greens by 23 CIELAB units on average, where Crispen changes them
  by 1 and leaves about a quarter of the green.
- The shapes of the 3D qualifier are starting points for its five numbers, which
  stay free to change; Resolve chooses the softness of a shape by itself.
- Blur and sharpening continue the picture with its mirror image beyond the border, as
  Resolve does. Blurs above a radius of 0.5 in Resolve have the mirror up to a pixel
  away from the border, which changes the last few pixels by up to 0.06.

Noise reduction uses methods of its own, so the comparison is how close each comes
to the clean picture. Five real 4K shots with moving people were scaled down, which
removes most of their own noise, and given noise like a camera's. These are
averages in dB, higher is closer, with the best of the settings tried for each shot:

| | Crispen, strong noise | Resolve, strong noise | Crispen, mild noise | Resolve, mild noise |
|---|---|---|---|---|
| Untouched | 27.3 | 27.3 | 35.8 | 35.8 |
| Spatial | 35.0 | 32.2 | 40.3 | 40.0 |
| Temporal | 33.3 | 32.7 | 40.2 | 39.6 |
| Both | 36.4 | 33.6 | 41.0 | 40.8 |
| AI, one frame: DRUNet, UltraNR | 36.9 | 34.9 | 41.7 | **42.3** |
| The same and temporal | **37.5** | 36.2 | 41.8 | 41.8 |
| AI, five frames: Crispen's own | 37.4 | | 42.0 | |

UltraNR is the better choice for mild noise in single frames. With the same strength for
all five shots, Crispen's own network loses less than 0.1.

Noise is not always that fine. The same shots with the coarse noise of 4K cameras, and with
noise that went through H.264:

| | Crispen, strong noise | Resolve, strong noise | Crispen, mild noise | Resolve, mild noise |
|---|---|---|---|---|
| Coarse, untouched | 26.6 | 26.6 | 35.1 | 35.1 |
| Coarse, AI: Crispen's own, UltraNR | 35.2 | 34.1 | **40.4** | 40.2 |
| Coarse, the latter and temporal | | **35.7** | | 39.7 |
| Recorded, untouched | 24.9 | 24.9 | 33.9 | 33.9 |
| Recorded, AI: Crispen's own, UltraNR | 33.2 | 33.5 | 37.2 | **37.7** |
| Recorded, the latter and temporal | | **34.2** | | 37.4 |

On strong noise of these kinds Resolve is ahead if both of its parts work together, at the
speed in the table further down. Crispen's version was chosen with these shots at hand, which
favors it a little; they were never used for training.

Dehazing was compared on ten shots of rooms with people, to which haze of a known
color and thickness was added by their depth. This is how far the result is from the
clear picture, in CIELAB units on average, with the best strength for each shot:

| | Hazy | Crispen | Crispen, color given | Resolve | Resolve, color given |
|---|---|---|---|---|---|
| Dim haze | 16.9 | 9.5 | **6.0** | 9.6 | 9.4 |
| Medium | 24.9 | 11.1 | **7.2** | 20.2 | 20.3 |
| Bright | 33.6 | 16.0 | **8.8** | 31.6 | 31.5 |

Resolve leaves bright, even areas alone as if they were sky. In faint, dim haze it is
closer than Crispen as long as Crispen has to find the color: 6.4 against 8.5. The
haze was added with the curve of a camera. When Crispen reads the same pictures with
the curve of a display, as it does with Rec.709 video unless told otherwise, it gets
to 11.5, 13.9 and 18.9 without the color. There were no outdoor shots in the test.

Flicker was added to three shots, different in every frame. With eleven frames to
average, about 30 percent of it has to stay. Resolve's setting is the best of its
three, Light Flicker:

| | Crispen | Resolve |
|---|---|---|
| Left of flicker in the whole picture | **32%** | 43% |
| Left of flicker in patches a third of the height wide | **36%** | 46% |
| Error in fine detail, of 1000 | **3** | 8 |

Lens blur averages linear light, as a lens does, and the discs have smooth edges.
Resolve averages the encoded signal and offers its Highlights slider to make up for
the bright lights that this loses. In both, highlights make lights stand out and leave
large bright areas as they are. With a tilted focus, the blur grows evenly away from the
sharp band, as in Resolve's Tilt-Shift Blur. Crispen has no counterpart for its shapes such as
hearts, or for blurring the colors apart.

Skin smoothing was compared with Resolve's Beauty on a made-up piece of skin of 960×540
with pores, 290 spots of three sizes, soft shading and hard edges. The numbers are what is
left of each. Of 47 settings tried in Resolve, the table has the one that took most of the
spots while it kept pores and edges, and the one that took the most:

| | Crispen, size 0.024 | Beauty, Ultra | Beauty at its strongest |
|---|---|---|---|
| Pores | 79% | 88% | 83% |
| Small, medium and large spots | **43%, 29%, 41%** | 76%, 71%, 75% | 47%, 21%, 6% |
| Steepness of edges | **100%** | 90% | 59% |

Window trackers followed a flat sign through five made-up clips of 960×540 and 40
frames, in which its true position is known. The window lies a little inside the sign.
This is how far its worst corner is off, in pixels:

| | Crispen, middle frame | Crispen, worst frame | Resolve, middle frame | Resolve, worst frame |
|---|---|---|---|---|
| Turning away sideways | **0.1** | **0.3** | 16 | 27 |
| Tipping over | **0.1** | **0.1** | 13 | 25 |
| Coming closer while turning | **0.2** | **0.5** | 31 | 72 |
| Something passes in front | **0.1** | **0.2** | 17 | 24 |
| Fast, with motion blur | **5** | **16** | 19 | 37 |

"Middle" is the median over the frames. Resolve ran its Cloud Tracker with 3D on, which
moves, turns, scales and shears a window, but does not make its far side smaller.
Real things are rarely this flat, so expect less from both.

Selecting objects and estimating depth use neural networks in both, and there is no
right answer to measure against. On the same shots:

- Three or four clicks select a whole person in both, and the selections overlap by
  69 to 93 percent. One click may mean a shirt to one and its wearer to the other.
- 80 people in 1.3-second clips were selected with one to three clicks and followed while
  a wall passed in front of them; Magic Mask was set to Better, Crispen was not. Of the 68
  who are in view in the last frames, Crispen finds all 68 and Resolve 62: it misses two
  and takes somebody else four times. Of 11 others who have left by then, each takes
  somebody else for one. The last person is the head below. Crispen was developed with 32 of these people; the other 48 came afterwards, and there it is 43 of
  43 against 40. Whether a person was found was judged by comparison with the same clip
  without the wall, and by eye where that was unclear.
- Resolve is better at staying with a part: one head that came near the camera grew
  into the whole person in Crispen.
- Both order the picture by depth nearly alike, with a rank correlation of 0.97 to
  0.98, and 0.94 in a shot with a large blurred head in front. Edges lie in nearly
  the same places; Resolve shows a few more thin things, such as stands far away.

## Speed

A frame takes this long on an RTX 5090 Laptop GPU, measured while other programs
kept the machine busy (`cargo run --release -p crispen-gpu --example bench`):

| | 1080p | UHD | 8K |
|---|---|---|---|
| Color management alone | 0.3 ms | 0.8 ms | 3.1 ms |
| 3 nodes: primaries, curves and HDR wheels, a keyed window | 0.8 ms | 2.7 ms | 9.6 ms |
| 20 nodes | 1.6 ms | 7.0 ms | 25 ms |
| 3 nodes with noise reduction, sharpening and glow | 2.8 ms | 15 ms | 59 ms |
| Shadows and highlights | 0.8 ms | 3.4 ms | 14 ms |
| Skin smoothing | 3.5 ms | 14 ms | 58 ms |
| Mist | 1.5 ms | 5.6 ms | 20 ms |
| Object mask | 1.8 ms | 5.1 ms | 20 ms |
| Object mask with Hair | 8.3 ms | 24 ms | 79 ms |
| Dehaze | 2.1 ms | 5.6 ms | 19 ms |
| Lens blur, radius 2% of the height | 3.3 ms | 6.3 ms | 17 ms |
| Camera blur, a tenth of the height | 1.8 ms | 8.9 ms | 38 ms |
| Mosaic | 0.9 ms | 3.9 ms | 18 ms |
| Light rays | 3.3 ms | 7.0 ms | 17 ms |
| Lens flare | 0.9 ms | 3.1 ms | |
| Starburst | 7 ms | 10 ms | 23 ms |
| Reflections, the classic look | 3.0 ms | 6.7 ms | 21 ms |
| Reflections, the streaks | 17 ms | 22 ms | 35 ms |
| Band removal | 1.8 ms | 8.4 ms | 44 ms |
| Stylize, paint | 2.6 ms | 12 ms | 83 ms |
| Distort, 8 pins | 0.7 ms | 3.6 ms | 15 ms |
| Distort, a line across the picture | 2.0 ms | 8.3 ms | 33 ms |
| Purple halos | 2.0 ms | 5.1 ms | 17 ms |
| Original detail | 4.3 ms | 16 ms | 75 ms |
| Old television | 1.6 ms | 7.0 ms | 46 ms |
| JPEG damage | 1.5 ms | 4.1 ms | 21 ms |
| Watercolor | 4.4 ms | 15 ms | 156 ms |
| Texture, one size | 1.3 ms | 7.9 ms | 18 ms |
| Texture, all six sizes | 4.6 ms | 19 ms | 81 ms |
| Contrast pop | 1.3 ms | 5.6 ms | 26 ms |
| Patch | 3.8 ms | 9.1 ms | 52 ms |
| Motion blur | 5.9 ms | 13 ms | 71 ms |

A new frame for slow motion takes the network 23 ms at 1080p and 24 to 28 ms at UHD, where
it looks for movement at half the size.

The star of a starburst is kept between frames. After its iris was changed, the first
frame takes 10 to 50 ms longer.

Exports of 12 seconds of UHD ProRes 422 HQ, each program driven through its own
API, one right after the other and twice each. Other programs kept the processor
and the graphics card busy, which slows both down and varies the results:

| Frames per second | Crispen | Resolve Studio 20.3.2 |
|---|---|---|
| Primaries, to ProRes 422 HQ | 67 to 72 | 29 to 35 |
| Primaries, to H.264 | 101 to 108 | 68 to 70 |
| Primaries, to H.265 | 93 to 101 | 72 to 73 |
| Blur | 69 to 98 | 49 to 52 |
| Noise reduction, spatial | 53 to 64 | 16 to 17 |
| Noise reduction, temporal | 26 to 27 | 25 |
| Noise reduction, both | 23 to 25 | 6.4 |
| AI noise reduction | 18 to 19 | 8.7 to 9.1 |
| AI and temporal | 18 to 19 | 4.2 |

The pictures with primaries or blur differ by less than 0.001 on average, so the work
is the same. The noise reducers are different methods. In Crispen one network does the
work of both rows with AI; the one for single pictures is many times slower. Both
are slower without matrix units. (The two rows with AI were measured on another day
than the rest, when little else ran. Crispen's first export with AI after its start takes two
seconds more, to get the network ready.) Crispen aims at a fixed high quality in H.264
and H.265, which made its H.265 file nearly five times as large here.

Changing a grade and getting the picture back takes an agent about 40 ms with
`view_frame`. Writing the whole UHD frame as a 16-bit TIFF takes about 0.2 seconds.
Resolve took 0.33 on another day, when the machine was less busy.

A 3D scene is drawn anew for every frame. At UHD, with four samples a pixel and
graded: 1.4 ms for one object with 15,000 triangles, 2.8 ms for 2,900 objects with
1.6 million triangles together, and 12 ms for 5,400 objects.

ProRes 422 and 4444, with or without transparency, are decoded and encoded on the
graphics card. Interlaced files go through FFmpeg, which is slower.

H.264 and H.265 in MP4 and QuickTime files, 4:2:0 and 4:2:2, are decoded by the video unit
of NVIDIA graphics cards as far as the card can, to exactly the same values as on the
processor. On a busy machine that gave 170 to 200 UHD frames of H.265 a second. A jump to
another frame of a UHD camera file takes 0.04 to 0.2 seconds; through FFmpeg it took 0.45
to 1.1. FFmpeg decodes everything else, and every file that the card cannot decode.

## Develop

```bash
cargo test                  # library, API and application
make ci-lint ci-build       # everything, including the optional bridges
make package                # what others install, see "Install"
cargo run --release -p crispen-gpu --example bench
cargo run --release -p crispen --example playback -- clip.mov
```

The bridges need C++ libraries: `sudo apt install libopencolorio-dev
libopenimageio-dev`. Enable them with `--features ocio,oiio` on `crispen-ui` or
`crispen-rpc`. To use other builds of the libraries set
`CRISPEN_OCIO_PREBUILT_DIR` or `CRISPEN_OIIO_PREBUILT_DIR` to their install
prefix; see [Building Crispen](docs/building.md).

Three sets of tests need files that are not in the repository: `CRISPEN_MODELS`
for the neural networks, `CRISPEN_BRAW_CLIP` for a Blackmagic RAW clip, and
`CRISPEN_RESOLVE_LUTS` for the tables installed with DaVinci Resolve
(`/opt/resolve/LUT` on Linux), which the color encodings are compared with.

To release a version, set it in `Cargo.toml`, describe it in `CHANGELOG.md`, and push a
tag such as `v0.2.0`. GitHub then builds the packages, installs them, grades a picture
with them and prepares a draft of the release, which someone has to look at and publish.

GPU tests are skipped on machines without a GPU; `CRISPEN_REQUIRE_GPU=1` makes
them fail instead.

## License

Copyright 2026 Jeremy Bayley (a.k.a. Puma). [Apache License 2.0](LICENSE). Versions up to
January 1, 2027 came under the MIT license.
