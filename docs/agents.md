# Using Crispen from an agent or another program

```bash
crispen-rpc serve            # JSON-RPC and MCP on http://127.0.0.1:7340
crispen --rpc                # the same API on the project open in the window
crispen-rpc mcp              # MCP over standard input and output
```

**MCP** Point the client at `http://127.0.0.1:7340/mcp`, or have it start
`crispen-rpc mcp`. For Claude Code: `claude mcp add crispen -- crispen-rpc mcp`.
Pictures arrive as images the model can see.

**JSON-RPC 2.0** POST to `/rpc`:

```bash
curl -s localhost:7340/rpc -H 'content-type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"import_media","params":{"path":"/shots/a.mov"}}'
```

**Command line** `crispen-rpc call METHOD [JSON]` does the same and can save
pictures with `--out`. `crispen-rpc methods` lists all methods, and
`crispen-rpc methods NAME` prints one's JSON Schema.

## A grading session

```bash
crispen-rpc call import_media '{"path":"/shots/a.mov","color_space":"arri-logc4"}'
crispen-rpc call view_frame   '{"clip":1}' --out before.png
crispen-rpc call measure_frame '{"clip":1}'
crispen-rpc call describe_tools '{"tool":"primaries"}'
crispen-rpc call auto_balance '{"clip":1}'
crispen-rpc call adjust_node  '{"clip":1,"params":{"primaries":{"contrast":1.15}}}'
crispen-rpc call view_frame   '{"clip":1,"compare":true}' --out after.png
crispen-rpc call start_export '{"clip":1,"path":"/out/a.mov","format":"prores-422-hq"}'
crispen-rpc call get_exports
```

- `adjust_node` merges: name only what changes. Unknown names and values out of
  range are refused, and the node stays as it was. `describe_tools` lists the
  `limits`.
- Look with `view_frame` (final, ungraded, one node's output, its matte, or
  highlighted), judge with `measure_frame` and `view_scope`.
- How a shot is exposed tells `view_frame` with `"view": "ungraded", "false_color":
  "exposure"`: each color stands for one stop of light from middle grey, and
  `false_color.bands` in the answer lists how much of the picture has it. Use `region` to
  ask about a face alone. The same with view `final` tells what the grade does to it.
- `select_object` limits a node to the person or thing at a point, and
  `track_object` follows it through the shot, also when it is hidden for a while. A
  long track goes on in the background; `get_object` reports on it. View `highlight` to
  check, above all where it comes back. If it took the wrong outline, set `object.better`
  and select again: what was found before stays until then.
- For a color that is hard to separate, use `pick_qualifier` with `mode` `3d` and
  several points on the thing. Then look at the matte, and call it again with `how`
  `add` on what is missing and `subtract` on what should not be there.
- In front of a green or blue screen use `key_screen`, not the qualifier. It finds the
  screen itself and keeps hair, glass and smoke transparent. Then look at the `matte`:
  raise `screen.black` until the screen is black and lower `screen.white` until the
  subject is white, both no further than needed. Yellow fringes on hair go with a lower
  `screen.spare`. Leave tracking marks, stands and what lies beyond the screen out with
  windows, and reduce noise in a node before.
- A key with a rough edge: raise `qualifier.finesse.edge_fit`, which fits the edge to
  the picture; for an object or depth range that is `post_filter`. A noisy key: set
  `pre_filter` to 0.1 to 0.3 (more leaves more noise) and `denoise` to 0.1. If that is
  not enough, reduce the noise in a node before: a node selects in the picture that enters
  it, before its own noise reduction. For the hair of a person or animal turn on `object.hair`.
- `select_face` limits a node to part of a face on the whole shot: `skin`, `eyes`,
  `lips`, `forehead`, `cheeks`, `chin`, `eyelids`, `under-eyes` or `teeth`.
  `retouch_face` adds a node with a light retouch for each of the `parts` you name, or
  for the first three; change its strength with `skin.amount` in the first. Keep it
  subtle.
- `match_clip` brings a shot close to another one. Pick frames that show the same
  things; where they differ much it changes little, so finish by eye. For a look over
  several shots, put them in a group (`update_clip`) and grade with `scope`
  `group_post`. A group's grade starts without nodes; changing node 1 adds it.
- `make_compound` folds nodes that belong together, such as all for the skin, into
  one with a name. `update_compound` turns all of them off to compare.
- `save_grade` keeps a look under a name for every project, `list_grades` and
  `view_grade` show what there is, and `load_grade` gives it to a clip. Check the
  exposure and balance of the new shot first: a saved look expects a similar picture.
- `film` gives a picture the look of film: `richness`, `bleach_bypass`, `fade`,
  `split_tone`, `vignette`, and for video `flicker` and `weave`. `skin` makes skin
  rosier and brighter, or below 0 more golden and darker, and leaves other hues. Start low, about 0.3,
  in a node of its own after the balance, with `grain.amount` 0.05 and as halation
  `glow` `{"amount": 0.15, "threshold": 1.5, "radius": 0.012, "tint": [1, 0.28, 0.06]}`.
- A film print LUT wants Cineon. In one node set `transform` to `{"to": "cineon"}` and
  the `lut`; in the next one `{"from": "rec709"}`, or what the LUT gives, returns to the
  timeline's space. The print has its own highlights, so call `set_color_management`
  with `tone_map` `none`.
- `repair.bands` turns bands in skies and on walls back into gradients. It is the height of
  the steps: about 0.004 for 8-bit material in a display space, 0.002 in a log one, more
  when it was compressed. Put it into the first node, before anything raises contrast.
- `find_fringes` measures and removes red and blue fringes of the lens in a whole clip. If the
  clip shows too little, search another clip of the same lens and copy its `lens` with
  `update_clip`.
- `find_dead_pixels` covers stuck and dead pixels of the camera in a whole clip. If the
  camera stands still, search another clip of the same camera and copy its `dead_pixels`
  with `update_clip`. `mark_dead_pixel` covers one that you see.
- `repair.flicker` evens out light that changes from frame to frame, and `repair.dirt`
  removes what appears in a single frame.
- `adaptation` in `adjust_node` is for known lights: a scene in the light of bulbs is
  `{"adaptation": {"from": {"light": "a"}}}`, lamps of 4300 K are
  `{"from": {"light": "temperature", "kelvin": 4300}}`. By eye, use temperature and tint.
- `rays` lets light stream out of bright places, away from `position` (where the sun is,
  also outside of the picture) or, with `parallel`, by `angle`. Lower the `threshold` if
  nothing is bright enough, and use `from_key` with a window or object so that only
  that shines. `{"amount": 1.5, "threshold": 1, "position": [0.7, 0.2], "shimmer": 0.6}`.
- `camera_blur` is the blur of a camera that moves (`length`, `angle`), zooms (`zoom`) or
  turns (`roll`) during the exposure, in any mix. For things that move by themselves, use
  `motion_blur`.
- `camera_shake` moves the picture as if the camera was held by hand: `pan`, `tilt`, `roll`
  and `zoom` are the most it moves, `period` how many frames it takes there and back.
  `{"pan": 0.01, "tilt": 0.008, "roll": 0.3, "period": 60}` is calm,
  `{"pan": 0.03, "tilt": 0.03, "period": 8, "jolts": 1, "shutter": 0.5}` an earthquake.
- `damage` puts `dirt` and `scratches` on the film, each 0..1; `bright` is the share of
  bright ones. Together with `film` and `grain` it makes old footage.
- `mosaic` hides a face or a number plate: draw a window around it, track it, and set
  `{"mosaic": {"size": 0.04}}` on that node. Look at several frames to be sure that the
  window covers it all the time.
- `starburst` makes stars around bright lights, as a small iris does. A star is spread over
  a wide area, so `amount` is large: 20 to 100 for lights of a few pixels. Six `blades` make
  six arms, seven make fourteen. Use `from_key` with a window to choose the lights.
  `{"amount": 50, "threshold": 1, "blades": 7, "length": 0.3}`.
- `reflections` shows everything that is bright once more, scaled around the middle of the
  lens, and follows lights by itself. Each of the `elements` has a `position`: 1 is upside
  down and as large as the picture, -1 lies on the light itself. Streaks of an anamorphic
  lens: `{"amount": 1, "elements": [{"position": -1, "brightness": 3, "blur": 0.002,
  "stretch": 1.2, "color": [0.25, 0.5, 1]}]}`.
- `flare` adds the reflections of a light in the lens. Put its `position` on a light that
  is in the picture; for one that moves, track a window on it and set `follow_window`.
  With `from_light` the flare goes out when something passes in front. For an anamorphic
  lens: `{"amount": 1, "star": 0, "streak": 1.2, "stretch": 0.6}`. A list of `ghosts`
  replaces the reflections.
- `texture` makes one size of structure weaker or stronger and leaves edges alone. For
  skin: `{"fine": -0.4, "small": -0.3}`, best with a key or a window. `strength` says
  how much contrast is still texture; raise it when little happens. The sizes belong to
  the picture: `tiny` does not show in one much smaller than HD. With `"apart": true`
  these change only brightness, and `color` (six sizes, from tiny to rough) with
  `color_strength` changes colors: `{"apart": true, "color_strength": 0.3, "color": [0,
  0, 0, -0.5, -0.5, 0]}` evens out red blotches and keeps pores.
- `distort` bends the picture. `pins` pull it like rubber: each is `{"from": [x, y], "to":
  [x, y]}` in fractions of the picture, and one with both the same holds its place, such as
  `{"pins": [{"from": [0.4, 0.5], "to": [0.42, 0.47]}, {"from": [0.6, 0.5], "to": [0.6,
  0.5]}]}`. With `joined` true, a line from the pin before pulls or holds the picture along
  its whole length; `round` bends the lines. Or choose a `kind`: `bulge`, `twirl`, `ripples` (with a
  `shape` and `shine`), `waves`, `mirror` or
  `kaleidoscope`; `speed` lets waves run. A list of pins replaces the one before. Windows
  and keys of the node stay where they are.
- `stylize` turns a picture into `paint`, `outlines`, a relief (`emboss`), a `sketch` or
  `scanlines`, or into a `watercolor`. For a cartoon: `{"kind": "paint", "size": 0.01, "steps": 8, "outline": 0.8}`.
- `trails` shows other frames of a clip: `trails` of earlier ones, a `smear` over those on
  both sides, or `steps`, which hold each picture for `frames`, as in stop motion. For lights
  that draw lines: `{"kind": "trails", "frames": 10, "fade": 1.0, "blend": "lighter",
  "brighter": 0.5}`. Each frame that is looked at takes as long as one to decode.
- `gate` shows the picture in an opening. Film with round corners: `{"enabled": true,
  "ratio": 1.375, "round": 0.06}`. An old picture with black bars, filled with itself:
  `{"enabled": true, "ratio": 1.333, "fill": "picture"}`. Above a background: `{"enabled":
  true, "scale": 0.8, "color": [0.2, 0.2, 0.2], "shadow": 0.6}`.
- `tv` is a picture that was broadcast, recorded and shown long ago. A worn tape: `{"enabled":
  true, "softness": 0.25, "color_softness": 0.7, "wobble": 0.25, "tracking": 0.4, "dropouts":
  0.4}`. A weak aerial: `{"enabled": true, "noise": 0.4, "ghost": 0.35, "roll_speed": 40}`. An
  old tube: `{"enabled": true, "lines": 0.6, "line_count": 240, "curve": 0.5}`.
- `compression` leaves what a bad JPEG file has: `{"enabled": true, "quality": 10}`. A larger
  `size` is that of a small file that was enlarged, such as 0.03.
- `prism` spreads red and blue away from a `center`, and blurs: `{"distance": 0.02}`.
- `original_detail` brings back fine detail of the picture as it came into the grade, after
  noise reduction, smoothing or a style took it: `{"amount": 1.0}`. Set `size` to several
  times what was lost, `over` to keep noise out (about 0.02) and `color` to 0 against color
  noise. It may be in a later node than the tool that took the detail.
- `halos` takes away the purple that lenses leave beside bright things: `{"purple": 1.0}`,
  and `green` likewise. `size` is at least the width of the halos in picture heights. Areas of
  such colors that are wider stay; set `keep` to 0 where halos meet, as between twigs.
- `sky` puts another sky where the node's key is. Select the sky first: `select_object` for
  any sky, or `pick_qualifier` with `3d` for an even one, and look at the `matte`. Then
  either `{"kind": "picture", "path": "/skies/evening.exr"}` or a drawn one: `{"kind":
  "drawn", "cover": 0.6, "horizon": 0.55}`, with the `horizon` where it is in the picture. The
  node's other tools grade the new sky alone. Let the rest of the picture follow its light
  with `match_color` and `match_light` of 0.3 to 0.6; with `match_near` at 1 each place follows
  the sky closest to it, as below a low sun. Where sky shows between leaves, raise `gaps` to 0.05
  or 0.15, and check that no water or haze of the same color goes with it. If the camera moves, track a window on
  something far away, turn the window off (`enabled`: false) and set `follow` to `window`;
  `fit` makes a picture large enough for the whole movement.
- `contrast_pop` is strong. Start at an `amount` of 0.1 to 0.2, and look at skies, where it
  also brings out noise and the blocks of compression. `low` 0 and `high` 1 take in the
  whole picture.
- `steady_light` matches every frame of a shot to one, where the camera changed its
  exposure or white balance by itself. Do it in a node before the grade, and call it
  until it is `complete`. Read `largest_drift_in_stops`: below 0.1 there was hardly
  anything to correct.
- `measure_noise` sets `noise_reduction.ai` to what the noise of a frame needs. Do it in
  the first node, before anything that changes contrast, on a frame like most of the shot.
- `find_patch` covers what a node selects: a sign, a cable, a blemish. Put a window or an
  object on it first, a little larger than the thing, and track it if the shot moves.
  Look at the result: if the patch shows, set another `patch.source`, or `patch.fill`
  to `smooth` for something small on plain ground.
- `pick_even_out` pulls a node's colors toward the picked one: blotchy skin, a dress in
  mixed light. Limit the node to that thing first. `even_out.hue` and
  `even_out.saturation` keep the shading, `even_out.luminance` flattens it.
- `blur.sharpen_edges` keeps `blur.sharpen` off grain: only steps in level of about this
  size or more are sharpened. Start at 0.05.
- `dehaze.amount` clears haze, or adds to it below 0. Where the haze is dim or keeps a
  tint, `pick_haze` at the haziest, farthest place gives it the right color.
- `lens_blur` blurs like a lens; after `find_depth`, set `by_depth` and `focus` (0 far,
  1 near) to blur only what is nearer or farther. Without a depth, `tilt` is
  sharp along a line (`tilt_center`, `tilt_angle`) and blurs away from it, which makes
  a view from above look like a small model. `blades`, `curvature`, `oval`, `rim`
  and `mirror` shape its discs.
- A 3D scene (`import_media` with a `.glb`, `.gltf` or, with Blender installed,
  `.blend`, `.fbx`, `.obj` or USD file) is a clip whose nodes grade the whole picture.
  `get_scene` lists its objects, `pick_object` tells what is at a place, and
  `set_scene` moves the camera (`orbit`, `look_at`, `camera`) and sets the light.
  `grade_object` adds a node for one object in the picture. To grade its textures
  instead, pass `"scope": {"textures": ID}` to `adjust_node` and the other node
  methods; `export_textures` writes them to files.
- OpenEXR renders with Cryptomattes work alike: `pick_object` returns `layers`, and
  `grade_object` takes a `layer`.
- A host program can offer its own live picture. Its clips have paths such as
  `live:NAME` and objects that are found and graded like those of a render.
- `find_depth` works out how near everything in a clip is; `get_depth` reports on
  it. After that `depth` in `adjust_node` limits a node to a range of distances
  (`low` 0 and `high` 0.4 is the background) and `relight` adds a light.
- `find_cuts` tells where the shots of a finished film begin; repeat it until
  `complete` is true, then give its `cuts` to `split_clip`. It misses dissolves and
  may take a sudden movement for a cut, so look at the first frame of each shot.
- `stabilize_clip` steadies a shaky clip; repeat it until `complete` is true. It measures
  only the frames that the clip uses: after making a clip longer, call it again. It
  enlarges by `most_zoom` at most, and takes out less of the shake where that is not
  enough. Track windows after that, since steadying moves the picture under them.
- `track_window` makes a window follow what is under it, also when a flat thing such as
  a sign, screen or wall turns away. Put the window on the thing itself, not on the
  background around it. If it wobbles on something round or with little texture, turn
  `perspective` off, or `zoom` and `rotate` too. `reached` tells where it lost its hold.
- `pose_window` keeps how a window is at a frame, so that its outline can follow
  something that changes its shape. After that, `adjust_node` with a `frame` keeps what
  you change there, and the window changes evenly between those frames.
- A list in `adjust_node` replaces the one that is there. To change one entry, give its
  position: `{"windows": {"0": {"rotation": 10}}}` keeps the window's track and poses.
- To give several clips one adjustment that stays common, share a node:
  `update_node` or `add_node` with the same `shared` name. For a one-time copy use
  `copy_node`, or `copy_grade`, which with `append` keeps what is there.
- Within a node, a window, the qualifier, an object, a matte, depth and a connected key
  limit each other. To
  add one to the selection instead, set `key.qualifier_adds` or `key.input_adds`. To
  use the keys of several nodes, repeat `connect_nodes` with `key` and `add` true.
- For a cut-out, `cut_out` in `key_screen` or `connect_nodes` with `to` 0 and `key` true makes a node's key the
  picture's alpha. Export to PNG, TIFF, OpenEXR or ProRes 4444.
- `update_clip` sets `flags` and `markers`. Use them to tell people what to look at, such as
  a frame where a mask slips. `get_project` shows theirs, which tell where somebody wanted
  to look again.
- `import_edit` turns an EDL, AAF or Final Cut XML into trimmed clips; read `missing`
  and `notes` in its answer. `placement` in `update_clip` holds a clip's speed,
  gap and dissolve, which count in a joined export. With `between` set to `motion`, slow
  clips get new frames in which things are on their way; `start_export` with `at_speed`
  does that for a single clip. `view_edit` shows any frame of the edit before. `color_trace` brings the grades of the same shots from another
  project file. Frame numbers always count from the start of the file, also in
  trimmed clips, whose used frames `range` shows.
- `pick_black_point`, `pick_white_point` and `pick_white` (neutral) set a node
  from a place in the picture. Each keeps what the others set.
- `update_clip` with `raw` develops Blackmagic RAW again: white balance, exposure
  and ISO, before any grading.
- `match_chart` corrects a camera from a ColorChecker in the picture;
  `list_plugins`, `describe_plugin` and `add_effect` give access to the OpenFX
  plug-ins on the machine. If `describe_plugin` says that the `key` is optional or
  required, connect one with `connect_nodes` and `key`. The transparency that a plug-in
  gives is its node's key.
- `import_script` takes a color script in the C dialect of Resolve's DCTL files, also as
  text that you write yourself, for a look that no tool gives. Its answer has the
  `plugin` id for `add_effect`. Errors name the line. Define controls with
  `DEFINE_UI_PARAMS`, so that they can be changed with `adjust_node`:

  ```c
  DEFINE_UI_PARAMS(amount, Amount, DCTLUI_SLIDER_FLOAT, 0.5, 0.0, 1.0, 0.01)
  __DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B)
  {
      float y = p_R * 0.27f + p_G * 0.67f + p_B * 0.06f;
      return make_float3(_mix(p_R, y, amount), _mix(p_G, y, amount), _mix(p_B, y, amount));
  }
  ```
- Every change can be undone with `undo`, and appears in an open window at once.
- `start_export` with `followed_by` writes several clips, such as a whole edit,
  into one file.
- Streaming services want HDR in Rec.2020 with only the colors of P3: set
  `{"output": "rec2100-pq", "gamut_limit": "p3-d65"}` with `set_color_management`.
  `outside` in `measure_frame` tells how much of a frame has colors beyond P3 or Rec.709.
- For HDR10, set a PQ output with `set_color_management` and its `peak_nits`, and
  pass `measure_light` to `start_export` with `h265` or `prores-422-hq`.
- `burn_in` of `start_export` puts text and a logo on a copy for review:
  `{"texts": [{"text": "{clip} {timecode}"}, {"text": "Draft", "place": "center",
  "size": 0.1, "opacity": 0.3, "backing": 0}]}`. `{film}` is the joined export's own
  timecode. The grade and other exports stay without it.
- Exports run in the background, one after another in the order of their start,
  with the grades of that moment, and never replace a file unless `overwrite` is
  true. Start as many as you like; `get_exports` calls them `waiting`, `running`,
  `done`, `cancelled` or `failed`.

## Access

The server listens on this machine only and refuses requests from web pages and
for other host names. It has no password: any program running on this computer can
use it, and with it read media and write exports wherever you can.
