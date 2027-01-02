//! Every operation an agent can perform.

use std::path::PathBuf;
#[cfg(feature = "objects")]
use std::sync::Arc;
use std::time::Duration;

use crispen::core::bands::{Band, FalseColor};
use crispen::core::cdl::Cdl;
use crispen::core::color::hdr::LightLevel;
use crispen::core::color::{Gamut, PRESETS, Transfer};
#[cfg(feature = "objects")]
use crispen::core::grade::ObjectPoint;
use crispen::core::grade::{
    Compound, Corrector, INPUT, Interpolation, NodeGraph, NodeId, NodeKind, QualifierMode, SCRIPT,
    StrokeUse, limits::tool_limits, tool_docs,
};
use crispen::core::{ColorSpace, DeadPixel, Sizing};
use crispen::io::{StillFormat, VideoFormat, encode_rgba8, ffmpeg_available};
use crispen::scene3d::{Object, SceneCamera};
#[cfg(feature = "objects")]
use crispen::segment::FacePart;
use crispen::{
    CUT_THRESHOLD, ExportFormat, ExportRequest, Eyes, FrameOptions, FrameView, Level, LightInfo,
    NodePlacement, Rendered, Scope, ScopeKind, Session, Target, TrackMotions, plot,
};
#[cfg(feature = "objects")]
use crispen::{JobState, ObjectJob, ObjectStatus, Search};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{Reply, RpcError, Shared, lock};

type Outcome = Result<Reply, RpcError>;

pub struct Method {
    pub name: &'static str,
    pub description: &'static str,
    /// Changes the project or writes files.
    pub changes: bool,
    schema: fn() -> Value,
    run: fn(&Shared, Value) -> Outcome,
}

impl Method {
    /// JSON Schema of the parameters.
    pub fn schema(&self) -> Value {
        (self.schema)()
    }
}

/// Find and run a method. Unknown parameter names are errors.
pub fn call(session: &Shared, name: &str, params: Value) -> Outcome {
    let m = all().find(|m| m.name == name).ok_or_else(|| {
        RpcError::new(
            RpcError::UNKNOWN_METHOD,
            format!("there is no method `{name}`"),
        )
    })?;
    (m.run)(session, params)
}

fn parse<T: DeserializeOwned>(params: Value) -> Result<T, RpcError> {
    serde_json::from_value(params).map_err(|e| RpcError::new(RpcError::INVALID_PARAMS, e))
}

fn schema<T: JsonSchema>() -> Value {
    let settings =
        schemars::generate::SchemaSettings::draft07().with(|s| s.inline_subschemas = true);
    let mut v = settings
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value();
    if let Some(o) = v.as_object_mut() {
        o.remove("$schema");
        o.remove("title");
        o.entry("properties").or_insert_with(|| json!({}));
    }
    v
}

macro_rules! methods {
    ($(#[$cfg:meta])* const $list:ident; $($(#[doc = $doc:literal])* $kind:ident $name:ident($params:ty) = $f:expr;)*) => {
        $(#[$cfg])*
        const $list: &[Method] = &[$(Method {
            name: stringify!($name),
            description: concat!($($doc,)*),
            changes: methods!(@$kind),
            schema: schema::<$params>,
            run: methods!(@run $kind $params, $f),
        },)*];
    };
    (@read) => { false };
    (@edit) => { true };
    (@job) => { true };
    // Waits for the work it starts without keeping others from the session.
    (@run job $params:ty, $f:expr) => {
        |session, params| {
            let p: $params = parse(params)?;
            let f: fn(&mut Session, $params) -> Result<Arc<ObjectJob>, RpcError> = $f;
            let job = f(&mut lock(session), p)?;
            object_result(job.wait(PATIENCE))
        }
    };
    (@run $kind:ident $params:ty, $f:expr) => {
        |session, params| {
            let p: $params = parse(params)?;
            let f: fn(&mut Session, $params) -> Outcome = $f;
            f(&mut lock(session), p)
        }
    };
}

/// Every method this build supports.
pub fn all() -> impl Iterator<Item = &'static Method> {
    #[cfg(not(feature = "ocio"))]
    const OCIO_METHODS: &[Method] = &[];
    #[cfg(not(feature = "ofx"))]
    const OFX_METHODS: &[Method] = &[];
    #[cfg(not(feature = "objects"))]
    const OBJECT_METHODS: &[Method] = &[];
    METHODS
        .iter()
        .chain(OBJECT_METHODS)
        .chain(OFX_METHODS)
        .chain(OCIO_METHODS)
}

methods! {
    #[cfg(feature = "ocio")]
    const OCIO_METHODS;

    /// Displays and views of an OpenColorIO config, by default the one named by the OCIO environment variable.
    read list_ocio_views(OcioConfig) = |_, p| {
        let views = crispen::ocio_views(p.config.as_deref())?;
        data(json!({"displays": views.into_iter().map(|(d, v)| json!({"display": d, "views": v})).collect::<Vec<_>>()}))
    };
    /// Use an OpenColorIO view as the project's output instead of the built-in transform. `encoding` is the color space the display expects, for example `rec709`. Set `output_lut` to an empty string in `set_color_management` to return to the built-in transform.
    edit use_ocio_view(OcioView) = |s, p| {
        let encoding = space(Some(&p.encoding))?.expect("given above");
        let lut = s.use_ocio_view(p.config.as_deref(), &p.display, &p.view, encoding)?;
        data(json!({"output_lut": lut}))
    };
}

methods! {
    #[cfg(feature = "objects")]
    const OBJECT_METHODS;

    /// Limit a node to a person or thing in the picture. `points` are positions on it, `exclude` positions that must stay off it, both as `[x, y]` fractions of the picture. A point usually selects the whole object; exclude a part to narrow it down. With `add`, the points refine what the node already has, for example on a later frame where it went wrong. Only this frame gets an outline; use `track_object` for the others. Check the result with `view_frame` and view `highlight`. `object` in `adjust_node` holds `better` (set it before selecting: a larger, optional network outlines more of what was clicked correctly, but follows at a third of the speed and hardly better, so turn it off again before `track_object` on long clips), `invert`, `shrink_grow`, `blur`, `hair`, which finds hair and other fine edges with a network, and `post_filter`, which fits the edge to the picture without one.
    job select_object(SelectObject) = |s, p| {
        let points = |list: Vec<[f32; 2]>, exclude| list.into_iter().map(move |[x, y]| ObjectPoint { x, y, exclude });
        let all: Vec<_> = points(p.points, false).chain(points(p.exclude, true)).collect();
        Ok(s.select_object(target(p.clip, p.scope), p.node, p.frame, &all, p.add)?)
    };
    /// Follow a node's selected object from a frame that has its outline to another frame, forward or backward. Takes about a twentieth of a second a frame with a graphics card, seconds without; when `state` is still `running` in the answer, follow it with `get_object`. If the object goes out of sight, the frames after it are searched for it: `missed` counts them, and once it is found the frames between get an empty outline. `lost` means it was not found again after frame `reached`; frames after that are left ungraded by this node. Check the first frames after a gap with `view_frame`, since somebody in the same clothes can be taken for the person.
    job track_object(TrackObject) = |s, p| Ok(s.track_object(target(p.clip, p.scope), p.node, p.from, p.to)?);
    /// Limit a node to part of a face on frames `from` to `to` (default: the frames in use): `face`, `skin` (without eyes, brows and lips), `eyes`, `lips`, `forehead`, `cheeks`, `chin`, `eyelids`, `under-eyes` or `teeth`. Of several faces it takes the one at `place`, `[x, y]` in fractions of the picture, on `frame` (default: `from`), or the largest there. Then grade as usual, for example `skin.amount` on skin or more `gain` on eyes. Takes a fraction of a second a frame; when `state` is still `running` in the answer, follow it with `get_object`.
    job select_face(SelectFace) = |s, p| {
        let info = s.media_info(p.clip)?;
        let [first, last] = s.project().clip(p.clip)?.span(info.frames);
        let frame = p.frame.or(p.from).unwrap_or(first);
        let range = [p.from.unwrap_or(first.min(frame)), p.to.unwrap_or(last.max(frame))];
        let part = parse(p.part.into())?;
        Ok(s.select_face(target(p.clip, p.scope), p.node, part, frame, p.place, range)?)
    };
    /// Retouch a face on frames `from` to `to` (default: the frames in use) in one step. Adds a node for each of `parts` behind the others, named after it, and `nodes` in the answer has their ids in this order. Each changes its part a little: smooths `skin` and `under-eyes` (also brighter), brightens `eyes`, gives `lips` more color and `cheeks` blush, darkens `eyelids` like eye shadow, takes shine off `forehead` and `chin`, and whitens `teeth`. Change them with `adjust_node`: `skin.amount` (0 to 1), `skin.size` for larger blemishes, `skin.texture` for pores. Which face is as in `select_face`. When `state` is still `running`, follow it with `get_object` on the first node. If no face was found, `undo` takes the nodes away again.
    edit retouch_face(RetouchFace) = |s, p| {
        let info = s.media_info(p.clip)?;
        let [first, last] = s.project().clip(p.clip)?.span(info.frames);
        let frame = p.frame.or(p.from).unwrap_or(first);
        let range = [p.from.unwrap_or(first.min(frame)), p.to.unwrap_or(last.max(frame))];
        let parts = match p.parts {
            Some(names) => names.into_iter().map(|n| parse(n.into())).collect::<Result<_, _>>()?,
            None => vec![FacePart::Skin, FacePart::Eyes, FacePart::Lips],
        };
        let (job, nodes) = s.retouch_face(target(p.clip, p.scope), frame, p.place, range, &parts)?;
        data(json!({"nodes": nodes, "state": job.status().state}))
    };
    /// Which frames have an outline of a node's object, as first and last, and how its latest selection or tracking went.
    read get_object(NodeOnly) = |s, p| {
        let t = target(p.clip, p.scope);
        let o = &s.project().grade(t)?.graph.corrector(p.node).map_err(crispen::Error::from)?.object;
        let job = s.object_jobs().iter().map(|j| j.status()).rfind(|j| j.search == Search::Object && (j.clip, j.scope, j.node) == (t.clip, t.scope, p.node));
        data(json!({"object": o, "frames": s.masks().frames(p.clip, &o.mask), "latest": job}))
    };
    /// Work out how near everything in a clip is, on frames `from` to `to` (default: the frames in use). Afterwards the tools `depth` (limit a node to a range of distances, for example to grade the background) and `relight` (add a light) work in its nodes. Takes a fraction of a second a frame; when `state` is still `running` in the answer, follow it with `get_depth`.
    job find_depth(FindDepth) = |s, p| {
        let info = s.media_info(p.clip)?;
        let [first, last] = s.project().clip(p.clip)?.span(info.frames);
        Ok(s.find_depth(p.clip, p.from.unwrap_or(first), p.to.unwrap_or(last))?)
    };
    /// Which frames of a clip have a known depth, as first and last, and how the latest search went.
    read get_depth(ClipOnly) = |s, p| {
        let file = s.project().clip(p.clip)?.path.clone();
        let job = s.object_jobs().iter().map(|j| j.status()).rfind(|j| j.search == Search::Depth && j.clip == p.clip);
        data(json!({"frames": s.masks().depth_frames(&file), "latest": job}))
    };
    /// Stop finding a clip's depth. What was found so far stays, unless `forget` is true.
    edit stop_depth(StopDepth) = |s, p| {
        s.object_jobs().iter().filter(|j| {
            let j = j.status();
            j.search == Search::Depth && j.clip == p.clip
        }).for_each(|j| j.cancel());
        if p.forget { s.clear_depth(p.clip)?; }
        ok()
    };
    /// Stop selecting or tracking a node's object. Outlines found so far stay.
    edit stop_object(NodeOnly) = |s, p| {
        let t = target(p.clip, p.scope);
        s.object_jobs().iter().filter(|j| {
            let j = j.status();
            j.search == Search::Object && (j.clip, j.scope, j.node) == (t.clip, t.scope, p.node)
        }).for_each(|j| j.cancel());
        ok()
    };
}

methods! {
    #[cfg(feature = "ofx")]
    const OFX_METHODS;

    /// OpenFX plug-ins installed on this machine that can be added as effect nodes, and those that cannot run here with the reason. Use `describe_plugin` for the parameters of one.
    read list_plugins(Nothing) = |s, _| {
        let short = |p: crispen::openfx::PluginInfo| json!({"id": p.id, "label": p.label, "group": p.group, "parameters": p.params.len()});
        let unusable = s.plugins().refused().iter().map(|(n, why)| json!({"name": n, "reason": why}));
        data(json!({
            "plugins": s.plugins().list().into_iter().map(short).collect::<Vec<_>>(),
            "unusable": unusable.collect::<Vec<_>>(),
        }))
    };
}

methods! {
    const METHODS;

    /// Program version, the rendering device, and whether video files are supported.
    read get_status(Nothing) = |s, _| data(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "device": s.device_name(),
        "video": ffmpeg_available(),
        "project": s.path(),
        "modified": s.is_modified(),
        "revision": s.revision(),
    }));

    /// The open project: clips with size, length, color space and versions; stills; LUTs; groups; color management; undo state. A clip lists `sizing`, `lens`, `placement`, `stabilizer` and the like only where they were changed.
    read get_project(Nothing) = |s, _| get_project(s);
    /// Start an empty project. Refused when there are unsaved changes unless `discard_changes` is true.
    edit new_project(NewProject) = |s, p| { guard(s, p.discard_changes)?; s.reset(); get_project(s) };
    /// Open a project file. Refused when there are unsaved changes unless `discard_changes` is true.
    edit open_project(OpenProject) = |s, p| { guard(s, p.discard_changes)?; s.open(&p.path)?; get_project(s) };
    /// Save the project, by default to the file it came from.
    edit save_project(SaveProject) = |s, p| {
        let path = p.path.or_else(|| s.path().map(Into::into));
        let path = path.ok_or_else(|| RpcError::new(RpcError::INVALID_PARAMS, "the project has no file yet; pass `path`"))?;
        s.save(&path)?;
        data(json!({"path": path}))
    };
    /// Undo the last change.
    edit undo(Nothing) = |s, _| { let done = s.undo(); data(json!({"done": done})) };
    /// Redo the last undone change.
    edit redo(Nothing) = |s, _| { let done = s.redo(); data(json!({"done": done})) };

    /// Add a still image, a numbered sequence (name it with a pattern like `shot.####.exr`) or a video. Returns the clip id used by every other method. The color space comes from the file unless given, also for Sony and Panasonic log and Blackmagic RAW; other log footage needs it, for example `arri-logc4`.
    edit import_media(ImportMedia) = |s, p| {
        let clip = s.import(&p.path, space(p.color_space.as_deref())?)?;
        clip_info(s, clip).and_then(data)
    };
    /// What a 3D scene holds: its objects with their ids, cameras and animations, and how it is seen and lit now. Import scenes (glTF or GLB) with `import_media`. The clip's grade works on the whole picture; `grade_object` grades one object in it, and the scope `{"textures": object}` in the other methods grades the object's color textures before the scene is lit.
    read get_scene(ClipOnly) = |s, p| scene_json(s, p.clip).and_then(data);
    /// Change how a 3D scene is seen and lit. Only what is given changes.
    edit set_scene(SetScene) = set_scene;
    /// What is seen at a place in the picture: the `object` of a 3D scene, or null. For OpenEXR renders with Cryptomattes, the `layers` that hold it. Counted before the clip's own sizing.
    read pick_object(PickObject) = |s, p| {
        let at = [p.x, p.y];
        if s.project().clip(p.clip)?.scene.is_none() {
            return data(json!({"object": null, "layers": s.rendered_objects(p.clip, p.frame, at)?}));
        }
        data(json!({"object": s.pick_object(p.clip, p.frame, at)?}))
    };
    /// Add a node that grades one object in the finished picture. Its matte is exactly what can be seen of it, in every frame. Name an `object` of a 3D scene, or for renders with Cryptomattes a `layer` from `pick_object` or `list_layers`. Change the grade with `adjust_node`.
    edit grade_object(GradeObject) = |s, p| {
        let node = match (p.object, p.layer) {
            (Some(object), None) => s.grade_object(p.clip, object)?,
            (None, Some(layer)) => s.grade_layer(p.clip, &layer)?,
            _ => return Err(invalid("give either `object` or `layer`")),
        };
        node_result(s, p.clip, GradeScope::Clip, node)
    };
    /// Write an object's color textures with their grade as 16-bit PNG files into a folder, and return their paths. The scene's own files are not changed.
    edit export_textures(ExportTextures) = |s, p| {
        let files = s.export_textures(p.clip, p.object, &p.folder, p.overwrite)?;
        data(json!({"files": files}))
    };
    /// Bring in an edit: a CMX 3600 EDL, an AAF (Avid Media Composer), or XML from Final Cut Pro 7 (`xmeml`, also written by Premiere Pro) or Final Cut Pro (`fcpxml`, also written by DaVinci Resolve). Adds each shot as a clip limited to the frames the edit uses, with its speed, gaps and dissolves in `placement`. `folders` are searched for the media, by file name or reel and by timecode. Shots that were not found are listed in `missing` with the reason, and what is not reproduced in `notes`.
    edit import_edit(ImportEdit) = |s, p| {
        let r = s.import_edit(&p.path, &p.folders)?;
        let clips = r.clips.iter().map(|c| clip_info(s, *c)).collect::<Result<Vec<_>, _>>()?;
        data(json!({"clips": clips, "missing": r.missing, "notes": r.notes}))
    };
    /// Copy grades from another project file to the same shots here (ColorTrace): all versions, framing, lens, stabilizer, raw settings, groups, LUTs and object outlines. Shots match by file, then by name. Replaces the present grades of the matched `clips`, or of every matched clip if none are named.
    edit color_trace(ColorTrace) = |s, p| {
        let r = s.color_trace(&p.path, &p.clips)?;
        let matched: Vec<_> = r.matched.iter().map(|(c, from)| json!({"clip": c, "from": from})).collect();
        data(json!({"matched": matched, "unmatched": r.unmatched}))
    };
    /// Remove a clip from the project. The file on disk is not touched.
    edit remove_clip(ClipOnly) = |s, p| { s.remove_clip(p.clip)?; ok() };
    /// Change a clip's name, input color space, group, used frames, framing, lens correction or raw development. Sizing fields are pan and tilt (fractions of the frame), zoom, rotation (degrees), flip_x and flip_y. `raw` develops Blackmagic RAW differently: kelvin, tint, exposure (stops), iso and highlight_recovery; null returns a field to what the camera recorded. `placement` says how the clip sits among others in a joined export: speed (frames of the file per frame of the edit, below 0 backwards), between (what to show between two frames of the file: `nearest` repeats them, `blend` shows both, `motion` makes new ones in which things are on their way, best for slow motion), and in frames gap (black before it), dissolve (out of the clip before) and fade_out (to black after it). `stabilizer` sets how a clip that `stabilize_clip` analyzed is steadied.
    edit update_clip(UpdateClip) = update_clip;
    /// Find dead and stuck pixels of the camera, which show the same in every frame, and cover them before anything else is done to the picture. Keeps those that are already covered; `found` counts the new ones. Works only if the camera moves. The clip's `dead_pixels` list them, and `update_clip` can copy them to other clips of the same camera.
    edit find_dead_pixels(ClipOnly) = |s, p| {
        let found = s.find_dead_pixels(p.clip)?;
        let all = &s.project().clip(p.clip)?.dead_pixels;
        data(json!({"found": found, "dead_pixels": all}))
    };
    /// Measure how far the lens spreads red and blue apart towards the corners, from the edges of things in up to three frames, and correct it in the whole clip. Sets `red_fringe`, `blue_fringe`, `red_edge` and `blue_edge` of the clip's `lens`, which `update_clip` can copy to other clips of the same lens. `pixels` is how far the worst color was moved in the corners; 0 means that the lens needs no correction.
    edit find_fringes(ClipOnly) = |s, p| {
        let found = s.find_fringes(p.clip)?;
        data(json!({"pixels": found.pixels, "lens": s.project().clip(p.clip)?.lens}))
    };
    /// Cover the dead pixel nearest to a place in the picture (fractions of its width and height). If one is covered there already, it is shown again instead. `covered` tells which of the two was done.
    edit mark_dead_pixel(MarkDeadPixel) = |s, p| {
        let covered = s.mark_dead_pixel(p.clip, p.frame, [p.x, p.y])?;
        let all = &s.project().clip(p.clip)?.dead_pixels;
        data(json!({"covered": covered, "dead_pixels": all}))
    };
    /// Steady a shaky clip: measures how the camera moved in the frames that the clip uses, then applies the clip's `stabilizer` settings, which `update_clip` changes. Works for up to 20 seconds per call and returns `complete`; call it again while that is false. `restart` measures again, for example after replacing the file.
    edit stabilize_clip(StabilizeClip) = |s, p| {
        if p.restart {
            s.edit(None, |project| { project.clip_mut(p.clip)?.stabilizer.path.clear(); Ok(()) })?;
        }
        let key = format!("stabilize {}", p.clip);
        let a = s.analyze_movement(p.clip, Duration::from_secs(20), Some(&key))?;
        data(json!({"analyzed": a.frames, "frames": a.of, "complete": a.is_complete()}))
    };
    /// Take back what the camera's automatic exposure or white balance did during a shot: measures how the light of a node's input drifts, and matches every frame to frame `like`. People and things that come and go do not disturb it, and a node limited to a part, say with a window on a wall, measures only that. Do this in a node before the grade. Works for up to 20 seconds per call and returns `complete`; call it again while that is false. `restart` measures again. `steady.exposure` and `steady.color` in `adjust_node` set how much of the drift goes.
    edit steady_light(MeasureLight) = |s, p| {
        let t = target(p.clip, p.scope);
        if p.restart {
            s.edit_node(t, p.node, None, |c| c.steady.stops.clear())?;
        }
        let key = format!("steady light {t:?} {}", p.node);
        let a = s.measure_light(t, p.node, p.like, &mut None, Duration::from_secs(20), Some(&key))?;
        let c = &s.project().grade(t)?.graph.corrector(p.node).map_err(crispen::Error::from)?.steady;
        let drift = c.stops.iter().flatten().fold(0.0f32, |a, v| a.max(v.abs()));
        data(json!({"measured": a.frames, "frames": a.of, "complete": a.is_complete(), "largest_drift_in_stops": drift}))
    };
    /// Find where shots begin in a finished film, within the frames the clip uses. Works for up to 20 seconds per call and returns `complete`; call it again while that is false. `cuts` lists the first frame of every shot but the first; pass it to `split_clip`. Dissolves and fades are not found, so check long shots.
    read find_cuts(FindCuts) = |s, p| {
        let threshold = p.threshold.unwrap_or(CUT_THRESHOLD);
        let found = s.find_cuts(p.clip, threshold, Duration::from_secs(20))?;
        let mut v = serde_json::to_value(&found).expect("plain data");
        v["complete"] = found.is_complete().into();
        data(v)
    };
    /// Replace a clip by one for each shot, which start at the given frames of the file. All keep the clip's grade and settings; the first keeps its id. Returns their ids in order. Export them with `followed_by` in `start_export` to get the whole film back.
    edit split_clip(SplitClip) = |s, p| data(json!({"clips": s.split_clip(p.clip, &p.at)?}));
    /// Make a clip the left eye of a stereoscopic shot by naming the right eye's file, or change how the two line up. Both eyes share the clip's grade. Look at them with `eyes` in `view_frame`.
    edit set_stereo(SetStereo) = |s, p| {
        let now = s.project().clip(p.clip)?.stereo.clone();
        if p.right.as_deref() == Some("") {
            s.set_stereo(p.clip, None, None)?;
            return clip_info(s, p.clip).and_then(data);
        }
        if now.is_none() && p.right.is_none() {
            return Err(invalid("`right` must name the right eye's file"));
        }
        let mut next = now.unwrap_or_default();
        if let Some(right) = p.right { next.right = right.into(); }
        for (v, to) in [
            (&mut next.convergence, p.convergence), (&mut next.vertical, p.vertical),
            (&mut next.rotation, p.rotation), (&mut next.zoom, p.zoom),
        ] {
            *v = to.unwrap_or(*v);
        }
        s.set_stereo(p.clip, Some(next), None)?;
        clip_info(s, p.clip).and_then(data)
    };
    /// Set the frames a second at which clips are joined by `start_export` with `followed_by`. Null uses the first clip's. `import_edit` sets it from XML.
    edit set_frame_rate(FrameRate) = |s, p| {
        s.edit(None, |project| { project.frame_rate = p.fps; Ok(()) })?;
        data(json!({"frame_rate": p.fps}))
    };
    /// Cover everything outside a width to height ratio such as 2.39 with black bars, in every clip and export. Null or 0 removes the bars.
    edit set_blanking(Blanking) = |s, p| {
        let ratio = p.ratio.filter(|r| *r != 0.0);
        if ratio.is_some_and(|r| !(0.1..=10.0).contains(&r)) {
            return Err(invalid("ratio must be 0.1 to 10"));
        }
        s.edit(None, |project| { project.blanking = ratio; Ok(()) })?;
        data(json!({"blanking": ratio}))
    };
    /// Ids and names of the built-in color spaces, plus the gamuts and transfer functions that can be combined as `gamut/transfer`.
    read list_color_spaces(Nothing) = |_, _| data(json!({
        "presets": PRESETS.iter().map(|p| json!({"id": p.id, "label": p.label})).collect::<Vec<_>>(),
        "gamuts": Gamut::ALL.iter().map(|g| g.id()).collect::<Vec<_>>(),
        "transfers": Transfer::ALL.iter().map(|t| t.id()).collect::<Vec<_>>(),
    }));
    /// Set the project's timeline space (where tools operate) and output display. `tone_map` is `auto`, `none`, `neutral`, ACES 2.0 for the output's gamut and `peak_nits` (`aces2`, or `aces2-p3-d65` and `aces2-rec709` to use only the colors of that gamut), or an ACES 1.3 output transform: `aces-sdr-video`, `aces-sdr-cinema`, `aces-1000`, `aces-2000`, `aces-4000`.
    edit set_color_management(ColorManagement) = set_color_management;

    /// What each grading tool does, its parameters and their neutral values. Read this before using `adjust_node`. Pass `tool` for just one.
    read describe_tools(DescribeTools) = describe_tools;
    /// The node graph of a clip, listing only parameters that differ from neutral. Also returns keyframes.
    read get_grade(GradeOnly) = |s, p| {
        let g = s.project().grade(target(p.clip, p.scope))?;
        let nodes: Vec<Value> = g.graph.nodes.iter().map(node_json).collect();
        let mut out = json!({"nodes": nodes, "output": g.graph.output, "alpha": g.graph.alpha, "animation": g.animation});
        if !g.graph.compounds.is_empty() {
            let all = g.graph.compounds.iter().map(|c| compound_json(&g.graph, c));
            out["compounds"] = all.collect();
        }
        data(out)
    };
    /// Change parameters of a corrector or effect node. `params` is a partial object merged into the node, for example `{"primaries": {"contrast": 1.15, "gain": {"r": 1.05}}, "curves": {"master": [[0,0],[0.5,0.55],[1,1]]}}`. Lists are replaced whole. Unknown names and values out of range are refused and leave the node unchanged. In the empty grade of a group or timeline this adds node 1. With `frame`, changed parameters that have keyframes are keyed there; without it, keyframes go on hiding the new value.
    edit adjust_node(AdjustNode) = |s, p| {
        let t = target(p.clip, p.scope);
        let params = Value::Object(p.params);
        match p.frame {
            Some(f) => s.set_params_at(t, p.node, &params, f, None)?,
            None => s.set_params(t, p.node, &params, None)?,
        }
        data(node_json(s.project().grade(t)?.graph.node(p.node).map_err(crispen::Error::from)?))
    };
    /// Layers and single channels of an OpenEXR file or sequence, to use as `matte.layer` with `adjust_node`.
    read list_layers(LayersOf) = |s, p| data(json!({"layers": s.matte_layers(&p.path)?}));
    /// Return a node's tools to neutral: those named in `tools`, or all of them.
    edit reset_node(ResetNode) = reset_node;
    /// Add a corrector node and return its id. `placement` relates it to node `beside` (default: the last node): `after`, `before`, `parallel`, `layer`, `outside` (affects what that node's key leaves out) or `splitter-combiner` (separate red, green and blue nodes; the red one is returned). Beside a node of a compound, the new one joins the compound; with `compound` instead of `beside`, it goes around the compound as if that were one node.
    edit add_node(AddNode) = |s, p| {
        let t = target(p.clip, p.scope);
        let at = placement(p.placement);
        let node = match (p.beside, p.compound) {
            (_, None) => s.add_node(t, p.beside, at)?,
            (None, Some(c)) => s.add_node_beside_compound(t, c, at)?,
            _ => return Err(invalid("give either `beside` or `compound`")),
        };
        if let Some(label) = p.label {
            s.edit_graph(t, |g| { g.node_mut(node)?.label = label; Ok(()) })?;
        }
        if let Some(name) = p.shared { s.share_node(t, node, Some(&name))?; }
        data(json!({"node": node}))
    };
    /// Delete a node and reconnect its neighbours.
    edit remove_node(NodeOnly) = |s, p| { s.edit_graph(target(p.clip, p.scope), |g| g.remove(p.node))?; ok() };
    /// Rename, enable, disable or share a node. Nodes with the same `shared` name have the same settings in every grade of the project, so that adjusting one adjusts all; a node that takes a name in use takes over its settings.
    edit update_node(UpdateNode) = |s, p| {
        s.edit_graph(target(p.clip, p.scope), |g| {
            let n = g.node_mut(p.node)?;
            n.label = p.label.unwrap_or_else(|| std::mem::take(&mut n.label));
            n.enabled = p.enabled.unwrap_or(n.enabled);
            Ok(())
        })?;
        if let Some(name) = p.shared {
            s.share_node(target(p.clip, p.scope), p.node, Some(name.as_str()).filter(|n| !n.is_empty()))?;
        }
        ok()
    };
    /// Handle several nodes as one: a compound with a `label` that can be turned off as a whole. The nodes stay in the graph and are adjusted as before. Only one of their images may be used by other nodes, and no other node may lie between them.
    edit make_compound(MakeCompound) = |s, p| {
        let t = target(p.clip, p.scope);
        let label = p.label.unwrap_or_default();
        let id = s.edit_graph(t, |g| g.make_compound(&p.nodes, &label))?;
        let g = &s.project().grade(t)?.graph;
        data(compound_json(g, g.compound(id).map_err(crispen::Error::from)?))
    };
    /// Rename a compound, or turn all of it off or on.
    edit update_compound(UpdateCompound) = |s, p| {
        s.edit_graph(target(p.clip, p.scope), |g| {
            let c = g.compound_mut(p.compound)?;
            c.label = p.label.unwrap_or_else(|| std::mem::take(&mut c.label));
            c.enabled = p.enabled.unwrap_or(c.enabled);
            Ok(())
        })?;
        ok()
    };
    /// Take a compound apart into separate nodes or, with `delete_nodes`, delete it with its nodes.
    edit remove_compound(RemoveCompound) = |s, p| {
        s.edit_graph(target(p.clip, p.scope), |g| if p.delete_nodes {
            g.remove_compound(p.compound)
        } else {
            g.dissolve_compound(p.compound)
        })?;
        ok()
    };
    /// Give a node all settings of another node, of the same or another clip.
    edit copy_node(CopyNode) = |s, p| {
        let c = s.project().grade(target(p.from_clip, p.from_scope))?.graph.corrector(p.from_node).map_err(crispen::Error::from)?.clone();
        s.edit_node(target(p.clip, p.scope), p.node, None, |n| *n = c)?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Make a node brighter or darker in printer points: `points` for red, green and blue, twelve to a stop. They add to the node's offset.
    edit printer_lights(PrinterLights) = |s, p| {
        let timeline = s.project().color.timeline;
        s.edit_node(target(p.clip, p.scope), p.node, None, |n| n.add_printer_points(timeline, p.points))?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Connect the image of node `from` to input `slot` of node `to`; node 0 is the clip itself. With `key` true, the key of `from` limits `to` instead; with `add` as well, it joins the keys already connected there. `to` 0 is the end of the graph: `from` then becomes the finished picture or, with `key`, its transparency, and `from` 0 makes it opaque again.
    edit connect_nodes(ConnectNodes) = |s, p| {
        s.edit_graph(target(p.clip, p.scope), |g| if p.to == INPUT {
            if p.key {
                return g.connect_alpha(Some(p.from).filter(|n| *n != INPUT));
            }
            if p.from != INPUT { g.node(p.from)?; }
            g.output = p.from;
            Ok(())
        } else if p.key {
            if p.add { g.add_key(p.from, p.to) } else { g.connect_key(Some(p.from), p.to) }
        } else {
            g.connect(p.from, p.to, p.slot as usize)
        })?;
        ok()
    };
    /// Copy one clip's whole grade to other clips, in place of theirs or, with `append`, behind it.
    edit copy_grade(CopyGrade) = |s, p| {
        let grade = s.project().clip(p.from)?.grade().clone();
        if p.append {
            for c in &p.to { s.append_grade(Target::clip(*c), &grade)?; }
            return ok();
        }
        s.edit(None, |project| {
            for c in &p.to { *project.clip_mut(*c)?.grade_mut() = grade.clone(); }
            Ok(())
        })?;
        ok()
    };

    /// Animate a numeric parameter, named by its path such as `primaries.gain.master` or `windows.0.center.1`; for an effect node, the plug-in's parameter, such as `amount` or `color.0`. Without `value`, the present value is keyed.
    edit set_keyframe(SetKeyframe) = |s, p| {
        let how = p.interpolation.map_or(Interpolation::Smooth, |i| match i {
            KeyInterpolation::Hold => Interpolation::Hold,
            KeyInterpolation::Linear => Interpolation::Linear,
            KeyInterpolation::Smooth => Interpolation::Smooth,
        });
        s.set_keyframe(target(p.clip, p.scope), p.node, &p.path, p.frame, p.value, how)?;
        ok()
    };
    /// Remove one keyframe, or a parameter's whole animation when `frame` is omitted.
    edit remove_keyframe(RemoveKeyframe) = |s, p| {
        s.remove_keyframe(target(p.clip, p.scope), p.node, &p.path, p.frame)?;
        ok()
    };

    /// See a frame as an image. `view` is `final`, `ungraded`, or for one node: `node` (its output), `matte` (its key in grey) or `highlight` (what it affects). `compare` puts the ungraded frame on the left. `region` [x, y, width, height] in fractions zooms in. HDR and scene-referred outputs are shown rendered for sRGB. `false_color` shows brightness as colors instead: `exposure` counts stops of light in the scene from middle grey, `levels` percent of the output; the answer's `false_color.bands` tell what each color means and the `share` of the picture that has it. With view `ungraded`, `exposure` tells how the shot was exposed.
    read view_frame(ViewFrame) = view_frame;
    /// See a frame of the edit: clips one after another with their `placement`, so with changed speeds, new frames between those of the file, gaps, dissolves and fades, as `start_export` with `followed_by` writes them. `frame` counts from the start of the edit. The answer tells its `length` and `fps`, and the `clip` and `clip_frame` that play there.
    read view_edit(ViewEdit) = |s, p| {
        let clips = match p.clips.is_empty() {
            true => s.project().clips.iter().map(|c| c.id).collect(),
            false => p.clips,
        };
        let film = s.film(&clips)?;
        if p.frame >= film.length() {
            return Err(invalid(format!("the edit has frames 0 to {}", film.length() - 1)));
        }
        let (o, space) = preview_options(s, FrameView::Final, p.max_size);
        let f = s.render_film(&film, p.frame, &o)?;
        let (clip, clip_frame) = film.at(p.frame).unzip();
        let facts = json!({
            "frame": p.frame, "length": film.length(), "fps": film.fps(),
            "clip": clip, "clip_frame": clip_frame, "revision": s.revision(),
        });
        encode_frame(s, &f, p.format, space, facts)
    };
    /// Exposure and color statistics of the finished frame per channel (red, green, blue, luma): percentiles, clipping, the direction and strength of any color cast, and the share of pixels with colors `outside` of Rec.709 and P3.
    read measure_frame(FrameOnly) = |s, p| {
        let f = s.render(p.clip, p.frame, &FrameOptions::fit(1920, 1920))?;
        let scopes = s.scopes(&f)?;
        let mut v = serde_json::to_value(scopes.statistics()).expect("plain data");
        v["outside"] = json!({"rec709": scopes.outside(Gamut::Rec709), "p3-d65": scopes.outside(Gamut::P3D65)});
        v["channels"] = json!(["red", "green", "blue", "luma"]);
        v["encoding"] = s.project().color.output.space.id().into();
        data(v)
    };
    /// See a scope of the finished frame as an image: `waveform`, `parade`, `vectorscope`, `histogram` or `cie`.
    read view_scope(ViewScope) = |s, p| {
        let f = s.render(p.clip, p.frame, &FrameOptions::fit(1920, 1920))?;
        let kind = match p.scope_kind {
            Plot::Waveform => ScopeKind::Waveform,
            Plot::Parade => ScopeKind::Parade,
            Plot::Vectorscope => ScopeKind::Vectorscope,
            Plot::Histogram => ScopeKind::Histogram,
            Plot::Cie => ScopeKind::Cie,
        };
        let gamut = s.project().color.output.space.gamut;
        let (w, h, px) = plot(&s.scopes(&f)?, kind, gamut);
        picture(StillFormat::Png8, w, h, px, ColorSpace::SRGB, json!({"scope_kind": kind}))
    };
    /// Read the color at a position (fractions of the picture): entering the node, as hue/saturation/luminance for the qualifier (`key`) and for the hue curves, and as finally displayed.
    read sample_color(SampleColor) = |s, p| {
        let v = s.sample(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y])?;
        data(serde_json::to_value(v).expect("plain data"))
    };

    /// Remove an overall color cast with the node's temperature and tint.
    edit auto_balance(NodeFrame) = |s, p| { s.auto_balance(target(p.clip, p.scope), p.node, p.frame)?; node_result(s, p.clip, p.scope, p.node) };
    /// Set black level, white level and channel balance from the picture. Replaces the node's lift, gamma, gain and offset.
    edit auto_color(NodeFrame) = |s, p| { s.auto_color(target(p.clip, p.scope), p.node, p.frame)?; node_result(s, p.clip, p.scope, p.node) };
    /// Balance temperature and tint so the picked position becomes neutral grey.
    edit pick_white(SampleColor) = |s, p| { s.pick_white(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y])?; node_result(s, p.clip, p.scope, p.node) };
    /// Make the picked position neutral black with the node's lift. Pick the darkest thing that should be black.
    edit pick_black_point(SampleColor) = |s, p| { s.pick_level(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y], Level::Black)?; node_result(s, p.clip, p.scope, p.node) };
    /// Make the picked position neutral diffuse white with the node's gain. Pick the brightest thing that should be plain white, not a lamp.
    edit pick_white_point(SampleColor) = |s, p| { s.pick_level(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y], Level::White)?; node_result(s, p.clip, p.scope, p.node) };
    /// Set `noise_reduction.ai`, the strength of the neural noise reduction, to what the noise of this frame needs. The frames next to it tell noise from detail; a still alone is a rougher guide. Choose a frame like most of the shot, and not one beside a cut or a flash.
    edit measure_noise(NodeFrame) = |s, p| { s.measure_noise(target(p.clip, p.scope), p.node, p.frame)?; node_result(s, p.clip, p.scope, p.node) };
    /// Clear the haze in a node, whose color is that at the picked position: the haziest, farthest place without a lamp or a lit thing in it, often just above the horizon. Sets `dehaze.color`, and `dehaze.amount` if that is 0. `dehaze` finds the color itself while it is black, so use this where that goes wrong.
    edit pick_haze(SampleColor) = |s, p| { s.pick_haze(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y])?; node_result(s, p.clip, p.scope, p.node) };
    /// Pull the colors of a node toward the one at the picked position, to even out blotchy skin or a product in uneven light. Limit the node to that thing first, with a key, a window or an object. Sets `even_out.color`, and hue and saturation to 0.5 if all amounts are 0; `even_out.luminance` flattens shading as well.
    edit pick_even_out(SampleColor) = |s, p| { s.pick_even_out(target(p.clip, p.scope), p.node, p.frame, [p.x, p.y])?; node_result(s, p.clip, p.scope, p.node) };
    /// Cover what a node's key selects, such as a blemish, a sign or a cable, with a place found nearby that looks alike, blended into the light around it. Limit the node to that thing first, a little larger than it is, with a window (track it if the shot moves) or an object. Sets `patch`; for another place change `patch.source`, and for small things on plain ground try `patch.fill` `smooth`.
    edit find_patch(NodeFrame) = |s, p| { s.find_patch(target(p.clip, p.scope), p.node, p.frame)?; node_result(s, p.clip, p.scope, p.node) };
    /// Adjust a node so its picture resembles the graded frame of a reference clip. Two views of the same things are matched closely; the more the pictures differ in what they show, the more careful the change. Choose frames that show the same things, and check the result with `view_frame`.
    edit match_clip(MatchClip) = |s, p| {
        s.match_shot(target(p.clip, p.scope), p.node, p.frame, p.reference, p.reference_frame)?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Correct a camera with a 24-patch color chart (ColorChecker Classic) visible in the picture. `corners` are the outer corners of the patches as fractions of the picture, clockwise from the dark skin patch: dark skin, bluish green, black, white. The correction goes into `node` if that is still neutral, otherwise into a new node before it. Returns the mean color difference (CIE76) before and after.
    edit match_chart(MatchChart) = |s, p| {
        let m = s.match_chart(target(p.clip, p.scope), p.node, p.frame, p.corners)?;
        data(serde_json::to_value(m).expect("plain data"))
    };
    /// Limit a node to the colors found at the given positions. `mode` is `hsl` (default), `rgb`, `luma` or `3d`. A `3d` key can be refined with more calls: `how` is `replace` (default), `add` or `subtract`. Check the result with `view_frame` and view `matte`.
    edit pick_qualifier(PickQualifier) = |s, p| {
        let mode = match p.mode {
            KeyMode::Hsl => QualifierMode::Hsl,
            KeyMode::Rgb => QualifierMode::Rgb,
            KeyMode::Luma => QualifierMode::Luma,
            KeyMode::ThreeD => QualifierMode::ThreeD,
        };
        let how = match p.how {
            StrokeHow::Replace => StrokeUse::Replace,
            StrokeHow::Add => StrokeUse::Add,
            StrokeHow::Subtract => StrokeUse::Subtract,
        };
        s.pick_qualifier(target(p.clip, p.scope), p.node, p.frame, &p.points, mode, how)?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Cut out what stands in front of a green or blue screen, the best key for that: hair, glass, smoke and motion blur keep their transparency, and the screen's light goes from the picture. The node's key is then the subject. Without `points` the node finds the screen itself, also where it is lit unevenly; give one to three on the bare, evenly lit screen if that goes wrong. `cut_out` also makes the finished picture transparent, for export to ProRes 4444, OpenEXR, TIFF or PNG. Look at the `matte` of the node: raise `screen.black` if the screen is not black, lower `screen.white` if the subject is not white. To leave things like stands out, add a window. Reduce noise in a node before.
    edit key_screen(KeyScreen) = |s, p| {
        s.key_screen(target(p.clip, p.scope), p.node, p.frame, &p.points, p.cut_out)?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Make a window follow the picture content under it from one frame to another, forward or backward, also in perspective. Returns the last frame that could be tracked.
    edit track_window(TrackWindow) = |s, p| {
        let info = s.media_info(p.clip)?;
        if p.from.max(p.to) >= info.frames {
            return Err(RpcError::new(RpcError::INVALID_PARAMS, format!("the clip has {} frames", info.frames)));
        }
        let motions = TrackMotions { pan: p.pan, tilt: p.tilt, zoom: p.zoom, rotate: p.rotate, perspective: p.perspective };
        let reached = s.track_window(target(p.clip, p.scope), p.node, p.window as usize, [p.from, p.to], motions)?;
        data(json!({"reached": reached, "complete": reached == p.to}))
    };

    /// Let a window change its shape and place over time: keep how it is at `frame`, and then change it with `adjust_node` at other frames, which keeps a pose there too. With `remove`, drop its pose at `frame` instead, or all of them without `frame`.
    edit pose_window(PoseWindow) = |s, p| {
        let (t, window) = (target(p.clip, p.scope), p.window as usize);
        match (p.remove, p.frame) {
            (true, frame) => s.remove_window_pose(t, p.node, window, frame)?,
            (false, Some(frame)) => s.pose_window(t, p.node, window, frame)?,
            (false, None) => return Err(RpcError::new(RpcError::INVALID_PARAMS, "a pose needs a `frame`")),
        }
        ok()
    };

    /// Save the clip's present look as a still and return its id.
    edit grab_still(GrabStill) = |s, p| { let still = s.grab_still(p.clip, p.frame, p.name.as_deref())?; data(json!({"still": still})) };
    /// See a still as an image.
    read view_still(ViewStill) = |s, p| {
        let (o, shown) = preview_options(s, FrameView::Final, p.max_size);
        let f = s.render_still(p.still, &o)?;
        encode_frame(s, &f, PictureFormat::Png, shown, json!({"still": p.still}))
    };
    /// Give a clip the grade stored in a still.
    edit apply_still(ApplyStill) = |s, p| { s.apply_still(p.still, p.clip)?; ok() };
    /// Delete a still.
    edit remove_still(StillOnly) = |s, p| { s.remove_still(p.still)?; ok() };
    /// Keep a grade for use in other projects: that of a clip as it is at `frame`, or a `still`'s. Give a `name` to put it with the user's saved grades, or a `path` ending in `.crispengrade`. LUTs come along; keyframes, tracks and object outlines do not, as they belong to the shot.
    read save_grade(SaveGrade) = |s, p| {
        let path = saved_at(p.name.as_deref(), p.path)?;
        s_guard(&path, p.overwrite)?;
        let from = match (p.clip, p.still) {
            (Some(clip), None) => crispen::GradeSource::Clip(target(clip, p.scope), p.frame),
            (None, Some(still)) => crispen::GradeSource::Still(still),
            _ => return Err(invalid("give either `clip` or `still`")),
        };
        s.save_grade(from, &path)?;
        data(json!({"path": path}))
    };
    /// Names of the user's saved grades, for `load_grade` and `view_grade`.
    read list_grades(Nothing) = |_, _| {
        let folder = crispen::grades_folder();
        data(json!({"grades": crispen::saved_grades(&folder), "folder": folder}))
    };
    /// See what a saved grade, named by `name` or `path`, looked like on the shot it was made for.
    read view_grade(GradeFile) = |_, p| {
        let path = saved_at(p.name.as_deref(), p.path)?;
        let bytes = crispen::grade_picture(&path)?;
        Ok(Reply::Picture { mime: "image/png", bytes, facts: json!({"path": path}) })
    };
    /// Give a clip a saved grade, named by `name` or `path`, in place of its own or with `append` behind it. Nodes that were limited to an object or a matte file come back in `turned_off`: select the thing in this shot with `select_object`, then turn the node on with `update_node`.
    edit load_grade(LoadGrade) = |s, p| {
        let path = saved_at(p.name.as_deref(), p.path)?;
        let off = s.load_grade(&path, target(p.clip, p.scope), p.append)?;
        data(json!({"turned_off": off}))
    };
    /// Start another version of a clip's grade, copied from the current one unless `fresh` is true.
    edit add_version(AddVersion) = |s, p| { let v = s.add_version(p.clip, p.name.as_deref(), p.fresh)?; data(json!({"version": v})) };
    /// Switch a clip to one of its versions, counted from 0.
    edit select_version(SelectVersion) = |s, p| { s.select_version(p.clip, p.version as usize)?; ok() };

    /// Put a color script in the C dialect of DaVinci Resolve's DCTL files into the project, from a `.dctl` file (`path`) or as `text` under a `name`. Tables and headers that it includes come along. Its `transform` function gets the picture in the timeline's color space. Returns the `plugin` id for `add_effect` and the script's own `params`. A script of the same name is replaced, and its nodes keep their settings. Errors name the line. Only scripts that use nothing but the pixel's color survive `export_lut`.
    edit import_script(ImportScript) = |s, p| {
        let name = match (p.path, p.name, p.text) {
            (Some(path), None, None) => s.import_script(&path)?,
            (None, Some(name), Some(text)) => { s.write_script(&name, &text)?; name }
            _ => return Err(invalid("give either `path`, or `name` and `text`")),
        };
        let info = s.effect_info(&format!("{SCRIPT}{name}"))?;
        data(json!({"name": name, "plugin": info.id, "params": info.params}))
    };
    /// The text of a script of the project and of all that it includes, by file name.
    read get_script(NameOnly) = |s, p| {
        let script = s.luts().script(&p.name).ok_or_else(|| invalid(format!("there is no script `{}`", p.name)))?;
        data(json!({"main": script.sources.main, "files": script.sources.files, "path": script.sources.path}))
    };
    /// Remove a script that no grade uses.
    edit remove_script(NameOnly) = |s, p| { s.remove_script(&p.name)?; ok() };
    /// The parameters of a plug-in or script with their kinds, defaults, ranges and options.
    read describe_plugin(PluginOnly) = |s, p| describe_plugin(s, &p.plugin);
    /// Add an OpenFX plug-in or a script as a node after node `after` (default: the last node) and return its id. Change its settings with `adjust_node`; there, null restores a default. It works on the picture in the timeline's color space.
    edit add_effect(AddEffect) = |s, p| {
        let t = target(p.clip, p.scope);
        let params = p.params.clone().into_iter().collect();
        s.check_effect(&p.plugin, &params)?;
        let node = s.add_effect(t, p.after, &p.plugin)?;
        if !p.params.is_empty() {
            s.set_params(t, node, &Value::Object(p.params), None)?;
        }
        node_result(s, p.clip, p.scope, node)
    };
    /// Load a `.cube` file into the project. Use it with `adjust_node`: `{"lut": {"name": "…", "intensity": 1}}`. The table receives the timeline signal.
    edit import_lut(PathOnly) = |s, p| { let name = s.import_lut(&p.path)?; data(json!({"name": name})) };
    /// Remove a LUT that no grade uses.
    edit remove_lut(NameOnly) = |s, p| { s.remove_lut(&p.name)?; ok() };
    /// Bake a clip's grade into a `.cube` file, from the clip's encoding (or `input_space`) to the project output. Reports tools that a LUT cannot hold.
    edit export_lut(ExportLut) = |s, p| {
        s_guard(&p.path, p.overwrite)?;
        let (lut, dropped) = s.bake_lut(p.clip, p.frame, p.size.unwrap_or(33) as usize, space(p.input_space.as_deref())?)?;
        write_text(&p.path, &lut.to_cube())?;
        data(json!({"path": p.path, "left_out": dropped}))
    };
    /// Set a node's primaries from a `.cc`, `.ccc` or `.cdl` file, or an EDL with ASC_SOP comments. `index` picks one correction of several.
    edit import_cdl(ImportCdl) = |s, p| {
        let text = std::fs::read_to_string(&p.path).map_err(|e| RpcError::new(RpcError::FAILED, format!("{}: {e}", p.path.display())))?;
        let list = Cdl::parse(&text).map_err(crispen::Error::from)?;
        let count = list.len();
        let cdl = list.into_iter().nth(p.index as usize)
            .ok_or_else(|| RpcError::new(RpcError::INVALID_PARAMS, format!("the file holds {count} corrections")))?;
        s.apply_cdl(target(p.clip, p.scope), p.node, &cdl)?;
        node_result(s, p.clip, p.scope, p.node)
    };
    /// Write a node's slope, offset, power and saturation as a `.ccc` file.
    edit export_cdl(ExportCdl) = |s, p| {
        s_guard(&p.path, p.overwrite)?;
        let cdl = s.cdl(target(p.clip, p.scope), p.node)?;
        write_text(&p.path, &Cdl::to_ccc(std::slice::from_ref(&cdl)))?;
        data(json!({"path": p.path, "slope": cdl.slope, "offset": cdl.offset, "power": cdl.power, "saturation": cdl.saturation}))
    };

    /// Write one finished frame at full quality. The format follows the file extension unless given: `png8`, `png16`, `tiff8`, `tiff16`, `jpeg`, `exr16`, `exr32`, `dpx10`.
    edit export_frame(ExportFrame) = |s, p| {
        let format = p.format.map(|f| parse::<StillFormat>(f.into())).transpose()?;
        s.export_frame(p.clip, p.frame, &p.path, format, p.overwrite)?;
        data(json!({"path": p.path}))
    };
    /// Render a clip to a video (`prores-422-hq`, `prores-4444`, `dnxhr-hqx`, `h264`, `h265`) or to numbered images (any `export_frame` format with a path like `out.####.exr`). Runs in the background, behind exports started earlier; follow it with `get_exports`.
    edit start_export(StartExport) = |s, p| {
        let format = parse::<VideoFormat>(p.format.clone().into()).map(ExportFormat::Video)
            .or_else(|_| parse::<StillFormat>(p.format.into()).map(ExportFormat::Still))?;
        let burn_in = p.burn_in.map(|b| parse(b.into())).transpose()?.unwrap_or_default();
        let job = s.start_export(ExportRequest {
            burn_in, at_speed: p.at_speed,
            clip: p.clip, followed_by: p.followed_by, path: p.path, format, range: p.range, output: None,
            fit: p.max_size.map(|m| [m, m]), eyes: eyes(p.eyes)?, overwrite: p.overwrite,
            light: match (p.light_level, p.measure_light) {
                (Some([max_cll, max_fall]), _) => LightInfo::Known(LightLevel { max_cll, max_fall }),
                (None, true) => LightInfo::Measure,
                (None, false) => LightInfo::Unknown,
            },
        })?;
        data(serde_json::to_value(job.status()).expect("plain data"))
    };
    /// Progress of all background exports.
    read get_exports(Nothing) = |s, _| {
        data(json!({"exports": s.exports().iter().map(|j| j.status()).collect::<Vec<_>>()}))
    };
    /// Stop a background export. An unfinished video is discarded.
    edit cancel_export(CancelExport) = |s, p| {
        let job = s.exports().iter().find(|j| j.id == p.export);
        job.ok_or_else(|| RpcError::new(RpcError::INVALID_PARAMS, format!("there is no export {}", p.export)))?.cancel();
        ok()
    };
}

// ── Parameters ──────────────────────────────────────────────────────────────

macro_rules! params {
    ($($name:ident { $($(#[$m:meta])* $field:ident: $ty:ty,)* })*) => {
        $(#[derive(Debug, Deserialize, JsonSchema)]
        #[serde(deny_unknown_fields)]
        struct $name { $($(#[$m])* $field: $ty,)* })*
    };
}

/// Which grade: the clip's own (default), its group's before or after the clip
/// grade, or the one applied to the whole timeline. In 3D scenes also the color
/// textures of an object, before the scene is lit, as `{"textures": object}`.
#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
enum GradeScope {
    #[serde(alias = "group_pre")]
    GroupPre,
    #[default]
    Clip,
    #[serde(alias = "group_post")]
    GroupPost,
    Timeline,
    Textures(u32),
}

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
enum Placement {
    #[default]
    After,
    Before,
    Parallel,
    Layer,
    Outside,
    SplitterCombiner,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum KeyInterpolation {
    Hold,
    Linear,
    Smooth,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum KeyMode {
    #[default]
    Hsl,
    Rgb,
    Luma,
    #[serde(rename = "3d")]
    ThreeD,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum StrokeHow {
    #[default]
    Replace,
    Add,
    Subtract,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum ViewKind {
    #[default]
    Final,
    Ungraded,
    Node,
    Matte,
    Highlight,
}

/// Scales of false color.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Bands {
    Levels,
    Exposure,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum PictureFormat {
    #[default]
    Png,
    Jpeg,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Plot {
    Waveform,
    Parade,
    Vectorscope,
    Histogram,
    Cie,
}

params! {
    PluginOnly { plugin: String, }
    AddEffect {
        clip: u32, #[serde(default)] scope: GradeScope,
        /// Id from `list_plugins` or `import_script`.
        plugin: String,
        after: Option<u32>,
        /// Settings by name, as listed by `describe_plugin`.
        #[serde(default)] params: Map<String, Value>,
    }
}

#[cfg(feature = "ocio")]
params! {
    OcioConfig {
        /// Path of a `config.ocio`.
        config: Option<PathBuf>,
    }
    OcioView { config: Option<PathBuf>, display: String, view: String, encoding: String, }
}

fn yes() -> bool {
    true
}
fn first_node() -> NodeId {
    1
}

/// A free camera. What is left out stays as it is.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct OrbitChange {
    /// The point it circles, in the scene's units.
    target: Option<[f32; 3]>,
    distance: Option<f32>,
    /// Degrees around the target; 0 sees the front.
    yaw: Option<f32>,
    /// Degrees above the horizon, -89 to 89.
    pitch: Option<f32>,
    /// Vertical angle of view in degrees.
    fov: Option<f32>,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
enum LookAt {
    All,
    Object(u32),
}

params! {
    SetScene {
        clip: u32,
        /// Look through one of the file's cameras, by its place in `cameras` from 0.
        camera: Option<usize>,
        orbit: Option<OrbitChange>,
        /// Move the free camera so that it shows `"all"` or `{"object": id}` fully.
        look_at: Option<LookAt>,
        /// The moment that `look_at` refers to.
        #[serde(default)] frame: u32,
        /// Width and height in pixels.
        size: Option<[u32; 2]>,
        fps: Option<f64>,
        /// Length of the clip; 0 for the length of the animation.
        seconds: Option<f64>,
        /// Which animation plays, by its place in `animations` from 0; -1 for none.
        animation: Option<i32>,
        /// In stops, before any grade.
        exposure: Option<f32>,
        /// Light the scene with an equirectangular picture, for example an HDR or EXR file; an empty string for a neutral studio.
        environment: Option<PathBuf>,
        environment_intensity: Option<f32>,
        /// Degrees around the vertical.
        environment_rotation: Option<f32>,
        /// Show the environment behind the scene instead of `background`.
        environment_visible: Option<bool>,
        /// Strength of a sun from the upper left; 0 for none.
        key_light: Option<f32>,
        /// Red, green and blue in linear light.
        background: Option<[f32; 3]>,
    }
    PickObject {
        clip: u32,
        #[serde(default)] frame: u32,
        /// 0 at the left edge, 1 at the right one.
        x: f32,
        /// 0 at the upper edge, 1 at the lower one.
        y: f32,
    }
    GradeObject { clip: u32, object: Option<u32>, layer: Option<String>, }
    ExportTextures {
        clip: u32,
        object: u32,
        /// An existing folder.
        folder: PathBuf,
        #[serde(default)] overwrite: bool,
    }
}

params! {
    Nothing {}
    NewProject { #[serde(default)] discard_changes: bool, }
    OpenProject { path: PathBuf, #[serde(default)] discard_changes: bool, }
    SaveProject { path: Option<PathBuf>, }
    PathOnly { path: PathBuf, }
    ImportScript { path: Option<PathBuf>, name: Option<String>, text: Option<String>, }
    NameOnly { name: String, }
    ImportMedia {
        path: PathBuf,
        /// A color space id from `list_color_spaces`.
        color_space: Option<String>,
    }
    ImportEdit {
        path: PathBuf,
        /// Folders whose files, also in folders below, may be the media. The
        /// project's own media is always considered.
        #[serde(default)]
        folders: Vec<PathBuf>,
    }
    ColorTrace {
        /// The project file to take grades from.
        path: PathBuf,
        #[serde(default)]
        clips: Vec<u32>,
    }
    ClipOnly { clip: u32, }
    FrameRate { fps: Option<f64>, }
    UpdateClip {
        clip: u32,
        name: Option<String>,
        color_space: Option<String>,
        /// Group name; an empty string takes the clip out of its group.
        group: Option<String>,
        /// Partial sizing, for example `{"zoom": 1.1}`.
        sizing: Option<Map<String, Value>>,
        /// Partial lens correction: `distortion`, −1 to 1, straightens the
        /// bulging lines of wide lenses when positive; `red_fringe` and
        /// `blue_fringe`, −1 to 1, move a color outward, `red_edge` and `blue_edge`
        /// more so towards the corners; `vignette`, 0 to 1, brightens the corners.
        lens: Option<Map<String, Value>>,
        /// Dead pixels of the camera to cover, each as x and y in pixels of the file and how
        /// many pixels around it are wrong as well (0 to 8). Replaces all; an empty list
        /// covers none.
        dead_pixels: Option<Vec<[u32; 3]>>,
        /// Colors that mark the clip: `blue`, `cyan`, `green`, `yellow`, `orange`, `red`, `pink`
        /// and `purple`. Replaces all; an empty list takes them away.
        flags: Option<Vec<String>>,
        /// Notes on frames, each as `{"frame": 12, "color": "red", "note": "sky too bright"}`.
        /// Color and note may be left out. Replaces all; an empty list takes them away.
        markers: Option<Vec<Map<String, Value>>>,
        /// First and last frame used, inclusive. An empty list uses the whole
        /// file. Frame numbers always count from the start of the file.
        range: Option<Vec<u32>>,
        /// Partial placement: `speed`, `between`, `gap`, `dissolve` and `fade_out`.
        placement: Option<Map<String, Value>>,
        /// Partial camera raw settings for Blackmagic RAW: `kelvin`, `tint`,
        /// `exposure` in stops, `iso` and `highlight_recovery`. Null goes back
        /// to what the camera recorded, which `media.raw` shows.
        raw: Option<Map<String, Value>>,
        /// Partial stabilizer settings: `enabled`, `mode` (`smooth`, or `lock`
        /// for a tripod), `smoothing` in frames, `strength` 0 to 1 and `fill`,
        /// which enlarges the picture to hide its edges by up to `most_zoom`, 1 to 4.
        /// Where that is not enough, less of the shake goes.
        stabilizer: Option<Map<String, Value>>,
    }
    StabilizeClip { clip: u32, #[serde(default)] restart: bool, }
    MarkDeadPixel { clip: u32, #[serde(default)] frame: u32, x: f32, y: f32, }
    FindCuts {
        clip: u32,
        /// How much a cut has to change the picture, 0 to 1. Default 0.04; lower
        /// finds cuts between shots that look alike.
        threshold: Option<f32>,
    }
    SplitClip { clip: u32, at: Vec<u32>, }
    SetStereo {
        clip: u32,
        /// File of the right eye. Leave it out to keep the one there is; an
        /// empty string makes the clip an ordinary one again.
        right: Option<String>,
        /// Moves the eyes towards each other, -0.5 to 0.5 frame widths. Higher
        /// values bring the scene nearer to the viewer.
        convergence: Option<f32>,
        /// Corrections of the right eye: `vertical` moves it down, -0.5 to 0.5
        /// frame heights; `rotation` in degrees; `zoom`, neutral 1.
        vertical: Option<f32>,
        rotation: Option<f32>,
        zoom: Option<f32>,
    }
    Blanking { ratio: Option<f32>, }
    ColorManagement {
        /// Log space the tools work in; default `davinci-wg-intermediate`.
        timeline: Option<String>,
        /// Display encoding, for example `srgb`, `rec709`, `p3-d65`, `rec2100-pq`.
        output: Option<String>,
        tone_map: Option<String>,
        /// Display peak for PQ and HLG outputs, in cd/m².
        peak_nits: Option<f32>,
        /// Ease out-of-gamut colors in rather than clipping them.
        gamut_compress: Option<bool>,
        /// Use only colors of a smaller gamut than the output's, for example `p3-d65` in
        /// `rec2100-pq`, as streaming services ask for; empty to stop.
        gamut_limit: Option<String>,
        /// Name of a LUT that replaces the output transform; empty to stop.
        output_lut: Option<String>,
    }
    DescribeTools { tool: Option<String>, }
    GradeOnly { clip: u32, #[serde(default)] scope: GradeScope, }
    NodeOnly { clip: u32, #[serde(default)] scope: GradeScope, node: u32, }
    AdjustNode {
        clip: u32,
        #[serde(default)] scope: GradeScope,
        /// Node id; a new clip has one node with id 1.
        #[serde(default = "first_node")] node: u32,
        /// Partial tool parameters as described by `describe_tools`.
        params: Map<String, Value>,
        frame: Option<u32>,
    }
    ResetNode {
        clip: u32,
        #[serde(default)] scope: GradeScope,
        #[serde(default = "first_node")] node: u32,
        /// Tool names such as `primaries`; all tools when omitted.
        tools: Option<Vec<String>>,
    }
    AddNode {
        clip: u32,
        #[serde(default)] scope: GradeScope,
        beside: Option<u32>, compound: Option<u32>,
        #[serde(default)] placement: Placement,
        label: Option<String>,
        /// Share the node under this name; see `update_node`.
        shared: Option<String>,
    }
    UpdateNode {
        clip: u32, #[serde(default)] scope: GradeScope, node: u32,
        label: Option<String>, enabled: Option<bool>,
        /// A name to share the node under; an empty string stops sharing.
        shared: Option<String>,
    }
    MakeCompound {
        clip: u32, #[serde(default)] scope: GradeScope, nodes: Vec<u32>, label: Option<String>,
    }
    UpdateCompound {
        clip: u32, #[serde(default)] scope: GradeScope, compound: u32,
        label: Option<String>, enabled: Option<bool>,
    }
    RemoveCompound {
        clip: u32, #[serde(default)] scope: GradeScope, compound: u32,
        #[serde(default)] delete_nodes: bool,
    }
    ConnectNodes {
        clip: u32, #[serde(default)] scope: GradeScope, from: u32, to: u32,
        #[serde(default)] slot: u32, #[serde(default)] key: bool, #[serde(default)] add: bool,
    }
    CopyGrade { from: u32, to: Vec<u32>, #[serde(default)] append: bool, }
    LayersOf { path: PathBuf, }
    CopyNode {
        from_clip: u32, #[serde(default)] from_scope: GradeScope, #[serde(default = "first_node")] from_node: u32,
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
    }
    PrinterLights {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        points: [f32; 3],
    }
    SetKeyframe {
        clip: u32, #[serde(default)] scope: GradeScope, node: u32, path: String, frame: u32,
        value: Option<f32>, interpolation: Option<KeyInterpolation>,
    }
    RemoveKeyframe { clip: u32, #[serde(default)] scope: GradeScope, node: u32, path: String, frame: Option<u32>, }
    ViewFrame {
        clip: u32,
        #[serde(default)] frame: u32,
        #[serde(default)] view: ViewKind,
        #[serde(default)] scope: GradeScope,
        #[serde(default = "first_node")] node: u32,
        /// Longest side in pixels, 16 to 4096; default 1024.
        max_size: Option<u32>,
        /// For stereoscopic clips: `left` (default), `right`, `side-by-side`,
        /// `top-bottom`, `anaglyph` or `difference`.
        eyes: Option<String>,
        #[serde(default)] compare: bool,
        region: Option<[f32; 4]>,
        #[serde(default)] format: PictureFormat,
        false_color: Option<Bands>,
    }
    ViewEdit {
        /// In this order; default all clips of the project.
        #[serde(default)] clips: Vec<u32>,
        #[serde(default)] frame: u32,
        /// Longest side in pixels, 16 to 4096; default 1024.
        max_size: Option<u32>,
        #[serde(default)] format: PictureFormat,
    }
    FrameOnly { clip: u32, #[serde(default)] frame: u32, }
    ViewScope { clip: u32, #[serde(default)] frame: u32, scope_kind: Plot, }
    NodeFrame {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
    }
    MeasureLight {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        /// The frame whose light is right.
        #[serde(default)] like: u32,
        #[serde(default)] restart: bool,
    }
    SampleColor {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32, x: f32, y: f32,
    }
    MatchChart {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
        /// Four [x, y] positions.
        corners: [[f32; 2]; 4],
    }
    MatchClip {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
        /// Id of the clip to resemble.
        reference: u32,
        #[serde(default)] reference_frame: u32,
    }
    PickQualifier {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
        /// Positions as `[x, y]` fractions of the picture.
        points: Vec<[f32; 2]>,
        #[serde(default)] mode: KeyMode,
        /// Whether a `3d` key starts over (`replace`), or is extended (`add`) or reduced (`subtract`) by these colors.
        #[serde(default)] how: StrokeHow,
    }
    KeyScreen {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
        /// Positions as `[x, y]` fractions of the picture.
        #[serde(default)] points: Vec<[f32; 2]>,
        #[serde(default)] cut_out: bool,
    }
    PoseWindow {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        /// Position in the node's window list.
        #[serde(default)] window: u32,
        frame: Option<u32>,
        #[serde(default)] remove: bool,
    }
    TrackWindow {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        /// Position in the node's window list.
        #[serde(default)] window: u32,
        from: u32, to: u32,
        /// Follow movement across and up or down, growth and rotation.
        #[serde(default = "yes")] pan: bool,
        #[serde(default = "yes")] tilt: bool,
        #[serde(default = "yes")] zoom: bool,
        #[serde(default = "yes")] rotate: bool,
        /// Follow surfaces that turn in space, such as signs, screens and walls.
        #[serde(default = "yes")] perspective: bool,
    }
    SelectObject {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        #[serde(default)] frame: u32,
        points: Vec<[f32; 2]>,
        #[serde(default)] exclude: Vec<[f32; 2]>,
        #[serde(default)] add: bool,
    }
    TrackObject {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        from: u32, to: u32,
    }
    SelectFace {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        part: String,
        frame: Option<u32>,
        place: Option<[f32; 2]>,
        from: Option<u32>, to: Option<u32>,
    }
    RetouchFace {
        clip: u32, #[serde(default)] scope: GradeScope,
        frame: Option<u32>,
        place: Option<[f32; 2]>,
        from: Option<u32>, to: Option<u32>,
        /// Default: `skin`, `eyes` and `lips`.
        parts: Option<Vec<String>>,
    }
    FindDepth { clip: u32, from: Option<u32>, to: Option<u32>, }
    StopDepth { clip: u32, #[serde(default)] forget: bool, }
    GrabStill { clip: u32, #[serde(default)] frame: u32, name: Option<String>, }
    StillOnly { still: u32, }
    ViewStill { still: u32, max_size: Option<u32>, }
    ApplyStill { still: u32, clip: u32, }
    SaveGrade {
        clip: Option<u32>, #[serde(default)] scope: GradeScope, #[serde(default)] frame: u32,
        still: Option<u32>, name: Option<String>, path: Option<PathBuf>,
        #[serde(default)] overwrite: bool,
    }
    GradeFile { name: Option<String>, path: Option<PathBuf>, }
    LoadGrade {
        clip: u32, #[serde(default)] scope: GradeScope,
        name: Option<String>, path: Option<PathBuf>, #[serde(default)] append: bool,
    }
    AddVersion { clip: u32, name: Option<String>, #[serde(default)] fresh: bool, }
    SelectVersion { clip: u32, version: u32, }
    ExportLut {
        clip: u32, #[serde(default)] frame: u32, path: PathBuf,
        /// Points per side, 2 to 129; default 33.
        size: Option<u32>,
        input_space: Option<String>,
        #[serde(default)] overwrite: bool,
    }
    ImportCdl {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        path: PathBuf, #[serde(default)] index: u32,
    }
    ExportCdl {
        clip: u32, #[serde(default)] scope: GradeScope, #[serde(default = "first_node")] node: u32,
        path: PathBuf, #[serde(default)] overwrite: bool,
    }
    ExportFrame {
        clip: u32, #[serde(default)] frame: u32, path: PathBuf, format: Option<String>,
        #[serde(default)] overwrite: bool,
    }
    StartExport {
        clip: u32, path: PathBuf, format: String,
        /// Clips to put behind it in the same file, for example the rest of an
        /// edit, each with its `placement`. They are fitted into the first clip's
        /// size. Sound comes from clips that play at their natural speed.
        #[serde(default)]
        followed_by: Vec<u32>,
        /// Play a single clip at the speed in its `placement` too. `range` counts the
        /// file's frames.
        #[serde(default)]
        at_speed: bool,
        /// First and last frame, inclusive. By default all that the clip uses.
        range: Option<[u32; 2]>,
        max_size: Option<u32>,
        /// For stereoscopic clips: `left` (default), `right`, `side-by-side`,
        /// `top-bottom`, `anaglyph` or `difference`.
        eyes: Option<String>,
        /// For PQ videos in `h265` and `prores-422-hq`, which always name the
        /// mastering display: render everything once before, to write how bright
        /// it gets (MaxCLL and MaxFALL). `light` in `get_exports` holds the result.
        #[serde(default)]
        measure_light: bool,
        /// MaxCLL and MaxFALL in cd/m², if they are known already.
        light_level: Option<[u16; 2]>,
        /// Text and a picture on top of every frame, for copies to review or to edit with:
        /// `{"texts": [{"text": "{clip} {timecode}", "place": "bottom", "size": 0.035,
        /// "opacity": 1, "backing": 0.5}], "picture": {"path": "/logo.png", "place":
        /// "top-right", "size": 0.1, "opacity": 0.6}}`. All but `text` and `path` may be left
        /// out. In texts, `{timecode}` is the file's, `{film}` that of the export from
        /// 01:00:00:00, `{clip}` the clip's name and `{frame}` the frame's number in the file.
        /// Places are `top-left`, `top`, `top-right`, `left`, `center`, `right`,
        /// `bottom-left`, `bottom` and `bottom-right`; sizes are parts of the picture's height.
        burn_in: Option<Map<String, Value>>,
        #[serde(default)] overwrite: bool,
    }
    CancelExport { export: u32, }
}

// ── Helpers ─────────────────────────────────────────────────────────────────

fn data(v: Value) -> Outcome {
    Ok(Reply::Data(v))
}

fn ok() -> Outcome {
    data(json!({"ok": true}))
}

/// How long a call waits for an object before it answers with the progress.
#[cfg(feature = "objects")]
const PATIENCE: Duration = Duration::from_secs(20);

#[cfg(feature = "objects")]
fn object_result(status: ObjectStatus) -> Outcome {
    if let JobState::Failed { message } = status.state {
        return Err(RpcError::new(RpcError::FAILED, message));
    }
    data(serde_json::to_value(status).expect("plain data"))
}

fn invalid(message: impl ToString) -> RpcError {
    RpcError::new(RpcError::INVALID_PARAMS, message)
}

fn target(clip: u32, scope: GradeScope) -> Target {
    Target {
        clip,
        scope: match scope {
            GradeScope::GroupPre => Scope::GroupPre,
            GradeScope::Clip => Scope::Clip,
            GradeScope::GroupPost => Scope::GroupPost,
            GradeScope::Timeline => Scope::Timeline,
            GradeScope::Textures(object) => Scope::Textures(object),
        },
    }
}

fn placement(p: Placement) -> NodePlacement {
    match p {
        Placement::After => NodePlacement::After,
        Placement::Before => NodePlacement::Before,
        Placement::Parallel => NodePlacement::Parallel,
        Placement::Layer => NodePlacement::Layer,
        Placement::Outside => NodePlacement::Outside,
        Placement::SplitterCombiner => NodePlacement::SplitterCombiner,
    }
}

fn space(id: Option<&str>) -> Result<Option<ColorSpace>, RpcError> {
    id.map(|s| s.parse().map_err(invalid)).transpose()
}

fn guard(s: &Session, discard: bool) -> Result<(), RpcError> {
    if s.is_modified() && !discard {
        return Err(RpcError::new(
            RpcError::FAILED,
            "the project has unsaved changes; save it or pass `discard_changes`",
        ));
    }
    Ok(())
}

fn s_guard(path: &std::path::Path, overwrite: bool) -> Result<(), RpcError> {
    if path.exists() && !overwrite {
        return Err(crispen::Error::Exists(path.display().to_string()).into());
    }
    Ok(())
}

fn write_text(path: &std::path::Path, text: &str) -> Result<(), RpcError> {
    std::fs::write(path, text)
        .map_err(|e| RpcError::new(RpcError::FAILED, format!("{}: {e}", path.display())))
}

fn clip_info(s: &mut Session, id: u32) -> Result<Value, RpcError> {
    // A project stays usable when some of its media is missing.
    let media = match s.media_info(id) {
        Ok(m) => serde_json::to_value(m).expect("plain data"),
        Err(e) => json!({"error": e.to_string()}),
    };
    let c = s.project().clip(id)?;
    let mut stabilizer = serde_json::to_value(&c.stabilizer).expect("plain data");
    // Hundreds of numbers that say little; their count says enough.
    stabilizer["analyzed"] = c.stabilizer.path.len().into();
    stabilizer.as_object_mut().expect("a struct").remove("from");
    stabilizer.as_object_mut().expect("a struct").remove("path");
    let mut info = json!({
        "clip": c.id, "name": c.name, "color_space": c.source_space, "media": media,
        "versions": c.versions.iter().map(|v| &v.name).collect::<Vec<_>>(),
        "active_version": c.active_version,
        "nodes": c.grade().graph.nodes.len(),
    });
    let set = [
        ("group", json!(c.group), c.group.is_some()),
        ("range", json!(c.range), c.range.is_some()),
        (
            "placement",
            json!(c.placement),
            c.placement != Default::default(),
        ),
        ("sizing", json!(c.sizing), c.sizing != Default::default()),
        ("lens", json!(c.lens), c.lens != Default::default()),
        (
            "dead_pixels",
            json!(c.dead_pixels),
            !c.dead_pixels.is_empty(),
        ),
        ("flags", json!(c.flags), !c.flags.is_empty()),
        ("markers", json!(c.markers), !c.markers.is_empty()),
        ("raw", json!(c.raw), c.raw != Default::default()),
        ("stereo", json!(c.stereo), c.stereo.is_some()),
        ("stabilizer", stabilizer, c.stabilizer != Default::default()),
    ];
    for (name, value, _) in set.into_iter().filter(|(_, _, set)| *set) {
        info[name] = value;
    }
    Ok(info)
}

fn get_project(s: &mut Session) -> Outcome {
    s.look_at_media();
    let ids: Vec<u32> = s.project().clips.iter().map(|c| c.id).collect();
    let clips = ids
        .into_iter()
        .map(|id| clip_info(s, id))
        .collect::<Result<Vec<_>, _>>()?;
    let p = s.project();
    data(json!({
        "name": p.name, "path": s.path(), "modified": s.is_modified(),
        "color": p.color, "blanking": p.blanking, "frame_rate": p.frame_rate, "clips": clips,
        "groups": p.groups.keys().collect::<Vec<_>>(),
        "stills": p.stills.iter().map(|t| json!({"still": t.id, "name": t.name, "clip": t.clip.id, "frame": t.frame})).collect::<Vec<_>>(),
        "shared_nodes": s.shared_nodes(), "luts": s.luts().names().collect::<Vec<_>>(),
        "scripts": s.luts().scripts().map(|(n, _)| n).collect::<Vec<_>>(),
        "can_undo": s.can_undo(), "can_redo": s.can_redo(),
    }))
}

fn update_clip(s: &mut Session, p: UpdateClip) -> Outcome {
    let new_space = space(p.color_space.as_deref())?;
    let raw = match p.raw {
        None => None,
        Some(patch) => {
            let now = s.project().clip(p.clip)?.raw;
            let mut v = serde_json::to_value(now).expect("plain data");
            v.as_object_mut().expect("a struct").extend(patch);
            let raw = serde_json::from_value(v).map_err(|e| invalid(format!("raw: {e}")))?;
            s.check_raw(p.clip, &raw)?;
            Some(raw)
        }
    };
    if let Some(dead) = &p.dead_pixels {
        let info = s.media_info(p.clip)?;
        let (w, h) = (info.width, info.height);
        let fits = |d: &[u32; 3]| d[0] < w && d[1] < h && d[2] <= DeadPixel::MOST;
        if dead.len() > DeadPixel::COUNT || !dead.iter().all(fits) {
            return Err(invalid(format!(
                "dead_pixels: at most {} places inside {w} × {h} pixels, each reaching 0 to {}",
                DeadPixel::COUNT,
                DeadPixel::MOST
            )));
        }
    }
    let flags = p.flags.map(|f| {
        let colors = f.into_iter().map(|c| parse(c.into()));
        colors.collect::<Result<_, RpcError>>()
    });
    let flags = flags.transpose()?;
    let markers = match p.markers {
        None => None,
        Some(list) => {
            let frames = s.media_info(p.clip)?.frames;
            let list = list.into_iter().map(|m| {
                let m: crispen::Marker = serde_json::from_value(m.into())
                    .map_err(|e| invalid(format!("markers: {e}")))?;
                if m.frame >= frames {
                    return Err(invalid(format!(
                        "markers: frames go from 0 to {}",
                        frames - 1
                    )));
                }
                Ok(m)
            });
            Some(list.collect::<Result<_, RpcError>>()?)
        }
    };
    let range = match p.range.as_deref() {
        None => None,
        Some([]) => Some(None),
        Some(&[first, last]) => {
            let frames = s.media_info(p.clip)?.frames;
            if first > last || last >= frames {
                return Err(invalid(format!(
                    "range must lie within 0 to {}",
                    frames - 1
                )));
            }
            Some(Some([first, last]))
        }
        Some(_) => return Err(invalid("range is a first and a last frame")),
    };
    s.edit(None, |project| {
        if let Some(g) = p.group.as_ref().filter(|g| !g.is_empty()) {
            project.groups.entry(g.clone()).or_default();
        }
        let c = project.clip_mut(p.clip)?;
        if let Some(n) = p.name {
            c.name = n;
        }
        c.source_space = new_space.unwrap_or(c.source_space);
        c.raw = raw.unwrap_or(c.raw);
        if let Some(g) = p.group {
            c.group = Some(g).filter(|g| !g.is_empty());
        }
        if let Some(patch) = p.sizing {
            let mut v = serde_json::to_value(c.sizing).expect("plain data");
            v.as_object_mut().expect("a struct").extend(patch);
            c.sizing = serde_json::from_value::<Sizing>(v)
                .map_err(|e| crispen::Error::Invalid(format!("sizing: {e}")))?;
        }
        c.range = range.unwrap_or(c.range);
        if let Some(f) = flags {
            c.flags = f;
        }
        if let Some(m) = markers {
            c.markers = m;
        }
        if let Some(dead) = p.dead_pixels {
            c.dead_pixels = dead.into_iter().map(DeadPixel::from).collect();
        }
        if let Some(patch) = p.lens {
            let mut v = serde_json::to_value(c.lens).expect("plain data");
            v.as_object_mut().expect("a struct").extend(patch);
            c.lens = serde_json::from_value(v)
                .map_err(|e| crispen::Error::Invalid(format!("lens: {e}")))?;
        }
        if let Some(patch) = p.placement {
            let mut v = serde_json::to_value(c.placement).expect("plain data");
            v.as_object_mut().expect("a struct").extend(patch);
            c.placement = serde_json::from_value(v)
                .map_err(|e| crispen::Error::Invalid(format!("placement: {e}")))?;
        }
        if let Some(patch) = p.stabilizer {
            if ["path", "from"].iter().any(|k| patch.contains_key(*k)) {
                let e = "stabilizer: `path` and `from` are measured by stabilize_clip";
                return Err(crispen::Error::Invalid(e.into()));
            }
            let mut v = serde_json::to_value(&c.stabilizer).expect("plain data");
            v.as_object_mut().expect("a struct").extend(patch);
            c.stabilizer = serde_json::from_value(v)
                .map_err(|e| crispen::Error::Invalid(format!("stabilizer: {e}")))?;
        }
        Ok(())
    })?;
    clip_info(s, p.clip).and_then(data)
}

fn scene_json(s: &mut Session, clip: u32) -> Result<Value, RpcError> {
    let scene = s.scene(clip)?;
    let c = s.project().clip(clip)?;
    let graded = &c.versions[c.active_version].textures;
    let object = |o: &Object| {
        let maps = scene.color_maps(o).into_iter();
        let maps: Vec<_> = maps.map(|(m, k)| scene.color_map_name(m, k)).collect();
        let mut v = serde_json::to_value(o).expect("plain data");
        v["color_maps"] = maps.into();
        v["textures_graded"] = graded.contains_key(&o.id).into();
        v
    };
    Ok(json!({
        "objects": scene.objects.iter().map(object).collect::<Vec<_>>(),
        "cameras": scene.cameras,
        "animations": scene.animations,
        "settings": c.scene,
    }))
}

fn set_scene(s: &mut Session, p: SetScene) -> Outcome {
    let scene = s.scene(p.clip)?;
    let now = s.project().clip(p.clip)?.scene.clone();
    let mut n = now.expect("checked by the line above");
    n.size = p.size.unwrap_or(n.size);
    n.fps = p.fps.unwrap_or(n.fps);
    n.exposure = p.exposure.unwrap_or(n.exposure);
    n.key_light = p.key_light.unwrap_or(n.key_light);
    n.background = p.background.unwrap_or(n.background);
    if let Some(v) = p.seconds {
        n.seconds = Some(v).filter(|v| *v != 0.0);
    }
    if let Some(i) = p.animation {
        n.animation = usize::try_from(i).ok();
    }
    let e = &mut n.environment;
    if let Some(path) = p.environment {
        e.path = Some(path).filter(|p| !p.as_os_str().is_empty());
    }
    e.intensity = p.environment_intensity.unwrap_or(e.intensity);
    e.rotation = p.environment_rotation.unwrap_or(e.rotation);
    e.visible = p.environment_visible.unwrap_or(e.visible);
    if let Some(i) = p.camera {
        if p.orbit.is_some() || p.look_at.is_some() {
            return Err(invalid("give either `camera`, or `orbit` and `look_at`"));
        }
        n.camera = SceneCamera::File(i);
    }
    let mut orbit = match n.camera {
        SceneCamera::Orbit(o) => o,
        SceneCamera::File(_) => n.framing(&scene),
    };
    if let Some(o) = &p.orbit {
        orbit.target = o.target.unwrap_or(orbit.target);
        orbit.distance = o.distance.unwrap_or(orbit.distance);
        orbit.yaw = o.yaw.unwrap_or(orbit.yaw);
        orbit.pitch = o.pitch.unwrap_or(orbit.pitch);
        orbit.fov = o.fov.unwrap_or(orbit.fov);
        n.camera = SceneCamera::Orbit(orbit);
    }
    if let Some(at) = p.look_at {
        let object = match at {
            LookAt::All => None,
            LookAt::Object(id) => {
                let found = scene.object(id);
                Some(found.ok_or_else(|| invalid(format!("there is no object `{id}`")))?)
            }
        };
        n.camera = SceneCamera::Orbit(orbit);
        n.camera = SceneCamera::Orbit(n.looking_at(&scene, object, p.frame));
    }
    s.set_scene(p.clip, n, None)?;
    scene_json(s, p.clip).and_then(data)
}

fn set_color_management(s: &mut Session, p: ColorManagement) -> Outcome {
    use crispen::core::color::{Aces1Peak, Aces2Limit, ToneMap};
    let (timeline, output) = (space(p.timeline.as_deref())?, space(p.output.as_deref())?);
    let aces = |peak| ToneMap::Aces1 { peak };
    let aces2 = |limit| ToneMap::Aces2 { limit };
    let tone_map = p.tone_map.map(|t| {
        Ok(match t.as_str() {
            "auto" => ToneMap::Auto,
            "none" => ToneMap::None,
            "neutral" => ToneMap::Neutral,
            "aces2" => aces2(Aces2Limit::Output),
            "aces2-p3-d65" => aces2(Aces2Limit::P3D65),
            "aces2-rec709" => aces2(Aces2Limit::Rec709),
            "aces-sdr-video" => aces(Aces1Peak::SdrVideo),
            "aces-sdr-cinema" => aces(Aces1Peak::SdrCinema),
            "aces-1000" => aces(Aces1Peak::Nits1000),
            "aces-2000" => aces(Aces1Peak::Nits2000),
            "aces-4000" => aces(Aces1Peak::Nits4000),
            other => return Err(invalid(format!("unknown tone_map `{other}`"))),
        })
    });
    let tone_map = tone_map.transpose()?;
    let gamut_limit = match p.gamut_limit.as_deref() {
        None => None,
        Some("") => Some(None),
        Some(id) => {
            let found = Gamut::ALL.iter().find(|g| g.id() == id);
            Some(Some(
                *found.ok_or_else(|| invalid(format!("unknown gamut `{id}`")))?,
            ))
        }
    };
    if let Some(name) = p.output_lut.as_deref().filter(|n| !n.is_empty())
        && s.luts().get(name).is_none()
    {
        return Err(invalid(format!("there is no LUT `{name}`")));
    }
    s.edit(None, |project| {
        let c = &mut project.color;
        c.timeline = timeline.unwrap_or(c.timeline);
        c.output.space = output.unwrap_or(c.output.space);
        c.output.tone_map = tone_map.unwrap_or(c.output.tone_map);
        c.output.peak_nits = p.peak_nits.unwrap_or(c.output.peak_nits);
        c.output.gamut_limit = gamut_limit.unwrap_or(c.output.gamut_limit);
        c.output.gamut_compress = p.gamut_compress.unwrap_or(c.output.gamut_compress);
        if let Some(name) = p.output_lut {
            c.output_lut = Some(name).filter(|n| !n.is_empty());
        }
        Ok(())
    })?;
    data(serde_json::to_value(&s.project().color).expect("plain data"))
}

fn describe_tools(_: &mut Session, p: DescribeTools) -> Outcome {
    let tools: Vec<Value> = tool_docs()
        .into_iter()
        .filter(|t| {
            p.tool
                .as_deref()
                .is_none_or(|n| n == t.name.trim_end_matches("[]"))
        })
        .map(|t| {
            let fields: Map<String, Value> = t
                .fields
                .iter()
                .map(|(n, d)| ((*n).to_owned(), (*d).into()))
                .collect();
            let limits: Map<String, Value> = tool_limits(t.name.trim_end_matches("[]"))
                .map(|(path, range)| (path.to_owned(), json!(range)))
                .collect();
            json!({"tool": t.name, "summary": t.summary, "fields": fields, "limits": limits, "neutral": t.defaults})
        })
        .collect();
    if tools.is_empty() {
        return Err(invalid(format!(
            "there is no tool `{}`",
            p.tool.unwrap_or_default()
        )));
    }
    data(json!({
        "tools": tools,
        "notes": "`limits` holds the lowest and highest value by parameter; `*` stands for any names, and the first match counts. Curves are lists of [x, y] points; [] is neutral. `windows` is a list. `color_space` on the node itself selects the space it grades in. Radii are fractions of image height.",
    }))
}

/// Keep only what differs from the defaults.
fn difference(v: &Value, neutral: &Value) -> Option<Value> {
    match (v, neutral) {
        _ if v == neutral => None,
        (Value::Object(a), Value::Object(b)) => Some(Value::Object(
            a.iter()
                .filter_map(|(k, v)| {
                    Some((k.clone(), difference(v, b.get(k).unwrap_or(&Value::Null))?))
                })
                .collect(),
        )),
        _ => Some(v.clone()),
    }
}

fn compound_json(g: &NodeGraph, c: &Compound) -> Value {
    let nodes: Vec<_> = g.members(c.id).map(|n| n.id).collect();
    json!({"compound": c.id, "label": c.label, "enabled": c.enabled, "nodes": nodes})
}

fn node_json(n: &crispen::core::grade::Node) -> Value {
    let mut v = json!({"node": n.id, "label": n.label, "enabled": n.enabled, "inputs": n.inputs});
    if let Some(k) = n.key_input {
        v["key_input"] = k.into();
    }
    if let Some(c) = n.compound {
        v["compound"] = c.into();
    }
    if let Some(name) = &n.shared {
        v["shared"] = name.as_str().into();
    }
    match &n.kind {
        NodeKind::Corrector { corrector } => {
            v["kind"] = "corrector".into();
            let plain = |c: &Corrector| serde_json::to_value(c).expect("plain data");
            v["params"] = difference(&plain(corrector), &plain(&Corrector::default()))
                .unwrap_or_else(|| json!({}));
        }
        other => {
            let kind = serde_json::to_value(other).expect("plain data");
            v.as_object_mut()
                .expect("an object")
                .extend(kind.as_object().expect("an object").clone());
        }
    }
    v
}

fn node_result(s: &Session, clip: u32, scope: GradeScope, node: u32) -> Outcome {
    let g = s.project().grade(target(clip, scope))?;
    data(node_json(g.graph.node(node).map_err(crispen::Error::from)?))
}

fn describe_plugin(s: &mut Session, id: &str) -> Outcome {
    if let Some(name) = id.strip_prefix(SCRIPT) {
        let mut info = serde_json::to_value(s.effect_info(id)?).expect("plain data");
        let script = s.luts().script(name);
        let keyed = script.is_some_and(|s| s.uses_key);
        info["key"] = json!(if keyed { "optional" } else { "ignored" });
        return data(info);
    }
    #[cfg(feature = "ofx")]
    let info = s.plugins().info(id).map_err(crispen::Error::from)?;
    #[cfg(not(feature = "ofx"))]
    let info = s.effect_info(id)?;
    data(serde_json::to_value(info).expect("plain data"))
}

fn reset_node(s: &mut Session, p: ResetNode) -> Outcome {
    let t = target(p.clip, p.scope);
    let graph = &s.project().grade(t)?.graph;
    let node = graph.node(p.node).map_err(crispen::Error::from)?;
    if let Some(e) = node.effect() {
        if p.tools.is_some() {
            return Err(invalid("an effect node has no tools; leave `tools` out"));
        }
        let all = e.params.keys().map(|k| (k.clone(), Value::Null));
        s.set_params(t, p.node, &Value::Object(all.collect()), None)?;
        return node_result(s, p.clip, p.scope, p.node);
    }
    let current = s
        .project()
        .grade(t)?
        .graph
        .corrector(p.node)
        .map_err(crispen::Error::from)?;
    let neutral = serde_json::to_value(Corrector::default()).expect("plain data");
    let next = match p.tools {
        None => Corrector::default(),
        Some(tools) => {
            let mut v = serde_json::to_value(current).expect("plain data");
            for t in tools {
                v[&t] = neutral
                    .get(&t)
                    .ok_or_else(|| invalid(format!("there is no tool `{t}`")))?
                    .clone();
            }
            parse(v)?
        }
    };
    s.edit_node(t, p.node, None, |c| *c = next)?;
    node_result(s, p.clip, p.scope, p.node)
}

fn saved_at(name: Option<&str>, path: Option<PathBuf>) -> Result<PathBuf, RpcError> {
    match (name, path) {
        (Some(n), None) => Ok(crispen::grade_path(&crispen::grades_folder(), n)?),
        (None, Some(p)) => Ok(p),
        _ => Err(invalid("give either `name` or `path`")),
    }
}

fn eyes(name: Option<String>) -> Result<Eyes, RpcError> {
    name.map_or(Ok(Eyes::default()), |n| parse(n.into()))
}

/// Pictures sent to a caller must make sense without color management.
fn preview_options(s: &Session, view: FrameView, max: Option<u32>) -> (FrameOptions, ColorSpace) {
    let max = max.unwrap_or(1024).clamp(16, 4096);
    let mut o = FrameOptions::fit(max, max).view(view);
    let space;
    (o.output, space) = s.preview_display();
    (o, space)
}

fn picture(
    format: StillFormat,
    w: u32,
    h: u32,
    px: Vec<[u8; 4]>,
    space: ColorSpace,
    mut facts: Value,
) -> Outcome {
    let bytes = encode_rgba8(format, w, h, px, space).map_err(crispen::Error::from)?;
    facts["width"] = w.into();
    facts["height"] = h.into();
    facts["encoding"] = space.id().into();
    let mime = if format == StillFormat::Jpeg {
        "image/jpeg"
    } else {
        "image/png"
    };
    Ok(Reply::Picture { mime, bytes, facts })
}

fn still_format(f: PictureFormat) -> StillFormat {
    match f {
        PictureFormat::Png => StillFormat::Png8,
        PictureFormat::Jpeg => StillFormat::Jpeg,
    }
}

fn encode_frame(
    s: &Session,
    f: &Rendered,
    format: PictureFormat,
    space: ColorSpace,
    facts: Value,
) -> Outcome {
    let [w, h] = f.size();
    let px = s.read_rgba8(f)?.as_chunks::<4>().0.to_vec();
    picture(still_format(format), w, h, px, space, facts)
}

fn view_frame(s: &mut Session, p: ViewFrame) -> Outcome {
    let scope = target(p.clip, p.scope).scope;
    let node = p.node;
    let view = match p.view {
        ViewKind::Final => FrameView::Final,
        ViewKind::Ungraded => FrameView::Ungraded,
        ViewKind::Node => FrameView::Node { scope, node },
        ViewKind::Matte => FrameView::Matte { scope, node },
        ViewKind::Highlight => FrameView::Highlight { scope, node },
    };
    let region = p.region.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let [x, y, w, h] = region;
    let inside = |a: f32, l: f32| (0.0..1.0).contains(&a) && l > 0.0 && a + l <= 1.0 + 1e-4;
    if !inside(x, w) || !inside(y, h) {
        return Err(invalid("`region` is [x, y, width, height] within 0 to 1"));
    }
    // Render enough detail that the cropped part fills the requested size.
    let max = p.max_size.unwrap_or(1024).clamp(16, 4096);
    let needed = (max as f32 / w.max(h)).min(16384.0) as u32;
    let bands = p.false_color.map(|b| match b {
        Bands::Levels => FalseColor::Levels,
        Bands::Exposure => FalseColor::Exposure,
    });
    if bands.is_some() && matches!(p.view, ViewKind::Matte | ViewKind::Highlight) {
        return Err(invalid(
            "`false_color` needs view `final`, `ungraded` or `node`",
        ));
    }
    let mut shown = ColorSpace::SRGB;
    let eyes = eyes(p.eyes)?;
    let mut render = |view| -> Result<(u32, u32, Vec<[u8; 4]>, Vec<u32>), RpcError> {
        let (mut o, space) = preview_options(s, view, p.max_size);
        o.fit = Some([needed; 2]);
        o.eyes = eyes;
        shown = space;
        if let Some(b) = bands {
            o.output = b.output().or(o.output);
            shown = ColorSpace::SRGB;
        }
        let f = s.render(p.clip, p.frame, &o)?;
        let [fw, fh] = f.size();
        let at = |v: f32, n: u32| ((v * n as f32) as u32).min(n - 1);
        let (x0, y0) = (at(x, fw), at(y, fh));
        let (cw, ch) = (
            ((w * fw as f32) as u32).clamp(1, fw - x0),
            ((h * fh as f32) as u32).clamp(1, fh - y0),
        );
        let row = |r: u32| (r * fw + x0) as usize..(r * fw + x0 + cw) as usize;
        let Some(b) = bands else {
            let all = s.read_rgba8(&f)?;
            let all = all.as_chunks::<4>().0;
            let rows = (y0..y0 + ch).flat_map(|r| &all[row(r)]);
            return Ok((cw, ch, rows.copied().collect(), Vec::new()));
        };
        let all = s.read(&f)?;
        let mut counts = vec![0u32; b.bands().len()];
        let rows = (y0..y0 + ch).flat_map(|r| &all.pixels[row(r)]);
        let colors = rows.map(|p| {
            let ([r, g, b], band) = b.show([p[0], p[1], p[2]]);
            counts[band] += 1;
            [r, g, b, 1.0].map(|v| (v * 255.0).round() as u8)
        });
        Ok((cw, ch, colors.collect(), counts))
    };
    let (mut w, h, mut px, counts) = render(view)?;
    if p.compare {
        let (_, _, before, _) = render(FrameView::Ungraded)?;
        const GAP: usize = 4;
        let row = w as usize;
        px = (0..h as usize)
            .flat_map(|r| {
                let line = r * row..(r + 1) * row;
                let gap = std::iter::repeat_n([255u8; 4], GAP);
                before[line.clone()]
                    .iter()
                    .copied()
                    .chain(gap)
                    .chain(px[line].iter().copied())
                    .collect::<Vec<_>>()
            })
            .collect();
        w = w * 2 + GAP as u32;
    }
    let mut facts = json!({"clip": p.clip, "frame": p.frame, "revision": s.revision()});
    if p.compare {
        facts["layout"] = "ungraded on the left, graded on the right".into();
    }
    if let Some(b) = bands {
        facts["false_color"] = legend(b, &counts);
    }
    picture(still_format(p.format), w, h, px, shown, facts)
}

/// What the colors mean, and how much of the picture has each.
fn legend(scale: FalseColor, counts: &[u32]) -> Value {
    let all = counts.iter().sum::<u32>().max(1) as f32;
    let bands = scale.bands();
    let end = |i: usize| bands.get(i).map(|b| b.end).filter(|e| e.is_finite());
    let color = |b: &Band| match b.color {
        None => "grey, as bright as the picture".to_owned(),
        Some(c) => {
            let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
            format!("#{r:02x}{g:02x}{b:02x}")
        }
    };
    let list = bands.iter().zip(counts).enumerate().map(|(i, (b, n))| {
        let from = i.checked_sub(1).and_then(end);
        json!({"from": from, "to": end(i), "color": color(b), "share": *n as f32 / all})
    });
    let unit = match scale {
        FalseColor::Levels => "percent of the output",
        FalseColor::Exposure => "stops from middle grey",
    };
    json!({"unit": unit, "bands": list.collect::<Vec<_>>()})
}

/// Name, description and parameter schema, as listed to MCP clients.
#[derive(Serialize)]
pub struct Listing {
    pub name: &'static str,
    pub description: &'static str,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
    pub annotations: Value,
}

pub fn listing() -> Vec<Listing> {
    all()
        .map(|m| Listing {
            name: m.name,
            description: m.description.trim(),
            input_schema: m.schema(),
            annotations: json!({"readOnlyHint": !m.changes, "openWorldHint": false}),
        })
        .collect()
}
