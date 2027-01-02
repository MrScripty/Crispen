//! Application state, layout and everything around the picture.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

use crispen::core::color::{
    Aces1Peak, Aces2Limit, ColorSpace, Gamut, OutputTransform, PRESETS, ToneMap, Transfer,
};
use crispen::core::grade::animate::{at_frame, get_param, set_param};
use crispen::core::grade::{Corrector, INPUT, Interpolation, NodeId, NodeKind, SCRIPT};
use crispen::gpu::{Context, wgpu};
use crispen::io::{MediaInfo, StillFormat, VideoFormat};
use crispen::{
    Between, BurnIn, BurnText, CUT_THRESHOLD, Clip, ClipFilter, ClipId, DeadPixelSearch,
    ExportFormat, ExportRequest, Eyes, Facts, GradeSource, JobState, Keeper, LightInfo, LightMeter,
    Lost, MarkColor, Marker, NodePlacement, Place, Placement, Project, Scope, Session, Stereo,
    StillId, Target, TrackMotions, WindowTracker,
};
use crispen_rpc::{Server, Shared};

use crate::gfx::{Align, Draw, HDR_FORMAT, Inputs, Light, Measured, Painter, Rect, rect};
use crate::surface::{Access, Balance, Command, Event, Job, Move, Range, SELECTED, Surface};
use crate::theme::*;
use crate::thumbs::{Subject, Thumbs};
use crate::ui::{Asked, Cursor, Input, Key, Mods, Response, State, Ui, What, id, number};
use crate::viewer::{Picker, Viewer};

/// The tab on the left that only 3D scenes have.
const SCENE_TAB: usize = 4;

/// The one where clips are exported.
const EXPORT_TAB: usize = 3;

/// The tab of control surfaces beside the scopes.
pub(crate) const SURFACE: usize = 3;

/// The one of markers.
pub(crate) const MARKERS: usize = 2;

/// When the next frame is needed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Next {
    Soon,
    /// Seconds from now.
    After(f64),
    Idle,
}

/// Work done after the panels are drawn, with the session at hand.
type Action = Box<dyn FnOnce(&mut App, &mut Session) -> crispen::Result<()>>;

const NO_DIALOG: &str = "This desktop has no file dialog. Install xdg-desktop-portal or \
     zenity, drop files on the window, or start Crispen with them.";

/// The folder of the project, or else that of its media.
fn beside(s: &Session) -> Option<PathBuf> {
    let clip = || s.project().clips.first().map(|c| c.path.as_path());
    let file = std::path::absolute(s.path().or_else(clip)?).ok()?;
    file.parent().map(Path::to_path_buf)
}

/// What a chosen file is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask {
    Import,
    OpenProject,
    SaveProject,
    ImportLut,
    /// A color script, for a new node.
    Script,
    ExportLut,
    ImportCdl,
    ExportCdl,
    ExportFrame,
    ExportClip,
    /// The folder for a file of every clip.
    ExportEach,
    Matte,
    /// A picture or video that takes the place of a sky.
    Sky,
    /// The other eye of a stereoscopic shot.
    RightEye,
    /// An edit list, then the folder that holds its media.
    ImportEdit,
    ColorTrace,
    /// A picture that lights a 3D scene.
    Environment,
    /// The folder for an object's graded textures.
    Textures,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportWhat {
    Clip,
    Each,
    Joined,
}

impl ExportWhat {
    const ALL: [(&str, Self); 3] = [
        ("This clip", Self::Clip),
        ("Each clip in its own file", Self::Each),
        ("All clips in one file", Self::Joined),
    ];
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum End {
    In,
    Out,
}

/// First and last frame a clip uses.
pub(crate) fn span(s: &mut Session, clip: ClipId) -> [u32; 2] {
    let frames = s.media_info(clip).map_or(1, |m| m.frames);
    s.project().clip(clip).map_or([0, 0], |c| c.span(frames))
}

#[derive(Debug, Clone, PartialEq)]
enum Leaving {
    New,
    Open(PathBuf),
    Recover,
    Quit,
}

/// The light of a node that is being measured.
pub(crate) struct Metering {
    pub target: Target,
    pub node: NodeId,
    /// The frame that all others are to match.
    pub like: u32,
    pub meter: Option<LightMeter>,
    /// All steps are undone as one.
    pub key: String,
}

pub(crate) struct Tracking {
    pub target: Target,
    pub node: NodeId,
    pub window: usize,
    pub forward: bool,
    /// Made on the first step.
    pub tracker: Option<WindowTracker>,
    pub key: String,
}

pub struct App {
    pub session: Shared,
    pub clip: Option<ClipId>,
    pub scope: Scope,
    pub node: NodeId,
    pub frame: u32,
    /// When it started, and from which place.
    pub(crate) playing: Option<(f64, u32)>,
    pub(crate) reel: crate::reel::Reel,
    pub(crate) viewer: Viewer,
    pub left_tab: usize,
    pub primary: usize,
    pub secondary: usize,
    /// Which of the sizing tools is shown: clip, node or stabilizer.
    pub framing: usize,
    /// Which tool of the light palette is shown, and the reflection that is edited.
    pub light_tool: usize,
    /// Which tools the right half of the detail palette shows.
    pub detail_tool: usize,
    /// The sliders for texture show what happens to color, not to brightness.
    pub texture_color: bool,
    pub ghost: usize,
    pub info: usize,
    pub(crate) channel: usize,
    pub(crate) hue_curve: usize,
    pub(crate) window: usize,
    pub(crate) warp: Option<(u32, u32)>,
    pub(crate) pin: usize,
    pub(crate) scopes: crate::scopes::Panel,
    pub(crate) selection: crate::scene::Selection,
    pub(crate) nodes: crate::nodes::Canvas,
    pub(crate) still: Option<StillId>,
    /// Where grades for all projects are kept.
    pub grades: PathBuf,
    /// Whether the Stills tab shows those.
    pub all_projects: bool,
    /// When the folder was last read, and what was in it: names and their thumbnails.
    saved: Option<(f64, Vec<(String, u64)>)>,
    /// The chosen one, and whether it is to be deleted.
    grade: Option<(String, bool)>,
    pub(crate) tracking: Option<Tracking>,
    /// What the window tracker follows.
    pub(crate) follows: TrackMotions,
    /// The clip whose movement is being measured, and the undo step's key.
    pub hdr_added: bool,
    /// 0 for hue and saturation, then the chroma and luma grids.
    pub warp_grid: usize,
    /// Layers of the matte file named first.
    pub(crate) layers: (String, Vec<String>),
    /// Settings of a copied node.
    pub(crate) copied: Option<Corrector>,
    pub(crate) steadying: Option<(ClipId, String)>,
    pub(crate) metering: Option<Metering>,
    pub(crate) searching: Option<DeadPixelSearch>,
    /// The clip that is searched for cuts, to be split there.
    cutting: Option<ClipId>,
    /// Whether all clips are shown in place of the strip, gallery and nodes.
    pub lightbox: bool,
    /// Which clips the strip and the lightbox show.
    pub filter: ClipFilter,
    /// The color that the next flag or marker gets.
    color: MarkColor,
    lightbox_columns: usize,
    pub(crate) thumbs: Thumbs,
    actions: Vec<Action>,
    message: Option<(String, f64)>,
    leaving: Option<Leaving>,
    keeper: Option<Keeper>,
    /// What programs before this one had not saved, newest first.
    lost: Vec<Lost>,
    dialog: Option<(Ask, Receiver<Vec<PathBuf>>)>,
    /// Where the next dialog starts.
    folder: Option<PathBuf>,
    server: Option<Server>,
    pub rpc_port: u16,
    /// Display and view pairs, read once.
    #[cfg(feature = "ocio")]
    ocio: Option<Vec<(String, String)>>,
    export_format: usize,
    export_all: bool,
    export_what: ExportWhat,
    /// The clip that the strip last scrolled to.
    in_strip: Option<ClipId>,
    export_light: bool,
    export_range: [f32; 2],
    export_size: usize,
    export_eyes: usize,
    /// What exports show on top of their pictures.
    pub burn: Burn,
    /// Fingerprint of the parts of the project every clip shares.
    pub(crate) look: (u64, u64),
    pub quit: bool,
    pub hdr: Hdr,
    /// Knobs and buttons outside of the computer.
    pub surface: Surface,
    pub(crate) now: f64,
}

/// How fast a clip plays, and what it shows between its frames.
fn speed(ui: &mut Ui, r: &mut Rect, place: &mut Placement) {
    let before = (place.speed * 100.0) as f32;
    let mut percent = before;
    let n = number(-10_000.0, 10_000.0, 100.0).decimals(1).speed(0.5);
    ui.field(r.take_top(ROW), "Speed %", "edit speed", &mut percent, &n);
    // A clip cannot stand still, so dragging passes over zero.
    if percent != before && percent.abs() >= 0.05 {
        place.speed = percent as f64 / 100.0;
    }
    if place.speed == 1.0 && place.between == Between::Nearest {
        return;
    }
    let all = [
        ("Repeat frames", Between::Nearest),
        ("Blend frames", Between::Blend),
        ("Follow movement", Between::Motion),
    ];
    let now = all.iter().position(|a| a.1 == place.between);
    let names = || all.map(|a| a.0.to_owned()).to_vec();
    let shown = all[now.unwrap_or(0)].0;
    if let Some(i) = ui.dropdown(r.take_top(24.0), "between", shown, names, now) {
        place.between = all[i].1;
    }
    r.take_top(4.0);
}

/// Text on exported pictures, as the Export tab offers it.
#[derive(Debug, Clone, PartialEq)]
pub struct Burn {
    pub timecode: bool,
    pub name: bool,
    /// Across the middle, for instance whose copy it is.
    pub text: String,
    pub size: f32,
}

impl Default for Burn {
    fn default() -> Self {
        Self {
            timecode: false,
            name: false,
            text: String::new(),
            size: 3.5,
        }
    }
}

impl Burn {
    fn request(&self) -> BurnIn {
        let size = self.size / 100.0;
        let line = |text: &str, place| BurnText {
            text: text.into(),
            place,
            size,
            ..BurnText::default()
        };
        let mut texts = Vec::new();
        if self.timecode {
            texts.push(line("{timecode}", Place::Bottom));
        }
        if self.name {
            texts.push(line("{clip}", Place::TopLeft));
        }
        if !self.text.is_empty() {
            texts.push(BurnText {
                size: (size * 2.5).min(0.5),
                opacity: 0.3,
                backing: 0.0,
                ..line(&self.text, Place::Center)
            });
        }
        BurnIn {
            texts,
            picture: None,
        }
    }
}

/// Showing pictures brighter than SDR white.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hdr {
    /// The window can take such pictures.
    pub offered: bool,
    pub on: bool,
    pub white_nits: f32,
}

impl Default for Hdr {
    fn default() -> Self {
        Self {
            offered: false,
            on: false,
            // Reference white of BT.2408.
            white_nits: 203.0,
        }
    }
}

/// HDR and scene-referred outputs cannot be judged on a plain desktop window,
/// so there they are shown rendered for sRGB.
pub(crate) fn substitute_display(o: &OutputTransform) -> Option<OutputTransform> {
    let t = o.space.transfer;
    (t.is_hdr_display() || t.is_scene_referred()).then(OutputTransform::default)
}

/// What can be shown and exported of stereoscopic shots.
pub(crate) const EYES: [(&str, Eyes); 6] = [
    ("Left eye", Eyes::Left),
    ("Right eye", Eyes::Right),
    ("Side by side", Eyes::SideBySide),
    ("Top and bottom", Eyes::TopBottom),
    ("Anaglyph", Eyes::Anaglyph),
    ("Difference", Eyes::Difference),
];

fn formats() -> Vec<(&'static str, ExportFormat)> {
    let video = [
        ("ProRes 422 HQ", VideoFormat::ProRes422Hq),
        ("ProRes 4444", VideoFormat::ProRes4444),
        ("DNxHR HQX", VideoFormat::DnxhrHqx),
        ("H.264", VideoFormat::H264),
        ("H.265 10-bit", VideoFormat::H265),
    ];
    let still = [
        ("EXR half float", StillFormat::Exr16),
        ("EXR float", StillFormat::Exr32),
        ("DPX 10-bit", StillFormat::Dpx10),
        ("TIFF 16-bit", StillFormat::Tiff16),
        ("PNG 16-bit", StillFormat::Png16),
        ("PNG 8-bit", StillFormat::Png8),
        ("JPEG", StillFormat::Jpeg),
    ];
    let video = video.map(|(n, f)| (n, ExportFormat::Video(f)));
    video
        .into_iter()
        .chain(still.map(|(n, f)| (n, ExportFormat::Still(f))))
        .collect()
}

impl App {
    fn new(session: Shared) -> Self {
        Self {
            session,
            clip: None,
            scope: Scope::Clip,
            node: 1,
            frame: 0,
            playing: None,
            reel: Default::default(),
            viewer: Viewer::default(),
            left_tab: 0,
            primary: 0,
            secondary: 0,
            framing: 0,
            light_tool: 0,
            detail_tool: 0,
            texture_color: false,
            ghost: 0,
            info: 0,
            channel: 0,
            hue_curve: 0,
            window: 0,
            warp: None,
            pin: 0,
            scopes: Default::default(),
            selection: Default::default(),
            nodes: Default::default(),
            still: None,
            grades: crispen::grades_folder(),
            all_projects: false,
            saved: None,
            grade: None,
            tracking: None,
            follows: TrackMotions::default(),
            hdr_added: false,
            warp_grid: 0,
            layers: Default::default(),
            copied: None,
            steadying: None,
            metering: None,
            searching: None,
            cutting: None,
            lightbox: false,
            filter: ClipFilter::All,
            color: MarkColor::default(),
            lightbox_columns: 5,
            thumbs: Thumbs::default(),
            actions: Vec::new(),
            message: None,
            leaving: None,
            keeper: None,
            lost: Vec::new(),
            dialog: None,
            folder: None,
            server: None,
            rpc_port: 7340,
            #[cfg(feature = "ocio")]
            ocio: None,
            export_format: 0,
            export_all: true,
            export_what: ExportWhat::Clip,
            in_strip: None,
            export_light: false,
            export_range: [0.0, 0.0],
            export_size: 0,
            export_eyes: 0,
            burn: Burn::default(),
            look: (u64::MAX, 0),
            quit: false,
            hdr: Hdr::default(),
            surface: Surface::default(),
            now: 0.0,
        }
    }

    pub(crate) fn act(
        &mut self,
        f: impl FnOnce(&mut App, &mut Session) -> crispen::Result<()> + 'static,
    ) {
        self.actions.push(Box::new(f));
    }

    /// What the viewer shows in place of an output it cannot show.
    pub(crate) fn stand_in(&self, o: &OutputTransform) -> Option<OutputTransform> {
        let shown = self.hdr.on && o.space.transfer.is_hdr_display();
        substitute_display(o).filter(|_| !shown)
    }

    pub fn say(&mut self, text: impl ToString) {
        self.message = Some((text.to_string(), self.now + 6.0));
    }

    pub(crate) fn target(&self) -> Option<Target> {
        Some(Target {
            clip: self.clip?,
            scope: self.scope,
        })
    }

    /// Whether the mouse is changing something.
    pub(crate) fn merge_key(ui: &Ui) -> Option<String> {
        ui.i.down[0].then(|| format!("press {}", ui.s.press))
    }

    /// The selected node's parameters at the playhead.
    pub(crate) fn shown(&self, p: &Project) -> Option<Corrector> {
        let g = p.grade(self.target()?).ok()?;
        if self.compound(&g.graph).is_some() {
            return None;
        }
        at_frame(&g.graph, &g.animation, self.frame)
            .corrector(self.node)
            .ok()
            .cloned()
    }

    /// Store changed parameters. Animated ones get a keyframe at the playhead.
    pub(crate) fn commit(
        &mut self,
        s: &mut Session,
        shown: &Corrector,
        next: Corrector,
        merge: Option<String>,
    ) {
        let (Some(t), node, frame) = (self.target(), self.node, self.frame) else {
            return;
        };
        let r = s.edit(merge.as_deref(), |p| {
            let g = p.grade_mut(t)?;
            let kind = |c| NodeKind::Corrector {
                corrector: Box::new(c),
            };
            let (was, now) = (kind(shown.clone()), kind(next));
            g.graph.corrector(node)?;
            g.replace_node(node, Some(frame), &was, now)
        });
        if let Err(e) = r {
            self.say(e);
        }
    }

    /// Keep selections pointing at things that exist.
    fn settle(&mut self, s: &mut Session) {
        let p = s.snapshot();
        if self.look.0 != s.revision() {
            let mut h = DefaultHasher::new();
            format!("{:?} {:?} {:?}", p.color, p.groups, p.timeline).hash(&mut h);
            self.look = (s.revision(), h.finish());
        }
        if self.clip.is_none_or(|c| p.clip(c).is_err()) {
            self.clip = p.clips.first().map(|c| c.id);
            self.frame = 0;
            self.playing = None;
        }
        let Some(clip) = self.clip.and_then(|c| p.clip(c).ok()) else {
            return;
        };
        if clip.group.is_none() && matches!(self.scope, Scope::GroupPre | Scope::GroupPost) {
            self.scope = Scope::Clip;
        }
        if clip.scene.is_none() {
            self.selection = Default::default();
            self.left_tab = self.left_tab.min(SCENE_TAB - 1);
            if matches!(self.scope, Scope::Textures(_)) {
                self.scope = Scope::Clip;
            }
        }
        if let Some(g) = self.target().and_then(|t| p.grade(t).ok())
            && g.graph.node(self.node).is_err()
        {
            self.node = g.graph.output;
        }
        if let Some(g) = self.target().and_then(|t| p.grade(t).ok())
            && let Some(c) = self.compound(&g.graph)
        {
            // Closed, it is known by the node that its image comes from.
            self.node = g.graph.compound_end(c).unwrap_or(self.node);
            self.viewer.picker = Picker::None;
        }
        self.still = self.still.filter(|id| p.still(*id).is_ok());
        let [first, last] = span(s, clip.id);
        self.frame = self.frame.clamp(first, last);
    }

    pub fn select_clip(&mut self, clip: ClipId) {
        if self.clip != Some(clip) {
            self.clip = Some(clip);
            self.frame = 0;
            self.playing = None;
            self.node = NodeId::MAX;
            self.viewer.picker = Picker::None;
            self.select_object(None);
        }
    }

    // ── Files ───────────────────────────────────────────────────────────────

    pub(crate) fn ask(&mut self, what: Ask, name: String) {
        if self.dialog.is_some() {
            return;
        }
        let (send, receive) = channel();
        let folder = self.folder.clone();
        // The dialog belongs to the desktop and must not stall drawing.
        let spawned = std::thread::Builder::new()
            .name("file dialog".into())
            .spawn(move || {
                let opened = Instant::now();
                let mut d = rfd::FileDialog::new();
                if let Some(folder) = folder {
                    d = d.set_directory(folder);
                }
                let one = |p: Option<PathBuf>| p.into_iter().collect();
                let files = match what {
                    Ask::Import => d.set_title("Import media").pick_files().unwrap_or_default(),
                    Ask::OpenProject => one(d
                        .set_title("Open project")
                        .add_filter("Crispen project", &["crispen"])
                        .pick_file()),
                    Ask::ImportLut => d
                        .set_title("Import LUTs")
                        .add_filter("Cube LUT", &["cube"])
                        .pick_files()
                        .unwrap_or_default(),
                    Ask::Script => one(d
                        .set_title("Load a color script")
                        .add_filter("DCTL script", &["dctl"])
                        .pick_file()),
                    Ask::ImportCdl => one(d
                        .set_title("Import CDL")
                        .add_filter("ASC CDL", &["cdl", "cc", "ccc", "edl"])
                        .pick_file()),
                    Ask::ImportEdit => {
                        let list = d
                            .set_title("Import edit")
                            .add_filter("EDL, XML or AAF", &["edl", "xml", "fcpxml", "aaf"])
                            .pick_file();
                        let folder = list.as_ref().and_then(|_| {
                            let d = rfd::FileDialog::new();
                            d.set_title("Folder with the media").pick_folder()
                        });
                        list.into_iter().chain(folder).collect()
                    }
                    Ask::ColorTrace => one(d
                        .set_title("Copy grades from project")
                        .add_filter("Crispen project", &["crispen"])
                        .pick_file()),
                    Ask::RightEye => one(d.set_title("Choose the right eye").pick_file()),
                    Ask::Environment => one(d
                        .set_title("Choose an equirectangular picture")
                        .add_filter("Pictures", &["exr", "hdr", "tif", "tiff", "png", "jpg"])
                        .pick_file()),
                    Ask::Textures => one(d.set_title("Folder for the textures").pick_folder()),
                    Ask::ExportEach => one(d.set_title("Folder for the clips").pick_folder()),
                    Ask::Sky => one(d.set_title("Choose a sky").pick_file()),
                    Ask::Matte => one(d.set_title("Choose a matte").pick_file()),
                    _ => one(d.set_title("Save as").set_file_name(name).save_file()),
                };
                // Nobody cancels that quickly: the desktop has no dialog to offer.
                if files.is_empty() && opened.elapsed() < Duration::from_millis(200) {
                    return;
                }
                let _ = send.send(files);
            });
        match spawned {
            Ok(_) => self.dialog = Some((what, receive)),
            Err(e) => self.say(e),
        }
    }

    /// Use files chosen for a purpose. The desktop's dialog has already asked
    /// before replacing an existing file.
    pub fn use_files(
        &mut self,
        s: &mut Session,
        what: Ask,
        files: &[PathBuf],
    ) -> crispen::Result<()> {
        let Some(first) = files.first() else {
            return Ok(());
        };
        let t = self.target();
        let write = |text: String| {
            std::fs::write(first, text)
                .map_err(|e| crispen::Error::Invalid(format!("{}: {e}", first.display())))
        };
        match (what, t) {
            (Ask::Import, _) => {
                let mut media = sequences(files);
                let is_project = |f: &PathBuf| f.extension().is_some_and(|e| e == "crispen");
                let project = media.iter().position(is_project);
                let project = project.map(|i| media.split_off(i).swap_remove(0));
                let before = s.project().clips.len();
                let imported = s.import_all(&media);
                // Also after an error, some may have come in.
                if let Some(c) = s.project().clips[before..].last().cloned() {
                    self.select_clip(c.id);
                    if c.scene.is_some() {
                        self.left_tab = SCENE_TAB;
                    }
                }
                imported?;
                if let Some(p) = project {
                    self.leave(s, Leaving::Open(p));
                }
            }
            (Ask::Environment | Ask::Textures, _) => self.use_scene_file(s, what, first)?,
            (Ask::OpenProject, _) => self.leave(s, Leaving::Open(first.clone())),
            (Ask::SaveProject, _) => {
                let path = if first.extension().is_some() {
                    first.clone()
                } else {
                    first.with_extension("crispen")
                };
                s.save(&path)?;
                self.say(format!("Saved {}", path.display()));
                self.finish_leaving(s)?;
            }
            (Ask::ImportEdit, _) => {
                let r = s.import_edit(first, &files[1..])?;
                if let Some(c) = r.clips.first() {
                    self.select_clip(*c);
                }
                let open = r.missing.iter().chain(&r.notes).next();
                self.say(match (r.missing.len(), open) {
                    (0, None) => format!("Added {} shots", r.clips.len()),
                    (n, open) => format!(
                        "Added {} shots, {n} not found. {}",
                        r.clips.len(),
                        open.map_or("", |o| o)
                    ),
                });
            }
            (Ask::ColorTrace, _) => {
                let r = s.color_trace(first, &[])?;
                let (n, of) = (r.matched.len(), r.matched.len() + r.unmatched.len());
                self.say(format!("Copied grades to {n} of {of} clips"));
            }
            (Ask::ImportLut, _) => {
                for f in files {
                    s.import_lut(f)?;
                }
                self.left_tab = 1;
            }
            (Ask::Script, Some(_)) => {
                let name = s.import_script(first)?;
                self.add_effect(format!("{SCRIPT}{name}"));
            }
            (Ask::ExportLut, Some(t)) => {
                let (lut, dropped) = s.bake_lut(t.clip, self.frame, 65, None)?;
                write(lut.to_cube())?;
                self.say(match dropped.is_empty() {
                    true => "LUT written".to_owned(),
                    false => format!(
                        "LUT written without {}, which depend on position",
                        dropped.join(", ")
                    ),
                });
            }
            (Ask::RightEye, Some(t)) => {
                let now = s.project().clip(t.clip)?.stereo.clone();
                let stereo = Stereo {
                    right: first.clone(),
                    ..now.unwrap_or_default()
                };
                s.set_stereo(t.clip, Some(stereo), None)?;
            }
            (Ask::Sky, Some(t)) => {
                s.use_sky(t, self.single(s)?, first)?;
            }
            (Ask::Matte, Some(t)) => {
                s.use_matte(t, self.single(s)?, first)?;
            }
            (Ask::ImportCdl, Some(t)) => {
                let text = std::fs::read_to_string(first)
                    .map_err(|e| crispen::Error::Invalid(e.to_string()))?;
                let list = crispen::core::cdl::Cdl::parse(&text)?;
                if let Some(cdl) = list.first() {
                    s.apply_cdl(t, self.single(s)?, cdl)?;
                }
            }
            (Ask::ExportCdl, Some(t)) => write(crispen::core::cdl::Cdl::to_ccc(&[
                s.cdl(t, self.single(s)?)?
            ]))?,
            (Ask::ExportFrame, Some(t)) => {
                s.export_frame(t.clip, self.frame, first, None, true)?;
                self.say(format!("Wrote {}", first.display()));
            }
            (Ask::ExportClip | Ask::ExportEach, Some(t)) => {
                let format = formats()[self.export_format].1;
                let mut clips = s.project().clips.iter().map(|c| c.id);
                let each = what == Ask::ExportEach;
                let joined = !each && self.export_what == ExportWhat::Joined && clips.len() > 1;
                let (clip, followed_by) = match joined.then(|| clips.next()).flatten() {
                    Some(c) => (c, clips.collect()),
                    None => (t.clip, Vec::new()),
                };
                let range =
                    (!self.export_all && !joined).then(|| self.export_range.map(|v| v as u32));
                let fit = [
                    None,
                    Some([3840, 2160]),
                    Some([1920, 1080]),
                    Some([1280, 720]),
                ][self.export_size];
                let light = match self.export_light && carries_light(s, format) {
                    true => LightInfo::Measure,
                    false => LightInfo::Unknown,
                };
                let at_speed = !each && !joined && s.project().clip(clip)?.placement.speed != 1.0;
                let request = ExportRequest {
                    clip,
                    at_speed,
                    followed_by,
                    path: first.clone(),
                    format,
                    range,
                    output: None,
                    fit,
                    eyes: EYES[self.export_eyes].1,
                    light,
                    burn_in: self.burn.request(),
                    // Only asking for a file name also asks before replacing it.
                    overwrite: !each,
                };
                if each {
                    let clips: Vec<_> = s.project().clips.iter().map(|c| c.id).collect();
                    s.export_each(&clips, &request)?;
                } else {
                    s.start_export(request)?;
                }
                self.left_tab = 3;
            }
            _ => {}
        }
        Ok(())
    }

    fn leave(&mut self, s: &mut Session, to: Leaving) {
        let cuts_export = to == Leaving::Quit && exporting(s);
        self.leaving = Some(to);
        if !s.is_modified()
            && !cuts_export
            && let Err(e) = self.finish_leaving(s)
        {
            self.say(e);
        }
    }

    fn finish_leaving(&mut self, s: &mut Session) -> crispen::Result<()> {
        match self.leaving.take() {
            None => return Ok(()),
            Some(Leaving::Quit) => self.quit = true,
            Some(Leaving::New) => s.reset(),
            Some(Leaving::Open(p)) => s.open(&p)?,
            Some(Leaving::Recover) if self.lost.is_empty() => {}
            Some(Leaving::Recover) => {
                s.recover(&self.lost[0])?;
                let lost = self.lost.remove(0);
                match &mut self.keeper {
                    Some(k) => k.went_on_from(lost),
                    None => drop(lost),
                }
                self.say("Recovered. Save to keep it.");
            }
        }
        self.clip = None;
        self.thumbs.clear();
        Ok(())
    }

    /// Keep copies of unsaved work, and offer those that were left behind.
    pub fn keep_copies(&mut self, keeper: Keeper) {
        self.lost = keeper.lost();
        self.keeper = Some(keeper);
    }

    pub fn request_quit(&mut self) {
        self.act(|app, s| {
            app.leave(s, Leaving::Quit);
            Ok(())
        });
    }

    fn save(&mut self, s: &mut Session) -> crispen::Result<()> {
        match s.path().map(Path::to_owned) {
            Some(p) => {
                s.save(&p)?;
                self.say("Saved");
                self.finish_leaving(s)
            }
            None => {
                self.ask(Ask::SaveProject, "untitled.crispen".into());
                Ok(())
            }
        }
    }

    /// Let agents on this machine work on the open project.
    pub fn serve(&mut self, on: bool) {
        if !on {
            self.server = None;
            return;
        }
        match Server::start(self.session.clone(), self.rpc_port) {
            Ok(s) => {
                self.say(format!("Agents can connect at http://{}", s.address()));
                self.server = Some(s);
            }
            Err(e) => self.say(format!("Port {}: {e}", self.rpc_port)),
        }
    }

    /// Port of the agent API while it is on.
    pub fn agent_port(&self) -> Option<u16> {
        self.server.as_ref().map(|s| s.address().port())
    }

    // ── Panels ──────────────────────────────────────────────────────────────

    fn toolbar(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        ui.d.fill(r, 0.0, HEADER);
        let mut row = r.inset(5.0);
        let menu = || {
            [
                "New project",
                "Open project…",
                "Save",
                "Save as…",
                "Import media…",
                "Import edit…",
                "Copy grades from project…",
            ]
            .map(str::to_owned)
            .to_vec()
        };
        match ui.dropdown(row.take_left(74.0), "file", "File", menu, None) {
            Some(0) => self.leave(s, Leaving::New),
            Some(1) => self.ask(Ask::OpenProject, String::new()),
            Some(2) => self.act(|a, s| a.save(s)),
            Some(3) => self.ask(Ask::SaveProject, "untitled.crispen".into()),
            Some(4) => self.ask(Ask::Import, String::new()),
            Some(5) => self.ask(Ask::ImportEdit, String::new()),
            Some(6) => self.ask(Ask::ColorTrace, String::new()),
            _ => {}
        }
        row.take_left(10.0);
        if ui.button(row.take_left(70.0), "Import") {
            self.ask(Ask::Import, String::new());
        }
        row.take_left(10.0);
        if ui.button_if(row.take_left(56.0), "Undo", s.can_undo()) {
            s.undo();
        }
        row.take_left(4.0);
        if ui.button_if(row.take_left(56.0), "Redo", s.can_redo()) {
            s.redo();
        }
        let on = self.server.is_some();
        let label = match &self.server {
            Some(s) => format!("Agent API on port {}", s.address().port()),
            None => "Agent API off".into(),
        };
        if ui.toggle(row.take_right(170.0), &label, on) {
            self.serve(!on);
        }
        row.take_right(10.0);
        if ui.toggle(row.take_right(110.0), "Bypass grade", self.viewer.bypass) {
            self.viewer.bypass ^= true;
        }
        row.take_right(6.0);
        if ui.toggle(row.take_right(84.0), "Lightbox", self.lightbox) {
            self.lightbox ^= true;
        }
        row.take_right(6.0);
        let kinds = ClipFilter::choices(s.project());
        // A group may be gone, or the last flag of a color.
        let current = kinds.iter().position(|k| *k == self.filter);
        if current.is_none() {
            self.filter = ClipFilter::All;
        }
        let names = || kinds.iter().map(ClipFilter::name).collect();
        let shown = self.filter.name();
        let place = row.take_right(130.0);
        if let Some(i) = ui.dropdown(place, "clip filter", &shown, names, current) {
            self.filter = kinds[i].clone();
            self.in_strip = None;
        }
        let name = s
            .path()
            .and_then(Path::file_stem)
            .map_or("Untitled".into(), |n| n.to_string_lossy().into_owned());
        let title = if s.is_modified() {
            format!("{name} (unsaved)")
        } else {
            name
        };
        ui.d.text(
            rect(r.x + r.w * 0.3, r.y, r.w * 0.4, r.h),
            &title,
            NORMAL,
            TEXT,
            Align::Center,
        );
    }

    fn left(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let mut r = r;
        ui.d.fill(r, 0.0, PANEL);
        let head = r.take_top(28.0);
        ui.d.fill(head, 0.0, HEADER);
        let p = s.snapshot();
        let tabs = ["Stills", "LUTs", "Color", "Export", "Scene"];
        let count = tabs.len() - usize::from(self.scene_settings(&p).is_none());
        if let Some(t) = ui.tabs(head, &tabs[..count], self.left_tab) {
            self.left_tab = t;
        }
        match self.left_tab {
            0 => self.stills(ui, &p, r),
            1 => self.luts(ui, s, &p, r),
            2 => self.color(ui, s, &p, r),
            SCENE_TAB => self.scene_panel(ui, s, &p, r),
            _ => self.export(ui, s, r),
        }
    }

    /// Grades in files, for all projects.
    fn saved_grades(&mut self, ui: &mut Ui, r: Rect) {
        let mut r = r;
        if self.saved.as_ref().is_none_or(|(t, _)| self.now - t > 2.0) {
            let mut list = Vec::new();
            for name in crispen::saved_grades(&self.grades) {
                let Ok(path) = crispen::grade_path(&self.grades, &name) else {
                    continue;
                };
                let when = path.metadata().and_then(|m| m.modified()).ok();
                let mut h = DefaultHasher::new();
                (&path, when).hash(&mut h);
                self.thumbs.files.insert(h.finish(), path);
                list.push((name, h.finish()));
            }
            self.saved = Some((self.now, list));
        }
        let list = self.saved.as_ref().map_or(Vec::new(), |s| s.1.clone());
        self.grade = self
            .grade
            .take()
            .filter(|(g, _)| list.iter().any(|(n, _)| n == g));

        let row = r.take_top(26.0);
        if ui.button_if(row.column(0, 3, 6.0), "Keep", self.target().is_some()) {
            self.act(|a, s| {
                let Some(t) = a.target() else { return Ok(()) };
                let name = s.project().clip(t.clip)?.name.clone();
                let name = name.replace(|c: char| "/\\:*?\"<>|".contains(c), "-");
                let name = name.trim_start_matches('.');
                let known = crispen::saved_grades(&a.grades);
                let names = (1..).map(|n| format!("{name} {n}"));
                let free = names.into_iter().find(|n| !known.contains(n));
                let free = free.unwrap_or_default();
                let path = crispen::grade_path(&a.grades, &free)?;
                s.save_grade(GradeSource::Clip(t, a.frame), &path)?;
                a.saved = None;
                a.grade = Some((free, false));
                Ok(())
            });
        }
        let chosen = self.grade.clone();
        let ready = chosen.is_some() && self.clip.is_some();
        if ui.button_if(row.column(1, 3, 6.0), "Apply", ready)
            && let Some((name, _)) = chosen.clone()
        {
            self.act(move |a, s| a.apply_saved(s, &name));
        }
        // Files do not come back with Undo, so it takes a second click.
        let sure = chosen.as_ref().is_some_and(|c| c.1);
        let text = if sure { "Really?" } else { "Delete" };
        if ui.button_if(row.column(2, 3, 6.0), text, chosen.is_some())
            && let Some((name, _)) = chosen.clone()
        {
            if sure {
                let gone = crispen::grade_path(&self.grades, &name)
                    .map_err(|e| e.to_string())
                    .and_then(|p| std::fs::remove_file(p).map_err(|e| e.to_string()));
                if let Err(e) = gone {
                    self.say(e);
                }
                (self.grade, self.saved) = (None, None);
            } else {
                self.grade = Some((name, true));
            }
        }
        r.take_top(6.0);
        if let Some((name, _)) = chosen
            && let Some(new) =
                ui.text_field(r.take_top(24.0), ("grade name", &name), &name, Align::Left)
        {
            let path = |n: &str| crispen::grade_path(&self.grades, n);
            let moved = match (path(&name), path(new.trim())) {
                (Ok(_), Ok(to)) if to.exists() => Err("There is one with this name".to_owned()),
                (Ok(from), Ok(to)) => std::fs::rename(from, to).map_err(|e| e.to_string()),
                (Err(e), _) | (_, Err(e)) => Err(e.to_string()),
            };
            match moved {
                Ok(()) => self.grade = Some((new.trim().to_owned(), false)),
                Err(e) => self.say(e),
            }
            self.saved = None;
        }
        r.take_top(6.0);
        if list.is_empty() {
            ui.note(
                r.take_top(20.0),
                "Keep saves a grade for every project.",
                Align::Left,
            );
            return;
        }
        let w = (r.w - 14.0) / 2.0;
        let cell = w * 9.0 / 16.0 + 22.0;
        let offset = ui.scroll("saved grades", r, list.len().div_ceil(2) as f32 * cell);
        ui.d.push_clip(r);
        for (i, (name, key)) in list.into_iter().enumerate() {
            let t = rect(
                r.x + (i % 2) as f32 * (w + 6.0),
                r.y + (i / 2) as f32 * cell - offset,
                w,
                w * 9.0 / 16.0,
            );
            if t.bottom() + 22.0 < r.y || t.y > r.bottom() {
                continue;
            }
            let on = self.grade.as_ref().is_some_and(|g| g.0 == name);
            let res = self.thumbnail(ui, ("saved", key), t, (Subject::Saved(key), 1, 0), on);
            ui.note(rect(t.x, t.bottom(), t.w, 18.0), &name, Align::Left);
            if res.double {
                let name = name.clone();
                self.act(move |a, s| a.apply_saved(s, &name));
            }
            if res.clicked && !on {
                self.grade = Some((name, false));
            }
        }
        ui.d.pop_clip();
    }

    fn apply_saved(&mut self, s: &mut Session, name: &str) -> crispen::Result<()> {
        let Some(t) = self.target() else {
            return Ok(());
        };
        let path = crispen::grade_path(&self.grades, name)?;
        let off = s.load_grade(&path, t, false)?;
        if !off.is_empty() {
            let nodes: Vec<_> = off.iter().map(ToString::to_string).collect();
            self.say(format!(
                "Select the object again and turn on node {}",
                nodes.join(", ")
            ));
        }
        Ok(())
    }

    /// A small picture with a frame around it.
    fn thumbnail(
        &mut self,
        ui: &mut Ui,
        key: impl Hash,
        t: Rect,
        (subject, stamp, frame): (Subject, u64, u32),
        on: bool,
    ) -> Response {
        let res = ui.interact(id(key), t);
        if let Some(slot) = self.thumbs.get(subject, stamp, frame) {
            ui.d.thumb(t, 3.0, slot, 1.0);
        }
        let color = match (on, res.hover) {
            (true, _) => ACCENT,
            (_, true) => DIM,
            _ => LINE,
        };
        ui.d.stroke(t, 3.0, if on { 2.0 } else { 1.0 }, color);
        res
    }

    fn stills(&mut self, ui: &mut Ui, p: &Project, r: Rect) {
        let mut r = r.inset(8.0);
        let row = r.take_top(24.0);
        for (i, name) in ["This project", "All projects"].into_iter().enumerate() {
            let on = self.all_projects == (i == 1);
            if ui.toggle(row.column(i, 2, 6.0), name, on) {
                self.all_projects = i == 1;
            }
        }
        r.take_top(6.0);
        if self.all_projects {
            return self.saved_grades(ui, r);
        }
        let row = r.take_top(26.0);
        if ui.button_if(row.column(0, 3, 6.0), "Grab", self.clip.is_some()) {
            self.grab_still();
        }
        let chosen = self.still;
        if ui.button_if(
            row.column(1, 3, 6.0),
            "Apply",
            chosen.is_some() && self.clip.is_some(),
        ) {
            self.act(move |a, s| {
                s.apply_still(chosen.unwrap_or_default(), a.clip.unwrap_or_default())
            });
        }
        if ui.button_if(row.column(2, 3, 6.0), "Delete", chosen.is_some()) {
            self.act(move |_, s| s.remove_still(chosen.unwrap_or_default()));
        }
        r.take_top(8.0);
        if p.stills.is_empty() {
            ui.note(
                r.take_top(20.0),
                "Grab keeps a frame and its grade.",
                Align::Left,
            );
            return;
        }
        let w = (r.w - 14.0) / 2.0;
        let cell = w * 9.0 / 16.0 + 22.0;
        let offset = ui.scroll("stills", r, p.stills.len().div_ceil(2) as f32 * cell);
        ui.d.push_clip(r);
        for (i, still) in p.stills.iter().enumerate() {
            let t = rect(
                r.x + (i % 2) as f32 * (w + 6.0),
                r.y + (i / 2) as f32 * cell - offset,
                w,
                w * 9.0 / 16.0,
            );
            let on = self.still == Some(still.id);
            let subject = (Subject::Still(still.id), 1 ^ self.look.1, still.frame);
            let res = self.thumbnail(ui, ("still", still.id), t, subject, on);
            ui.note(rect(t.x, t.bottom(), t.w, 18.0), &still.name, Align::Left);
            if res.clicked {
                self.still = Some(still.id);
            }
            if res.double {
                let id = still.id;
                self.act(move |a, s| s.apply_still(id, a.clip.unwrap_or_default()));
            }
        }
        ui.d.pop_clip();
    }

    fn luts(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, r: Rect) {
        let mut r = r.inset(8.0);
        let row = r.take_top(26.0);
        if ui.button(row.column(0, 2, 6.0), "Import…") {
            self.ask(Ask::ImportLut, String::new());
        }
        if ui.button_if(row.column(1, 2, 6.0), "Export grade…", self.clip.is_some()) {
            self.ask(Ask::ExportLut, "grade.cube".into());
        }
        r.take_top(8.0);
        let used = self.shown(p).and_then(|c| c.lut).map(|l| l.name);
        // Scripts are listed behind the tables.
        let mut names: Vec<String> = s.luts().names().map(|n| n.to_string()).collect();
        let tables = names.len();
        names.extend(s.luts().scripts().map(|(n, _)| n.to_string()));
        if names.is_empty() {
            ui.note(
                r.take_top(20.0),
                "Imported LUTs and scripts are stored in the project.",
                Align::Left,
            );
        }
        let offset = ui.scroll("luts", r, names.len() as f32 * ROW);
        ui.d.push_clip(r);
        for (i, name) in names.into_iter().enumerate() {
            let line = rect(r.x, r.y + i as f32 * ROW - offset, r.w - 6.0, ROW);
            let mut hit = line;
            let remove = hit.take_right(24.0);
            let script = i >= tables;
            let res = ui.interact(id(("lut", script, &name)), hit);
            let on = !script && used.as_ref() == Some(&name);
            if on || res.hover {
                ui.d.fill(line, 3.0, if on { ACCENT_DARK } else { FIELD });
            }
            ui.d.text(
                rect(hit.x + 8.0, hit.y, hit.w - 8.0, hit.h),
                &if script {
                    format!("Script: {name}")
                } else {
                    name.clone()
                },
                NORMAL,
                TEXT,
                Align::Left,
            );
            if ui.hovering(line) {
                let c = remove.center();
                ui.d.line([c[0] - 3.5, c[1] - 3.5], [c[0] + 3.5, c[1] + 3.5], 1.3, DIM);
                ui.d.line([c[0] - 3.5, c[1] + 3.5], [c[0] + 3.5, c[1] - 3.5], 1.3, DIM);
            }
            if ui
                .interact(id(("remove lut", script, &name)), remove)
                .clicked
            {
                let name = name.clone();
                self.act(move |_, s| match script {
                    true => s.remove_script(&name),
                    false => s.remove_lut(&name),
                });
            }
            if res.clicked && script {
                self.add_effect(format!("{SCRIPT}{name}"));
            } else if res.clicked
                && let Some(t) = self.target()
            {
                self.act(move |a, s| {
                    s.edit_node(t, a.single(s)?, None, |c| {
                        c.lut = if on {
                            None
                        } else {
                            Some(crispen::core::grade::LutRef {
                                name,
                                intensity: 1.0,
                            })
                        };
                    })
                });
            }
        }
        ui.d.pop_clip();
    }

    /// Dropdown over the built-in color spaces.
    fn space_menu(ui: &mut Ui, r: Rect, label: &str, now: ColorSpace) -> Option<ColorSpace> {
        ui.note(rect(r.x, r.y, r.w, 18.0), label, Align::Left);
        let current = PRESETS.iter().position(|p| p.space == now);
        let shown = current.map_or_else(|| now.id().to_string(), |i| PRESETS[i].label.to_owned());
        let options = || PRESETS.iter().map(|p| p.label.to_owned()).collect();
        ui.dropdown(
            rect(r.x, r.y + 18.0, r.w, 24.0),
            ("space", label),
            &shown,
            options,
            current,
        )
        .map(|i| PRESETS[i].space)
    }

    pub(crate) fn tone_menu(ui: &mut Ui, r: Rect, now: ToneMap) -> Option<ToneMap> {
        let maps = [
            ("Automatic", ToneMap::Auto),
            ("None", ToneMap::None),
            ("Neutral", ToneMap::Neutral),
            (
                "ACES 2",
                ToneMap::Aces2 {
                    limit: Aces2Limit::Output,
                },
            ),
            (
                "ACES 2, P3 colors",
                ToneMap::Aces2 {
                    limit: Aces2Limit::P3D65,
                },
            ),
            (
                "ACES 2, Rec.709 colors",
                ToneMap::Aces2 {
                    limit: Aces2Limit::Rec709,
                },
            ),
            (
                "ACES 1.3 SDR video",
                ToneMap::Aces1 {
                    peak: Aces1Peak::SdrVideo,
                },
            ),
            (
                "ACES 1.3 SDR cinema",
                ToneMap::Aces1 {
                    peak: Aces1Peak::SdrCinema,
                },
            ),
            (
                "ACES 1.3 1000 nits",
                ToneMap::Aces1 {
                    peak: Aces1Peak::Nits1000,
                },
            ),
            (
                "ACES 1.3 2000 nits",
                ToneMap::Aces1 {
                    peak: Aces1Peak::Nits2000,
                },
            ),
            (
                "ACES 1.3 4000 nits",
                ToneMap::Aces1 {
                    peak: Aces1Peak::Nits4000,
                },
            ),
        ];
        ui.note(rect(r.x, r.y, r.w, 18.0), "Tone mapping", Align::Left);
        let current = maps.iter().position(|m| m.1 == now);
        let options = || maps.iter().map(|m| m.0.to_owned()).collect();
        ui.dropdown(
            rect(r.x, r.y + 18.0, r.w, 24.0),
            "tone map",
            current.map_or("", |i| maps[i].0),
            options,
            current,
        )
        .map(|i| maps[i].1)
    }

    /// The same with a first entry for no choice.
    /// Whether a space is that of a display with more colors than Rec.709.
    pub(crate) fn holds_more(s: ColorSpace) -> bool {
        !s.transfer.is_scene_referred() && s.gamut != Gamut::Rec709
    }

    /// Choose the gamut that colors have to stay in.
    pub(crate) fn limit_menu(ui: &mut Ui, r: Rect, now: &mut Option<Gamut>) {
        const ALL: [(&str, Option<Gamut>); 3] = [
            ("All the output holds", None),
            ("P3-D65", Some(Gamut::P3D65)),
            ("Rec.709", Some(Gamut::Rec709)),
        ];
        ui.note(rect(r.x, r.y, r.w, 18.0), "Colors used", Align::Left);
        let current = ALL.iter().position(|(_, g)| g == now);
        let shown = match (current, *now) {
            (Some(i), _) => ALL[i].0,
            (None, other) => other.map_or("", Gamut::label),
        };
        let options = || ALL.iter().map(|(n, _)| (*n).to_owned()).collect();
        let field = rect(r.x, r.y + 18.0, r.w, 24.0);
        if let Some(i) = ui.dropdown(field, "gamut limit", shown, options, current) {
            *now = ALL[i].1;
        }
    }

    pub(crate) fn space_choice(
        ui: &mut Ui,
        r: Rect,
        (label, none): (&str, &str),
        now: &mut Option<ColorSpace>,
    ) {
        ui.note(rect(r.x, r.y, r.w, 18.0), label, Align::Left);
        let current = match *now {
            None => Some(0),
            Some(s) => PRESETS.iter().position(|p| p.space == s).map(|i| i + 1),
        };
        let shown = now.map_or_else(|| none.to_owned(), |s| s.label());
        let all = std::iter::once(none).chain(PRESETS.iter().map(|p| p.label));
        let options = || all.map(str::to_owned).collect();
        let field = rect(r.x, r.y + 18.0, r.w, 24.0);
        if let Some(i) = ui.dropdown(field, ("space", label), &shown, options, current) {
            *now = i.checked_sub(1).map(|i| PRESETS[i].space);
        }
    }

    fn color(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, r: Rect) {
        let all = r.inset(10.0);
        let mut r = ui.list("color", all);
        let mut color = p.color.clone();
        if let Some(c) = self.clip.and_then(|c| p.clip(c).ok()) {
            let mut next = c.clone();
            if let Some(v) = Self::space_menu(ui, r.take_top(50.0), "Clip input", c.source_space) {
                next.source_space = v;
            }
            ui.note(r.take_top(18.0), "Clip name", Align::Left);
            if let Some(n) =
                ui.text_field(r.take_top(24.0), ("clip name", c.id), &c.name, Align::Left)
            {
                next.name = n;
            }
            r.take_top(6.0);
            ui.note(
                r.take_top(18.0),
                "Clip group (clips in a group share grades)",
                Align::Left,
            );
            let group = c.group.clone().unwrap_or_default();
            if let Some(n) =
                ui.text_field(r.take_top(24.0), ("clip group", c.id), &group, Align::Left)
            {
                let id = c.id;
                self.act(move |_, s| s.set_group(id, Some(n.trim()).filter(|n| !n.is_empty())));
            }
            if next != *c {
                self.act(move |_, s| {
                    s.edit(None, |p| {
                        let id = next.id;
                        *p.clip_mut(id)? = next;
                        Ok(())
                    })
                });
            }
            r.take_top(12.0);
        }
        if let Some(v) = Self::space_menu(
            ui,
            r.take_top(50.0),
            "Timeline (tools work here)",
            color.timeline,
        ) {
            color.timeline = v;
        }
        if let Some(v) = Self::space_menu(ui, r.take_top(50.0), "Output", color.output.space) {
            color.output.space = v;
        }
        if let Some(m) = Self::tone_menu(ui, r.take_top(42.0), color.output.tone_map) {
            color.output.tone_map = m;
        }
        r.take_top(6.0);
        if color.output.space.transfer.is_hdr_display() {
            let n = number(100.0, 10000.0, 1000.0).decimals(0);
            ui.field(
                r.take_top(ROW),
                "Display peak (nits)",
                "peak",
                &mut color.output.peak_nits,
                &n,
            );
        }
        ui.check(
            r.take_top(ROW),
            "Compress out-of-gamut colors",
            &mut color.output.gamut_compress,
        );
        if Self::holds_more(color.output.space) {
            Self::limit_menu(ui, r.take_top(44.0), &mut color.output.gamut_limit);
        }
        ui.note(
            r.take_top(18.0),
            "Output LUT (replaces the transform)",
            Align::Left,
        );
        let names: Vec<String> = std::iter::once("None".to_owned())
            .chain(s.luts().names().map(|n| n.to_string()))
            .collect();
        let shown = color.output_lut.clone().unwrap_or("None".into());
        let current = names.iter().position(|n| *n == shown);
        if let Some(i) = ui.dropdown(
            r.take_top(24.0),
            "output lut",
            &shown,
            || names.clone(),
            current,
        ) {
            color.output_lut = (i > 0).then(|| names[i].clone());
        }
        r.take_top(8.0);
        #[cfg(feature = "ocio")]
        self.ocio_views(ui, &mut r, color.output.space);
        if self.hdr.offered {
            ui.check(r.take_top(ROW), "HDR viewer", &mut self.hdr.on);
            let n = number(80.0, 480.0, 203.0).decimals(0);
            let white = &mut self.hdr.white_nits;
            ui.field(r.take_top(ROW), "SDR white (nits)", "sdr white", white, &n);
        }
        if self.stand_in(&color.output).is_some() {
            ui.note(
                r.take_top(18.0),
                "The viewer shows this output rendered",
                Align::Left,
            );
            ui.note(
                r.take_top(18.0),
                "for sRGB. Scopes measure the output.",
                Align::Left,
            );
        }
        ui.end_list("color", all, r);
        if color != p.color {
            let merge = Self::merge_key(ui);
            let done = s.edit(merge.as_deref(), |p| {
                p.color = color;
                Ok(())
            });
            if let Err(e) = done {
                self.say(e);
            }
        }
    }

    /// Views of the config in the `OCIO` environment variable, if it is set.
    #[cfg(feature = "ocio")]
    fn ocio_views(&mut self, ui: &mut Ui, r: &mut Rect, encoding: ColorSpace) {
        let views = self.ocio.get_or_insert_with(|| {
            let configured = std::env::var_os("OCIO").is_some();
            let all = if configured {
                crispen::ocio_views(None).unwrap_or_default()
            } else {
                Vec::new()
            };
            all.into_iter()
                .flat_map(|(d, v)| v.into_iter().map(move |v| (d.clone(), v)))
                .collect()
        });
        if views.is_empty() {
            return;
        }
        ui.note(r.take_top(18.0), "OpenColorIO view", Align::Left);
        let options = || views.iter().map(|(d, v)| format!("{d}: {v}")).collect();
        if let Some(i) = ui.dropdown(r.take_top(24.0), "ocio", "Choose…", options, None) {
            let (display, view) = views[i].clone();
            self.act(move |_, s| s.use_ocio_view(None, &display, &view, encoding).map(drop));
        }
        r.take_top(8.0);
    }

    fn export(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let whole = r.inset(10.0);
        let mut r = ui.list("export", whole);
        let all = formats();
        let name = self
            .clip
            .and_then(|c| s.project().clip(c).ok())
            .map_or(String::new(), |c| c.file_stem());
        ui.note(r.take_top(18.0), "Current frame", Align::Left);
        if ui.button_if(r.take_top(26.0), "Export frame…", self.clip.is_some()) {
            self.ask(Ask::ExportFrame, format!("{name}.tif"));
        }
        r.take_top(12.0);
        ui.note(r.take_top(18.0), "Clips", Align::Left);
        let several = s.project().clips.len() > 1;
        let what = match several {
            true => self.export_what,
            false => ExportWhat::Clip,
        };
        if several {
            let names = ExportWhat::ALL.map(|w| w.0.to_owned());
            let row = r.take_top(24.0);
            let now = Some(what as usize);
            if let Some(i) = ui.dropdown(
                row,
                "export what",
                &names[what as usize],
                || names.to_vec(),
                now,
            ) {
                self.export_what = ExportWhat::ALL[i].1;
            }
            r.take_top(6.0);
        }
        let options = || all.iter().map(|f| f.0.to_owned()).collect();
        if let Some(i) = ui.dropdown(
            r.take_top(24.0),
            "format",
            all[self.export_format].0,
            options,
            Some(self.export_format),
        ) {
            self.export_format = i;
        }
        r.take_top(6.0);
        let sizes = [
            "Source size",
            "Fit 3840 × 2160",
            "Fit 1920 × 1080",
            "Fit 1280 × 720",
        ];
        if let Some(i) = ui.dropdown(
            r.take_top(24.0),
            "size",
            sizes[self.export_size],
            || sizes.map(str::to_owned).to_vec(),
            Some(self.export_size),
        ) {
            self.export_size = i;
        }
        r.take_top(6.0);
        if s.project().clips.iter().any(|c| c.stereo.is_some())
            && let Some(i) = ui.dropdown(
                r.take_top(24.0),
                "export eyes",
                EYES[self.export_eyes].0,
                || EYES.map(|e| e.0.to_owned()).to_vec(),
                Some(self.export_eyes),
            )
        {
            self.export_eyes = i;
        }
        match what {
            ExportWhat::Clip => {
                if let Some(c) = self.clip.and_then(|c| s.project().clip(c).ok()) {
                    let (id, mut place) = (c.id, c.placement);
                    speed(ui, &mut r, &mut place);
                    self.place(ui, s, id, place);
                }
                ui.check(r.take_top(ROW), "All frames", &mut self.export_all)
            }
            ExportWhat::Each => false,
            ExportWhat::Joined => {
                self.placement(ui, s, &mut r);
                false
            }
        };
        if what == ExportWhat::Clip && !self.export_all {
            let n = number(0.0, 1e6, 0.0).decimals(0).speed(0.3);
            let row = r.take_top(ROW);
            ui.field(
                row.column(0, 2, 10.0),
                "From",
                "range from",
                &mut self.export_range[0],
                &n,
            );
            ui.field(
                row.column(1, 2, 10.0),
                "To",
                "range to",
                &mut self.export_range[1],
                &n,
            );
        }
        self.burn_settings(ui, &mut r);
        if carries_light(s, all[self.export_format].1) {
            let row = r.take_top(ROW);
            ui.check(row, "Measure HDR10 light", &mut self.export_light);
        }
        r.take_top(4.0);
        let button = match what {
            ExportWhat::Clip => "Export clip…",
            _ => "Export clips…",
        };
        if ui.button_if(r.take_top(26.0), button, self.clip.is_some()) {
            match what {
                ExportWhat::Each => self.ask(Ask::ExportEach, String::new()),
                _ => self.ask(Ask::ExportClip, all[self.export_format].1.file_name(&name)),
            }
        }
        r.take_top(14.0);
        // What is under way in its order, then what failed, then the rest, the
        // latest first.
        let jobs = s.exports().iter().map(|j| (j, j.status()));
        let (open, mut over): (Vec<_>, Vec<_>) = jobs.partition(|(_, st)| st.state.is_open());
        over.reverse();
        over.sort_by_key(|(_, st)| !matches!(st.state, JobState::Failed { .. }));
        if open.len() > 1 {
            let mut line = r.take_top(20.0);
            if ui.button(line.take_right(56.0), "Stop all") {
                open.iter().for_each(|(j, _)| j.cancel());
            }
            ui.note(line, &format!("{} exports to go", open.len()), Align::Left);
            r.take_top(6.0);
        }
        for (job, st) in open.into_iter().chain(over) {
            let line = r.take_top(20.0);
            let name = st
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            ui.d.text(line, &name, SMALL, TEXT, Align::Left);
            let mut line = r.take_top(20.0);
            let text = match &st.state {
                JobState::Running => {
                    if ui.button(line.take_right(56.0), "Stop") {
                        job.cancel();
                    }
                    line.take_right(8.0);
                    let bar = rect(line.x, line.y + 8.0, line.w, 4.0);
                    ui.d.fill(bar, 2.0, FIELD);
                    ui.d.fill(
                        rect(
                            bar.x,
                            bar.y,
                            bar.w * st.done as f32 / st.total.max(1) as f32,
                            4.0,
                        ),
                        2.0,
                        ACCENT,
                    );
                    String::new()
                }
                JobState::Waiting => {
                    if ui.button(line.take_right(56.0), "Stop") {
                        job.cancel();
                    }
                    "Waiting".into()
                }
                JobState::Done => match st.light {
                    Some(l) => format!("Done, MaxCLL {}, MaxFALL {}", l.max_cll, l.max_fall),
                    None => format!("Done, {} frames", st.total),
                },
                JobState::Cancelled => "Stopped".into(),
                JobState::Failed { message } => message.clone(),
            };
            ui.note(line, &text, Align::Left);
            r.take_top(6.0);
        }
        ui.end_list("export", whole, r);
    }

    fn burn_settings(&mut self, ui: &mut Ui, r: &mut Rect) {
        let row = r.take_top(ROW);
        let b = &mut self.burn;
        ui.check(row.column(0, 2, 6.0), "Timecode", &mut b.timecode);
        ui.check(row.column(1, 2, 6.0), "Clip name", &mut b.name);
        let mut row = r.take_top(ROW);
        ui.label(row.take_left(74.0), "Watermark");
        if let Some(t) = ui.text_field(row.inset(1.0), "watermark", &b.text, Align::Left) {
            b.text = t;
        }
        if b.request() != BurnIn::default() {
            let n = number(1.0, 20.0, 3.5).decimals(1).speed(0.02);
            ui.field(
                r.take_top(ROW),
                "Text size in %",
                "burn size",
                &mut b.size,
                &n,
            );
        }
    }

    /// Where the text of an export will be, while its settings are open.
    pub(crate) fn show_burn_in(&self, ui: &mut Ui, p: &Project, image: Rect, info: &MediaInfo) {
        let Some(c) = self.clip.and_then(|c| p.clip(c).ok()) else {
            return;
        };
        if self.left_tab != EXPORT_TAB || self.lightbox {
            return;
        }
        let facts = Facts {
            clip: &c.name,
            frame: self.frame,
            start: info.timecode.as_deref(),
            fps: info.fps,
            film: match self.reel.film() {
                Some(f) => (self.reel.at, f.fps()),
                None => (self.frame, info.fps),
            },
        };
        for t in self.burn.request().texts {
            let text = t.fill(&facts);
            let size = t.size * image.h;
            let pad = if t.backing > 0.0 { size * 0.25 } else { 0.0 };
            let whole = [ui.d.text_width(&text, size) + pad * 2.0, size + pad];
            let [x, y] = t.place.corner(whole, [image.w, image.h]);
            let at = rect(image.x + x, image.y + y, whole[0], whole[1]);
            ui.d.fill(at, 0.0, [0.0, 0.0, 0.0, t.backing]);
            let color = alpha([1.0; 4], t.opacity);
            ui.d.text(at, &text, size, color, Align::Center);
        }
    }

    /// How the selected clip sits among the others.
    fn placement(&mut self, ui: &mut Ui, s: &mut Session, r: &mut Rect) {
        let p = s.snapshot();
        let first = p.clips.first().map(|c| c.id);
        let rate = p
            .frame_rate
            .or_else(|| Some(s.media_info(first?).ok()?.fps));
        let before = rate.unwrap_or(24.0) as f32;
        let mut now = before;
        let n = number(1.0, 240.0, 24.0).decimals(3).speed(0.1);
        ui.field(
            r.take_top(ROW),
            "Frames a second",
            "edit rate",
            &mut now,
            &n,
        );
        if now != before {
            let merge = Self::merge_key(ui);
            let done = s.edit(merge.as_deref(), |p| {
                p.frame_rate = Some(now as f64);
                Ok(())
            });
            if let Err(e) = done {
                self.say(e);
            }
        }
        let Some(clip) = self.clip.and_then(|c| p.clip(c).ok()) else {
            return;
        };
        r.take_top(4.0);
        ui.note(r.take_top(18.0), "Selected clip", Align::Left);
        let mut place = clip.placement;
        speed(ui, r, &mut place);
        for (name, frames) in [
            ("Black before", &mut place.gap),
            ("Dissolve in", &mut place.dissolve),
            ("Fade to black", &mut place.fade_out),
        ] {
            let mut v = *frames as f32;
            let n = number(0.0, 100_000.0, 0.0).decimals(0).speed(0.2);
            let id = format!("edit {name}");
            ui.field(r.take_top(ROW), name, &id, &mut v, &n);
            *frames = v.round() as u32;
        }
        let id = clip.id;
        self.place(ui, s, id, place);
    }

    fn place(&mut self, ui: &Ui, s: &mut Session, id: ClipId, place: Placement) {
        if s.project().clip(id).is_ok_and(|c| c.placement == place) {
            return;
        }
        let merge = Self::merge_key(ui);
        let done = s.edit(merge.as_deref(), |p| {
            p.clip_mut(id)?.placement = place;
            Ok(())
        });
        if let Err(e) = done {
            self.say(e);
        }
    }

    fn strip(&mut self, ui: &mut Ui, p: &Project, r: Rect) {
        ui.d.fill(r, 0.0, BASE);
        let r = r.inset(6.0);
        let (w, step) = (r.h - 16.0, 8.0);
        let w = w * 16.0 / 9.0;
        // The wheel scrolls sideways here.
        let clips: Vec<_> = self.filtered(p);
        let content = clips.len() as f32 * (w + step);
        let as_wide = rect(r.x, r.y, r.w, r.w);
        ui.d.push_clip(r);
        // Follows the selection, but can be scrolled away from it.
        if self.in_strip != self.clip {
            self.in_strip = self.clip;
            if let Some(i) = clips.iter().position(|(_, c)| Some(c.id) == self.clip) {
                let start = i as f32 * (w + step);
                ui.scroll_to("strip", as_wide, [start, start + w]);
            }
        }
        let offset = ui.scroll("strip", as_wide, content);
        let none = clips.is_empty();
        for (at, (i, c)) in clips.into_iter().enumerate() {
            let t = rect(r.x + at as f32 * (w + step) - offset, r.y, w, r.h - 16.0);
            if t.right() < r.x || t.x > r.right() {
                continue;
            }
            self.clip_cell(ui, i, c, t);
        }
        ui.d.pop_clip();
        if p.clips.is_empty() {
            ui.note(r, "Clips appear here.", Align::Center);
        } else if none {
            let text = format!("No clips to show for “{}”.", self.filter.name());
            ui.note(r, &text, Align::Center);
        }
    }

    /// The clips that the filter lets through, with their places in the project.
    fn filtered<'a>(&self, p: &'a Project) -> Vec<(usize, &'a Arc<Clip>)> {
        let all = p.clips.iter().enumerate();
        all.filter(|(_, c)| self.filter.shows(c)).collect()
    }

    /// Change the clip itself, or the selected one.
    pub(crate) fn change_clip(
        &mut self,
        clip: Option<ClipId>,
        f: impl FnOnce(&mut Clip) + 'static,
    ) {
        if let Some(clip) = clip.or(self.clip) {
            self.act(move |_, s| {
                s.edit(None, |p| {
                    f(p.clip_mut(clip)?);
                    Ok(())
                })
            });
        }
    }

    /// Mark this frame, or show the notes if it is marked already.
    pub(crate) fn mark(&mut self) {
        let (frame, color) = (self.frame, self.color);
        self.act(move |a, s| {
            let Some(clip) = a.clip else { return Ok(()) };
            a.info = MARKERS;
            if s.project().clip(clip)?.marker(frame).is_some() {
                return Ok(());
            }
            s.edit(None, |p| {
                p.clip_mut(clip)?.mark(Marker {
                    frame,
                    color,
                    note: String::new(),
                });
                Ok(())
            })
        });
    }

    /// Go to the marker after or before this frame.
    fn next_mark(&mut self, s: &Session, [first, last]: [u32; 2], forward: bool) {
        let Some(c) = self.clip.and_then(|c| s.project().clip(c).ok()) else {
            return;
        };
        let frames = c.markers.iter().map(|m| m.frame);
        let mut frames = frames.filter(|f| (first..=last).contains(f));
        let to = if forward {
            frames.find(|f| *f > self.frame)
        } else {
            frames.rfind(|f| *f < self.frame)
        };
        if let Some(f) = to {
            self.go(f);
        }
    }

    /// A clip's picture and name, with what clicking them does.
    fn clip_cell(&mut self, ui: &mut Ui, i: usize, c: &Arc<Clip>, t: Rect) {
        let start = c.range.map_or(0, |r| r[0]);
        let mut h = DefaultHasher::new();
        (Arc::as_ptr(c) as usize, self.look.1).hash(&mut h);
        if let Some(slot) = self.thumbs.get(Subject::Clip(c.id), h.finish(), start) {
            ui.d.thumb(t, 3.0, slot, 1.0);
        }
        let res = ui.interact(id(("clip", c.id)), t);
        let on = self.clip == Some(c.id);
        ui.d.stroke(
            t,
            3.0,
            if on { 2.0 } else { 1.0 },
            if on {
                ACCENT
            } else if res.hover {
                DIM
            } else {
                LINE
            },
        );
        let label = format!("{:02}  {}", i + 1, c.name);
        ui.d.text(
            rect(t.x, t.bottom(), t.w, 16.0),
            &label,
            SMALL,
            if on { BRIGHT } else { DIM },
            Align::Left,
        );
        if c.group.is_some() {
            ui.d.disc([t.right() - 8.0, t.y + 8.0], 3.0, WARN);
        }
        for (i, color) in c.flags.iter().enumerate() {
            let (x, y) = (t.x + 5.0 + i as f32 * 10.0, t.y + 4.0);
            ui.d.fill(rect(x - 1.0, y - 1.0, 9.0, 12.0), 2.0, [0.0, 0.0, 0.0, 0.5]);
            ui.d.fill(rect(x, y, 7.0, 10.0), 1.5, mark(*color));
        }
        if res.clicked {
            self.select_clip(c.id);
        }
        let menu = id(("clip menu", c.id));
        if res.right {
            ui.open_menu(
                menu,
                &[
                    "Copy this grade to current clip",
                    "Match current clip to this",
                    "Append this grade to current clip",
                    "Remove from project",
                    "Split at current frame",
                    "Split at every cut",
                    "Flags…",
                ],
            );
        }
        let flags = id(("clip flags", c.id));
        if ui.chosen(menu) == Some(6) {
            let names = MarkColor::ALL.map(|m| match c.flags.contains(&m) {
                true => format!("Remove {}", m.name().to_lowercase()),
                false => m.name().to_owned(),
            });
            let mut names: Vec<&str> = names.iter().map(String::as_str).collect();
            names.push("Remove all");
            ui.open_menu(flags, &names);
        }
        if let Some(i) = ui.chosen(flags) {
            let color = MarkColor::ALL.get(i).copied();
            self.color = color.unwrap_or(self.color);
            self.change_clip(Some(c.id), move |c| match color {
                Some(color) => c.toggle_flag(color),
                None => c.flags.clear(),
            });
        }
        let (from, middle) = (c.id, res.hover && ui.i.pressed[2]);
        match ui.chosen(menu) {
            _ if middle => self.copy_grade(from),
            Some(0) => self.copy_grade(from),
            Some(1) => self.act(move |a, s| match a.target() {
                Some(t) => s.match_shot(t, a.single(s)?, a.frame, from, 0),
                None => Ok(()),
            }),
            Some(2) => self.act(move |a, s| {
                let grade = s.project().clip(from)?.grade().clone();
                s.append_grade(Target::clip(a.clip.unwrap_or_default()), &grade)
            }),
            Some(3) => self.act(move |_, s| s.remove_clip(from)),
            Some(4) => self.act(move |a, s| {
                if a.clip != Some(from) {
                    a.say("Open the clip at the frame first");
                    return Ok(());
                }
                s.split_clip(from, &[a.frame]).map(drop)
            }),
            Some(5) => {
                self.playing = None;
                self.cutting = Some(from);
            }
            _ => {}
        }
    }

    /// Search some more of a clip for cuts, and split it once all are known.
    fn cut(&mut self, s: &mut Session) {
        let Some(clip) = self.cutting else { return };
        // Short enough that the window keeps up.
        let step = std::time::Duration::from_millis(30);
        let found = s.find_cuts(clip, CUT_THRESHOLD, step);
        let text = match found {
            Ok(c) if !c.is_complete() => {
                format!(
                    "Looking for cuts, {} of {} frames. Esc stops.",
                    c.frames, c.of
                )
            }
            Ok(c) => {
                self.cutting = None;
                match c.cuts.len() {
                    0 => "There are no cuts in this clip".into(),
                    n => match s.split_clip(clip, &c.cuts) {
                        Ok(_) => format!("Split into {} shots", n + 1),
                        Err(e) => e.to_string(),
                    },
                }
            }
            Err(e) => {
                self.cutting = None;
                e.to_string()
            }
        };
        self.say(text);
    }

    /// All clips at once, to compare shots while grading one of them.
    fn lightbox(&mut self, ui: &mut Ui, p: &Project, r: Rect) {
        ui.d.fill(r, 0.0, BASE);
        let mut r = r.inset(8.0);
        let mut head = r.take_top(26.0);
        let shown = self.filtered(p);
        let count = format!("{} of {} clips", shown.len(), p.clips.len());
        ui.note(head.take_left(300.0), &count, Align::Left);
        let across = number(2.0, 10.0, 5.0).decimals(0);
        let mut n = self.lightbox_columns as f32;
        ui.slider(
            head.take_right(260.0),
            "Columns",
            "lightbox columns",
            &mut n,
            &across,
        );
        self.lightbox_columns = n.round() as usize;
        r.take_top(8.0);
        if shown.is_empty() {
            ui.note(r, "No clips to show.", Align::Center);
            return;
        }
        let (columns, step) = (self.lightbox_columns, 10.0);
        let w = (r.w - step * (columns - 1) as f32) / columns as f32;
        let h = w * 9.0 / 16.0;
        let line = h + 16.0 + step;
        let offset = ui.scroll("lightbox", r, shown.len().div_ceil(columns) as f32 * line);
        ui.d.push_clip(r);
        for (at, (i, c)) in shown.into_iter().enumerate() {
            let x = r.x + (at % columns) as f32 * (w + step);
            let t = rect(x, r.y + (at / columns) as f32 * line - offset, w, h);
            if t.bottom() + 16.0 > r.y && t.y < r.bottom() {
                self.clip_cell(ui, i, c, t);
            }
        }
        ui.d.pop_clip();
    }

    fn copy_grade(&mut self, from: ClipId) {
        self.act(move |a, s| {
            let grade = s.project().clip(from)?.grade().clone();
            s.set_grade(Target::clip(a.clip.unwrap_or_default()), grade)
        });
    }

    fn keys(&mut self, ui: &mut Ui, s: &mut Session, used: [u32; 2]) {
        if ui.typing() {
            return;
        }
        for (k, m) in ui.i.keys.clone() {
            self.press(s, k, m, used);
        }
    }

    fn press(&mut self, s: &mut Session, k: Key, m: Mods, used: [u32; 2]) {
        match (k, m.ctrl, m.shift, m.alt) {
            (Key::Char('z'), true, false, _) => drop(s.undo()),
            (Key::Char('z'), true, true, _) | (Key::Char('y'), true, ..) => drop(s.redo()),
            (Key::Char('s'), true, false, _) => self.act(|a, s| a.save(s)),
            (Key::Char('s'), true, true, _) => {
                self.ask(Ask::SaveProject, "untitled.crispen".into())
            }
            (Key::Char('o'), true, ..) => self.ask(Ask::OpenProject, String::new()),
            (Key::Char('i'), true, ..) => self.ask(Ask::Import, String::new()),
            (Key::Char('c'), true, ..) => self.copy_node(),
            (Key::Char('v'), true, ..) => self.paste_node(),
            (Key::Char('n'), true, ..) => self.leave(s, Leaving::New),
            (Key::Char('q'), true, ..) => self.leave(s, Leaving::Quit),
            (Key::Char('d'), true, ..) => self.toggle_node(),
            (Key::Char('g'), true, ..) => self.make_compound(),
            (Key::Char('d'), false, true, _) => self.viewer.bypass ^= true,
            (Key::Char('h'), false, true, _) => self.viewer.toggle_highlight(),
            (Key::Char('f'), false, true, _) => self.viewer.fit(),
            (Key::Char('s'), _, _, true) => self.add_node(NodePlacement::After),
            (Key::Char('p'), _, _, true) => self.add_node(NodePlacement::Parallel),
            (Key::Char('l'), _, _, true) => self.add_node(NodePlacement::Layer),
            (Key::Char('o'), _, _, true) => self.add_node(NodePlacement::Outside),
            (Key::Char('i'), false, false, false) => self.trim(Some(End::In)),
            (Key::Char('o'), false, false, false) => self.trim(Some(End::Out)),
            (Key::Char('x'), _, _, true) => self.trim(None),
            (Key::Space, ..) => self.toggle_play(used),
            (Key::Left, ..) => {
                let to = self.here().saturating_sub(if m.shift { 10 } else { 1 });
                self.go_to(to.max(self.played(used)[0]))
            }
            (Key::Right, ..) => {
                let to = self.here() + if m.shift { 10 } else { 1 };
                self.go_to(to.min(self.played(used)[1]))
            }
            (Key::Home, ..) => self.go_to(self.played(used)[0]),
            (Key::End, ..) => self.go_to(self.played(used)[1]),
            (Key::Up | Key::Down, _, true, _) => self.next_mark(s, used, k == Key::Down),
            (Key::Char('m'), false, false, false) => self.mark(),
            (Key::Char('g'), false, false, false) => {
                let color = self.color;
                self.change_clip(None, move |c| c.toggle_flag(color));
            }
            (Key::Up | Key::Down, ..) => {
                // Among those that are shown, also from one that is not.
                let clips = &s.project().clips;
                let at = clips.iter().position(|c| Some(c.id) == self.clip);
                let at = at.unwrap_or(0);
                let mut shown = clips.iter().enumerate();
                let fits = |(i, c): &(usize, &Arc<Clip>)| match k {
                    Key::Up => *i < at && self.filter.shows(c),
                    _ => *i > at && self.filter.shows(c),
                };
                let to = match k {
                    Key::Up => shown.rfind(fits),
                    _ => shown.find(fits),
                };
                if let Some((_, c)) = to {
                    self.select_clip(c.id);
                }
            }
            (Key::Escape, ..) => {
                self.viewer.picker = Picker::None;
                self.leaving = None;
                self.lightbox = false;
                self.tracking = None;
                self.steadying = None;
                self.metering = None;
                self.searching = None;
                self.cutting = None;
                self.surface.stop_learning();
            }
            _ => {}
        }
    }

    pub(crate) fn go(&mut self, frame: u32) {
        self.frame = frame;
        self.playing = None;
    }

    pub(crate) fn toggle_play(&mut self, used: [u32; 2]) {
        let [first, last] = self.played(used);
        self.playing = match self.playing {
            None if last > first => {
                let at = if self.here() >= last {
                    first
                } else {
                    self.here()
                };
                Some((self.now, at))
            }
            _ => None,
        };
    }

    /// Start or end the clip at the present frame, or use the whole file.
    pub(crate) fn trim(&mut self, end: Option<End>) {
        self.act(move |a, s| {
            let Some(clip) = a.clip else { return Ok(()) };
            let frames = s.media_info(clip)?.frames;
            let [first, last] = span(s, clip);
            let range = match end {
                Some(End::In) => [a.frame, last],
                Some(End::Out) => [first, a.frame],
                None => [0, frames - 1],
            };
            let range = Some(range).filter(|r| *r != [0, frames - 1]);
            s.edit(None, |p| {
                p.clip_mut(clip)?.range = range;
                Ok(())
            })
        });
    }

    pub(crate) fn add_node(&mut self, at: NodePlacement) {
        self.act(move |a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            if let Some(c) = a.compound(&s.project().grade(t)?.graph) {
                a.node = s.add_node_beside_compound(t, c, at)?;
                return Ok(());
            }
            let beside = Some(a.node).filter(|n| {
                *n != INPUT && s.project().grade(t).is_ok_and(|g| g.graph.node(*n).is_ok())
            });
            a.node = s.add_node(t, beside, at)?;
            Ok(())
        });
    }

    pub(crate) fn toggle_node(&mut self) {
        self.act(|a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            let node = a.node;
            let compound = a.compound(&s.project().grade(t)?.graph);
            s.edit_graph(t, |g| {
                if let Some(c) = compound {
                    let c = g.compound_mut(c)?;
                    c.enabled = !c.enabled;
                    return Ok(());
                }
                let n = g.node_mut(node)?;
                n.enabled = !n.enabled;
                Ok(())
            })
        });
    }

    /// Do what was asked for with the knobs and buttons of control surfaces.
    fn use_surface(&mut self, s: &mut Session, shift: bool, used: [u32; 2]) {
        let events = match self.surface.take() {
            Ok(e) => e,
            Err(e) => return self.say(e),
        };
        // Everything turned since the last frame is one change.
        let mut change: Option<(Corrector, Corrector)> = None;
        for e in events {
            let fine = shift || self.surface.fine;
            match e {
                Event::Assigned(a) => {
                    self.say(format!("{}: {}", a.control.name(), a.job.name()));
                }
                Event::Turned(Job::Scrub, by) => {
                    self.store(s, change.take());
                    let [first, last] = used.map(|f| f as f32);
                    let range = Range {
                        min: first,
                        max: last,
                        speed: 0.5,
                    };
                    let at = self
                        .surface
                        .turn("frame", self.frame as f32, by, &range, fine);
                    self.go(at.round().clamp(first, last) as u32);
                }
                Event::Pressed(Job::Press(c)) => {
                    self.store(s, change.take());
                    self.run(s, c, used);
                }
                Event::Turned(job, by) => self.change(s, &mut change, &job, Some((by, fine))),
                Event::Pressed(job) => self.change(s, &mut change, &job, None),
            }
        }
        self.store(s, change);
    }

    fn store(&mut self, s: &mut Session, change: Option<(Corrector, Corrector)>) {
        if let Some((shown, next)) = change
            && shown != next
        {
            let merge = self.surface.step_name();
            self.commit(s, &shown, next, Some(merge));
        }
    }

    /// Turn or reset a parameter or wheel of the selected node.
    fn change(
        &mut self,
        s: &Session,
        change: &mut Option<(Corrector, Corrector)>,
        job: &Job,
        by: Option<(Move, bool)>,
    ) {
        if change.is_none() {
            *change = self.shown(&s.snapshot()).map(|c| (c.clone(), c));
        }
        let Some((_, c)) = change else { return };
        self.surface.step(job, self.now);
        let path = match job {
            Job::Turn { path, .. } | Job::Reset { path, .. } => {
                if path.contains(SELECTED) && c.windows.is_empty() {
                    return self.say("This node has no window");
                }
                path.replace(SELECTED, &self.window.to_string())
            }
            Job::Wheel { path, .. } | Job::Center { path } => path.clone(),
            Job::Scrub | Job::Press(_) => return,
        };
        let done = match (job, by) {
            (Job::Turn { range, .. }, Some((by, fine))) => get_param(c, &path).and_then(|v| {
                let v = self.surface.turn(&path, v, by, range, fine);
                set_param(c, &path, v)?;
                let now = get_param(c, &path)?;
                self.surface.turned(&path, now, v);
                Ok(())
            }),
            (Job::Reset { value, .. }, _) => set_param(c, &path, *value),
            (Job::Wheel { axis, reach, .. }, Some((by, fine))) => {
                Balance::of(c, &path).and_then(|mut b| {
                    let range = Range {
                        min: -reach,
                        max: *reach,
                        speed: reach / 120.0,
                    };
                    b.at[*axis] = by.apply(b.at[*axis], &range, fine);
                    b.put(c, &path, *reach)
                })
            }
            (Job::Center { .. }, _) => Balance::of(c, &path).and_then(|mut b| {
                b.at = [0.0; 2];
                b.put(c, &path, 1.0)
            }),
            _ => Ok(()),
        };
        if let Err(e) = done {
            self.say(e);
        }
    }

    fn run(&mut self, s: &mut Session, c: Command, used: [u32; 2]) {
        let [ctrl, shift, alt] = [0, 1, 2].map(|i| Mods {
            ctrl: i == 0,
            shift: i == 1,
            alt: i == 2,
        });
        let none = Mods::default();
        let (key, mods) = match c {
            // Held rather than pressed; the surface takes care of it.
            Command::Fine => return,
            Command::PreviousNode => return self.next_node(s, false),
            Command::NextNode => return self.next_node(s, true),
            Command::ResetNode => {
                let node = self.node;
                return self.act(move |a, s| match a.target() {
                    Some(t) => s.edit_node(t, node, None, |c| *c = Corrector::default()),
                    None => Ok(()),
                });
            }
            Command::AutoColor => {
                let (node, frame) = (self.node, self.frame);
                return self
                    .act(move |a, s| a.target().map_or(Ok(()), |t| s.auto_color(t, node, frame)));
            }
            Command::GrabStill => return self.grab_still(),
            Command::Undo => (Key::Char('z'), ctrl),
            Command::Redo => (Key::Char('y'), ctrl),
            Command::Save => (Key::Char('s'), ctrl),
            Command::CopyNode => (Key::Char('c'), ctrl),
            Command::PasteNode => (Key::Char('v'), ctrl),
            Command::NodeOnOff => (Key::Char('d'), ctrl),
            Command::Play => (Key::Space, none),
            Command::PreviousFrame => (Key::Left, none),
            Command::NextFrame => (Key::Right, none),
            Command::FirstFrame => (Key::Home, none),
            Command::LastFrame => (Key::End, none),
            Command::PreviousClip => (Key::Up, none),
            Command::NextClip => (Key::Down, none),
            Command::AddNode => (Key::Char('s'), alt),
            Command::AddParallel => (Key::Char('p'), alt),
            Command::AddLayer => (Key::Char('l'), alt),
            Command::AddOutside => (Key::Char('o'), alt),
            Command::Flag => (Key::Char('g'), none),
            Command::Mark => (Key::Char('m'), none),
            Command::PreviousMark => (Key::Up, shift),
            Command::NextMark => (Key::Down, shift),
            Command::Bypass => (Key::Char('d'), shift),
            Command::Highlight => (Key::Char('h'), shift),
            Command::Fit => (Key::Char('f'), shift),
        };
        self.press(s, key, mods, used);
    }

    /// Select the node after or before this one, from left to right.
    fn next_node(&mut self, s: &Session, forward: bool) {
        let p = s.snapshot();
        let Some(g) = self.target().and_then(|t| p.grade(t).ok()) else {
            return;
        };
        let mut nodes: Vec<_> = g.graph.nodes.iter().filter(|n| n.id != INPUT).collect();
        nodes.sort_by(|a, b| {
            let [a, b] = [a, b].map(|n| n.position);
            a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]))
        });
        let at = nodes.iter().position(|n| n.id == self.node).unwrap_or(0);
        let to = if forward {
            (at + 1).min(nodes.len().saturating_sub(1))
        } else {
            at.saturating_sub(1)
        };
        if let Some(n) = nodes.get(to) {
            self.node = n.id;
            self.viewer.picker = Picker::None;
        }
    }

    fn grab_still(&mut self) {
        self.act(|a, s| {
            if let Some(clip) = a.clip {
                a.still = Some(s.grab_still(clip, a.frame, None)?);
            }
            Ok(())
        });
    }

    /// What the connected surfaces do, and giving them more to do.
    pub(crate) fn surface_panel(&mut self, ui: &mut Ui, r: Rect) {
        let mut r = r;
        let devices = self.surface.devices();
        let line = r.take_top(20.0);
        if devices.is_empty() {
            ui.note(line, "No MIDI control surface is connected.", Align::Left);
        } else {
            let names: Vec<String> = (devices.into_iter())
                .map(|(name, access)| match access {
                    Access::Open => name,
                    Access::Waiting => format!("{name} (in use by another program)"),
                    Access::Refused(why) => format!("{name} ({why})"),
                })
                .collect();
            ui.note(
                line,
                &format!("Connected: {}", names.join(", ")),
                Align::Left,
            );
        }
        r.take_top(4.0);
        let mut row = r.take_top(26.0);
        if let Some(job) = self.surface.learning() {
            let what = if job.needs_button() {
                format!("Press the button for: {}", job.name())
            } else {
                format!("Turn the knob slowly to the right for: {}", job.name())
            };
            if ui.button(row.take_right(70.0), "Cancel") {
                self.surface.stop_learning();
            }
            row.take_right(8.0);
            ui.d.fill(row, 4.0, ACCENT_DARK);
            let words = rect(row.x + 8.0, row.y, row.w - 16.0, row.h);
            ui.d.text(words, &what, NORMAL, BRIGHT, Align::Left);
        } else {
            let options = || {
                let all = Command::ALL.iter();
                all.map(|c| c.name().to_owned()).collect()
            };
            let button = row.column(0, 2, 8.0);
            if let Some(i) = ui.dropdown(button, "surface button", "Assign a button", options, None)
            {
                self.surface.learn(Job::Press(Command::ALL[i]));
            }
            if ui.button(row.column(1, 2, 8.0), "Assign a knob to the frames") {
                self.surface.learn(Job::Scrub);
            }
        }
        r.take_top(6.0);
        let list = self.surface.assignments();
        if list.is_empty() {
            let text = "Right-click a number or a color wheel to give it a knob.";
            return ui.note(r.take_top(20.0), text, Align::Left);
        }
        let mut gone = None;
        let offset = ui.scroll("surface", r, list.len() as f32 * 24.0);
        ui.d.push_clip(r);
        for (i, a) in list.iter().enumerate() {
            let mut row = rect(r.x, r.y + i as f32 * 24.0 - offset, r.w, 24.0);
            if row.bottom() < r.y || row.y > r.bottom() {
                continue;
            }
            row.take_right(8.0);
            if ui.button(row.take_right(54.0).inset(2.0), "Forget") {
                gone = Some(i);
            }
            let control = row.take_left(row.w * 0.5);
            ui.d.text(control, &a.control.name(), SMALL, DIM, Align::Left);
            ui.d.text(row, &a.job.name(), SMALL, TEXT, Align::Left);
        }
        ui.d.pop_clip();
        if let Some(i) = gone
            && let Err(e) = self.surface.forget(i)
        {
            self.say(e);
        }
    }

    /// Commands for a right-clicked color wheel.
    fn wheel_menu(&mut self, ui: &mut Ui) {
        let menu = id("color wheel");
        let Some(Asked {
            path,
            what: What::Wheel(reach),
        }) = ui.s.context.clone()
        else {
            return;
        };
        if ui.i.pressed[1] {
            ui.open_menu(
                menu,
                &[
                    "Left and right with a knob",
                    "Up and down with a knob",
                    "Reset with a button",
                ],
            );
        }
        let Some(choice) = ui.chosen(menu) else {
            return;
        };
        ui.s.context = None;
        self.info = SURFACE;
        self.surface.learn(match choice {
            axis @ (0 | 1) => Job::Wheel { path, axis, reach },
            _ => Job::Center { path },
        });
    }

    /// Commands for a right-clicked parameter.
    fn parameter_menu(&mut self, ui: &mut Ui, on_effect: bool) {
        self.wheel_menu(ui);
        let menu = id("parameter");
        let Some(Asked {
            path,
            what: What::Number(n),
        }) = ui.s.context.clone()
        else {
            return;
        };
        let ours = path.starts_with("windows.") || get_param(&Corrector::default(), &path).is_ok();
        if !ours && !on_effect {
            ui.s.context = None;
            return;
        }
        if ui.i.pressed[1] {
            let options = [
                "Add keyframe here",
                "Remove keyframe here",
                "Remove all keyframes",
                "Turn with a knob",
                "Reset with a button",
            ];
            // Plug-ins differ too much for a knob that works on any node.
            ui.open_menu(menu, &options[..if on_effect { 3 } else { 5 }]);
        }
        let Some(choice) = ui.chosen(menu) else {
            return;
        };
        if choice > 2 {
            ui.s.context = None;
            self.info = SURFACE;
            let path = match path
                .strip_prefix("windows.")
                .and_then(|p| p.split_once('.'))
            {
                Some((_, rest)) => format!("windows.{SELECTED}.{rest}"),
                None => path,
            };
            self.surface.learn(if choice == 3 {
                let range = Range::from(&n);
                Job::Turn { path, range }
            } else {
                let value = n.neutral;
                Job::Reset { path, value }
            });
            return;
        }
        ui.s.context = None;
        self.act(move |a, s| {
            let Some(t) = a.target() else { return Ok(()) };
            match choice {
                0 => {
                    a.info = 1;
                    s.set_keyframe(t, a.node, &path, a.frame, None, Interpolation::Smooth)
                }
                1 => s.remove_keyframe(t, a.node, &path, Some(a.frame)),
                _ => s.remove_keyframe(t, a.node, &path, None),
            }
        });
    }

    fn recovery_bar(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        let Some(lost) = self.lost.first() else {
            return;
        };
        let name = (lost.saved_as.as_deref().and_then(Path::file_stem))
            .map_or("Untitled".into(), |n| n.to_string_lossy());
        let ago = lost.when.elapsed().unwrap_or_default().as_secs() / 60;
        let ago = match ago {
            0 => "less than a minute ago".into(),
            1 => "a minute ago".into(),
            2..60 => format!("{ago} minutes ago"),
            60..120 => "an hour ago".into(),
            120..2880 => format!("{} hours ago", ago / 60),
            _ => format!("{} days ago", ago / 1440),
        };
        let text = format!("Crispen ended while “{name}” had unsaved changes, {ago}.");
        ui.d.fill(r, 0.0, ACCENT_DARK);
        let mut row = r.inset(5.0);
        let words = rect(row.x + 8.0, row.y, row.w - 300.0, row.h);
        ui.d.text(words, &text, NORMAL, BRIGHT, Align::Left);
        if ui.button(row.take_right(80.0), "Later") {
            self.lost.clear();
            return;
        }
        row.take_right(6.0);
        if ui.button(row.take_right(80.0), "Discard") {
            self.lost.remove(0).discard();
            return;
        }
        row.take_right(6.0);
        if ui.button(row.take_right(90.0), "Recover") {
            self.leave(s, Leaving::Recover);
        }
    }

    fn leaving_bar(&mut self, ui: &mut Ui, s: &mut Session, r: Rect) {
        if self.leaving == Some(Leaving::Quit) && !s.is_modified() && !exporting(s) {
            // The export has ended meanwhile.
            self.quit = true;
            return;
        }
        ui.d.fill(r, 0.0, ACCENT_DARK);
        let mut row = r.inset(5.0);
        let quits = self.leaving == Some(Leaving::Quit);
        ui.d.text(
            rect(row.x + 8.0, row.y, 400.0, row.h),
            match (s.is_modified(), quits && exporting(s)) {
                (true, false) => "The project has unsaved changes.",
                (true, true) => "There are unsaved changes, and quitting stops the export.",
                _ => "An export is still running. Quitting stops it.",
            },
            NORMAL,
            BRIGHT,
            Align::Left,
        );
        if ui.button(row.take_right(80.0), "Cancel") {
            self.leaving = None;
        }
        row.take_right(6.0);
        let (go, unsaved) = match s.is_modified() {
            true => ("Discard changes", true),
            false => ("Quit", false),
        };
        if ui.button(row.take_right(130.0), go)
            && let Err(e) = self.finish_leaving(s)
        {
            self.say(e);
        }
        row.take_right(6.0);
        if unsaved && ui.button(row.take_right(80.0), "Save") {
            self.act(|a, s| a.save(s));
        }
    }
}

/// Whether a file of this kind says how bright its pictures are.
fn carries_light(s: &Session, format: ExportFormat) -> bool {
    let pq = s.project().color.output.space.transfer == Transfer::Pq;
    let kinds = [VideoFormat::H265, VideoFormat::ProRes422Hq].map(ExportFormat::Video);
    pq && kinds.contains(&format)
}

fn exporting(s: &Session) -> bool {
    s.exports().iter().any(|j| j.status().state.is_open())
}

/// Replace consecutively numbered files by one sequence.
fn sequences(files: &[PathBuf]) -> Vec<PathBuf> {
    let split = |p: &PathBuf| -> Option<(PathBuf, u64)> {
        let name = p.file_stem()?.to_str()?;
        let digits = name.len() - name.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let number = name[name.len() - digits..].parse().ok()?;
        let pattern = format!(
            "{}{}.{}",
            &name[..name.len() - digits],
            "#".repeat(digits),
            p.extension()?.to_str()?
        );
        Some((p.with_file_name(pattern), number))
    };
    let mut out: Vec<PathBuf> = Vec::new();
    for f in files {
        let entry = match split(f) {
            Some((pattern, n)) => {
                let neighbour = |o: &&PathBuf| {
                    split(o).is_some_and(|(q, m)| q == pattern && n.abs_diff(m) == 1)
                };
                if files.iter().any(|o| neighbour(&o)) {
                    pattern
                } else {
                    f.clone()
                }
            }
            None => f.clone(),
        };
        if !out.contains(&entry) {
            out.push(entry);
        }
    }
    out
}

/// The application with everything needed to draw it.
pub struct Shell {
    pub app: App,
    draw: Draw,
    state: State,
    painter: Painter,
    hdr_target: bool,
}

impl Shell {
    pub fn new(ctx: &Context, format: wgpu::TextureFormat, session: Shared) -> Self {
        Self {
            app: App::new(session),
            draw: Draw::new(),
            state: State::default(),
            painter: Painter::new(ctx, format),
            hdr_target: format == HDR_FORMAT,
        }
    }

    /// Paint on surfaces of another format from now on.
    pub fn set_format(&mut self, format: wgpu::TextureFormat) {
        self.painter.set_format(format);
        self.hdr_target = format == HDR_FORMAT;
    }

    pub fn cursor(&self) -> Cursor {
        self.state.cursor
    }

    /// End background work and the API before the program exits, so that the
    /// session ends with the shell and not on a thread that is being killed.
    pub fn close(&mut self) {
        crispen_rpc::lock(&self.app.session).stop_work();
        if let Some(server) = self.app.server.take() {
            server.close();
        }
        // Otherwise the window was taken away, and nobody was asked about saving.
        if self.app.quit
            && let Some(keeper) = self.app.keeper.take()
        {
            keeper.close();
        }
    }

    /// Files dropped on the window.
    pub fn drop_files(&mut self, files: Vec<PathBuf>) {
        self.app
            .act(move |a, s| a.use_files(s, Ask::Import, &files));
    }

    /// Handle input and draw one frame.
    pub fn frame(
        &mut self,
        input: &Input,
        target: &wgpu::TextureView,
        size: [u32; 2],
        scale: f32,
    ) -> Next {
        let app = &mut self.app;
        app.now = input.time;
        let shared = app.session.clone();
        let mut guard = crispen_rpc::lock(&shared);
        let s = &mut *guard;
        let mut busy = false;
        if app.folder.is_none() {
            app.folder = beside(s);
        }
        if let Some((what, files)) = app.dialog.take() {
            match files.try_recv() {
                Ok(files) => {
                    match files.first().and_then(|f| f.parent()) {
                        Some(folder) => app.folder = Some(folder.to_path_buf()),
                        None if what == Ask::SaveProject => app.leaving = None,
                        None => {}
                    }
                    if let Err(e) = app.use_files(s, what, &files) {
                        app.say(e);
                    }
                }
                Err(TryRecvError::Empty) => app.dialog = Some((what, files)),
                Err(TryRecvError::Disconnected) => {
                    app.leaving = None;
                    app.say(NO_DIALOG);
                }
            }
        }
        app.settle(s);
        app.settle_reel(s);
        let info = app.clip.and_then(|c| s.media_info(c).ok());
        let mut used = app.clip.map_or([0, 0], |c| span(s, c));
        if let (Some((t0, f0)), Some(i)) = (app.playing, &info) {
            let [first, last] = app.played(used);
            let fps = app.reel.film().map_or(i.fps, |f| f.fps());
            let run = (f0.max(first) - first) as f64 + (input.time - t0) * fps;
            let at = first + (run as u64 % (last - first + 1) as u64) as u32;
            match app.reel.film() {
                Some(_) => {
                    app.seek(at);
                    app.settle(s);
                    used = app.clip.map_or([0, 0], |c| span(s, c));
                }
                None => app.frame = at,
            }
            busy = true;
        }

        self.draw.begin(scale);
        let mut ui = Ui {
            d: &mut self.draw,
            i: input,
            s: &mut self.state,
        };
        ui.begin();
        let mut r = rect(0.0, 0.0, size[0] as f32 / scale, size[1] as f32 / scale);
        ui.set_screen([r.w, r.h]);
        let p = s.snapshot();
        ui.s.animated =
            app.target()
                .and_then(|t| p.grade(t).ok())
                .map_or_else(Default::default, |g| {
                    g.animation
                        .iter()
                        .filter(|a| a.node == app.node)
                        .map(|a| a.path.clone())
                        .collect()
                });
        app.keys(&mut ui, s, used);
        app.use_surface(s, input.mods.shift, used);
        app.toolbar(&mut ui, s, r.take_top(34.0));
        if app.leaving.is_some() {
            app.leaving_bar(&mut ui, s, r.take_top(34.0));
        } else if !app.lost.is_empty() {
            app.recovery_bar(&mut ui, s, r.take_top(34.0));
        }
        r.take_top(1.0);
        let mut bottom = r.take_bottom((r.h * 0.38).clamp(300.0, 420.0));
        r.take_bottom(1.0);
        if app.lightbox {
            app.lightbox(&mut ui, &p, r.take_left(r.w * 0.68));
            r.take_left(1.0);
        } else {
            app.strip(&mut ui, &p, r.take_bottom(84.0));
            r.take_bottom(1.0);
            app.left(&mut ui, s, r.take_left(236.0));
            r.take_left(1.0);
            let nodes = r.take_right((r.w * 0.3).clamp(280.0, 460.0));
            r.take_right(1.0);
            app.nodes_panel(&mut ui, s, nodes);
        }
        let info_panel = bottom.take_right((bottom.w * 0.27).clamp(300.0, 560.0));
        bottom.take_right(1.0);
        // The picture reflects this frame's edits, so the palettes come first.
        app.palettes(&mut ui, s, bottom);
        app.viewer_panel(&mut ui, s, r);
        app.info_panel(&mut ui, s, info_panel);
        let node = app.target().and_then(|t| p.grade(t).ok());
        let node = node.and_then(|g| g.graph.node(app.node).ok());
        app.parameter_menu(&mut ui, node.is_some_and(|n| n.effect().is_some()));
        if let Some((text, until)) = &app.message {
            let w = ui.d.text_width(text, NORMAL).min(r.w - 60.0) + 28.0;
            let b = rect(r.center()[0] - w * 0.5, r.bottom() - 76.0, w, 28.0);
            ui.d.fill(b, 5.0, HOVER);
            ui.d.text(
                rect(b.x + 14.0, b.y, b.w - 28.0, b.h),
                text,
                NORMAL,
                BRIGHT,
                Align::Center,
            );
            if *until < input.time {
                app.message = None;
            }
        }
        ui.finish();
        let held = ui.dragging();
        let inputs = Inputs {
            picture: app.viewer.view(),
            reference: app.viewer.reference(),
            scopes: app.scopes.data.as_ref().map(|(d, size)| Measured {
                bins: &d.buffer,
                size: *size,
                gamut: p.color.output.space.gamut,
            }),
            light: self.hdr_target.then(|| Light {
                white_nits: app.hdr.white_nits,
                space: match app.stand_in(&p.color.output) {
                    Some(o) => o.space,
                    None => p.color.output.space,
                },
            }),
        };
        self.painter
            .paint(&mut self.draw, target, size, BASE, &inputs);

        app.track(s);
        app.steady(s);
        app.cut(s);
        let actions = std::mem::take(&mut app.actions);
        busy |= !actions.is_empty() || app.tracking.is_some();
        busy |= app.searching.is_some();
        busy |= app.steadying.is_some() || app.metering.is_some() || app.cutting.is_some();
        for a in actions {
            if let Err(e) = a(app, s) {
                app.say(e);
            }
        }
        let copy = app.keeper.as_mut().and_then(|k| k.keep(s));
        let copy = copy.map(|wait| wait.as_secs_f64());
        // The picture's effects come first, then the scopes', then those of thumbnails.
        let working = app.viewer.unfinished || s.engine().working();
        if !busy && !held && !working {
            busy = app.thumbs.refresh(s, &self.painter);
        } else {
            app.thumbs.forget_wanted();
        }
        if busy {
            return Next::Soon;
        }
        let exporting = exporting(s);
        #[cfg(feature = "objects")]
        let searching = s
            .object_jobs()
            .iter()
            .any(|j| j.status().state == JobState::Running);
        #[cfg(not(feature = "objects"))]
        let searching = false;
        if working || s.engine().working() {
            return Next::After(0.05);
        }
        if exporting || searching || app.dialog.is_some() || app.server.is_some() {
            return Next::After(0.1);
        }
        let message = app.message.as_ref().map(|(_, until)| until - input.time);
        let again = app.viewer.again.map(|t| t - input.time);
        match [message, copy, again]
            .into_iter()
            .flatten()
            .reduce(f64::min)
        {
            Some(wait) => Next::After(wait.max(0.05)),
            None => Next::Idle,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbered_files_become_one_sequence() {
        let files = [
            "a/s.0001.exr",
            "a/s.0002.exr",
            "a/s.0003.exr",
            "a/still7.png",
            "a/x.mov",
        ]
        .map(PathBuf::from);
        let got = sequences(&files);
        assert_eq!(
            got,
            ["a/s.####.exr", "a/still7.png", "a/x.mov"].map(PathBuf::from)
        );
    }
}
