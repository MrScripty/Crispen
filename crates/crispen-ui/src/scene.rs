//! 3D scenes: moving around in them, light, and choosing objects to grade.

use crispen::core::grade::NodeId;
use crispen::io::MediaInfo;
use crispen::scene3d::{Object, SceneCamera, SceneSettings};
use crispen::{ClipId, Project, Scope, Session, Target};

use crate::app::{App, Ask};
use crate::gfx::{Align, Rect, rect};
use crate::theme::*;
use crate::ui::{Cursor, Ui, id, number};

/// From one object in the list to the next.
const OBJECT_ROW: f32 = 22.0;

/// The object in use and where it is seen, for the state it was measured in.
#[derive(Default)]
pub(crate) struct Selection {
    pub object: Option<u32>,
    outline: Option<(Seen, Option<[f32; 4]>)>,
}

type Seen = (ClipId, u64, u32, u32);

fn camera_names(s: &mut Session, clip: ClipId) -> Vec<String> {
    let scene = s.scene(clip).ok();
    let own = scene
        .iter()
        .flat_map(|s| s.cameras.iter().map(|c| c.name.clone()));
    std::iter::once("Free camera".to_owned())
        .chain(own)
        .collect()
}

impl App {
    pub(crate) fn scene_settings(&self, p: &Project) -> Option<(ClipId, SceneSettings)> {
        let clip = p.clip(self.clip?).ok()?;
        Some((clip.id, clip.scene.clone()?))
    }

    /// Whether the mouse moves a free camera.
    pub(crate) fn moves_in_scene(&self, p: &Project) -> bool {
        let settings = self.scene_settings(p);
        settings.is_some_and(|(_, s)| matches!(s.camera, SceneCamera::Orbit(_)))
    }

    fn change_scene(&mut self, ui: &Ui, s: &mut Session, clip: ClipId, next: SceneSettings) {
        if let Err(e) = s.set_scene(clip, next, App::merge_key(ui).as_deref()) {
            self.say(e);
        }
    }

    /// The selected object, if the clip still has it.
    fn selected(&self, s: &mut Session, clip: ClipId) -> Option<Object> {
        let id = self.selection.object?;
        s.scene(clip).ok()?.object(id).cloned()
    }

    pub(crate) fn select_object(&mut self, object: Option<u32>) {
        self.selection.object = object;
        if let Scope::Textures(old) = self.scope
            && Some(old) != object
        {
            self.scope = object.map_or(Scope::Clip, Scope::Textures);
            self.node = NodeId::MAX;
        }
    }

    /// Turn, move and pick with the mouse over the picture.
    pub(crate) fn move_in_scene(
        &mut self,
        ui: &mut Ui,
        s: &mut Session,
        p: &Project,
        room: Rect,
        image: Rect,
        info: &MediaInfo,
    ) {
        let Some((clip, now)) = self.scene_settings(p) else {
            return;
        };
        self.outline(ui, s, p, clip, &now, image, info);
        let mut next = now.clone();
        if let SceneCamera::Orbit(o) = now.camera {
            let res = ui.interact(id("scene view"), room);
            let mut o = o;
            if res.held && ui.s.moved {
                let [x, y] = res.drag;
                o = if ui.i.mods.shift {
                    o.panned(-x / image.h, y / image.h)
                } else {
                    o.turned(-x * 0.3, y * 0.3)
                };
                ui.s.cursor = Cursor::Move;
            }
            if ui.hovering(room) && ui.i.wheel != 0.0 {
                o = o.moved(0.88f32.powf(ui.i.wheel));
            }
            next.camera = SceneCamera::Orbit(o);
            if res.clicked {
                self.pick(ui, p, clip, image, info);
            }
        } else if ui.interact(id("scene view"), image).clicked {
            self.pick(ui, p, clip, image, info);
        }
        if next != now {
            // A turn of the wheel belongs to the one before it.
            let key = App::merge_key(ui).unwrap_or_else(|| format!("move in {clip}"));
            if let Err(e) = s.set_scene(clip, next, Some(&key)) {
                self.say(e);
            }
        }
    }

    fn pick(&mut self, ui: &Ui, p: &Project, clip: ClipId, image: Rect, info: &MediaInfo) {
        let Ok(c) = p.clip(clip) else { return };
        let (frame, size) = (self.frame, [info.width, info.height]);
        let m = ui.i.mouse;
        let at = [(m[0] - image.x) / image.w, (m[1] - image.y) / image.h];
        let at = c.framing(frame, size).to_source(size, at);
        self.act(move |a, s| {
            let found = s.pick_object(clip, frame, at)?;
            a.select_object(found.map(|o| o.id));
            Ok(())
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn outline(
        &mut self,
        ui: &mut Ui,
        s: &mut Session,
        p: &Project,
        clip: ClipId,
        settings: &SceneSettings,
        image: Rect,
        info: &MediaInfo,
    ) {
        let (Some(object), Ok(c)) = (self.selected(s, clip), p.clip(clip)) else {
            return;
        };
        let seen = (clip, s.revision(), self.frame, object.id);
        if self.selection.outline.as_ref().is_none_or(|o| o.0 != seen) {
            let Ok(scene) = s.scene(clip) else { return };
            let place = settings.outline(&scene, &object, self.frame);
            self.selection.outline = Some((seen, place));
        }
        let Some((_, Some([x0, y0, x1, y1]))) = self.selection.outline else {
            return;
        };
        let size = [info.width, info.height];
        let framing = c.framing(self.frame, size);
        let corner = |x, y| {
            let [x, y] = framing.from_source(size, [x, y]);
            [image.x + x * image.w, image.y + y * image.h]
        };
        let corners = [
            corner(x0, y0),
            corner(x1, y0),
            corner(x1, y1),
            corner(x0, y1),
        ];
        // Only the corners, to keep the edges of the object free.
        for i in 0..4 {
            let [px, py] = corners[i];
            for [qx, qy] in [corners[(i + 1) % 4], corners[(i + 3) % 4]] {
                let length = (qx - px).hypot(qy - py).max(1.0);
                let t = (14.0 / length).min(0.3);
                let end = [px + (qx - px) * t, py + (qy - py) * t];
                ui.d.line([px, py], end, 3.5, [0.0, 0.0, 0.0, 0.5]);
                ui.d.line([px, py], end, 2.0, ACCENT);
            }
        }
    }

    /// Grade the object in the finished picture, with the node that already does.
    fn grade_in_picture(&mut self, clip: ClipId, object: Object) {
        self.act(move |a, s| {
            let c = s.project().clip(clip)?;
            let path = c.path.to_string_lossy();
            let known = c.grade().graph.nodes.iter().find(|n| {
                let matte = n.corrector().map(|c| &c.matte);
                matte.is_some_and(|m| m.path == path && m.layer == object.name)
            });
            let node = match known {
                Some(n) => n.id,
                None => s.grade_object(clip, object.id)?,
            };
            (a.scope, a.node) = (Scope::Clip, node);
            Ok(())
        });
    }

    pub(crate) fn scene_panel(&mut self, ui: &mut Ui, s: &mut Session, p: &Project, r: Rect) {
        let Some((clip, now)) = self.scene_settings(p) else {
            return;
        };
        let Ok(scene) = s.scene(clip) else { return };
        let whole = r.inset(10.0);
        // The settings stay and the objects scroll, if that leaves some of them in sight.
        let low = whole.h < 400.0;
        let mut r = if low { ui.list("scene", whole) } else { whole };
        let mut next = now.clone();

        let mut row = r.take_top(24.0);
        let all = row.take_right(72.0);
        row.take_right(6.0);
        let camera = match now.camera {
            SceneCamera::Orbit(_) => 0,
            SceneCamera::File(i) => i + 1,
        };
        let names = camera_names(s, clip);
        let shown = names.get(camera).cloned().unwrap_or_default();
        if let Some(i) = ui.dropdown(row, "scene camera", &shown, || names, Some(camera)) {
            next.camera = match i {
                0 => SceneCamera::Orbit(now.framing(&scene)),
                i => SceneCamera::File(i - 1),
            };
        }
        if ui.button(all, "Show all") {
            next.camera = SceneCamera::Orbit(now.looking_at(&scene, None, self.frame));
        }
        r.take_top(6.0);
        let row = r.take_top(24.0);
        let sizes = [
            [1920, 1080],
            [3840, 2160],
            [2048, 858],
            [4096, 1716],
            [1080, 1920],
            [1080, 1080],
            [2160, 2160],
        ];
        let label = |[w, h]: [u32; 2]| format!("{w} × {h}");
        let options = || sizes.map(label).to_vec();
        let current = sizes.iter().position(|s| *s == now.size);
        let field = row.column(0, 2, 6.0);
        if let Some(i) = ui.dropdown(field, "scene size", &label(now.size), options, current) {
            next.size = sizes[i];
        }
        if !scene.animations.is_empty() {
            let names = || {
                let own = scene.animations.iter().map(|a| a.name.clone());
                std::iter::once("At rest".to_owned())
                    .chain(own)
                    .collect::<Vec<_>>()
            };
            let current = now.animation.map_or(0, |i| i + 1);
            let shown = names().swap_remove(current);
            let field = row.column(1, 2, 6.0);
            if let Some(i) = ui.dropdown(field, "animation", &shown, names, Some(current)) {
                next.animation = i.checked_sub(1);
            }
        }
        r.take_top(6.0);
        // Files with lights in physical units need far more than the usual.
        let reach = |v: f32, usual: f32| number(0.0, usual.max(v * 2.0), usual * 0.2).speed(0.01);
        let sun = reach(now.key_light, 10.0);
        let sky = reach(now.environment.intensity, 5.0);
        let e = &mut next.environment;
        let sliders = [
            (
                "Exposure",
                "scene exposure",
                &mut next.exposure,
                number(-10.0, 10.0, 0.0).speed(0.01),
            ),
            ("Sun", "scene sun", &mut next.key_light, sun),
            ("Sky", "scene sky", &mut e.intensity, sky),
            (
                "Sky angle",
                "scene turn",
                &mut e.rotation,
                number(-180.0, 180.0, 0.0).decimals(0),
            ),
        ];
        for (name, path, v, n) in sliders {
            ui.slider(r.take_top(26.0), name, path, v, &n);
        }
        let row = r.take_top(24.0);
        if ui.button(row.column(0, 2, 6.0), "Sky from file…") {
            self.ask(Ask::Environment, String::new());
        }
        if ui.toggle(row.column(1, 2, 6.0), "Show sky", now.environment.visible) {
            next.environment.visible = !now.environment.visible;
        }
        r.take_top(4.0);
        if let Some(path) = &now.environment.path {
            let mut row = r.take_top(22.0);
            if ui.button(row.take_right(60.0), "Studio") {
                next.environment.path = None;
            }
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            ui.note(row, &name, Align::Left);
        }
        if next != now {
            self.change_scene(ui, s, clip, next);
        }

        r.take_top(6.0);
        let chosen = self.selected(s, clip);
        let row = r.take_top(26.0);
        if ui.button_if(row.column(0, 2, 6.0), "Grade in picture", chosen.is_some())
            && let Some(o) = chosen.clone()
        {
            self.grade_in_picture(clip, o);
        }
        if ui.button_if(row.column(1, 2, 6.0), "Grade textures", chosen.is_some())
            && let Some(o) = &chosen
        {
            (self.scope, self.node) = (Scope::Textures(o.id), NodeId::MAX);
        }
        r.take_top(4.0);
        if ui.button_if(r.take_top(24.0), "Export textures…", chosen.is_some()) {
            self.ask(Ask::Textures, String::new());
        }
        r.take_top(8.0);
        let all = scene.objects.len() as f32 * OBJECT_ROW;
        if low {
            self.objects(ui, p, clip, &scene.objects, r.take_top(all));
            ui.end_list("scene", whole, r);
            return;
        }
        let offset = ui.scroll(("objects", clip), r, all);
        ui.d.push_clip(r);
        let list = rect(r.x, r.y - offset, r.w, all);
        self.objects(ui, p, clip, &scene.objects, list);
        ui.d.pop_clip();
    }

    fn objects(&mut self, ui: &mut Ui, p: &Project, clip: ClipId, objects: &[Object], r: Rect) {
        let Ok(c) = p.clip(clip) else { return };
        let path = c.path.to_string_lossy();
        let graded = &c.versions[c.active_version];
        // Large scenes have thousands; only those in sight are drawn.
        let seen = ui.d.clip_rect();
        let first = ((seen.y - r.y) / OBJECT_ROW).max(0.0) as usize;
        let count = (seen.h / OBJECT_ROW) as usize + 2;
        for (i, o) in objects.iter().enumerate().skip(first).take(count) {
            let row = rect(
                r.x,
                r.y + i as f32 * OBJECT_ROW,
                r.w - 6.0,
                OBJECT_ROW - 1.0,
            );
            let res = ui.interact(id(("object", o.id)), row);
            let on = self.selection.object == Some(o.id);
            if on || res.hover {
                ui.d.fill(row, 3.0, if on { ACCENT_DARK } else { HOVER });
            }
            let mut text = rect(row.x + 6.0, row.y, row.w - 12.0, row.h);
            let own = graded.textures.get(&o.id);
            let in_picture = graded.grade.graph.nodes.iter().any(|n| {
                let matte = n.corrector().map(|c| &c.matte);
                matte.is_some_and(|m| m.layer == o.name && m.path == path)
            });
            for (shown, mark, color) in [
                (own.is_some_and(|g| *g != Default::default()), "T", WARN),
                (in_picture, "P", ACCENT),
            ] {
                if shown {
                    ui.d.text(text.take_right(14.0), mark, SMALL, color, Align::Right);
                }
            }
            ui.d.text(
                text,
                &o.name,
                NORMAL,
                if on { BRIGHT } else { TEXT },
                Align::Left,
            );
            if res.clicked {
                self.select_object(Some(o.id));
            }
            if res.double {
                let (o, frame) = (o.clone(), self.frame);
                self.act(move |_, s| {
                    let scene = s.scene(clip)?;
                    let mut n = s.project().clip(clip)?.scene.clone().unwrap_or_default();
                    n.camera = SceneCamera::Orbit(n.looking_at(&scene, Some(&o), frame));
                    s.set_scene(clip, n, None)
                });
            }
        }
    }

    /// Use a file or folder that was chosen for the scene.
    pub(crate) fn use_scene_file(
        &mut self,
        s: &mut Session,
        what: Ask,
        path: &std::path::Path,
    ) -> crispen::Result<()> {
        let Some(Target { clip, .. }) = self.target() else {
            return Ok(());
        };
        if what == Ask::Environment {
            let mut n = s.project().clip(clip)?.scene.clone().unwrap_or_default();
            n.environment.path = Some(path.to_owned());
            return s.set_scene(clip, n, None);
        }
        if let Some(o) = self.selected(s, clip) {
            let files = s.export_textures(clip, o.id, path, false)?;
            self.say(format!("Wrote {} textures of {}", files.len(), o.name));
        }
        Ok(())
    }
}
