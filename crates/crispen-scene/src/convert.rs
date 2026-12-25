//! Formats that Blender turns into glTF for us, much as FFmpeg reads video.

use std::fs::{DirBuilder, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

pub(crate) const FORMATS: [&str; 8] = ["blend", "fbx", "obj", "usd", "usda", "usdc", "usdz", "abc"];

/// Large scenes take minutes; one that takes longer is stuck.
const PATIENCE: Duration = Duration::from_secs(900);

/// Scripts inside of files are never run.
const SCRIPT: &str = r#"
import bpy, math, sys
source, kind, target = sys.argv[sys.argv.index("--") + 1:]
if kind == "blend":
    bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "fbx" and "fbx_import" in dir(bpy.ops.wm):
        bpy.ops.wm.fbx_import(filepath=source)
    elif kind == "fbx":
        bpy.ops.import_scene.fbx(filepath=source)
    elif kind == "obj":
        bpy.ops.wm.obj_import(filepath=source)
    elif kind == "abc":
        bpy.ops.wm.alembic_import(filepath=source, as_background_job=False)
    else:
        bpy.ops.wm.usd_import(filepath=source)
for light in list(bpy.data.lights):
    # Blender 5.0 fails to export a color temperature.
    if getattr(light, "use_temperature", False):
        light.color = [c * t for c, t in zip(light.color, light.temperature_color)]
        light.use_temperature = False
    # glTF has no area lights. A wide spot is as bright straight ahead.
    if light.type == "AREA":
        light.type = "SPOT"
        light = bpy.data.lights[light.name]
        light.energy *= 4
        light.spot_size, light.spot_blend = math.radians(170), 1
bpy.ops.export_scene.gltf(
    filepath=target, export_format="GLB", export_apply=True, use_renderable=True,
    export_cameras=True, export_lights=True)
"#;

/// A folder of our own that goes away again.
pub(crate) struct Folder(PathBuf);

impl Folder {
    fn new() -> std::io::Result<Self> {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let name = format!("crispen-convert-{}-{n}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut b = DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(&path)?;
        Ok(Self(path))
    }
    pub fn scene(&self) -> PathBuf {
        self.0.join("scene.glb")
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn blender() -> Command {
    let program = std::env::var_os("CRISPEN_BLENDER");
    Command::new(program.unwrap_or_else(|| "blender".into()))
}

/// Whether files other than glTF can be opened on this machine.
pub fn blender_available() -> bool {
    let mut c = blender();
    c.arg("--version").stdin(Stdio::null());
    c.output().is_ok_and(|o| o.status.success())
}

/// Convert a file and return the folder that holds the result.
pub(crate) fn convert(path: &Path, kind: &str) -> Result<Folder, String> {
    File::open(path).map_err(|e| e.to_string())?;
    let folder = Folder::new().map_err(|e| format!("no room to convert it: {e}"))?;
    let log = folder.0.join("log.txt");
    let write = File::create(&log).map_err(|e| e.to_string())?;
    let source = std::path::absolute(path).map_err(|e| e.to_string())?;
    let mut child = blender()
        .args(["--background", "--factory-startup", "--disable-autoexec"])
        .args(["--python-exit-code", "1", "--python-expr", SCRIPT, "--"])
        .arg(source)
        .arg(kind)
        .arg(folder.scene())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(write)
        .spawn()
        .map_err(|_| {
            "this format needs Blender; install it, or set CRISPEN_BLENDER to its path".to_owned()
        })?;
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() < PATIENCE => {
                std::thread::sleep(Duration::from_millis(30));
            }
            other => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match other {
                    Err(e) => e.to_string(),
                    _ => "Blender did not finish converting it".into(),
                });
            }
        }
    };
    if !status.success() || !folder.scene().exists() {
        let log = std::fs::read_to_string(log).unwrap_or_default();
        // The last error is followed by the script and notes.
        let names = |l: &&str| {
            let head = l.split(':').next().unwrap_or_default();
            l.contains(": ") && head.ends_with("Error") && !l.starts_with("Error: script failed")
        };
        let why = log.lines().rev().find(names);
        let why = why.unwrap_or("it gave no reason").trim();
        return Err(format!("Blender could not convert it: {why}"));
    }
    Ok(folder)
}
