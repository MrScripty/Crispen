//! Knobs, faders, wheels and buttons of MIDI control surfaces.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crispen::core::grade::Corrector;
use crispen::core::grade::animate::{ParamError, get_param, set_param};
use serde::{Deserialize, Serialize};

use crate::ui::Number;

/// One thing on a surface that can be moved or pressed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Control {
    /// As the device calls itself, so that it is known again in another socket.
    pub device: String,
    pub channel: u8,
    pub kind: Kind,
    pub number: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// A control change: knobs, most faders, some buttons.
    Controller,
    /// A key or button.
    Note,
    /// Faders with fine steps.
    PitchBend,
}

impl Control {
    pub fn name(&self) -> String {
        let kind = match self.kind {
            Kind::Controller => "control",
            Kind::Note => "button",
            Kind::PitchBend => "fader",
        };
        let number = match self.kind {
            Kind::PitchBend => self.channel + 1,
            _ => self.number,
        };
        format!("{}, {kind} {number}", self.device)
    }
}

/// How the numbers that a control sends are to be understood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reads {
    /// Where a knob with two ends stands.
    Position,
    /// Steps of an endless knob: 1 and up to the right, 127 and down or 65 and up to the left.
    Steps,
    /// The same, counted from 64.
    StepsFrom64,
    Button,
}

/// The values that a knob covers, and the change for the smallest movement of the mouse.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Range {
    pub min: f32,
    pub max: f32,
    pub speed: f32,
}

impl From<&Number> for Range {
    fn from(n: &Number) -> Self {
        Self {
            min: n.min,
            max: n.max,
            speed: n.speed,
        }
    }
}

/// What a control does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Job {
    /// Change a parameter of the selected node. In place of a window's position
    /// in the list, a path has [`SELECTED`].
    Turn {
        path: String,
        range: Range,
    },
    Reset {
        path: String,
        value: f32,
    },
    /// Move a color wheel to the right (axis 0) or up (axis 1).
    Wheel {
        path: String,
        axis: usize,
        reach: f32,
    },
    /// Put a color wheel back to its middle.
    Center {
        path: String,
    },
    /// Move through the clip.
    Scrub,
    Press(Command),
}

/// Stands for the selected window in paths.
pub const SELECTED: &str = "selected";

/// A path as people read it.
fn words(path: &str) -> String {
    let path = path.strip_prefix("primaries.").unwrap_or(path);
    path.replace(['.', '_'], " ")
}

impl Job {
    pub fn name(&self) -> String {
        match self {
            Self::Turn { path, .. } => words(path),
            Self::Reset { path, .. } => format!("reset {}", words(path)),
            Self::Wheel { path, axis: 0, .. } => format!("{} wheel, left and right", words(path)),
            Self::Wheel { path, .. } => format!("{} wheel, up and down", words(path)),
            Self::Center { path } => format!("reset {} wheel", words(path)),
            Self::Scrub => "move through the clip".into(),
            Self::Press(c) => c.name().to_lowercase(),
        }
    }

    pub fn needs_button(&self) -> bool {
        matches!(
            self,
            Self::Reset { .. } | Self::Center { .. } | Self::Press(_)
        )
    }
}

macro_rules! commands {
    ($($command:ident $name:literal)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Command { $($command),* }

        impl Command {
            pub const ALL: &[Self] = &[$(Self::$command),*];

            pub fn name(self) -> &'static str {
                match self { $(Self::$command => $name),* }
            }
        }
    };
}

commands! {
    Fine "Fine steps while held"
    Undo "Undo"
    Redo "Redo"
    Play "Play and stop"
    PreviousFrame "Previous frame"
    NextFrame "Next frame"
    FirstFrame "First frame"
    LastFrame "Last frame"
    PreviousClip "Previous clip"
    NextClip "Next clip"
    PreviousNode "Previous node"
    NextNode "Next node"
    AddNode "Add a node"
    AddParallel "Add a parallel node"
    AddLayer "Add a layer node"
    AddOutside "Add an outside node"
    NodeOnOff "Node on and off"
    ResetNode "Reset the node"
    CopyNode "Copy the node"
    PasteNode "Paste the node"
    Bypass "Bypass the grade"
    Highlight "Show the selection"
    Fit "Fit the picture"
    AutoColor "Auto color"
    GrabStill "Grab a still"
    Flag "Flag the clip"
    Mark "Mark the frame"
    PreviousMark "Previous marker"
    NextMark "Next marker"
    Save "Save"
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assignment {
    pub control: Control,
    pub reads: Reads,
    pub job: Job,
}

/// How far a knob was moved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Move {
    Steps(f32),
    /// Between two places from 0 to 1.
    Position {
        from: f32,
        to: f32,
    },
}

impl Move {
    /// The value after this movement.
    ///
    /// A knob with two ends rarely stands where the value is. It moves the value by the
    /// same part of what is left on that side, so nothing jumps, and both arrive at the
    /// end together.
    pub fn apply(self, v: f32, r: &Range, fine: bool) -> f32 {
        let k = if fine { 0.1 } else { 1.0 };
        let change = match self {
            Self::Steps(n) => n * r.speed * 2.0,
            Self::Position { from, to } if to > from => {
                (r.max - v).max(0.0) * (to - from) / (1.0 - from)
            }
            Self::Position { from, to } if to < from => (v - r.min).max(0.0) * (to - from) / from,
            Self::Position { .. } => 0.0,
        };
        let next = v + change * k;
        // Values beyond the knob's reach, typed in or set by an agent, are not pulled back.
        if change > 0.0 {
            next.min(r.max.max(v))
        } else {
            next.max(r.min.min(v))
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Turned(Job, Move),
    Pressed(Job),
    Assigned(Assignment),
}

/// A number a control has sent: 0 to 1, and as it came.
#[derive(Debug, Clone, PartialEq)]
struct Message {
    control: Control,
    at: f32,
    raw: u8,
}

/// Puts the bytes of one device together to messages.
struct Parser {
    device: String,
    status: u8,
    first: Option<u8>,
}

impl Parser {
    fn new(device: &str) -> Self {
        Self {
            device: device.to_owned(),
            status: 0,
            first: None,
        }
    }

    fn push(&mut self, byte: u8) -> Option<Message> {
        match byte {
            // Clock and the like may stand anywhere, even inside other messages.
            0xf8.. => return None,
            // The start of a longer message, whose data is skipped, or its end.
            0xf0.. => (self.status, self.first) = (0, None),
            0x80.. => (self.status, self.first) = (byte, None),
            _ => {}
        }
        // Without a new status the last one counts again.
        if byte >= 0x80 || self.status == 0 {
            return None;
        }
        // Programs and pressure of a channel have one byte of data.
        if matches!(self.status & 0xf0, 0xc0 | 0xd0) {
            return None;
        }
        let Some(a) = self.first.take() else {
            self.first = Some(byte);
            return None;
        };
        let (kind, number, at) = match self.status & 0xf0 {
            0x80 => (Kind::Note, a, 0.0),
            0x90 => (Kind::Note, a, byte as f32 / 127.0),
            0xb0 => (Kind::Controller, a, byte as f32 / 127.0),
            0xe0 => {
                let whole = (byte as u16) << 7 | a as u16;
                (Kind::PitchBend, 0, whole as f32 / 16383.0)
            }
            _ => return None,
        };
        Some(Message {
            control: Control {
                device: self.device.clone(),
                channel: self.status & 0x0f,
                kind,
                number,
            },
            at,
            raw: byte,
        })
    }
}

/// What a new knob sends while it is turned to the right, until it is clear what it is.
fn kind_of(raw: &[u8]) -> Option<Reads> {
    let n = raw.len();
    // A knob with two ends never sends the same number twice.
    if let Some(w) = raw.windows(2).find(|w| w[0] == w[1]) {
        return Some(match w[0] {
            50..=78 => Reads::StepsFrom64,
            _ => Reads::Steps,
        });
    }
    let same_way = raw.is_sorted() || raw.is_sorted_by(|a, b| a >= b);
    ((n >= 5 && same_way) || n >= 12).then_some(Reads::Position)
}

fn steps(reads: Reads, raw: u8) -> f32 {
    let v = raw as f32;
    match reads {
        Reads::StepsFrom64 => v - 64.0,
        _ if raw < 64 => v,
        _ if raw > 96 => v - 128.0,
        _ => 64.0 - v,
    }
}

/// Where a color wheel stands: to the right and up.
pub(crate) struct Balance {
    pub at: [f32; 2],
    /// What its three channels have in common. Zones of the HDR wheels have none.
    mean: Option<f32>,
}

impl Balance {
    pub fn of(c: &Corrector, path: &str) -> Result<Self, ParamError> {
        let get = |name| get_param(c, &format!("{path}.{name}"));
        if path.starts_with("hdr.") {
            return Ok(Self {
                at: [get("x")?, get("y")?],
                mean: None,
            });
        }
        let (r, g, b) = (get("r")?, get("g")?, get("b")?);
        Ok(Self {
            at: [(2.0 * r - g - b) / 3.0, (g - b) / 3f32.sqrt()],
            mean: Some((r + g + b) / 3.0),
        })
    }

    pub fn put(&self, c: &mut Corrector, path: &str, reach: f32) -> Result<(), ParamError> {
        let [x, y] = self.at;
        let mut set = |name, v| set_param(c, &format!("{path}.{name}"), v);
        let Some(m) = self.mean else {
            let over = (x.hypot(y) / reach).max(1.0);
            set("x", x / over)?;
            return set("y", y / over);
        };
        let half_root_3 = 0.866_025_4;
        set("r", m + x)?;
        set("g", m - 0.5 * x + half_root_3 * y)?;
        set("b", m - 0.5 * x - half_root_3 * y)
    }
}

/// A job that waits for a control.
struct Learning {
    job: Job,
    seen: HashMap<Control, Vec<u8>>,
}

pub struct Surface {
    /// Where the assignments are kept. Without one they end with the program.
    pub file: Option<PathBuf>,
    list: Vec<Assignment>,
    learning: Option<Learning>,
    /// Where each control stood last.
    last: HashMap<Control, f32>,
    /// A button for fine steps is down.
    pub fine: bool,
    /// Names the present undo step, and when and with what it was last continued.
    step: (u64, f64, String),
    /// Values of parameters that are whole numbers, and what they stand for.
    exact: HashMap<String, [f32; 2]>,
    messages: Receiver<Message>,
    sender: Sender<Message>,
    devices: Devices,
}

/// Whether a device can be read.
#[derive(Debug, Clone, PartialEq)]
pub enum Access {
    Open,
    /// Another program has it.
    Waiting,
    Refused(String),
}

/// Files of the devices, and their names.
type Devices = Arc<Mutex<Vec<(PathBuf, String, Access)>>>;

impl Default for Surface {
    fn default() -> Self {
        let (sender, messages) = channel();
        Self {
            file: None,
            list: Vec::new(),
            learning: None,
            last: HashMap::new(),
            fine: false,
            step: (0, f64::MIN, String::new()),
            exact: HashMap::new(),
            messages,
            sender,
            devices: Devices::default(),
        }
    }
}

/// Where the assignments of this person are kept.
pub fn settings_file() -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let folder = var("XDG_CONFIG_HOME")
        .or_else(|| var("APPDATA"))
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|h| PathBuf::from(h).join(".config")))?;
    Some(folder.join("crispen/surface.json"))
}

impl Surface {
    pub fn assignments(&self) -> &[Assignment] {
        &self.list
    }

    /// Read the assignments, and keep them in this file from now on.
    pub fn open(&mut self, file: PathBuf) -> Result<(), String> {
        let text = match std::fs::read(&file) {
            Ok(t) => Some(t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("{}: {e}", file.display())),
        };
        if let Some(t) = text {
            // A file that cannot be understood is left as it is.
            self.list =
                serde_json::from_slice(&t).map_err(|e| format!("{}: {e}", file.display()))?;
        }
        self.file = Some(file);
        Ok(())
    }

    fn keep(&self) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let text = serde_json::to_vec_pretty(&self.list).map_err(|e| e.to_string())?;
        let new = file.with_extension("new");
        let folder = file.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(folder)
            .and_then(|()| std::fs::write(&new, text))
            .and_then(|()| std::fs::rename(&new, file))
            .map_err(|e| format!("{}: {e}", file.display()))
    }

    pub fn forget(&mut self, i: usize) -> Result<(), String> {
        self.list.remove(i);
        self.keep()
    }

    /// Give a job to the next control that is moved.
    pub fn learn(&mut self, job: Job) {
        self.learning = Some(Learning {
            job,
            seen: HashMap::new(),
        });
    }

    pub fn learning(&self) -> Option<&Job> {
        self.learning.as_ref().map(|l| &l.job)
    }

    pub fn stop_learning(&mut self) {
        self.learning = None;
    }

    /// Names of the connected devices, and whether each can be read.
    pub fn devices(&self) -> Vec<(String, Access)> {
        let list = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        list.iter().map(|d| (d.1.clone(), d.2.clone())).collect()
    }

    /// Count a change to an undo step. A pause begins another, and so does another
    /// knob, unless both are turned at once.
    pub(crate) fn step(&mut self, job: &Job, now: f64) {
        let (n, last, what) = &mut self.step;
        let path = match job {
            Job::Wheel { path, .. } | Job::Turn { path, .. } => path.clone(),
            _ => String::new(),
        };
        let pause = now - *last;
        if path.is_empty() || pause > 0.8 || (pause > 0.25 && *what != path) {
            *n += 1;
        }
        (*last, *what) = (now, path);
    }

    pub(crate) fn step_name(&self) -> String {
        format!("surface {}", self.step.0)
    }

    /// The value after a movement. Small steps add up for parameters that are whole numbers.
    pub(crate) fn turn(&mut self, path: &str, v: f32, by: Move, r: &Range, fine: bool) -> f32 {
        let stored = self.exact.get(path).filter(|e| e[0] == v);
        by.apply(stored.map_or(v, |e| e[1]), r, fine)
    }

    /// What became of it.
    pub(crate) fn turned(&mut self, path: &str, stored: f32, exact: f32) {
        self.exact.insert(path.to_owned(), [stored, exact]);
    }

    /// Take bytes as if a device of this name had sent them.
    pub fn feed(&self, device: &str, bytes: &[u8]) {
        let mut p = Parser::new(device);
        for m in bytes.iter().filter_map(|b| p.push(*b)) {
            let _ = self.sender.send(m);
        }
    }

    /// What was done on the surfaces since the last call. Movements of one knob come as one.
    pub fn take(&mut self) -> Result<Vec<Event>, String> {
        let mut out: Vec<Event> = Vec::new();
        while let Ok(m) = self.messages.try_recv() {
            let Some(e) = self.understand(m)? else {
                continue;
            };
            match (out.last_mut(), &e) {
                (Some(Event::Turned(a, Move::Steps(n))), Event::Turned(b, Move::Steps(more)))
                    if a == b =>
                {
                    *n += more;
                }
                (
                    Some(Event::Turned(a, Move::Position { to, from })),
                    Event::Turned(b, Move::Position { to: end, .. }),
                    // Turning back is not the same as not having turned.
                ) if a == b && (*to > *from) == (*end > *to) => *to = *end,
                _ => out.push(e),
            }
        }
        Ok(out)
    }

    fn understand(&mut self, m: Message) -> Result<Option<Event>, String> {
        let before = self.last.insert(m.control.clone(), m.at);
        if let Some(l) = &mut self.learning {
            let seen = l.seen.entry(m.control.clone()).or_default();
            seen.push(m.raw);
            let button = m.control.kind == Kind::Note;
            let reads = match m.control.kind {
                // Keys send a message when they are let go as well.
                Kind::Note => (m.at > 0.0).then_some(Reads::Button),
                Kind::Controller if l.job.needs_button() => {
                    (m.at > 0.5 && before.is_none_or(|b| b < 0.5)).then_some(Reads::Button)
                }
                Kind::Controller => kind_of(seen),
                Kind::PitchBend => (seen.len() >= 5).then_some(Reads::Position),
            };
            // A button cannot turn anything, and a fader is no button.
            let fits = l.job.needs_button() == button || m.control.kind == Kind::Controller;
            let Some(reads) = reads.filter(|_| fits) else {
                return Ok(None);
            };
            let new = Assignment {
                control: m.control,
                reads,
                job: l.job.clone(),
            };
            self.learning = None;
            self.list
                .retain(|a| a.control != new.control && a.job != new.job);
            self.list.push(new.clone());
            self.keep()?;
            return Ok(Some(Event::Assigned(new)));
        }
        let Some(a) = self.list.iter().find(|a| a.control == m.control) else {
            return Ok(None);
        };
        let job = || a.job.clone();
        Ok(match a.reads {
            Reads::Button => {
                let down = m.at > 0.0 && (a.control.kind == Kind::Note || m.at > 0.5);
                if a.job == Job::Press(Command::Fine) {
                    self.fine = down;
                    return Ok(None);
                }
                (down && before.is_none_or(|b| b < 0.5 || a.control.kind == Kind::Note))
                    .then(|| Event::Pressed(job()))
            }
            // Where it stands at first says nothing about a movement.
            Reads::Position => before
                .filter(|b| *b != m.at)
                .map(|from| Event::Turned(job(), Move::Position { from, to: m.at })),
            Reads::Steps | Reads::StepsFrom64 => {
                let n = steps(a.reads, m.raw);
                (n != 0.0).then(|| Event::Turned(job(), Move::Steps(n)))
            }
        })
    }

    /// Read every MIDI device from now on, also those that are plugged in later, and
    /// call `wake` when something was moved. Only Linux offers devices as files.
    pub fn listen(&self, wake: impl Fn() + Send + Sync + 'static) {
        let (sender, devices) = (self.sender.clone(), self.devices.clone());
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
        let extra = std::env::var_os("CRISPEN_MIDI").map(PathBuf::from);
        let look = move || {
            loop {
                let files = midi_files(extra.as_ref());
                // A device that was refused is tried again once it was unplugged.
                let mut list = devices.lock().unwrap_or_else(|e| e.into_inner());
                list.retain(|d| !matches!(d.2, Access::Refused(_)) || files.contains(&d.0));
                drop(list);
                for path in files {
                    let mut list = devices.lock().unwrap_or_else(|e| e.into_inner());
                    if list.iter().any(|d| d.0 == path) {
                        continue;
                    }
                    let name = device_name(&path);
                    list.push((path.clone(), name.clone(), Access::Waiting));
                    drop(list);
                    wake();
                    let (sender, devices, wake) = (sender.clone(), devices.clone(), wake.clone());
                    let gone = devices.clone();
                    let at = path.clone();
                    let read = move || {
                        let end = follow(&path, &name, &sender, &devices, &*wake);
                        let mut list = devices.lock().unwrap_or_else(|e| e.into_inner());
                        let now = list.iter_mut().find(|d| d.0 == path);
                        match (now, end) {
                            (Some(d), Err(e)) if d.2 == Access::Waiting => {
                                d.2 = Access::Refused(e.to_string());
                            }
                            _ => list.retain(|d| d.0 != path),
                        }
                        drop(list);
                        wake();
                    };
                    if let Err(e) = std::thread::Builder::new().name("midi".into()).spawn(read) {
                        tracing::warn!("cannot read {}: {e}", at.display());
                        let mut list = gone.lock().unwrap_or_else(|e| e.into_inner());
                        list.retain(|d| d.0 != at);
                    }
                }
                std::thread::sleep(Duration::from_secs(2));
            }
        };
        if cfg!(target_os = "linux")
            && let Err(e) = std::thread::Builder::new()
                .name("midi devices".into())
                .spawn(look)
        {
            tracing::warn!("control surfaces are not available: {e}");
        }
    }
}

/// Pass on what a device sends until it is gone.
fn follow(
    path: &Path,
    name: &str,
    sender: &Sender<Message>,
    devices: &Devices,
    wake: &dyn Fn(),
) -> std::io::Result<()> {
    // While another program has the device, this waits.
    let mut file = std::fs::File::open(path)?;
    for d in &mut *devices.lock().unwrap_or_else(|e| e.into_inner()) {
        if d.0 == path {
            d.2 = Access::Open;
        }
    }
    wake();
    let mut parser = Parser::new(name);
    let mut bytes = [0; 256];
    loop {
        let n = match file.read(&mut bytes) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let mut any = false;
        for m in bytes[..n].iter().filter_map(|b| parser.push(*b)) {
            any = true;
            if sender.send(m).is_err() {
                return Ok(());
            }
        }
        if any {
            wake();
        }
    }
}

fn midi_files(extra: Option<&PathBuf>) -> Vec<PathBuf> {
    let files = std::fs::read_dir("/dev/snd").into_iter().flatten();
    let mut all: Vec<_> = files
        .flatten()
        .filter(|f| f.file_name().to_string_lossy().starts_with("midiC"))
        .map(|f| f.path())
        .collect();
    all.extend(extra.filter(|p| p.exists()).cloned());
    all
}

/// The name that the device `midiC1D0` gives itself.
fn device_name(path: &Path) -> String {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let told = file
        .strip_prefix("midiC")
        .and_then(|n| n.split_once('D'))
        .and_then(|(card, device)| {
            let about = format!("/proc/asound/card{card}/midi{device}");
            let about = std::fs::read_to_string(about).ok()?;
            let name = about.lines().next()?.trim();
            (!name.is_empty()).then(|| name.to_owned())
        });
    told.unwrap_or_else(|| file.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(bytes: &[u8]) -> Vec<(Kind, u8, u8, f32)> {
        let mut p = Parser::new("desk");
        let all = bytes.iter().filter_map(|b| p.push(*b));
        all.map(|m| (m.control.kind, m.control.channel, m.control.number, m.at))
            .collect()
    }

    #[test]
    fn bytes_become_messages() {
        let got = messages(&[
            0x40, 0x12, // the rest of a message that began before
            0xb2, 7, 127, 8, 0, // two controllers under one status
            0xf0, 1, 2, 3, 0xf7, 5, 5, // a long message, and data without a status
            0x90, 60, 0xf8, 127, 60, 0, // a key with a clock tick inside, let go by 0
            0xc0, 9, 9, // programs
            0xe1, 127, 127, 0x80, 61, 64,
        ]);
        assert_eq!(
            got,
            [
                (Kind::Controller, 2, 7, 1.0),
                (Kind::Controller, 2, 8, 0.0),
                (Kind::Note, 0, 60, 1.0),
                (Kind::Note, 0, 60, 0.0),
                (Kind::PitchBend, 1, 0, 1.0),
                (Kind::Note, 0, 61, 0.0),
            ]
        );
    }

    #[test]
    fn knobs_are_told_apart() {
        assert_eq!(kind_of(&[1]), None);
        assert_eq!(kind_of(&[1, 1]), Some(Reads::Steps));
        assert_eq!(kind_of(&[1, 2, 1, 1]), Some(Reads::Steps));
        assert_eq!(kind_of(&[65, 65]), Some(Reads::StepsFrom64));
        assert_eq!(kind_of(&[60, 61, 62, 64]), None);
        assert_eq!(kind_of(&[60, 61, 62, 64, 65]), Some(Reads::Position));
        assert_eq!(kind_of(&[9, 7, 6, 4, 3]), Some(Reads::Position));
        // Both usual ways to write a step to the left.
        assert_eq!(
            [1, 3, 127, 126, 65, 67].map(|v| steps(Reads::Steps, v)),
            [1.0, 3.0, -1.0, -2.0, -1.0, -3.0]
        );
        assert_eq!([65, 62].map(|v| steps(Reads::StepsFrom64, v)), [1.0, -2.0]);
    }

    #[test]
    fn a_knob_never_makes_a_value_jump_and_reaches_both_ends() {
        let r = Range {
            min: -1.0,
            max: 3.0,
            speed: 0.01,
        };
        let at = |from, to| Move::Position { from, to };
        // The knob stands low while the value is high.
        let v = at(0.1, 0.11).apply(2.0, &r, false);
        assert!(v > 2.0 && v < 2.02, "{v}");
        let mut v = 2.0;
        for i in 13..127 {
            v = at(i as f32 / 127.0, (i + 1) as f32 / 127.0).apply(v, &r, false);
        }
        assert!((v - 3.0).abs() < 1e-4, "{v}");
        for i in (0..127).rev() {
            v = at((i + 1) as f32 / 127.0, i as f32 / 127.0).apply(v, &r, false);
        }
        assert!((v + 1.0).abs() < 1e-4, "{v}");
        // What lies outside of its reach stays until the knob moves toward it.
        assert_eq!(Move::Steps(1.0).apply(8.0, &r, false), 8.0);
        assert!(Move::Steps(-1.0).apply(8.0, &r, false) < 8.0);
        assert!((Move::Steps(1.0).apply(0.0, &r, true) - 0.002).abs() < 1e-6);
    }

    fn job() -> Job {
        let range = Range {
            min: 0.0,
            max: 1.0,
            speed: 0.1,
        };
        Job::Turn {
            path: "primaries.contrast".into(),
            range,
        }
    }

    #[test]
    fn controls_are_learned_and_remembered() {
        let dir = std::env::temp_dir().join(format!("crispen-surface-{}", std::process::id()));
        let file = dir.join("surface.json");
        let mut s = Surface::default();
        s.open(file.clone()).unwrap();
        s.learn(job());
        // Keys do not turn anything.
        s.feed("desk", &[0x90, 5, 127, 0x80, 5, 0, 0xb0, 7, 1, 7, 1]);
        let got = s.take().unwrap();
        assert!(
            matches!(&got[..], [Event::Assigned(a)] if a.reads == Reads::Steps),
            "{got:?}"
        );
        s.learn(Job::Press(Command::Undo));
        s.feed("desk", &[0x90, 5, 127, 5, 0]);
        s.take().unwrap();
        s.learn(Job::Press(Command::Fine));
        s.feed("desk", &[0xb0, 20, 127, 20, 0]);
        s.take().unwrap();

        let mut s = Surface::default();
        s.open(file.clone()).unwrap();
        assert_eq!(s.assignments().len(), 3);
        // Steps add up, other devices and controls are nobody's business.
        s.feed("desk", &[0xb0, 7, 1, 7, 2, 7, 127, 9, 50]);
        s.feed("other", &[0xb0, 7, 1]);
        assert_eq!(s.take().unwrap(), [Event::Turned(job(), Move::Steps(2.0))]);
        s.feed("desk", &[0x90, 5, 100, 5, 0, 5, 100]);
        let undo = Event::Pressed(Job::Press(Command::Undo));
        assert_eq!(s.take().unwrap(), [undo.clone(), undo]);
        s.feed("desk", &[0xb0, 20, 127]);
        assert!(s.take().unwrap().is_empty() && s.fine);
        s.feed("desk", &[0xb0, 20, 0]);
        assert!(s.take().unwrap().is_empty() && !s.fine);

        // A control has one job.
        s.learn(Job::Scrub);
        s.feed("desk", &[0xb0, 7, 1, 7, 1]);
        s.take().unwrap();
        assert_eq!(s.assignments().len(), 3);
        s.forget(0).unwrap();
        assert_eq!(s.assignments().len(), 2);

        // Nothing overwrites a file that could not be read.
        std::fs::write(&file, "{").unwrap();
        let mut s = Surface::default();
        assert!(s.open(file.clone()).is_err());
        s.learn(job());
        s.feed("desk", &[0xb0, 7, 1, 7, 1]);
        s.take().unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"{");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_fader_says_where_it_goes() {
        let mut s = Surface::default();
        s.learn(job());
        for v in 60..65 {
            s.feed("desk", &[0xe3, 0, v]);
        }
        assert!(
            matches!(&s.take().unwrap()[..], [Event::Assigned(a)] if a.reads == Reads::Position)
        );
        // Up in two steps, then down.
        s.feed("desk", &[0xe3, 0, 70, 0, 80, 0, 75]);
        let got = s.take().unwrap();
        let moves: Vec<_> = got
            .iter()
            .map(|e| match e {
                Event::Turned(_, Move::Position { from, to }) => {
                    [from, to].map(|v| (v * 128.0).round())
                }
                e => panic!("{e:?}"),
            })
            .collect();
        assert_eq!(moves, [[64.0, 80.0], [80.0, 75.0]]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_device_is_read_as_a_file() {
        let dir = std::env::temp_dir().join(format!("crispen-midi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("midi");
        std::fs::write(&file, [0xb0, 7, 64]).unwrap();
        let s = Surface::default();
        let woken = Arc::new(Mutex::new(0));
        let count = woken.clone();
        let wake = move || *count.lock().unwrap() += 1;
        follow(&file, "desk", &s.sender, &s.devices, &wake).unwrap();
        assert_eq!(s.messages.try_recv().unwrap().raw, 64);
        assert_eq!(*woken.lock().unwrap(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
