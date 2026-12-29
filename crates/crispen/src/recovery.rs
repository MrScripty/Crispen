//! Copies of unsaved work, for when a program ends without being asked to: after a
//! crash, a power cut, or when the system stops it.
//!
//! Every program keeps a folder of its own with a file that it holds locked. The system
//! lets go of the lock however the program ends, so a folder that can be locked was left
//! behind.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::Session;

/// Copies are at least this far apart, and take up at most this share of the time.
const APART: Duration = Duration::from_secs(10);
const SHARE: u32 = 20;

const LOCK: &str = "lock";
const COPY: &str = "copy.crispen";
/// Names the file that the project was last saved to.
const ABOUT: &str = "about.json";

/// Keeps a copy of a session's unsaved work up to date.
pub struct Keeper {
    parent: PathBuf,
    folder: PathBuf,
    _lock: File,
    /// The revision that the newest copy has.
    kept: Option<u64>,
    writing: Option<JoinHandle<io::Result<Duration>>>,
    next: Option<Instant>,
    /// What this session went on from. Gone once there is a copy of its own.
    before: Vec<Lost>,
}

/// Work that a program left behind. No other program is offered it meanwhile.
pub struct Lost {
    folder: PathBuf,
    _lock: File,
    /// The file it was last saved to.
    pub saved_as: Option<PathBuf>,
    pub when: SystemTime,
}

impl Lost {
    pub(crate) fn copy(&self) -> PathBuf {
        self.folder.join(COPY)
    }

    /// Delete it.
    pub fn discard(self) {
        remove(&self.folder);
    }
}

/// The per-user folder for copies.
pub fn recovery_folder() -> PathBuf {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let state = var("XDG_STATE_HOME")
        .or_else(|| var("LOCALAPPDATA"))
        .map(PathBuf::from)
        .or_else(|| var("HOME").map(|h| PathBuf::from(h).join(".local/state")));
    state.unwrap_or_default().join("crispen/recovery")
}

fn remove(folder: &Path) {
    // Only what belongs there, and then the folder if it is empty.
    for f in [COPY, ABOUT, LOCK] {
        let _ = fs::remove_file(folder.join(f));
    }
    if let Err(e) = fs::remove_dir(folder) {
        tracing::warn!("could not remove {}: {e}", folder.display());
    }
}

impl Keeper {
    /// Keep copies in a new folder inside `parent`, usually [`recovery_folder`].
    pub fn new(parent: &Path) -> io::Result<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let name = format!(
            "{}-{}",
            std::process::id(),
            now.unwrap_or_default().as_nanos()
        );
        let folder = parent.join(name);
        fs::create_dir_all(&folder)?;
        let lock = File::create(folder.join(LOCK))?;
        lock.try_lock()?;
        Ok(Self {
            parent: parent.to_owned(),
            folder,
            _lock: lock,
            kept: None,
            writing: None,
            next: None,
            before: Vec::new(),
        })
    }

    /// What programs that have ended left behind, newest first.
    pub fn lost(&self) -> Vec<Lost> {
        let Ok(entries) = fs::read_dir(&self.parent) else {
            return Vec::new();
        };
        let mut lost: Vec<Lost> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| *p != self.folder)
            .filter_map(|folder| {
                let lock = File::open(folder.join(LOCK)).ok()?;
                lock.try_lock().ok()?;
                let Ok(copy) = fs::metadata(folder.join(COPY)) else {
                    // It had nothing unsaved.
                    remove(&folder);
                    return None;
                };
                let about = fs::read(folder.join(ABOUT)).ok();
                Some(Lost {
                    saved_as: about.and_then(|a| serde_json::from_slice(&a).ok()?),
                    when: copy.modified().unwrap_or(UNIX_EPOCH),
                    _lock: lock,
                    folder,
                })
            })
            .collect();
        lost.sort_by_key(|l| std::cmp::Reverse(l.when));
        lost
    }

    /// `session` has recovered this. It is deleted once it is saved or copied again.
    pub fn went_on_from(&mut self, lost: Lost) {
        self.before.push(lost);
    }

    /// Write a copy if one is due. Call this after changes, and again after the time
    /// it returns.
    pub fn keep(&mut self, session: &Session) -> Option<Duration> {
        if self.writing.as_ref().is_some_and(|w| w.is_finished()) {
            self.finish();
        }
        if self.writing.is_some() {
            return Some(Duration::from_millis(200));
        }
        if !session.is_modified() {
            if self.kept.take().is_some() {
                let _ = fs::remove_file(self.folder.join(COPY));
            }
            self.forget();
            return None;
        }
        let revision = session.revision();
        if self.kept == Some(revision) {
            return None;
        }
        if let Some(wait) = self
            .next
            .and_then(|n| n.checked_duration_since(Instant::now()))
        {
            return Some(wait);
        }
        let (copy, folder) = (session.copy(), self.folder.clone());
        let saved_as = session.path().map(Path::to_owned);
        self.kept = Some(revision);
        self.next = Some(Instant::now() + APART);
        self.writing = Some(std::thread::spawn(move || {
            let start = Instant::now();
            fs::write(folder.join(ABOUT), serde_json::to_vec(&saved_as)?)?;
            copy.write(&folder.join(COPY)).map_err(io::Error::other)?;
            Ok(start.elapsed())
        }));
        Some(Duration::from_millis(200))
    }

    /// Wait for the copy that is being written.
    fn finish(&mut self) {
        let Some(writing) = self.writing.take() else {
            return;
        };
        match writing.join() {
            Ok(Ok(took)) => {
                self.next = Some(Instant::now() + APART.max(took * SHARE));
                self.forget();
            }
            Ok(Err(e)) => tracing::warn!("could not keep a copy of unsaved work: {e}"),
            Err(_) => tracing::warn!("could not keep a copy of unsaved work"),
        }
    }

    fn forget(&mut self) {
        self.before.drain(..).for_each(Lost::discard);
    }

    /// Delete the copy, because the user has saved or does not want to.
    pub fn close(mut self) {
        self.finish();
        self.forget();
        remove(&self.folder);
    }
}

#[cfg(test)]
mod tests {
    use crispen_core::color::Transfer;

    use super::*;
    use crate::Engine;

    fn wait(k: &mut Keeper, s: &Session) {
        k.next = None;
        k.keep(s);
        k.finish();
    }

    #[test]
    fn unsaved_work_survives_and_saved_work_leaves_nothing() {
        let dir = std::env::temp_dir().join(format!("crispen-recovery-{}", std::process::id()));
        let kept = dir.join("recovery");
        let file = dir.join("film.crispen");
        fs::create_dir_all(&kept).unwrap();
        let mut s = Session::with_engine(Engine::on_cpu());
        let mut k = Keeper::new(&kept).unwrap();
        assert!(k.keep(&s).is_none(), "nothing to keep");
        s.save(&file).unwrap();
        s.edit(None, |p| {
            p.color.output.space.transfer = Transfer::Pq;
            Ok(())
        })
        .unwrap();
        wait(&mut k, &s);
        assert!(s.is_modified(), "a copy is not a save");
        assert_eq!(s.path(), Some(&*file));

        // Another program does not take it while this one runs.
        let mut other = Keeper::new(&kept).unwrap();
        assert!(other.lost().is_empty());
        drop((k, s));
        let mut lost = other.lost();
        assert_eq!(lost.len(), 1);
        assert_eq!(lost[0].saved_as.as_deref(), Some(&*file));
        let third = Keeper::new(&kept).unwrap();
        assert!(third.lost().is_empty(), "offered once at a time");

        let mut s = Session::with_engine(Engine::on_cpu());
        let lost = lost.remove(0);
        s.recover(&lost).unwrap();
        assert_eq!(s.project().color.output.space.transfer, Transfer::Pq);
        assert!(s.is_modified());
        assert_eq!(s.path(), Some(&*file));
        let old = lost.folder.clone();
        other.went_on_from(lost);
        assert!(old.exists());
        wait(&mut other, &s);
        assert!(!old.exists() && other.folder.join(COPY).exists());
        s.save(&file).unwrap();
        other.keep(&s);
        assert!(!other.folder.join(COPY).exists());
        other.close();
        third.close();
        assert_eq!(fs::read_dir(&kept).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }
}
