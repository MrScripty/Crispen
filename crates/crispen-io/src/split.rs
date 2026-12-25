//! Encodes a video in several sessions of a card at once, since cards have more
//! than one encoder. Groups of frames go to each in turn. Every group starts with
//! a key frame and refers to no other, so the results only have to be put in
//! order.

use std::io::Write;
use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};
use std::thread::JoinHandle;

use crispen_core::spare;

use crate::hdr;
use crate::nvenc::Session;

pub(crate) const LANES: usize = 3;

/// Frames waiting for one session take about this many bytes at most.
const WAITING: usize = 400 << 20;

/// Frames in a group. A whole one has to fit in what may wait, or the sessions
/// would take turns instead of working at once.
pub(crate) fn group(frame_bytes: usize) -> usize {
    (WAITING / frame_bytes.max(1)).clamp(8, 24)
}

struct Lane {
    frames: Option<SyncSender<Vec<u8>>>,
    thread: Option<JoinHandle<Result<(), String>>>,
}

pub(crate) struct Split {
    lanes: Vec<Lane>,
    /// Tells whether everything was written.
    joiner: Option<JoinHandle<bool>>,
    group: usize,
    sent: usize,
    problem: Option<String>,
}

impl Split {
    /// Encoded frames go to `out` in order.
    /// Each group's first frame gets `message`, a unit of an HEVC stream.
    pub fn start(
        sessions: Vec<Session>,
        group: usize,
        message: Option<Vec<u8>>,
        out: impl Write + Send + 'static,
    ) -> Self {
        let mut lanes = Vec::new();
        let mut coded = Vec::new();
        for mut session in sessions {
            let (frames, waiting) = sync_channel::<Vec<u8>>(group);
            // Never full: an encoder must not wait for the other ones.
            let (done, results) = channel();
            coded.push(results);
            let thread = std::thread::spawn(move || {
                for frame in waiting {
                    let result = session.encode(&frame)?;
                    spare::give(frame);
                    if result.is_some_and(|r| done.send(r).is_err()) {
                        // Whoever writes the file knows why it stopped.
                        return Ok(());
                    }
                }
                while let Some(result) = session.next()? {
                    if done.send(result).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            lanes.push(Lane {
                frames: Some(frames),
                thread: Some(thread),
            });
        }
        Self {
            lanes,
            joiner: Some(std::thread::spawn(move || {
                join(&coded, group, message.as_deref(), out)
            })),
            group,
            sent: 0,
            problem: None,
        }
    }

    /// False once frames are no longer taken.
    pub fn send(&mut self, frame: Vec<u8>) -> bool {
        let lane = self.sent / self.group % self.lanes.len();
        self.sent += 1;
        let frames = &self.lanes[lane].frames;
        frames.as_ref().is_some_and(|f| f.send(frame).is_ok())
    }

    /// Wait until all frames are encoded and joined.
    pub fn finish(&mut self) -> bool {
        // All inputs end first, so the sessions finish at the same time.
        for lane in &mut self.lanes {
            lane.frames = None;
        }
        for thread in self.lanes.iter_mut().filter_map(|l| l.thread.take()) {
            let result = thread.join();
            let result = result.unwrap_or_else(|_| Err("an encoder stopped working".into()));
            if let Err(problem) = result {
                self.problem.get_or_insert(problem);
            }
        }
        let joined = self.joiner.take().is_none_or(|j| j.join().unwrap_or(false));
        joined && self.problem.is_none()
    }

    /// Why encoding failed, if it did. Ends it.
    pub fn message(&mut self) -> Option<String> {
        self.finish();
        self.problem.take()
    }
}

impl Drop for Split {
    fn drop(&mut self) {
        self.finish();
    }
}

fn join(
    lanes: &[Receiver<Vec<u8>>],
    group: usize,
    message: Option<&[u8]>,
    mut out: impl Write,
) -> bool {
    for lane in lanes.iter().cycle() {
        for i in 0..group {
            let frame = lane.recv().map(|f| match message {
                Some(m) if i == 0 => hdr::insert(&f, m),
                _ => f,
            });
            match frame {
                Ok(frame) if out.write_all(&frame).is_ok() => {}
                Ok(_) => return false,
                // The end. A session that failed tells so itself.
                Err(_) => return true,
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_joined_in_the_order_of_the_frames() {
        let (senders, lanes): (Vec<_>, Vec<_>) = (0..3).map(|_| channel()).unzip();
        for frame in 0..19_u8 {
            senders[usize::from(frame) / 4 % 3]
                .send(vec![frame])
                .unwrap();
        }
        drop(senders);
        let mut out = Vec::new();
        assert!(join(&lanes, 4, None, &mut out));
        assert_eq!(out, (0..19).collect::<Vec<u8>>());
    }
}
