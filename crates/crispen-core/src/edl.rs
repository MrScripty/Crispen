//! CMX 3600 edit decision lists: which part of which recording plays when.

use crate::cdl::Cdl;

/// One shot of an edit.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Event {
    pub number: String,
    pub reel: String,
    /// Timecodes of the first frame used and of the one after the last.
    pub source: [String; 2],
    pub record: [String; 2],
    /// From `FROM CLIP NAME` and `SOURCE FILE` comments.
    pub clip_name: Option<String>,
    pub file: Option<String>,
    pub cdl: Option<Cdl>,
    /// What leads into the shot, `D` for a dissolve or `W` for a wipe, and its
    /// length in frames.
    pub transition: Option<(char, u32)>,
    /// Frames of the dissolve to black after the shot.
    pub fade_out: u32,
    /// Frames a second at which the source plays, if it is not its own rate.
    pub speed: Option<f32>,
    /// Timecode in the edit, color and text of `LOC` comments.
    pub markers: Vec<[String; 3]>,
}

/// Frames since midnight. `fps` is the true rate; timecode counts the rounded
/// one, and `;` marks numbering that skips to keep up with the clock.
pub fn frames_at(timecode: &str, fps: f64) -> Option<u32> {
    let base = fps.round() as u32;
    let drop = timecode.contains([';', ',']) && base.is_multiple_of(30);
    let mut parts = timecode.trim().split([':', ';', '.', ',']);
    let mut next = || -> Option<u32> { parts.next()?.parse().ok() };
    let (h, m, s, f) = (next()?, next()?, next()?, next()?);
    if parts.next().is_some() || base == 0 || h > 99 || m > 59 || s > 59 || f >= base {
        return None;
    }
    let minutes = h * 60 + m;
    let skipped = if drop {
        base / 15 * (minutes - minutes / 10)
    } else {
        0
    };
    Some(((minutes * 60 + s) * base + f) - skipped)
}

/// The reverse of [`frames_at`]; `drop` asks for numbers that keep up with the
/// clock.
pub fn timecode(frames: u32, fps: f64, drop: bool) -> Option<String> {
    let base = fps.round() as u32;
    let drop = drop && base > 0 && base.is_multiple_of(30);
    let mut n = frames;
    if drop {
        let skip = base / 15;
        let (tens, rest) = (n / (base * 600 - skip * 9), n % (base * 600 - skip * 9));
        n += skip * 9 * tens + skip * (rest.saturating_sub(skip) / (base * 60 - skip));
    }
    let s = n.checked_div(base)?;
    let mark = if drop { ';' } else { ':' };
    let (h, m) = (s / 3600 % 24, s / 60 % 60);
    Some(format!("{h:02}:{m:02}:{:02}{mark}{:02}", s % 60, n % base))
}

fn is_timecode(word: &str) -> bool {
    word.len() >= 11 && word.split([':', ';', '.', ',']).count() == 4
}

/// The picture events in the order of the list. Sound, black and the empty
/// first half of a transition are left out.
pub fn parse(text: &str) -> Vec<Event> {
    let mut events: Vec<(Event, String)> = Vec::new();
    // Comments belong to the event above them, unless that one is left out.
    let mut open = false;
    for line in text.lines() {
        let line = line.trim();
        let words: Vec<&str> = line.split_whitespace().collect();
        let codes = words.iter().rev().take_while(|w| is_timecode(w)).count();
        if codes >= 4 && words.len() >= 7 && words[0].bytes().all(|b| b.is_ascii_alphanumeric()) {
            let [a, b, c, d] = [4, 3, 2, 1].map(|i| words[words.len() - i].to_owned());
            let (number, reel, track) = (words[0], words[1], words[2].to_uppercase());
            let seen = track.contains('V') || track == "B";
            let black = reel.eq_ignore_ascii_case("BL");
            let kind = words[3].to_uppercase().chars().next();
            let transition = kind
                .filter(|k| *k != 'C')
                .map(|k| (k, words[4].parse().unwrap_or(0)));
            open = seen && a != b && !black;
            if let (true, Some((_, n)), Some((last, _))) =
                (seen && black, transition, events.last_mut())
            {
                last.fade_out = n;
            }
            if open {
                let event = Event {
                    number: number.into(),
                    reel: reel.into(),
                    source: [a, b],
                    record: [c, d],
                    transition,
                    ..Event::default()
                };
                events.push((event, String::new()));
            }
            continue;
        }
        let Some((event, notes)) = events.last_mut().filter(|_| open) else {
            continue;
        };
        if words.first() == Some(&"M2") {
            event.speed = words.get(2).and_then(|w| w.parse().ok());
            continue;
        }
        let comment = line.trim_start_matches(['*', ' ']);
        let after = |label: &str| {
            let head = comment.get(..label.len())?;
            let rest = comment[label.len()..].trim_start_matches([':', ' ', '\t']);
            (head.eq_ignore_ascii_case(label) && !rest.is_empty()).then(|| rest.to_owned())
        };
        if let Some(name) = after("FROM CLIP NAME") {
            event.clip_name = Some(name);
        } else if event.transition.is_some() && after("TO CLIP NAME").is_some() {
            event.clip_name = after("TO CLIP NAME");
        } else if let Some(file) = after("SOURCE FILE") {
            event.file = Some(file);
        } else if let Some(place) = after("LOC") {
            let mut parts = place.splitn(2, char::is_whitespace);
            let at = parts.next().unwrap_or_default();
            let rest = parts.next().unwrap_or_default().trim();
            let (color, note) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            if is_timecode(at) {
                event
                    .markers
                    .push([at, color, note.trim()].map(str::to_owned));
            }
        } else if comment.contains("ASC_S") {
            notes.push_str(comment);
            notes.push('\n');
        }
    }
    let finish = |(mut event, notes): (Event, String)| {
        event.cdl = Cdl::parse(&notes).ok().and_then(|c| c.into_iter().next());
        event
    };
    events.into_iter().map(finish).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timecode_counts_frames() {
        assert_eq!(frames_at("01:00:00:00", 24.0), Some(86_400));
        assert_eq!(frames_at("00:00:01:05", 23.976), Some(29));
        // Drop-frame numbering skips two numbers a minute, not every tenth.
        assert_eq!(frames_at("00:01:00;02", 29.97), Some(1800));
        assert_eq!(frames_at("00:10:00;00", 29.97), Some(17_982));
        assert_eq!(frames_at("01:00:00;00", 59.94), Some(215_784));
        for (fps, drop) in [(23.976, false), (25.0, false), (29.97, true), (59.94, true)] {
            for n in (0..400_000)
                .step_by(37)
                .chain(1795..1805)
                .chain(17_975..17_990)
            {
                let text = timecode(n, fps, drop).unwrap();
                assert_eq!(frames_at(&text, fps), Some(n), "{text} at {fps}");
            }
        }
        for wrong in [
            "",
            "1:2",
            "00:00:00:24",
            "00:61:00:00",
            "a:b:c:d",
            "1:2:3:4:5",
        ] {
            assert_eq!(frames_at(wrong, 24.0), None, "{wrong}");
        }
    }

    #[test]
    fn events_carry_names_colors_and_warnings() {
        let text = "TITLE: Reel 1\nFCM: NON-DROP FRAME\n\n\
            001  A002C001 V     C        02:22:19:11 02:22:21:11 01:00:00:00 01:00:02:00\n\
            * FROM CLIP NAME: A002_C001.braw\n\
            * ASC_SOP (1.1 1.0 0.9)(0.01 0 -0.01)(1 1 1)\n* ASC_SAT 0.8\n\
            * LOC: 01:00:01:00 RED     sky too bright\n* LOC: 01:00:01:12 GREEN\n\
            002  A002C001 A     C        02:22:19:11 02:22:21:11 01:00:00:00 01:00:02:00\n\
            * FROM CLIP NAME: sound.wav\n\
            003  A002C001 V     C        02:22:21:11 02:22:21:11 01:00:02:00 01:00:02:00\n\
            003  B001C004 V     D    024 10:00:00:00 10:00:04:00 01:00:02:00 01:00:06:00\n\
            * FROM CLIP NAME: A002_C001.braw\n* TO CLIP NAME: B001_C004.mov\n\
            M2   B001C004       048.0                10:00:00:00\n\
            004  BL       V     D    012 00:00:00:00 00:00:01:00 01:00:06:00 01:00:07:00\n";
        let e = parse(text);
        assert_eq!(e.len(), 2, "{e:?}");
        assert_eq!(e[0].clip_name.as_deref(), Some("A002_C001.braw"));
        assert_eq!(e[0].source, ["02:22:19:11", "02:22:21:11"]);
        let places = [
            ["01:00:01:00", "RED", "sky too bright"],
            ["01:00:01:12", "GREEN", ""],
        ];
        assert_eq!(e[0].markers, places);
        let cdl = e[0].cdl.as_ref().unwrap();
        assert_eq!((cdl.slope[0], cdl.saturation), (1.1, 0.8));
        assert_eq!((e[0].transition, e[1].transition), (None, Some(('D', 24))));
        assert_eq!((e[0].fade_out, e[1].fade_out), (0, 12));
        assert_eq!(e[1].clip_name.as_deref(), Some("B001_C004.mov"));
        assert_eq!(e[1].speed, Some(48.0));
        assert!(parse("not an edit list\nat all").is_empty());
    }
}
