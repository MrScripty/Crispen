//! Final Cut Pro's two XML formats, which most editing programs write: `xmeml`
//! (Final Cut Pro 7, Premiere Pro) and `fcpxml` (Final Cut Pro, DaVinci Resolve).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use roxmltree::{Document, Node, ParsingOptions};

use super::{Between, Edit, Item, Shot, Source, flatten, track};

/// Clips inside clips; real edits go two or three deep.
const MAX_DEPTH: usize = 32;

pub fn parse(text: &str) -> Result<Edit, String> {
    let options = ParsingOptions {
        // Both formats start with a document type. External files are never read.
        allow_dtd: true,
        ..ParsingOptions::default()
    };
    let doc = Document::parse_with_options(text, options).map_err(|e| e.to_string())?;
    let root = doc.root_element();
    match root.tag_name().name() {
        "xmeml" => xmeml(root),
        "fcpxml" => fcpxml(root),
        other => Err(format!("\"{other}\" is no kind of edit that can be read")),
    }
}

fn child<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.has_tag_name(name))
}

fn text<'a>(n: Node<'a, '_>, name: &str) -> Option<&'a str> {
    Some(child(n, name)?.text()?.trim())
}

/// A `file:` address as a path. The part after the last slash is what counts
/// when the media has moved.
pub(super) fn local_path(address: &str) -> PathBuf {
    let rest = address.strip_prefix("file://").unwrap_or(address);
    let rest = &rest[rest.find('/').unwrap_or(0)..];
    let mut bytes = Vec::with_capacity(rest.len());
    let mut left = rest.as_bytes();
    while let Some((&b, after)) = left.split_first() {
        let code = after.get(..2).and_then(|h| std::str::from_utf8(h).ok());
        match code.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(v) if b == b'%' => {
                bytes.push(v);
                left = &after[2..];
            }
            _ => {
                bytes.push(b);
                left = after;
            }
        }
    }
    PathBuf::from(String::from_utf8_lossy(&bytes).into_owned())
}

pub(super) fn file_name(path: &std::path::Path) -> Option<String> {
    Some(path.file_name()?.to_string_lossy().into_owned())
}

pub(super) fn note_others(count: usize, notes: &mut Vec<String>) {
    if count > 1 {
        notes.push(format!("the file has {count} sequences; the first is used"));
    }
}

// ── xmeml ───────────────────────────────────────────────────────────────────

fn frame_rate(n: Node) -> Option<f64> {
    let rate = child(n, "rate")?;
    let base: f64 = text(rate, "timebase")?.parse().ok()?;
    let ntsc = text(rate, "ntsc").is_some_and(|t| t.eq_ignore_ascii_case("true"));
    let fps = if ntsc { base * 1000.0 / 1001.0 } else { base };
    (fps.is_finite() && (1.0..=1000.0).contains(&fps)).then_some(fps)
}

fn whole(n: Node, name: &str) -> Option<i64> {
    let v: f64 = text(n, name)?.parse().ok()?;
    // Far beyond any edit, and safe to add up.
    (v.abs() < 1e9).then_some(v.round() as i64)
}

fn xmeml(root: Node) -> Result<Edit, String> {
    let video = |n: Node| child(child(n, "media")?, "video").map(|v| v.id());
    let sequences: Vec<Node> = root
        .descendants()
        .filter(|n| n.has_tag_name("sequence"))
        .filter(|n| !n.ancestors().skip(1).any(|a| a.has_tag_name("sequence")))
        .filter(|n| video(*n).is_some())
        .collect();
    let sequence = *sequences
        .first()
        .ok_or("it has no sequence with pictures")?;
    let mut edit = Edit::default();
    note_others(sequences.len(), &mut edit.notes);
    let fps = frame_rate(sequence).ok_or("the sequence has no frame rate")?;
    edit.fps = Some(fps);

    // A file is described where it is used first and only named later.
    let mut files: HashMap<&str, Node> = HashMap::new();
    for f in root.descendants().filter(|n| n.has_tag_name("file")) {
        if let Some(id) = f.attribute("id")
            && f.has_children()
        {
            files.entry(id).or_insert(f);
        }
    }
    let video = child(sequence, "media").and_then(|m| child(m, "video"));
    let mut tracks = Vec::new();
    for t in video.into_iter().flat_map(|v| v.children()) {
        if !t.has_tag_name("track") || text(t, "enabled").is_some_and(is_false) {
            continue;
        }
        let parts: Vec<Node> = t.children().filter(|n| n.is_element()).collect();
        let mut items = Vec::new();
        for (i, n) in parts.iter().enumerate() {
            let name = text(*n, "name").unwrap_or("unnamed");
            match n.tag_name().name() {
                "transitionitem" => {
                    let effect = child(*n, "effect").and_then(|e| text(e, "name"));
                    if let (Some(a), Some(b)) = (whole(*n, "start"), whole(*n, "end")) {
                        items.push(Item::Transition {
                            range: [a, b],
                            name: effect.unwrap_or("Cross Dissolve").into(),
                        });
                    }
                }
                "generatoritem" => edit.notes.push(format!("{name}: titles are left out")),
                "clipitem" if !text(*n, "enabled").is_some_and(is_false) => {
                    let beside = |j: Option<usize>, end: &str| {
                        let t = parts.get(j?).filter(|t| t.has_tag_name("transitionitem"))?;
                        whole(*t, end)
                    };
                    let place = |own: &str, j| {
                        // -1 stands for the far end of the transition beside it.
                        let v = whole(*n, own).filter(|v| *v >= 0);
                        v.or_else(|| beside(j, own))
                    };
                    let record = (place("start", i.checked_sub(1)), place("end", Some(i + 1)));
                    let (Some(a), Some(b)) = record else {
                        edit.notes.push(format!("{name}: its place is not given"));
                        continue;
                    };
                    match clip_item(*n, [a, b], fps, &files, &mut edit.notes) {
                        Ok(s) => items.push(Item::Shot(Box::new(s))),
                        Err(e) => edit.notes.push(format!("{name}: {e}")),
                    }
                }
                _ => {}
            }
        }
        tracks.push(track(items, &mut edit.notes));
    }
    edit.shots = flatten(tracks);
    Ok(edit)
}

fn is_false(t: &str) -> bool {
    t.eq_ignore_ascii_case("false")
}

fn clip_item(
    n: Node,
    record: [i64; 2],
    fps: f64,
    files: &HashMap<&str, Node>,
    notes: &mut Vec<String>,
) -> Result<Shot, String> {
    let file = child(n, "file").ok_or("sequences inside sequences are left out")?;
    let file = file
        .attribute("id")
        .and_then(|id| files.get(id).copied())
        .unwrap_or(file);
    let name = text(n, "name").unwrap_or("unnamed").to_owned();
    let path = text(file, "pathurl").map(local_path);
    let names = [
        path.as_deref().and_then(file_name),
        text(file, "name").map(str::to_owned),
        Some(name.clone()),
    ];
    let rate = frame_rate(n).unwrap_or(fps);
    let (Some(from), Some(to)) = (whole(n, "in"), whole(n, "out")) else {
        return Err("its part of the media is not given".into());
    };
    let [from, to] = [from, to].map(|v| v as f64 / rate);

    let mut speed = 1.0;
    let mut backwards = false;
    let mut between = Between::Nearest;
    for e in n.descendants().filter(|e| e.has_tag_name("effect")) {
        if text(e, "effectid") != Some("timeremap") {
            continue;
        }
        for p in e.children().filter(|p| p.has_tag_name("parameter")) {
            let value = text(p, "value").unwrap_or("");
            match text(p, "parameterid") {
                Some("speed") => speed = value.parse::<f64>().unwrap_or(100.0).abs() / 100.0,
                Some("reverse") => backwards = value.eq_ignore_ascii_case("true"),
                Some("frameblending") if value.eq_ignore_ascii_case("true") => {
                    between = Between::Blend;
                }
                Some("variablespeed") if value != "0" && !is_false(value) => {
                    notes.push(format!("{name}: its speed varies; here it is constant"));
                }
                _ => {}
            }
        }
    }
    if !speed.is_finite() || speed <= 0.0 {
        return Err("its speed cannot be used".into());
    }
    // In and out usually count what plays, not what is read from the media.
    let played = (record[1] - record[0]) as f64 / fps;
    let counts_played = ((to - from) - played).abs() <= 1.01 / rate;
    let mut source = match counts_played {
        true => [from * speed, to * speed],
        false => [from, to],
    };
    if backwards {
        let length = whole(file, "duration").zip(frame_rate(file).or(Some(rate)));
        let (frames, rate) = length.ok_or("it plays backwards, but its length is missing")?;
        source = source.map(|v| frames as f64 / rate - v);
    }
    Ok(Shot {
        label: name,
        names: names.into_iter().flatten().collect(),
        reel: child(file, "timecode")
            .and_then(|t| child(t, "reel"))
            .and_then(|r| text(r, "name"))
            .unwrap_or_default()
            .to_owned(),
        path,
        source: Source::Seconds(source),
        between,
        record,
        ..Shot::default()
    })
}

// ── fcpxml ──────────────────────────────────────────────────────────────────

/// Seconds, written like `1001/24000s` or `5s`.
fn seconds(value: &str) -> Option<f64> {
    let value = value.trim().strip_suffix('s')?;
    let v = match value.split_once('/') {
        Some((a, b)) => a.parse::<f64>().ok()? / b.parse::<f64>().ok()?,
        None => value.parse().ok()?,
    };
    (v.is_finite() && v.abs() < 1e8).then_some(v)
}

fn time(n: Node, name: &str) -> Option<f64> {
    seconds(n.attribute(name)?)
}

struct Story<'a, 'i> {
    fps: f64,
    assets: HashMap<&'a str, Node<'a, 'i>>,
    lanes: BTreeMap<i64, Vec<Item>>,
    notes: Vec<String>,
}

fn fcpxml(root: Node) -> Result<Edit, String> {
    let named = |kind: &'static str| {
        let all = root.descendants().filter(move |n| n.has_tag_name(kind));
        all.filter_map(|n| Some((n.attribute("id")?, n)))
    };
    let formats: HashMap<&str, Node> = named("format").collect();
    let sequences: Vec<Node> = root
        .descendants()
        .filter(|n| n.has_tag_name("sequence"))
        // Those of compound clips are media, not edits.
        .filter(|n| !n.ancestors().any(|a| a.has_tag_name("resources")))
        .collect();
    let sequence = *sequences.first().ok_or("it has no sequence")?;
    let step = sequence
        .attribute("format")
        .and_then(|f| time(*formats.get(f)?, "frameDuration"))
        .filter(|d| (0.001..=1.0).contains(d))
        .ok_or("the sequence has no frame rate")?;
    let spine = child(sequence, "spine").ok_or("the sequence is empty")?;
    let mut story = Story {
        fps: 1.0 / step,
        assets: named("asset").collect(),
        lanes: BTreeMap::new(),
        notes: Vec::new(),
    };
    note_others(sequences.len(), &mut story.notes);
    // Some programs count from zero, some from the sequence's timecode.
    let first = spine.children().find_map(|c| time(c, "offset"));
    let start = time(sequence, "tcStart").unwrap_or(0.0);
    let base = if first.is_some_and(|f| f >= start) {
        -start
    } else {
        0.0
    };
    story.walk(spine, base, 0, 0);

    let mut tracks = Vec::new();
    for (_, mut items) in story.lanes {
        items.sort_by_key(|i| match i {
            Item::Shot(s) => (s.record[0], 1),
            Item::Transition { range, .. } => (range[0], 0),
        });
        tracks.push(track(items, &mut story.notes));
    }
    Ok(Edit {
        fps: Some(story.fps),
        start: 0,
        shots: flatten(tracks),
        notes: story.notes,
    })
}

impl<'a, 'i> Story<'a, 'i> {
    fn frame(&self, seconds: f64) -> i64 {
        (seconds * self.fps).round() as i64
    }

    /// Everything in a storyline or attached to a clip. `base` is where its time
    /// zero lies in the edit.
    fn walk(&mut self, parent: Node<'a, 'i>, base: f64, lane: i64, depth: usize) {
        if depth > MAX_DEPTH {
            return;
        }
        let in_story = parent.has_tag_name("spine");
        let mut next = 0.0;
        for mut n in parent.children().filter(|n| n.is_element()) {
            let above = n.attribute("lane").and_then(|l| l.parse::<i64>().ok());
            if !in_story && above.is_none() {
                continue;
            }
            let lane = lane + above.unwrap_or(0).clamp(-1000, 1000);
            let offset = time(n, "offset").unwrap_or(next);
            if n.has_tag_name("audition") {
                // The first one is the one chosen.
                let Some(chosen) = n.children().find(|c| c.is_element()) else {
                    continue;
                };
                n = chosen;
            }
            let length = time(n, "duration");
            let at = base + offset;
            let kind = n.tag_name().name();
            if in_story && kind != "transition" {
                next = offset + length.unwrap_or(0.0);
            }
            let name = n.attribute("name").unwrap_or("unnamed");
            match kind {
                "spine" => self.walk(n, at, lane, depth + 1),
                "transition" => {
                    let end = at + length.unwrap_or(0.0);
                    let range = [self.frame(at), self.frame(end)];
                    let name = name.to_owned();
                    let items = self.lanes.entry(lane).or_default();
                    items.push(Item::Transition { range, name });
                }
                "asset-clip" | "clip" | "video" | "sync-clip" | "ref-clip" | "mc-clip"
                | "title" | "gap" => {
                    let record = [self.frame(at), self.frame(at + length.unwrap_or(0.0))];
                    let hidden = n.attribute("enabled") == Some("0")
                        || n.attribute("srcEnable") == Some("audio");
                    let own = time(n, "start").or_else(|| time(self.asset(n)?, "start"));
                    let own = own.unwrap_or(0.0);
                    if kind != "gap" && !hidden {
                        match self.shot(n, own, record) {
                            Ok(s) => {
                                let items = self.lanes.entry(lane).or_default();
                                items.push(Item::Shot(Box::new(s)));
                            }
                            // Sound attached to the picture.
                            Err(None) => {}
                            Err(Some(e)) => self.notes.push(format!("{name}: {e}")),
                        }
                    }
                    self.walk(n, at - own, lane, depth + 1);
                }
                _ => {}
            }
        }
    }

    fn asset(&self, n: Node) -> Option<Node<'a, 'i>> {
        self.assets.get(n.attribute("ref")?).copied()
    }

    /// `start` is the time inside the clip at which it begins to play.
    fn shot(
        &mut self,
        n: Node<'a, 'i>,
        start: f64,
        record: [i64; 2],
    ) -> Result<Shot, Option<&'static str>> {
        let name = n.attribute("name").unwrap_or("unnamed").to_owned();
        let end = start + (record[1] - record[0]) as f64 / self.fps;
        let mut span = [start, end];
        let mut between = Between::Nearest;
        if let Some(map) = child(n, "timeMap") {
            let points: Vec<[f64; 2]> = map
                .children()
                .filter_map(|p| Some([time(p, "time")?, time(p, "value")?]))
                .collect();
            let slope = |w: &[[f64; 2]]| (w[1][1] - w[0][1]) / (w[1][0] - w[0][0]);
            let parts = || {
                let steps = points.windows(2).filter(|w| w[1][0] > w[0][0]);
                steps.map(|w| (w, slope(w)))
            };
            let at = |t: f64| {
                let part = parts().take_while(|(w, _)| w[0][0] <= t).last();
                let (w, slope) = part.or_else(|| parts().next())?;
                Some(w[0][1] + (t - w[0][0]) * slope)
            };
            let (Some(a), Some(b)) = (at(start), at(end)) else {
                return Err(Some("its speed cannot be used"));
            };
            let even = |t: f64| at(t).is_some_and(|v| (v - (a + b) * 0.5).abs() < 1.0 / self.fps);
            if !even((start + end) * 0.5) {
                let note = "its speed varies; here it is constant";
                self.notes.push(format!("{name}: {note}"));
            }
            span = [a, b];
            between = match map.attribute("frameSampling") {
                Some("frame-blending") => Between::Blend,
                Some(s) if s.starts_with("optical-flow") => Between::Motion,
                _ => Between::Nearest,
            };
        }
        let asset = match n.tag_name().name() {
            "asset-clip" | "video" => self.asset(n),
            "clip" | "sync-clip" => {
                // The picture inside, which has a clock of its own.
                let inner = n
                    .descendants()
                    .skip(1)
                    .filter(|c| c.has_tag_name("video") || c.has_tag_name("asset-clip"))
                    .find(|c| {
                        let sides = c.ancestors().take_while(|a| *a != n);
                        !sides.clone().any(|a| a.attribute("lane").is_some())
                            && self.asset(*c).is_some()
                    });
                let Some(inner) = inner else {
                    return Err(None);
                };
                let asset = self.asset(inner);
                let own = time(inner, "start").or_else(|| time(asset?, "start"));
                let shift = own.unwrap_or(0.0) - time(inner, "offset").unwrap_or(0.0);
                span = span.map(|t| t + shift);
                asset
            }
            "title" => return Err(Some("titles are left out")),
            _ => return Err(Some("compound and multicam clips are left out")),
        };
        let asset = asset.ok_or(Some("generated pictures are left out"))?;
        if asset.attribute("hasVideo") == Some("0")
            || (asset.attribute("hasAudio") == Some("1") && asset.attribute("hasVideo").is_none())
        {
            return Err(None);
        }
        let zero = time(asset, "start").unwrap_or(0.0);
        let address = asset
            .attribute("src")
            .or_else(|| child(asset, "media-rep")?.attribute("src"));
        let path = address.map(local_path);
        let names = [
            path.as_deref().and_then(file_name),
            asset.attribute("name").map(str::to_owned),
            Some(name.clone()),
        ];
        Ok(Shot {
            label: name,
            names: names.into_iter().flatten().collect(),
            path,
            source: Source::Seconds(span.map(|t| t - zero)),
            between,
            record,
            ..Shot::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(s: &Shot, record: [i64; 2], source: [f64; 2]) {
        assert_eq!(s.record, record, "{s:?}");
        let Source::Seconds(own) = &s.source else {
            panic!("{s:?}")
        };
        let same = own.iter().zip(source).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(same, "{own:?} is not {source:?}");
    }

    #[test]
    fn final_cut_7_sequences_are_read() {
        let rate = "<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>";
        let clip = |name: &str, [a, b]: [i32; 2], [i, o]: [i32; 2], rest: &str| {
            format!(
                "<clipitem><name>{name}</name><enabled>TRUE</enabled>{rate}\
                 <start>{a}</start><end>{b}</end><in>{i}</in><out>{o}</out>{rest}</clipitem>"
            )
        };
        let file = format!(
            "<file id=\"f1\"><name>A 1.mov</name>\
             <pathurl>file://localhost/Volumes/My%20Disk/A%201.mov</pathurl>{rate}\
             <duration>1000</duration></file>"
        );
        let remap = |speed: i32, reverse: &str| {
            format!(
                "<file id=\"f1\"/><filter><effect><effectid>timeremap</effectid>\
                 <parameter><parameterid>variablespeed</parameterid><value>0</value></parameter>\
                 <parameter><parameterid>speed</parameterid><value>{speed}</value></parameter>\
                 <parameter><parameterid>reverse</parameterid><value>{reverse}</value></parameter>\
                 <parameter><parameterid>frameblending</parameterid><value>{reverse}</value></parameter>\
                 </effect></filter>"
            )
        };
        let text = format!(
            "<?xml version=\"1.0\"?><!DOCTYPE xmeml><xmeml version=\"5\"><project><children>\
             <sequence id=\"s\">{rate}<media><video><track>{}\
             <transitionitem>{rate}<start>90</start><end>110</end><effect>\
             <name>Cross Dissolve</name></effect></transitionitem>{}{}{}\
             </track><track>{}<generatoritem><name>Credits</name></generatoritem></track>\
             </video><audio><track>{}</track></audio></media></sequence></children></project></xmeml>",
            clip("a", [0, -1], [50, 160], &file),
            clip("b", [-1, 200], [0, 110], "<file id=\"f1\"/>"),
            clip("fast", [200, 250], [100, 150], &remap(200, "FALSE")),
            clip("back", [300, 350], [0, 50], &remap(100, "TRUE")),
            clip("top", [210, 220], [0, 10], "<file id=\"f1\"/>"),
            clip("sound", [0, 10], [0, 10], "<file id=\"f1\"/>"),
        );
        let e = parse(&text).unwrap();
        assert_eq!((e.fps, e.shots.len()), (Some(25.0), 6), "{e:#?}");
        assert_eq!(e.shots[0].path, Some("/Volumes/My Disk/A 1.mov".into()));
        assert_eq!(e.shots[1].names[0], "A 1.mov");
        close(&e.shots[0], [0, 90], [2.0, 5.6]);
        close(&e.shots[1], [90, 200], [0.0, 4.4]);
        assert_eq!(e.shots[1].dissolve, 20);
        close(&e.shots[2], [200, 210], [8.0, 8.8]);
        close(&e.shots[3], [210, 220], [0.0, 0.4]);
        close(&e.shots[4], [220, 250], [9.6, 12.0]);
        close(&e.shots[5], [300, 350], [40.0, 38.0]);
        assert_eq!(e.shots[2].between, Between::Nearest);
        assert_eq!(e.shots[5].between, Between::Blend);
        assert_eq!(e.notes, ["Credits: titles are left out"]);
    }

    #[test]
    fn final_cut_pro_projects_are_read() {
        let text = r#"<?xml version="1.0"?><!DOCTYPE fcpxml><fcpxml version="1.10">
          <resources>
            <format id="r1" frameDuration="1/24s"/>
            <asset id="r2" name="A001" start="3600s" duration="100s" hasVideo="1">
              <media-rep kind="original-media" src="file:///media/A001.mov"/></asset>
            <asset id="r3" name="song" src="file:///media/song.wav" hasAudio="1"/>
          </resources>
          <library><event><project><sequence format="r1" tcStart="3600s"><spine>
            <asset-clip ref="r2" name="one" offset="3600s" start="3610s" duration="5s">
              <asset-clip ref="r2" name="over" lane="1" offset="3611s" start="3650s" duration="1s"/>
              <asset-clip ref="r3" name="song" lane="-1" offset="3610s" duration="5s"/>
            </asset-clip>
            <transition name="Cross Dissolve" offset="86508/24s" duration="1s"/>
            <clip name="two" offset="3605s" start="10s" duration="4s">
              <video ref="r2" offset="0s" start="3600s" duration="100s"/></clip>
            <gap offset="3609s" duration="1s"/>
            <asset-clip ref="r2" name="fast" offset="3610s" start="0s" duration="2s">
              <timeMap frameSampling="optical-flow"><timept time="0s" value="3620s"/><timept time="10s" value="3640s"/></timeMap>
            </asset-clip>
            <title name="End" offset="3612s" duration="2s"/>
          </spine></sequence></project></event></library></fcpxml>"#;
        let e = parse(text).unwrap();
        assert_eq!((e.fps, e.shots.len()), (Some(24.0), 5), "{e:#?}");
        close(&e.shots[0], [0, 24], [10.0, 11.0]);
        close(&e.shots[1], [24, 48], [50.0, 51.0]);
        close(&e.shots[2], [48, 108], [12.0, 14.5]);
        close(&e.shots[3], [108, 216], [9.5, 14.0]);
        assert_eq!(e.shots[3].dissolve, 24);
        close(&e.shots[4], [240, 288], [20.0, 24.0]);
        assert_eq!(e.shots[4].between, Between::Motion);
        assert_eq!(e.notes, ["End: titles are left out"]);
    }

    #[test]
    fn damaged_files_are_refused() {
        for text in [
            "",
            "<xmeml>",
            "<html/>",
            "<xmeml/>",
            "<fcpxml/>",
            "<fcpxml><project><sequence format=\"x\"/></project></fcpxml>",
            "<!DOCTYPE a [<!ENTITY x SYSTEM \"file:///etc/passwd\">]><xmeml>&x;</xmeml>",
        ] {
            assert!(parse(text).is_err(), "{text}");
        }
        assert_eq!(seconds("1/0s"), None);
        assert_eq!(local_path("file:///a%"), PathBuf::from("/a%"));
    }
}
