//! AAF, which Avid Media Composer writes, and other editing programs too.
//!
//! The file is a tree of objects, each a folder in a compound file. A stream
//! called `properties` holds an object's numbered values. References to other
//! objects go by folder name, or by an id where the object has one.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read as _};
use std::path::{Path, PathBuf};

use super::xml::{file_name, local_path, note_others};
use super::{Edit, Item, Shot, Source, flatten, track};

/// Objects inside objects, and media made from other media.
const MAX_DEPTH: usize = 32;

/// The first bytes of a compound file.
const MAGIC: [u8; 8] = [0xd0, 0xcf, 0x11, 0xe0, 0xa1, 0xb1, 0x1a, 0xe1];

/// Third group of the class ids `0d010101-0101-xxxx-060e-2b3402060101`.
mod class {
    pub const ESSENCE_GROUP: u16 = 0x0500;
    pub const FILLER: u16 = 0x0900;
    pub const OPERATION_GROUP: u16 = 0x0a00;
    pub const NESTED_SCOPE: u16 = 0x0b00;
    pub const SCOPE_REFERENCE: u16 = 0x0d00;
    pub const SELECTOR: u16 = 0x0e00;
    pub const SEQUENCE: u16 = 0x0f00;
    pub const SOURCE_CLIP: u16 = 0x1100;
    pub const TRANSITION: u16 = 0x1700;
    pub const COMPOSITION: u16 = 0x3500;
    pub const MASTER: u16 = 0x3600;
    pub const SOURCE: u16 = 0x3700;
}

mod property {
    pub const DATA_DEFINITION: u16 = 0x0201;
    pub const LENGTH: u16 = 0x0202;
    pub const CHOICES: u16 = 0x0501;
    pub const INPUTS: u16 = 0x0b02;
    pub const PARAMETERS: u16 = 0x0b03;
    pub const SCOPE_SLOTS: u16 = 0x0c01;
    pub const SELECTED: u16 = 0x0f01;
    pub const COMPONENTS: u16 = 0x1001;
    pub const SOURCE_ID: u16 = 0x1101;
    pub const SOURCE_SLOT: u16 = 0x1102;
    pub const START: u16 = 0x1201;
    pub const MOBS: u16 = 0x1901;
    pub const LOCATORS: u16 = 0x2f01;
    pub const CONTENT: u16 = 0x3b03;
    pub const URL: u16 = 0x4001;
    pub const NAME: u16 = 0x4402;
    pub const SLOTS: u16 = 0x4403;
    pub const DESCRIPTOR: u16 = 0x4701;
    pub const SLOT_ID: u16 = 0x4801;
    pub const SEGMENT: u16 = 0x4803;
    pub const EDIT_RATE: u16 = 0x4b01;
    pub const ORIGIN: u16 = 0x4b02;
    pub const PARAMETER: u16 = 0x4c01;
    pub const VALUE: u16 = 0x4d01;
}

/// How ids are stored: the first three groups backwards.
const PICTURE: [[u8; 16]; 2] = [
    [2, 2, 3, 1, 0, 1, 0, 0, 6, 0x0e, 0x2b, 0x34, 4, 1, 1, 1],
    [
        0xe1, 0x8c, 0x3c, 0x6f, 0xef, 0x6c, 0xd2, 0x11, 0x80, 0x7d, 0, 0x60, 8, 0x14, 0x3e, 0x6f,
    ],
];
const SPEED_RATIO: [u8; 16] = [
    0x80, 0x9a, 0x55, 0x72, 0xd7, 0x24, 0xd3, 0x11, 0x8a, 0x50, 0, 0x50, 4, 0x0e, 0xf7, 0xd2,
];

pub fn is_aaf(bytes: &[u8]) -> bool {
    bytes.starts_with(&MAGIC)
}

struct Object {
    path: PathBuf,
    class: u16,
    /// How each value is stored, and its bytes.
    values: HashMap<u16, (u16, Vec<u8>)>,
}

impl Object {
    fn bytes(&self, id: u16) -> Option<&[u8]> {
        Some(&self.values.get(&id)?.1)
    }

    fn integer(&self, id: u16) -> Option<i64> {
        let b = self.bytes(id)?;
        match b.len() {
            4 => Some(u32::from_le_bytes(b.try_into().ok()?) as i64),
            8 => Some(i64::from_le_bytes(b.try_into().ok()?)),
            _ => None,
        }
    }

    fn text(&self, id: u16) -> Option<String> {
        self.bytes(id).map(text)
    }

    /// Edit units a second.
    fn rate(&self) -> Option<f64> {
        let r = ratio(self.bytes(property::EDIT_RATE)?)?;
        (0.01..=1e6).contains(&r).then_some(r)
    }

    fn is_picture(&self) -> bool {
        let id = self.bytes(property::DATA_DEFINITION);
        id.is_some_and(|b| PICTURE.iter().any(|p| b.ends_with(p)))
    }
}

fn text(bytes: &[u8]) -> String {
    let units = bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]));
    let units: Vec<u16> = units.take_while(|u| *u != 0).collect();
    String::from_utf16_lossy(&units)
}

fn ratio(b: &[u8]) -> Option<f64> {
    let b: &[u8; 8] = b.try_into().ok()?;
    let part = |i: usize| i32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as f64;
    let v = part(0) / part(4);
    v.is_finite().then_some(v)
}

struct File<'a> {
    file: cfb::CompoundFile<Cursor<&'a [u8]>>,
    /// Where the media descriptions ("mobs") are, by id.
    mobs: HashMap<Vec<u8>, PathBuf>,
}

/// Media that a shot leads to.
#[derive(Default)]
struct Found {
    names: Vec<String>,
    reel: String,
    path: Option<PathBuf>,
    /// Seconds since the start of the first file on the way.
    at: Option<f64>,
}

impl File<'_> {
    fn stream(&mut self, path: &Path) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        let mut s = self.file.open_stream(path).ok()?;
        s.read_to_end(&mut bytes).ok()?;
        Some(bytes)
    }

    fn object(&mut self, path: PathBuf) -> Option<Object> {
        let class = self.file.entry(&path).ok()?.clsid().as_fields().2;
        let b = self.stream(&path.join("properties"))?;
        let word = |i: usize| Some(u16::from_le_bytes([*b.get(i)?, *b.get(i + 1)?]));
        let count = word(2)? as usize;
        let mut at = 4 + count * 6;
        let mut values = HashMap::new();
        for i in 0..count {
            let [id, form, size] = [0, 2, 4].map(|k| word(4 + i * 6 + k));
            let end = at + size? as usize;
            values.insert(id?, (form?, b.get(at..end)?.to_vec()));
            at = end;
        }
        Some(Object {
            path,
            class,
            values,
        })
    }

    /// The object, or list of objects, that belongs to another one.
    fn children(&mut self, o: &Object, id: u16) -> Vec<Object> {
        let Some((form, name)) = o.values.get(&id) else {
            return Vec::new();
        };
        let name = text(name);
        if *form == 0x22 {
            return self.object(o.path.join(name)).into_iter().collect();
        }
        let paths = self.list(o, *form, &name);
        let objects = paths.into_iter().filter_map(|(_, p)| self.object(p));
        objects.collect()
    }

    fn child(&mut self, o: &Object, id: u16) -> Option<Object> {
        self.children(o, id).into_iter().next()
    }

    /// Ids, if the list has them, and places of its objects.
    fn list(&mut self, o: &Object, form: u16, name: &str) -> Vec<(Vec<u8>, PathBuf)> {
        let index = self.stream(&o.path.join(format!("{name} index")));
        let b = index.unwrap_or_default();
        // A set also has a number of users and an id for each object.
        let (head, size) = match form {
            0x3a => (15, 8 + b.get(14).copied().unwrap_or(0) as usize),
            _ => (12, 4),
        };
        let entries = b.get(head..).unwrap_or_default().chunks_exact(size);
        let entry = |e: &[u8]| {
            let key = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
            let id = e.get(8..).unwrap_or_default().to_vec();
            (id, o.path.join(format!("{name}{{{key:x}}}")))
        };
        entries.map(entry).collect()
    }

    /// Follow a piece of media at `t` seconds down to the files it is made of.
    fn follow(&mut self, segment: &Object, rate: f64, t: f64, depth: usize, found: &mut Found) {
        if depth > MAX_DEPTH {
            return;
        }
        let inner = match segment.class {
            class::SELECTOR => self.child(segment, property::SELECTED),
            class::ESSENCE_GROUP => self.child(segment, property::CHOICES),
            class::OPERATION_GROUP => self.child(segment, property::INPUTS),
            class::SEQUENCE => {
                let mut start = 0.0;
                let parts = self.children(segment, property::COMPONENTS);
                for part in parts {
                    let length = part.integer(property::LENGTH).unwrap_or(0) as f64 / rate;
                    if t < start + length - 0.5 / rate {
                        return self.follow(&part, rate, t - start, depth + 1, found);
                    }
                    start += length;
                }
                None
            }
            class::SOURCE_CLIP => {
                let t = t + segment.integer(property::START).unwrap_or(0) as f64 / rate;
                return self.media(segment, t, depth + 1, found);
            }
            _ => None,
        };
        if let Some(inner) = inner {
            self.follow(&inner, rate, t, depth + 1, found);
        }
    }

    fn media(&mut self, clip: &Object, t: f64, depth: usize, found: &mut Found) {
        let path = clip
            .bytes(property::SOURCE_ID)
            .and_then(|id| self.mobs.get(id).cloned());
        let Some(mob) = path.and_then(|p| self.object(p)) else {
            return;
        };
        let name = mob.text(property::NAME).filter(|n| !n.is_empty());
        let slot = clip.integer(property::SOURCE_SLOT);
        let slot = self
            .children(&mob, property::SLOTS)
            .into_iter()
            .find(|s| s.integer(property::SLOT_ID) == slot);
        let rate = slot.as_ref().and_then(Object::rate);
        let origin = slot.as_ref().and_then(|s| s.integer(property::ORIGIN));
        let t = t + origin.unwrap_or(0) as f64 / rate.unwrap_or(1.0);
        if mob.class == class::SOURCE {
            let descriptor = self.child(&mob, property::DESCRIPTOR);
            let places = descriptor.map(|d| self.children(&d, property::LOCATORS));
            for place in places.unwrap_or_default() {
                let Some(url) = place.text(property::URL) else {
                    continue;
                };
                let path = local_path(&url);
                found.names.extend(file_name(&path));
                found.path.get_or_insert(path);
            }
            found.at.get_or_insert(t);
            // The last one is the tape or the card.
            found.reel = name.clone().unwrap_or_default();
        }
        found.names.extend(name);
        if let (Some(slot), Some(rate)) = (slot, rate)
            && let Some(segment) = self.child(&slot, property::SEGMENT)
        {
            self.follow(&segment, rate, t, depth + 1, found);
        }
    }

    /// The speed an effect gives its input, if it is an effect of that kind.
    fn speed(&mut self, effect: &Object) -> Option<f64> {
        let parameters = self.children(effect, property::PARAMETERS);
        let speed = parameters
            .iter()
            .find(|p| p.bytes(property::PARAMETER) == Some(&SPEED_RATIO))?;
        // Byte order and type come before the value.
        ratio(speed.bytes(property::VALUE)?.get(17..)?)
    }

    fn shot(
        &mut self,
        part: &Object,
        rate: f64,
        record: [i64; 2],
        notes: &mut Vec<String>,
    ) -> Option<Shot> {
        let length = part.integer(property::LENGTH)? as f64 / rate;
        let mut speed = 1.0;
        let mut effect = false;
        let mut segment = None;
        // Look through effects and choices to the clip itself.
        for _ in 0..MAX_DEPTH {
            let now = segment.as_ref().unwrap_or(part);
            let next = match now.class {
                class::SOURCE_CLIP => break,
                class::OPERATION_GROUP => {
                    match self.speed(now) {
                        Some(s) if s != 0.0 => speed *= s,
                        _ => effect = true,
                    }
                    self.child(now, property::INPUTS)
                }
                class::SELECTOR => self.child(now, property::SELECTED),
                class::ESSENCE_GROUP => self.child(now, property::CHOICES),
                class::NESTED_SCOPE => self.children(now, property::SCOPE_SLOTS).pop(),
                class::SEQUENCE => {
                    let parts = self.children(now, property::COMPONENTS);
                    let empty = [class::FILLER, class::SCOPE_REFERENCE];
                    parts.into_iter().find(|p| !empty.contains(&p.class))
                }
                _ => return None,
            };
            segment = Some(next?);
        }
        let clip = segment.as_ref().unwrap_or(part);
        if clip.class != class::SOURCE_CLIP {
            return None;
        }
        let id = clip.bytes(property::SOURCE_ID)?;
        if id.iter().all(|b| *b == 0) {
            return None;
        }
        let place = format!("frame {}", record[0]);
        let Some(mob) = self.mobs.get(id).cloned().and_then(|p| self.object(p)) else {
            notes.push(format!("{place}: its media is not described in the file"));
            return None;
        };
        let label = mob
            .text(property::NAME)
            .filter(|n| !n.is_empty())
            .unwrap_or(place);
        if mob.class == class::COMPOSITION {
            notes.push(format!("{label}: sequences inside sequences are left out"));
            return None;
        }
        if effect {
            notes.push(format!("{label}: an effect is left out"));
        }
        let mut found = Found::default();
        self.follow(clip, rate, 0.0, 0, &mut found);
        let start = found.at.unwrap_or(0.0);
        let end = start + length * speed.abs();
        Some(Shot {
            label,
            names: found.names,
            reel: found.reel,
            path: found.path,
            source: Source::Seconds(if speed < 0.0 {
                [end, start]
            } else {
                [start, end]
            }),
            record,
            ..Shot::default()
        })
    }
}

pub fn parse(bytes: &[u8]) -> Result<Edit, String> {
    let file = cfb::CompoundFile::open(Cursor::new(bytes)).map_err(|e| e.to_string())?;
    let mut file = File {
        file,
        mobs: HashMap::new(),
    };
    let root = file.object("/".into()).ok_or("it is no AAF file")?;
    // The root has two objects, the header and a description of the format.
    let ids: Vec<u16> = root.values.keys().copied().collect();
    let header = ids.into_iter().find_map(|id| {
        let o = file.child(&root, id)?;
        o.values.contains_key(&property::CONTENT).then_some(o)
    });
    let content = header.and_then(|h| file.child(&h, property::CONTENT));
    let content = content.ok_or("it is no AAF file")?;
    let (form, name) = content.values.get(&property::MOBS).ok_or("it is empty")?;
    let listed = file.list(&content, *form, &text(name));
    file.mobs = listed.iter().cloned().collect();

    let mut sequences = Vec::new();
    let mut inside = HashSet::new();
    for (id, path) in listed {
        let Some(mob) = file.object(path) else {
            continue;
        };
        if mob.class == class::MASTER || mob.class == class::SOURCE {
            continue;
        }
        let mut slots = Vec::new();
        for slot in file.children(&mob, property::SLOTS) {
            let segment = file.child(&slot, property::SEGMENT);
            if let (Some(rate), Some(s)) = (slot.rate(), segment.filter(Object::is_picture)) {
                slots.push((rate, s));
            }
        }
        for (_, s) in &slots {
            let parts = file.children(s, property::COMPONENTS);
            let used = parts.iter().filter_map(|p| p.bytes(property::SOURCE_ID));
            inside.extend(used.map(<[u8]>::to_vec));
        }
        if mob.class == class::COMPOSITION && !slots.is_empty() {
            sequences.push((id, slots));
        }
    }
    sequences.retain(|(id, _)| !inside.contains(id));
    let mut edit = Edit::default();
    note_others(sequences.len(), &mut edit.notes);
    let (_, slots) = sequences
        .into_iter()
        .next()
        .ok_or("it has no sequence with pictures")?;
    let fps = slots[0].0;
    edit.fps = Some(fps);

    let mut tracks = Vec::new();
    for (rate, segment) in slots {
        let parts = match segment.class {
            class::SEQUENCE => file.children(&segment, property::COMPONENTS),
            _ => vec![segment],
        };
        let mut items = Vec::new();
        let mut at = 0i64;
        for part in parts {
            // Far beyond any edit, and safe to add up.
            let length = part.integer(property::LENGTH).unwrap_or(0);
            let length = length.clamp(0, 1 << 40);
            let frame = |n: i64| (n as f64 / rate * fps).round() as i64;
            if part.class == class::TRANSITION {
                // It lies on the end of one shot and the start of the next.
                let range = [frame(at - length), frame(at)];
                let name = "Dissolve".into();
                items.push(Item::Transition { range, name });
                at -= length;
                continue;
            }
            let record = [frame(at), frame(at + length)];
            at = at.saturating_add(length);
            if let Some(shot) = file.shot(&part, rate, record, &mut edit.notes) {
                items.push(Item::Shot(shot));
            }
        }
        tracks.push(track(items, &mut edit.notes));
    }
    edit.shots = flatten(tracks);
    Ok(edit)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Written by another program; see `cut_aaf.py` beside it.
    fn sample() -> Vec<u8> {
        let mut bytes = Vec::new();
        let packed = include_bytes!("../../tests/data/cut.aaf.gz").as_slice();
        let mut file = flate2::read::GzDecoder::new(packed);
        file.read_to_end(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn sequences_are_read() {
        let e = parse(&sample()).unwrap();
        assert_eq!((e.fps, e.notes.len()), (Some(24.0), 0), "{e:#?}");
        let shots: Vec<_> = e
            .shots
            .iter()
            .map(|s| {
                let Source::Seconds(at) = &s.source else {
                    panic!("{s:?}")
                };
                (&*s.label, s.record, at.map(|v| (v * 24.0).round() as i64))
            })
            .collect();
        let want = [
            ("one", [0, 30], [10, 40]),
            ("two", [30, 40], [0, 10]),
            ("one", [40, 90], [50, 100]),
            ("two", [90, 150], [100, 160]),
            ("one", [160, 180], [200, 240]),
            ("one", [180, 200], [220, 200]),
        ];
        assert_eq!(shots, want);
        assert_eq!((e.shots[3].dissolve, e.shots[2].fade_out), (20, 0));
        let one = &e.shots[0];
        assert_eq!(one.reel, "ONE_TAPE");
        assert_eq!(one.path, Some("/media/My Disk/one.mov".into()));
        assert!(one.names.contains(&"one.mov".to_owned()));
    }

    #[test]
    fn damaged_files_do_no_harm() {
        let good = sample();
        assert!(is_aaf(&good) && !is_aaf(b"TITLE: x"));
        assert!(parse(&good[..600]).is_err() && parse(&MAGIC).is_err());
        // Any answer will do, as long as there is one.
        for i in 0..600 {
            let mut bad = good.clone();
            for k in 0..8 {
                let at = (i * 7919 + k * 104_729) % bad.len();
                bad[at] = bad[at].wrapping_mul(31).wrapping_add(k as u8 + 1);
            }
            let _ = parse(&bad);
        }
    }
}
