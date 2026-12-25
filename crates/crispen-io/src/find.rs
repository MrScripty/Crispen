//! Finding media below a folder.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::media::VIDEO;
use crate::still::extension;
use crate::{IoError, file_error};

const STILLS: [&str; 13] = [
    "exr", "dpx", "tif", "tiff", "png", "jpg", "jpeg", "dng", "hdr", "heic", "heif", "hif", "avif",
];
const MAX_ENTRIES: usize = 200_000;
const MAX_DEPTH: usize = 12;

/// Whether a file's name is that of media.
pub fn is_media(path: &Path) -> bool {
    let ext = extension(path);
    VIDEO.contains(&ext.as_str()) || ext == "braw" || STILLS.contains(&ext.as_str())
}

/// Media files below `folder`. Numbered stills appear once, as a pattern such
/// as `shot.####.exr`. Links are not followed.
pub fn find_media(folder: &Path) -> Result<Vec<PathBuf>, IoError> {
    let mut found = Vec::new();
    let mut numbered: BTreeMap<PathBuf, (usize, PathBuf)> = BTreeMap::new();
    let mut folders = vec![(folder.to_owned(), 0)];
    let mut seen = 0;
    while let Some((folder, depth)) = folders.pop() {
        let entries = match std::fs::read_dir(&folder) {
            Ok(e) => e,
            Err(e) if depth == 0 => return Err(file_error(&folder, e)),
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            seen += 1;
            if seen > MAX_ENTRIES {
                let e = std::io::Error::other("too many files; choose a folder further down");
                return Err(file_error(&folder, e));
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if kind.is_dir() {
                if depth < MAX_DEPTH {
                    folders.push((path, depth + 1));
                }
                continue;
            }
            let ext = extension(&path);
            if !kind.is_file() {
                continue;
            } else if VIDEO.contains(&ext.as_str()) || ext == "braw" {
                found.push(path);
            } else if STILLS.contains(&ext.as_str()) {
                match numbers_hidden(&path) {
                    Some(p) => numbered.entry(p).or_insert((0, path)).0 += 1,
                    None => found.push(path),
                }
            }
        }
    }
    let one = |(pattern, (count, file))| if count > 1 { pattern } else { file };
    found.extend(numbered.into_iter().map(one));
    found.sort();
    Ok(found)
}

/// `a/shot.0012.exr` as `a/shot.####.exr`.
fn numbers_hidden(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let stem = &name[..name.rfind('.')?];
    let kept = stem.trim_end_matches(|c: char| c.is_ascii_digit());
    let digits = stem.len() - kept.len();
    let hashes = "#".repeat(digits);
    (digits >= 3).then(|| path.with_file_name(format!("{kept}{hashes}{}", &name[stem.len()..])))
}
