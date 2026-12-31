//! Shared nodes: correctors of one name keep the same settings in every grade.

use std::collections::BTreeMap;
use std::sync::Arc;

use crispen_core::grade::{Corrector, NodeId};

use crate::project::{ClipId, Grade, Project, Version};

/// Where a grade is kept. Stills are left out: they record a moment.
#[derive(Clone, Copy, PartialEq)]
enum Place<'a> {
    Clip(ClipId, usize),
    Textures(ClipId, usize, u32),
    Pre(&'a str),
    Post(&'a str),
    Timeline,
}

fn grades(p: &Project) -> impl Iterator<Item = (Place<'_>, &Grade)> {
    let clips = p.clips.iter().flat_map(|c| {
        let versions = c.versions.iter().enumerate();
        versions.flat_map(move |(i, v)| {
            let textures = v.textures.iter();
            let textures = textures.map(move |(o, g)| (Place::Textures(c.id, i, *o), g));
            std::iter::once((Place::Clip(c.id, i), &v.grade)).chain(textures)
        })
    });
    let groups = p.groups.iter();
    let groups = groups.flat_map(|(n, g)| [(Place::Pre(n), &g.pre), (Place::Post(n), &g.post)]);
    clips.chain(groups).chain([(Place::Timeline, &p.timeline)])
}

fn at<'a>(p: &'a Project, place: Place) -> Option<&'a Grade> {
    let version = |id, i: usize| p.clips.iter().find(|c| c.id == id)?.versions.get(i);
    match place {
        Place::Clip(id, i) => Some(&version(id, i)?.grade),
        Place::Textures(id, i, object) => version(id, i)?.textures.get(&object),
        Place::Pre(g) => Some(&p.groups.get(g)?.pre),
        Place::Post(g) => Some(&p.groups.get(g)?.post),
        Place::Timeline => Some(&p.timeline),
    }
}

fn shared(g: &Grade) -> impl Iterator<Item = (NodeId, &str, &Corrector)> {
    let nodes = g.graph.nodes.iter();
    nodes.filter_map(|n| Some((n.id, n.shared.as_deref()?, n.corrector()?)))
}

pub(crate) fn names(p: &Project) -> Vec<String> {
    let mut names: Vec<String> = grades(p)
        .flat_map(|(_, g)| shared(g).map(|(_, name, _)| name.to_owned()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// `from` with what belongs to one shot alone taken from `own`: the selected
/// object, the paths of tracked windows and measured light.
fn adapted(from: &Corrector, own: &Corrector) -> Corrector {
    let mut c = from.clone();
    c.object = own.object.clone();
    (c.steady.from, c.steady.stops) = (own.steady.from, own.steady.stops.clone());
    for (i, w) in c.windows.iter_mut().enumerate() {
        w.track = own.windows.get(i).map_or(Vec::new(), |o| o.track.clone());
    }
    c
}

/// Bring all shared nodes of a name in line. The one that was just edited wins;
/// a node that joins takes over what the others have.
pub(crate) fn spread(p: &mut Project, before: Option<&Project>) {
    let mut settings: BTreeMap<String, (u8, Corrector)> = BTreeMap::new();
    for (place, g) in grades(p) {
        let mut old = None;
        for (id, name, c) in shared(g) {
            let old = *old.get_or_insert_with(|| before.and_then(|b| at(b, place)));
            let was = old.and_then(|g| shared(g).find(|(i, n, _)| (*i, *n) == (id, name)));
            let rank = match was {
                Some((_, _, w)) if adapted(c, w) != *w => 2,
                Some(_) => 1,
                None => 0,
            };
            if settings.get(name).is_none_or(|(r, _)| rank > *r) {
                settings.insert(name.to_owned(), (rank, c.clone()));
            }
        }
    }
    if settings.is_empty() {
        return;
    }
    let differs = |g: &Grade| {
        shared(g).any(|(_, name, c)| settings.get(name).is_some_and(|(_, s)| adapted(s, c) != *c))
    };
    let align = |g: &mut Grade| {
        for n in &mut g.graph.nodes {
            let Some((_, s)) = n.shared.as_ref().and_then(|name| settings.get(name)) else {
                continue;
            };
            if let Some(c) = n.corrector_mut() {
                *c = adapted(s, c);
            }
        }
    };
    for c in &mut p.clips {
        // Undo steps share clips that did not change.
        if c.versions.iter().flat_map(Version::grades).any(differs) {
            let c = Arc::make_mut(c);
            let grades = c.versions.iter_mut().flat_map(Version::grades_mut);
            grades.for_each(align);
        }
    }
    p.groups.values_mut().for_each(|g| {
        align(&mut g.pre);
        align(&mut g.post);
    });
    align(&mut p.timeline);
}
