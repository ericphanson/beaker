//! The outline and the bones of a bird on its photo, from its cutout. In a browser, the worker makes them, because the page does
//! not need the whole cutout.

use std::path::PathBuf;

use egui::{pos2, vec2, Pos2, Rect};
use serde::{Deserialize, Serialize};

use crate::bones::{Bone, Bones};
use crate::collage::cutouts::{Cut, Cutout, Skeleton};
use crate::collection::{Collection, Item};

/// Closed lines around a bird and its holes, in widths of the photo.
pub type Lines = Vec<Vec<[f32; 2]>>;

/// What a cutout tells about a bird.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Traced {
    pub lines: Lines,
    /// Nothing if nobody has asked for them, or why there are none.
    pub bones: Option<Result<Bones, String>>,
}

/// Notes an answer about a bird in the list of those that are still wanted. The outline can come before the bones, and until
/// those are there, the bird stays in the list.
pub fn note(cuts: &mut Vec<Cut>, number: u32, traced: &Result<Traced, String>) {
    let lacks_bones = traced.as_ref().is_ok_and(|traced| traced.bones.is_none());
    cuts.retain(|cut| cut.number != number || cut.with_joints && lacks_bones);
}

impl Traced {
    /// `joints` is nothing if nobody has asked for the bones. `width` is that of the photo.
    pub fn of(cutout: &Cutout, joints: Option<Skeleton>, width: u32) -> Self {
        let small = cutout.at_most(SIDE);
        let lines = lines(&small);
        let bones = |joints| match joints {
            Some(joints) => Bones::of(small.with_joints(joints, width)),
            None => Bones::default(),
        };
        Self {
            lines,
            bones: joints.map(|joints| joints.map(bones)),
        }
    }

    pub fn bones(&self) -> &[Bone] {
        let bones = self.bones.as_ref().and_then(|bones| bones.as_ref().ok());
        bones.map_or(&[], |bones| &bones.all)
    }

    /// How long the bird is, in widths of the photo.
    pub fn length(&self) -> f32 {
        let all = self.lines.iter().flatten().map(|at| Pos2::from(*at));
        let all = all.fold(Rect::NOTHING, |all, at| all.union(Rect::from_pos(at)));
        all.size().max_elem()
    }
}

/// The number of pixels from side to side in which an outline is traced. That is enough for a bird as large as a screen.
pub const SIDE: u32 = 480;
/// Specks and holes with a smaller area are left out, in such pixels.
const SPECK: f32 = 16.0;
/// How far a line may be from the true one, in such pixels.
const OFF: f32 = 0.35;
/// The numbers of other cutouts are smaller than this, see `Cut`.
const FIRST: u32 = 1 << 31;

/// The bird of a photo. A new analysis may put another one in its place, which has another box.
#[derive(Debug, Clone, PartialEq)]
struct Key {
    path: PathBuf,
    bird: usize,
    area: [f32; 4],
}

impl Key {
    fn of(collection: &Collection, item: Item) -> Option<Self> {
        let photo = &collection.photos[item.photo];
        let bbox = photo.birds().get(item.bird?)?.body.bbox;
        Some(Self {
            path: photo.source.path.clone(),
            bird: item.bird?,
            area: [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
        })
    }
}

/// The outlines that are known, and those that are being made.
#[derive(Default)]
pub struct Outlines {
    /// The number of a cutout is the position here, after `FIRST`.
    all: Vec<Entry>,
}

struct Entry {
    key: Key,
    traced: Option<Result<Traced, String>>,
    /// Whether the answer that is on its way has the bones. Nothing if none is.
    asked: Option<bool>,
}

impl Entry {
    fn is_missing(&self, with_bones: bool) -> bool {
        match &self.traced {
            Some(Ok(traced)) => with_bones && traced.bones.is_none(),
            Some(Err(_)) => false,
            None => true,
        }
    }
}

impl Outlines {
    /// Whether a cutout is for an outline, and not for a collage.
    pub fn is_own(number: u32) -> bool {
        number >= FIRST
    }

    fn position(&mut self, key: Key) -> usize {
        let known = self.all.iter().position(|entry| entry.key == key);
        known.unwrap_or_else(|| {
            self.all.push(Entry {
                key,
                traced: None,
                asked: None,
            });
            self.all.len() - 1
        })
    }

    /// The birds of a photo to cut out, that of `item` first, if that isn't happening yet. They take the place of those
    /// that were asked for before.
    pub fn ask(&mut self, collection: &Collection, item: Item, with_bones: bool) -> Vec<Cut> {
        let photo = &collection.photos[item.photo];
        let others = (0..photo.birds().len()).filter(|bird| Some(*bird) != item.bird);
        let birds = Vec::from_iter(item.bird.into_iter().chain(others));
        let (mut cuts, mut is_new) = (Vec::new(), false);
        for bird in birds {
            let own = Item::bird(item.photo, bird);
            let (Some(key), Some([width, _])) = (Key::of(collection, own), photo.size()) else {
                continue;
            };
            let position = self.position(key);
            let entry = &self.all[position];
            if entry.is_missing(with_bones) {
                is_new |= entry.asked.is_none_or(|has_bones| with_bones && !has_bones);
                cuts.push(Cut {
                    number: FIRST + position as u32,
                    path: photo.source.path.clone(),
                    width,
                    index: bird,
                    bird: photo.birds()[bird].clone(),
                    habitat: photo.record.habitat.map(|habitat| habitat.name),
                    with_round: false,
                    has_round: false,
                    has_cutout: false,
                    with_joints: with_bones,
                });
            }
        }
        if !is_new {
            return Vec::new();
        }
        self.end(None);
        for cut in &cuts {
            self.all[(cut.number - FIRST) as usize].asked = Some(with_bones);
        }
        cuts
    }

    /// Takes an answer of `work::cut`.
    pub fn put(&mut self, number: u32, traced: Result<Traced, String>) {
        if let Some(entry) = self.all.get_mut((number - FIRST) as usize) {
            match (&mut entry.traced, traced) {
                // Without bones, it still has an outline.
                (Some(Ok(old)), Err(problem)) => old.bones = Some(Err(problem)),
                (old, new) => *old = Some(new),
            }
            // An earlier question can be answered in between.
            let waits = entry.asked == Some(true) && entry.is_missing(true);
            entry.asked = entry.asked.filter(|_| waits);
        }
    }

    /// No more cutouts come. Those that are missing have this problem, or can be asked for again.
    pub fn end(&mut self, problem: Option<&str>) {
        for entry in &mut self.all {
            let (Some(_), Some(problem)) = (entry.asked.take(), problem) else {
                continue;
            };
            match &mut entry.traced {
                Some(Ok(traced)) => traced.bones = Some(Err(problem.into())),
                traced => *traced = Some(Err(problem.into())),
            }
        }
    }

    /// So that birds with a problem are asked for again.
    pub fn forget_problems(&mut self) {
        for entry in &mut self.all {
            match &mut entry.traced {
                Some(Ok(traced)) if matches!(traced.bones, Some(Err(_))) => traced.bones = None,
                Some(Err(_)) => entry.traced = None,
                _ => {}
            }
        }
    }

    /// The outline and the bones of a bird, or why it has none. `None` as long as nobody knows.
    pub fn get(&self, collection: &Collection, item: Item) -> Option<&Result<Traced, String>> {
        let key = Key::of(collection, item)?;
        let entry = self.all.iter().find(|entry| entry.key == key)?;
        entry.traced.as_ref()
    }
}

fn lines(cutout: &Cutout) -> Lines {
    let Some(part) = cutout.about.part else {
        return Vec::new();
    };
    let small = &cutout.pixels;
    let (wide, high) = small.dimensions();
    let cover = |x: i32, y: i32| {
        let pixel = small.get_pixel_checked(u32::try_from(x).ok()?, u32::try_from(y).ok()?);
        pixel.map(|pixel| f32::from(pixel.0[3]) / 255.0)
    };
    let loops = loops([wide, high], |x, y| cover(x, y).unwrap_or(0.0));
    let scale = part.size().x / wide as f32;
    let in_photo = |at: Pos2| [part.left + at.x * scale, part.top + at.y * scale];
    let lines = loops.into_iter().filter(|line| area(line).abs() >= SPECK);
    let lines = lines.map(|line| few(&line).into_iter().map(in_photo).collect());
    lines.collect()
}

/// The closed lines on which a picture of this size covers half of each pixel, in pixels.
fn loops([width, height]: [u32; 2], cover: impl Fn(i32, i32) -> f32) -> Vec<Vec<Pos2>> {
    /// For the gap between the middle of a pixel and that of the one at its right, or of the one below it: the next gap
    /// through which the line goes.
    const NONE: u32 = u32::MAX;
    let columns = width as i32 + 2;
    let number = |(x, y, is_down): (i32, i32, bool)| {
        2 * ((y + 1) * columns + x + 1) as u32 + u32::from(is_down)
    };
    let mut next = vec![NONE; 2 * (columns * (height as i32 + 2)) as usize];
    for y in -1..height as i32 {
        for x in -1..width as i32 {
            let corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)];
            let is_in = corners.map(|(x, y)| cover(x, y) >= 0.5);
            let sides = [
                (x, y, false),
                (x + 1, y, true),
                (x, y + 1, false),
                (x, y, true),
            ];
            let crosses =
                |k: usize, leaves: bool| is_in[k] == leaves && is_in[(k + 1) % 4] != leaves;
            for from in (0..4).filter(|k| crosses(*k, true)) {
                let to = (1..4)
                    .map(|by| (from + by) % 4)
                    .find(|k| crosses(*k, false));
                next[number(sides[from]) as usize] = to.map_or(NONE, |to| number(sides[to]));
            }
        }
    }
    let at = |gap: u32| {
        let (cell, is_down) = ((gap / 2) as i32, gap % 2 == 1);
        let (x, y) = (cell % columns - 1, cell / columns - 1);
        let (right, down) = if is_down { (0, 1) } else { (1, 0) };
        let [one, other] = [cover(x, y), cover(x + right, y + down)];
        let share = (0.5 - one) / (other - one);
        // The cover of a pixel is that at its middle.
        pos2(x as f32 + 0.5, y as f32 + 0.5) + vec2(right as f32, down as f32) * share
    };
    let mut loops = Vec::new();
    for first in 0..next.len() {
        let (mut line, mut gap) = (Vec::new(), first as u32);
        loop {
            let to = std::mem::replace(&mut next[gap as usize], NONE);
            if to == NONE {
                break;
            }
            line.push(at(gap));
            gap = to;
        }
        if !line.is_empty() {
            loops.push(line);
        }
    }
    loops
}

fn area(line: &[Pos2]) -> f32 {
    let ends = line.iter().zip(line.iter().cycle().skip(1));
    ends.map(|(a, b)| a.x * b.y - b.x * a.y).sum::<f32>() / 2.0
}

/// A closed line with fewer points, which is not farther than `OFF` from the true one.
fn few(line: &[Pos2]) -> Vec<Pos2> {
    fn between(line: &[Pos2], few: &mut Vec<Pos2>) {
        let (Some(&first), Some(&last)) = (line.first(), line.last()) else {
            return;
        };
        let along = last - first;
        let off = |at: &Pos2| {
            let share = (*at - first).dot(along) / along.length_sq().max(1e-6);
            at.distance(first + along * share.clamp(0.0, 1.0))
        };
        let offs = line.iter().map(off).enumerate();
        let farthest = offs.max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, _)) = farthest.filter(|(_, off)| *off > OFF) {
            between(&line[..=k], few);
            between(&line[k..], few);
        } else {
            few.push(first);
        }
    }
    let (half, mut simple) = (line.len() / 2, Vec::new());
    between(&line[..=half], &mut simple);
    let rest = Vec::from_iter(line[half..].iter().chain(line.first()).copied());
    between(&rest, &mut simple);
    simple
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examples;

    /// How much of a pixel a ring covers that has a hole.
    fn ring(x: i32, y: i32) -> f32 {
        let away = vec2(x as f32 - 39.5, y as f32 - 29.5).length();
        (20.5 - away).clamp(0.0, 1.0) * (away - 9.5).clamp(0.0, 1.0)
    }

    #[test]
    fn a_ring_has_two_outlines() {
        let all = loops([80, 60], ring);
        assert_eq!(all.len(), 2);
        let middle = pos2(40.0, 30.0);
        for (line, radius) in all.iter().zip([20.0, 10.0]) {
            let simple = few(line);
            assert!(simple.len() < line.len() / 2 && simple.len() > 8);
            for at in line {
                assert!((at.distance(middle) - radius).abs() < 0.2, "{at}");
            }
            let round = std::f32::consts::PI * radius * radius;
            assert!((area(line).abs() / round - 1.0).abs() < 0.02);
            assert!((area(&simple).abs() / round - 1.0).abs() < 0.05);
        }
        assert!(area(&all[0]) * area(&all[1]) < 0.0);
    }

    #[test]
    fn a_shape_can_touch_the_edge_and_itself() {
        // All of a picture, and two pixels that touch at a corner
        let all = loops([5, 4], |x, y| {
            f32::from((0..5).contains(&x) && (0..4).contains(&y))
        });
        assert_eq!(all.len(), 1);
        let two = loops([4, 4], |x, y| {
            f32::from((x, y) == (1, 1) || (x, y) == (2, 2))
        });
        assert_eq!(
            two.iter()
                .map(|line| area(line) > 0.0)
                .filter(|is| *is)
                .count(),
            two.len()
        );
    }

    #[test]
    fn the_outline_of_an_example_is_in_its_box() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cutouts");
        for (file, part, bird) in examples::birds() {
            let bytes = std::fs::read(folder.join(file)).unwrap();
            let cutout = Cutout::stored(&bytes, part, 1400, &bird).unwrap();
            let lines = Traced::of(&cutout, None, 1400).lines;
            let most = lines.iter().map(Vec::len).sum::<usize>();
            assert!((20..3000).contains(&most), "{file}: {most} points");
            let all = Rect::from_points(&Vec::from_iter(
                lines.iter().flatten().map(|at| Pos2::from(*at)),
            ));
            let bbox = bird.body.bbox;
            let sides = [
                (all.left(), bbox.x1),
                (all.top(), bbox.y1),
                (all.right(), bbox.x2),
                (all.bottom(), bbox.y2),
            ];
            let size = (bbox.x2 - bbox.x1).max(bbox.y2 - bbox.y1);
            for (side, expected) in sides {
                let off = (1400.0 * side - expected).abs() / size;
                assert!(off < 0.12, "{file}: {off}");
            }
        }
    }
}
