//! Chooses one bird of each species for collages, in the ways that `PLAN.md` compares, and says what became of it.
//!
//! ```sh
//! beaker detect --json photos > birds.jsonl    # photos/000/1.jpg, photos/000/2.jpg, ...: each folder is a species
//! cargo run --release -p beaker --example choose -- birds.jsonl cutouts > chosen.jsonl
//! ```
//!
//! With `--facts`, it cuts out all birds instead, and prints what the rules look at.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::slice::from_ref;

use anyhow::Result;
use beaker::collage::missing::{self, Traces};
use beaker::collage::{arrange, cut_out, Bird, Flaw, Layout, Style};
use beaker::cutout::Cutter;
use beaker::detector;
use beaker::models::{self, Choice, Role};
use beaker::photo;
use beaker::record::Record;
use beaker::session::{Model, Options};
use beaker::watch::Watch;
use image::imageops::thumbnail;
use serde_json::{json, Value};

/// So many species are in one collage.
const TOGETHER: usize = 12;
/// How many birds of a species are tried until one is whole.
const TRIES: usize = 4;
/// A bird touches the edge of its photo if less than this fraction of the photo's longer side is between them.
const EDGE: f32 = 0.005;
/// The longest side of the pictures that the GUI keeps, and of those that it measures.
const COPIES: [u32; 2] = [1100, 220];

struct Found {
    path: PathBuf,
    size: [f32; 2],
    index: usize,
    bird: detector::Bird,
}

impl Found {
    fn id(&self) -> String {
        let name = self.path.file_stem().unwrap_or_default().to_string_lossy();
        format!("{}-{name}-{}", self.species(), self.index)
    }

    fn species(&self) -> String {
        let folder = self.path.parent().and_then(Path::file_name);
        folder.unwrap_or_default().to_string_lossy().into()
    }

    fn is_at_edge(&self) -> bool {
        let (bbox, [width, height]) = (self.bird.body.bbox, self.size);
        let room = [bbox.x1, bbox.y1, width - bbox.x2, height - bbox.y2];
        let least = EDGE * width.max(height);
        room.into_iter().any(|room| room < least)
    }

    /// What decides between the photos of a species in the GUI, if the owner has rated none of them: `merit`.
    fn merit(&self) -> (bool, Option<detector::Worth>) {
        (!self.bird.is_doubtful(), self.bird.worth())
    }
}

/// Best first.
fn by_merit(a: &Found, b: &Found) -> Ordering {
    let order = b.merit().partial_cmp(&a.merit());
    order.unwrap_or(Ordering::Equal)
}

struct Scissors {
    cutter: Cutter,
    folder: PathBuf,
    /// The small copies of the cutouts by the IDs of the birds. `None` if there is no clear outline.
    done: BTreeMap<String, Option<Bird>>,
}

impl Scissors {
    fn cut(&mut self, found: &Found) -> Result<Option<Bird>> {
        if let Some(bird) = self.done.get(&found.id()) {
            return Ok(bird.clone());
        }
        let photo = photo::read(&found.path)?;
        let cut = cut_out(&photo, from_ref(&found.bird), &self.cutter, None)?;
        let mut bird = cut.into_iter().flatten().next();
        if let Some(bird) = &bird {
            let file = self.folder.join(found.id() + ".png");
            bird.pixels.save(file)?;
        }
        for side in COPIES {
            bird = bird.and_then(|bird| at_most(bird, side));
        }
        self.done.insert(found.id(), bird.clone());
        Ok(bird)
    }
}

/// The same as `Cutout::at_most` in the GUI.
fn at_most(bird: Bird, side: u32) -> Option<Bird> {
    let (width, height) = bird.pixels.dimensions();
    let times = side as f32 / width.max(height) as f32;
    if times >= 1.0 {
        return Some(bird);
    }
    let [wide, high] = [width, height].map(|side| ((side as f32 * times) as u32).max(1));
    let (x, y) = (wide as f32 / width as f32, high as f32 / height as f32);
    let mut about = bird.about.clone();
    let parts = about.head.iter_mut().chain(&mut about.bill);
    for part in parts.chain(&mut about.eyes) {
        let area = &mut part.area;
        (area.left, area.right) = (area.left * x, area.right * x);
        (area.top, area.bottom) = (area.top * y, area.bottom * y);
    }
    Bird::new(thumbnail(&*bird.pixels, wide, high), about)
}

/// What is wrong with each bird of a collage by today's rules, in a layout where cut off birds have no place of their own.
fn flaws(birds: &[Bird]) -> Result<Vec<Option<Flaw>>> {
    let style = Style::of(Layout::Ring);
    let found = arrange(birds, [3000, 2000], &style, &|_| true)?;
    let mut flaws = vec![None; birds.len()];
    for (k, flaw) in found.left_out.into_iter().chain(found.flawed) {
        flaws[k] = Some(flaw);
    }
    Ok(flaws)
}

/// Which birds commit f6ba460 left out: of those with a flaw, the best stayed until there were six birds, or half of all.
fn left_out(flaws: &[Option<Flaw>]) -> Vec<bool> {
    let flawed = flaws.iter().enumerate();
    let mut flawed = Vec::from_iter(flawed.filter_map(|(k, flaw)| Some(((*flaw)?, k))));
    flawed.sort();
    let enough = 6.max(flaws.len().div_ceil(2)).min(flaws.len());
    let kept = enough.saturating_sub(flaws.len() - flawed.len());
    let mut is_out = vec![false; flaws.len()];
    for (_, k) in flawed.into_iter().skip(kept) {
        is_out[k] = true;
    }
    is_out
}

/// The bird that is chosen for a species.
struct Chosen {
    id: String,
    bird: Bird,
}

/// The first bird without a missing part, and the IDs of those that were tried before it.
fn first_whole(
    order: &[&Found],
    scissors: &mut Scissors,
    missing_part: fn(&Bird) -> Option<Flaw>,
) -> Result<(Option<Chosen>, Vec<String>)> {
    let mut tried = Vec::new();
    for found in order.iter().take(TRIES) {
        let id = found.id();
        match scissors.cut(found)? {
            Some(bird) if missing_part(&bird).is_none() => {
                return Ok((Some(Chosen { id, bird }), tried));
            }
            _ => tried.push(id),
        }
    }
    Ok((None, tried))
}

/// The bird of each species in a collage, and why the collage leaves it out, if it does. `is_checked` says that only birds
/// without a missing part were chosen. Then the collage looks for the other flaws, and never shows a bird without a head.
fn outcomes(chosen: &[Option<Chosen>], is_checked: bool) -> Result<Vec<Value>> {
    let mut birds = Vec::from_iter(chosen.iter().flatten().map(|chosen| chosen.bird.clone()));
    if is_checked {
        // The collage would call them cut off by today's rules, even if they are also blurred, small or without a head.
        birds.iter_mut().for_each(|bird| bird.is_cut = [false; 4]);
    }
    let flaws = flaws(&birds)?;
    let is_headless = |flaw: Option<Flaw>| is_checked && flaw == Some(Flaw::Headless);
    let others = flaws
        .iter()
        .map(|flaw| flaw.filter(|_| !is_headless(*flaw)));
    let is_out = left_out(&Vec::from_iter(others));
    let mut flaws = flaws.iter().zip(is_out);
    // `flaws` has no entry for a species without a bird.
    let mut outcome = |chosen: &Option<Chosen>| match chosen {
        Some(chosen) => {
            let (flaw, is_out) = flaws.next().expect("one for each bird");
            json!({"bird": chosen.id, "left_out": flaw.filter(|_| is_out || is_headless(*flaw))})
        }
        None => json!({"bird": null, "left_out": null}),
    };
    Ok(chosen.iter().map(&mut outcome).collect())
}

fn main() -> Result<()> {
    let mut args = Vec::from_iter(std::env::args().skip(1));
    let wants_facts = args.iter().any(|arg| arg == "--facts");
    args.retain(|arg| arg != "--facts");
    let watch = Watch::default();
    let file = models::locate(Role::Cutout, &Choice::from_env(Role::Cutout), &watch)?;
    let folder = PathBuf::from(&args[1]);
    fs::create_dir_all(&folder)?;
    let mut scissors = Scissors {
        cutter: Cutter::new(Model::open(&file, Options::default(), &watch)?)?,
        folder,
        done: BTreeMap::new(),
    };

    let mut species: BTreeMap<String, Vec<Found>> = BTreeMap::new();
    for line in fs::read_to_string(&args[0])?.lines() {
        let record: Record = serde_json::from_str(line)?;
        let size = [record.width, record.height].map(|side| side.unwrap_or(1) as f32);
        for (index, bird) in record.birds().iter().enumerate() {
            let found = Found {
                path: record.photo.clone().into(),
                size,
                index,
                bird: bird.clone(),
            };
            species.entry(found.species()).or_default().push(found);
        }
    }
    if wants_facts {
        for found in species.values().flatten() {
            println!("{}", facts(found, scissors.cut(found)?.as_ref()));
        }
        return Ok(());
    }

    let species = Vec::from_iter(species);
    for (number, together) in species.chunks(TOGETHER).enumerate() {
        let [mut before, mut after, mut old_rules] = [const { Vec::new() }; 3];
        let mut lines = Vec::new();
        for (name, found) in together {
            let mut order = Vec::from_iter(found);
            order.sort_by(|a, b| by_merit(a, b));
            let best = order[0];
            let bird = scissors.cut(best)?;
            before.push(bird.map(|bird| Chosen {
                id: best.id(),
                bird,
            }));
            // A stable sort: by merit among those that look whole, and among the others.
            order.sort_by_key(|found| found.bird.head.is_none() || found.is_at_edge());
            let (chosen, tried) = first_whole(&order, &mut scissors, missing::missing_part)?;
            after.push(chosen);
            let (chosen, old_tried) =
                first_whole(&order, &mut scissors, |bird| bird.missing_part())?;
            old_rules.push(chosen);
            let order = Vec::from_iter(order.iter().map(|found| found.id()));
            lines.push(json!({
                "species": name, "collage": number, "order": order, "tried": tried, "old_tried": old_tried,
            }));
        }
        let ways = [("before", before, false), ("after", after, true)];
        for (way, chosen, is_checked) in ways.into_iter().chain([("old_rules", old_rules, true)]) {
            for (line, outcome) in lines.iter_mut().zip(outcomes(&chosen, is_checked)?) {
                line[way] = outcome;
            }
        }
        for line in lines {
            println!("{line}");
        }
    }
    // What the sheets for the judges need.
    for found in species.iter().flat_map(|(_, found)| found) {
        if let Some(bird) = scissors.done.get(&found.id()) {
            println!("{}", facts(found, bird.as_ref()));
        }
    }
    Ok(())
}

fn facts(found: &Found, bird: Option<&Bird>) -> Value {
    let bbox = found.bird.body.bbox;
    let mut facts = json!({
        "id": found.id(),
        "photo": found.path,
        "size": found.size,
        "box": [bbox.x1, bbox.y1, bbox.x2, bbox.y2],
        "confidence": found.bird.body.confidence,
        "is_at_edge": found.is_at_edge(),
        "has_head": found.bird.head.is_some(),
        "is_clear": bird.is_some(),
    });
    if let Some(bird) = bird {
        let Traces { cut, largest, gaps } = Traces::of(bird);
        facts["cut"] = cut.into();
        facts["largest"] = largest.into();
        facts["gaps"] = gaps.into();
        facts["old_rules"] = json!(bird.missing_part());
        facts["new_rules"] = json!(missing::missing_part(bird));
    }
    facts
}
