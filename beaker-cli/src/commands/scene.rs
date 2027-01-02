//! Scenes: what `beaker animate` and `beaker collage --layout scene` have in common.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::iter::repeat_n;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use beaker::animation::scene::air::Air;
use beaker::animation::scene::paint::skin;
use beaker::animation::scene::{self, Choice, Painter, Plot, Stage};
use beaker::animation::{Lively, Scene, Skin, SECONDS};
use beaker::collage::{bough, credit, Bird, Credit, Decoration, Point, Sizes};
use beaker::detector::whole;
use beaker::models::{self, Role};
use beaker::photo::{self, name_of, Photo};
use beaker::record::Record;
use beaker::series::{rank, Rules, Shot};
use beaker::surfaces::Finder;
use image::{RgbImage, RgbaImage};
use rayon::prelude::*;
use serde_json::Value;

use super::cast::{Cast, Scissors, Told};
use super::plan::Named;
use crate::cli::{Background, Decorations, General};
use crate::progress;

/// The canvas for which birds are cut out, whatever the size of the picture or the film. The edges of a larger cutout are a bit
/// different, and a scene depends on them, so the same birds would be in other places otherwise.
pub const SHARP: [u32; 2] = [3000, 2000];

/// The meshes of all birds.
pub fn skins(birds: &[Bird]) -> Arc<[Skin]> {
    Vec::from_par_iter(birds.par_iter().map(skin)).into()
}

/// A bird as scenes need it: without pieces beside it, which would hang in the air, and without a name if nobody wants names,
/// because the input may have some from `beaker identify`.
pub fn tidy(bird: Bird, has_names: bool) -> Bird {
    let mut bird = bird.without_loose_pieces();
    bird.about.names = bird.about.names.filter(|_| has_names);
    bird
}

/// The names of beaker's pictures in which scenes can be.
pub fn sceneries() -> String {
    Vec::from_iter(Stage::sceneries().map(|scenery| scenery.name())).join(", ")
}

/// What has been chosen about the place of a scene.
pub struct Wanted<'a> {
    pub background: &'a Background,
    /// The plants in front.
    pub decorations: Option<&'a Decorations>,
    /// The canvas on which the scene is planned.
    pub size: [u32; 2],
    pub seed: u64,
    pub sizes: Sizes,
    /// At most this many birds.
    pub most: usize,
}

/// A scene with these birds if somebody has chosen nothing else. `set` is somebody's own photo as the background.
pub fn choice(cast: &Cast, set: Option<&Set>, wanted: &Wanted) -> Choice {
    let birds = &cast.birds;
    let stage = match (set, wanted.background) {
        (Some(set), _) => Some(set.stage.clone()),
        (None, Background::Scenery(scenery)) => Some(Stage::of(*scenery)),
        _ => None,
    };
    let series = series_of(&cast.photos);
    let mut first = HashMap::new();
    let shots = cast.photos.iter().zip(&series).enumerate();
    let shots = shots.flat_map(|(number, (told, &series))| {
        // Crops of one photo show different birds of it.
        let photo = *first.entry(whole(&told.record.photo)).or_insert(number);
        repeat_n(scene::Shot { photo, series }, told.birds.len())
    });
    let shots = Vec::from_iter(shots);
    let own = set.and_then(|set| {
        let background = set.photo.path.canonicalize().ok()?;
        let is_it = |photo: &Told| {
            let path = Path::new(&photo.record.photo).canonicalize();
            path.is_ok_and(|path| path == background)
        };
        Some(series[cast.photos.iter().position(is_it)?])
    });
    // Other photos of the same series show the same birds.
    let there = (0..birds.len()).filter(|&bird| Some(shots[bird].series) == own);
    let plants = match wanted.decorations {
        None => Vec::new(),
        Some(Decorations::These(these)) => these.clone(),
        Some(Decorations::Auto) if stage.as_ref().is_some_and(|stage| !stage.suits_plants()) => {
            log::warn!(
                "no plants, because the background is a photo; --decorations NAMES puts them there"
            );
            Vec::new()
        }
        Some(Decorations::Auto) => vec![bough::suiting(&Vec::from_iter(birds), wanted.seed)],
    };
    let [width, height] = wanted.size.map(|side| side as f32);
    Choice {
        stage,
        size: wanted.size,
        seconds: SECONDS,
        seed: wanted.seed,
        lively: Lively::default(),
        wind: 1.0,
        wishes: BTreeMap::new(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        plot: Plot::default(),
        light: 1.0,
        most: wanted.most,
        expected: 0,
        coming: Vec::new(),
        squeeze: false,
        sizes: wanted.sizes,
        there: there.collect(),
        wanted: Vec::new(),
        plants: bough::stand(&plants, Point::new(width, height), wanted.seed),
        shots,
        keys: cast.keys(&Named::new()),
    }
}

/// A scene with everything that is needed to draw it.
pub struct Ready {
    pub scene: Arc<Scene>,
    pub skins: Arc<[Skin]>,
    /// The whole picture of the stage, and its file if it is one of beaker's.
    pub picture: RgbImage,
    pub file: Option<Vec<u8>>,
    /// The cutouts of the birds in it.
    pub own: Vec<Option<RgbaImage>>,
    pub air: Option<Air>,
    pub plants: Vec<Bird>,
    /// Where the picture of the stage comes from. `None` for a collage without a picture.
    pub from: Option<Credit>,
}

impl Ready {
    pub fn new(scene: Scene, skins: Arc<[Skin]>, set: Option<Set>) -> Result<Self> {
        let (picture, own, from, file) = match set {
            Some(Set { photo, own, .. }) => {
                let credit = Credit::of(credit::Role::Background, name_of(&photo.path));
                (photo.pixels, own, credit, None)
            }
            None => {
                let scenery = scene.stage.scenery.context("the picture is missing")?;
                let picture = image::load_from_memory(scenery.file())?.into_rgb8();
                let file = Some(scenery.file().to_vec());
                (picture, Vec::new(), scenery.credit(), file)
            }
        };
        let map = scene.stage.scenery.map(|one| one.origin().wind);
        let map = map.map(image::load_from_memory).transpose()?;
        Ok(Self {
            air: map.and_then(|map| Air::new(&scene, &map.into_rgb8())),
            plants: cutouts(decorations(&scene))?,
            scene: Arc::new(scene),
            skins,
            picture,
            file,
            own,
            from: Some(from),
        })
    }

    /// An error if no bird has a place in the scene.
    pub fn has_birds(&self) -> Result<()> {
        if !self.scene.actors.is_empty() {
            return Ok(());
        }
        let why = self.scene.left_out.iter();
        let why = BTreeSet::from_iter(why.map(|(_, why)| why.known.to_lowercase()));
        let why = Vec::from_iter(why).join(", ");
        Err(anyhow!("no bird has a place in the scene: {why}"))
    }

    /// Where everything in the scene comes from, apart from the birds.
    pub fn credits(&self) -> Vec<Credit> {
        let plants = decorations(&self.scene).map(Decoration::credit);
        credit::credits(self.from.clone().into_iter().chain(plants))
    }

    /// The scene at a moment, in a size with the same proportions.
    pub fn picture(&self, birds: &[Bird], time: f32, size: [u32; 2]) -> RgbaImage {
        let (scene, skins) = (Arc::clone(&self.scene), Arc::clone(&self.skins));
        let (picture, air) = (self.picture.clone(), self.air.clone());
        let painter = Painter::new(scene, birds, skins, picture, &self.own, air, size);
        painter.with_plants(&self.plants).picture(time)
    }
}

/// The plants in front of a scene.
pub fn decorations(scene: &Scene) -> impl Iterator<Item = Decoration> + '_ {
    scene.plants.iter().map(|plant| plant.planted.decoration)
}

pub fn cutouts(plants: impl Iterator<Item = Decoration>) -> Result<Vec<Bird>> {
    let cutout = |plant: Decoration| {
        let picture = image::load_from_memory(plant.file())?;
        Ok(plant.cutout(picture.into_rgba8()))
    };
    plants.map(cutout).collect()
}

/// The number of the series of each photo.
fn series_of(photos: &[Told]) -> Vec<usize> {
    let shots = photos.iter().map(|Told { record, .. }| {
        let (taken, focal) = (record.taken, record.focal_mm);
        Shot::new(Path::new(&record.photo), taken, focal, record.birds())
    });
    let shots = Vec::from_iter(shots);
    let mut series = vec![0; photos.len()];
    for (photo, place) in rank(&Vec::from_iter(&shots), &Rules::default()).concat() {
        series[photo] = place.series;
    }
    series
}

/// Reads the file of `--stage`. The photo in it is a path relative to the directory of the file.
fn described(file: &Path) -> Result<(Option<PathBuf>, Stage)> {
    let name = file.display();
    let text = std::fs::read_to_string(file).with_context(|| format!("cannot read {name}"))?;
    let read = || {
        let mut fields: serde_json::Map<String, Value> = serde_json::from_str(&text)?;
        let photo: Option<PathBuf> = match fields.remove("photo") {
            Some(photo) => serde_json::from_value(photo)?,
            None => None,
        };
        Ok((photo, serde_json::from_value(fields.into())?))
    };
    let read: serde_json::Result<(Option<PathBuf>, Stage)> = read();
    let (photo, stage) = read.with_context(|| format!("cannot use {name}"))?;
    if let Some(mistake) = stage.mistake() {
        return Err(anyhow!("cannot use {name}: {mistake}"));
    }
    let folder = file.parent().unwrap_or(Path::new(""));
    Ok((photo.map(|photo| folder.join(photo)), stage))
}

/// Somebody's own photo as the picture of a scene, and its description if there is one.
pub struct Own {
    photo: Photo,
    stage: Option<Stage>,
}

/// The photo of somebody who has chosen one as the background. `stage` is the file that describes it.
pub fn own_photo(background: &Background, stage: Option<&Path>) -> Result<Option<Own>> {
    let described = stage.map(described).transpose()?;
    let (photo, mut stage) = match described {
        Some((photo, stage)) => (photo, Some(stage)),
        None => (None, None),
    };
    let path = match (background, photo) {
        (Background::File(path), _) => path.clone(),
        (_, Some(photo)) => photo,
        _ if stage.is_none() => return Ok(None),
        _ => {
            let why =
                "say which photo --stage describes: with --background, or as \"photo\" in the file";
            return Err(anyhow!(why));
        }
    };
    let photo = photo::read(&path)?;
    if let Some(stage) = stage.as_mut().filter(|stage| stage.tones.is_empty()) {
        stage.tones = beaker::surfaces::tones(&photo)?;
    }
    Ok(Some(Own { photo, stage }))
}

/// Somebody's own photo, and the cutouts of the birds in it.
pub struct Set {
    pub stage: Stage,
    pub photo: Photo,
    own: Vec<Option<RgbaImage>>,
}

impl Own {
    /// Other birds can go behind those that are in the photo.
    pub fn with_birds(
        self,
        scissors: &Scissors,
        most: Option<u32>,
        general: &General,
    ) -> Result<Set> {
        let Self { photo, stage } = self;
        let mut record = Record::default();
        let birds = scissors.cut(&photo, &mut record, most)?;
        let birds = Vec::from_iter(birds.into_iter().flatten());
        let mut stage = match stage {
            Some(stage) => stage,
            None => stage_of(&photo, &record, general.threads)?,
        };
        let (width, height) = photo.pixels.dimensions();
        stage.ratio = width as f32 / height as f32;
        let (stage, own) = stage.with_own(&birds);
        Ok(Set { stage, photo, own })
    }
}

/// Finds the sky, the water and the ground in a photo with these birds.
fn stage_of(photo: &Photo, record: &Record, threads: Option<usize>) -> Result<Stage> {
    let [detector, head] = [Role::Detect, Role::Surfaces].map(models::Choice::from_env);
    let finder = Finder::open(&detector, &head, threads, &progress::watch())?;
    let (width, height) = photo.pixels.dimensions();
    let [width, height] = [width, height].map(|side| side as f32);
    let birds = record.birds().iter().map(|bird| &bird.body.bbox);
    let birds = birds.map(|bird| {
        let [left, right] = [bird.x1, bird.x2].map(|x| x / width);
        [left, bird.y1 / height, right, bird.y2 / height]
    });
    let chances = finder.find(photo)?;
    Ok(Stage::of_photo(&chances, width / height, birds.collect()))
}

/// Where beaker has found water and ground in a photo, for people who can correct it.
pub fn has_found(stage: &Stage, name: &str) -> String {
    let band = |what: &str, band: Option<[f32; 2]>| {
        let [far, near] = band?.map(|edge| (100.0 * edge).round());
        Some(format!("{what} from {far}% to {near}% of its height"))
    };
    let bands = [band("water", stage.water), band("ground", stage.ground)];
    let what = match bands {
        [Some(water), Some(ground)] => format!("{water}, and {ground}"),
        [Some(water), None] => format!("{water}, but no ground"),
        [None, Some(ground)] => format!("{ground}, but no water"),
        [None, None] => "neither water nor ground".into(),
    };
    format!("In {name}, beaker found {what}. If this is wrong, describe it with --stage\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use beaker::collage::backdrop::Scenery;

    fn read_stage(picture: Scenery, stage: &Stage) -> Stage {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("photo.webp");
        let file = folder.path().join("stage.json");
        std::fs::write(&photo, picture.file()).unwrap();
        std::fs::write(&file, serde_json::to_vec(stage).unwrap()).unwrap();
        own_photo(&Background::File(photo), Some(&file))
            .unwrap()
            .unwrap()
            .stage
            .unwrap()
    }

    #[test]
    #[ignore = "needs the detector and the surface model"]
    fn a_stage_file_without_tones_gives_the_same_stage_as_the_photo() {
        let picture = Scenery::Sunset;
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("photo.webp");
        std::fs::write(&path, picture.file()).unwrap();
        let photo = photo::read(&path).unwrap();
        let found = stage_of(&photo, &Record::default(), Some(2)).unwrap();
        let mut description = found.clone();
        description.tones = Default::default();
        assert_eq!(read_stage(picture, &description), found);
    }

    #[test]
    fn a_stage_file_can_supply_its_own_tones() {
        let mut stage = Stage::of(Scenery::Sunset).outline();
        stage.scenery = None;
        stage.tones = scene::Tones::of(&RgbImage::new(1, 1));
        assert_eq!(read_stage(Scenery::Sunset, &stage), stage);
    }
}
