//! Where the sky, the water and the ground are in a picture: in those that come with beaker, or in somebody's own photo.

use std::fmt;

use beaker_collage::backdrop::nearly_best;
use beaker_collage::credit;
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::image::RgbaImage;
use beaker_collage::pose::Habitat;
use beaker_collage::reason::{capitalized, number, Reason, Source};
use beaker_collage::traits::Traits;
use beaker_collage::{Bird, Perch, Scenery};
use serde::{Deserialize, Serialize};

use super::{Light, Tones};

/// A picture in which birds can move. Heights are fractions of the height of the upright picture from the top, and widths are
/// fractions of its width.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// Which of the pictures of beaker it is. `None` is another photo.
    #[serde(skip)]
    pub scenery: Option<Scenery>,
    /// Its width divided by its height. A file may leave it to the program that opens the picture.
    #[serde(default, skip_serializing_if = "is_unknown")]
    pub ratio: f32,
    /// Where the sky ends: 0 if there is none, and 1 if there is nothing else.
    pub sky: f32,
    /// The far and the near edge of the water on which birds can swim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<[f32; 2]>,
    /// The same for the ground on which they can stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ground: Option<[f32; 2]>,
    /// The left and the right end of the water and of the ground.
    #[serde(default = "whole")]
    pub across: [f32; 2],
    /// The height of the camera's eyes, which can be above the picture. Birds that are farther below it are nearer and larger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizon: Option<f32>,
    /// How high the camera was above the water or the ground, in meters. With it, beaker knows how long a meter is at each height
    /// in the picture, and birds are as large as they would be there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eye: Option<f32>,
    /// How birds look in the light there. `None` is that of their photos.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light: Option<Light>,
    /// The habitats that it looks like, the most similar one first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub habitats: Vec<Habitat>,
    /// Where birds can sit, such as on a fence. Without any, those that sit are on wires in the sky, which beaker draws.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub perches: Vec<Perch>,
    /// The left, top, right and bottom edge of each bird that is in the photo. They stay where they are.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub birds: Vec<[f32; 4]>,
    /// What is typical of the species of each of them, in the same order, so that the others get a suitable size. Empty if nobody
    /// knows their species.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub traits: Vec<Option<Traits>>,
    /// Something behind which birds can stand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cover: Option<Cover>,
    /// The lightness of each part of somebody's own photo. Without it, birds can be in places where they are hard to see. Empty for our
    /// own backgrounds, because [`Tones`] has a table for them.
    #[serde(default, skip_serializing_if = "Tones::is_empty")]
    pub tones: Tones,
}

/// Something in a picture that hides the feet of birds behind it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cover {
    /// The height of its upper edge, at even distances from the left to the right edge of the picture.
    pub ridge: Vec<f32>,
    /// The left and the right end of the place for the birds.
    pub across: [f32; 2],
    /// The height at which the feet of large birds are.
    pub feet: f32,
}

/// The pictures among which beaker chooses. Photos of places are only used if somebody chooses them, as in collages.
const CHOSEN: [Scenery; 12] = [
    Scenery::Sea,
    Scenery::Dusk,
    Scenery::Sunset,
    Scenery::River,
    Scenery::Waves,
    Scenery::Night,
    Scenery::Dunes,
    Scenery::Mountains,
    Scenery::Woods,
    Scenery::Grasses,
    Scenery::Sky,
    Scenery::Clouds,
];

/// The size that birds on the ground and on the water should have if the scale of the place is known: their size to the eye, as a part of
/// the shorter side of the canvas. To reach it, a scene shows a smaller part of the photo, and birds stand nearer. In scenes that people
/// like, the bird in the middle is 12 to 15% as high as the picture, which is about this size.
pub(super) const CLEAR: f32 = 0.08;

fn whole() -> [f32; 2] {
    [0.0, 1.0]
}

fn is_unknown(ratio: &f32) -> bool {
    *ratio == 0.0
}

/// What birds sit on in a picture with these places, for a sentence.
///
/// # Panics
///
/// If there is none.
pub fn name_of(perches: &[Perch]) -> &str {
    match perches {
        [only] => only.called(),
        _ => perches[0].kind.name(),
    }
}

/// What a scene needs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Needs {
    /// How many birds swim or stand in the water.
    pub water: usize,
    /// How many birds are on the ground, and how many of them have hidden feet.
    pub ground: usize,
    pub hidden: usize,
    /// How many birds sit on something.
    pub perched: usize,
    /// The true size to the eye of the bird in the middle, in centimeters, without those in the air.
    pub size: f32,
}

/// Where a bird from this habitat is, for a sentence.
fn place(habitat: Habitat) -> &'static str {
    match habitat {
        Habitat::OpenWater => "on open water",
        Habitat::Wetland => "in a wetland",
        Habitat::Shore => "at the shore",
        Habitat::Forest => "in a forest",
        Habitat::OpenLand => "in open land",
        Habitat::RockOrSnow => "on rock or snow",
        Habitat::TownOrGarden => "in a town or garden",
    }
}

impl fmt::Display for Needs {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let count = |count: usize| match count {
            1 => "1 bird".to_string(),
            _ => format!("{count} birds"),
        };
        match (self.water, self.ground) {
            (0, 0) => write!(f, "No birds in the water or on the ground"),
            (0, ground) => write!(f, "{} on the ground", count(ground)),
            (water, 0) => write!(f, "{} in the water", count(water)),
            (water, ground) => write!(f, "{} in the water, {ground} on the ground", count(water)),
        }
    }
}

impl Stage {
    /// Whether this point of the picture is above the horizon, where there can't be any ground or water.
    pub(super) fn is_above(&self, at: Point) -> bool {
        self.horizon.is_some_and(|horizon| at.y <= horizon)
    }

    /// What is at this point of the picture: `water`, `ground`, or neither.
    pub(super) fn surface(&self, at: Point) -> Option<&'static str> {
        if !(self.across[0]..=self.across[1]).contains(&at.x) {
            return None;
        }
        let zones = [("water", self.water), ("ground", self.ground)];
        let zones = zones.into_iter().filter_map(|(name, zone)| {
            let [far, near] = zone.filter(|[far, _]| *far <= at.y)?;
            // Below all of them, it is still the nearest one. Where there are both, one begins in front of the other.
            let is_inside = at.y <= near;
            Some((is_inside, if is_inside { far } else { near }, name))
        });
        let first = zones.max_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        first.map(|(.., name)| name)
    }

    /// The pictures in which birds can move, in the order of [`Scenery::ALL`]. The others are only for collages.
    pub fn sceneries() -> impl Iterator<Item = Scenery> {
        let has_stage = |scenery: &Scenery| scenery.origin().stage.is_some();
        Scenery::ALL.iter().copied().filter(has_stage)
    }

    /// # Panics
    ///
    /// If the picture isn't one of [`Stage::sceneries`].
    pub fn of(scenery: Scenery) -> Self {
        let origin = scenery.origin();
        let stage = origin.stage.expect("birds can move in this picture");
        let stage: Self = serde_json::from_str(stage).expect("a test reads all of them");
        let [width, height] = origin.size.map(|side| side as f32);
        Self {
            scenery: Some(scenery),
            ratio: width / height,
            ..stage
        }
    }

    /// Whether plants from old prints look good in front of it. In front of a photo, only somebody who chooses a plant gets it.
    pub fn suits_plants(&self) -> bool {
        let kind = self.scenery.map(|scenery| scenery.origin().kind);
        kind.is_some_and(|kind| kind != credit::Kind::Photo)
    }

    /// Only what a person can correct, for a file that describes a photo. Beaker finds the rest itself.
    pub fn outline(&self) -> Self {
        Self {
            ratio: 0.0,
            habitats: Vec::new(),
            birds: Vec::new(),
            traits: Vec::new(),
            tones: Tones::default(),
            ..self.clone()
        }
    }

    /// What is wrong in a description that somebody has written, or `None` if beaker can use it.
    pub fn mistake(&self) -> Option<String> {
        let sides = [
            Some([0.0, self.sky]),
            self.water,
            self.ground,
            Some(self.across),
        ];
        let is_part = |[first, last]: [f32; 2]| 0.0 <= first && first <= last && last <= 1.0;
        if !sides.into_iter().flatten().all(is_part) {
            let why = "heights and widths are fractions from 0 to 1, and the far edge of the water or of the ground comes \
                       before the near one";
            return Some(why.into());
        }
        if self
            .cover
            .as_ref()
            .is_some_and(|cover| cover.ridge.len() < 2)
        {
            let why = "the ridge of a cover needs at least two heights, for the left and the right edge of the picture";
            return Some(why.into());
        }
        let names = self.perches.iter().filter_map(|perch| perch.name.as_ref());
        let names = Vec::from_iter(names);
        names.iter().enumerate().find_map(|(k, name)| {
            let is_taken = ["ground", "water"].contains(&name.as_str());
            if is_taken {
                return Some(format!(
                    "a perch cannot be called \"{name}\", because that is a part of the picture"
                ));
            }
            let is_twice = names[..k].contains(name);
            is_twice.then(|| {
                format!("two perches are called \"{name}\", so give one of them another name")
            })
        })
    }

    /// Adds the birds in the picture of the stage, which were cut out of it. Returns the cutouts in the order of
    /// [`Stage::birds`], for [`Reel::new`](super::Reel::new). Where the stage already has the box of a bird, it gets the box of
    /// the cutout that is there.
    pub fn with_own(mut self, birds: &[Bird]) -> (Self, Vec<Option<RgbaImage>>) {
        /// Two boxes are of the same bird if they share this part of the larger one.
        const SAME: f32 = 0.4;
        let area = |[left, top, right, bottom]: [f32; 4]| {
            (right - left).max(0.0) * (bottom - top).max(0.0)
        };
        let shared = |a: [f32; 4], b: [f32; 4]| {
            area([
                a[0].max(b[0]),
                a[1].max(b[1]),
                a[2].min(b[2]),
                a[3].min(b[3]),
            ])
        };
        let mut cutouts = vec![None; self.birds.len()];
        self.traits.resize(self.birds.len(), None);
        for bird in birds {
            let Some(part) = bird.about.part else {
                continue;
            };
            // Its place is in widths of the photo.
            let [top, bottom] = [part.top, part.bottom].map(|y| y * self.ratio);
            let cut = [part.left, top, part.right, bottom];
            let is_it = |own: &[f32; 4]| shared(*own, cut) > SAME * area(*own).max(area(cut));
            let known = self.birds.iter().position(is_it);
            let number = known.unwrap_or_else(|| {
                self.birds.push(cut);
                self.traits.push(None);
                cutouts.push(None);
                cutouts.len() - 1
            });
            self.birds[number] = cut;
            let names = bird.about.names.as_ref();
            self.traits[number] = names.and_then(|names| names.traits);
            cutouts[number] = Some(RgbaImage::clone(&bird.pixels));
        }
        (self, cutouts)
    }

    fn has(&self, needs: Needs) -> bool {
        (self.water.is_some() || needs.water == 0) && (self.ground.is_some() || needs.ground == 0)
    }

    /// How well this picture suits so many birds from a habitat.
    fn suits(&self, &(habitat, count): &(Habitat, usize)) -> f32 {
        let place = self.habitats.iter().position(|one| *one == habitat);
        place.map_or(0.0, |place| count as f32 / (1.0 + 0.4 * place as f32))
    }

    /// How well this picture suits the birds. `habitats` counts the birds from each habitat.
    fn score(&self, needs: Needs, habitats: &[(Habitat, usize)]) -> f32 {
        /// So many birds can sit on one thing and aren't very small.
        const MANY: usize = 7;
        let only_sky = needs.water == 0 && needs.ground == 0;
        let suits = habitats.iter().map(|one| self.suits(one)).sum::<f32>();
        // Most birds are seen by day.
        let is_dark = self.scenery == Some(Scenery::Night);
        let suits = if is_dark { 0.5 * suits } else { suits };
        // Birds in the air have more room if there is nothing else, and water without swimmers looks empty.
        let is_empty =
            self.water.is_some() && needs.water == 0 || self.ground.is_some() && needs.ground == 0;
        // Birds with hidden feet need something to stand behind.
        let hides = match self.cover {
            Some(_) => needs.hidden as f32,
            None => 0.0,
        };
        let has_air = !only_sky || self.sky >= 0.8;
        // Birds that sit look more at home on something that is in the picture than on a wire, but there can be several wires.
        let sits = (1..=MANY * self.perches.len()).contains(&needs.perched);
        suits
            + hides
            + match (sits, is_empty, has_air) {
                _ if !self.has(needs) => -1e4,
                (true, ..) => 0.3,
                (_, _, false) => -1e3,
                (_, true, _) => -0.6,
                _ => 0.0,
            }
    }

    /// The pictures among which beaker chooses, from the one that suits the birds best.
    pub fn suiting(needs: Needs, habitats: &[(Habitat, usize)]) -> Vec<Self> {
        let mut all = Vec::from_iter(CHOSEN.map(Self::of));
        let score = |stage: &Self| stage.score(needs, habitats);
        all.sort_by(|a, b| score(b).total_cmp(&score(a)));
        all
    }

    /// The picture that beaker takes: one that suits the birds best or nearly as well.
    pub(super) fn choose(needs: Needs, habitats: &[(Habitat, usize)], dice: Dice) -> Self {
        // If no picture looks like the habitats, the best score is about 0, and some others are nearly as good.
        let all = CHOSEN.map(|scenery| {
            let stage = Self::of(scenery);
            let score = 1.0 + stage.score(needs, habitats);
            (stage, score)
        });
        nearly_best(all, dice).expect("there are pictures")
    }

    /// Why beaker has chosen this stage for so many birds.
    pub fn why(&self, needs: Needs, habitats: &[(Habitat, usize)], all: usize) -> Reason {
        let suits = habitats.iter().filter(|one| self.suits(one) > 0.0);
        let habitat = suits.max_by(|a, b| self.suits(a).total_cmp(&self.suits(b)));
        let known = match habitat {
            Some((habitat, 1)) => format!("Habitat of one bird: {habitat}"),
            Some((habitat, count)) => format!("Habitat of {count} birds: {habitat}"),
            None => needs.to_string(),
        };
        let name = self.scenery.map_or("sky", Scenery::name);
        let them = if all == 1 { "the bird" } else { "the birds" };
        let so = format!("{} behind {them}", capitalized(name));
        let who = |count: usize| match (all, count) {
            (1, _) => "it is".to_string(),
            (_, 1) => "one of them is".into(),
            _ if count == all => "they are".into(),
            _ => format!("{} of them are", number(count)),
        };
        let photos = if all == 1 { "photo" } else { "photos" };
        let because = match habitat {
            Some((habitat, count)) => {
                format!("{} {} in your {photos}", who(*count), place(*habitat))
            }
            None if needs.water > 0 => {
                format!("{} in the water in your {photos}", who(needs.water))
            }
            None if needs.ground > 0 => format!("{} on the ground", who(needs.ground)),
            None if needs.perched > 0 && !self.perches.is_empty() => {
                format!("there is a {} to sit on", name_of(&self.perches))
            }
            None => "that suits birds in the air and on wires".into(),
        };
        if needs.hidden == 0 || self.cover.is_none() {
            return Reason::new(known, Source::Photo, so).because(&because);
        }
        let why = Reason::new(format!("{known}, hidden feet"), Source::Photo, so);
        let whose = if all == 1 { "its" } else { "some" };
        let feet = format!("the grass hides that {whose} feet can't be seen");
        why.because(&because).and(&feet)
    }

    /// Whether anybody could see a bird of this size, in centimeters, on something that is as far away as this perch.
    pub fn shows(&self, size: f32, perch: &Perch, canvas: f32) -> bool {
        /// As a part of the shorter side of the canvas, before it is made larger.
        const SEEN: f32 = 0.0045;
        perch.meter.is_none_or(|[left, right]| {
            let meter = (left + right) / 2.0 * canvas.max(1.0);
            size / 100.0 * meter > SEEN
        })
    }

    /// How much of the height a canvas can show so that the bird in the middle is still large enough, if the scale of the place is known
    /// where the birds are.
    fn enough(&self, needs: Needs, canvas: f32) -> Option<f32> {
        /// The same as [`CLEAR`] for birds that sit. In a smaller part of the photo, there may be no ground for birds that come later.
        const SITS: f32 = 0.045;
        let (wider, higher) = (canvas.max(1.0), (1.0 / canvas).max(1.0));
        let size = needs.size / 100.0;
        // One meter on a perch is a part of the width, and on the ground a part of the height.
        let perch = |perch: &Perch| {
            let [left, right] = perch.meter?;
            let wide = size * (left + right) / 2.0 * wider / SITS;
            Some(wide * self.ratio / canvas)
        };
        let zone = |[far, near]: [f32; 2]| {
            let below = far + 0.6 * (near - far) - self.horizon?;
            Some(size * below / self.eye? * higher / CLEAR)
        };
        let perches = self.perches.iter().filter(|_| needs.perched > 0);
        let water = self.water.filter(|_| needs.water > 0);
        let ground = self.ground.filter(|_| needs.ground > 0);
        let all = perches
            .map(perch)
            .chain(water.map(zone))
            .chain(ground.map(zone));
        let all = all.collect::<Option<Vec<f32>>>()?;
        all.into_iter().reduce(f32::min)
    }

    /// The part of the picture that a canvas with this ratio of its width to its height shows, in fractions of the picture. A
    /// picture of beaker is enlarged if birds swim or walk, so that there is enough room for them. As much as possible of
    /// somebody's own photo is shown.
    pub fn part(&self, needs: Needs, canvas: f32) -> Rect {
        /// The water and the ground cover at least this much of the canvas, unless the picture would become too coarse.
        const SURFACE: f32 = 0.42;
        const LEAST: f32 = 0.55;
        /// Birds sit at least this far below the upper edge of the canvas, as a part of its height, and usually this far.
        const ABOVE: f32 = 0.34;
        const HEADS: f32 = 0.17;
        const SEATS: f32 = 0.55;
        /// What they sit on covers at most this much of the width.
        const ACROSS: f32 = 0.85;
        /// A smaller part than this would hardly show where the birds are.
        const WHERE: f32 = 0.78;
        /// The same for a place whose scale is known, where birds can be small, for tall and for wide pictures. Phones are so small
        /// that half of a photo is still sharp there.
        const PLACE: [f32; 2] = [0.5, 0.7];
        /// The middle of interest is at least this far from the edge, or this part of what a narrow canvas shows, and this part of
        /// what they sit on has to stay visible for it.
        const ASIDE: f32 = 0.1;
        const ASIDE_NARROW: f32 = 0.2;
        const MOSTLY: f32 = 0.75;
        /// So much beside a perch belongs to it.
        const MARGIN: f32 = 0.05;
        /// This much of the picture can be seen below the lower end of what they sit on.
        const BELOW: f32 = 0.03;
        let sits = self.perches.iter().filter(|_| needs.perched > 0);
        let wanted = self.enough(needs, canvas);
        let least = match self.scenery {
            _ if wanted.is_some() => PLACE[usize::from(canvas >= 1.0)],
            Some(_) if sits.clone().next().is_some() => WHERE,
            Some(_) => LEAST,
            None => 1.0,
        };
        let most = (self.ratio / canvas).min(1.0);
        // In such a place, as much as possible is shown if the birds are large enough to be seen.
        let least = wanted.map_or(least, |wanted| (wanted / most).clamp(least, 1.0));
        let used = [
            self.water.filter(|_| needs.water > 0),
            self.ground.filter(|_| needs.ground > 0),
        ];
        let used = used.into_iter().flatten();
        let bands = used.reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]);
        // Birds on a fence need room for their heads, and it should be visible on what it stands.
        let points = Vec::from_iter(sits.clone().flat_map(|perch| &perch.line));
        let top = points.iter().map(|at| at.y).reduce(f32::min);
        let ends = points.iter().map(|at| at.x);
        let ends = ends.clone().reduce(f32::min).zip(ends.reduce(f32::max));
        let spans = Vec::from_iter(sits.clone().filter_map(|perch| {
            let (from, to) = (perch.line.first()?.x, perch.line.last()?.x);
            Some([from, to])
        }));
        let stands = sits.filter_map(|perch| perch.stands);
        let stands = stands.fold(0.0, f32::max).min(1.0 - BELOW) + BELOW;
        let focus = self.scenery.map(|scenery| scenery.origin().focus);
        let (high, bottom) = match (bands, top) {
            (Some([far, near]), top) => {
                let sun = focus.filter(|_| wanted.is_some());
                let sun = sun.map_or(0.0, |[_, y]| (near - y) / (1.0 - ASIDE));
                let above = top.map_or(0.0, |top| (near - top) / (1.0 - ABOVE));
                let high = ((near - far) / SURFACE)
                    .max(least * most)
                    .max(above)
                    .max(sun)
                    .min(most);
                // The heads of those that sit are more important than the lower end of the ground.
                let most = top.map_or(1.0, |top| top + (1.0 - HEADS) * high);
                (high, near.min(most).max(high))
            }
            (None, Some(top)) => {
                let wide = ends.map_or(1.0, |(left, right)| (right - left) / ACROSS);
                let high = wide * self.ratio / canvas;
                let high = high.max((stands - top) / (1.0 - ABOVE));
                let high = high.clamp(least * most, most);
                let bottom = (top + (1.0 - SEATS) * high).max(stands).min(1.0);
                (high, bottom.max(high))
            }
            // The sky, with a narrow strip of what is below it.
            (None, None) => (most, (self.sky + 0.12).min(1.0).max(most)),
        };
        // Rounding can make it a little larger than 1.
        let wide = (high * canvas / self.ratio).min(1.0);
        let focus = focus.map(|[x, _]| x);
        let x = match (focus, ends) {
            (_, Some((left, right))) => (left + right) / 2.0,
            (Some(focus), _) => focus,
            (None, _) => (self.across[0] + self.across[1]) / 2.0,
        };
        let left = (x - wide / 2.0).clamp(0.0, 1.0 - wide);
        // How much of what they sit on is visible if the canvas begins here. One whole ledge is better than two halves.
        let seen_with = |margin: f32, left: f32| -> f32 {
            let perches = spans.iter().map(|[from, to]| {
                let visible = (to + margin).min(left + wide) - (from - margin).max(left);
                visible.max(0.0).powi(2)
            });
            perches.sum::<f32>().sqrt()
        };
        let seen = |left: f32| seen_with(MARGIN, left);
        // In the middle between two ledges, neither may be visible.
        let sides = spans
            .iter()
            .flat_map(|[from, to]| [from - MARGIN, to + MARGIN - wide]);
        let sides = sides.map(|left| left.clamp(0.0, 1.0 - wide));
        let best = sides.max_by(|a, b| {
            let near = |x: &f32| -(x - left).abs();
            let order = seen(*a).total_cmp(&seen(*b));
            order.then(near(a).total_cmp(&near(b)))
        });
        let left = match best {
            Some(best) if seen(left) < MOSTLY * seen(best) => best,
            _ => left,
        };
        let left = match focus {
            // The sun above a roof should be in the picture as well, as far as there is room for both.
            Some(focus) if wanted.is_some() && ends.is_some() => {
                let aside = ASIDE.min(ASIDE_NARROW * wide);
                let nearest = left.clamp((focus + aside - wide).max(0.0), (focus - aside).max(0.0));
                let nearest = nearest.min(1.0 - wide);
                let has_both = |at: &f32| {
                    let sun = (focus - at).min(at + wide - focus);
                    sun > 0.5 * aside
                        && seen(*at) > MOSTLY * seen(left)
                        && seen_with(0.0, *at) >= MOSTLY * seen_with(0.0, left)
                };
                let mut steps = (0..10).map(|k| nearest + (left - nearest) * k as f32 / 10.0);
                steps.find(has_both).unwrap_or(left)
            }
            _ => left,
        };
        Rect {
            left,
            top: bottom - high,
            right: left + wide,
            bottom,
        }
    }

    /// The smallest part of the picture that a canvas with this ratio can show and that has all of `part` in it, or the middle of
    /// it if it is too wide or too high for the canvas.
    pub fn framed(&self, part: Rect, canvas: f32) -> Rect {
        let size = part.size();
        let most = (self.ratio / canvas).min(1.0);
        let high = size.y.max(size.x * self.ratio / canvas).min(most);
        // Rounding can make it a little larger than 1.
        let wide = (high * canvas / self.ratio).min(1.0);
        let middle = part.center();
        let left = (middle.x - wide / 2.0).clamp(0.0, 1.0 - wide);
        let top = (middle.y - high / 2.0).clamp(0.0, 1.0 - high);
        Rect {
            left,
            top,
            right: left + wide,
            bottom: top + high,
        }
    }
}

#[cfg(test)]
mod tests {
    use Habitat::{Forest, OpenLand, Shore, Wetland};

    use super::*;

    #[test]
    fn every_stage_has_room() {
        // Birds that are in the painting would hang still in the air.
        assert!(Stage::sceneries().all(|scenery| scenery != Scenery::Jungle));
        let mut cramped = Vec::new();
        for scenery in Stage::sceneries() {
            let stage = Stage::of(scenery);
            let picture = image::load_from_memory(scenery.file()).unwrap();
            let ratio = picture.width() as f32 / picture.height() as f32;
            assert_eq!(stage.ratio, ratio, "{scenery:?}");
            let text = serde_json::to_string(&stage).unwrap();
            let same = serde_json::from_str::<Stage>(&text).unwrap();
            assert_eq!(
                same,
                Stage {
                    scenery: None,
                    ..stage.clone()
                }
            );
            // Somebody who adds a picture has to say how well it suits, compared with the others.
            let has_habitats = !stage.habitats.is_empty();
            assert_eq!(CHOSEN.contains(&scenery), has_habitats, "{scenery:?}");
            assert_eq!(stage.mistake(), None, "{scenery:?}");
            assert!(
                stage.perches.iter().all(|perch| perch.name.is_some()),
                "{scenery:?}"
            );
            for [far, near] in [stage.water, stage.ground].into_iter().flatten() {
                assert!(stage.sky <= far && far < near && near <= 1.0, "{scenery:?}");
                assert!(stage.horizon.unwrap() < far, "{scenery:?}");
            }
            for perch in &stage.perches {
                // Small birds on a distant post need less room for their heads.
                let least = if stage.light.is_some() { 0.07 } else { 0.12 };
                let is_in = |at: &Point| (0.0..=1.0).contains(&at.x) && at.y > least;
                assert!(perch.line.iter().all(is_in), "{scenery:?}");
                let lowest = perch.line.iter().map(|at| at.y).fold(0.0, f32::max);
                let is_measured = perch.meter.is_some() && stage.light.is_some();
                let is_above = perch.stands.is_some_and(|stands| stands > lowest);
                assert!(is_above || is_measured, "{scenery:?}");
                assert!(perch.line.is_sorted_by(|a, b| a.x < b.x), "{scenery:?}");
            }
            // Birds on a distant bench would be dots beside those on a near railing.
            let meters = stage.perches.iter().filter_map(|perch| perch.meter);
            let meters = Vec::from_iter(meters.map(|[left, right]| (left + right) / 2.0));
            let [least, most] = [f32::min, f32::max].map(|f| meters.iter().copied().reduce(f));
            let is_even = least
                .zip(most)
                .is_none_or(|(least, most)| most < 3.0 * least);
            assert!(is_even, "{scenery:?}: {meters:?}");
            for canvas in [0.5, 0.8, 1.0, 1.5, 2.2] {
                let perched = Needs {
                    perched: 3,
                    ..Needs::default()
                };
                let all = Needs {
                    water: stage.water.iter().len(),
                    ground: stage.ground.iter().len(),
                    ..perched
                };
                let some = Needs { perched: 0, ..all };
                for needs in [all, some, perched, Needs::default()] {
                    let part = stage.part(needs, canvas);
                    assert!(part.left >= 0.0 && part.right <= 1.0001, "{part:?}");
                    assert!(part.top >= -0.0001 && part.bottom <= 1.0001, "{part:?}");
                    let ratio = part.size().x * stage.ratio / part.size().y;
                    assert!((ratio - canvas).abs() < 0.01, "{part:?}");
                    // There is room for the heads of the birds that sit, and something is below them.
                    let is_low = |at: &Point| {
                        let down = (at.y - part.top) / part.size().y;
                        (0.12..0.95).contains(&down)
                    };
                    // And not only a small piece of a ledge is visible at the side.
                    let wide = |perch: &Perch| {
                        let (from, to) = (perch.line[0].x, perch.line[perch.line.len() - 1].x);
                        let seen = to.min(part.right) - from.max(part.left);
                        seen >= 0.7 * (to - from).min(part.size().x)
                    };
                    let has_room = |perch: &Perch| perch.line.iter().all(is_low) && wide(perch);
                    let is_fine = needs.perched == 0
                        || stage.perches.is_empty()
                        || stage.perches.iter().any(has_room);
                    if !is_fine {
                        cramped.push(format!("{scenery:?}, {canvas}: {part:?}"));
                    }
                }
            }
        }
        assert!(cramped.is_empty(), "{}", cramped.join("\n"));
    }

    #[test]
    fn a_description_with_a_mistake_is_refused() {
        let read = |perches: &str| -> serde_json::Result<Stage> {
            serde_json::from_str(&format!(r#"{{"sky":0.5,{perches}}}"#))
        };
        let perches = |names: [&str; 2]| {
            let names = names.map(|name| format!(r#"{{{name}"kind":"roof","line":[[0.1,0.4]]}}"#));
            read(&format!(r#""perches":[{}]"#, names.join(",")))
                .unwrap()
                .mistake()
        };
        assert_eq!(perches(["", ""]), None);
        assert_eq!(perches([r#""name":"ridge","#, r#""name":"gable","#]), None);
        let twice = perches([r#""name":"ridge","#; 2]).unwrap();
        assert!(
            twice.contains("two perches are called \"ridge\""),
            "{twice}"
        );
        let taken = perches(["", r#""name":"water","#]).unwrap();
        assert!(taken.contains("cannot be called \"water\""), "{taken}");

        for (wrong, field) in [
            (r#""perchs":[]"#, "perchs"),
            (r#""light":{"gain":1,"hase":0}"#, "hase"),
            (
                r#""perches":[{"kind":"roof","line":[],"nme":"ridge"}]"#,
                "nme",
            ),
        ] {
            let problem = read(wrong).unwrap_err().to_string();
            assert!(
                problem.contains(&format!("unknown field `{field}`")),
                "{problem}"
            );
        }
    }

    #[test]
    fn every_picture_fits_every_canvas() {
        // Rounding made some pictures a little too narrow for the canvas.
        let sides = || (100..2000).step_by(20).map(|side| side as f32);
        let sizes = Vec::from_iter(sides().flat_map(|wide| sides().map(move |high| wide / high)));
        let photos = [
            [1080, 1350],
            [3072, 4080],
            [4032, 3024],
            [3840, 2160],
            [4000, 6000],
            [5184, 3456],
        ];
        let photo = |[wide, high]: [i32; 2]| Stage {
            scenery: None,
            ratio: wide as f32 / high as f32,
            ..Stage::of(Scenery::Sea)
        };
        let own = Stage::sceneries().map(Stage::of);
        for stage in own.chain(photos.map(photo)) {
            for canvas in &sizes {
                for water in [0, 1] {
                    let needs = Needs {
                        water,
                        ..Needs::default()
                    };
                    let part = stage.part(needs, *canvas);
                    let is_in = part.left >= 0.0 && part.right <= 1.0 && part.left < part.right;
                    assert!(is_in, "{canvas}: {part:?}");
                }
            }
        }
    }

    #[test]
    fn the_habitat_chooses_the_stage() {
        let needs = |water, ground| Needs {
            water,
            ground,
            ..Needs::default()
        };
        let choose = |needs, habitats: &[_]| Stage::suiting(needs, habitats).swap_remove(0);
        let chosen = |needs, habitat| {
            let stage = choose(needs, &[(habitat, 3)]);
            let why = stage.why(needs, &[(habitat, 3)], 5);
            assert_eq!(why.known, format!("Habitat of 3 birds: {habitat}"));
            assert!(why.text.unwrap().contains("because three of them are "));
            stage
        };
        for (water, ground, habitat) in [(2, 1, Shore), (3, 0, Wetland), (0, 3, Forest)] {
            let stage = chosen(needs(water, ground), habitat);
            let habitats = stage.scenery.unwrap().origin().habitats;
            assert!(habitats.contains(&habitat), "{habitat}: {habitats:?}");
            assert!(stage.water.is_some() || ground > water, "{habitat}");
            assert!(stage.ground.is_some() || water > ground, "{habitat}");
        }
        chosen(needs(0, 0), OpenLand);
        // Something to sit on is welcome, but not as important.
        let perched = Needs {
            perched: 3,
            ..Needs::default()
        };
        assert!(!choose(perched, &[]).perches.is_empty());
        chosen(perched, OpenLand);
        // Nothing has to be known.
        let stage = choose(needs(2, 0), &[]);
        assert!(stage.water.is_some());
        let why = stage.why(needs(2, 0), &[], 2).text.unwrap();
        assert!(why.ends_with("because they are in the water in your photos."));
        assert!(choose(needs(0, 2), &[]).ground.is_some());
        // Pictures without any water are behind all others.
        let all = Stage::suiting(needs(2, 0), &[(Forest, 2)]);
        assert_eq!(all.len(), CHOSEN.len());
        assert!(all.is_sorted_by_key(|stage| stage.water.is_none()));
    }

    #[test]
    fn a_chosen_picture_has_room_for_the_birds_and_looks_like_their_habitat() {
        for (k, habitat) in (0..).zip(Habitat::ALL) {
            for (water, ground, perched) in [(0, 0, 0), (0, 0, 3), (3, 0, 0), (0, 3, 1), (2, 1, 0)]
            {
                let needs = Needs {
                    water,
                    ground,
                    perched,
                    ..Needs::default()
                };
                let habitats = [(habitat, 3)];
                let best = Stage::suiting(needs, &habitats).swap_remove(0);
                for seed in 0..20 {
                    let chosen = Stage::choose(needs, &habitats, Dice::new(100 * k + seed));
                    assert!(chosen.has(needs), "{needs:?}: {:?}", chosen.scenery);
                    // If one of them looks like the habitat of the birds, so does this one.
                    let suits = |stage: &Stage| stage.habitats.contains(&habitat);
                    assert!(suits(&chosen) || !suits(&best), "{habitat}, {needs:?}");
                }
            }
        }
    }

    #[test]
    fn a_photo_can_be_a_stage() {
        let text = r#"{
            "ratio": 1.3333, "sky": 0.0, "water": [0.31, 0.615], "ground": null, "across": [0.1, 0.8], "horizon": -0.3,
            "habitats": ["wetland"], "birds": [[0.63, 0.35, 0.75, 0.57]]
        }"#;
        let stage: Stage = serde_json::from_str(text).unwrap();
        assert_eq!((stage.scenery, stage.horizon), (None, Some(-0.3)));
        assert_eq!(stage.birds, [[0.63, 0.35, 0.75, 0.57]]);
        let needs = Needs {
            water: 1,
            ..Needs::default()
        };
        // All of it is visible if the canvas has the same shape, and most of the water otherwise.
        assert!((stage.part(needs, stage.ratio).size().x - 1.0).abs() < 1e-3);
        let part = stage.part(needs, 0.6);
        assert!((part.top, part.bottom) == (0.0, 1.0) && part.left > 0.2 && part.right < 0.7);

        let only_sky = r#"{"ratio": 1.4, "sky": 1.0, "water": null, "ground": null}"#;
        let stage: Stage = serde_json::from_str(only_sky).unwrap();
        assert_eq!((stage.across, stage.horizon), ([0.0, 1.0], None));
    }
}
