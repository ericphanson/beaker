//! What a person can choose about a collage whose birds move. This is plain data, like the rest of `collage`.

use std::collections::BTreeSet;

use beaker::collage::{Decoration, Scenery};
use beaker_animation::scene::Stage;
use beaker_animation::{live, Lively, Moves};
use serde::{Deserialize, Serialize};

use super::Knob;

/// After so many seconds, everything begins again. Tests make shorter films with fewer frames.
pub const SECONDS: f32 = if cfg!(test) {
    12.0
} else {
    beaker_animation::SECONDS
};
/// Frames per second of a GIF. More would make the file too large to send.
pub const OF_GIF: f32 = if cfg!(test) { 10.0 } else { 25.0 };
/// How many birds a scene can have, and how many it has unless a person wants others. More would be too many to watch.
pub const MOST: usize = 20;
const USUAL: usize = 12;

/// Which motions there are, and how lively the whole picture is.
pub type How = (Moves, Lively);

/// A motion that can be switched off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Move {
    Nod,
    Look,
    Tail,
    Wings,
    Blink,
    Hop,
}

impl Move {
    pub const ALL: [Self; 6] = [
        Self::Nod,
        Self::Look,
        Self::Tail,
        Self::Wings,
        Self::Blink,
        Self::Hop,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Nod => "Nod",
            Self::Look => "Look around",
            Self::Tail => "Tail",
            Self::Wings => "Wings",
            Self::Blink => "Blink",
            Self::Hop => "Hop",
        }
    }
}

/// How much the birds move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pace {
    Still,
    Quiet,
    Natural,
    Lively,
}

impl Pace {
    pub const ALL: [Self; 4] = [Self::Still, Self::Quiet, Self::Natural, Self::Lively];

    pub fn title(self) -> &'static str {
        match self {
            Self::Still => "Still",
            Self::Quiet => "Quiet",
            Self::Natural => "Natural",
            Self::Lively => "Lively",
        }
    }

    /// How often birds do something, and how much, compared with what is natural.
    pub fn times(self) -> [f32; 2] {
        match self {
            Self::Still | Self::Natural => [1.0, 1.0],
            Self::Quiet => [1.0 / 3.0, 0.6],
            Self::Lively => [3.0, 1.0],
        }
    }
}

/// The values at the marks of a knob, which are at the same distance from each other. Between them, the knob has round values.
#[derive(Debug, Clone, Copy)]
pub struct Marks(&'static [f32]);

impl Marks {
    pub fn of(knob: Knob) -> Option<Self> {
        Some(Self(match knob {
            Knob::Often => &[0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
            Knob::Speed => &[0.25, 0.5, 1.0, 2.0],
            Knob::Much => &[0.0, 0.5, 1.0, 1.5],
            Knob::Wind => &[0.0, 0.5, 1.0, 2.0, 3.0],
            Knob::Light => &[0.0, 0.5, 1.0],
            _ => return None,
        }))
    }

    /// The places from the first to the last mark, and the step for keys.
    pub fn range(self) -> [f32; 3] {
        [0.0, self.0.len() as f32 - 1.0, 0.1]
    }

    /// Where a value is.
    pub fn place(self, value: f32) -> f32 {
        let pairs = self.0.windows(2);
        let part = |pair: &[f32]| ((value - pair[0]) / (pair[1] - pair[0])).clamp(0.0, 1.0);
        pairs.map(part).sum()
    }

    /// The round value at a place.
    pub fn value(self, place: f32) -> f32 {
        let last = (place.max(0.0) as usize).min(self.0.len() - 2);
        let [from, to] = [self.0[last], self.0[last + 1]];
        let value = from + (to - from) * (place - last as f32);
        let parts = match value {
            ..0.5 => 100.0,
            ..=2.0 => 20.0,
            ..=3.0 => 10.0,
            _ => 2.0,
        };
        (value * parts).round() / parts
    }
}

/// How the birds move. It is kept in the settings, as a part of the `Recipe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Motion {
    /// `None` for what is usual for the [design](super::Recipe::pace).
    pub pace: Option<Pace>,
    /// The picture behind a scene. `None` for the one that suits the birds.
    pub scenery: Option<Scenery>,
    /// Plants on which birds of a scene sit: `None` for none, and an empty list for one that suits the birds.
    pub plants: Option<Vec<Decoration>>,
    /// Another number gives another scene.
    pub seed: u64,
    /// Motions of birds that stay in their places.
    pub off: BTreeSet<Move>,
    /// Compared with what is usual for the pace.
    pub lively: Lively,
    /// How strong the wind in a scene is, and how much of the light of the place its birds get. 1 is usual for both.
    pub wind: f32,
    pub light: f32,
    /// How many birds a scene has at most.
    pub most: usize,
}

impl Default for Motion {
    fn default() -> Self {
        Self {
            pace: None,
            scenery: None,
            plants: None,
            seed: 0,
            off: [Move::Hop].into(),
            lively: Lively::default(),
            wind: 1.0,
            light: 1.0,
            most: USUAL,
        }
    }
}

impl Motion {
    /// What a knob with [`Marks`] turns.
    pub fn part(&mut self, knob: Knob) -> &mut f32 {
        match knob {
            Knob::Speed => &mut self.lively.speed,
            Knob::Much => &mut self.lively.much,
            Knob::Wind => &mut self.wind,
            Knob::Light => &mut self.light,
            _ => &mut self.lively.often,
        }
    }

    pub fn how(&self) -> How {
        let of = |one: Move| f32::from(!self.off.contains(&one));
        let moves = Moves {
            nod: of(Move::Nod),
            look: of(Move::Look),
            tail: of(Move::Tail),
            wings: of(Move::Wings),
            blink: of(Move::Blink),
            hop: of(Move::Hop),
            // Whoever switches everything off wants a picture that is still.
            breathe: Move::ALL.map(of).into_iter().fold(0.0, f32::max),
        };
        (moves, self.lively)
    }
}

/// A part of a photo that has a place for birds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Band {
    Sky,
    Water,
    Ground,
}

impl Band {
    pub const ALL: [Self; 3] = [Self::Sky, Self::Water, Self::Ground];

    pub fn title(self) -> &'static str {
        match self {
            Self::Sky => "Sky",
            Self::Water => "Water",
            Self::Ground => "Ground",
        }
    }
}

/// Where the sky, the water and the ground are in a photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bands {
    /// The upper and the lower edge of each, as fractions of the height. They don't overlap, and the sky begins at the top.
    rows: [Option<[f32; 2]>; 3],
    /// The left and the right end of the water and of the ground, as in [`Stage::across`].
    pub across: [f32; 2],
}

impl Default for Bands {
    fn default() -> Self {
        Self {
            rows: [None; 3],
            across: [0.0, 1.0],
        }
    }
}

impl Bands {
    /// Lower ones have no room for birds.
    const LEAST: f32 = 0.06;
    /// How high a new one is, if there is room.
    const USUAL: f32 = 0.4;

    /// Those of a stage.
    pub fn of(stage: &Stage) -> Self {
        let sky = (stage.sky >= Self::LEAST).then_some([0.0, stage.sky]);
        Self {
            rows: [sky, stage.water, stage.ground],
            across: stage.across,
        }
    }

    pub fn get(&self, band: Band) -> Option<[f32; 2]> {
        self.rows[band as usize]
    }

    /// Whether birds can swim or walk somewhere.
    pub fn has_surface(&self) -> bool {
        let [_, water, ground] = self.rows;
        water.or(ground).is_some()
    }

    /// Takes a band away, or puts it where no other one is.
    pub fn toggle(&mut self, band: Band) {
        if self.rows[band as usize].take().is_some() {
            return;
        }
        if !self.has_surface() {
            self.across = [0.0, 1.0];
        }
        let mut others = Vec::from_iter(self.rows.iter_mut().flatten());
        others.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut gaps = Vec::new();
        let mut top = 0.0;
        for [upper, lower] in others.iter().map(|other| **other) {
            gaps.push([top, upper]);
            top = lower;
        }
        gaps.push([top, 1.0]);
        let height = |[upper, lower]: [f32; 2]| lower - upper;
        let largest = |all: &[[f32; 2]]| {
            let all = all.iter().enumerate();
            let largest = all.max_by(|a, b| height(*a.1).total_cmp(&height(*b.1)));
            largest.map_or(0, |(k, _)| k)
        };
        let is_sky = band == Band::Sky;
        let k = if is_sky { 0 } else { largest(&gaps) };
        let mut gap = gaps[k];
        if height(gap) < 2.0 * Self::LEAST {
            // Another one gives half of its room.
            let all = Vec::from_iter(others.iter().map(|other| **other));
            let other = &mut *others[if is_sky { 0 } else { largest(&all) }];
            let middle = (other[0] + other[1]) / 2.0;
            if is_sky {
                gap = [0.0, middle];
                other[0] = middle;
            } else {
                gap = [middle, other[1]];
                other[1] = middle;
            }
        }
        let high = height(gap).min(Self::USUAL);
        self.rows[band as usize] = Some(match band {
            Band::Sky => [0.0, high],
            _ => [gap[1] - high, gap[1]],
        });
    }

    /// The edges that can be moved, with the number of each in its band.
    pub fn edges(&self) -> impl Iterator<Item = (Band, usize, f32)> + '_ {
        let edges = Band::ALL.into_iter().flat_map(|band| {
            let own = self
                .get(band)
                .into_iter()
                .flat_map(|own| [(0, own[0]), (1, own[1])]);
            own.map(move |(edge, at)| (band, edge, at))
        });
        edges.filter(|(band, edge, _)| (*band, *edge) != (Band::Sky, 0))
    }

    /// Moves an edge as far as there is room.
    pub fn move_edge(&mut self, band: Band, edge: usize, to: f32) {
        let Some([upper, lower]) = self.get(band) else {
            return;
        };
        let others = Band::ALL.into_iter().filter(|other| *other != band);
        let others = others.filter_map(|other| self.get(other));
        let [least, most] = match edge {
            0 => {
                let above = others.map(|other| other[1]).filter(|end| *end <= upper);
                [above.fold(0.0, f32::max), lower - Self::LEAST]
            }
            _ => {
                let below = others.map(|other| other[0]).filter(|begin| *begin >= lower);
                [upper + Self::LEAST, below.fold(1.0, f32::min)]
            }
        };
        if let Some(own) = &mut self.rows[band as usize] {
            own[edge] = to.clamp(least.min(most), most);
        }
    }

    /// The stage in this photo. `birds` are those in the photo, see [`Stage::birds`].
    pub fn stage(&self, ratio: f32, birds: Vec<[f32; 4]>) -> Stage {
        let sky = self.get(Band::Sky).map(|[_, end]| end);
        let [water, ground] = [Band::Water, Band::Ground].map(|band| self.get(band));
        Stage {
            across: self.across,
            ..Stage::by_hand(sky, water, ground, ratio, birds)
        }
    }
}

/// The kind of file that a scene or an animation is saved as.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileKind {
    /// The best moment of a scene.
    Picture,
    #[default]
    Gif,
    /// Draws the animation on a canvas in somebody's own page.
    Script,
    /// The same with a page around it.
    Page,
}

impl FileKind {
    /// Only a scene can be a picture here, and only birds that move can be something else.
    pub const ALL: [Self; 4] = [Self::Picture, Self::Gif, Self::Script, Self::Page];

    pub fn title(self) -> &'static str {
        match self {
            Self::Picture => "Picture",
            Self::Gif => "GIF",
            Self::Script => "Script",
            Self::Page => "Web page",
        }
    }

    /// As it is called in a sentence.
    pub fn noun(self) -> &'static str {
        match self {
            Self::Picture => "picture",
            Self::Gif => "GIF",
            Self::Script => "script",
            Self::Page => "page",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Picture => "jpg",
            Self::Gif => "gif",
            Self::Script => "js",
            Self::Page => "html",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            Self::Picture => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Script => "text/javascript",
            Self::Page => "text/html",
        }
    }

    /// Its kind for the library, if a browser draws it.
    pub fn live(self) -> Option<live::Kind> {
        match self {
            Self::Picture | Self::Gif => None,
            Self::Script => Some(live::Kind::Script),
            Self::Page => Some(live::Kind::Page),
        }
    }
}

/// What the buttons in the strip ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Make {
    /// Plays or pauses.
    Play,
    Seeds,
    Pace(Pace),
    /// The best places for the birds that are in the scene.
    Arrange,
    File(FileKind),
    /// Stops making a file, or forgets the finished one.
    NoFile,
}

#[cfg(test)]
mod tests {
    use beaker_animation::Wind;

    use super::*;
    use crate::examples;
    use crate::work::cuts::Survey;

    #[test]
    fn bands_never_overlap() {
        let orders = [
            [Band::Sky, Band::Water, Band::Ground],
            [Band::Ground, Band::Sky, Band::Water],
            [Band::Water, Band::Ground, Band::Sky],
        ];
        for order in orders {
            let mut bands = Bands::default();
            for band in order {
                bands.toggle(band);
                // Each one takes all the room that it can get.
                for (edge, to) in [(0, -1.0), (1, 2.0)] {
                    bands.move_edge(band, edge, to);
                }
                let mut all = Vec::from_iter(Band::ALL.iter().filter_map(|band| bands.get(*band)));
                all.sort_by(|a, b| a[0].total_cmp(&b[0]));
                assert!(
                    all.iter().all(|[a, b]| b - a >= Bands::LEAST - 1e-6),
                    "{all:?}"
                );
                assert!(all.windows(2).all(|two| two[0][1] <= two[1][0]), "{all:?}");
                assert!(all[0][0] >= 0.0 && all[all.len() - 1][1] <= 1.0);
            }
            assert_eq!(bands.get(Band::Sky).unwrap()[0], 0.0);
            assert_eq!(bands.edges().count(), 5);
            bands.toggle(Band::Water);
            assert_eq!(bands.get(Band::Water), None);
        }
    }

    /// So whoever only looks at the edges changes nothing.
    #[test]
    fn bands_are_where_beaker_sees_them() {
        for example in examples::list() {
            let survey = Survey {
                photo: 0,
                path: example.path().into(),
                ratio: 1.5,
                birds: Vec::new(),
            };
            let stage = examples::stage(&survey).expect("beaker has looked at it");
            let own = Bands::of(&stage).stage(stage.ratio, Vec::new());
            let places = |stage: &Stage| (stage.sky, stage.water, stage.ground, stage.across);
            assert_eq!(places(&own), places(&stage), "{}", example.file);
        }
    }

    #[test]
    fn an_edge_stops_at_the_next_one() {
        let mut bands = Bands::default();
        bands.toggle(Band::Ground);
        bands.toggle(Band::Sky);
        let [far, near] = bands.get(Band::Ground).unwrap();
        bands.move_edge(Band::Sky, 1, 0.9);
        assert_eq!(bands.get(Band::Sky), Some([0.0, far]));
        bands.move_edge(Band::Ground, 0, 0.99);
        assert_eq!(bands.get(Band::Ground), Some([near - Bands::LEAST, near]));
        let stage = bands.stage(1.5, Vec::new());
        assert_eq!((stage.sky, stage.water), (far, None));
    }

    #[test]
    fn a_knob_has_round_values_up_to_what_the_library_allows() {
        for knob in [Knob::Often, Knob::Speed, Knob::Much, Knob::Wind] {
            let marks = Marks::of(knob).unwrap();
            let of = |mut motion: Motion| *motion.part(knob);
            let ends = [(Lively::LEAST, 0), (Lively::MOST, 1)].map(|(lively, end)| {
                of(Motion {
                    lively,
                    wind: Wind::STRENGTHS[end],
                    ..Motion::default()
                })
            });
            let [least, most, step] = marks.range();
            assert_eq!([least, most].map(|at| marks.value(at)), ends, "{knob:?}");
            assert!(marks.0.contains(&of(Motion::default())));
            // Each key goes on, in both directions.
            for (from, by) in [(least, step), (most, -step)] {
                let (mut place, mut value) = (from, marks.value(from));
                while (least..most).contains(&(place + by)) {
                    let next = marks.value(place + by);
                    assert!((next - value) * by > 0.0, "{knob:?}: {value}, {next}");
                    (place, value) = (marks.place(next), next);
                }
            }
        }
    }
}
