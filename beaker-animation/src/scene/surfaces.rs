//! Where the sky, the water and the ground are in somebody's own photo. `models/detector/training/stages/README.md` describes
//! the model that sees them in the cells of a photo, and how these rules were tested: they are those of `bands.py` there.

use std::ops::Range;

use super::{Stage, Tones};

/// The model looks at so many cells from the left to the right, and from the top to the bottom.
pub const CELLS: usize = 40;
/// A cell has 2.5% of the height, so the bands are read from a larger map.
const SIDE: usize = 160;
/// In percent, how sure the model has to be of water and ground. High grass is the most common reason why it isn't.
const SURE: f32 = 80.0;
/// A band of ground continues toward the camera where the model is only this sure, as on a meadow that gets rougher.
const LIKELY: f32 = 50.0;
/// A row belongs to a band if so many percent of its width are water or ground, and to the sky from so many on.
const FULL: usize = 95;
const MOSTLY_SKY: usize = 75;
/// Lower bands have no room for birds, in percent of the height.
const LEAST: usize = 6;
/// The bands can have all of the width, or so many percent of it if that makes them larger by [`GAIN`].
const WIDTHS: [usize; 3] = [100, 80, 60];
const GAIN: usize = 5;
/// Where the horizon is, as a fraction of the way from the far edge up to the sky, and above the far edge if there is no sky.
const BETWEEN: f32 = 0.4;
const ABOVE: f32 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Sky,
    Water,
    Ground,
    Other,
}

/// In the order of the model.
const KINDS: [Kind; 4] = [Kind::Sky, Kind::Water, Kind::Ground, Kind::Other];

struct Cell {
    kind: Kind,
    /// How sure the model is, in percent.
    chance: f32,
    /// Whether it is behind a bird, where nobody can see what it is.
    is_hidden: bool,
}

struct Map(Vec<Cell>);

impl Map {
    fn new(chances: &[f32], birds: &[[f32; 4]]) -> Self {
        // Between the middles of two cells, the logarithms of the chances change evenly.
        let logs = Vec::from_iter(chances.iter().map(|chance| libm::logf(chance.max(1e-12))));
        let between = |at: usize| {
            let at = ((at as f32 + 0.5) * CELLS as f32 / SIDE as f32 - 0.5).max(0.0);
            let first = at as usize;
            (first, (first + 1).min(CELLS - 1), at.fract())
        };
        let cell = |k: usize| {
            let (row, column) = (k / SIDE, k % SIDE);
            let ((top, bottom, down), (left, right, across)) = (between(row), between(column));
            let value = |kind: usize| {
                let at = |row, column| logs[(kind * CELLS + row) * CELLS + column];
                let in_row = |row| at(row, left) * (1.0 - across) + at(row, right) * across;
                in_row(top) * (1.0 - down) + in_row(bottom) * down
            };
            let values: [f32; 4] = std::array::from_fn(value);
            let best = (1..4).fold(0, |best, k| if values[k] > values[best] { k } else { best });
            let all = values.map(|value| libm::expf(value - values[best]));
            let is_behind = |[x0, y0, x1, y1]: &[f32; 4]| {
                let within = |at: usize, from: f32, to: f32| {
                    let [from, to] = [from, to].map(|edge| edge * SIDE as f32);
                    at as f32 + 1.0 > from && (at as f32) < to
                };
                within(column, *x0, *x1) && within(row, *y0, *y1)
            };
            Cell {
                kind: KINDS[best],
                chance: 100.0 / all.iter().sum::<f32>(),
                is_hidden: birds.iter().any(is_behind),
            }
        };
        Self((0..SIDE * SIDE).map(cell).collect())
    }

    /// Whether so many percent of a row are of this kind, as far as no birds hide it, and the model is so `sure` of them. Nobody
    /// knows that of a row that is mostly hidden.
    fn is(
        &self,
        kind: Kind,
        sure: f32,
        percent: usize,
        row: usize,
        columns: &Range<usize>,
    ) -> bool {
        let cells = &self.0[row * SIDE..][columns.clone()];
        let seen = cells.iter().filter(|cell| !cell.is_hidden);
        let (all, found) = seen.fold((0, 0), |(all, found), cell| {
            let is_it = cell.kind == kind && cell.chance >= sure;
            (all + 1, found + usize::from(is_it))
        });
        10 * all > 3 * cells.len() && 100 * found >= percent * all
    }

    /// The rough height of the camera's eyes. If there is sky, it is between the end of the sky and the far edge of the water or
    /// the ground, and else somewhat above the far edge. A lake with hills behind it begins at the water.
    fn horizon(&self) -> Option<f32> {
        let is_half = |kind, row| self.is(kind, 0.0, 50, row, &(0..SIDE));
        let first = |kind| (0..SIDE).find(|row| is_half(kind, *row));
        let (water, ground) = (first(Kind::Water), first(Kind::Ground));
        let at_top = SIDE / 10;
        let sky = (0..at_top).filter(|row| is_half(Kind::Sky, *row)).count();
        let has_sky = 2 * sky > at_top;
        let height = |row: usize| row as f32 / SIDE as f32;
        let end = (0..SIDE).find(|row| !is_half(Kind::Sky, *row));
        let end = has_sky.then(|| height(end.unwrap_or(SIDE)));
        horizon(end, water.map(height), ground.map(height))
    }
}

/// See [`Map::horizon`]. These are the end of the sky and the far edges of the water and the ground.
fn horizon(sky: Option<f32>, water: Option<f32>, ground: Option<f32>) -> Option<f32> {
    let Some(sky) = sky else {
        let far = water.into_iter().chain(ground).reduce(f32::min)?;
        return Some(far - ABOVE);
    };
    let far = water.or(ground)?;
    Some(far - BETWEEN * (far - sky).max(0.0))
}

/// The longest run of rows that are good, if it is high enough for birds.
fn longest(is_good: impl Fn(usize) -> bool) -> Option<Range<usize>> {
    let mut best = 0..0;
    let mut start = 0;
    for row in 0..SIDE {
        if !is_good(row) {
            start = row + 1;
        } else if row + 1 - start > best.len() {
            best = start..row + 1;
        }
    }
    (100 * best.len() >= LEAST * SIDE).then_some(best)
}

impl Stage {
    /// The stage in a photo in which a person has said where the sky ends, and where the water and the ground are.
    pub fn by_hand(
        sky: Option<f32>,
        water: Option<[f32; 2]>,
        ground: Option<[f32; 2]>,
        ratio: f32,
        birds: Vec<[f32; 4]>,
    ) -> Self {
        let far = |band: Option<[f32; 2]>| band.map(|[far, _]| far);
        Self {
            scenery: None,
            ratio,
            sky: sky.unwrap_or(0.0),
            water,
            ground,
            across: [0.0, 1.0],
            horizon: horizon(sky, far(water), far(ground)),
            eye: None,
            light: None,
            habitats: Vec::new(),
            birds,
            traits: Vec::new(),
            cover: None,
            perches: Vec::new(),
            tones: Tones::default(),
        }
    }

    /// The stage in a photo. The model gives the chances of sky, water, ground and something else, each for [`CELLS`] rows of as
    /// many cells. They can be followed by the [`Tones::values`] of the photo. The birds are those in the photo, as in
    /// [`Stage::birds`]. What is unsure is neither water nor ground, so a good photo can have none of them, and people have to be able
    /// to add them.
    pub fn of_photo(chances: &[f32], ratio: f32, birds: Vec<[f32; 4]>) -> Self {
        let (chances, tones) = chances.split_at(KINDS.len() * CELLS * CELLS);
        let mut map = Map::new(chances, &birds);
        let horizon = map.horizon();
        // Ground above the horizon is the slope of a hill, on which nothing would seem to stand.
        let above = horizon.map_or(0.0, |horizon| (horizon * SIDE as f32).round().max(0.0));
        for (k, cell) in map.0.iter_mut().enumerate() {
            if cell.kind != Kind::Sky && (k / SIDE) < above as usize {
                cell.kind = Kind::Other;
            }
        }
        let parts = WIDTHS.iter().flat_map(|width| {
            let count = width * SIDE / 100;
            let starts = (0..=SIDE - count).step_by(SIDE / 20);
            starts.map(move |left| left..left + count)
        });
        // It is the part of the width with the largest bands.
        let mut best = (0, 0..SIDE, [None, None]);
        for part in parts {
            let band = |kind| longest(|row| map.is(kind, SURE, FULL, row, &part));
            let mut found = [Kind::Water, Kind::Ground].map(band);
            if let Some(ground) = &mut found[1] {
                let is_likely = |row: &usize| map.is(Kind::Ground, LIKELY, FULL, *row, &part);
                ground.end += (ground.end..SIDE).take_while(is_likely).count();
            }
            let rows: usize = found.iter().flatten().map(Range::len).sum();
            let area = rows * part.len();
            if 100 * area > (100 + GAIN) * best.0 {
                best = (area, part, found);
            }
        }
        let (_, part, [water, ground]) = best;
        // Birds that hide a few rows of the sky don't end it.
        let hides = |row: usize| {
            let cells = &map.0[row * SIDE..][part.clone()];
            let hidden = cells.iter().filter(|cell| cell.is_hidden).count();
            10 * hidden > 7 * cells.len()
        };
        let ends = |row: &usize| !map.is(Kind::Sky, 0.0, MOSTLY_SKY, *row, &part) && !hides(*row);
        let edge = |at: usize| at as f32 / SIDE as f32;
        let edges = |band: Range<usize>| [edge(band.start), edge(band.end)];
        Self {
            scenery: None,
            ratio,
            sky: edge((0..SIDE).find(ends).unwrap_or(SIDE)),
            water: water.map(edges),
            ground: ground.map(edges),
            across: edges(part),
            horizon,
            eye: None,
            light: None,
            habitats: Vec::new(),
            birds,
            traits: Vec::new(),
            cover: None,
            perches: Vec::new(),
            tones: Tones::from_values(tones.iter().map(|value| *value as u8)),
        }
    }
}
