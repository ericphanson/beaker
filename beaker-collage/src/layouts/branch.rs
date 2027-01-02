//! A few birds on a bough from an old print, and maybe on a second one. Most of the picture is left to the plant and the sky.
//!
//! There is no best picture. The places come from the dice, and the first ones are taken in which nothing is wrong: no bird
//! touches another or leaves the canvas, and nobody sees where the bough ends.

use anyhow::Result;

use super::foot::{foot, stance};
use super::{Arranged, Task};
use crate::aim::{Aiming, Look};
use crate::bird::Bird;
use crate::bough::{Bough, Planted, Seat, Stand, Twig, MOST};
use crate::decor::{Decoration, Site};
use crate::dial::{Dial, Dials};
use crate::flaw::LEFT_OUT;
use crate::geometry::{wrap, Dice, Point, Rect};
use crate::place::{Place, Posed};
use crate::pose::{Habitat, Pose};
use crate::reason::{number, Reason, Source};
use crate::setting::Setting;
use crate::{Gaze, Layout, Style};

/// For the sizes of the birds: how much heads count.
const HEADS: f32 = 0.3;
/// So many birds have room on one bough.
const ONE: usize = 5;
/// How many birds there are if somebody has more of them.
const SOME: [usize; 4] = [2, 3, 3, 4];
/// More birds than this are smaller.
const FEW: usize = 4;
/// How often there are two boughs, if one would be enough for two or more birds.
const SECOND: f32 = 0.2;
/// How often a plant that lies on the ground is the only one, compared with others.
const LOW: f32 = 0.5;
/// A bird that is heavier than this, in grams, suits a rock better than a bough, which has only this part of its usual chance.
const LARGE: f32 = 700.0;
const TOO_LARGE: f32 = 0.05;
/// The same for a plant on which there is no room for all birds.
const TOO_SMALL: f32 = 0.02;
/// The size of a bird that goes with the widths of [`Stand`], compared with the side of a square that is as large as the
/// canvas. Larger birds sit on a larger bough, but it grows less than they do.
const BIRD: f32 = 0.095;
const GROWS: f32 = 0.5;
/// How far birds sit from each other on the same twig, in sizes of a bird.
const APART: f32 = 1.3;
const TRIES: usize = 400;
/// A plant that is wider than this fills the picture, so that there is no room for a second one.
const FULL: f32 = 1.2;
/// How much of the box of one plant can be in that of another.
const CROSSED: f32 = 0.2;
/// Birds are larger on a plant that fills the picture, where they would be lost among the leaves.
const ON_LARGE: f32 = 0.8;
/// A second plant without a bird is as bad as this, in sizes of a bird.
const EMPTY: f32 = 0.3;
/// What is hardly seen, in sizes of a bird.
const GOOD: f32 = 0.04;
/// The least gaps between birds, in sizes of a bird, for the places that each bird tries. Most birds have room around them, but
/// some sit side by side.
const GAPS: [f32; 7] = [1.0, 0.7, 0.4, 0.12, 0.12, 0.12, 0.12];
/// The same for the edge of the canvas.
const EDGE: f32 = 0.2;
/// How far a bird leans on a slope, as a fraction of the slope.
const LEANS: f32 = 0.35;
/// After this part of the tries, the birds get smaller, down to this.
const LATE: f32 = 0.4;
/// Birds that somebody has made larger look for other places if they have less room than this.
const TIGHT: f32 = 0.5;
const SMALLER: f32 = 0.5;

/// The number of birds that would fill the same part of the canvas if all of them were as large as these. Somebody wants so
/// many of them.
pub(crate) fn usual(count: usize, wanted: usize) -> f32 {
    let count = if count > MOST { FEW.max(wanted) } else { count };
    let more = count.saturating_sub(FEW) as f32;
    count.min(FEW) as f32 + 0.5 * more
}

/// The positions of the birds for which there is room, if there are so many birds `in_all`. Those that were photographed on a
/// branch come first more often than others, and all that somebody wants, for which it says `true`, are there.
pub(crate) fn some(birds: &[(&Bird, bool)], in_all: usize, seed: u64) -> Vec<usize> {
    let mut dice = Dice::new(seed.wrapping_mul(0x5bd1_e995));
    let wanted = birds.iter().filter(|(_, is_wanted)| *is_wanted).count();
    let count = match in_all {
        count if count <= MOST => count,
        _ => SOME[dice.below(SOME.len())].max(wanted),
    };
    let mut order = Vec::from_iter(birds.iter().enumerate().map(|(k, (bird, is_wanted))| {
        let chance = match bird.about.pose {
            Some(Pose::InVegetation) => 1.0,
            Some(Pose::OnStructure) => 0.7,
            Some(Pose::OnGround) | None => 0.5,
            Some(Pose::InWater | Pose::Flying) => 0.1,
        };
        // The one with the highest number comes first as often as it has a share in the sum of all.
        let first = libm::powf(dice.roll().max(1e-6), 1.0 / chance);
        (k, if *is_wanted { 1.0 + first } else { first })
    }));
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut some = Vec::from_iter(order.into_iter().take(count).map(|(k, _)| k));
    some.sort_unstable();
    some
}

/// A plant that has places for birds.
pub(crate) type Plant = (Decoration, &'static Bough);

/// A plant on the canvas.
pub(crate) type Grown = (Planted, &'static Bough);

/// One way to arrange everything.
struct Planting {
    /// In sizes of a bird.
    bad: f32,
    /// The birds, and the numbers of their perches.
    places: Vec<(Place, usize)>,
    boughs: Vec<Grown>,
}

/// How large plants and birds are, compared with what is usual.
#[derive(Clone, Copy, PartialEq)]
struct Sizes {
    plants: f32,
    birds: f32,
}

const USUAL: Sizes = Sizes {
    plants: 1.0,
    birds: 1.0,
};

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let dials = &task.style.dials;
    let mut dice = Dice::new(task.style.seed);
    let is_right = dice.roll() < 0.5;
    let is_right = dials.is_on(Dial::Right).unwrap_or(is_right);
    let (mut plants, more) = plants(task, &mut dice);

    let mut seated = Seated::new(task, task.even(HEADS));
    let mut found = seated.search(&plants, is_right, USUAL)?;
    if let Some(more) = more.filter(|_| found.bad > GOOD) {
        // All of these birds have no room on one plant.
        let other = seated.search(&[plants[0], more], is_right, USUAL)?;
        if other.bad < found.bad {
            plants.push(more);
            found = other;
        }
    }
    let size = |dial: Dial| dials.get(dial).unwrap_or(1.0);
    let sizes = Sizes {
        plants: size(Dial::Zoom),
        birds: size(Dial::Size),
    };
    if sizes != USUAL {
        // Somebody who turns these knobs sees the same picture as long as it looks good.
        found = seated.resized(&found, sizes);
        if found.bad > TIGHT {
            let other = seated.search(&plants, is_right, sizes)?;
            found = if other.bad < found.bad { other } else { found };
        }
    }
    let Planting { places, boughs, .. } = found;
    let places = Vec::from_iter(places.into_iter().map(|(place, _)| place));
    let looks = places.iter().map(|place| wanted(task, place));
    let boughs = boughs.into_iter().map(|(planted, _)| planted).collect();
    let number = |dial: Dial, plant: Option<&Plant>| {
        let name = plant.map_or("none", |(plant, _)| plant.name());
        dial.value(name).unwrap_or_default()
    };
    let chosen = [
        (Dial::Bough, number(Dial::Bough, plants.first())),
        (Dial::Second, number(Dial::Second, plants.get(1))),
        (Dial::Right, f32::from(is_right)),
    ];
    let setting = Setting {
        boughs,
        dials: Dials::from_iter(chosen),
        ..Setting::default()
    };
    Ok(Arranged {
        looks: looks.collect(),
        places,
        center: task.canvas / 2.0,
        setting,
        ..Arranged::default()
    })
}

/// Where the bird in this place should look. `None` if it looks out of the picture by chance, see [`Seated::sitting`].
fn wanted(task: &Task, place: &Place) -> Option<Look> {
    let is_left = place.at.x < task.canvas.x / 2.0;
    let inward = if is_left { 0.0 } else { 180.0 };
    match task.style.gaze {
        Gaze::In | Gaze::Around => {
            let gaze = task.birds[place.bird].gaze;
            let off = |gaze| wrap(place.direction(gaze) - inward).abs();
            let is_in = gaze.is_none_or(|gaze| off(gaze) < 90.0);
            is_in.then_some(Look::Toward(inward))
        }
        Gaze::Out => Some(Look::Toward(inward + 180.0)),
        _ => Some(task.look(task.canvas / 2.0, 0.0)),
    }
}

/// Why a bird isn't upright.
pub(crate) fn why_leans(place: &Place) -> Option<Reason> {
    /// Nobody asks about less, in degrees.
    const LEANS: f32 = 6.0;
    let reason = Reason::new("Slope of the twig", Source::Stage, "Leans to one side");
    (place.turn.abs() > LEANS).then(|| reason.because("the twig slopes there"))
}

/// Why a bird is there, or not, if there is only room for `count` of them.
pub(crate) fn why_some(
    bird: &Bird,
    is_there: bool,
    is_wanted: bool,
    count: usize,
) -> Option<Reason> {
    let so = "On the branch";
    match (is_there, bird.about.pose) {
        (false, _) => {
            let birds = if count == 1 { "bird" } else { "birds" };
            let room = format!("there is only room for {} {birds}", number(count));
            let reason = Reason::new("Branch is full", Source::Chance, LEFT_OUT);
            Some(reason.because(&format!("{room}, and chance decided")))
        }
        (true, _) if is_wanted => {
            Some(Reason::new("Your choice", Source::Person, so).because("you chose it"))
        }
        (true, Some(pose @ Pose::InVegetation)) => {
            Some(Reason::of_pose(pose, bird.about.pose_sure, so))
        }
        _ => None,
    }
}

/// One or two plants: those that somebody has chosen, or others that suit most of the birds. And maybe one more in case that
/// there isn't enough room for the birds.
fn plants(task: &Task, dice: &mut Dice) -> (Vec<Plant>, Option<Plant>) {
    let all = Vec::from_iter(all());
    let suits = Suits::new(&task.birds);
    let any = |first: Option<&Plant>, dice: &mut Dice| {
        // One of two stands on the ground, and the other one is in the air.
        let can_be = |plant: &&Plant| {
            first.is_none_or(|first| is_low(first) != is_low(plant) && plant.1.stand.width < FULL)
        };
        // More birds than one plant holds need room for a second one.
        let is_enough = |plant: &&Plant| task.birds.len() <= ONE || plant.1.stand.width < FULL;
        suits.one_of(all.iter().filter(can_be).filter(is_enough), dice)
    };
    // `Some(None)` for no second one
    let own = |dial: Dial| {
        let name = dial.text(task.style.dials.choice(dial)? as f32 + 1.0);
        Some(all.iter().find(|(plant, _)| plant.name() == name))
    };
    let first = own(Dial::Bough).flatten().copied();
    // The dice roll in any case, so that the choice of one bough doesn't change the other.
    let other = any(None, dice);
    let first = first.unwrap_or(other);
    let has_two = dice.roll() < SECOND && task.birds.len() > 1 || task.birds.len() > ONE;
    let has_two = has_two && first.1.stand.width < FULL;
    let other = any(Some(&first), dice);
    match own(Dial::Second) {
        Some(own) => ([first].into_iter().chain(own.copied()).collect(), None),
        None if has_two => (vec![first, other], None),
        None => (vec![first], (first.1.stand.width < FULL).then_some(other)),
    }
}

/// All plants on which birds can sit.
fn all() -> impl Iterator<Item = Plant> {
    Decoration::ALL.iter().filter_map(|plant| {
        let bough = plant.origin().bough.as_ref()?;
        Some((*plant, bough))
    })
}

/// A plant on which birds can sit, and which suits them. Another seed can give another one.
pub fn suiting(birds: &[&Bird], seed: u64) -> Decoration {
    let all = Vec::from_iter(all());
    let mut dice = Dice::new(seed.wrapping_mul(0x27d4_eb2f));
    // Birds that were photographed on the ground look better on a log than on a twig.
    let sitting = |plant: &Plant| {
        let holds = plant.1.perches.iter().map(|twig| twig.holds);
        let holds = holds.fold(0.0, f32::max);
        let sits = |bird: &&&Bird| match bird.about.pose {
            Some(Pose::Flying) => false,
            Some(Pose::OnGround | Pose::InWater) => is_low(plant),
            _ => mass(bird) <= holds,
        };
        birds.iter().filter(sits).count()
    };
    let most = all.iter().map(sitting).max().unwrap_or(0);
    let good = all.iter().filter(|plant| 2 * sitting(plant) >= most);
    Suits::new(birds).one_of(good, &mut dice).0
}

/// About how many birds have room on these plants.
pub fn room_on(planted: &[Planted]) -> usize {
    let boughs = planted
        .iter()
        .filter_map(|one| one.decoration.origin().bough.as_ref());
    let room = |bough| (room(bough).ceil() as usize).min(FEW);
    boughs.map(room).sum::<usize>().min(MOST)
}

/// The size that birds should have on these plants if there are so many of them, in pixels.
pub fn size_on(planted: &[Planted], count: usize, canvas: Point) -> f32 {
    let boughs = planted
        .iter()
        .filter_map(|one| one.decoration.origin().bough.as_ref());
    let widest = boughs.map(|bough| bough.stand.width).fold(1.0, f32::max);
    let many = usual(count.max(2), 0);
    let room = Style::of(Layout::Branch).covered() * canvas.x * canvas.y / many;
    room.sqrt() * libm::powf(widest, ON_LARGE)
}

/// A seat for each of some birds on plants that have their places already, as in a collage: nobody touches or hides anybody,
/// and another seed gives other seats. `sizes` are in pixels, for example those of [`size`](size_on). Without enough room, all
/// birds are smaller.
pub fn seats(
    birds: Vec<&Bird>,
    sizes: Vec<f32>,
    planted: &[Planted],
    canvas: Point,
    seed: u64,
) -> Vec<Seat> {
    let count = birds.len();
    let task = Task {
        weights: vec![1.0; count],
        sizes: vec![1.0; count],
        largest: vec![f32::MAX; count],
        usual: 1.0,
        sides: vec![None; count],
        canvas,
        near: None,
        style: Style::of(Layout::Branch),
        progress: &|_| Ok(()),
        birds,
    };
    let boughs = planted.iter().filter_map(|planted| {
        let bough = planted.decoration.origin().bough.as_ref()?;
        Some((*planted, bough))
    });
    let boughs = Vec::from_iter(boughs);
    let mut seated = Seated::new(&task, sizes);
    let mut dice = Dice::new(seed.wrapping_mul(0x1656_67b1));
    let mut best: Option<(f32, Vec<Seat>)> = None;
    for k in 0..TRIES {
        seated.larger = smaller(k as f32 / TRIES as f32);
        let (places, bad) = seated.on(&boughs, &mut dice, f32::INFINITY);
        if best.as_ref().is_none_or(|(least, _)| bad < *least) {
            let seats = places.into_iter().map(|(place, twig)| Seat {
                place,
                at: place.frame().to_canvas(seated.feet[place.bird]),
                twig,
            });
            best = Some((bad, seats.collect()));
        }
        if bad <= GOOD {
            break;
        }
    }
    best.map_or(Vec::new(), |(_, seats)| seats)
}

/// How much smaller birds are after this part of the tries.
fn smaller(part: f32) -> f32 {
    let late = ((part - LATE) / (1.0 - LATE)).max(0.0);
    1.0 + (SMALLER - 1.0) * late
}

fn is_low(plant: &Plant) -> bool {
    plant.0.origin().site == Site::Ground
}

/// What decides which plants suit some birds.
struct Suits {
    habitats: Vec<Habitat>,
    is_large: bool,
    count: f32,
}

impl Suits {
    fn new(birds: &[&Bird]) -> Self {
        let habitats = birds.iter().filter_map(|bird| Habitat::of(&bird.about));
        Self {
            habitats: habitats.collect(),
            is_large: birds.iter().any(|bird| mass(bird) > LARGE),
            count: birds.len() as f32,
        }
    }

    /// How likely a plant is, compared with others.
    fn chance(&self, plant: &Plant) -> f32 {
        let has = |habitat: &&Habitat| plant.0.origin().habitats.contains(habitat);
        let suiting = self.habitats.iter().filter(has).count() as f32;
        let site = match (is_low(plant), self.is_large) {
            (true, false) => LOW,
            (false, true) => TOO_LARGE,
            _ => 1.0,
        };
        let room = room(plant.1);
        let is_small = room.ceil() < self.count;
        let small = if is_small { TOO_SMALL } else { 1.0 };
        let room = (room / self.count).min(1.0);
        site * small * room * room * (0.4 + suiting / self.habitats.len().max(1) as f32)
    }

    /// Each of them as often as its chance says.
    fn one_of<'a>(&self, plants: impl Iterator<Item = &'a Plant>, dice: &mut Dice) -> Plant {
        // As in `some`, the one with the highest number comes first.
        let drawn = plants.map(|plant| {
            let number = libm::logf(dice.roll().max(1e-6)) / self.chance(plant);
            (*plant, number)
        });
        let first = drawn.max_by(|a, b| a.1.total_cmp(&b.1));
        first.expect("there are several plants").0
    }
}

/// In grams, or 0 if nobody knows.
fn mass(bird: &Bird) -> f32 {
    let names = bird.about.names.as_ref();
    names
        .and_then(|names| names.traits)
        .map_or(0.0, |traits| traits.mass)
}

/// About how many birds have room on a plant.
fn room(bough: &Bough) -> f32 {
    let birds = bough.perches.iter().map(|twig| {
        let parts = twig.line.windows(2);
        let long = parts.map(|part| libm::hypotf(part[1][0] - part[0][0], part[1][1] - part[0][1]));
        1.0 + long.sum::<f32>() * bough.stand.width / (APART * BIRD)
    });
    birds.sum()
}

/// A place for a plant. Later tries, for which `part` is larger, go farther from the one that is usual for it.
pub(crate) fn planted(
    (decoration, bough): Plant,
    canvas: Point,
    wide: f32,
    is_right: bool,
    is_alone: bool,
    part: f32,
    dice: &mut Dice,
) -> Planted {
    let Stand { at, width, turn } = bough.stand;
    let side = (canvas.x * canvas.y).sqrt();
    let is_low = decoration.origin().site == Site::Ground;
    let mut near = |by: f32| dice.between(-by, by);
    let mut x = at[0] + near(0.03);
    let mut y = at[1];
    if is_low {
        // One that is alone is in the middle, unless it is small.
        let away = if is_alone { 1.0 - width } else { 1.0 };
        x = 0.5 + away.clamp(0.0, 1.0) * (at[0] - 0.5) + near(0.1);
        y += near(0.03);
    } else {
        y += near(0.06 + 0.3 * part);
    }
    let is_mirrored = is_right != (at[0] > 0.5);
    // What is outside is as far outside on a high canvas as on a wide one.
    let across = |part: f32, long: f32| {
        let inside = part.clamp(0.0, 1.0);
        inside * long + (part - inside) * side
    };
    let width = (width * wide * (1.0 + near(0.1))).min(1.6 * canvas.x / side) * side;
    let turn = turn + near(7.0);
    Planted {
        decoration,
        at: Point::new(
            across(if is_mirrored { 1.0 - x } else { x }, canvas.x),
            across(y, canvas.y),
        ),
        width,
        turn: if is_mirrored { -turn } else { turn },
        is_mirrored,
    }
}

/// Whether somebody sees the cut end of a bough, or a log that is in the air.
pub(crate) fn ends((planted, bough): &Grown, canvas: Point) -> f32 {
    let bounds = planted.bounds(bough);
    let is_wrong = match planted.decoration.origin().site {
        Site::Ground => bounds.bottom < canvas.y,
        _ => Rect::of_size(canvas).contains(planted.at),
    };
    f32::from(is_wrong)
}

/// How much a plant is in front of others, if that is more than what looks natural.
pub(crate) fn crossing(one: &Grown, others: &[Grown], canvas: Point) -> f32 {
    let others = others.iter();
    let crossed = others.map(|other| (crossed(one, other, canvas) - CROSSED).max(0.0));
    crossed.sum()
}

/// How much of the smaller one of two plants is where the other one is. Their boxes are enough to see that.
fn crossed(one: &Grown, other: &Grown, canvas: Point) -> f32 {
    let seen = |a: Rect, b: Rect| Rect {
        left: a.left.max(b.left),
        top: a.top.max(b.top),
        right: a.right.min(b.right),
        bottom: a.bottom.min(b.bottom),
    };
    let area = |rect: Rect| (rect.right - rect.left).max(0.0) * (rect.bottom - rect.top).max(0.0);
    let [one, other] =
        [one, other].map(|(planted, bough)| seen(planted.bounds(bough), Rect::of_size(canvas)));
    area(seen(one, other)) / area(one).min(area(other)).max(1.0)
}

/// What is needed to let the birds sit down again and again.
struct Seated<'a, 'b> {
    task: &'a Task<'b>,
    /// Compared with each other.
    sizes: Vec<f32>,
    larger: f32,
    feet: Vec<Point>,
    /// How far apart they are.
    stances: Vec<f32>,
    posed: Vec<Posed<'b>>,
}

/// A perch, its line on the canvas, and the number of its plant.
type Perched = (&'static Twig, Vec<Point>, usize);

fn perches(boughs: &[Grown]) -> Vec<Perched> {
    let all = boughs.iter().enumerate().flat_map(|(k, (planted, bough))| {
        let perches = bough.perches.iter();
        perches.map(move |perch| {
            let line = perch.line.iter().map(|p| planted.to_canvas(bough, *p));
            (perch, Vec::from_iter(line), k)
        })
    });
    all.collect()
}

impl<'a, 'b> Seated<'a, 'b> {
    fn new(task: &'a Task<'b>, sizes: Vec<f32>) -> Self {
        let posed = |bird| Posed::new(bird, Place::new(0, Point::default(), 1.0), 0.0);
        Self {
            task,
            sizes,
            larger: 1.0,
            feet: task.birds.iter().map(|bird| foot(bird)).collect(),
            stances: task.birds.iter().map(|bird| stance(bird)).collect(),
            posed: task.birds.iter().map(|bird| posed(bird)).collect(),
        }
    }

    /// Looks for places for these plants and for the birds on them.
    fn search(&mut self, plants: &[Plant], is_right: bool, sizes: Sizes) -> Result<Planting> {
        let canvas = self.task.canvas;
        let side = (canvas.x * canvas.y).sqrt();
        let wide = sizes.plants * libm::powf(self.task.usual / side / BIRD, GROWS);
        let widest = plants.iter().map(|plant| plant.1.stand.width);
        let large = libm::powf(widest.fold(1.0, f32::max), ON_LARGE);
        let large = self.task.usual * sizes.birds * large;
        let mut best: Option<Planting> = None;
        for k in 0..TRIES {
            let part = k as f32 / TRIES as f32;
            (self.task.progress)(part)?;
            let seed = self.task.style.seed.wrapping_mul(TRIES as u64);
            let mut dice = Dice::new(seed.wrapping_add(k as u64));
            // The second one comes in from the other side.
            let sides = [is_right, !is_right].into_iter();
            let boughs = plants.iter().zip(sides);
            let is_alone = plants.len() == 1;
            let boughs = boughs.map(|(plant, is_right)| {
                let planted = planted(*plant, canvas, wide, is_right, is_alone, part, &mut dice);
                (planted, plant.1)
            });
            let boughs = Vec::from_iter(boughs);
            self.larger = large * smaller(part);
            let most = best.as_ref().map_or(f32::INFINITY, |best| best.bad);
            let (places, mut bad) = self.on(&boughs, &mut dice, most);
            bad += boughs.iter().map(|one| ends(one, canvas)).sum::<f32>();
            bad += crossing(&boughs[0], &boughs[1..], canvas);
            if best.as_ref().is_none_or(|best| bad < best.bad) {
                best = Some(Planting {
                    bad,
                    places,
                    boughs,
                });
            }
            if best.as_ref().is_some_and(|best| best.bad <= GOOD) {
                break;
            }
        }
        Ok(best.expect("there are some tries"))
    }

    /// The same with plants and birds of other sizes. Each bird holds the same point of its perch.
    fn resized(&mut self, found: &Planting, sizes: Sizes) -> Planting {
        let mut boughs = found.boughs.clone();
        for (planted, _) in &mut boughs {
            planted.width *= sizes.plants;
        }
        let perches = perches(&boughs);
        let (mut places, mut others, mut bad) = (Vec::new(), Vec::new(), 0.0);
        for &(mut place, perch) in &found.places {
            let foot = self.feet[place.bird];
            let stem = boughs[perches[perch].2].0.at;
            let held = stem + (place.frame().to_canvas(foot) - stem) * sizes.plants;
            place.size *= sizes.birds;
            place.at += held - place.frame().to_canvas(foot);
            bad += self.badness(place, &others, perch, &perches, GAPS[GAPS.len() - 1]);
            places.push((place, perch));
            others.push(place);
        }
        Planting {
            bad,
            places,
            boughs,
        }
    }

    /// A place for each bird, and how bad they are, in sizes of a bird. If that is more than `most`, nobody wants them, and the
    /// other birds get none.
    fn on(&mut self, boughs: &[Grown], dice: &mut Dice, most: f32) -> (Vec<(Place, usize)>, f32) {
        let view = Rect::of_size(self.task.canvas);
        let perches = perches(boughs);
        let mut taken = vec![0; perches.len()];
        let mut busy = vec![0; boughs.len()];
        let mut order = Vec::from_iter(0..self.sizes.len());
        for k in (1..order.len()).rev() {
            order.swap(k, dice.below(k + 1));
        }
        let (mut places, mut others) = (Vec::new(), Vec::new());
        let mut bad = 0.0;
        for bird in order {
            let size = self.sizes[bird] * self.larger;
            let chance = |(perch, others): (&Perched, &i32)| {
                let inside = perch.1.iter().filter(|p| view.grown(-size).contains(**p));
                let room = Rect::around(inside.copied()).size();
                let room = (room.length() / size).min(2.0);
                let room = if room.is_finite() { 0.3 + room } else { 0.0 };
                let mass = mass(self.task.birds[bird]).max(1.0);
                let holds = (perch.0.holds / mass).min(1.0);
                // There are better places than beside another bird, but sometimes two sit together.
                room * holds
                    * libm::powf(0.4, *others as f32)
                    * libm::powf(0.7, busy[perch.2] as f32)
            };
            let chances = Vec::from_iter(perches.iter().zip(&taken).map(chance));
            let mut found: Option<(f32, Place, usize)> = None;
            for gap in GAPS {
                let mut roll = dice.roll() * chances.iter().sum::<f32>();
                let perch = chances.iter().position(|chance| {
                    roll -= chance;
                    roll < 0.0
                });
                let perch = perch.unwrap_or(0);
                let place = self.sitting(bird, &perches[perch].1, dice);
                let worse = self.badness(place, &others, perch, &perches, gap);
                // What is too near for the first places can be right for the last ones.
                if found.as_ref().is_none_or(|(least, ..)| worse <= *least) {
                    found = Some((worse, place, perch));
                }
                if worse <= 0.0 {
                    break;
                }
            }
            if let Some((worse, place, perch)) = found {
                self.posed[bird].put(place);
                taken[perch] += 1;
                busy[perches[perch].2] += 1;
                places.push((place, perch));
                others.push(place);
                bad += worse;
            }
            if bad > most {
                break;
            }
        }
        let empty = busy.iter().filter(|count| **count == 0).count();
        (places, bad + EMPTY * empty as f32)
    }

    /// A bird somewhere on this line, which it holds with its feet.
    fn sitting(&self, bird: usize, line: &[Point], dice: &mut Dice) -> Place {
        // Both feet are on it, if there is room for them.
        let size = self.sizes[bird] * self.larger;
        let long = line.windows(2).map(|ends| (ends[1] - ends[0]).length());
        let end = 0.5 * self.stances[bird] * size / long.sum::<f32>().max(1e-6);
        let end = end.clamp(0.06, 0.5);
        let (at, slope) = along(line, dice.between(end, 1.0 - end));
        let middle = self.task.canvas.x / 2.0;
        // Most birds look into the picture.
        let is_left = at.x < middle;
        let is_in = dice.roll() < 0.75;
        let look = match self.task.style.gaze {
            Gaze::In | Gaze::Around => Look::Toward(if is_left == is_in { 0.0 } else { 180.0 }),
            Gaze::Out => Look::Toward(if is_left { 180.0 } else { 0.0 }),
            _ => self.task.look(self.task.canvas / 2.0, 0.0),
        };
        let place = Place::new(bird, at, size);
        // Birds sit upright and look only to the left or the right, but they lean on a slope.
        let (usual, most) = (self.task.style.aiming(), self.task.style.max_turn);
        let aiming = Aiming {
            max_turn: 0.0,
            ..usual
        };
        let mut place = aiming.aim(self.task.birds[bird], place, look, 0.0).place;
        if look != Look::AsPhotographed {
            place.turn += (LEANS * slope).clamp(-most, most);
        }
        place.at += at - place.frame().to_canvas(self.feet[bird]);
        place
    }

    /// How much a bird leaves the canvas, touches others or stands on two boughs at once.
    fn badness(
        &mut self,
        place: Place,
        others: &[Place],
        own: usize,
        perches: &[Perched],
        gap: f32,
    ) -> f32 {
        let canvas = self.task.canvas;
        self.posed[place.bird].put(place);
        let one = &self.posed[place.bird];
        let bounds = place.bounds(one.bird);
        let outside = [
            -bounds.left,
            -bounds.top,
            bounds.right - canvas.x,
            bounds.bottom - canvas.y,
        ];
        let outside = outside.map(|by| (by / place.size + EDGE).max(0.0));
        let gap = gap * place.size;
        let touching = others.iter().map(|other| {
            let apart = one.gap(&self.posed[other.bird], gap);
            let covers = if apart < 0.0 { 0.5 } else { 0.0 };
            covers + (gap - apart).max(0.0) / place.size
        });
        let frame = place.frame();
        let others = perches.iter().enumerate().filter(|(k, _)| *k != own);
        let mut others = others.flat_map(|(_, (_, line, _))| line);
        let is_below = |p: &Point| {
            let p = frame.to_bird(*p);
            p.y > 0.0 && one.bird.outline.distance(p) < 0.0
        };
        let stands_twice = f32::from(others.any(is_below));
        2.0 * outside.iter().sum::<f32>() + 2.0 * touching.sum::<f32>() + 0.3 * stands_twice
    }
}

/// The point after a part of a line from left to right, and how much it goes down there, in degrees.
fn along(line: &[Point], part: f32) -> (Point, f32) {
    let long = |ends: &[Point]| (ends[1] - ends[0]).length();
    let mut left = part * line.windows(2).map(long).sum::<f32>();
    for ends in line.windows(2) {
        let long = long(ends);
        if left <= long {
            let step = ends[1] - ends[0];
            let step = if step.x < 0.0 { -step } else { step };
            return (
                ends[0] + (ends[1] - ends[0]) * (left / long.max(1e-6)),
                step.angle(),
            );
        }
        left -= long;
    }
    (line[line.len() - 1], 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::Names;
    use crate::traits::{Flight, Gait, Life, Traits};
    use crate::{arrange, made_up, Arrangement};

    fn arranged(birds: &[Bird], size: [u32; 2], seed: u64, dials: &str) -> Arrangement {
        let style = Style {
            seed,
            dials: dials.to_string().into(),
            ..Style::of(Layout::Branch)
        };
        arrange(birds, size, &style, &|_| true).unwrap()
    }

    /// How far a point is from a line.
    fn off(point: Point, line: &[Point]) -> f32 {
        let off = line.windows(2).map(|ends| {
            let (along, from) = (ends[1] - ends[0], point - ends[0]);
            let part = (from.dot(along) / along.dot(along)).clamp(0.0, 1.0);
            (from - along * part).length()
        });
        off.fold(f32::INFINITY, f32::min)
    }

    #[test]
    fn each_bird_holds_one_perch_and_touches_nobody() {
        let birds = made_up::birds(7);
        for seed in 0..40 {
            let count = 1 + seed as usize % 7;
            let size = [[1200, 800], [800, 1200], [1000, 1000]][seed as usize % 3];
            let found = arranged(&birds[..count], size, seed, "");
            assert_eq!(found.places.len(), count);
            let perches = found.setting.boughs.iter().flat_map(|planted| {
                let bough = planted.decoration.origin().bough.as_ref().unwrap();
                let line = |perch: &Twig| {
                    Vec::from_iter(perch.line.iter().map(|p| planted.to_canvas(bough, *p)))
                };
                Vec::from_iter(bough.perches.iter().map(line))
            });
            let perches = Vec::from_iter(perches);
            let posed = found.places.iter();
            let posed = Vec::from_iter(posed.map(|p| Posed::new(&birds[p.bird], *p, 0.0)));
            for (k, one) in posed.iter().enumerate() {
                let (place, frame) = (one.place, one.place.frame());
                let holds = frame.to_canvas(foot(one.bird));
                let least = perches.iter().map(|line| off(holds, line));
                let least = least.fold(f32::INFINITY, f32::min);
                assert!(least < 1.0, "{seed}: bird {k} is {least} pixels off");
                // A jay that stands on two boughs at once looks wrong.
                let holding = perches.iter().filter(|line| {
                    line.iter().any(|p| {
                        let p = frame.to_bird(*p);
                        p.y > 0.0 && one.bird.outline.distance(p) < -0.05
                    })
                });
                assert!(holding.count() < 2, "{seed}: bird {k} stands on two boughs");
                for other in &posed[..k] {
                    let gap = one.gap(other, place.size);
                    assert!(gap > 0.0, "{seed}: {gap}");
                }
            }
        }
    }

    #[test]
    fn plants_come_in_from_outside() {
        let birds = made_up::birds(4);
        for seed in 0..40 {
            let size = [[1200, 800], [800, 1200]][seed as usize % 2];
            let found = arranged(&birds, size, seed, "");
            let canvas = Point::new(size[0] as f32, size[1] as f32);
            let boughs = found.setting.boughs;
            assert!([1, 2].contains(&boughs.len()));
            for planted in &boughs {
                let bough = planted.decoration.origin().bough.as_ref().unwrap();
                assert_eq!(ends(&(*planted, bough), canvas), 0.0, "{seed}: {planted:?}");
            }
            if let [one, other] = &boughs[..] {
                let is_low = |planted: &Planted| planted.decoration.origin().site == Site::Ground;
                assert_ne!(is_low(one), is_low(other));
            }
        }
    }

    #[test]
    fn somebody_can_choose_the_plants_and_the_sides() {
        let birds = made_up::birds(3);
        let size = [1200, 800];
        let names = |found: &Arrangement| {
            let boughs = found.setting.boughs.iter();
            Vec::from_iter(boughs.map(|planted| planted.decoration.name()))
        };
        let found = arranged(&birds, size, 1, "bough=alder,second=log,right=no");
        assert_eq!(names(&found), ["alder", "log"]);
        let [alder, log] = &found.setting.boughs[..] else {
            panic!("there are two plants");
        };
        assert!(alder.at.x < 400.0 && log.at.x > 800.0);
        let other = arranged(&birds, size, 1, "bough=alder,second=log,right=yes");
        assert!(other.setting.boughs[0].at.x > 800.0);
        for seed in 0..8 {
            let found = arranged(&birds, size, seed, "bough=ardisia,second=none");
            assert_eq!(names(&found), ["ardisia"]);
        }
        // What was decided can be chosen, with the same result.
        let found = arranged(&birds, size, 5, "");
        let again = arranged(&birds, size, 5, &found.setting.dials.to_string());
        assert_eq!(names(&found), names(&again));
        assert_eq!(found.places, again.places);
    }

    #[test]
    fn somebody_who_turns_a_knob_sees_the_same_picture() {
        let birds = made_up::birds(4);
        let feet = |found: &Arrangement| {
            let places = found.places.iter();
            let feet = places.map(|p| p.frame().to_canvas(foot(&birds[p.bird])));
            Vec::from_iter(feet)
        };
        for seed in 0..20 {
            let found = arranged(&birds, [1200, 800], seed, "");
            let smaller = arranged(&birds, [1200, 800], seed, "bird-size=80");
            assert_eq!(found.setting.boughs, smaller.setting.boughs);
            for (old, new) in feet(&found).into_iter().zip(feet(&smaller)) {
                assert!((old - new).length() < 0.1, "{seed}: {old:?} {new:?}");
            }
            let larger = arranged(&birds, [1200, 800], seed, "plant-size=110");
            let widths = [&found, &larger].map(|found| found.setting.boughs[0].width);
            assert!(widths[1] > widths[0], "{seed}: {widths:?}");
        }
    }

    #[test]
    fn plants_have_room_for_the_birds_and_hold_them() {
        let count = |birds: &[Bird], is_one: &dyn Fn(Decoration) -> bool| {
            let first = |seed| {
                let found = arranged(birds, [1200, 800], seed, "");
                found.setting.boughs[0].decoration
            };
            (0..60).filter(|seed| is_one(first(*seed))).count()
        };
        let is_stump = |plant| plant == Decoration::Stump;
        let is_low = |plant: Decoration| plant.origin().site == Site::Ground;
        let mut birds = made_up::birds(5);
        // They would be tiny on a stump.
        assert!(count(&birds, &is_stump) < 3);
        birds.truncate(3);
        assert!(count(&birds, &is_low) < 30);
        let ostrich = Traits {
            mass: 111_000.0,
            wing: 900.0,
            company: 0.5,
            life: Life::Ground,
            gait: Gait::Runs,
            flight: Flight::Never,
            is_nocturnal: false,
            diet: None,
            foraging: None,
            habitat: None,
            migration: None,
        };
        let names = Names {
            traits: Some(ostrich),
            ..Names::default()
        };
        birds[1].about.names = Some(names);
        assert!(count(&birds, &is_low) > 50);
    }

    #[test]
    fn birds_find_seats_on_plants_that_stand_already() {
        let mut birds = made_up::birds(4);
        let all = Vec::from_iter(birds.iter());
        let canvas = Point::new(1200.0, 800.0);
        let mut touching = Vec::new();
        for (seed, (plant, _)) in super::all().enumerate() {
            let seed = seed as u64;
            let planted = crate::bough::stand(&[plant], canvas, seed);
            let count = room_on(&planted).min(all.len());
            let sizes = vec![size_on(&planted, count, canvas); count];
            let some = all[..count].to_vec();
            let found = seats(some.clone(), sizes.clone(), &planted, canvas, seed);
            assert_eq!(found, seats(some, sizes.clone(), &planted, canvas, seed));
            assert_eq!(found.len(), count);
            let twigs = planted[0].perches();
            let mut posed: Vec<Posed> = Vec::new();
            for seat in &found {
                let name = plant.name();
                assert!(off(seat.at, &twigs[seat.twig].line) < 1.0, "{name}");
                assert!(seat.place.size >= SMALLER * sizes[0], "{name}");
                let one = Posed::new(all[seat.place.bird], seat.place, 0.0);
                for other in &posed {
                    let gap = one.gap(other, seat.place.size) / seat.place.size;
                    if gap < 0.0 {
                        touching.push((name, gap));
                    }
                }
                posed.push(one);
            }
        }
        // On small plants, birds sit close together, and some of them cover a tail. Each is about two units long.
        let is_close = |(_, gap): &(&str, f32)| *gap > -0.25;
        assert!(touching.iter().all(is_close), "{touching:?}");
        // Birds from the ground look better on a log than on a twig.
        for bird in &mut birds {
            bird.about.pose = Some(Pose::OnGround);
        }
        let all = Vec::from_iter(birds.iter());
        let is_low = |seed| suiting(&all, seed).origin().site == Site::Ground;
        assert!((0..40).all(is_low));
    }

    #[test]
    fn a_few_of_many_birds_are_shown_and_wanted_ones_first() {
        let birds = made_up::birds(20);
        for seed in 0..10 {
            let found = arranged(&birds, [1200, 800], seed, "");
            assert!((2..=4).contains(&found.places.len()));
            assert_eq!(found.places.len() + found.spare.len(), 20);
            let style = Style {
                seed,
                ..Style::of(Layout::Branch)
            };
            let found =
                crate::arrange_with(&birds, &[4, 11], [1200, 800], &style, &|_| true).unwrap();
            let has = |bird| found.places.iter().any(|place| place.bird == bird);
            assert!(has(4) && has(11), "{seed}");
            // All of them are there if somebody wants that.
            let wanted = Vec::from_iter(0..12);
            let found = crate::arrange_with(&birds, &wanted, [1200, 800], &style, &|_| true);
            let found = found.unwrap();
            assert_eq!(found.places.len(), 12);
        }
    }
}
