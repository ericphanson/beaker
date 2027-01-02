//! Arranges cutouts of birds in one picture, by their outlines and by where they look.
//!
//! This crate does not open files, run models or draw windows, and it also works in a browser. The crate
//! `beaker` turns photos into [`Bird`]s and offers this crate as `beaker::collage`.
//!
//! ```no_run
//! use beaker_collage::{arrange, made_up, Finish, Layout, Style};
//!
//! // Real birds come from `beaker::collage::cut_out`, or from `Bird::new` with a cutout.
//! let birds = made_up::birds(7);
//! let style = Style::of(Layout::Ring);
//! let ring = arrange(&birds, [900, 600], &style, &|_| true)?;
//! ring.picture(&birds, &Finish::default()).save("ring.png")?;
//! # anyhow::Ok(())
//! ```
//!
//! # From a bird to a picture
//!
//! 1. A [`Bird`] has a picture, an outline, and what the detector and the classifier know about it
//!    ([`About`]). Its fields and methods answer every question about a single bird: where it looks
//!    ([`Bird::gaze`], `None` if it looks at us), on which sides it is cut off, how large it can be shown.
//! 2. [`arrange`] leaves out birds that would spoil the picture, and calls the module of a [`Layout`]
//!    with the others. The result is an [`Arrangement`]: one [`Place`] for each bird, from back to
//!    front. A place is a position, a size, a turn, and whether the bird is mirrored, and nothing else.
//! 3. [`Arrangement::picture`] draws everything: the background, what is behind the birds, the birds, and
//!    what is in front of them. A GUI draws the birds itself, as textured quads ([`Place::corners`],
//!    [`draw::Sticker`]), and moves them with [`motion::Motion`]. The [`Setting`] (paper, wires, captions)
//!    does not move, so [`Setting::draw_below`] and [`Setting::draw_above`] make two more textures.
//!
//! A [`Backdrop`] is a picture behind the birds, for example one of the paintings in [`Scenery`].
//! [`Backdrop::canvas`] makes a canvas for [`Arrangement::picture_on`], and [`Backdrop::under`] puts it below a pattern.
//!
//! # Patterns and prints
//!
//! A [`Pattern`] repeats a few birds. [`Pattern::picture`] chooses the birds that suit it and draws them, with a
//! few [`pattern::Choices`]. The modules of [`pattern`] have more to choose from, for a program in which a
//! person changes a pattern. Flowers and tiles look best with the leaves and the sky of the photo, for which
//! [`pattern::kaleidoscope::Source`] needs the part of the photo around the head
//! ([`pattern::kaleidoscope::Head::surroundings`]). A person can choose the piece that is repeated
//! ([`Choices::piece`](pattern::Choices::piece)), and [`pattern::kaleidoscope::Kaleidoscope::area`] tells which part
//! of the photo it needs.
//!
//! [`print::print`] prints a [`print::Scene`] in a few inks. A scene is an arrangement or any picture with a
//! transparent background, and has a center from which the lines start.
//!
//! [`Design`] is a layout or a pattern, and [`Design::of`] is what suits a number of birds. [`Favorites`] are the birds that
//! a design makes special, for a program that has to keep them while more birds come.
//!
//! # What a person can adjust
//!
//! [`Dial`] lists what can be turned up or down about each design, with names and ranges for the knobs of a GUI and the
//! options of a command. A design without [`Dials`] is as its module thinks best.
//!
//! # Units
//!
//! Points on a bird are in units: the origin is its center of mass, and 1 is its size to the eye.
//! [`Place::size`] is the length of a unit in pixels of the canvas, so birds with equal sizes look
//! equally large. [`Place::frame`] converts between the two. Angles are in degrees, 0 to the right and 90
//! down.
//!
//! # Writing a layout
//!
//! A layout is a module in `layouts` with a function that gets a `Task` (the birds, their relative sizes,
//! the canvas, the [`Style`] and a function to report progress) and returns places, the point around which
//! they are arranged, a [`Setting`], where each bird should look, and a [`Reason`] for each place that wasn't chance. Add it to [`Layout`], with its defaults in [`Style::of`]. These
//! parts do most of the work:
//!
//! * [`aim::Aiming::aim`] mirrors and turns a bird so that it looks at a point, away from it or in a
//!   direction. [`aim::Aiming::misfit`] says beforehand how badly a bird suits a direction.
//! * [`seats::seat`] decides who goes where, from a table of costs, and keeps birds of the same color
//!   apart. [`seats::assign`] does only the first.
//! * [`place::Posed`] is a bird with its outline on the canvas. [`place::Posed::gap`] measures how far two
//!   of them are apart, and in which direction to push them. With an inset, bodies and legs may overlap,
//!   but faces stay free.
//! * `packing::pack` fills the canvas with birds, as large as they can be, or a tile without edges.
//!   `packing::grow` starts from given places and can fill any shape. `layouts::spread` finds these places.
//! * `layouts::crowd` knows which pixels of a bird are hidden by those in front of it.
//! * [`faces::uncover`] brings birds to the front so that no face is hidden, and [`faces::hidden`]
//!   measures what still is.
//! * [`text::Line`] has the outlines of letters.
//! * [`geometry::Dice`] gives random numbers. Use only these, and `libm` instead of `f32::sin`, so that a
//!   seed gives the same picture everywhere.
//!
//! `cargo run --release -p beaker-collage --example collage` draws a layout, a pattern or a print with made-up birds or your own.
//! `--example speed` prints how long each step takes for 10, 40 and 100 birds.

pub mod aim;
pub mod backdrop;
pub mod bird;
pub mod bough;
mod contour;
pub mod credit;
pub mod decor;
pub mod dial;
mod distance;
pub mod draw;
pub mod faces;
mod favorites;
mod flaw;
pub mod geometry;
pub mod ground;
pub mod joints;
mod layouts;
#[doc(hidden)]
pub mod made_up;
#[doc(hidden)]
pub mod missing;
pub mod motion;
mod packing;
pub mod page;
pub mod pattern;
pub mod perch;
pub mod place;
pub mod pose;
pub mod print;
pub mod reason;
pub mod seats;
pub mod setting;
pub mod svg;
pub mod text;
pub mod title;
pub mod traits;
pub mod typeface;
mod why;

use anyhow::{ensure, Result};
pub use image;
use serde::{Deserialize, Serialize};

pub use aim::{Aiming, Gaze, Look};
pub use backdrop::{Backdrop, Scenery};
pub use bird::{About, Bird, Names, Part};
pub use credit::{credits, Credit};
pub use decor::Decoration;
pub use dial::{Dial, Dials, Sizes};
pub use draw::{draw, Finish};
pub use favorites::Favorites;
pub use flaw::{Flaw, LEFT_OUT};
pub use geometry::{Point, Rect};
pub use layouts::foot::foot;
pub use pattern::Pattern;
pub use perch::Perch;
pub use place::{Place, Stance};
pub use reason::{sentences, Reason, Sentence, Source};
pub use setting::Setting;
pub use title::Title;
pub use typeface::Typeface;

use image::{Rgba, RgbaImage};

use faces::uncover;
use geometry::median;
use layouts::{
    branch, class, flock, group, packed, pairs, plate, repeat, ring, shape, stare, stay, wires,
    Arranged, Task,
};

/// The longer side of the canvas in pixels, below which birds may be enlarged to twice their size.
const LEAST: f32 = 2000.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// Side by side all over the canvas.
    Packed,
    /// Around an oval, or around several, one inside the other, if the birds can be larger that way.
    Ring,
    /// All around one bird, at which they look. It is the one at this position in the list. By default, it
    /// is one that looks into the camera, or else the sharpest.
    Stare(Option<usize>),
    /// Two by two, bill to bill.
    Pairs,
    /// Close together, like a band in a photo. The lower edge of the canvas cuts them off.
    Group,
    /// In rows, like a school class in a photo, with their names below.
    Class,
    /// Each by itself with its name, like a page of a field guide.
    Plate,
    /// On wires.
    Wires,
    /// A few of them on a bough from an old print, or on two. Most of the picture is plants and background.
    Branch,
    /// Close together on paper in this shape.
    Shape(Shape),
    /// A pattern that continues seamlessly if copies of the picture are put next to each other. Birds at an
    /// edge have a second place at the opposite edge.
    Repeat,
    /// Along a curve, small at its start and large at its end. These are its four control points, in
    /// fractions of the width and height of the canvas.
    Flock([Point; 4]),
}

impl Layout {
    /// [`Layout::Flock`] along a curve that suits most pictures.
    pub const FLOCK: Self = Self::Flock(flock::CURVE);

    /// All layouts with the defaults of what they can be adjusted to.
    pub const ALL: [Self; 12] = [
        Self::Packed,
        Self::Ring,
        Self::Stare(None),
        Self::Pairs,
        Self::Group,
        Self::Class,
        Self::Plate,
        Self::Wires,
        Self::Branch,
        Self::Shape(Shape::Heart),
        Self::Repeat,
        Self::FLOCK,
    ];

    /// One word in lower case.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Packed => "packed",
            Self::Ring => "ring",
            Self::Stare(_) => "stare",
            Self::Pairs => "pairs",
            Self::Group => "group",
            Self::Class => "class",
            Self::Plate => "plate",
            Self::Wires => "wires",
            Self::Branch => "branch",
            Self::Shape(_) => "shape",
            Self::Repeat => "repeat",
            Self::Flock(_) => "flock",
        }
    }

    /// The position of the bird that a person has chosen for the middle or the silhouette.
    pub fn star(&mut self) -> Option<&mut usize> {
        match self {
            Self::Stare(star) | Self::Shape(Shape::Bird(star)) => star.as_mut(),
            _ => None,
        }
    }
}

/// A [layout](Layout), which shows each bird once, or a [pattern](Pattern) of one or a few of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Design {
    Layout(Layout),
    Pattern(Pattern),
}

impl Design {
    /// What suits this many birds, if a person has no other wish.
    pub fn of(count: usize) -> Self {
        match count {
            0 | 1 => Self::Pattern(Pattern::Rosette),
            2 => Self::Layout(Layout::Pairs),
            _ => Self::Layout(Layout::Packed),
        }
    }
}

/// What the birds fill in [`Layout::Shape`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Heart,
    /// A word or a number, such as a year. Several words go on several lines, and so does a number, if it is
    /// larger that way. If there are only a few birds for each letter, they appear more than once.
    Text(String),
    /// The silhouette of the bird at this position in the list. By default, it is one that is easy to recognize.
    Bird(Option<usize>),
}

/// What a person can choose about an arrangement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Style {
    pub layout: Layout,
    pub gaze: Gaze,
    /// How far a bird may be turned to look where it should, in degrees, from 0 to 180. Birds in flight may
    /// turn twice as far.
    pub max_turn: f32,
    /// Whether birds may be mirrored, so that left and right are swapped.
    pub may_mirror: bool,
    /// The gap between birds, as a fraction of their size, from -1 to 1. If it is negative, birds overlap, but do not
    /// cover each other's faces.
    pub spacing: f32,
    /// Whether [`Layout::Class`] and [`Layout::Plate`] show the names of the birds, as far as they are known.
    pub has_names: bool,
    #[serde(default)]
    pub dials: Dials,
    /// Another seed gives another arrangement.
    pub seed: u64,
}

impl Style {
    /// The defaults for a layout.
    pub fn of(layout: Layout) -> Self {
        let (gaze, max_turn, spacing) = match &layout {
            Layout::Packed => (Gaze::OneWay, 22.0, 0.06),
            Layout::Ring => (Gaze::In, 45.0, 0.05),
            Layout::Stare(_) => (Gaze::In, 22.0, 0.06),
            Layout::Pairs => (Gaze::In, 22.0, 0.15),
            Layout::Group => (Gaze::Out, 8.0, -0.4),
            Layout::Class => (Gaze::In, 6.0, -0.4),
            Layout::Plate => (Gaze::Left, 8.0, 0.2),
            Layout::Wires => (Gaze::In, 0.0, 0.05),
            Layout::Branch => (Gaze::In, 14.0, 0.05),
            Layout::Shape(Shape::Heart) => (Gaze::In, 28.0, 0.05),
            Layout::Shape(_) => (Gaze::OneWay, 28.0, 0.05),
            Layout::Repeat => (Gaze::Around, 22.0, 0.05),
            Layout::Flock(_) => (Gaze::Around, 22.0, 0.05),
        };
        Self {
            layout,
            gaze,
            max_turn,
            may_mirror: true,
            spacing,
            has_names: true,
            dials: Dials::default(),
            seed: 0,
        }
    }

    /// How large birds are beside each other.
    pub fn sizes(&self) -> Sizes {
        self.dials.sizes().unwrap_or(match self.layout {
            Layout::Branch => Sizes::Natural,
            _ => Sizes::Equal,
        })
    }

    /// The fraction of the canvas that birds usually cover, for estimating their size before they are arranged. In
    /// a class, most of each bird is behind others.
    pub(crate) fn covered(&self) -> f32 {
        match self.layout {
            Layout::Class => 1.5,
            Layout::Group => 0.75,
            Layout::Packed | Layout::Stare(_) | Layout::Repeat => 0.45,
            Layout::Pairs => 0.27,
            Layout::Ring | Layout::Plate | Layout::Wires | Layout::Shape(_) | Layout::Flock(_) => {
                0.18
            }
            Layout::Branch => 0.032,
        }
    }

    pub fn aiming(&self) -> Aiming {
        // Where birds stand upright next to each other, nobody notices when one looks a little past its
        // target, but everybody notices one that leans.
        let slack = match self.layout {
            Layout::Group | Layout::Class | Layout::Plate => 10.0,
            _ => 0.0,
        };
        Aiming {
            max_turn: self.max_turn,
            may_mirror: self.may_mirror,
            slack,
        }
    }
}

/// Where each bird is on the canvas, and what is drawn besides them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Arrangement {
    /// Width and height of the canvas in pixels. They have the ratio that was asked for, but can be less if
    /// birds would have to be enlarged.
    pub size: [u32; 2],
    /// From back to front.
    pub places: Vec<Place>,
    /// Birds without a place, and why.
    pub left_out: Vec<(usize, Flaw)>,
    /// Birds without a place because the layout shows only a few.
    pub spare: Vec<usize>,
    /// Birds that have a place in spite of a flaw, because there are only a few birds or a person wants them.
    pub flawed: Vec<(usize, Flaw)>,
    /// For each bird, why it is there, so large, and turned like that, or why it has no place. The most important reason comes first,
    /// and there is none for what chance decided. A program that changes places afterwards also has to change their reasons.
    pub reasons: Vec<Vec<Reason>>,
    /// The point around which the birds are arranged.
    pub center: Point,
    pub setting: Setting,
}

/// Finds a place for each bird. The same arguments give the same places on every computer.
///
/// `size` is the width and height of the canvas in pixels. `progress` is called with the fraction that is
/// done, from several threads, and stops everything by returning `false`, which is reported as an
/// error.
pub fn arrange(
    birds: &[Bird],
    size: [u32; 2],
    style: &Style,
    progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Arrangement> {
    arrange_with(birds, &[], size, style, progress)
}

/// What is wrong with some birds, and which of them [`arrange_with`] leaves out because of that.
struct Judged {
    /// The size that a bird can have on the canvas, and how large and how sharp the birds usually are.
    room: f32,
    unit: f32,
    sharp: f32,
    flaws: Vec<Option<Flaw>>,
    /// For birds that are cut off, the sides of the canvas at which they can be.
    sides: Vec<Option<layouts::Side>>,
    left_out: Vec<(usize, Flaw)>,
}

impl Judged {
    fn of(birds: &[Bird], wanted: &[usize], size: [u32; 2], style: &Style) -> Self {
        let [width, height] = size.map(|side| side as f32);
        // The usual size is what the canvas allows, or less if most birds have too few pixels for that. Then
        // the canvas shrinks.
        let many = match style.layout {
            Layout::Branch => branch::usual(birds.len(), wanted.len()),
            _ => birds.len() as f32,
        };
        let room = (style.covered() * width * height / many).sqrt();
        let real = birds.iter().filter(|bird| !bird.is_stand_in);
        let unit = median(real.clone().map(|bird| bird.unit)).unwrap_or(room);
        let sharp = median(real.clone().map(|bird| bird.crisp())).unwrap_or(unit);
        let (usual, crisp) = (unit.min(room), sharp.min(unit.min(room)));
        // Ready cutouts may have been made without the detector.
        let heads = real.clone().filter(|bird| bird.head.is_some()).count();
        let has_heads = 2 * heads > real.clone().count();
        let flaw = |bird: &Bird| match bird.is_stand_in {
            true => None,
            false => flaw::of(bird, usual, crisp, has_heads),
        };
        let mut flaws = Vec::from_iter(birds.iter().map(flaw));
        let sides = match style.layout {
            // A bird that is cut off on one side stands at that side of the canvas.
            Layout::Packed => packed::sides(birds, size, usual, style),
            _ => birds.iter().map(|_| None).collect(),
        };
        let hides_feet = hides_feet(&style.layout);
        for ((flaw, bird), side) in flaws.iter_mut().zip(birds).zip(&sides) {
            let [left, top, right, bottom] = bird.is_cut;
            if [left, top, right, bottom && !hides_feet].contains(&true) && side.is_none() {
                *flaw = Some(Flaw::CutOff);
            }
        }
        // The bird that a person has chosen for the layout is never left out.
        if let Some(special) = style.layout.clone().star() {
            flaws[*special] = None;
        }
        // The same birds are left out as without stand-ins.
        let judged = (0..birds.len()).filter(|&k| !birds[k].is_stand_in);
        let judged = Vec::from_iter(judged);
        let its = |k: &usize| flaws[*k].filter(|_| !wanted.contains(k));
        let (_, mut left_out) = flaw::choose(&Vec::from_iter(judged.iter().map(its)));
        for (k, _) in &mut left_out {
            *k = judged[*k];
        }
        Self {
            room,
            unit,
            sharp,
            flaws,
            sides,
            left_out,
        }
    }
}

/// Whether the canvas or other birds hide the lower part of a bird anyway.
fn hides_feet(layout: &Layout) -> bool {
    matches!(layout, Layout::Group | Layout::Class)
}

/// Like [`arrange`], but the birds at the positions `wanted` have a place in spite of their flaws, because a person
/// wants them.
pub fn arrange_with(
    birds: &[Bird],
    wanted: &[usize],
    size: [u32; 2],
    style: &Style,
    progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Arrangement> {
    arrange_all(birds, wanted, size, style, Before::Nothing, progress)
}

/// Like [`arrange_with`] while others are still to come, for which there are stand-ins. Whatever is wrong with a bird, it has a place
/// for now, because it may get a better picture, and who is left out is decided when all are there. Only on a branch, which has no room
/// for all birds anyway, some are left out.
pub fn arrange_for_now(
    birds: &[Bird],
    wanted: &[usize],
    size: [u32; 2],
    style: &Style,
    progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Arrangement> {
    arrange_all(birds, wanted, size, style, Before::SomeBirds, progress)
}

/// Like [`arrange_with`] when people have seen all of these birds in the arrangement `before`, and maybe others that `have_left`. Birds that
/// [`arrange_with`] would leave out are gone as well, and then everybody else grows in the same place until the canvas is full again. In
/// layouts with rows, and if birds are in front of each other, nobody grows. `None` if a bird is cut off and belongs at the side of the
/// canvas.
pub fn arrange_where_they_are(
    before: &Arrangement,
    have_left: bool,
    birds: &[Bird],
    wanted: &[usize],
    size: [u32; 2],
    style: &Style,
) -> Result<Option<Arrangement>> {
    let Judged { sides, .. } = Judged::of(birds, wanted, size, style);
    if sides.iter().any(Option::is_some) {
        return Ok(None);
    }
    arrange_all(
        birds,
        wanted,
        size,
        style,
        Before::All(before, have_left),
        &|_| true,
    )
    .map(Some)
}

/// What people have seen before.
enum Before<'a> {
    Nothing,
    /// Others are still to come.
    SomeBirds,
    /// All birds, in this arrangement, and whether some have left it.
    All(&'a Arrangement, bool),
}

fn arrange_all(
    birds: &[Bird],
    wanted: &[usize],
    size: [u32; 2],
    style: &Style,
    before: Before,
    progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Arrangement> {
    ensure!(size[0] > 0 && size[1] > 0, "the canvas has no pixels");
    if birds.is_empty() {
        return Ok(Arrangement {
            size,
            ..Arrangement::default()
        });
    }
    let progress = |done: f32| {
        ensure!(progress(done), "stopped");
        Ok(())
    };
    let [width, height] = size.map(|side| side as f32);
    let mut layout = style.layout.clone();
    if let Some(special) = layout.star() {
        ensure!(*special < birds.len(), "there is no bird {special}");
    }
    let Judged {
        room,
        unit,
        sharp,
        flaws,
        sides,
        mut left_out,
    } = Judged::of(birds, wanted, size, style);
    let is_open = matches!(before, Before::SomeBirds);
    if is_open && layout != Layout::Branch {
        left_out.clear();
    }
    let (usual, crisp) = (unit.min(room), sharp.min(unit.min(room)));
    // How many pixels a bird has, and how many of them are sharp.
    let detail = |bird: &Bird| match bird.is_stand_in {
        true => (unit, sharp),
        false => (bird.unit, bird.crisp()),
    };
    let hides_feet = hides_feet(&style.layout);
    let is_chosen = |k: &usize| left_out.iter().all(|(other, _)| other != k);
    let mut chosen = Vec::from_iter((0..birds.len()).filter(is_chosen));
    let mut spare = Vec::new();
    let mut reasons = vec![Vec::new(); birds.len()];
    for (k, flaw) in &left_out {
        reasons[*k].push(flaw.why_not());
    }
    if layout == Layout::Branch {
        let some = chosen.iter().map(|&k| (&birds[k], wanted.contains(&k)));
        let some = branch::some(&Vec::from_iter(some), chosen.len(), style.seed);
        let some = Vec::from_iter(some.into_iter().map(|k| chosen[k]));
        spare = std::mem::replace(&mut chosen, some);
        spare.retain(|k| !chosen.contains(k));
        for k in chosen.iter().chain(&spare).filter(|_| !spare.is_empty()) {
            let (is_there, is_wanted) = (chosen.contains(k), wanted.contains(k));
            let why = branch::why_some(&birds[*k], is_there, is_wanted, chosen.len());
            reasons[*k].extend(why);
        }
    }
    if let Some(special) = layout.star() {
        *special = chosen.binary_search(special).unwrap_or(0);
    }
    let shown = Vec::from_iter(chosen.iter().map(|&k| &birds[k]));
    // In the silhouette of a bird, the others look where it looks.
    let mut leaders = &shown[..];
    if let Layout::Shape(Shape::Bird(shape)) = &mut layout {
        let bird = shape.unwrap_or_else(|| shape::clearest(&shown));
        reasons[chosen[bird]].push(shape::why(shape.is_some()));
        *shape = Some(bird);
        leaders = &shown[bird..=bird];
    }
    let gaze = one_way(style.gaze, leaders);

    let sizes = traits::drawn_sizes(&shown, style.sizes());
    // If species have different sizes, a bird with few pixels can be enlarged, and then the canvas shrinks.
    let is_true = style.sizes() == Sizes::True;
    let differ = sizes.iter().any(|size| *size != 1.0);
    let enough = match differ {
        true if is_true => 4.0,
        true => 2.0,
        false => 1.0,
    };
    // Birds with more detail can be a little larger. Those with few pixels have to be smaller.
    let weight = |(&k, size): (&usize, &f32)| {
        let (unit, sharp) = detail(&birds[k]);
        let detailed = libm::powf(sharp / crisp / size, 0.35).clamp(0.72, 1.12);
        let most = enough * unit / usual;
        match is_true {
            true => size.min(most),
            false => (size * detailed).min(most).max(flaw::SMALLEST),
        }
    };
    let enlarged = enough * room / usual;
    let task = Task {
        birds: shown,
        weights: chosen.iter().zip(&sizes).map(weight).collect(),
        largest: chosen
            .iter()
            .map(|&k| detail(&birds[k]).0 * enlarged)
            .collect(),
        sizes,
        usual: room,
        sides: chosen.iter().map(|&k| sides[k]).collect(),
        canvas: Point::new(width, height),
        style: Style {
            layout,
            gaze,
            spacing: style.spacing.clamp(-1.0, 1.0),
            ..style.clone()
        },
        progress: &progress,
    };
    let Arranged {
        mut places,
        center,
        mut setting,
        looks,
        reasons: of_places,
    } = match (before, &task.style.layout) {
        (Before::All(before, have_left), _) => stay::arrange(&task, before, have_left, &chosen)?,
        (_, Layout::Packed) => packed::arrange(&task)?,
        (_, Layout::Ring) => ring::arrange(&task)?,
        (_, Layout::Stare(star)) => stare::arrange(&task, *star)?,
        (_, Layout::Pairs) => pairs::arrange(&task)?,
        (_, Layout::Group) => group::arrange(&task)?,
        (_, Layout::Class) => class::arrange(&task)?,
        (_, Layout::Plate) => plate::arrange(&task)?,
        (_, Layout::Wires) => wires::arrange(&task)?,
        (_, Layout::Branch) => branch::arrange(&task)?,
        (_, Layout::Shape(shape)) => shape::arrange(&task, shape)?,
        (_, Layout::Repeat) => repeat::arrange(&task)?,
        (_, Layout::Flock(curve)) => flock::arrange(&task, curve)?,
    };
    for (k, why) in of_places {
        reasons[chosen[k]].push(why);
    }
    let flawed = chosen.iter().filter_map(|&k| Some((k, flaws[k]?)));
    let flawed = Vec::from_iter(flawed);
    for (k, flaw) in flawed.iter().filter(|_| !is_open) {
        reasons[*k].push(flaw.why_shown(wanted.contains(k)));
    }
    let defaults = Style::of(style.layout.clone());
    let own = aim::Chosen {
        gaze: style.gaze != defaults.gaze,
        max_turn: style.max_turn != defaults.max_turn,
    };
    let head = |place: &Place| Some(task.birds[place.bird].head?.1 * place.size);
    let typical = median(places.iter().map(|place| place.size)).unwrap_or(1.0);
    let typical_head = median(places.iter().filter_map(head)).unwrap_or(1.0);
    let seen = |place: &Place| {
        // Where others hide the bodies, people compare heads.
        let by_head = head(place).filter(|_| hides_feet);
        let by_head = by_head.map(|head| head / typical_head);
        [Some(place.size / typical), by_head].into_iter().flatten()
    };
    for (k, bird) in task.birds.iter().enumerate() {
        let its = (places.iter().enumerate()).filter(|(_, place)| place.bird == k);
        let times = its.clone().flat_map(|(_, place)| seen(place));
        let size = why::Size {
            species: task.sizes[k],
            photo: task.weights[k] / task.sizes[k],
            seen: [
                times.clone().fold(f32::MAX, f32::min),
                times.fold(0.0, f32::max),
            ],
            others: task.birds.len() - 1,
        };
        let its = its.map(|(number, place)| {
            let look = looks.get(number).copied().flatten();
            let looks = look.and_then(|look| why::it_looks(&task, &places, place, look, own));
            Vec::from_iter(looks.into_iter().chain(why::it_leans(&task, place)))
        });
        let why = &mut reasons[chosen[k]];
        // In a flock, the size depends on the place.
        let has_flaw = flawed.iter().any(|(bird, _)| *bird == chosen[k]);
        if !has_flaw && !matches!(task.style.layout, Layout::Flock(_)) {
            why.extend(size.why(bird));
        }
        why.extend(why::everywhere(its));
    }
    // One that is still to come has none.
    for (reasons, bird) in reasons.iter_mut().zip(birds) {
        if bird.is_stand_in {
            reasons.clear();
        }
    }
    for place in &mut places {
        place.bird = chosen[place.bird];
    }
    for caption in &mut setting.captions {
        caption.bird = caption.bird.map(|bird| chosen[bird]);
    }
    // Lower birds are in front, unless they would cover a face. Groups have an order of their own.
    if !hides_feet {
        places.sort_by(|a, b| a.at.y.total_cmp(&b.at.y));
    }
    uncover(birds, &mut places);

    let arrangement = Arrangement {
        size,
        flawed,
        reasons,
        places,
        left_out,
        spare,
        center,
        setting,
    };
    Ok(arrangement.fitted(birds, size))
}

/// Replaces [`Gaze::OneWay`] by the side to which more birds look.
fn one_way(gaze: Gaze, birds: &[&Bird]) -> Gaze {
    let sides = birds.iter().filter_map(|bird| bird.gaze);
    let right: f32 = sides.map(|gaze| Point::toward(gaze).x.signum()).sum();
    match gaze {
        Gaze::OneWay if right < 0.0 => Gaze::Left,
        Gaze::OneWay => Gaze::Right,
        _ => gaze,
    }
}

/// How much smaller than `size` a picture is, in which no bird would be enlarged if it was smaller by `scale`. If that would be
/// small on any screen, it is larger, as far as no bird is enlarged to more than twice its size.
pub fn enlarged(scale: f32, size: [u32; 2]) -> f32 {
    let least = (LEAST / size[0].max(size[1]) as f32).min(1.0);
    scale.max(least.min(2.0 * scale))
}

impl Arrangement {
    /// The same arrangement on a canvas of this size, or on a smaller one, so that no bird is enlarged, except those that were
    /// not good enough in the first place. A picture that would be small on any screen is the exception: there, twice the
    /// size looks better than a sharp stamp.
    pub fn fitted(self, birds: &[Bird], size: [u32; 2]) -> Self {
        let full = self.size[0] as f32 / size[0] as f32;
        let is_sound = |place: &&Place| {
            let is_flawed = self.flawed.iter().any(|(bird, _)| *bird == place.bird);
            !is_flawed && !birds[place.bird].is_stand_in
        };
        let sound = self.places.iter().filter(is_sound);
        let scale = sound.map(|place| birds[place.bird].unit * full / place.size);
        let scale = enlarged(scale.fold(1.0, f32::min), size);
        self.scaled(scale / full)
    }

    /// Gives birds that have come in the place of others as much room as their neighbors leave them, which stay as they are.
    /// No bird gets larger.
    pub fn squeeze(&mut self, birds: &[Bird], style: &Style, is_new: &dyn Fn(usize) -> bool) {
        stay::squeeze(self, birds, style, is_new);
    }

    /// The same arrangement on a larger or smaller canvas. [`arrange`] hardly enlarges birds, but in a print, the dots and
    /// lines hide the pixels.
    pub fn scaled(mut self, times: f32) -> Self {
        self.size = self
            .size
            .map(|side| ((side as f32 * times).round() as u32).max(1));
        for place in &mut self.places {
            place.at = place.at * times;
            place.size *= times;
        }
        self.center = self.center * times;
        self.setting.scale(times);
        self
    }

    /// Puts a title above or below everything. `size` is the one that the whole picture should have: the birds were arranged
    /// on a canvas that is lower by [`Title::room`].
    pub fn titled(mut self, title: &Title, size: [u32; 2]) -> Self {
        let set = title.set(size);
        if set.lines.is_empty() {
            return self;
        }
        let times = self.size[0] as f32 / size[0] as f32;
        let own = size.map(|side| side as f32 * times);
        let set = title.set_in(set.lines, own, title.usual(size, times));
        let room = set.room;
        let top = if title.spot.is_below() {
            self.size[1] as f32
        } else {
            let down = Point::new(0.0, room);
            self.places.iter_mut().for_each(|place| place.at += down);
            self.center += down;
            self.setting.shift(down);
            0.0
        };
        self.size[1] += room as u32;
        self.setting.add_title(title, set, self.size[0] as f32, top);
        self
    }

    /// Lets all birds look at a point or in a direction. They only move if they would cover a name, or if the edge of the
    /// canvas would cut off a wing or a tail. This is fast enough to do it for each frame, but [`motion::Motion`] looks better
    /// in a window.
    pub fn look(&mut self, birds: &[Bird], look: Look, aiming: &Aiming) {
        let [width, height] = self.size.map(|side| side as f32);
        let rows = &self.setting.rows;
        for place in &mut self.places {
            let bird = &birds[place.bird];
            let before = place.bounds(bird);
            let aimed = aiming.aim(bird, *place, look, 0.0).place;
            // A person may have moved it out of its row.
            let own = place.in_row(bird, rows);
            let is_in_row =
                own.size > 0.99 * place.size && (own.at - place.at).length() < 0.01 * place.size;
            *place = if is_in_row {
                aimed.in_row(bird, rows)
            } else {
                aimed
            };
            place.at += place
                .bounds(bird)
                .back_into(Point::new(width, height), &before);
        }
        uncover(birds, &mut self.places);
        let chosen = aim::Chosen {
            gaze: true,
            max_turn: false,
        };
        let there = match look {
            Look::At(_) => "to the point you chose",
            Look::AwayFrom(_) => "away from the point you chose",
            _ => "in the direction you chose",
        };
        let mut seen = vec![false; birds.len()];
        for place in &self.places {
            let k = place.bird;
            let why = aiming.why(&birds[k], place, look, there, chosen);
            // Only say it if every copy looks that way.
            if seen[k] {
                self.reasons[k].retain(|reason| Some(reason) == why.as_ref());
            } else {
                self.reasons[k] = why.into_iter().collect();
                seen[k] = true;
            }
        }
    }

    /// Draws everything in full size.
    pub fn picture(&self, birds: &[Bird], finish: &Finish) -> RgbaImage {
        self.picture_on(self.canvas(finish), birds, finish, |_| {})
    }

    /// An empty canvas in full size.
    pub fn canvas(&self, finish: &Finish) -> RgbaImage {
        let [r, g, b] = finish.ground.unwrap_or_default();
        let opacity = if finish.ground.is_some() { 255 } else { 0 };
        let [width, height] = self.size;
        RgbaImage::from_pixel(width, height, Rgba([r, g, b, opacity]))
    }

    /// Draws everything on a canvas of this size, which can have a picture, see [`Backdrop::canvas`]. The ground of `finish`
    /// is its typical color, on which wires and names have to be visible. `draw_below` adds something right below the birds.
    pub fn picture_on(
        &self,
        mut canvas: RgbaImage,
        birds: &[Bird],
        finish: &Finish,
        draw_below: impl FnOnce(&mut RgbaImage),
    ) -> RgbaImage {
        self.setting.draw_below(&mut canvas, finish);
        draw_below(&mut canvas);
        draw(&mut canvas, birds, &self.places, finish);
        self.setting.draw_above(&mut canvas, finish);
        canvas
    }
}

#[cfg(test)]
mod tests {
    use super::title::Spot;
    use super::*;
    use crate::pose::Pose;
    use geometry::wrap;

    /// The layouts in which birds are apart and in which all have a direction to look in.
    const APART: [Layout; 2] = [Layout::Packed, Layout::Ring];
    const SIZE: [u32; 2] = [1200, 800];

    fn arranged(birds: &[Bird], size: [u32; 2], style: &Style) -> Arrangement {
        arrange(birds, size, style, &|_| true).unwrap()
    }

    /// Where a bird looks, and the position of its head.
    fn gaze(birds: &[Bird], place: &Place) -> Option<(Point, f32)> {
        let bird = &birds[place.bird];
        let (head, _) = bird.head?;
        Some((place.frame().to_canvas(head), place.direction(bird.gaze?)))
    }

    #[test]
    fn all_birds_are_on_the_canvas_and_all_faces_can_be_seen() {
        for layout in Layout::ALL {
            // In these, the edges of the canvas cut birds off.
            let is_cut_off = matches!(layout, Layout::Group | Layout::Class | Layout::Repeat);
            for count in [1, 2, 3, 7, 16] {
                for size in [SIZE, [500, 1100]] {
                    let birds = made_up::birds(count);
                    let found = arranged(&birds, size, &Style::of(layout.clone()));
                    let shown =
                        std::collections::BTreeSet::from_iter(found.places.iter().map(|p| p.bird));
                    assert_eq!(shown.len() + found.spare.len(), count, "{layout:?}");
                    assert!(found.spare.is_empty() || layout == Layout::Branch && count > 7);
                    let [width, height] = found.size.map(|side| side as f32);
                    for place in &found.places {
                        let bird = &birds[place.bird];
                        let bounds = place.bounds(bird);
                        // The outline is not exact to the pixel, and wires sag.
                        let more = 1.0 + 0.05 * place.size;
                        let is_in = bounds.left > -more
                            && bounds.top > -more
                            && bounds.right < width + more
                            && bounds.bottom < height + more;
                        let head = bird
                            .head
                            .map_or(place.at, |(head, _)| place.frame().to_canvas(head));
                        let has_head =
                            head.x > 0.0 && head.x < width && head.y > 0.0 && head.y < height;
                        let is_fine = if is_cut_off {
                            has_head || layout == Layout::Repeat
                        } else {
                            is_in
                        };
                        assert!(is_fine, "{layout:?} {count} {size:?}: {bounds:?}");
                        // Canvases of this size may enlarge birds, but not more than to twice their size.
                        assert!(place.size <= 2.001 * bird.unit);
                    }
                    let hidden = faces::hidden(&birds, &found.places);
                    let most = if is_cut_off { 0.25 } else { 0.05 };
                    let is_free = hidden.iter().all(|hidden| *hidden < most);
                    assert!(is_free, "{layout:?} {count} {size:?}: {hidden:?}");
                }
            }
        }
    }

    #[test]
    fn birds_do_not_touch_unless_they_may_overlap() {
        for layout in APART {
            let birds = made_up::birds(12);
            let least_gap = |spacing: f32| {
                let style = Style::of(layout.clone());
                let found = arranged(&birds, [900, 600], &Style { spacing, ..style });
                let posed = |place: &Place| place::Posed::new(&birds[place.bird], *place, 0.0);
                let posed = Vec::from_iter(found.places.iter().map(posed));
                let sizes = median(found.places.iter().map(|place| place.size)).unwrap();
                let mut least = f32::INFINITY;
                for (k, one) in posed.iter().enumerate() {
                    for two in &posed[..k] {
                        least = least.min(one.gap(two, f32::INFINITY) / sizes);
                    }
                }
                (least, sizes)
            };
            let (apart, small) = least_gap(0.06);
            assert!(apart > 0.02, "{layout:?}: {apart}");
            let (overlapping, large) = least_gap(-0.2);
            assert!(overlapping < -0.05, "{layout:?}: {overlapping}");
            assert!(large > small, "{layout:?}: {large} {small}");
        }
    }

    #[test]
    fn birds_that_turn_stay_on_the_canvas() {
        let birds = made_up::birds(16);
        let style = Style::of(Layout::Ring);
        let found = arranged(&birds, [900, 600], &style);
        let [width, height] = found.size.map(|side| side as f32);
        let mut has_moved = false;
        for (x, y) in [(0.1, 0.1), (0.9, 0.3), (0.5, 0.95), (0.2, 0.8)] {
            let mut turned = found.clone();
            let look = Look::At(Point::new(x * width, y * height));
            turned.look(&birds, look, &style.aiming());
            for place in &turned.places {
                let bounds = place.bounds(&birds[place.bird]);
                let is_in = bounds.left > -0.1 && bounds.top > -0.1;
                let is_in = is_in && bounds.right < width + 0.1 && bounds.bottom < height + 0.1;
                assert!(is_in, "{x} {y}: {bounds:?}");
                let old = found.places.iter().find(|old| old.bird == place.bird);
                has_moved |= old.unwrap().at != place.at;
            }
        }
        assert!(has_moved);
    }

    #[test]
    fn birds_look_where_the_style_says() {
        let birds = made_up::birds(12);
        for layout in APART {
            for gaze_of in [Gaze::In, Gaze::Out, Gaze::Left, Gaze::Right] {
                let style = Style {
                    gaze: gaze_of,
                    max_turn: 60.0,
                    ..Style::of(layout.clone())
                };
                let found = arranged(&birds, SIZE, &style);
                let off = found.places.iter().filter_map(|place| {
                    let (head, gaze) = gaze(&birds, place)?;
                    // Nobody can tell where a bird looks that is at the center itself.
                    if (head - found.center).length() < place.size {
                        return None;
                    }
                    let wanted = match gaze_of {
                        Gaze::In => (found.center - head).angle(),
                        Gaze::Out => (head - found.center).angle(),
                        Gaze::Left => 180.0,
                        _ => 0.0,
                    };
                    Some(wrap(gaze - wanted).abs())
                });
                let off = Vec::from_iter(off);
                let mean = off.iter().sum::<f32>() / off.len() as f32;
                assert!(mean < 20.0, "{layout:?} {gaze_of:?}: {off:?}");
            }
        }
    }

    #[test]
    fn birds_can_stay_as_they_were() {
        let birds = made_up::birds(9);
        for layout in Layout::ALL {
            let style = Style {
                gaze: Gaze::AsPhotographed,
                ..Style::of(layout.clone())
            };
            for place in arranged(&birds, SIZE, &style).places {
                assert!(place.turn == 0.0 && !place.is_mirrored, "{layout:?}");
            }
            let style = Style {
                may_mirror: false,
                max_turn: 10.0,
                ..Style::of(layout.clone())
            };
            for place in arranged(&birds, SIZE, &style).places {
                assert!(place.turn.abs() <= 10.0 && !place.is_mirrored);
            }
        }
    }

    #[test]
    fn a_seed_always_gives_the_same_arrangement() {
        let birds = made_up::birds(10);
        for layout in Layout::ALL {
            let style = |seed| Style {
                seed,
                ..Style::of(layout.clone())
            };
            let first = arranged(&birds, SIZE, &style(1));
            assert_eq!(first, arranged(&birds, SIZE, &style(1)));
            // A field guide has only one order.
            if layout != Layout::Plate {
                assert_ne!(first, arranged(&birds, SIZE, &style(2)), "{layout:?}");
            }
        }
    }

    #[test]
    fn the_canvas_shrinks_when_birds_have_few_pixels() {
        let mut birds = made_up::birds(6);
        birds.iter_mut().for_each(|bird| bird.shrink(4.0));
        for layout in Layout::ALL {
            let found = arranged(&birds, [6000, 4000], &Style::of(layout.clone()));
            assert!(found.size[0] <= 2001, "{layout:?} {:?}", found.size);
            let ratio = found.size[0] as f32 / found.size[1] as f32;
            assert!((ratio - 1.5).abs() < 0.01);
            let twice = found.clone().scaled(2.0);
            assert_eq!(twice.size, found.size.map(|side| 2 * side));
            let [one, two] =
                [&found, &twice].map(|found| found.places[0].bounds(&birds[found.places[0].bird]));
            assert!((two.right - 2.0 * one.right).abs() < 0.1);
        }
    }

    #[test]
    fn large_species_are_larger_if_somebody_wants_that() {
        // The same bird as a wren, a crow, an eagle, and without a name.
        let nameless = vec![made_up::birds(1).remove(0); 8];
        let birds = made_up::of_masses(nameless.clone(), &[10.0, 500.0, 5000.0, 0.0]);
        for layout in Layout::ALL {
            let style = Style::of(layout.clone());
            let sized = |sizes: Sizes| Style {
                dials: [(Dial::Sizes, sizes as u8 as f32)].into_iter().collect(),
                ..style.clone()
            };
            let of_nameless = |sizes| arranged(&nameless, SIZE, &sized(sizes)).places;
            assert_eq!(of_nameless(Sizes::Natural), of_nameless(Sizes::Equal));
            if !Dial::of(&Design::Layout(layout.clone())).contains(&Dial::Sizes) {
                continue;
            }
            // There is no room for more on a bough.
            let count = if layout == Layout::Branch { 4 } else { 8 };
            let differs = Sizes::ALL.map(|sizes| {
                let found = arranged(&birds[..count], SIZE, &sized(sizes));
                // The bird in the middle is larger than the others.
                let least = |k: usize| {
                    let of_species = found.places.iter().filter(|place| place.bird % 4 == k);
                    let sizes = of_species.map(|place| place.size);
                    sizes.fold(f32::MAX, f32::min)
                };
                let [wren, crow, eagle, nobody] = [0, 1, 2, 3].map(least);
                let others = crow.max(nobody);
                let is_right = wren < 0.9 * crow && wren < 0.7 * eagle && 1.05 * others < eagle;
                let is_right = is_right || sizes == Sizes::Equal;
                assert!(is_right, "{layout:?}: {wren} {crow} {eagle} {nobody}");
                eagle / wren
            });
            // In nature, the eagle is eight times as large as the wren.
            let [equal, natural, real] = differs;
            assert!(
                equal < natural && 1.5 * natural < real && real < 10.0,
                "{layout:?}: {differs:?}"
            );
        }
    }

    #[test]
    fn a_large_bird_covers_no_other_on_a_wire() {
        let birds = made_up::of_masses(made_up::birds(7), &[20.0, 20.0, 20.0, 20.0, 9000.0]);
        for seed in 0..12 {
            let style = Style {
                dials: [(Dial::Sizes, 1.0)].into_iter().collect(),
                seed,
                ..Style::of(Layout::Wires)
            };
            let places = arranged(&birds, [900, 1200], &style).places;
            let posed = |place: &Place| place::Posed::new(&birds[place.bird], *place, 0.0);
            let posed = Vec::from_iter(places.iter().map(posed));
            for (k, one) in posed.iter().enumerate() {
                for two in &posed[..k] {
                    let over = -one.gap(two, 0.0) / one.place.size.min(two.place.size);
                    assert!(over < 0.03, "{seed}: {over}");
                }
            }
        }
    }

    #[test]
    fn a_stand_in_is_as_large_as_a_bird() {
        let real = made_up::birds(12);
        let some = real.iter().take(7).cloned();
        let mixed = Vec::from_iter(some.chain((0..5).map(made_up::stand_in)));
        for layout in [Layout::Packed, Layout::Ring, Layout::Group, Layout::Plate] {
            let style = Style::of(layout.clone());
            let [real, mixed] = [&real, &mixed].map(|birds| arranged(birds, SIZE, &style));
            assert!(mixed.left_out.is_empty(), "{layout:?}");
            assert_eq!(mixed.size, real.size, "{layout:?}");
            let usual = |found: &Arrangement, birds: std::ops::Range<usize>| {
                let its = found
                    .places
                    .iter()
                    .filter(|place| birds.contains(&place.bird));
                median(its.map(|place| place.size)).unwrap()
            };
            let ratio = usual(&mixed, 7..12) / usual(&mixed, 0..7);
            assert!((0.7..1.4).contains(&ratio), "{layout:?} {ratio}");
        }
    }

    #[test]
    fn birds_stay_where_they_are_when_others_leave() {
        let mut birds = made_up::birds(12);
        birds[4].shrink(20.0);
        let star = Layout::Stare(Some(0));
        let heart = Layout::Shape(Shape::Heart);
        let all = [Layout::Packed, Layout::Ring, star, heart, Layout::FLOCK];
        for (layout, can_grow) in all
            .map(|layout| (layout, true))
            .into_iter()
            .chain([(Layout::Pairs, false)])
        {
            let style = Style::of(layout);
            let mut before = arrange_for_now(&birds, &[], SIZE, &style, &|_| true).unwrap();
            assert!(before.left_out.is_empty());
            before.places.retain(|place| place.bird < 9);
            let places = before.places.clone();
            let width = before.size[0] as f32;
            let now = arrange_where_they_are(&before, true, &birds[..9], &[], SIZE, &style);
            let now = now.unwrap().unwrap();
            assert_eq!(now.left_out, [(4, Flaw::TooSmall)]);
            assert_eq!(now.places.len(), 8);
            let times = width / now.size[0] as f32;
            let mut has_grown = false;
            for now in now.scaled(times).places {
                let before = places.iter().find(|place| place.bird == now.bird).unwrap();
                let far = (now.at - before.at).length() / width;
                assert!(far < if can_grow { 0.15 } else { 1e-3 }, "{style:?}: {far}");
                assert!(now.size > 0.999 * before.size, "{style:?}");
                has_grown |= now.size > 1.01 * before.size;
            }
            assert_eq!(has_grown, can_grow, "{style:?}");
        }
    }

    #[test]
    fn a_bird_is_not_left_out_for_stand_ins() {
        let mut birds = Vec::from_iter((0..12).map(made_up::stand_in));
        birds[0] = made_up::birds(1).remove(0);
        birds[0].head = None;
        let found = arranged(&birds, SIZE, &Style::of(Layout::Packed));
        assert!(found.left_out.is_empty());
        // Nor is a blurred one if there would be too few without it.
        birds.splice(0..3, made_up::birds(3));
        birds[1].shrink(20.0);
        let found = arranged(&birds, SIZE, &Style::of(Layout::Packed));
        assert!(found.left_out.is_empty());
    }

    #[test]
    fn bad_birds_are_left_out_while_there_are_enough_others() {
        let mut birds = made_up::birds(12);
        birds[4].shrink(20.0);
        birds[7].is_cut = [true, false, true, false];
        let style = Style::of(Layout::Packed);
        let found = arranged(&birds, SIZE, &style);
        assert_eq!(found.left_out, [(4, Flaw::TooSmall), (7, Flaw::CutOff)]);
        assert!(found.flawed.is_empty());
        let few = arranged(&birds[4..8], SIZE, &style);
        assert_eq!(few.places.len(), 3);
        assert_eq!(few.left_out, [(3, Flaw::CutOff)]);
        assert_eq!(few.flawed, [(0, Flaw::TooSmall)]);
        let alone = arranged(&birds[7..8], SIZE, &style);
        assert_eq!(alone.flawed, [(0, Flaw::CutOff)]);
    }

    #[test]
    fn birds_in_flight_are_above_the_line_on_a_plate() {
        let mut birds = made_up::birds(8);
        // If they are not turned, they are as high as before.
        let style = Style {
            gaze: Gaze::AsPhotographed,
            ..Style::of(Layout::Plate)
        };
        let standing = arranged(&birds, SIZE, &style);
        for bird in &mut birds {
            bird.about.pose = Some(Pose::Flying);
        }
        let flying = arranged(&birds, SIZE, &style);
        let pairs = Vec::from_iter(standing.places.iter().map(|old| {
            let new = flying.places.iter().find(|new| new.bird == old.bird);
            (old.at.y, new.unwrap().at.y)
        }));
        // The highest of each row has no room above it, and stays there except for rounding.
        assert!(pairs.iter().all(|(old, new)| *new < old + 0.01));
        assert!(pairs.iter().any(|(old, new)| *new < old - 10.0));
    }

    #[test]
    fn birds_without_a_head_are_left_out_if_most_have_one() {
        let mut birds = made_up::birds(12);
        birds[3] = made_up::disc(80.0);
        birds[8] = made_up::disc(80.0);
        birds[8].about.others = 2;
        let style = Style::of(Layout::Packed);
        let found = arranged(&birds, SIZE, &style);
        assert_eq!(found.left_out, [(3, Flaw::Headless)]);
        let discs = Vec::from_iter((0..12).map(|_| made_up::disc(80.0)));
        assert!(arranged(&discs, SIZE, &style).left_out.is_empty());
    }

    #[test]
    fn a_person_can_have_a_bad_bird() {
        let mut birds = made_up::birds(12);
        birds[7].is_cut = [true, false, true, false];
        birds[8].is_cut = [true, false, true, false];
        let style = Style::of(Layout::Packed);
        let found = arrange_with(&birds, &[7], SIZE, &style, &|_| true).unwrap();
        assert_eq!(found.left_out, [(8, Flaw::CutOff)]);
        assert_eq!(found.flawed, [(7, Flaw::CutOff)]);
    }

    #[test]
    fn a_title_moves_everything_down() {
        let birds = made_up::birds(6);
        for layout in Layout::ALL {
            let style = layout.clone();
            let found = arranged(&birds, SIZE, &Style::of(layout));
            let size = found.size;
            for spot in [Spot::Top, Spot::BottomLeft] {
                let title = Title {
                    text: "Birds of 2026".into(),
                    spot,
                    ..Title::default()
                };
                let titled = found.clone().titled(&title, SIZE);
                let room = titled.size[1] - size[1];
                let times = size[0] as f32 / SIZE[0] as f32;
                assert_eq!(room, (title.room(SIZE) * times).round() as u32);
                // Beside the title, everything looks as before.
                let part = |found: &Arrangement, top: u32| {
                    let mut picture = found.picture(&birds, &Finish::default());
                    image::imageops::crop(&mut picture, 0, top, size[0], size[1]).to_image()
                };
                let plain = part(&found, 0);
                let titled = part(&titled, if spot.is_below() { 0 } else { room });
                let differ = |(a, b): (&u8, &u8)| a.abs_diff(*b) > 40;
                let pairs = plain.iter().zip(titled.iter());
                let share = pairs.filter(|pair| differ(*pair)).count() as f32 / plain.len() as f32;
                assert!(share < 0.02, "{} {share}", style.name());
            }
        }
    }

    #[test]
    fn a_few_small_birds_do_not_shrink_the_canvas() {
        let mut birds = made_up::birds(40);
        birds[3..8].iter_mut().for_each(|bird| bird.shrink(4.0));
        for layout in Layout::ALL {
            let found = arranged(&birds, [600, 400], &Style::of(layout.clone()));
            assert!(found.size[0] > 500, "{layout:?} {:?}", found.size);
        }
    }

    #[test]
    fn a_bird_that_was_cut_off_is_at_the_edge_of_the_canvas() {
        let mut birds = made_up::birds(8);
        birds[2].is_cut = [true, false, false, false];
        birds[5].is_cut = [false, false, false, true];
        let style = Style {
            may_mirror: false,
            ..Style::of(Layout::Packed)
        };
        let found = arranged(&birds, SIZE, &style);
        let bounds = |bird: usize| {
            let place = found.places.iter().find(|place| place.bird == bird);
            place.unwrap().bounds(&birds[bird])
        };
        assert!(bounds(2).left.abs() < 1.0);
        assert!((bounds(5).bottom - found.size[1] as f32).abs() < 1.0);
    }

    #[test]
    fn nothing_breaks_on_strange_input() {
        let birds = made_up::birds(5);
        for layout in Layout::ALL {
            let style = Style::of(layout.clone());
            for size in [[1, 1], [3000, 1], [7, 900]] {
                arranged(&birds, size, &style);
            }
            assert!(arrange(&birds, [0, 5], &style, &|_| true).is_err());
            assert!(arranged(&[], SIZE, &style).places.is_empty());
            assert!(arrange(&birds, SIZE, &style, &|_| false).is_err());
            for spacing in [-5.0, 9.0] {
                let style = style.clone();
                arranged(&birds, SIZE, &Style { spacing, ..style });
            }
        }
    }

    #[test]
    fn a_pattern_continues_at_the_opposite_edge() {
        let birds = made_up::birds(9);
        let found = arranged(&birds, [600, 400], &Style::of(Layout::Repeat));
        let finish = Finish {
            ground: Some([200, 210, 220]),
            ..Finish::default()
        };
        let tile = found.picture(&birds, &finish);
        let (width, height) = tile.dimensions();
        let far = |a: &Rgba<u8>, b: &Rgba<u8>| {
            let far = a.0.iter().zip(b.0).map(|(a, b)| a.abs_diff(b));
            far.max().unwrap()
        };
        // Pixels next to each other differ about as much across the edge as inside.
        let column = |x: u32, next: u32| {
            let far =
                (0..height).filter(|y| far(tile.get_pixel(x, *y), tile.get_pixel(next, *y)) > 60);
            far.count() as f32 / height as f32
        };
        let row = |y: u32, next: u32| {
            let far =
                (0..width).filter(|x| far(tile.get_pixel(*x, y), tile.get_pixel(*x, next)) > 60);
            far.count() as f32 / width as f32
        };
        assert!(column(width - 1, 0) < 0.1, "{}", column(width - 1, 0));
        assert!(row(height - 1, 0) < 0.1, "{}", row(height - 1, 0));
    }

    #[test]
    fn a_shape_can_be_a_text_or_a_bird() {
        let birds = made_up::birds(8);
        let style = |shape| Style::of(Layout::Shape(shape));
        for text in [
            "2026",
            "Ada & Bo",
            "Ærø 1",
            "a",
            "a b c d e f g h i j k l m n o p",
        ] {
            let found = arranged(&birds, SIZE, &style(Shape::Text(text.to_string())));
            let paper = found.setting.paper.unwrap();
            assert!(found.places.len() >= 8, "{text}");
            let largest = found
                .places
                .iter()
                .map(|place| place.size)
                .fold(0.0, f32::max);
            assert!(largest > 20.0, "{text}: {largest}");
            let is_on = |place: &&Place| paper.distance(place.at) < 0.2 * place.size;
            let on = found.places.iter().filter(is_on).count();
            assert!(on as f32 > 0.9 * found.places.len() as f32, "{text}: {on}");
        }
        for text in ["", " ", "\u{1f426}"] {
            let style = style(Shape::Text(text.to_string()));
            assert!(arrange(&birds, SIZE, &style, &|_| true).is_err());
        }
        assert_eq!(
            arranged(&birds, SIZE, &style(Shape::Bird(Some(3))))
                .places
                .len(),
            8
        );
        assert!(arrange(&birds, SIZE, &style(Shape::Bird(Some(8))), &|_| true).is_err());
    }

    #[test]
    fn names_are_shown_as_far_as_they_are_known() {
        let mut birds = made_up::birds(5);
        let name = |english: Option<&str>, scientific: &str| {
            Some(Names {
                english: english.map(str::to_string),
                scientific: scientific.to_string(),
                ..Names::default()
            })
        };
        birds[0].about.names = name(Some("Great Tit"), "Parus major");
        birds[1].about.names = name(None, "Larus");
        birds[2].about.names = name(Some("\u{5927}\u{5c71}\u{96c0}"), "Parus minor");
        let captions = |layout: Layout, has_names: bool| {
            let style = Style {
                has_names,
                ..Style::of(layout)
            };
            let captions = arranged(&birds, SIZE, &style).setting.captions;
            captions.into_iter().map(|caption| caption.text)
        };
        let mut plate = Vec::from_iter(captions(Layout::Plate, true));
        plate.sort();
        assert_eq!(plate, ["Great Tit", "Larus", "Parus major", "Parus minor"]);
        let class = Vec::from_iter(captions(Layout::Class, true)).join(" ");
        for name in ["Great Tit", "Larus", "Parus minor", "unidentified"] {
            assert!(class.contains(name), "{class}");
        }
        assert_eq!(captions(Layout::Plate, false).count(), 0);
        assert_eq!(captions(Layout::Class, false).count(), 0);
        assert!(!class.contains(';'));
        birds[3].about.names = name(Some("Gulls, Terns, and Skimmers"), "Laridae");
        let class = arranged(&birds, SIZE, &Style::of(Layout::Class)).setting;
        let class = Vec::from_iter(class.captions.into_iter().map(|caption| caption.text));
        assert!(class.join(" ").contains("Great Tit;"), "{class:?}");
    }
}
