//! Plants in the wind. Each part of a plant is a bone that turns around the end of the one from which it grows, and these turns add
//! up from the trunk to the tips. A bone is a damped spring that the wind pushes: a leaf overshoots when a gust ends and swings
//! back, and wood answers later. The mesh over the picture follows the bones that are near it, so nothing tears.
//! `docs/development/scenes.md` says where the numbers come from.

use beaker_collage::bough::{Limb, Planted};
use beaker_collage::geometry::{Dice, Point};

use crate::skin::smooth;
use crate::wind::Wind;

const TAU: f32 = std::f32::consts::TAU;

/// How far the strongest usual gust turns the plant, in degrees, and the most that it turns any part.
const TURNS: f32 = 1.65;
const MOST: f32 = 3.0;
/// A part bends more easily the less of the plant is beyond it. This much is beyond the tips, as a fraction of the longest way
/// from the root to a tip.
const TIP: f32 = 0.05;
/// Parts that carry less than the first number are leaves, and those that carry more than the second one are wood, in the same unit.
const LEAF: [f32; 2] = [0.15, 0.40];
/// The wind also lifts what points to a side, and even what points along it moves a little.
const LIFTS: f32 = 0.35;
const LEAST: f32 = 0.45;
/// A gust goes through the plant from the root to the tips in this time, and each part gets it up to so much later, in seconds.
const THROUGH: f32 = 0.35;
const LATER: f32 = 0.12;
/// Eddies: a slow one for everything, how much more of it there is in a gust, and a quick one for leaves in a gust.
const SLOW: f32 = 0.20;
const SLOW_IN_GUST: f32 = 0.14;
const QUICK: f32 = 0.30;
/// How often these go to and fro in 12 seconds.
const SLOW_TIMES: [f32; 2] = [2.0, 5.0];
const QUICK_TIMES: [f32; 2] = [10.0, 17.0];
/// How often wood and leaves swing in a second, and a fruit that hangs, and how soon that ends.
const SWINGS: [f32; 2] = [0.55, 1.3];
const DAMPING: f32 = 0.17;
const HANGING: (f32, f32) = (0.75, 0.13);
/// A fruit turns only so much with its twig.
const STAYS: f32 = 0.3;

/// How far a twig sinks under the heaviest bird that it holds, in longer sides of the picture. When somebody lands or leaps, it goes
/// farther at first, by so many times as much.
const SINKS: f32 = 0.012;
const KICKS: [f32; 2] = [1.1, 0.8];

/// How many steps of a spring there are in a second, and how many of them are kept.
const KEPT: f32 = 25.0;
const STEPS: usize = 4;
/// The cells of the mesh along the longer side of the picture.
const CELLS: f32 = 48.0;
/// Bones closer than this to a point move it almost equally, in longer sides of the picture, and a leaf that touches something so
/// near its beginning turns with that.
const SOFT: f32 = 0.01;
/// Bones that have less than this much of the influence of the nearest one don't count.
const FAINT: f32 = 0.01;

/// A plant on a canvas that the wind moves.
#[derive(Debug, Clone)]
pub struct Swaying {
    bones: Vec<Bone>,
    /// How far the wind turns each bone against the one before it, in radians, at evenly spaced moments of the loop.
    tracks: Vec<f32>,
    /// How each bone swings.
    springs: Vec<Spring>,
    long: f32,
    /// The longer side of the picture on the canvas.
    side: f32,
    mesh: Vec<Held>,
    /// Where each point of the mesh is in the picture, as fractions of its size.
    pub uv: Vec<Point>,
    pub triangles: Vec<[u32; 3]>,
}

#[derive(Debug, Clone)]
struct Bone {
    from: usize,
    base: Point,
    tip: Point,
    hangs: bool,
    rests: Option<Rests>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Spring {
    /// How easily it bends, in radians.
    gives: f32,
    /// In radians per second.
    quickness: f32,
    damping: f32,
}

/// A bird that sits on a plant for some time, or has sat there before.
#[derive(Debug, Clone)]
pub struct Load {
    /// How far each bone turns against the one before it after a while.
    turns: Vec<f32>,
    /// When it lands and leaps, in seconds.
    pub from: f32,
    pub until: f32,
}

/// A leaf that touches something else goes along with that, from the fork where it begins.
#[derive(Debug, Clone, Copy)]
struct Rests {
    first: usize,
    on: usize,
    /// Where both touch.
    at: Point,
}

/// A point of the plant, and the bones that move it, with how much of it each one moves.
#[derive(Debug, Clone)]
pub struct Held {
    pub at: Point,
    by: Vec<(usize, f32)>,
}

/// Where a bone is at a moment, compared with the picture.
#[derive(Debug, Clone, Copy, Default)]
pub struct Moved {
    angle: f32,
    sin: f32,
    /// The cosine, without the 1 that it has at rest.
    less: f32,
    base: Point,
    /// How far its beginning has moved.
    off: Point,
}

fn cross(a: Point, b: Point) -> f32 {
    a.x * b.y - a.y * b.x
}

impl Moved {
    /// How far a point of this bone has moved.
    fn off(&self, at: Point) -> Point {
        let Point { x, y } = at - self.base;
        let turned = Point::new(self.less * x - self.sin * y, self.sin * x + self.less * y);
        self.off + turned
    }
}

impl Held {
    /// How far it has moved.
    pub fn off(&self, moved: &[Moved]) -> Point {
        let all = self.by.iter();
        let all = all.map(|(k, share)| moved[*k].off(self.at) * *share);
        all.fold(Point::default(), |sum, off| sum + off)
    }
}

impl Spring {
    /// Which part of the way to its new place it has gone so many seconds after somebody has landed, or has leaped.
    fn answers(&self, since: f32, kick: f32) -> f32 {
        if since <= 0.0 {
            return 0.0;
        }
        let Self {
            quickness, damping, ..
        } = *self;
        let own = quickness * (1.0 - damping * damping).sqrt();
        let fades = libm::expf(-damping * quickness * since);
        let (sin, cos) = libm::sincosf(own * since);
        1.0 - fades * (cos + damping * quickness / own * sin) + kick * fades * sin
    }
}

impl Bone {
    /// The nearest point of it, and its distance.
    fn near(&self, at: Point) -> (Point, f32) {
        let way = self.tip - self.base;
        let part = (at - self.base).dot(way) / way.dot(way).max(1e-9);
        let near = self.base + way * part.clamp(0.0, 1.0);
        (near, (at - near).length())
    }
}

impl Swaying {
    /// `wide` is the width of the canvas, and `long` the length of the loop in seconds. Every plant of a picture needs a seed of
    /// its own.
    pub fn new(planted: &Planted, wind: &Wind, wide: f32, long: f32, seed: u64) -> Self {
        let bough = planted.decoration.origin().bough.as_ref();
        let bough = bough.expect("only plants with perches are planted");
        // What never moves needs no mesh.
        let limbs = if wind.strength == 0.0 {
            &[]
        } else {
            bough.limbs
        };
        let tips = Vec::from_iter(limbs.iter().map(|limb| planted.to_canvas(bough, limb.at)));
        let mut bones = Vec::from_iter(limbs.iter().zip(&tips).map(|(limb, tip)| Bone {
            from: limb.from,
            base: tips[limb.from],
            tip: *tip,
            hangs: limb.hangs,
            rests: None,
        }));
        rest(&mut bones, limbs);
        let side = planted.width * bough.height.max(1.0);
        let cells = [1.0, bough.height].map(|side| match limbs {
            [] => 1,
            _ => (CELLS * side / bough.height.max(1.0)).ceil() as u32,
        });
        let [across, down] = cells;
        let uv = (0..=down).flat_map(|y| (0..=across).map(move |x| [x, y]));
        let uv = uv.map(|[x, y]| Point::new(x as f32 / across as f32, y as f32 / down as f32));
        let uv = Vec::from_iter(uv);
        let corners = (0..down).flat_map(|y| (0..across).map(move |x| y * (across + 1) + x));
        let triangles = corners.flat_map(|first| {
            let below = first + across + 1;
            [[first, first + 1, below], [first + 1, below + 1, below]]
        });
        let (tracks, springs) = tracks(&bones, wind, wide, long, seed);
        let mut plant = Self {
            tracks,
            springs,
            bones,
            long,
            side,
            mesh: Vec::new(),
            triangles: triangles.collect(),
            uv,
        };
        let mesh = plant.uv.iter().map(|uv| {
            let at = [uv.x, uv.y * bough.height];
            plant.hold(planted.to_canvas(bough, at))
        });
        plant.mesh = mesh.collect();
        plant
    }

    /// A point of the plant, for example one on which a bird sits.
    pub fn hold(&self, at: Point) -> Held {
        let soft = SOFT * self.side;
        let influence = |bone: &Bone| {
            let far = bone.near(at).1;
            let near = 1.0 / (far * far + soft * soft);
            near * near
        };
        // The root doesn't move.
        let all = Vec::from_iter(self.bones.iter().map(influence));
        let most = all.iter().skip(1).copied().fold(0.0, f32::max);
        let all = all.into_iter().enumerate().skip(1);
        let all = all.map(|(k, share)| (k, share - FAINT * most));
        let mut by = Vec::from_iter(all.filter(|(_, share)| *share > 0.0));
        let sum = by.iter().map(|(_, share)| share).sum::<f32>();
        for (_, share) in &mut by {
            *share /= sum;
        }
        Held { at, by }
    }

    /// What a bird does to the plant that sits at this point and weighs so many times as much as its twig holds. It lands
    /// after so many seconds, and nobody knows yet when it leaves.
    pub fn load(&self, at: Point, weight: f32, from: f32) -> Load {
        let mut carries = vec![0.0; self.bones.len()];
        for (k, share) in self.hold(at).by {
            carries[k] = share;
        }
        for (k, bone) in self.bones.iter().enumerate().skip(1).rev() {
            carries[bone.from] += carries[k];
        }
        let bones = self.bones.iter().zip(&self.springs).zip(carries);
        let levers = bones.map(|((bone, spring), carries)| {
            let lever = at.x - bone.base.x;
            (lever, spring.gives * carries * lever)
        });
        let levers = Vec::from_iter(levers);
        let sinks: f32 = levers.iter().map(|(lever, turn)| lever * turn).sum();
        let share = weight * SINKS * self.side / sinks.max(1e-6);
        Load {
            turns: levers.iter().map(|(_, turn)| share * turn).collect(),
            from,
            until: f32::INFINITY,
        }
    }

    /// Where the bones are at a moment of the loop, without birds.
    pub fn at(&self, time: f32) -> Vec<Moved> {
        self.under(time, &[], 0.0)
    }

    /// Where the bones are at a moment of the loop if birds are on them. `now` is that moment on the clock of these birds.
    pub fn under(&self, time: f32, loads: &[&Load], now: f32) -> Vec<Moved> {
        let count = self.bones.len();
        if count == 0 {
            return Vec::new();
        }
        let moments = self.tracks.len() / count;
        let part = time.rem_euclid(self.long) / self.long * moments as f32;
        let at = [part as usize, part as usize + 1].map(|moment| moment % moments);
        let [before, after] = at.map(|moment| &self.tracks[moment * count..]);
        let sinks = |k: usize| {
            let spring = &self.springs[k];
            let all = loads.iter().map(|load| {
                let answers = spring.answers(now - load.from, KICKS[0])
                    - spring.answers(now - load.until, -KICKS[1]);
                load.turns[k] * answers
            });
            all.sum::<f32>()
        };
        let mut moved: Vec<Moved> = Vec::with_capacity(count);
        // Without the limit, so that it doesn't count twice.
        let mut turned = vec![0.0; count];
        for (k, bone) in self.bones.iter().enumerate() {
            if k == 0 {
                moved.push(Moved::default());
                continue;
            }
            let off = moved[bone.from].off(bone.base);
            let angle = match bone.rests {
                Some(rests) if rests.first != k => moved[rests.first].angle,
                // It begins where the other one does, or on it.
                Some(rests) if (rests.at - bone.base).length() < SOFT * self.side => {
                    moved[rests.on].angle
                }
                Some(rests) => {
                    let way = rests.at - bone.base;
                    let now = way + moved[rests.on].off(rests.at) - off;
                    libm::atan2f(cross(way, now), way.dot(now))
                }
                None => {
                    let own = before[k] + (after[k] - before[k]) * part.fract() + sinks(k);
                    let stays = if bone.hangs { STAYS } else { 1.0 };
                    turned[k] = turned[bone.from] * stays + own;
                    let most = MOST.to_radians();
                    let square = (turned[k] / most) * (turned[k] / most);
                    turned[k] / (1.0 + square * square).sqrt().sqrt()
                }
            };
            if bone.rests.is_some() {
                turned[k] = angle;
            }
            let (sin, cos) = libm::sincosf(angle);
            moved.push(Moved {
                angle,
                sin,
                less: cos - 1.0,
                base: bone.base,
                off,
            });
        }
        moved
    }

    /// Where the points of the mesh are on the canvas without any wind.
    pub fn rest(&self) -> Vec<Point> {
        self.mesh.iter().map(|held| held.at).collect()
    }

    /// Where the points of the mesh are on the canvas then.
    pub fn points(&self, moved: &[Moved]) -> Vec<Point> {
        let points = self.mesh.iter();
        points.map(|held| held.at + held.off(moved)).collect()
    }
}

/// Finds out which leaves rest on something, and where they touch it.
fn rest(bones: &mut [Bone], limbs: &[Limb]) {
    /// So many points of a bone are compared.
    const POINTS: usize = 50;
    for (k, on) in limbs
        .iter()
        .enumerate()
        .filter_map(|(k, limb)| Some((k, limb.on?)))
    {
        // The whole leaf goes along, up to the next fork.
        let mut first = k;
        let grow_from = |from: usize| {
            limbs
                .iter()
                .skip(1)
                .filter(|limb| limb.from == from)
                .count()
        };
        while limbs[first].from != 0 && grow_from(limbs[first].from) == 1 {
            first = limbs[first].from;
        }
        let way = bones[k].tip - bones[k].base;
        let along = (0..=POINTS).map(|part| bones[k].base + way * (part as f32 / POINTS as f32));
        let nearest = along.min_by(|a, b| bones[on].near(*a).1.total_cmp(&bones[on].near(*b).1));
        let rests = nearest.map(|at| Rests { first, on, at });
        let mut next = k;
        loop {
            bones[next].rests = rests;
            if next == first {
                break;
            }
            next = limbs[next].from;
        }
    }
}

/// How far each bone turns against the one before it, at evenly spaced moments of the loop: for the first moment all bones, then
/// for the next one. Also how each bone swings.
fn tracks(bones: &[Bone], wind: &Wind, wide: f32, long: f32, seed: u64) -> (Vec<f32>, Vec<Spring>) {
    let count = bones.len();
    let moments = (long * KEPT).ceil() as usize;
    let steps = moments * STEPS;
    let step = long / steps as f32;
    // How far each end is from the root along the plant, and how much is beyond it.
    let (mut far, mut beyond) = (vec![0.0_f32; count], vec![0.0_f32; count]);
    let length = |bone: &Bone| (bone.tip - bone.base).length();
    for (k, bone) in bones.iter().enumerate().skip(1) {
        far[k] = far[bone.from] + length(bone);
    }
    for (k, bone) in bones.iter().enumerate().skip(1).rev() {
        beyond[bone.from] = beyond[bone.from].max(beyond[k] + length(bone));
    }
    let whole = far.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
    // The wind where it comes into the picture. Everywhere else, it is the same a little later.
    let edge = (1.0 - wind.side()) / 2.0;
    let blows = (0..steps).map(|k| wind.at(k as f32 * step, edge));
    let blows = Vec::from_iter(blows);
    let sine = (0..steps).map(|k| libm::sinf(TAU * k as f32 / steps as f32));
    let sine = Vec::from_iter(sine);
    let mut tracks = vec![0.0; moments * count];
    let mut springs = vec![Spring::default(); count];
    for (k, bone) in bones.iter().enumerate().skip(1) {
        let mut dice = Dice::new(seed.wrapping_mul(0x9e37_79b9).wrapping_add(k as u64));
        let carries = (beyond[k] + length(bone)) / whole;
        let leaf = 1.0 - smooth((carries - LEAF[0]) / (LEAF[1] - LEAF[0]));
        let gives = TURNS.to_radians() * libm::logf((carries + TIP) / (beyond[k] / whole + TIP));
        let way = (bone.tip - bone.base) * (1.0 / length(bone).max(1e-6));
        let takes = way.y * -wind.side() - LIFTS * way.x;
        let side = if takes < 0.0 { -1.0 } else { 1.0 };
        let takes = side * takes.abs().max(LEAST) * dice.between(0.85, 1.15);
        let middle = (bone.base.x + bone.tip.x) / 2.0;
        let later = wind.later(middle / wide) + THROUGH * far[k] / whole + dice.between(0.0, LATER);
        let felt = |step_now: usize| {
            let at = (step_now as f32 - later / step).rem_euclid(steps as f32);
            let (now, part) = (at as usize % steps, at.fract());
            blows[now] + (blows[(now + 1) % steps] - blows[now]) * part
        };
        let mut eddy = |[least, most]: [f32; 2]| {
            let times = (dice.between(least, most) * long / 12.0).round().max(1.0) as usize;
            (times, dice.below(steps))
        };
        let slow = [eddy(SLOW_TIMES), eddy(SLOW_TIMES)];
        let quick = [eddy(QUICK_TIMES), eddy(QUICK_TIMES)];
        let both = |eddies: &[(usize, usize); 2], now: usize| {
            let one = |(times, begins): &(usize, usize)| sine[(times * now + begins) % steps];
            eddies.iter().map(one).sum::<f32>() / 2.0
        };
        let push = |now: usize| {
            let felt = felt(now);
            let gust = felt.max(0.0);
            let slow = both(&slow, now) * (SLOW * wind.strength.min(1.0) + SLOW_IN_GUST * gust);
            takes * felt + side * (slow + leaf * both(&quick, now) * QUICK * gust)
        };
        let (beats, damping) = match bone.hangs {
            true => HANGING,
            false => (SWINGS[0] + (SWINGS[1] - SWINGS[0]) * leaf, DAMPING),
        };
        // A spring with a push that stays the same during a step has an exact solution.
        let quickness = TAU * beats;
        springs[k] = Spring {
            gives,
            quickness,
            damping,
        };
        let own = quickness * (1.0 - damping * damping).sqrt();
        let fades = libm::expf(-damping * quickness * step);
        let (sin, cos) = libm::sincosf(own * step);
        let (mut at, mut speed) = (0.0, 0.0);
        // The second time around, it ends as it began.
        for now in 0..2 * steps {
            if now >= steps && now.is_multiple_of(STEPS) {
                tracks[(now - steps) / STEPS * count + k] = gives * at;
            }
            let push = push(now % steps);
            let off = at - push;
            let slowed = damping * quickness / own * sin;
            at = push + fades * (off * (cos + slowed) + speed * sin / own);
            speed = fades * (speed * (cos - slowed) - off * quickness * quickness / own * sin);
        }
    }
    (tracks, springs)
}

#[cfg(test)]
mod tests {
    use beaker_collage::bough::stand;
    use beaker_collage::image::load_from_memory;
    use beaker_collage::Decoration;

    use super::*;
    use crate::pace::SECONDS;

    const WIDE: f32 = 800.0;

    fn plants() -> impl Iterator<Item = Decoration> {
        let has_limbs = |plant: &Decoration| {
            let bough = plant.origin().bough.as_ref();
            bough.is_some_and(|bough| !bough.limbs.is_empty())
        };
        Decoration::ALL.iter().copied().filter(has_limbs)
    }

    fn swaying(plant: Decoration, long: f32, seed: u64) -> (Planted, Swaying) {
        let wind = Wind::new(long, 1.0, &[], &[], &mut Dice::new(seed));
        let planted = stand(&[plant], Point::new(WIDE, 600.0), seed)[0];
        (planted, Swaying::new(&planted, &wind, WIDE, long, seed))
    }

    #[test]
    fn plants_end_as_they_began_and_never_jump() {
        for (plant, long) in
            plants().flat_map(|plant| [3.0, 12.0, SECONDS].map(|long| (plant, long)))
        {
            let (_, swaying) = swaying(plant, long, 3);
            let mut last = swaying.points(&swaying.at(0.0));
            for k in 1..=(25.0 * long) as usize {
                let next = swaying.points(&swaying.at(k as f32 / 25.0));
                let far = last.iter().zip(&next).map(|(a, b)| (*a - *b).length());
                let far = far.fold(0.0, f32::max);
                assert!(far < 0.006 * swaying.side, "{plant}, {long} s: {far}");
                last = next;
            }
        }
    }

    #[test]
    fn a_twig_dips_under_a_bird_and_comes_back() {
        const LANDS: f32 = 1.0;
        const LEAVES: f32 = 9.0;
        for plant in plants() {
            let (planted, swaying) = swaying(plant, 30.0, 3);
            for perch in planted
                .perches()
                .iter()
                .filter(|perch| perch.line.len() > 1)
            {
                let held = swaying.hold(perch.line[perch.line.len() / 2]);
                // How far the twig is below its usual place
                let down = |weight: f32, time: f32| {
                    let mut load = swaying.load(held.at, weight, LANDS);
                    load.until = LEAVES;
                    let under = held.off(&swaying.under(time, &[&load], time));
                    (under - held.off(&swaying.at(time))).y / swaying.side
                };
                assert_eq!([down(1.0, 0.9), down(1.0, LANDS)], [0.0, 0.0], "{plant}");
                let [light, heavy] = [0.3, 1.0].map(|weight| down(weight, 8.0));
                assert!(
                    0.0 < light && light < heavy && heavy < 0.03,
                    "{plant}: {heavy}"
                );
                // It swings up when the bird leaves, and then it is where it was.
                assert!(down(1.0, 10.5) < 0.5 * heavy, "{plant}");
                assert!(down(1.0, 25.0).abs() < 0.0005, "{plant}");
            }
        }
    }

    /// Where a leaf crosses a branch, both share the mesh.
    #[test]
    fn nothing_is_stretched_much() {
        for plant in plants() {
            let picture = load_from_memory(plant.file()).unwrap().into_rgba8();
            let size = Point::new(picture.width() as f32, picture.height() as f32);
            let (_, swaying) = swaying(plant, 12.0, 5);
            let rest = Vec::from_iter(swaying.mesh.iter().map(|held| held.at));
            let is_covered = |triangle: &&[u32; 3]| {
                let sum = triangle.iter().map(|k| swaying.uv[*k as usize]);
                let middle = sum.fold(Point::default(), |a, b| a + b * (1.0 / 3.0));
                let at = [middle.x * size.x, middle.y * size.y].map(|at| at as u32);
                picture.get_pixel(at[0], at[1]).0[3] > 128
            };
            let covered = Vec::from_iter(swaying.triangles.iter().filter(is_covered));
            assert!(covered.len() > 300, "{plant}");
            let mut most = 0.0_f32;
            let mut many = 0;
            for moment in 0..60 {
                let points = swaying.points(&swaying.at(moment as f32 / 5.0));
                for [a, b, c] in &covered {
                    for (from, to) in [(*a, *b), (*b, *c)] {
                        let [from, to] = [from as usize, to as usize];
                        let long = |points: &[Point]| (points[from] - points[to]).length();
                        let times = long(&points) / long(&rest);
                        most = most.max((times - 1.0).abs());
                        many += usize::from((times - 1.0).abs() > 0.2);
                    }
                }
            }
            println!("{plant}: {most:.2}, {many} of {}", 120 * covered.len());
            assert!(most < 0.5, "{plant}: {most}");
            assert!(many * 200 < 120 * covered.len(), "{plant}: {many}");
        }
    }

    #[test]
    fn tips_move_more_than_the_trunk() {
        for plant in plants() {
            let (_, swaying) = swaying(plant, SECONDS, 7);
            let angles = |k: usize| {
                let all =
                    (0..360).map(|now| swaying.at(now as f32 / 10.0)[k].angle.to_degrees().abs());
                all.fold(0.0, f32::max)
            };
            let is_tip = |k: &usize| swaying.bones.iter().skip(1).all(|bone| bone.from != *k);
            let mut tips = Vec::from_iter((1..swaying.bones.len()).filter(is_tip).map(angles));
            tips.sort_by(f32::total_cmp);
            let middle = tips[tips.len() / 2];
            println!("{plant}: trunk {:.2}, tips {middle:.2}", angles(1));
            assert!(angles(1) < 0.5 && (1.0..MOST).contains(&middle), "{plant}");
        }
    }

    #[test]
    fn a_log_and_a_plant_without_wind_stand_still() {
        let (_, log) = swaying(Decoration::Log, SECONDS, 1);
        assert_eq!((log.uv.len(), log.at(3.0).len()), (4, 0));
        let calm = Wind::new(SECONDS, 0.0, &[], &[], &mut Dice::new(1));
        let planted = stand(&[Decoration::Ardisia], Point::new(WIDE, 600.0), 1)[0];
        let plant = Swaying::new(&planted, &calm, WIDE, SECONDS, 1);
        let bough = Decoration::Ardisia.origin().bough.as_ref().unwrap();
        let [a, b, c, d] = planted.corners(bough);
        let points = plant.points(&plant.at(2.0));
        assert!(points
            .iter()
            .zip([a, b, d, c])
            .all(|(now, corner)| (*now - corner).length() < 0.01));
    }
}
