//! A flock crossing the sky. Each source photo supplies one set of pictures for the whole film.
//! A player draws the two halves of each picture in order, then puts the foreground back over them.

use anyhow::{ensure, Result};
use beaker_collage::geometry::{Dice, Point, Rect};
use beaker_collage::reason::{Reason, Source};
use beaker_collage::{Backdrop, Bird, Shape};
use beaker_world::flock::{self, Flock, Input, Place};
use beaker_world::STEPS;
use image::{imageops, RgbImage, RgbaImage};

use super::{paint, Light, Stage, View};
use crate::{Joint, Pose, Rig};

pub const LEFT_OUT: &str = "Not in the flock";
const PHASES: usize = 12;
const SIZES: [u32; 3] = [8, 24, 72];

/// Both halves share the line through the center along the body. The other edges are
/// offset from that line by the two wing vectors. All three vectors are in pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Flight {
    pub key: u32,
    pub picture: usize,
    pub center: Point,
    pub body: Point,
    pub wings: [Point; 2],
    pub light: Light,
}

pub struct Sky {
    pub background: RgbaImage,
    /// The first row hidden by the foreground in each column.
    pub below: Vec<u32>,
    /// Premultiplied RGBA, facing right.
    pub pictures: Vec<RgbaImage>,
}

pub struct Film {
    pub sky: Sky,
    groups: Vec<Group>,
    bodies: Vec<f32>,
    light: Light,
    middle: Point,
    meter: f32,
    distance: f32,
    steps: u32,
}

struct Group {
    flock: Flock,
    shape: Option<Input>,
}

fn body(bird: &Bird, pictures: &mut Vec<RgbaImage>) -> Result<(f32, Vec<Reason>), Reason> {
    let about = &bird.about;
    if let Some(pose) = about.pose.filter(|_| !about.is_flying()) {
        return Err(Reason::of_pose(pose, about.pose_sure, LEFT_OUT));
    }
    if bird.missing_part().is_some() || bird.has_lost_part || about.others > 0 {
        return Err(Reason::new(
            "Part of the bird is missing or hidden",
            Source::Outline,
            LEFT_OUT,
        )
        .because("your photo doesn't show the whole bird on its own"));
    }
    let rig = Rig::of(bird);
    let Some([a, b]) = rig
        .wings
        .first_chunk()
        .filter(|_| rig.source(Joint::WingTip(1)) == Source::Photo)
    else {
        return Err(Reason::new("Can't see both wings", Source::Photo, LEFT_OUT)
            .because("beaker couldn't find both spread wings in your photo"));
    };
    let center = (a.shoulder + b.shoulder) / 2.;
    let axis = Point::toward(rig.axis);
    let down = Point::new(-axis.y, axis.x);
    let tips = [a, b].map(|wing| (wing.tip - center).dot(down));
    // A view from below can be vertical in the photo. The scene's side view test
    // alone would mistake that for a bird coming straight at us.
    let length = rig
        .tail
        .zip(rig.head)
        .map_or(0., |(tail, head)| (tail.to - head.middle).length());
    let span = (a.tip - b.tip).length();
    if tips[0] * tips[1] >= 0. || (View::of(bird, &rig).0 == View::Front && length < 0.35 * span) {
        return Err(
            Reason::new("Wings overlap or body seen end on", Source::Photo, LEFT_OUT)
                .because("beaker needs a side or underside view with the wings apart"),
        );
    }
    let names = about.names.as_ref();
    let meters = names
        .and_then(|n| n.traits)
        .map_or(0.45, |t| t.wingspan() / 100.);
    let side = 2.2
        * bird
            .outline
            .extremes
            .iter()
            .map(|p| (*p - center).length())
            .fold(0., f32::max);
    let skin = crate::Skin::new(bird, rig, &paint::area(bird));
    let picture = paint::Picture::new(paint::picture(bird, &skin, 216. / side));
    for k in 0..PHASES {
        let mut pose = Pose::default();
        pose.flap(k as f32 / PHASES as f32, 1.15);
        let mut points = skin.bent(&pose);
        for p in &mut points {
            let at = (*p - center) * (216. / side);
            *p = Point::new(108. + at.dot(axis), 108. + at.dot(down));
        }
        let mut canvas = RgbaImage::new(216, 216);
        picture.paint(&mut canvas, &skin, &points, &[]);
        pictures.extend(
            SIZES.map(|size| imageops::resize(&canvas, size, size, imageops::FilterType::Triangle)),
        );
    }
    let why = Reason::new("Both wings spread", Source::Photo, "Flies in the flock")
        .because("your photo shows the whole bird with both wings spread");
    let mut reasons = vec![why];
    reasons.extend(skin.rig.reasons);
    if names.is_some_and(|n| n.traits.is_some()) {
        reasons.push(Reason::of_size(names, true, 1., 0).so("Uses the wingspan of its species"));
    }
    Ok((meters * side / span, reasons))
}

pub struct Choice {
    pub size: [u32; 2],
    pub seed: u64,
    pub count: u16,
    pub seconds: f32,
    pub light: f32,
    pub shape: Option<Shape>,
}

/// Prepare one cutout at a time so a player can show progress and explain each choice.
pub struct Fliers<'a> {
    choice: &'a Choice,
    chosen: Vec<&'a Bird>,
    pictures: Vec<RgbaImage>,
    bodies: Vec<f32>,
}

impl<'a> Fliers<'a> {
    pub fn new(choice: &'a Choice) -> Self {
        Self {
            choice,
            chosen: Vec::new(),
            pictures: Vec::new(),
            bodies: Vec::new(),
        }
    }

    pub fn add(&mut self, bird: &'a Bird) -> Result<Vec<Reason>, Reason> {
        if self.bodies.len() >= self.choice.count as usize {
            return Err(Reason::new(
                "More photos than birds",
                Source::Person,
                LEFT_OUT,
            ));
        }
        let (side, why) = body(bird, &mut self.pictures)?;
        self.chosen.push(bird);
        self.bodies.push(side);
        Ok(why)
    }

    pub fn film(self, stage: &Stage, picture: RgbImage) -> Result<Film> {
        let Self {
            choice,
            chosen,
            pictures,
            bodies,
        } = self;
        ensure!(!chosen.is_empty(), "for a flock, use a photo of a whole bird in flight from below or the side with both wings spread");
        let [w, h] = choice.size.map(|v| v as f32);
        ensure!(
            w > 0. && h > 0. && choice.count > 0,
            "a flock needs birds and a canvas"
        );
        let mut part = stage.part(Default::default(), w / h);
        // Keep the horizon in the lower third even when a tall photo fills a wide frame.
        let high = part.size().y;
        part.top = (stage.sky - high * 0.47).clamp(0., (1. - high).max(0.));
        part.bottom = part.top + high;
        let row = |y: f32| ((y - part.top) * h / high).clamp(0., h);
        let sky = row(stage.sky.min(stage.horizon.unwrap_or(1.)));
        ensure!(
            sky > 0.,
            "there is no sky for a flock here, so choose a background with open sky"
        );
        let mut below = vec![sky as u32; w as usize];
        if let Some(cover) = &stage.cover {
            let ridge = super::plan::Hides::new(cover, &part, [w, h]);
            for (x, y) in below.iter_mut().enumerate() {
                let x = x as f32 + 0.5;
                *y = (*y).min(ridge.top(x, x) as u32);
            }
        }
        // The flock flies about 18 meters above the ground. It can fly farther
        // away to fit the sky or to pass behind a distant perch.
        let mut meter = (w / 63.).min(sky / 21.);
        if let Some((eye, horizon)) = stage.eye.zip(stage.horizon).filter(|(eye, _)| *eye < 18.) {
            let above = (horizon - part.top) * h / high - sky / 2.;
            meter = meter.min(above / (18. - eye));
        }
        for perch in &stage.perches {
            if let Some(scale) = perch.meter.filter(|ends| ends.iter().all(|m| *m > 0.)) {
                meter = meter.min(scale[0].min(scale[1]) * w / part.size().x);
            }
            if let [at] = &perch.line[..] {
                let x = (at.x - part.left) / part.size().x * w;
                let half = perch.meter_at(0.).unwrap_or(0.1) * w / part.size().x * 0.15;
                for i in (x - half) as usize..((x + half).ceil() as usize).min(below.len()) {
                    below[i] = below[i].min(row(at.y) as u32);
                }
            }
        }
        // Birds turn in a few meters. Give narrow strokes and wingtips more room
        // than the broad curves of a heart and allow longer for the approach.
        let detail = matches!(choice.shape, Some(Shape::Text(_) | Shape::Bird(_)));
        let extra = if detail { 1.65 } else { 1. };
        let steps =
            (choice.seconds.max(if detail { 19. } else { 15. }) * STEPS as f32).round() as u32;
        let room = Point::new((w * 0.79 / meter).min(60.), (sky * 0.79 / meter).min(32.)) * extra;
        meter /= extra;
        let groups = groups(choice, room, steps, &chosen)?;
        let background = Backdrop::new(picture, Point::default()).part(part, choice.size);
        let light = stage.light.unwrap_or(Light {
            gain: 1.,
            air: [205, 215, 230],
            haze: 0.,
        });
        Ok(Film {
            sky: Sky {
                background,
                below,
                pictures,
            },
            groups,
            bodies,
            light: Light {
                gain: light.gain * 0.65,
                haze: light.haze + 0.07,
                ..light
            }
            .part(choice.light),
            middle: Point::new(w / 2., sky / 2.),
            meter,
            distance: (h * 1.6 / high / meter).max(50.),
            steps,
        })
    }
}

impl Film {
    /// Sample the cutouts as well as the background. Even a cloudless sky
    /// needs dark colors for the birds and intermediate ones for their edges.
    pub fn colors(&self) -> crate::gif::Colors {
        let sky = &self.sky.background;
        let samples = RgbaImage::from_fn(sky.width(), sky.height() / 12, |x, y| {
            let at = (y * sky.width() + x) as usize;
            let picture = &self.sky.pictures[at % self.sky.pictures.len()];
            let side = picture.width();
            let p = picture.get_pixel(side / 2, y % side);
            let mut color = *sky.get_pixel(x, y * 6);
            for k in 0..3 {
                color[k] = (f32::from(p[k]) * self.light.gain
                    + f32::from(color[k]) * (1. - f32::from(p[3]) / 255.))
                    as u8;
            }
            color
        });
        crate::gif::Colors::of(&[sky.clone(), samples])
    }

    /// Advance to a fraction of the loop, in order from zero to one.
    pub fn frame(&mut self, time: f32) -> Vec<Flight> {
        let time = time.clamp(0., 1.);
        let step = time * self.steps as f32;
        let target = step.ceil() as u32;
        let back = (target as f32 - step) / STEPS as f32;
        for group in &mut self.groups {
            while group.flock.step < target {
                let step = group.flock.step;
                let t = step as f32 / self.steps as f32;
                let goal = [
                    45. * (t - 0.44) + 11. * libm::sinf(10. * t),
                    9. * libm::sinf(8. * t),
                    5. * libm::sinf(13. * t),
                ];
                let go = (step, Input::Go(goal));
                if let Some(shape) = group.shape.take_if(|_| step == self.steps / 5) {
                    group.flock.step(&[go, (step, shape)]);
                } else {
                    group.flock.step(&[go]);
                }
            }
        }
        let mut birds = Vec::from_iter(self.groups.iter().flat_map(|group| &group.flock.birds));
        birds.sort_unstable_by(|a, b| a.near().total_cmp(&b.near()).then(a.key.cmp(&b.key)));
        let mut flights = Vec::from_iter(birds.into_iter().map(|b| self.project(b, back)));
        // A common drift carries even the last stragglers beyond the frame at both ends.
        let end = time > 0.5;
        let edge = |f: &Flight| {
            if end {
                2. * self.middle.x - f.center.x
            } else {
                f.center.x
            }
        };
        let reach = flights.iter().map(edge).fold(0., f32::max)
            + 5. * self.meter * self.bodies.iter().copied().fold(0., f32::max);
        let shift = reach * (1. - time.min(1. - time) * 4.).max(0.).powi(2);
        for f in &mut flights {
            f.center.x += if end { shift } else { -shift };
        }
        flights.retain(|f| {
            let r = f.body.length() + f.wings[0].length().max(f.wings[1].length());
            f.center.x + r > 0.
                && f.center.x - r < 2. * self.middle.x
                && f.center.y + r > 0.
                && f.center.y - r < 2. * self.middle.y
        });
        flights
    }

    fn project(&self, bird: &flock::Bird, back: f32) -> Flight {
        // The simulation advances by the new velocity each step. Interpolate
        // within that step so a 25 fps GIF doesn't alternate long and short jumps.
        let [x, near, z] = std::array::from_fn(|i| bird.at[i] - bird.velocity[i] * back);
        let depth = (self.distance - near).max(self.distance * 0.5);
        let scale = self.meter * self.distance / depth;
        let center = self.middle + Point::new(x, -z) * scale;
        let kind = bird.key as usize % self.bodies.len();
        let pixels = self.bodies[kind] * scale;
        let size = SIZES
            .iter()
            .position(|&n| n as f32 >= pixels)
            .unwrap_or(SIZES.len() - 1);
        let phase = (bird.phase * PHASES as f32).round() as usize % PHASES;
        let picture = (kind * PHASES + phase) * SIZES.len() + size;
        let project = |[a, b, c]: Place| Point::new(a + x * b / depth, -c - z * b / depth) * pixels;
        let [a, b, c] = bird.direction();
        let [u, v, w] = bird.up;
        let across = project([b * w - c * v, c * u - a * w, a * v - b * u]);
        let lift = project(bird.up)
            * (0.15 + 0.75 * libm::sinf((bird.phase - 0.06) * std::f32::consts::TAU));
        let wings = [(lift - across) / 2., (lift + across) / 2.];
        let sky = &self.sky.background;
        let x = (center.x as u32).min(sky.width() - 1);
        let y = (center.y as u32).min(sky.height() - 1);
        let [r, g, blue, _] = sky.get_pixel(x, y).0;
        let glare = ((f32::from(r) + f32::from(g) + f32::from(blue) - 660.) / 105.).clamp(0., 1.);
        let light = Light {
            gain: self.light.gain * (1. - self.light.haze * glare),
            haze: (self.light.haze * (depth / self.distance + glare * 2.)).clamp(0., 1.),
            ..self.light
        };
        Flight {
            key: bird.key,
            picture,
            center,
            body: project([a, b, c]),
            wings,
            light,
        }
    }
}

// One flock per closed curve, so birds never draw a line between two letters.
// Divide the birds by the length of each curve, including those around holes.
fn groups(choice: &Choice, room: Point, steps: u32, birds: &[&Bird]) -> Result<Vec<Group>> {
    let mut dice = Dice::new(choice.seed);
    let paths = match &choice.shape {
        None => vec![Vec::new()],
        Some(shape) => shape.outlines(room * 12., birds)?,
    };
    let length = |line: &Vec<Point>| {
        let pairs = line.iter().zip(line.iter().cycle().skip(1));
        pairs.map(|(a, b)| (*b - *a).length()).sum::<f32>().max(1.)
    };
    let total = paths.iter().map(length).sum::<f32>();
    let (mut along, mut key) = (0., 0);
    let mut groups = Vec::new();
    for path in paths {
        along += length(&path);
        let last = (along / total * f32::from(choice.count)).round() as u32;
        if last == key {
            continue;
        }
        let mut flock = Flock::new(dice.seed() as u32, [-20., 0., 0.]);
        for i in key..last {
            let at = [-22. + 8. * dice.bell(), 6. * dice.bell(), 3.5 * dice.bell()];
            flock.add(i, at, [1., 0., 0.2]);
        }
        let outline = path
            .iter()
            .map(|p| {
                let p = *p / 12. - room / 2.;
                [p.x, 0., -p.y]
            })
            .collect();
        let shape = (!path.is_empty()).then_some(Input::Shape {
            outline,
            steps: steps * 3 / 5,
        });
        groups.push(Group { flock, shape });
        key = last;
    }
    ensure!(!groups.is_empty(), "there is no outline to follow");
    Ok(groups)
}

impl Sky {
    /// Paint exactly the given rectangles from back to front, behind the foreground.
    pub fn paint(&self, flights: &[Flight]) -> RgbaImage {
        let mut frame = self.background.clone();
        let cross = |a: Point, b: Point| a.x * b.y - a.y * b.x;
        for f in flights {
            let picture = &self.pictures[f.picture];
            let side = picture.width() as f32;
            for (k, wing) in f.wings.into_iter().enumerate() {
                let det = cross(f.body, wing);
                if det.abs() < 0.01 {
                    continue;
                }
                let corner = f.center - f.body / 2.;
                let bounds = Rect::around([
                    corner,
                    corner + wing,
                    corner + f.body,
                    corner + wing + f.body,
                ]);
                let right = (bounds.right.ceil() as u32).min(frame.width());
                let bottom = (bounds.bottom.ceil() as u32).min(frame.height());
                for x in bounds.left as u32..right {
                    for y in bounds.top as u32..bottom.min(self.below[x as usize]) {
                        let mut sum = [0.; 4];
                        // Four samples keep a distant wing visible as it passes between two pixels.
                        for dx in [0.25, 0.75] {
                            for dy in [0.25, 0.75] {
                                let at = Point::new(x as f32 + dx, y as f32 + dy) - corner;
                                let u = cross(at, wing) / det;
                                let v = cross(f.body, at) / det;
                                if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                                    continue;
                                }
                                let row = (v * side * 0.5) as u32;
                                let row = if k == 0 {
                                    picture.width() / 2 - 1 - row
                                } else {
                                    picture.width() / 2 + row
                                };
                                let p = picture.get_pixel((u * side) as u32, row);
                                for (s, c) in sum.iter_mut().zip(p.0) {
                                    *s += f32::from(c) * 0.25;
                                }
                            }
                        }
                        if sum[3] == 0. {
                            continue;
                        }
                        let pixel = frame.get_pixel_mut(x, y);
                        let alpha = sum[3] / 255.;
                        let Light { gain, haze, air } = f.light;
                        for c in 0..3 {
                            let lit =
                                sum[c] * gain * (1. - haze) + f32::from(air[c]) * alpha * haze;
                            pixel[c] = (f32::from(pixel[c]) * (1. - alpha) + lit).round() as u8;
                        }
                    }
                }
            }
        }
        frame
    }
}
