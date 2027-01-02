//! Movements of single birds as frames and meshes for other programs (work in progress, not for main as it is).
use std::f32::consts::{PI, TAU};
use std::path::Path;

use anyhow::{Context, Result};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{self, Rgba, RgbaImage};
use beaker_collage::{About, Bird, Place};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::manner::{hop, in_the_air, Picks, FLICK, HOP};
use crate::scene::able::picks;
use crate::scene::paint::{picture, skin, Picture};
use crate::scene::{Role, View};
use crate::skin::{smooth, soft, Pose, Skin};
use crate::takeoff::{Ascent, Takeoff};

/// Pictures are drawn with so many times the pixels.
const FINE: f32 = 2.0;
/// So many seconds of its way are in one picture of a bird that darts.
const SHUTTER: f32 = 0.036;
const DOWN: f32 = 0.10;
const LEAP: f32 = 4.6;
const STEEP: f32 = 52.0;
const AIR: f32 = 0.05;
const CROUCH: f32 = 0.28;

#[derive(Clone)]
struct Frame {
    flies: bool,
    pose: Pose,
    place: Place,
    blur: Point,
    /// How far its anchor has gone, in pixels.
    way: Point,
}

#[derive(Clone)]
struct Move {
    name: &'static str,
    frames: Vec<Frame>,
    fps: f32,
    /// These frames can be repeated: from the first one to the one before the second.
    again: Option<[usize; 2]>,
    /// This frame can be held for as long as one wants.
    hold: Option<usize>,
    /// How far it gets in each repetition.
    note: &'static str,
}

struct One {
    bird: Bird,
    skin: Skin,
    picture: Picture,
}

impl One {
    fn new(known: &Value, size: f32) -> Result<Self> {
        let file = known["file"].as_str().context("no file")?;
        let pixels = image::open(file)?.into_rgba8();
        let about: About = serde_json::from_value(known.clone())?;
        let bird = Bird::new(pixels, about).context("nothing visible")?;
        let bird = if known["keep"] == json!(true) { bird } else { bird.without_loose_pieces() };
        let skin = skin(&bird);
        let picture = Picture::new(picture(&bird, &skin, 1.5 * FINE * size));
        Ok(Self { bird, skin, picture })
    }
}

fn number(known: &Value, name: &str, otherwise: f32) -> f32 {
    known[name].as_f64().map_or(otherwise, |x| x as f32)
}

fn even(name: &'static str, frames: Vec<Frame>, fps: f32) -> Move {
    Move { name, frames, fps, again: None, hold: None, note: "" }
}

struct Maker<'a> {
    known: &'a Value,
    sit: Option<One>,
    fly: Option<One>,
    take: Option<Takeoff>,
    /// Pixels per unit of the sitting bird, or of the flying one if there is no other.
    size: f32,
    /// What is at the anchor, in units.
    foot: Point,
}

impl Maker<'_> {
    fn seat(&self) -> Place {
        let mut place = Place::new(0, Point::default(), self.size);
        place.at = self.foot * -self.size;
        place
    }
    fn still(&self, pose: Pose) -> Frame {
        Frame { flies: self.sit.is_none(), pose, place: self.seat(), blur: Point::default(), way: Point::default() }
    }
    fn there_and_back(&self, name: &'static str, steps: usize, fps: f32, to: Pose) -> Move {
        let share = |k: usize| soft(k as f32 / steps as f32);
        let up = (0..=steps).chain((0..steps).rev());
        let frames = up.map(|k| self.still(to.times(share(k)))).collect();
        Move { hold: Some(steps), ..even(name, frames, fps) }
    }

    fn at_rest(&self, out: &mut Vec<Move>) {
        let Some(one) = &self.sit else { return };
        let skin = &one.skin;
        let rig = &skin.rig;
        let get = |name: &str, otherwise: f32| number(&self.known["tune"], name, otherwise);
        let mass = rig.mass.unwrap_or(200.0);
        let cut = rig.is_cut || self.known["cut"] == json!(true);
        let free = if cut { 0.0 } else { 1.0 };
        let dir = if rig.faces_right { 1.0 } else { -1.0 };
        let us = rig.head.is_some_and(|head| head.looks_at_us);
        // Breathing. Everything is at its place at the beginning, in the middle and at the end.
        let count = 24;
        let idle = (0..count).map(|k| {
            let wave = libm::sinf(k as f32 / count as f32 * TAU);
            let pose = Pose {
                breath: 0.03 * wave,
                lean: free * 0.45 * wave,
                tail: 0.8 * wave,
                ..Pose::STILL
            };
            self.still(pose)
        });
        let fps = if mass > 400.0 { 6.0 } else { 7.5 };
        out.push(Move { again: Some([0, count]), ..even("idle", idle.collect(), fps) });
        // The feathers are raised and laid down again.
        let fluff = (0..=14).map(|k| {
            let part = k as f32 / 14.0;
            let share = libm::sinf(part * PI);
            let pose = Pose {
                breath: get("fluff", 0.085) * share * share,
                tail: 5.0 * libm::sinf(part * 3.0 * TAU) * share,
                crouch: free * 0.012 * share,
                ..Pose::STILL
            };
            self.still(pose)
        });
        out.push(even("fluff", fluff.collect(), 12.0));
        if rig.head.is_some() {
            if !rig.eyes.is_empty() {
                let blink = [0.0, 0.6, 1.0, 0.7, 0.3, 0.0].map(|blink| self.still(Pose { blink, ..Pose::STILL }));
                out.push(even("blink", blink.to_vec(), 20.0));
            }
            let much = get("look", 1.0);
            let turn = self.there_and_back("look_at_us", 5, 12.0, Pose { turn: 20.0 * much, nod: -2.0, ..Pose::STILL });
            out.push(turn);
            if us {
                let other = Pose { turn: -20.0 * much, nod: -2.0, ..Pose::STILL };
                out.push(Move { name: "look_aside", ..self.there_and_back("look_aside", 5, 12.0, other) });
            }
            out.push(self.there_and_back("look_up", 5, 12.0, Pose { nod: -13.0 * much, turn: 4.0, reach: 0.02, lean: free * -1.5, ..Pose::STILL }));
            out.push(self.there_and_back("look_down", 5, 12.0, Pose { nod: 13.0 * much, turn: 3.0, reach: 0.03, lean: free * 1.5, ..Pose::STILL }));
            // The bill does not open. The head goes up, and the chest pulses.
            let to = Pose { nod: -10.0 * much, reach: 0.02, lean: free * -1.0, tail: -3.0, ..Pose::STILL };
            let mut sings = Vec::from_iter((0..4).map(|k| to.times(soft(k as f32 / 4.0))));
            let pulse = (0..16).map(|k| {
                let wave = libm::sinf(k as f32 / 8.0 * PI);
                let more = Pose { breath: 0.035 * wave, nod: -2.5 * wave, tail: -2.5 * wave, ..Pose::STILL };
                to.plus(&more)
            });
            sings.extend(pulse);
            sings.extend((0..=4).rev().map(|k| to.times(soft(k as f32 / 4.0))));
            let sings = sings.into_iter().map(|pose| self.still(pose)).collect();
            out.push(Move { again: Some([4, 20]), ..even("sing", sings, 14.0) });
            if !us && self.known["no_preen"] != json!(true) {
                let share = |k: f32| {
                    let nibble = libm::sinf(k / 8.0 * TAU);
                    Pose { nod: 21.0 + 3.0 * nibble, turn: 7.0, reach: -0.025, ..Pose::STILL }
                };
                let mut poses = Vec::from_iter((0..6).map(|k| share(0.0).times(soft(k as f32 / 6.0))));
                poses.extend((0..16).map(|k| share(k as f32)));
                poses.extend((0..=6).rev().map(|k| share(0.0).times(soft(k as f32 / 6.0))));
                let frames = poses.into_iter().map(|pose| self.still(pose)).collect();
                out.push(Move { again: Some([6, 14]), ..even("preen", frames, 10.0) });
            }
            // Asleep: the eyes are closed, the head sinks and is drawn in.
            let to = Pose { blink: 1.0, nod: get("sleep_nod", 11.0), reach: get("sleep_reach", -0.05), crouch: free * get("sleep_crouch", 0.05), tail: -3.0, ..Pose::STILL };
            let mut poses = Vec::from_iter((0..8).map(|k| to.times(soft(k as f32 / 8.0))));
            poses.extend((0..24).map(|k| {
                let wave = libm::sinf(k as f32 / 24.0 * TAU);
                to.plus(&Pose { breath: 0.028 * wave, nod: 0.6 * wave, ..Pose::STILL })
            }));
            poses.extend((0..=8).rev().map(|k| to.times(soft(k as f32 / 8.0))));
            let frames = poses.into_iter().map(|pose| self.still(pose)).collect();
            out.push(Move { again: Some([8, 32]), ..even("sleep", frames, 6.0) });
            let view = match us || self.known["front"] == json!(true) {
                true => View::Front,
                false => View::Side { goes_right: rig.faces_right },
            };
            let role = if self.known["swims"] == json!(true) { Role::Swim } else { Role::Perch };
            let climbs = self.known["climbs"] == json!(true);
            if climbs {
                // It drums on the trunk: the head goes back and forth, and the body follows a little.
                let back = Pose { nod: -9.0, reach: -0.03, lean: -2.0, ..Pose::STILL };
                let hits = Pose { nod: 5.0, reach: 0.06, lean: 2.5, ..Pose::STILL };
                let mut poses = Vec::from_iter((0..4).map(|k| back.times(soft(k as f32 / 4.0))));
                for _ in 0..4 {
                    poses.extend([back, back.times(0.3).plus(&hits.times(0.6)), hits, back.times(0.7)]);
                }
                poses.extend((0..=4).rev().map(|k| back.times(soft(k as f32 / 4.0))));
                let frames = poses.into_iter().map(|pose| self.still(pose)).collect();
                out.push(Move { again: Some([4, 8]), ..even("drum", frames, 30.0) });
                let count = 12;
                let frames = (0..=count).map(|k| {
                    let part = k as f32 / count as f32;
                    let far = smooth((part - 0.25) / 0.45);
                    let pose = Pose { crouch: 0.05 * libm::sinf(part * PI), lean: 3.0 * libm::sinf(part * TAU), tail: -4.0 * libm::sinf(part * PI), ..Pose::STILL };
                    Frame { way: Point::new(0.0, -0.45 * self.size * far), ..self.still(pose) }
                });
                out.push(even("climb", frames.collect(), 24.0));
            }
            if let (Some(Picks { down, rises, .. }), false) = (picks(skin, view, role, self.foot), cut || climbs) {
                let share = |k: usize| down.times(soft(k as f32 / 8.0));
                let mut poses = Vec::from_iter((0..8).map(share));
                poses.extend((0..16).map(|k| {
                    let up = libm::sinf(k as f32 / 8.0 * PI);
                    down.times(1.0 - rises * up * up)
                }));
                poses.extend((0..=8).rev().map(share));
                let frames = poses.into_iter().map(|pose| self.still(pose)).collect();
                out.push(Move { again: Some([8, 16]), hold: Some(8), ..even("eat", frames, 13.0) });
                // It takes some water, and raises its head so that the water runs down.
                let up = Pose { nod: -14.0, lean: free * -1.5, ..Pose::STILL };
                let mut poses = Vec::from_iter((0..8).map(share));
                poses.extend((0..6).map(|_| down));
                poses.extend((1..=8).rev().map(share));
                poses.extend((0..=5).map(|k| up.times(soft(k as f32 / 5.0))));
                poses.extend((0..7).map(|_| up));
                poses.extend((0..=5).rev().map(|k| up.times(soft(k as f32 / 5.0))));
                let frames = poses.into_iter().map(|pose| self.still(pose)).collect();
                out.push(Move { hold: Some(8), ..even("drink", frames, 11.0) });
            }
        }
        if rig.tail.is_some() {
            let flick = (0..=10).map(|k| self.still(Pose { tail: 9.0 * crate::manner::flick(k as f32 / 10.0), ..Pose::STILL }));
            out.push(even("flick", flick.collect(), 10.0 / FLICK));
        }
        if !cut && mass < get("hops_below", 450.0) && self.known["climbs"] != json!(true) {
            let count = 14;
            let frames = (0..=count).map(|k| {
                let part = k as f32 / count as f32;
                let mut pose = Pose::STILL;
                hop(&mut pose, part, 0.8);
                let way = Point::new(dir * 0.55 * self.size * in_the_air(part), 0.0);
                Frame { way, ..self.still(pose) }
            });
            out.push(even("hop", frames.collect(), count as f32 / HOP));
        }
        let takes = (0.42 * libm::powf(mass, 0.17)).clamp(0.55, 1.7);
        if cut || self.known["no_walk"] == json!(true) || self.known["climbs"] == json!(true) {
        } else if let (true, Some(first)) = (skin.stride() > 0.0, skin.stands()) {
            let one = Point::new(1.0, 0.0);
            let at = |steps: f32| skin.walk(first + steps, one).unwrap_or_default();
            let long = at(1.0).1.x - at(0.0).1.x;
            let n = 12;
            let frames = (0..=2 * n).map(|k| {
                let steps = k as f32 / n as f32;
                let share = smooth(4.0 * steps.min(2.0 - steps));
                let (mut pose, by) = at(steps);
                pose.lift = pose.lift.map(|lift| lift * share);
                let way = steps * long;
                let mut place = self.seat();
                place.at += Point::new(by.x - at(0.0).1.x - way, by.y - at(0.0).1.y * (1.0 - steps.min(1.0))) * self.size;
                Frame { place, way: Point::new(way * self.size, 0.0), ..self.still(pose) }
            });
            out.push(Move { again: Some([n / 2, n / 2 + n]), note: "legs", ..even("walk", frames.collect(), n as f32 / takes) });
        } else {
            // Legs that can't be moved are off the ground while the bird moves, so they don't slide. As in beaker.
            let n = 8;
            let frames = (0..=2 * n).map(|k| {
                let steps = k as f32 / n as f32;
                let part = ((steps - steps.floor()) / 0.75).min(1.0);
                let air = 0.045 * 4.0 * part * (1.0 - part);
                let side = if steps.floor().rem_euclid(2.0) < 1.0 { 1.0 } else { -1.0 };
                let mut place = self.seat();
                let turn = 2.2 * side * libm::sinf(part * PI);
                place.turn = turn;
                // It rocks over its feet.
                let moved = place.frame().to_canvas(self.foot);
                place.at += moved * -1.0 - Point::new(0.0, air * self.size);
                Frame { place, way: Point::new(dir * 0.24 * (steps.floor() + smooth(part)) * self.size, 0.0), ..self.still(Pose::STILL) }
            });
            out.push(Move { again: Some([0, 2 * n]), note: "waddles", ..even("walk", frames.collect(), 2.0 * n as f32 / takes) });
        }
        if self.take.is_none() && !cut && self.known["never_flies"] != json!(true) {
            self.darts(one, dir, out);
        }
    }

    /// A bird that is never seen in the air: it crouches and leaps, and is a blur then.
    fn darts(&self, one: &One, dir: f32, out: &mut Vec<Move>) {
        let skin = &one.skin;
        let stretch = skin.stretch();
        let push = 2.0 * (DOWN + stretch).max(0.16) / (LEAP * Point::toward(STEEP).y);
        let begins = CROUCH + push + AIR;
        let along = Point::toward(skin.rig.axis);
        let pitch = libm::atan2f(along.y, along.x.abs().max(0.05)).to_degrees();
        let pitch = pitch.clamp(-60.0, 60.0);
        let pushes = |time: f32, lands: bool| {
            let off = -AIR;
            let down = smooth((time - (off - push - CROUCH)) / (0.8 * CROUCH));
            let up = ((time - (off - push)) / push).clamp(0.0, 1.0);
            let up = up * up;
            let trail = smooth((time - off) / 0.06);
            let (lean, swing) = if lands { (0.3, 14.0) } else { (1.0, -14.0) };
            Pose {
                crouch: DOWN * down - (DOWN + stretch) * up,
                lean: lean * (6.0 * down + 8.0 * up),
                reach: 0.03 * down,
                swing: [swing * trail; 2],
                ..Pose::STILL
            }
        };
        let way = |time: f32| {
            let way = Ascent::default().at(time);
            Point::new(dir * way.x, -way.y) * self.size
        };
        let dart = |climb: f32, share: f32| {
            let pose = Pose { crouch: -stretch, swing: [-14.0; 2], ..Pose::STILL };
            let mut place = self.seat();
            let turn = dir * (-climb - pitch).clamp(-50.0, 50.0) * 0.8 * share;
            place.turn = turn;
            // It turns around its middle and not around its feet.
            place.at = self.seat().at;
            let blur = Point::new(dir * Point::toward(climb).x, -Point::toward(climb).y) * (7.0 * SHUTTER * self.size * share);
            Frame { pose, place, blur, ..self.still(Pose::STILL) }
        };
        let fps = 24.0;
        let count = (begins * fps).ceil() as i32;
        let mut frames = Vec::from_iter((-count..0).map(|k| {
            let time = k as f32 / fps;
            Frame { way: way(time), ..self.still(pushes(time, false)) }
        }));
        for k in 0..=5 {
            let time = k as f32 / fps;
            frames.push(Frame { way: way(time), ..dart(30.0, smooth((k + 1) as f32 / 4.0)) });
        }
        out.push(even("takeoff", frames, fps));
        let back = |time: f32| {
            let way = way(time);
            Point::new(-way.x, way.y)
        };
        let mut frames = Vec::from_iter((0..=5).rev().map(|k| {
            let time = k as f32 / fps;
            Frame { way: back(time), ..dart(-25.0, smooth((k + 1) as f32 / 4.0)) }
        }));
        frames.extend((-count..0).rev().map(|k| {
            let time = k as f32 / fps;
            Frame { way: back(time), ..self.still(pushes(time, true)) }
        }));
        out.push(even("land", frames, fps));
        for (name, climb) in [("dart_up", 30.0), ("dart", 0.0), ("dart_down", -25.0)] {
            out.push(Move { again: Some([0, 1]), ..even(name, vec![dart(climb, 1.0)], 1.0) });
        }
    }

    fn in_the_air(&self, out: &mut Vec<Move>) {
        let Some(one) = &self.fly else { return };
        let beats = number(self.known, "beats", one.skin.rig.beats());
        let fps = 12.0 * beats;
        // With the same place as at the end of a takeoff, so that the anchor stays below the bird.
        let seat = self.seat();
        let climb = number(self.known, "climb", 6.0);
        let usual = Ascent::default();
        let level = match &self.take {
            Some(take) => take.at(5.0, climb, &seat, &Pose::STILL).place,
            None => {
                let along = Point::toward(one.skin.rig.axis);
                let to = -libm::atan2f(along.y, along.x.abs().max(0.05)).to_degrees();
                let side = if along.x < 0.0 { -1.0 } else { 1.0 };
                let turn = number(self.known, "level", to.clamp(-25.0, 25.0));
                Place { turn: side * turn, ..seat }
            }
        };
        let flying = |turns: f32, strength: f32| {
            let mut pose = Pose::STILL;
            if one.skin.can_beat() {
                pose.flap(turns, strength);
            }
            Frame { flies: true, pose, place: level, blur: Point::default(), way: Point::default() }
        };
        out.push(Move { again: Some([0, 1]), ..even("glide", vec![flying(0.0, 0.0)], 1.0) });
        if one.skin.can_beat() {
            let fly = (0..12).map(|k| flying(k as f32 / 12.0, 1.0)).collect();
            out.push(Move { again: Some([0, 12]), ..even("fly", fly, fps) });
            let begin = (0..6).map(|k| flying(k as f32 / 12.0 - 0.5, smooth(k as f32 / 6.0))).collect();
            out.push(even("glide_to_fly", begin, fps));
            let end = (0..=6).map(|k| flying(k as f32 / 12.0, 1.0 - smooth(k as f32 / 6.0))).collect();
            out.push(even("fly_to_glide", end, fps));
        }
        let (Some(take), Some(_)) = (&self.take, &self.sit) else { return };
        let calm = |time: f32| 1.0 - libm::expf(-time / 0.9);
        let count = |time: f32| 0.25 + beats * (time + 0.2 * 0.9 * calm(time));
        // The wings are where the movement `fly` begins when a takeoff ends and when a landing begins.
        let ends = |part: f32| {
            let times = (0..4000).map(|k| 0.7 + k as f32 * 0.001);
            let mut before = f32::MAX;
            for time in times {
                let now = (count(time) - part).rem_euclid(1.0);
                if now < before && before < f32::MAX {
                    return time;
                }
                before = now;
            }
            1.0
        };
        let dir = if take.goes_right { 1.0 } else { -1.0 };
        let fps = 24.0;
        let begins = take.begins();
        let air = |time: f32, whole: f32, back: bool| {
            let moment = match back {
                true => take.landing(-time, climb, &seat, &Pose::STILL),
                false => take.at(time, climb, &seat, &Pose::STILL),
            };
            let mut pose = moment.pose;
            if moment.is_flying {
                let turns = if back { 0.5 - count(time) } else { count(time) };
                pose = Pose::STILL;
                if one.skin.can_beat() {
                    pose.flap(turns, 1.0 + (1.0 - calm(time)) * (1.0 - smooth(time / whole)));
                }
            }
            let way = usual.at(time);
            let side = if back { -dir } else { dir };
            Frame { flies: moment.is_flying, pose, place: moment.place, blur: Point::default(), way: Point::new(side * way.x, -way.y) * self.size }
        };
        let first = (begins * fps).ceil() as i32;
        let long = ends(0.0);
        let last = (long * fps).round() as i32;
        let frames = (-first..0).map(|k| air(k as f32 / fps, long, false));
        let frames = frames.chain((0..last).map(|k| air((k as f32 + 0.5) / last as f32 * long, long, false)));
        out.push(even("takeoff", frames.collect(), fps));
        let long = ends(0.5);
        let last = (long * fps).round() as i32;
        let frames = (0..last).rev().map(|k| air((k as f32 + 0.5) / last as f32 * long, long, true));
        let frames = frames.chain((-first..0).rev().map(|k| air(k as f32 / fps, long, true)));
        out.push(even("land", frames.collect(), fps));
    }

    fn one(&self, flies: bool) -> &One {
        let one = if flies { self.fly.as_ref().or(self.sit.as_ref()) } else { self.sit.as_ref() };
        one.expect("there is a bird")
    }

    fn points(&self, frame: &Frame) -> Vec<Point> {
        let to = frame.place.frame();
        let bent = self.one(frame.flies).skin.bent(&frame.pose);
        bent.into_iter().map(|p| to.to_canvas(p)).collect()
    }

    /// The bird in the box, which is in pixels around the anchor.
    fn draw(&self, frame: &Frame, points: &[Point], [left, top, width, height]: [i32; 4]) -> RgbaImage {
        let one = self.one(frame.flies);
        let size = [(width as f32 * FINE) as usize, (height as f32 * FINE) as usize];
        let corner = Point::new(left as f32, top as f32);
        let copies = ((frame.blur.length() * FINE / 2.5).ceil() as usize).clamp(1, 40);
        let mut sum = vec![[0.0f32; 4]; size[0] * size[1]];
        for copy in 0..copies {
            let off = match copies {
                1 => Point::default(),
                _ => frame.blur * (copy as f32 / (copies - 1) as f32 - 0.5),
            };
            let moved = Vec::from_iter(points.iter().map(|p| (*p - corner + off) * FINE));
            let mut canvas = RgbaImage::new(size[0] as u32, size[1] as u32);
            one.picture.paint(&mut canvas, &one.skin, &moved, &[]);
            for (sum, pixel) in sum.iter_mut().zip(canvas.pixels()) {
                let [r, g, b, a] = pixel.0.map(f32::from);
                for (sum, value) in sum.iter_mut().zip([r * a, g * a, b * a, a]) {
                    *sum += value / copies as f32;
                }
            }
        }
        let fine = FINE as usize;
        RgbaImage::from_fn(width as u32, height as u32, |x, y| {
            let mut all = [0.0; 4];
            for v in 0..fine {
                for u in 0..fine {
                    let pixel = sum[(y as usize * fine + v) * size[0] + x as usize * fine + u];
                    for (all, value) in all.iter_mut().zip(pixel) {
                        *all += value / (fine * fine) as f32;
                    }
                }
            }
            let a = all[3];
            if a < 0.5 {
                return Rgba([0; 4]);
            }
            // What is there most of the time is opaque, as in beaker.
            let shown = if copies > 1 { 255.0 * (1.0 - libm::powf(0.03, a / 255.0)) } else { a };
            Rgba([all[0] / a, all[1] / a, all[2] / a, shown].map(|v| v.round().clamp(0.0, 255.0) as u8))
        })
    }
}

/// `args`: a list of birds as JSON, and the folder for the result.
pub fn make(args: &[String]) -> Result<()> {
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&args[0])?)?;
    all.par_iter().try_for_each(|known| {
        let id = known["id"].as_str().context("no id")?;
        bird(known, &Path::new(&args[1]).join(id)).with_context(|| id.to_owned())
    })
}

fn bird(known: &Value, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out.join("cells"))?;
    let first = if known["sit"].is_object() { &known["sit"] } else { &known["fly"] };
    let near = number(known, "near", 320.0);
    // The unit is only known when the bird is there.
    let trial = One::new(first, 1.0)?;
    let (width, height) = trial.bird.pixels.dimensions();
    let size = near / width.max(height) as f32 * trial.bird.unit;
    let sit = known["sit"].is_object().then(|| One::new(&known["sit"], size)).transpose()?;
    let fly = known["fly"].is_object().then(|| One::new(&known["fly"], 1.3 * size)).transpose()?;
    let foot = match (&sit, known["foot"].as_array()) {
        (Some(one), Some(foot)) => {
            let at = |k: usize, side: u32| foot[k].as_f64().unwrap_or(0.5) as f32 * side as f32;
            one.bird.to_units(Point::new(at(0, width), at(1, height)))
        }
        (Some(one), None) => {
            let area = Place::new(0, Point::default(), 1.0).bounds(&one.bird);
            Point::new((area.left + area.right) / 2.0, area.bottom)
        }
        _ => trial.skin.rig.body,
    };
    let take = sit.as_ref().zip(fly.as_ref()).and_then(|(a, b)| Takeoff::new(&a.skin, &b.skin));
    let take = take.map(|mut take| {
        take.size *= number(known, "ratio", 1.0);
        take
    });
    let maker = Maker { known, sit, fly, take, size, foot };
    let mut moves = Vec::new();
    maker.at_rest(&mut moves);
    maker.in_the_air(&mut moves);
    // Each picture is only there once.
    struct Cell {
        frame: Frame,
        points: Vec<Point>,
    }
    let mut cells: Vec<Cell> = Vec::new();
    let mut lists = Map::new();
    for one in &moves {
        let mut plays = Vec::new();
        for frame in &one.frames {
            let points = maker.points(frame);
            let same = |cell: &Cell| {
                cell.frame.flies == frame.flies
                    && (cell.frame.blur - frame.blur).length() < 0.2
                    && cell.points.iter().zip(&points).all(|(a, b)| (*a - *b).length() < 0.3)
            };
            let at = cells.iter().position(same).unwrap_or_else(|| {
                cells.push(Cell { frame: frame.clone(), points });
                cells.len() - 1
            });
            plays.push(at);
        }
        let round = |x: f32| (x * 10.0).round() / 10.0;
        let mut list = json!({ "fps": round(one.fps), "play": plays });
        let goes = one.frames.iter().any(|frame| frame.way.length() > 0.5);
        if goes {
            list["way"] = one.frames.iter().map(|frame| json!([round(frame.way.x), round(frame.way.y)])).collect();
        }
        if let Some(again) = one.again { list["loop"] = json!(again); }
        if let Some(hold) = one.hold { list["hold"] = json!(hold); }
        if !one.note.is_empty() { list["note"] = json!(one.note); }
        lists.insert(one.name.to_owned(), list);
    }
    let mut made = Vec::new();
    let mut raw = Vec::new();
    for (k, cell) in cells.iter().enumerate() {
        let one = maker.one(cell.frame.flies);
        let blur = Point::new(cell.frame.blur.x.abs(), cell.frame.blur.y.abs()) / 2.0;
        let used = one.skin.triangles.iter().flatten().map(|k| cell.points[*k as usize]);
        let area = Rect::around(used);
        let (left, top) = ((area.left - blur.x).floor() as i32 - 1, (area.top - blur.y).floor() as i32 - 1);
        let (right, bottom) = ((area.right + blur.x).ceil() as i32 + 1, (area.bottom + blur.y).ceil() as i32 + 1);
        let at = [left, top, right - left, bottom - top];
        maker.draw(&cell.frame, &cell.points, at).save(out.join(format!("cells/{k:03}.png")))?;
        let to = cell.frame.place.frame();
        let tenth = |p: Point| json!([(p.x * 10.0).round() / 10.0, (p.y * 10.0).round() / 10.0]);
        let skin = &one.skin;
        let feet = (0..skin.rig.legs.len()).filter_map(|leg| skin.foot(leg, &cell.frame.pose));
        let feet = Value::from_iter(feet.map(|p| tenth(to.to_canvas(p))));
        let bill = skin.bill(&cell.frame.pose).map(|p| tenth(to.to_canvas(p)));
        let axes = [
            to.to_canvas(Point::new(1.0, 0.0)) - to.to_canvas(Point::default()),
            to.to_canvas(Point::new(0.0, 1.0)) - to.to_canvas(Point::default()),
            to.to_canvas(Point::default()),
        ];
        let axes = Vec::from_iter(axes.iter().map(|p| [p.x, p.y]));
        made.push(json!({ "photo": if cell.frame.flies { "fly" } else { "sit" }, "box": at, "blur": [(cell.frame.blur.x * 10.0).round() / 10.0, (cell.frame.blur.y * 10.0).round() / 10.0], "feet": feet, "bill": bill,
            "at": axes }));
        for p in &one.skin.bent(&cell.frame.pose) {
            raw.extend_from_slice(&p.x.to_le_bytes());
            raw.extend_from_slice(&p.y.to_le_bytes());
        }
    }
    std::fs::write(out.join("points.bin"), raw)?;
    // The pictures for whoever bends them by themselves.
    let mut meshes = Map::new();
    for (name, one, times) in [("sit", &maker.sit, 1.0), ("fly", &maker.fly, maker.take.as_ref().map_or(1.0, |take| take.size))] {
        let Some(one) = one else { continue };
        let sharp = (number(known, "sharp", 1.6) * size * times).min(one.bird.unit);
        let (picture, uv) = picture(&one.bird, &one.skin, sharp);
        picture.save(out.join(format!("{name}.png")))?;
        let uv = Value::from_iter(uv.iter().flat_map(|p| [p.x, p.y]));
        let rig = &one.skin.rig;
        meshes.insert(name.to_owned(), json!({
            "uv": uv, "triangles": one.skin.triangles, "parts": one.skin.parts, "right": rig.faces_right, "flies": rig.is_flying,
            "cut": rig.is_cut, "wings": rig.wings.len(), "can_beat": one.skin.can_beat(), "beats": rig.beats(), "stride": one.skin.stride(),
            "stands": one.skin.stands(), "walks": one.skin.walks.so, "axis": rig.axis, "us": rig.head.map(|head| head.looks_at_us), "head": rig.head.map(|head| head.radius * size * times),
            "tail": rig.tail.is_some(), "legs": rig.legs.len(), "eyes": rig.eyes.len(),
            "length": length(&one.skin) * size * times, "size": size * times,
        }));
    }
    let text = json!({ "id": known["id"], "near": near, "size": size, "takeoff": maker.take.is_some(), "ratio": maker.take.as_ref().map(|take| take.size),
        "foot": [foot.x, foot.y], "cells": made, "moves": lists, "meshes": meshes });
    std::fs::write(out.join("made.json"), text.to_string())?;
    println!("{}: {} pictures", known["id"], cells.len());
    Ok(())
}

/// From the tip of the bill over the neck to the tip of the tail, in units.
fn length(skin: &Skin) -> f32 {
    let rig = &skin.rig;
    let Some(head) = rig.head else { return 0.0 };
    let bill = head.bill.unwrap_or(head.middle + Point::toward(head.facing) * (1.5 * head.radius));
    let tail = rig.tail.map_or(rig.body, |tail| tail.to);
    let from = rig.tail.map_or(rig.body, |tail| tail.from);
    (bill - head.middle).length() + (head.middle - head.neck).length() + (head.neck - from).length() + (from - tail).length()
}
