//! The animation: the same collage as in `collages`, whose birds move. It shares all of its state, so what is changed there
//! shows here, and the other way round. The studio finds the joints, bends the birds ahead of time and makes the GIF, and this
//! module draws them. `docs/development/animation.md` explains how.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Duration;

use beaker::collage::{Bird, Place, Point};
use beaker::count;
use beaker_animation::scene::explain::{beside_all, texts, Still, Tag};
use beaker_animation::scene::frame::read;
use beaker_animation::scene::paint::{Layer, Look as Of};
use beaker_animation::{Bone, Fix, Joint, Reason, Source};
use egui::epaint::{Mesh, Vertex};
use egui::{
    pos2, vec2, Align2, Color32, CursorIcon, Key, Pos2, Rect, Response, RichText, Role, Sense,
    Shape, Stroke, TextureId, Ui, Vec2, WidgetInfo,
};

use super::frames::Frames;
use super::library::shelf;
use super::panels::chip;
use super::scene::Film;
use super::{is_choosing, pill, quiet, Collages, Wish};
use crate::bones;
use crate::collage::animation::{FileKind, How, Make, Motion, Move, Pace, MOST};
use crate::collage::studio::animation::{Actor, Answer, Frames as Wanted, Order};
use crate::collage::studio::{film, Desk, Order as Any};
use crate::collage::{self, Format, Kind, Paper, Plan};
use crate::collection::Item;
use crate::frame::DrawerSize;
use crate::nav::{self, Over, Step};
use crate::sheets::collage::can_share;
use crate::style::{blue, bold, paper, sans, BODY};
use crate::view::{toggle_bones, Action, Cx, Drawer, Tab, Title, Tone, Verb, View};
use crate::why;
use crate::widgets::{self, knob, row, Button, Icon, Look, Segmented, Turned, KNOB};

/// How long the birds need to begin to move, or to move in another way, in seconds.
const BEGIN: f32 = 0.6;
/// If a point of a bird would go so far at once, in units, it goes there slowly.
const JUMP: f32 = 0.02;
/// The time between two frames, in milliseconds. Heads turn within 100.
const FRAME: u64 = 33;
/// A joint is taken by a finger or a mouse that is so close to it, in points.
const REACH: f32 = 28.0;
/// The room around a bird that beats its wings, in units.
const BEAT: f32 = 0.15;
/// How far a joint goes with an arrow key, in units of the bird.
const STEP: f32 = 0.02;
/// The radius of the button that plays a paused animation, in points.
const PLAY: f32 = 28.0;
/// How long a hint stays, in seconds.
const HINT: f64 = 4.0;
/// How long the pointer stays on a bird before its reasons appear, in seconds.
const STAY: f64 = 0.15;

/// Bends the picture of a bird. It gets the number of the bird, its texture, which area that shows in units of the bird, and
/// where a point of the bird is on the screen.
pub type Bend<'a> = &'a dyn Fn(u32, TextureId, [f32; 4], &dyn Fn(Point) -> Pos2) -> Option<Mesh>;

#[derive(Default)]
pub struct Animation {
    /// Until somebody touches the button, this is what the system asks for.
    is_paused: Option<bool>,
    frames: Frames,
    /// When they went on, in seconds.
    last: f64,
    /// What the frames show: how the birds move, and the version and the place of each one when all were there. Whenever it
    /// changes, another round begins.
    wanted: (How, Vec<(u32, Place)>),
    round: u32,
    /// The round of the last frame that was on the screen.
    shown: Option<u32>,
    /// How many of its frames are still to come.
    #[cfg(test)]
    due: u32,
    /// The birds whose mesh was ordered and has not come.
    #[cfg(test)]
    meshless: BTreeSet<u32>,
    /// The furthest that any joint went at once when there were other frames: of birds that kept their meshes, and of those that
    /// got others at the same moment.
    #[cfg(test)]
    jump: [f32; 2],
    actors: HashMap<u32, Moving>,
    /// A bird that moves keeps its mesh until there is a frame for the new one.
    coming: HashMap<u32, Moving>,
    /// Which meshes were ordered: for this texture, after joints came so many times, and with these corrections.
    asked: HashMap<u32, (TextureId, u32, Fix)>,
    /// The joint that is dragged, and how far it was from the finger.
    drag: Option<(Joint, egui::Vec2)>,
    gif: Option<Gif>,
    /// The number of the last GIF.
    number: u64,
    /// The tags of the birds, and what their places depend on. `None` while the birds fly to other places.
    tags: Tags,
    /// The bird under the pointer, and since when.
    pointed: (Option<u32>, f64),
    /// Since when there was a hint over the picture: why it is paused, one for everybody, and one for those who want to see why.
    hints: [Option<f64>; 3],
}

/// A knob of the tab "Motion".
struct Dial {
    name: &'static str,
    /// Its marks are at the same distance from each other.
    marks: &'static [f32],
    part: fn(&mut Motion) -> &mut f32,
}

/// Long names are not beside each other. The last one is only there if something moves in the wind.
const DIALS: [Dial; 4] = [
    Dial {
        name: "How often",
        marks: &[0.0, 0.5, 1.0, 2.0, 5.0, 10.0],
        part: |motion| &mut motion.lively.often,
    },
    Dial {
        name: "Speed",
        marks: &[0.25, 0.5, 1.0, 2.0],
        part: |motion| &mut motion.lively.speed,
    },
    Dial {
        name: "How much",
        marks: &[0.0, 0.5, 1.0, 1.5],
        part: |motion| &mut motion.lively.much,
    },
    Dial {
        name: "Wind",
        marks: &[0.0, 0.5, 1.0, 2.0, 3.0],
        part: |motion| &mut motion.wind,
    },
];

impl Dial {
    /// Where a value is, from 0 to the number of the last mark.
    fn place(&self, value: f32) -> f32 {
        let pairs = self.marks.windows(2);
        let part = |pair: &[f32]| ((value - pair[0]) / (pair[1] - pair[0])).clamp(0.0, 1.0);
        pairs.map(part).sum()
    }

    /// The round value at a place.
    fn value(&self, place: f32) -> f32 {
        let last = (place as usize).min(self.marks.len() - 2);
        let [from, to] = [self.marks[last], self.marks[last + 1]];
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

struct Tags {
    all: Option<Vec<Tag>>,
    birds: Vec<(Place, Vec<String>)>,
    canvas: Rect,
}

impl Default for Tags {
    fn default() -> Self {
        Self {
            all: None,
            birds: Vec::new(),
            canvas: Rect::NOTHING,
        }
    }
}

/// A bird that can move.
struct Moving {
    actor: Actor,
    /// As it is in the photo.
    mesh: Layer,
    reasons: Vec<Reason>,
    /// How much it moves, from 0 to 1. While a joint is dragged, the bird is as in its photo.
    awake: f32,
    /// Where its points were when it began to move in another way. `None` if that was as in the photo.
    before: Option<[Vec<Point>; 2]>,
    /// Where the vertices of the mesh and `Actor::ends` are now.
    now: [Vec<Point>; 2],
}

impl Moving {
    fn new(actor: Actor, mesh: Layer) -> Self {
        let mut new = Self {
            actor,
            mesh,
            reasons: Vec::new(),
            awake: 0.0,
            before: None,
            now: Default::default(),
        };
        new.now = new.still();
        new
    }

    /// Whether it is not as in its photo any more.
    fn has_begun(&self) -> bool {
        self.awake > 0.0 || self.before.is_some()
    }

    fn still(&self) -> [Vec<Point>; 2] {
        let ends = self.actor.ends().map(|end| end.at);
        [self.mesh.points.clone(), ends.collect()]
    }

    /// Its points in a frame, if it is in there.
    fn find<'a>(&self, layers: &'a [Layer]) -> Option<[&'a [Point]; 2]> {
        let version = self.actor.version as usize;
        let points = |look| {
            let layer = layers.iter().find(|layer| layer.look == look)?;
            Some(layer.points.as_slice())
        };
        Some([points(Of::Bird(version))?, points(Of::Bones(version))?])
    }

    /// Goes to points that belong to other motions than the last ones. It begins where it is, so that it does not jump.
    fn change(&mut self, points: Option<[&[Point]; 2]>) {
        let was = std::mem::take(&mut self.now);
        self.follow(points);
        let all = was.iter().zip(&self.now);
        let mut all = all.flat_map(|(was, now)| was.iter().zip(now));
        if points.is_some() && all.any(|(was, now)| (*now - *was).length() > JUMP) {
            (self.before, self.awake) = (Some(was), 0.0);
            self.follow(points);
        }
    }

    /// Goes to these points, as far as it is awake.
    fn follow(&mut self, points: Option<[&[Point]; 2]>) {
        self.before.take_if(|_| points.is_none());
        self.now = self.before.clone().unwrap_or_else(|| self.still());
        let share = self.awake * self.awake * (3.0 - 2.0 * self.awake);
        for (now, to) in self.now.iter_mut().zip(points.into_iter().flatten()) {
            for (at, to) in now.iter_mut().zip(to) {
                *at += (*to - *at) * share;
            }
        }
    }

    fn bones(&self) -> Vec<Bone> {
        let mut bones = self.actor.bones.clone();
        let ends = bones.iter_mut().flat_map(|bone| &mut bone.ends);
        for (end, at) in ends.zip(&self.now[1]) {
            end.at = *at;
        }
        bones
    }

    /// The joints that a person can move.
    fn joints(&self) -> impl Iterator<Item = (Joint, Point)> + '_ {
        let (joints, now) = (&self.actor.joints, &self.now[1]);
        let now = now.iter().skip(now.len() - joints.len());
        joints.iter().map(|end| end.joint).zip(now.copied())
    }

    /// The picture over the mesh.
    fn mesh(
        &self,
        texture: TextureId,
        [left, top, width, height]: [f32; 4],
        on_screen: &dyn Fn(Point) -> Pos2,
    ) -> Mesh {
        let mut mesh = Mesh::with_texture(texture);
        let vertices = self.now[0].iter().zip(&self.mesh.points);
        mesh.vertices = Vec::from_iter(vertices.map(|(at, rest)| Vertex {
            pos: on_screen(*at),
            uv: pos2((rest.x - left) / width, (rest.y - top) / height),
            color: Color32::WHITE,
        }));
        mesh.indices = self.mesh.triangles.as_flattened().to_vec();
        mesh
    }
}

/// A GIF, or another file with the animation, that is made or ready.
struct Gif {
    number: u64,
    kind: FileKind,
    of: Subject,
    share: f32,
    done: Option<Result<Arc<Vec<u8>>, String>>,
}

/// What a GIF shows.
#[derive(PartialEq)]
pub(super) struct Subject {
    /// The format that a person has chosen. Without one, the picture suits the screen, and a GIF stays when a phone is turned.
    format: Option<Format>,
    what: What,
}

#[derive(PartialEq)]
enum What {
    Collage(Box<Collage>),
    Scene(Box<Film>),
}

struct Collage {
    plan: Plan,
    fixes: BTreeMap<u32, Fix>,
    how: How,
}

impl PartialEq for Collage {
    fn eq(&self, other: &Self) -> bool {
        // Their order depends on the size of the picture.
        let whole = |all: &Self| {
            let mut plan = all.plan.clone();
            let names = std::mem::take(&mut plan.names).into_iter();
            let names = names.map(Some).chain(std::iter::repeat(None));
            let birds = std::mem::take(&mut plan.birds).into_iter().zip(names);
            plan.size = [0, 0];
            (plan, BTreeMap::from_iter(birds))
        };
        self.how == other.how && self.fixes == other.fixes && whole(self) == whole(other)
    }
}

impl Animation {
    /// Somebody who has started an animation on a device that is set to reduce motion wants the next ones to play, too.
    pub fn begin(&mut self, plays: bool) {
        self.is_paused = (plays && crate::is_calm()).then_some(false);
    }

    pub fn is_paused(&self) -> bool {
        self.is_paused.unwrap_or_else(crate::is_calm)
    }

    /// The bird under the pointer, once that has stayed on it for a moment. `bird` is the one that is there now.
    pub fn rests_on(&mut self, ui: &Ui, response: &Response, bird: Option<u32>) -> Option<u32> {
        let time = ui.input(|input| input.time);
        // A finger selects the bird.
        let is_pointer = response.contains_pointer() && !ui.input(|input| input.any_touches());
        let hovered = bird.filter(|_| is_pointer);
        if self.pointed.0 != hovered {
            self.pointed = (hovered, time);
        }
        // On the way of the pointer across the picture, nothing appears.
        let left = self.pointed.1 + STAY - time;
        if hovered.is_some() && left > 0.0 {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f64(left));
        }
        hovered.filter(|_| left <= 0.0)
    }

    /// Takes an answer of the studio.
    pub fn take(&mut self, answer: Answer, bytes: Option<Vec<u8>>) {
        let bytes = bytes.unwrap_or_default();
        match answer {
            Answer::Skin(actor) => {
                let mesh = read(&bytes).and_then(|mut layers| layers.pop());
                if let Some(mesh) = mesh {
                    let bird = actor.bird;
                    #[cfg(test)]
                    self.meshless.remove(&bird);
                    let new = Moving::new(*actor, mesh);
                    self.coming.remove(&bird);
                    let moves = self.actors.get(&bird).is_some_and(Moving::has_begun);
                    let birds = match moves {
                        true => &mut self.coming,
                        false => &mut self.actors,
                    };
                    birds.insert(bird, new);
                }
            }
            Answer::Reasons(version, reasons) => {
                let mut all = self.actors.values_mut().chain(self.coming.values_mut());
                if let Some(own) = all.find(|own| own.actor.version == version) {
                    own.reasons = reasons;
                }
            }
            Answer::Frame { round, frame } => {
                if let Some(layers) = read(&bytes).filter(|_| round == self.round) {
                    self.frames.put(frame, layers);
                    #[cfg(test)]
                    {
                        self.due -= 1;
                    }
                }
            }
        }
    }

    /// Takes an answer about the file that is made.
    pub fn take_film(&mut self, answer: film::Answer, bytes: Option<Vec<u8>>) {
        let (film::Answer::Share { number, .. } | film::Answer::Done { number, .. }) = answer;
        let Some(gif) = self.gif.as_mut().filter(|gif| gif.number == number) else {
            return;
        };
        match answer {
            film::Answer::Share { share, .. } => gif.share = share,
            film::Answer::Done { result, .. } => {
                gif.done = Some(result.map(|()| bytes.unwrap_or_default().into()));
            }
        }
    }

    /// The studio has to be opened again, and does not know anything any more. Returns whether it was making a GIF. A phone
    /// may not have enough memory for that.
    pub fn forget(&mut self) -> bool {
        let mut gif = self.gif.take();
        let unfinished = gif.as_mut().filter(|gif| gif.done.is_none());
        let has_failed = unfinished.map(|gif| gif.done = Some(Err(super::STOPPED.into())));
        // A new one begins again with the versions.
        *self = Self {
            is_paused: self.is_paused,
            number: self.number,
            round: self.round,
            hints: self.hints,
            gif,
            ..Self::default()
        };
        has_failed.is_some()
    }

    /// Goes on with the frames, and moves the birds whose mesh has the newest corrections. Returns whether anything moves.
    fn tick(&mut self, ui: &Ui, fixes: &BTreeMap<u32, Fix>, is_still: bool) -> bool {
        let now = ui.input(|input| input.time);
        let seconds = (now - self.last).clamp(0.0, 0.1) as f32;
        self.last = now;
        let is_paused = self.is_paused();
        let is_moving = !is_paused && !is_still;
        if is_moving {
            self.frames.go_on(seconds);
        }
        let layers = self.frames.layers();
        let round = self.frames.round();
        let is_new = std::mem::replace(&mut self.shown, round) != round;
        let is_there = |_: &u32, new: &mut Moving| new.find(&layers).is_some();
        #[cfg(test)]
        let before = self.places_of_joints();
        // Nothing can lead from the old mesh of a bird to the new one, but it goes on at the same moment.
        let mut replaced = BTreeSet::new();
        for (bird, mut new) in self.coming.extract_if(is_there) {
            if let Some(old) = self.actors.get(&bird) {
                new.awake = if old.before.is_some() { 1.0 } else { old.awake };
                replaced.insert(bird);
            }
            self.actors.insert(bird, new);
        }
        let mut goes_on = is_moving;
        for (bird, own) in &mut self.actors {
            let fix = fixes.get(bird).cloned().unwrap_or_default();
            let is_fixed = own.actor.fix == fix;
            let points = own.find(&layers).filter(|_| is_fixed);
            if points.is_none() && is_fixed && own.has_begun() {
                // These frames have a newer mesh, or there is an even newer one. Until its frames come, the bird stays as it is.
                continue;
            }
            if points.is_none() {
                own.awake = 0.0;
            } else if !is_paused {
                own.awake = (own.awake + seconds / BEGIN).min(1.0);
                goes_on |= own.awake < 1.0;
            }
            match is_new && !replaced.contains(bird) {
                true => own.change(points),
                false => own.follow(points),
            }
        }
        #[cfg(test)]
        for (bird, now) in self.places_of_joints() {
            let was = before
                .get(&bird)
                .filter(|was| is_new && was.len() == now.len());
            let ways = was.into_iter().flatten().zip(now);
            let ways = ways.map(|(was, now)| (now - *was).length());
            let jump = &mut self.jump[usize::from(replaced.contains(&bird))];
            *jump = ways.fold(*jump, f32::max);
        }
        goes_on
    }

    #[cfg(test)]
    fn places_of_joints(&self) -> HashMap<u32, Vec<Point>> {
        let actors = self.actors.iter();
        actors
            .map(|(bird, own)| (*bird, own.now[1].clone()))
            .collect()
    }

    /// Orders the next frames with these birds. They are made again if the birds or their motions are others now.
    fn order_frames(
        &mut self,
        live: &Desk,
        size: [u32; 2],
        birds: &[(u32, Place)],
        how: How,
        fixes: &BTreeMap<u32, Fix>,
    ) {
        let version = |(bird, place): &(u32, Place)| {
            let own = self.coming.get(bird).or(self.actors.get(bird))?;
            let fix = fixes.get(bird).cloned().unwrap_or_default();
            (own.actor.fix == fix).then_some((own.actor.version, *place))
        };
        // Until all birds have their mesh, those that come are in the frames that are ordered later.
        let all = birds.iter().map(version).collect::<Option<Vec<_>>>();
        let wanted = (how, all.unwrap_or_else(|| self.wanted.1.clone()));
        if wanted != self.wanted {
            self.wanted = wanted;
            self.round += 1;
            self.frames.renew();
            #[cfg(test)]
            {
                self.due = 0;
            }
        }
        let round = self.round;
        self.frames.order(|from, count| {
            live.order(Any::Animation(Order::Frames(Wanted {
                round,
                size,
                birds: birds.to_vec(),
                how,
                from,
                count,
            })));
            #[cfg(test)]
            {
                self.due += count;
            }
        });
    }
}

/// What a joint is called.
fn title(joint: Joint) -> &'static str {
    match joint {
        Joint::Body => "Middle of the body",
        Joint::Head => "Head",
        Joint::Bill => "Tip of the bill",
        Joint::Neck => "Neck",
        Joint::TailBase => "Base of the tail",
        Joint::TailTip => "Tip of the tail",
        Joint::Hip(_) => "Hip",
        Joint::Ankle(_) => "Ankle",
        Joint::Foot(_) => "Foot",
        Joint::Shoulder(_) => "Shoulder",
        Joint::Wrist(_) => "Wrist of the wing",
        Joint::WingTip(_) => "Tip of the wing",
    }
}

/// The page. It is a view of its own on the same collage.
pub struct Animated<'a>(pub &'a mut Collages);

impl View for Animated<'_> {
    fn title(&self, cx: &Cx) -> Title {
        let own = |text: &str, note: String| Title {
            text: text.into(),
            note,
            aside: super::Aside::Nothing,
        };
        if is_choosing(cx) {
            return View::title(&*self.0, cx);
        }
        if self.0.list().is_empty() {
            return own("Animation", String::new());
        }
        match cx.nav.steps().last() {
            Some(Step::Background) => return own("Background", String::new()),
            Some(Step::Places) => return own("Places for birds", String::new()),
            Some(Step::Library(_)) => return View::title(&*self.0, cx),
            _ => {}
        }
        if self.0.animated().has_ground() {
            return self.0.title_of_scene(cx);
        }
        if let Some((joint, _)) = self.0.animation.drag {
            return own(title(joint), String::new());
        }
        if let Some(bird) = self.0.held_bird() {
            return own("Joints", cx.collection.title_of(self.0.cast.item(bird)));
        }
        View::title(&*self.0, cx)
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        self.0.body(ui, cx);
    }

    fn verbs(&self, cx: &Cx) -> Vec<Verb> {
        let collages = &*self.0;
        if is_choosing(cx) || shelf(cx).is_some() {
            return View::verbs(collages, cx);
        }
        let kind = collages.animated();
        if collages.list().is_empty() || !kind.can_move() {
            return collages.undo_verbs(cx);
        }
        match cx.nav.steps().last() {
            Some(Step::Background) => return Vec::new(),
            Some(Step::Places) => {
                let mut verbs = collages.undo_verbs(cx);
                let done = Verb::new("Done", Action::Up).look(Look::Main);
                verbs.extend([Verb::Space, done]);
                return verbs;
            }
            _ => {}
        }
        let make = |text: &str, make| Verb::new(text, Action::Make(collage::Make::Animate(make)));
        let is_paused = collages.animation.is_paused();
        let (name, icon) = match is_paused {
            true => ("Play", Icon::Play),
            false => ("Pause", Icon::Pause),
        };
        let play = make(name, Make::Play).key(Key::Space, "Space");
        let mut verbs = vec![play.symbol(icon, false)];
        verbs.retain(|_| collages.pace() != Pace::Still);
        let bones = || {
            let is_on = cx.settings.shows_bones;
            let verb = Verb::new("Show why", toggle_bones(cx)).key(Key::B, "B");
            verb.symbol(Icon::Why, is_on)
        };
        if collages.holds_bird() {
            verbs.extend(collages.undo_verbs(cx));
            if kind.has_ground() && collages.present() > 1 {
                let out = Verb::new("Take out", Action::Make(collage::Make::TakeOut));
                verbs.insert(0, out.key(Key::Delete, "Del"));
            }
            let done = Verb::new("Done", Action::Make(collage::Make::Done));
            verbs.extend([Verb::Space, bones(), done.look(Look::Main)]);
            return verbs;
        }
        let Some(gif) = &collages.animation.gif else {
            verbs.extend(collages.undo_verbs(cx));
            if kind.has_ground() {
                verbs.push(make("Shuffle", Make::Shuffle).key(Key::S, "S"));
                // A phone has this button beside the birds, where there is more room.
                if cx.frame.is_desk() {
                    verbs.push(make("Auto position", Make::Arrange));
                }
            }
            let save = Verb::new("Save", Action::Show(Over::Animation)).look(Look::Main);
            let is_ready = collages.subject().is_some() && !cx.status.wait.is_on();
            let save = save.enabled(is_ready);
            verbs.extend([Verb::Space, bones(), save]);
            return verbs;
        };
        match &gif.done {
            None => {
                let text = format!("Making the {}: {:.0}%", gif.kind.noun(), 100.0 * gif.share);
                verbs.extend([Verb::Say(text), Verb::Space, make("Stop", Make::NoFile)]);
            }
            Some(Err(_)) => verbs.extend([
                Verb::Say(format!("The {} could not be made", gif.kind.noun())),
                Verb::Space,
                make("Close", Make::NoFile),
            ]),
            Some(Ok(bytes)) => {
                let name = format!(
                    "{}.{}",
                    collages.file_name(collages.animated()),
                    gif.kind.extension()
                );
                let mime = gif.kind.mime();
                let size = format!("{:.1} MB", bytes.len() as f64 / 1e6);
                verbs.extend([Verb::Say(size), Verb::Space]);
                verbs.push(make("Close", Make::NoFile).look(Look::Bare));
                let can_share = can_share(&name, mime);
                let give = |text: &str, is_shared: bool| {
                    let act = Action::Give(name.clone(), mime, bytes.clone(), is_shared);
                    Verb::new(text, act)
                };
                if can_share {
                    verbs.extend([
                        give("Download", false),
                        give("Share…", true).look(Look::Main),
                    ]);
                } else {
                    let is_web = cfg!(target_arch = "wasm32");
                    let text = if is_web { "Download" } else { "Save…" };
                    verbs.push(give(text, false).look(Look::Main));
                }
            }
        }
        verbs
    }

    fn drawer(&mut self, cx: &Cx) -> Option<&mut dyn Drawer> {
        let is_first = cx.nav.steps().is_empty();
        let has_drawer = is_first && !self.0.list().is_empty();
        has_drawer.then_some(self as &mut dyn Drawer)
    }

    fn all(&self, cx: &Cx) -> Vec<Item> {
        self.0.all(cx)
    }

    fn progress(&self) -> Option<f32> {
        let gif = self.0.animation.gif.as_ref();
        gif.filter(|gif| gif.done.is_none()).map(|gif| gif.share)
    }
}

/// What can be chosen: about the animation, or about the bird that is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Panel {
    Design,
    Plants,
    Motion,
    Birds,
    Photos,
    Joints,
    Why,
}

impl Panel {
    fn title(self) -> &'static str {
        match self {
            Self::Design => "Design",
            Self::Plants => "Plants",
            Self::Motion => "Motion",
            Self::Birds => "Birds",
            Self::Photos => "Other photos of",
            Self::Joints => "Joints",
            Self::Why => "Why",
        }
    }
}

impl Animated<'_> {
    fn panels(&self, cx: &Cx) -> Vec<Panel> {
        let (kind, shows_why) = (self.0.animated(), cx.settings.shows_bones);
        let has_others = self.0.has_other_photos(cx);
        match (self.0.holds_bird(), kind.has_ground()) {
            _ if !kind.can_move() => vec![Panel::Design],
            (false, true) => vec![Panel::Design, Panel::Plants, Panel::Motion, Panel::Birds],
            (false, false) if self.0.pace() == Pace::Still => vec![Panel::Design, Panel::Birds],
            (false, false) => vec![Panel::Design, Panel::Motion, Panel::Birds],
            // There is always something to read about a bird. About one that is left out, that is the first question, and also for
            // somebody who has asked for the reasons.
            (true, true) => {
                let mut panels = Vec::from_iter(has_others.then_some(Panel::Photos));
                let bird = self.0.held_bird();
                let without_place = self.0.scenes.without_place();
                match shows_why || without_place.iter().any(|(out, _)| Some(*out) == bird) {
                    true => panels.insert(0, Panel::Why),
                    false => panels.push(Panel::Why),
                }
                panels
            }
            (true, false) if shows_why => vec![Panel::Why, Panel::Joints],
            (true, false) => vec![Panel::Joints],
        }
    }
}

impl Drawer for Animated<'_> {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        let tab = |panel: Panel| match panel {
            Panel::Photos => self.0.other_photos_tab(cx),
            _ => Some(Tab {
                name: panel.title(),
                value: String::new(),
                tone: Tone::Any,
            }),
        };
        self.panels(cx).into_iter().filter_map(tab).collect()
    }

    /// "Scene" and "Collage" need no heading, and without it, all panels fit into a low window.
    fn heading(&self, tab: usize, cx: &Cx) -> Option<String> {
        (self.panels(cx).get(tab) == Some(&Panel::Design)).then(String::new)
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        let Some(&panel) = self.panels(cx).get(tab) else {
            return;
        };
        ui.spacing_mut().item_spacing.y = 0.0;
        ui.add_space(3.0);
        let bird = self.0.held_bird();
        match (panel, bird) {
            (Panel::Design, _) => self.0.show_design(ui, cx),
            (Panel::Plants, _) => self.0.show_plants(ui, cx),
            (Panel::Motion, _) => self.0.show_motion(ui, cx),
            (Panel::Birds, _) => self.0.show_birds(ui, cx),
            (Panel::Photos, _) => self.0.other_photos(ui, cx),
            (Panel::Joints, Some(bird)) => self.0.show_fix(ui, cx, bird),
            (Panel::Why, Some(bird)) => self.0.show_why(ui, cx, bird),
            (Panel::Joints | Panel::Why, None) => {}
        }
    }

    fn size(&self) -> DrawerSize {
        DrawerSize::Low
    }
}

/// Where a button covers as little as possible of the birds. If there are several such places, it is the first of these: the
/// middle, the middle of the lower edge, and the corners.
fn free_place(canvas: Rect, birds: &[Rect]) -> Pos2 {
    let inner = canvas.shrink(PLAY + 12.0);
    let places = [
        inner.center(),
        inner.center_bottom(),
        inner.left_bottom(),
        inner.right_bottom(),
        inner.left_top(),
        inner.right_top(),
    ];
    let covered = |center: &Pos2| {
        let button = Rect::from_center_size(*center, Vec2::splat(2.0 * PLAY));
        let areas = birds.iter().map(|bird| button.intersect(*bird));
        let areas = areas.filter(|area| area.is_positive());
        areas.map(|area| area.area() as u32).sum::<u32>()
    };
    places
        .into_iter()
        .min_by_key(covered)
        .unwrap_or(canvas.center())
}

impl Collages {
    pub fn is_paused(&self) -> bool {
        self.animation.is_paused()
    }

    pub(super) fn make_animation(&mut self, make: Make) {
        let animation = &mut self.animation;
        match make {
            Make::Play => animation.is_paused = Some(!animation.is_paused()),
            Make::Shuffle => self.commit(|choice| choice.recipe.motion.seed += 1),
            Make::Arrange => self.commit(|choice| choice.arranged += 1),
            Make::File(kind) => {
                if let Some((of, live)) = self.subject().zip(self.live.as_ref()) {
                    let number = self.animation.number + 1;
                    let what = match &of.what {
                        What::Collage(of) => film::Of::Collage {
                            plan: of.plan.clone().into(),
                            fixes: of.fixes.clone(),
                            how: of.how,
                        },
                        What::Scene(of) => film::Of::Scene {
                            number: of.number,
                            is_explained: of.is_explained,
                        },
                    };
                    live.order(Any::Film(Some(film::Order {
                        number,
                        kind,
                        of: what,
                    })));
                    self.animation.number = number;
                    self.animation.gif = Some(Gif {
                        number,
                        kind,
                        of,
                        share: 0.0,
                        done: None,
                    });
                }
            }
            Make::NoFile => {
                if let Some(live) = &self.live {
                    live.order(Any::Film(None));
                }
                self.animation.gif = None;
            }
        }
    }

    /// What a GIF would show. `None` while that is not finished.
    fn subject(&self) -> Option<Subject> {
        // With their joints, the birds move in other ways.
        if self.cut().is_some() || !self.has_joints(true) {
            return None;
        }
        let what = match self.animated().has_ground() {
            true => self.scenes.finished().map(|film| What::Scene(film.into())),
            false => self.collage().map(|all| What::Collage(all.into())),
        };
        what.map(|what| Subject {
            format: self.choice.recipe.format,
            what,
        })
    }

    /// The collage that is on the screen.
    fn collage(&self) -> Option<Collage> {
        let (number, _, asked) = self.ordered.as_ref()?;
        let is_there = *number == self.stage.shown && asked.plan.print.is_none();
        let is_finished = !self.is_waiting();
        (is_there && is_finished && self.has_birds()).then(|| Collage {
            plan: asked.plan.clone(),
            fixes: self.choice.fixes.clone(),
            how: self.motion().how(),
        })
    }

    /// What a file with the animation is called, without its ending. `None` while there is nothing to save.
    pub fn film_to_save(&self) -> Option<String> {
        self.subject().map(|_| self.file_name(self.animated()))
    }

    /// The design on this page.
    pub(super) fn animated(&self) -> Kind {
        match self.choice.recipe.shows_scene {
            true => Kind::Scene,
            false => self.kind(),
        }
    }

    pub(super) fn pace(&self) -> Pace {
        self.choice.recipe.pace(self.animated())
    }

    /// The bird that is selected, if it is on the canvas.
    pub(super) fn held_bird(&self) -> Option<u32> {
        self.held_seat()?.shown
    }

    fn undo_verbs(&self, cx: &Cx) -> Vec<Verb> {
        let make = |text: &str, make| Verb::new(text, Action::Make(make)).look(Look::Bare);
        let undo = make("Undo", collage::Make::Undo).symbol(Icon::Undo, false);
        let undo = undo.enabled(!self.past.is_empty());
        let redo = make("Redo", collage::Make::Redo);
        let redo = (cx.frame.is_desk() && !self.future.is_empty()).then_some(redo);
        [undo].into_iter().chain(redo).collect()
    }

    /// Where the picture is on this page.
    pub(super) fn canvas_in(&self, cx: &Cx, area: Rect) -> Rect {
        let margin = if cx.frame.is_desk() {
            cx.frame.margin()
        } else {
            8.0
        };
        let area = area.shrink2(vec2(margin, 6.0));
        self.fitted(cx, area, Align2::CENTER_CENTER)
    }

    /// A GIF of something else is not wanted any more.
    pub(super) fn drop_old_gif(&mut self) {
        let gif = self.animation.gif.as_ref();
        // That it failed can still be read.
        let Some(gif) = gif.filter(|gif| !matches!(gif.done, Some(Err(_)))) else {
            return;
        };
        if self.subject().is_some_and(|subject| subject != gif.of) {
            self.make_animation(Make::NoFile);
        }
    }

    /// The page Collages may have been left while a finger was down.
    pub(super) fn let_go_of_collage(&mut self) {
        (self.touch, self.is_pressed, self.turning) = (None, false, None);
    }

    /// Shows the collage with birds that move.
    pub(super) fn animate(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        self.let_go_of_collage();
        let id = ui.scope_id().with("canvas");
        let response = ui.interact(canvas, id, Sense::click_and_drag());
        let birds = count(self.stage.count().unwrap_or(1), "bird");
        let name = format!("Animation: {birds}");
        response.widget_info(|| WidgetInfo::labeled(Role::Image, true, &name));
        if self.stage.is_whole() && !self.has_birds() {
            self.stage.leave_birds();
        }
        if self.has_birds() {
            self.touch_joints(ui, &response, canvas);
        } else if response.clicked() {
            self.answer(ui, response.interact_pointer_pos());
        }
        let (look, aiming) = self.aim();
        let held = self.held_bird();
        let is_still = self.motion().is_still();
        let is_moving = self.animation.tick(ui, &self.choice.fixes, is_still);
        let seats = self.seats().into_iter();
        let birds = seats.filter_map(|seat| Some((seat.id, seat.shown?)));
        let decorations = &self.choice.decorations;
        let others = decorations.iter().map(|one| (one.number, one.number));
        let hand = |(seat, shown)| Some((shown, *self.choice.hands.get(&seat)?));
        let hands = birds.chain(others).filter_map(hand).collect();
        let painted = RefCell::new(Vec::new());
        let shows_bones = cx.settings.shows_bones;
        let bones = RefCell::new(Vec::new());
        let animation = &self.animation;
        let bend =
            |bird, texture, area: [f32; 4], on_screen: &dyn Fn(Point) -> Pos2| -> Option<Mesh> {
                if decorations.iter().any(|one| one.number == bird) {
                    return None;
                }
                painted.borrow_mut().push((bird, texture, area));
                let own = animation.actors.get(&bird)?;
                // The joints of the bird that is corrected are drawn below.
                if shows_bones && held != Some(bird) {
                    let mut all = own.bones();
                    for end in all.iter_mut().flat_map(|bone| &mut bone.ends) {
                        let at = on_screen(end.at);
                        end.at = Point::new(at.x, at.y);
                    }
                    bones.borrow_mut().push(all);
                }
                Some(own.mesh(texture, area, on_screen))
            };
        let wish = Wish {
            look,
            aiming,
            is_moving: false,
            hands: &hands,
            grown: 1.0,
            held: None,
            handle: None,
            turning: None,
            hidden: None,
            pin: None,
            is_transparent: self.choice.recipe.paper == Paper::Transparent,
            bend: Some(&bend),
        };
        self.stage.paint(ui, canvas, &self.cast.birds, &wish);
        let painted = painted.into_inner();
        self.draw_bones(ui, canvas, &bones.into_inner());
        self.order_birds(painted);
        if is_moving && self.has_birds() {
            let soon = Duration::from_millis(FRAME);
            ui.ctx().request_repaint_after(soon);
        }
        self.drop_old_gif();
        if let Some(bird) = held {
            self.show_joints(ui, canvas, bird);
        }
        if self.stage.is_empty() || self.stage.problem.is_some() || self.gives_up() {
            self.say(ui, cx, canvas, None, &aiming);
        } else if !self.has_birds() {
            let text = "The birds of this design do not move";
            if pill(ui, canvas, text, Some("Other designs")) {
                cx.act(Action::Go(nav::Place::Collages));
            }
        } else if !self.offer_birds(ui, cx, canvas) {
            self.hint(ui, cx, canvas);
        }
        if shows_bones && self.has_birds() {
            self.explain(ui, cx, canvas, &response);
        }
        if self.pace() != Pace::Still && !self.stage.is_empty() {
            let birds = self.ready().into_iter();
            let birds = birds.filter_map(|(_, bird)| self.stage.area_of(&self.cast.birds, bird));
            self.offer_to_play(ui, cx, canvas, &Vec::from_iter(birds));
        }
    }

    /// While the animation is paused, there is a button on it, as on a video. If a bird is selected, it would be in the way of
    /// its joints, and there is still the one in the bar. It comes after the last bird, so that it stays where it is.
    pub(super) fn offer_to_play(&self, ui: &Ui, cx: &mut Cx, canvas: Rect, birds: &[Rect]) {
        if !self.animation.is_paused() || self.holds_bird() || cx.status.wait.is_on() {
            return;
        }
        let (center, text) = (free_place(canvas, birds), "Play the animation");
        let button = Rect::from_center_size(center, Vec2::splat(2.0 * PLAY));
        // The bar has the same button for the keyboard.
        let response = ui.interact(button, ui.scope_id().with("play"), Sense::CLICK);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, text));
        let painter = ui.painter().with_clip_rect(canvas);
        let plate = match response.hovered() {
            true => why::PLATE.to_opaque(),
            false => why::PLATE,
        };
        painter.circle_filled(center, PLAY, plate);
        let corners = [(-0.28, -0.45), (0.5, 0.0), (-0.28, 0.45)];
        let corners = corners.map(|(x, y)| center + PLAY * vec2(x, y));
        painter.add(Shape::convex_polygon(
            corners.to_vec(),
            Color32::WHITE,
            Stroke::NONE,
        ));
        if response.on_hover_cursor(CursorIcon::PointingHand).clicked() {
            cx.act(Action::Make(collage::Make::Animate(Make::Play)));
        }
    }

    fn draw_bones(&self, ui: &Ui, canvas: Rect, birds: &[Vec<Bone>]) {
        let painter = ui.painter().with_clip_rect(canvas);
        for bones in birds {
            let ends = bones.iter().flat_map(|bone| bone.ends);
            let ends = Vec::from_iter(ends.map(|end| pos2(end.at.x, end.at.y)));
            let size = Rect::from_points(&ends).size().length();
            bones::draw_rig(&painter, bones, size, |at| pos2(at.x, at.y));
        }
    }

    /// Why a bird moves as it does.
    fn reasons(&self, bird: u32) -> Option<&[Reason]> {
        let own = self.animation.actors.get(&bird)?;
        (!own.reasons.is_empty()).then_some(&own.reasons)
    }

    /// Draws a tag beside each bird, and the reasons for the motions of the one under the pointer. Those of the bird that is
    /// selected are in the drawer.
    fn explain(&mut self, ui: &Ui, cx: &Cx, canvas: Rect, response: &Response) {
        let now = self.stage.places().iter();
        let now = now.filter_map(|place| Some((*place, texts(self.reasons(place.bird as u32)?))));
        let now = Vec::from_iter(now);
        let tags = &self.animation.tags;
        if (&tags.birds, tags.canvas) != (&now, canvas) {
            self.animation.tags = Tags {
                all: None,
                birds: now,
                canvas,
            };
            ui.ctx().request_repaint();
        } else if tags.all.is_none() {
            self.animation.tags.all = Some(self.find_tags(ui, canvas, &now));
        }
        let at = ui.input(|input| input.pointer.hover_pos());
        let hovered = at.and_then(|at| self.stage.bird_at(&self.cast.birds, at));
        let hovered = self.animation.rests_on(ui, response, hovered);
        let asked = hovered.filter(|bird| Some(*bird) != self.held_bird());
        let painter = ui.painter().with_clip_rect(canvas.expand(1.0));
        for tag in self.animation.tags.all.iter().flatten() {
            why::tag(&painter, on_screen(canvas, tag), &tag.lines.concat(), 1.0);
        }
        let Some((bird, reasons)) = asked.and_then(|bird| Some((bird, self.reasons(bird)?))) else {
            return;
        };
        if let Some(area) = self.stage.area_of(&self.cast.birds, bird) {
            let title = cx.collection.title_of(self.cast.item(bird));
            let room = ui.ctx().content_rect().shrink(8.0);
            why::beside(ui, area, room, &title, reasons);
        }
    }

    /// Either all birds have a tag or none has.
    fn find_tags(&self, ui: &Ui, canvas: Rect, birds: &[(Place, Vec<String>)]) -> Vec<Tag> {
        type Area = beaker::collage::Rect;
        let all = &self.cast.birds;
        let on_canvas = |at: Pos2| Point::new(at.x - canvas.left(), at.y - canvas.top());
        let still = Vec::from_iter(birds.iter().map(|(place, texts)| {
            let corners = place.bounds(&all[place.bird]).corners();
            let corners = corners.map(|at| on_canvas(self.stage.to_screen(canvas, at)));
            Still {
                texts: texts.clone(),
                area: Area::around(corners),
            }
        }));
        let size = |text: &str| {
            let size = why::size(ui.painter(), text);
            Point::new(size.x, size.y)
        };
        let distance = |bird: usize, at: Point| {
            let (at, place) = (canvas.min + vec2(at.x, at.y), &birds[bird].0);
            let own = self.animation.actors.get(&(place.bird as u32));
            let beats = own.is_some_and(|own| own.actor.flaps);
            let room = if beats { BEAT } else { 0.0 };
            self.stage.distance(all, place, room, canvas, at)
        };
        // The joints of some birds are still to come.
        let places = self.stage.places().iter();
        let all_birds = places.filter(|place| !self.is_decoration(place.bird as u32));
        if still.len() < all_birds.count() {
            return Vec::new();
        }
        let whole = Point::new(canvas.width(), canvas.height());
        beside_all(whole, &still, size, distance)
    }

    /// Orders the meshes of birds that have none for their picture and their corrections, and the next frames.
    fn order_birds(&mut self, painted: Vec<(u32, TextureId, [f32; 4])>) {
        let Some(live) = &self.live else {
            return;
        };
        // While they fly to their places, they already move as they will there. In the picture, one that is selected can be in
        // front of the others, but not in the GIF.
        let places = self.stage.homes().iter();
        let places = places.map(|place| (place.bird as u32, *place));
        let is_painted = |(bird, _): &(u32, Place)| painted.iter().any(|(own, ..)| own == bird);
        let birds = Vec::from_iter(places.filter(is_painted));
        for (bird, texture, area) in painted {
            let fix = self.choice.fixes.get(&bird).cloned().unwrap_or_default();
            let new = (texture, self.cast.joints, fix.clone());
            if self.animation.asked.get(&bird) != Some(&new) {
                live.order(Any::Animation(Order::Skin { bird, area, fix }));
                self.animation.asked.insert(bird, new);
                #[cfg(test)]
                self.animation.meshless.insert(bird);
            }
        }
        if let Some(arranged) = self.stage.arranged.as_ref().filter(|_| !birds.is_empty()) {
            let (how, fixes) = (self.motion().how(), &self.choice.fixes);
            (self.animation).order_frames(live, arranged.size, &birds, how, fixes);
        }
    }

    /// The joints of a bird, and where they are: as it moves, or as a person drags them.
    fn joints(&self, bird: u32) -> Vec<(Joint, Point)> {
        let Some(own) = self.animation.actors.get(&bird) else {
            return Vec::new();
        };
        // The studio needs a moment to follow a finger.
        let fix = self.choice.fixes.get(&bird);
        let fix = fix.filter(|fix| **fix != own.actor.fix);
        let dragged = |joint| fix.and_then(|fix| fix.get(joint));
        let joints = own.joints();
        let joints = joints.map(|(joint, at)| (joint, dragged(joint).unwrap_or(at)));
        joints.collect()
    }

    /// Selects birds, and moves joints.
    fn touch_joints(&mut self, ui: &Ui, response: &Response, canvas: Rect) {
        let (origin, at, is_down) = ui.input(|input| {
            let pointer = &input.pointer;
            (
                pointer.press_origin(),
                pointer.interact_pos(),
                pointer.any_down(),
            )
        });
        let bird = self.held_bird();
        let place = bird.and_then(|bird| self.stage.place(bird));
        if let Some((joint, off)) = self.animation.drag {
            let Some((bird, place)) = bird.zip(place).filter(|_| is_down) else {
                self.animation.drag = None;
                return self.commit(|_| {});
            };
            // Who only touches it does not want to move it.
            let has_moved = |at: &Pos2| origin.is_some_and(|origin| at.distance(origin) > 3.0);
            if let Some(at) = at.filter(|at| self.before.is_some() || has_moved(at)) {
                let own = place
                    .frame()
                    .to_bird(self.stage.to_canvas(canvas, at + off));
                self.begin();
                self.put_joint(bird, joint, own);
            }
            return;
        }
        if let Some((bird, place)) = bird.zip(place) {
            let joints = self.joints(bird);
            let on_screen = |at: Point| self.stage.to_screen(canvas, place.frame().to_canvas(at));
            let joints = joints.into_iter().map(|(joint, at)| (joint, on_screen(at)));
            let joints = Vec::from_iter(joints);
            let is_pressed = response.is_pointer_button_down_on();
            if let Some(origin) = origin.filter(|_| is_pressed) {
                let away = |(_, at): &(Joint, Pos2)| at.distance(origin);
                let nearest = joints.iter().min_by(|a, b| away(a).total_cmp(&away(b)));
                if let Some((joint, at)) = nearest.filter(|joint| away(joint) < REACH) {
                    self.animation.drag = Some((*joint, *at - origin));
                    return;
                }
            }
            self.press_joints(ui, bird, &joints);
        }
        if response.clicked() {
            let seat = self.seat_at(at).filter(|seat| !self.is_decoration(*seat));
            self.held = if seat == self.held { None } else { seat };
            self.answer(ui, at);
        }
    }

    /// Joints can also be reached with the keyboard, and moved with its arrows.
    fn press_joints(&mut self, ui: &Ui, bird: u32, joints: &[(Joint, Pos2)]) {
        for (joint, at) in joints {
            let id = ui.scope_id().with((bird, joint));
            let place = Rect::from_center_size(*at, vec2(26.0, 26.0));
            let response = ui.interact(place, id, Sense::focusable_noninteractive());
            response.widget_info(|| WidgetInfo::labeled(Role::Slider, true, title(*joint)));
            widgets::focus_ring(ui, &response, place);
            let right = widgets::steps(ui, &response, [Key::ArrowLeft], [Key::ArrowRight]);
            let down = widgets::steps(ui, &response, [Key::ArrowUp], [Key::ArrowDown]);
            if (right, down) != (0.0, 0.0) {
                let own = self.animation.actors.get(&bird);
                let joints = own.into_iter().flat_map(|own| &own.actor.joints);
                let known = joints.copied().find(|own| own.joint == *joint);
                if let Some(known) = known {
                    let to = known.at + Point::new(right, down) * STEP;
                    self.begin();
                    self.put_joint(bird, *joint, to);
                    self.commit(|_| {});
                }
            }
        }
    }

    /// Joints stay in the box around the bird.
    fn put_joint(&mut self, bird: u32, joint: Joint, at: Point) {
        let bounds = self.cast.birds.get(bird as usize).map(upright);
        let at = bounds.map_or(at, |bounds| {
            Point::new(
                at.x.clamp(bounds.left, bounds.right),
                at.y.clamp(bounds.top, bounds.bottom),
            )
        });
        self.choice.fixes.entry(bird).or_default().set(joint, at);
    }

    /// Draws the joints of the selected bird.
    fn show_joints(&self, ui: &Ui, canvas: Rect, bird: u32) {
        let own = self.animation.actors.get(&bird);
        let Some((place, own)) = self.stage.place(bird).zip(own) else {
            return;
        };
        let joints = self.joints(bird);
        let answer = self.stage.answer(ui.ctx(), bird, &place);
        let on_screen = |at: Point| {
            let at = self.stage.to_screen(canvas, place.frame().to_canvas(at));
            answer.map_or(at, |(stir, pivot, height)| stir.at(at, pivot, height))
        };
        let painter = ui.painter().with_clip_rect(canvas.expand(8.0));
        let bones = own.bones().into_iter().map(|bone| {
            bone.ends.map(|end| {
                let dragged = joints.iter().find(|(joint, _)| *joint == end.joint);
                on_screen(dragged.map_or(end.at, |(_, at)| *at))
            })
        });
        let bones = Vec::from_iter(bones);
        for (width, color) in [(4.5_f32, paper()), (2.0, blue())] {
            for bone in &bones {
                painter.line_segment(*bone, Stroke::new(width, color));
            }
        }
        for ((_, at), end) in joints.iter().zip(&own.actor.joints) {
            let at = on_screen(*at);
            painter.circle_filled(at, 8.0, paper());
            // A joint that was only guessed from the outline is a ring. It can be dragged to where it is.
            match end.from != Source::Outline {
                true => painter.circle_filled(at, 6.0, blue()),
                false => painter.circle_stroke(at, 5.5, Stroke::new(2.0_f32, blue())),
            };
        }
    }

    fn title_of_scene(&self, cx: &Cx) -> Title {
        let birds = self.scenes.count();
        Title {
            text: self.animated().title(birds).into(),
            note: match self.cut().filter(|_| cx.status.wait.text().is_none()) {
                Some([cut, all]) => format!("{cut} of {all} cut out"),
                None if birds > 0 => count(birds, "bird"),
                None => String::new(),
            },
            aside: super::Aside::Nothing,
        }
    }

    /// Where the birds are, how much they move, and what is behind them.
    fn show_design(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let (kind, now) = (self.animated(), self.pace());
        let paces = kind.paces();
        let names = Vec::from_iter(paces.iter().map(|pace| pace.title()));
        let is_now = paces.iter().position(|pace| *pace == now);
        let (mut design, mut pace) = (None, None);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(8.0, 4.0);
            let other = usize::from(!kind.has_ground());
            design = Segmented::new(&["Scene", "Collage"], other).show(ui);
            if !kind.has_ground() {
                let height = widgets::touch_height(ui);
                let change = Button::new("Change design").font(sans(BODY));
                if change.height(height).show(ui).clicked() {
                    cx.act(Action::Go(nav::Place::Collages));
                }
            }
            if kind.can_move() {
                pace = Segmented::new(&names, is_now.unwrap_or_default()).show(ui);
            }
        });
        if let Some(design) = design {
            self.commit(|choice| choice.recipe.shows_scene = design == 0);
        }
        if let Some(pace) = pace {
            self.commit(|choice| choice.recipe.motion.pace = Some(paces[pace]));
        }
        ui.add_space(if cx.frame.is_desk() { 6.0 } else { 4.0 });
        if kind.has_ground() {
            self.show_sceneries(ui, cx);
        } else if self.choice.recipe.print.is_some() && kind.can_move() {
            quiet(ui, "The print is left out here.");
        }
    }

    /// A knob for a part of the motion. Returns its new value, and whether that is the last one.
    pub(super) fn turn_motion(
        &mut self,
        turned: Option<Turned>,
        to: impl Fn(&mut Motion, Option<f32>),
    ) {
        let (value, is_done) = match turned {
            None => return,
            Some(Turned::To(value)) => (Some(value), false),
            Some(Turned::Done(value)) => (Some(value), true),
            Some(Turned::Reset) => (None, true),
        };
        self.begin();
        to(&mut self.choice.recipe.motion, value);
        if is_done {
            self.commit(|_| {});
        }
    }

    /// How often and how much the birds move, how fast, and in a collage, which motions there are.
    fn show_motion(&mut self, ui: &mut Ui, cx: &mut Cx) {
        const GAP: f32 = 4.0;
        let is_desk = cx.frame.is_desk();
        let has_ground = self.animated().has_ground();
        let has_wind = has_ground && self.scenes.shows(|plan| plan.has_wind);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = GAP;
            // The others stay where they are if there is no wind.
            let count = DIALS.len() as f32;
            let width = (ui.available_width() - (count - 1.0) * GAP) / count;
            let width = width.min(KNOB.x);
            for dial in &DIALS[..if has_wind { 4 } else { 3 }] {
                let value = *(dial.part)(&mut self.choice.recipe.motion);
                let usual = *(dial.part)(&mut Motion::default());
                let (text, is_own) = (format!("{:.0}%", 100.0 * value), value != usual);
                let range = [0.0, dial.marks.len() as f32 - 1.0, 0.1];
                let place = dial.place(value);
                let turned = knob(ui, width, dial.name, &text, place, range, false, is_own);
                self.turn_motion(turned, |motion, place| {
                    *(dial.part)(motion) = place.map_or(usual, |at| dial.value(at));
                });
            }
        });
        if has_ground {
            return;
        }
        ui.add_space(if is_desk { 10.0 } else { 6.0 });
        let mut touched = None;
        row(ui, "moves", 6.0, is_desk, |row| {
            for one in Move::ALL {
                let is_on = !self.choice.recipe.motion.off.contains(&one);
                if row.item(false, |ui| chip(ui, one.title(), is_on)) {
                    touched = Some(one);
                }
            }
        });
        if let Some(one) = touched {
            self.commit(|choice| {
                let off = &mut choice.recipe.motion.off;
                if !off.remove(&one) {
                    off.insert(one);
                }
            });
        }
        if is_desk {
            ui.add_space(10.0);
            quiet(ui, "Birds that fly in their photo beat their wings. The others flick their tails, and can hop.");
        }
    }

    /// How many birds a scene can have at most.
    pub(super) fn show_most(&mut self, ui: &mut Ui) {
        let most = self.ready().len().min(MOST);
        let value = self.choice.recipe.motion.most.min(most);
        let is_own = self.choice.recipe.motion.most != Motion::default().most;
        let range = [1.0, most as f32, 1.0];
        let (text, value) = (value.to_string(), value as f32);
        let turned = knob(ui, KNOB.x, "How many", &text, value, range, false, is_own);
        self.turn_motion(turned, |motion, value| {
            let usual = Motion::default().most;
            motion.most = value.map_or(usual, |value| value.round() as usize);
        });
    }

    /// How the birds move. While a knob is turned, that is as before.
    pub(super) fn motion(&self) -> Motion {
        let before = self.before.as_ref().map(|(choice, _)| choice);
        let recipe = &before.unwrap_or(&self.choice).recipe;
        recipe.motion(self.animated())
    }

    /// The birds, beginning with those that are left out.
    fn show_birds(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let has_ground = self.animated().has_ground();
        let without_place = has_ground.then(|| self.scenes.without_place());
        self.members(ui, cx, without_place);
    }

    /// Why a bird moves as it does.
    fn show_why(&self, ui: &mut Ui, cx: &Cx, bird: u32) {
        let reasons = match self.animated().has_ground() {
            true => self.scenes.reasons(Some(bird)),
            false => self.reasons(bird).unwrap_or_default(),
        };
        let name = cx.collection.title_of(self.cast.item(bird));
        ui.label(RichText::new(name).font(bold(BODY)));
        ui.add_space(4.0);
        why::list(ui, reasons);
    }

    /// For a moment, one line over the picture says what a person can do, once all birds are there.
    pub(super) fn hint(&mut self, ui: &mut Ui, cx: &mut Cx, canvas: Rect) {
        let is_known = cx.settings.knows_animations;
        if self.holds_bird() {
            if !is_known {
                let mut settings = cx.settings.clone();
                settings.knows_animations = true;
                cx.act(Action::Set(settings.into()));
            }
            return;
        }
        if cx.status.wait.is_on() {
            return;
        }
        let is_paused = self.animation.is_paused() && self.pace() != Pace::Still;
        let why = (is_paused && self.animation.is_paused.is_none())
            .then_some((0, "Paused: your device is set to reduce motion"));
        let what = match (cx.settings.shows_bones, cx.frame.is_desk()) {
            (true, true) => Some((2, "Point at a bird to see why it does what it does")),
            (true, false) => Some((2, "Touch a bird to see why it does what it does")),
            (false, _) if is_known => None,
            (false, true) => Some((1, "Click a bird to change it")),
            (false, false) => Some((1, "Touch a bird to change it")),
        };
        let now = ui.input(|input| input.time);
        for (number, text) in why.into_iter().chain(what) {
            let since = self.animation.hints[number].get_or_insert(now);
            let left = *since + HINT - now;
            if left > 0.0 {
                let left = Duration::from_secs_f64(left);
                ui.ctx().request_repaint_after(left);
                pill(ui, canvas, text, None);
                return;
            }
        }
    }

    /// What can be corrected about a bird, apart from its joints.
    fn show_fix(&mut self, ui: &mut Ui, cx: &mut Cx, bird: u32) {
        let own = self.animation.actors.get(&bird);
        let found = own.is_some_and(|own| own.actor.seems_to_fly);
        let fix = self.choice.fixes.get(&bird);
        let is_flying = fix.and_then(|fix| fix.is_flying).unwrap_or(found);
        let width = ui.available_width();
        let choice = Segmented::new(&["Sitting", "Flying"], is_flying.into());
        let new = choice.tall().fill(width).show(ui).map(|k| k == 1);
        if let Some(new) = new.filter(|new| *new != is_flying) {
            self.commit(|choice| {
                let fix = choice.fixes.entry(bird).or_default();
                fix.is_flying = (new != found).then_some(new);
                if *fix == Fix::default() {
                    choice.fixes.remove(&bird);
                }
            });
        }
        self.show_reset(ui, bird);
        ui.add_space(if cx.frame.is_desk() { 12.0 } else { 6.0 });
        quiet(ui, "Drag a joint to where it belongs.");
        if cx.frame.is_desk() {
            ui.add_space(8.0);
            let tail = "If no tail can be seen, drag its tip into the body.";
            quiet(ui, tail);
            ui.add_space(8.0);
            let points = "Filled points were found in the photo, and open ones were guessed from the outline.";
            quiet(ui, points);
        }
    }

    fn show_reset(&mut self, ui: &mut Ui, bird: u32) {
        ui.add_space(6.0);
        let has_fix = self.choice.fixes.contains_key(&bird);
        let look = if has_fix { Look::Plain } else { Look::Off };
        let back = Button::new("Back to beaker's joints").look(look);
        let height = widgets::touch_height(ui).min(40.0);
        let back = back.height(height).font(sans(BODY));
        if back.show(ui).clicked() && has_fix {
            self.commit(|choice| _ = choice.fixes.remove(&bird));
        }
    }
}

fn on_screen(canvas: Rect, tag: &Tag) -> Rect {
    let corners = tag.area.corners();
    Rect::from_points(&corners.map(|at| canvas.min + vec2(at.x, at.y)))
}

/// The box around a bird in its own units, as it was photographed.
fn upright(bird: &Bird) -> beaker::collage::Rect {
    Place::new(0, Point::default(), 1.0).bounds(bird)
}

#[cfg(test)]
impl Collages {
    /// Whether all birds on the canvas have the mesh that belongs to their picture and their corrections, and all frames are
    /// there that were ordered with them.
    pub fn can_all_move(&self) -> bool {
        let animation = &self.animation;
        let can_move = |place: &Place| {
            let bird = place.bird as u32;
            let fix = self.choice.fixes.get(&bird).cloned().unwrap_or_default();
            let asked = animation.asked.get(&bird);
            let own = animation.actors.get(&bird);
            let is_new = own.is_some_and(|own| {
                let version = own.actor.version;
                own.actor.fix == fix && animation.wanted.1.iter().any(|(own, _)| *own == version)
            });
            asked.is_some_and(|asked| (asked.1, &asked.2) == (self.cast.joints, &fix)) && is_new
        };
        let places = self.stage.poses().iter();
        let mut birds = places
            .filter(|place| !self.is_decoration(place.bird as u32))
            .peekable();
        let has_all = animation.due == 0 && animation.meshless.is_empty();
        has_all && birds.peek().is_some() && birds.all(can_move)
    }

    pub fn round_on_screen(&self) -> Option<u32> {
        self.animation.shown
    }

    pub fn versions_of_meshes(&self) -> BTreeMap<u32, u32> {
        let actors = self.animation.actors.iter();
        actors
            .map(|(bird, own)| (*bird, own.actor.version))
            .collect()
    }

    /// Since the last time: of birds that kept their meshes, and of the others.
    pub fn furthest_jump(&mut self) -> [f32; 2] {
        std::mem::take(&mut self.animation.jump)
    }

    /// The birds as they are bent now.
    pub fn shapes(&self) -> BTreeMap<u32, Vec<Point>> {
        let shape = |place: &Place| {
            let bird = place.bird as u32;
            let own = self.animation.actors.get(&bird)?;
            Some((bird, own.now[0].clone()))
        };
        self.stage.poses().iter().filter_map(shape).collect()
    }

    pub fn joints_on_screen(&self) -> Vec<(Joint, [f32; 2])> {
        let bird = self.held_bird().unwrap();
        let (canvas, place) = (self.stage.canvas.unwrap(), self.stage.place(bird).unwrap());
        let at = |at| self.stage.to_screen(canvas, place.frame().to_canvas(at));
        let joints = self.joints(bird).into_iter();
        joints.map(|(joint, own)| (joint, at(own).into())).collect()
    }

    /// The tags and the heads of all birds, on the screen.
    pub fn tags(&self) -> (Vec<(String, Rect)>, Vec<Rect>) {
        let canvas = self.stage.canvas.unwrap();
        let head = |place: &Place| {
            let head = beaker_animation::Rig::of(&self.cast.birds[place.bird]).head?;
            let sides = [-1.0, 1.0].map(|side| head.middle + Point::new(side, side) * head.radius);
            let to_screen = |at| self.stage.to_screen(canvas, place.frame().to_canvas(at));
            Some(Rect::from_points(&sides.map(to_screen)))
        };
        let heads = self.stage.poses().iter().filter_map(head).collect();
        let tags = self.animation.tags.all.iter().flatten();
        let tags = tags.map(|tag| (tag.lines.concat(), on_screen(canvas, tag)));
        (tags.collect(), heads)
    }

    pub fn selected(&self) -> Option<u32> {
        self.held_bird()
    }

    pub fn is_fixed(&self, bird: u32) -> bool {
        self.choice.fixes.contains_key(&bird)
    }

    pub fn is_flying(&self, bird: u32) -> bool {
        self.animation.actors[&bird].actor.is_flying
    }

    pub fn gif(&self) -> Option<Arc<Vec<u8>>> {
        let done = self.animation.gif.as_ref()?.done.as_ref()?;
        Some(done.as_ref().unwrap().clone())
    }

    /// The boxes around the birds: left, top, right and bottom as fractions of the picture.
    pub fn birds_in_picture(&self) -> Vec<[f32; 4]> {
        let canvas = self.stage.canvas.unwrap();
        let area = |place: &Place| {
            let area = self
                .stage
                .area_of(&self.cast.birds, place.bird as u32)
                .unwrap();
            let [from, to] = [area.min, area.max].map(|at| {
                ((at - canvas.min) / canvas.size()).clamp(egui::Vec2::ZERO, egui::Vec2::splat(1.0))
            });
            [from.x, from.y, to.x, to.y]
        };
        self.stage.poses().iter().map(area).collect()
    }

    pub fn shows_scene(&self) -> bool {
        self.choice.recipe.shows_scene
    }

    /// Shows a scene, or the design of the page Collages.
    pub fn choose_scene(&mut self, shows_scene: bool) {
        self.choice.recipe.shows_scene = shows_scene;
    }

    pub fn print_dots(&mut self) {
        let dots = beaker::collage::print::Technique::Inks;
        self.commit(|choice| choice.recipe.print = Some(dots));
    }
}

#[cfg(test)]
mod tests {
    use beaker_animation::{Lively, Wind};

    use super::*;

    #[test]
    fn a_dial_has_round_values_up_to_what_the_library_allows() {
        for dial in &DIALS {
            let of = |mut motion: Motion| *(dial.part)(&mut motion);
            let [least, most] = [(Lively::LEAST, 0), (Lively::MOST, 1)].map(|(lively, end)| {
                of(Motion {
                    lively,
                    wind: Wind::STRENGTHS[end],
                    ..Motion::default()
                })
            });
            let last = dial.marks.len() - 1;
            assert_eq!(
                [dial.marks[0], dial.marks[last]],
                [least, most],
                "{}",
                dial.name
            );
            assert!(dial.marks.contains(&of(Motion::default())));
            // Each key goes on, in both directions.
            for (from, by) in [(0.0, 0.1), (last as f32, -0.1)] {
                let mut place = from;
                let mut value = dial.value(from);
                while (0.0..last as f32).contains(&(place + by)) {
                    let next = dial.value(place + by);
                    assert!((next - value) * by > 0.0, "{}: {value}, {next}", dial.name);
                    (place, value) = (dial.place(next), next);
                }
            }
        }
    }
}
