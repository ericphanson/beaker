//! The decorations around the birds: the panel in which a person chooses them, and their files. Once they are in the picture,
//! they are moved, turned and taken out like birds.

use std::collections::BTreeMap;

use beaker::collage::{decor, Bird, Decoration, Scenery};
use beaker::sort::Sort;
use egui::{Color32, Context, Painter, Pos2, Rect, Role, Stroke, TextureHandle, Ui, Vec2};
use image::RgbaImage;

use super::backdrops::{background, is_missing, part, texture, DECORATIONS};
use super::panels::{chip, swatch, title};
use super::piece::Place;
use super::{quiet, Collages};
use crate::collage::studio::Desk;
use crate::collage::{Decorated, Hand, Make, Paper};
use crate::examples;
use crate::frame::Frame;
use crate::style::{field, ink};
use crate::view::Cx;
use crate::widgets::{self, row, Button};

/// The side of a decoration to choose.
const DECORATION: f32 = 60.0;
const DECORATION_ON_DESK: f32 = 56.0;
const FOR_ME: &str = "Decorate for me";

impl Collages {
    /// Decorations to add or to take away. Those that suit the birds come first.
    pub fn decoration_row(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if !self.can_move() {
            let text = "This design has no room for decorations. Most others do, such as One bird or Side by side.";
            return quiet(ui, text);
        }
        let scenery = self.surroundings().1;
        if self.offered.is_empty() || self.offered_on != scenery {
            // After that, the order stays.
            (self.offered, self.offered_on) = (self.suiting(), scenery);
        }
        let is_desk = cx.frame.is_desk();
        if is_desk {
            let button = Button::new(FOR_ME).height(widgets::touch_height(ui));
            if button.show(ui).clicked() {
                self.decorate_for_me();
            }
            ui.add_space(10.0);
        }
        let side = if is_desk {
            DECORATION_ON_DESK
        } else {
            DECORATION
        };
        // On a computer, all panels are in one column, and this one may be below the edge.
        let place = Rect::everything_below(ui.cursor().top());
        let previews = match ui.is_rect_visible(place) {
            true => self.decor.previews(ui.ctx()).map(|previews| previews.id()),
            false => None,
        };
        let mut chosen = None;
        row(ui, "decorations", 4.0, is_desk, |row| {
            for &what in &self.offered {
                let mut all = self.choice.decorations.iter();
                let is_in = all.any(|one| one.what == what);
                let is_coming = is_in && !self.decor.has(what);
                let paint = |painter: &Painter, place: Rect| {
                    painter.rect_filled(place, 6.0, field());
                    if let Some(previews) = previews {
                        let part =
                            part(what as usize, Decoration::ALL.len(), decor::PREVIEWS_ACROSS);
                        let color =
                            Color32::WHITE.gamma_multiply(if is_coming { 0.3 } else { 1.0 });
                        painter.image(previews, place.shrink(3.0), part, color);
                    }
                    if is_coming {
                        turning(painter, place.center());
                    }
                };
                let name = title(what.name());
                let role = Role::CheckBox;
                if row.item(is_in, |ui| swatch(ui, &name, side, role, is_in, paint)) {
                    chosen = Some(what);
                }
            }
        });
        if let Some(what) = chosen {
            self.toggle(what);
        }
        if is_desk {
            return;
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if chip(ui, FOR_ME, false) {
                self.decorate_for_me();
            }
            // Elsewhere, there is room for it beside the other buttons.
            let other = self.other_layer().filter(|_| cx.frame == Frame::Hand);
            if let Some((_, make)) = other.filter(|(text, _)| chip(ui, text, false)) {
                self.make(make, cx.collection);
            }
        });
    }

    /// The birds, and the picture behind them.
    pub fn surroundings(&self) -> (Vec<&Bird>, Option<Scenery>) {
        let birds = self.ready().into_iter();
        let birds = birds.map(|(_, bird)| &self.cast.birds[bird as usize]);
        let scenery = match self.choice.recipe.behind(self.kind()) {
            Paper::Picture(scenery) => Some(scenery),
            _ => None,
        };
        (birds.collect(), scenery)
    }

    /// Adds decorations that suit the birds and the background. The next time, others take their place. Those that the person
    /// has chosen or changed stay.
    fn decorate_for_me(&mut self) {
        self.decorates_soon = self.is_open();
        if self.decorates_soon {
            return;
        }
        let (decorations, tried) = self.other_decorations();
        self.held = None;
        self.commit(|choice| {
            choice.decorate(decorations);
            choice.tried = tried;
        });
    }

    /// Whether the person has chosen or changed a decoration.
    fn is_own(&self, one: &Decorated) -> bool {
        let hand = self.choice.hands.get(&one.number);
        !one.is_optional || one.is_in_front.is_some() || hand.is_some_and(Hand::is_changed)
    }

    /// For Shuffle: others in place of those that beaker chose, if there are any.
    pub fn shuffled_decorations(&mut self) -> Option<(Vec<Decorated>, Vec<Decoration>)> {
        let mut all = self.choice.decorations.iter();
        let has_any = all.any(|one| !self.is_own(one));
        (has_any && !self.is_open()).then(|| self.other_decorations())
    }

    /// The person's own decorations and a new choice, which repeats as little as possible, and what was
    /// [tried](crate::collage::Choice::tried) after that.
    fn other_decorations(&mut self) -> (Vec<Decorated>, Vec<Decoration>) {
        let all = self.choice.decorations.iter().cloned();
        let (mut decorations, old): (Vec<_>, Vec<_>) = all.partition(|one| self.is_own(one));
        let own = Vec::from_iter(decorations.iter().map(|one| one.what));
        let is_old = |one: &&Decoration| old.iter().any(|old| old.what == **one);
        let old_ones = |set: &&Vec<Decoration>| set.iter().filter(is_old).count();
        let (birds, scenery) = self.surroundings();
        let mut tried = self.choice.tried.clone();
        // The first set is that of `--decorations auto`.
        let seed = self.choice.recipe.tuning(self.kind()).seed + tried.len() as u64;
        let sets = (seed..seed + 30).map(|seed| decor::some(&birds, scenery, &own, seed));
        let sets = Vec::from_iter(sets);
        let first = |set: &Vec<Decoration>| set.first().copied();
        let is_new = |set: &&Vec<Decoration>| first(set).is_some_and(|one| !tried.contains(&one));
        let new = sets.iter().filter(is_new).min_by_key(old_ones);
        let new = new.unwrap_or_else(|| {
            // All have had their turn.
            let last = tried.pop();
            tried.clear();
            let others = sets.iter().filter(|set| first(set) != last);
            others.min_by_key(old_ones).unwrap_or(&sets[0])
        });
        tried.extend(first(new));
        decorations.extend(new.iter().map(|&what| Decorated {
            what,
            number: self.cast.decoration(what),
            is_optional: true,
            is_in_front: None,
        }));
        (decorations, tried)
    }

    /// All decorations, from the one that suits the birds and the background best.
    fn suiting(&self) -> Vec<Decoration> {
        let (birds, scenery) = self.surroundings();
        let mut all = decor::suiting(&birds, scenery);
        all.order_by(|a, b| b.1.total_cmp(&a.1));
        all.into_iter().map(|(decoration, _)| decoration).collect()
    }

    /// The plants on which the birds sit.
    pub fn plants(&self) -> &[Decoration] {
        let arranged = self.stage.arranged.as_ref();
        arranged.map_or(&[], |arranged| &arranged.plants)
    }

    /// The decorations whose files the picture needs.
    pub fn needed(&self) -> Vec<Decoration> {
        let around = self.choice.decorations.iter().map(|one| one.what);
        let around = around.filter(|_| self.can_move());
        around.chain(self.plants().iter().copied()).collect()
    }

    /// Asks for the files of the decorations, and for what a finger can touch of them.
    pub fn look_at_decorations(&mut self, ctx: &Context, time: f64) {
        self.decor.look(&self.needed(), time);
        if !self.can_move() {
            return;
        }
        if self.decorates_soon && !self.is_open() {
            self.decorate_for_me();
        }
        self.forget_those_without_room();
        for &Decorated { what, number, .. } in &self.choice.decorations {
            let is_there = self.cast.birds[number as usize].is_decoration;
            let outline = (!is_there).then(|| self.decor.outline(ctx, what));
            if let Some(outline) = outline.flatten() {
                self.cast.keep(number, outline);
            }
        }
    }

    /// Takes those out of the choice that beaker chose and that have no room in the picture.
    fn forget_those_without_room(&mut self) {
        let Some((number, _, asked)) = &self.ordered else {
            return;
        };
        let arranged = self.stage.arranged.as_ref();
        if asked.is_rough || arranged.is_none_or(|arranged| arranged.number != *number) {
            return;
        }
        let was_asked = |one: &Decorated| {
            let mut all = asked.plan.decorations.iter();
            all.any(|(other, _)| other.number == one.number)
        };
        self.choice.decorations.retain(|one| {
            !one.is_optional || !was_asked(one) || self.stage.is_in_front(one.number).is_some()
        });
    }

    /// Adds a decoration, or takes it away. Nothing else moves.
    pub fn toggle(&mut self, what: Decoration) {
        let number = self.cast.decoration(what);
        let mut decorations = self.choice.decorations.clone();
        decorations.retain(|one| one.number != number);
        let is_new = !self.is_decoration(number);
        if is_new {
            decorations.push(Decorated {
                what,
                number,
                is_optional: false,
                is_in_front: None,
            });
        }
        // While birds are still to come, it has no place, and a held one would keep them away.
        self.held = (is_new && !self.is_open()).then_some(number);
        self.commit(|choice| choice.decorate(decorations));
    }

    /// For a held decoration: the button that puts it in front of the birds or behind them.
    pub fn other_layer(&self) -> Option<(&'static str, Make)> {
        let held = self.held.filter(|held| self.is_decoration(*held))?;
        let is_in_front = self.stage.is_in_front(held)?;
        let text = if is_in_front {
            "To the back"
        } else {
            "To the front"
        };
        Some((text, Make::InFront(!is_in_front)))
    }
}

/// An open circle that turns, over something that is being downloaded.
fn turning(painter: &Painter, middle: Pos2) {
    let soon = std::time::Duration::from_millis(40);
    painter.ctx().request_repaint_after(soon);
    let begin = match crate::is_calm() {
        true => 0.0,
        false => 4.0 * painter.ctx().input(|input| input.time) % std::f64::consts::TAU,
    };
    let at = |k: i32| middle + Vec2::angled(begin as f32 + 0.3 * k as f32) * 11.0;
    let stroke = Stroke::new(2.5_f32, ink());
    painter.line((0..=15).map(at).collect(), stroke);
}

/// The file of a decoration that is in the picture.
struct Chosen {
    since: f64,
    file: Option<Vec<u8>>,
    /// Whether the studio has it: beside the birds, and as a plant on which they sit.
    are_there: [bool; 2],
}

#[derive(Default)]
pub struct Decor {
    chosen: BTreeMap<Decoration, Chosen>,
    previews: Option<(TextureHandle, RgbaImage)>,
    /// Whether each studio has the small pictures of plants.
    are_small_there: [bool; 2],
    /// How many pictures of plants the studio for the large picture has got.
    pub planted: u32,
}

/// The file with small pictures of all of them.
fn previews() -> String {
    format!("{DECORATIONS}previews")
}

impl Decor {
    fn name(decoration: Decoration) -> String {
        format!("{DECORATIONS}{}", decoration.name())
    }

    /// Asks for the files of these decorations.
    pub fn look(&mut self, decorations: &[Decoration], time: f64) {
        for what in decorations {
            let chosen = self.chosen.entry(*what).or_insert(Chosen {
                since: time,
                file: None,
                are_there: [false; 2],
            });
            if chosen.file.is_none() {
                chosen.file = background(&Self::name(*what));
            }
        }
    }

    /// Whether the file of a decoration is there.
    pub fn has(&self, decoration: Decoration) -> bool {
        let chosen = self.chosen.get(&decoration);
        chosen.is_some_and(|chosen| chosen.file.is_some())
    }

    /// Since when somebody waits for one of these.
    pub fn since(&self, decorations: &[Decoration]) -> Option<f64> {
        let chosen = decorations.iter().filter_map(|what| self.chosen.get(what));
        let waiting = chosen.filter(|chosen| chosen.file.is_none());
        waiting.map(|chosen| chosen.since).min_by(f64::total_cmp)
    }

    /// Whether the last download of one of these has failed. It is tried again a few seconds later.
    pub fn is_missing(&self, decorations: &[Decoration]) -> bool {
        let mut waiting = decorations.iter().filter(|what| !self.has(**what));
        waiting.any(|what| is_missing(&Self::name(*what)))
    }

    /// Before the studio makes the large picture: gives it the files that it needs. Previews of designs have no decorations.
    pub fn bring(&mut self, desk: &Desk, decorations: &[Decorated]) {
        for Decorated { what, number, .. } in decorations {
            let Some(chosen) = self.chosen.get_mut(what) else {
                continue;
            };
            let [is_there, _] = &mut chosen.are_there;
            if let Some(file) = chosen.file.as_ref().filter(|_| !*is_there) {
                desk.lend(*number, *what, file);
                *is_there = true;
            }
        }
    }

    /// Gives the studio for the large picture the files of the plants on which birds sit, as soon as they are there.
    pub fn plant(&mut self, desk: &Desk, plants: &[Decoration]) {
        for plant in plants {
            let Some(chosen) = self.chosen.get_mut(plant) else {
                continue;
            };
            let [_, is_there] = &mut chosen.are_there;
            if let Some(file) = chosen.file.as_ref().filter(|_| !*is_there) {
                desk.plant(Some(*plant), file);
                *is_there = true;
                self.planted += 1;
            }
        }
    }

    /// Gives a studio the small pictures of all plants, which it shows until their files are there. Returns `false` while
    /// they are still to come.
    pub fn plant_small(&mut self, desk: &Desk, place: Place) -> bool {
        let is_there = &mut self.are_small_there[place as usize];
        if !*is_there {
            let Some(file) = background(&previews()) else {
                return is_missing(&previews());
            };
            desk.plant(None, &file);
            *is_there = true;
            self.planted += 1;
        }
        true
    }

    /// The studios were opened again.
    pub fn forget_studios(&mut self) {
        self.are_small_there = Default::default();
        for chosen in self.chosen.values_mut() {
            chosen.are_there = Default::default();
        }
    }

    /// All of them side by side, in the order of `Decoration::ALL`.
    pub fn previews(&mut self, ctx: &Context) -> Option<&TextureHandle> {
        if self.previews.is_none() {
            let file = background(&previews())?;
            let picture = examples::picture(&file)?.into_rgba8();
            self.previews = Some((texture(ctx, "decorations", &picture), picture));
        }
        self.previews.as_ref().map(|(texture, _)| texture)
    }

    /// What a finger touches: the outline of a decoration from its preview.
    pub fn outline(&mut self, ctx: &Context, decoration: Decoration) -> Option<Bird> {
        self.previews(ctx)?;
        let (_, picture) = self.previews.as_ref()?;
        Some(decoration.preview(picture))
    }
}

#[cfg(test)]
mod tests {
    use beaker::collage::{Place, Point};

    use super::*;

    /// Otherwise a finger would touch it beside where it is.
    #[test]
    fn an_outline_from_a_preview_is_that_of_the_decoration() {
        let (ctx, mut decor) = (Context::default(), Decor::default());
        for decoration in Decoration::ALL {
            let small = decor.outline(&ctx, *decoration).unwrap();
            let large = examples::picture(decoration.file()).unwrap().into_rgba8();
            let large = decoration.cutout(large);
            let place = Place::new(0, Point::default(), 1.0);
            let [small, large] = [small, large].map(|bird| place.bounds(&bird));
            for (a, b) in [
                (small.left, large.left),
                (small.top, large.top),
                (small.right, large.right),
                (small.bottom, large.bottom),
            ] {
                assert!((a - b).abs() < 0.1, "{decoration:?}: {small:?} {large:?}");
            }
        }
    }
}
