//! A picture that somebody opens grows from its tile into its place on the next page, and shrinks back when they return.
//! Views do nothing for this: `Cx` notes every picture that is painted.

use egui::{lerp, pos2, Color32, Rect, Ui};

use crate::nav::{Place, Step};
use crate::style::{ground, STAGES};
use crate::tiles::Picture;
use crate::view::Cx;

/// How long it takes, in seconds.
const TIME: f64 = 0.22;

/// A picture on the screen.
#[derive(Clone, Copy)]
pub struct Painted {
    pub photo: usize,
    pub rect: Rect,
    /// The part of the photo that it shows, from 0 to 1.
    pub part: Rect,
    /// `None` while it is being read.
    pub picture: Option<Picture>,
}

struct Flight {
    from: Painted,
    /// The photo in whose place it ends.
    to: usize,
    start: f64,
}

#[derive(Default)]
pub struct Flights {
    at: Option<(Place, Vec<Step>)>,
    /// What was painted in the last frame.
    before: Vec<Painted>,
    flight: Option<Flight>,
}

impl Flights {
    /// Call it after the view was drawn, and before what lies on it. `area` is that of the view.
    pub fn draw(&mut self, ui: &Ui, cx: &mut Cx, area: Rect) {
        let painted = std::mem::take(&mut cx.painted);
        let time = ui.input(|input| input.time);
        let here = (cx.nav.place, cx.nav.steps());
        let is_here = |(place, steps): &(Place, Vec<Step>)| (*place, steps.as_slice()) == here;
        if !self.at.as_ref().is_some_and(is_here) {
            let old = self.at.replace((here.0, here.1.to_vec()));
            let old = old.filter(|(place, _)| *place == here.0);
            let ends = old.and_then(|(_, old)| ends_of(cx, step_between(&old, here.1)?));
            let press = ui.input(|input| input.pointer.interact_pos());
            self.flight = ends.and_then(|(from, to)| {
                let from = find(&self.before, from, press)?;
                let is_there = from.picture.is_some() && !crate::is_calm();
                is_there.then_some(Flight {
                    from,
                    to,
                    start: time,
                })
            });
        }
        self.before = painted;
        let Some(flight) = &self.flight else {
            return;
        };
        let to = find(&self.before, flight.to, None);
        let share = ((time - flight.start) / TIME) as f32;
        let (Some(to), true) = (to, share < 1.0) else {
            self.flight = None;
            return;
        };
        let share = 1.0 - (1.0 - share).powi(3);
        let painter = ui.painter().with_clip_rect(area);
        painter.rect_filled(area, 0.0, ground().gamma_multiply(1.0 - share));
        let is_photo = cx.nav.photo().is_some();
        let under = match is_photo {
            true => STAGES[cx.settings.stage.min(STAGES.len() - 1)],
            false => ground(),
        };
        painter.rect_filled(to.rect, 0.0, under);
        let now = Painted {
            rect: between(flight.from.rect, to.rect, share),
            part: between(flight.from.part, to.part, share),
            ..to
        };
        let painter = painter.with_clip_rect(area.intersect(now.rect));
        let is_there = to.picture.is_some();
        let all = [
            (to, 1.0),
            (flight.from, if is_there { 1.0 - share } else { 1.0 }),
        ];
        for (own, opacity) in all {
            let Some(Picture { texture, uv }) = own.picture else {
                continue;
            };
            // Where its part of the photo is now.
            let scale = now.rect.size() / now.part.size();
            let min = now.rect.min + (own.part.min - now.part.min) * scale;
            let place = Rect::from_min_size(min, own.part.size() * scale);
            let color = Color32::WHITE.gamma_multiply(opacity);
            painter.image(texture, place, uv, color);
        }
        // Whoever goes back in the middle of it continues from here.
        let picture = now.picture.or(flight.from.picture);
        self.before.push(Painted { picture, ..now });
        ui.ctx().request_repaint();
    }
}

/// The step that was entered or left.
fn step_between<'a>(old: &'a [Step], new: &'a [Step]) -> Option<&'a Step> {
    match (new.strip_prefix(old), old.strip_prefix(new)) {
        (Some([step]), _) | (_, Some([step])) => Some(step),
        _ => None,
    }
}

/// The photos where the flight begins and ends. The list of species shows the best photo of each, also after somebody has
/// gone on to another one.
fn ends_of(cx: &Cx, step: &Step) -> Option<(usize, usize)> {
    let item = step.photo()?;
    let to = match step {
        Step::OfKind(_) => {
            let id = cx.collection.same(item);
            cx.shown.kinds.iter().find(|kind| kind.id == id)?.best
        }
        _ => item,
    };
    Some((item.photo, to.photo))
}

/// The picture of a photo that was touched, or else the largest one.
fn find(all: &[Painted], photo: usize, touched: Option<egui::Pos2>) -> Option<Painted> {
    let is_touched = |one: &Painted| touched.is_some_and(|at| one.rect.contains(at));
    let size = |one: &Painted| (is_touched(one), one.rect.area());
    let own = all.iter().filter(|one| one.photo == photo);
    own.max_by(|a, b| {
        size(a)
            .0
            .cmp(&size(b).0)
            .then(size(a).1.total_cmp(&size(b).1))
    })
    .copied()
}

fn between(from: Rect, to: Rect, share: f32) -> Rect {
    let mix = |from: egui::Pos2, to: egui::Pos2| {
        pos2(lerp(from.x..=to.x, share), lerp(from.y..=to.y, share))
    };
    Rect::from_min_max(mix(from.min, to.min), mix(from.max, to.max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::vec2;

    #[test]
    fn a_picture_flies_when_one_step_was_entered_or_left() {
        let photo = |photo| Step::OfKind(crate::collection::Item::bird(photo, 0));
        let (heron, crow) = ([photo(0)], [photo(1)]);
        assert_eq!(step_between(&[], &heron), Some(&heron[0]));
        assert_eq!(step_between(&heron, &[]), Some(&heron[0]));
        assert_eq!(step_between(&heron, &crow), None);
        assert_eq!(step_between(&heron, &heron), None);
    }

    #[test]
    fn it_begins_at_the_picture_that_was_touched() {
        let all = [(3, 40.0, 0.0), (3, 90.0, 100.0), (5, 300.0, 200.0)];
        let all = all.map(|(photo, side, top)| Painted {
            photo,
            rect: Rect::from_min_size(pos2(0.0, top), vec2(side, side)),
            part: Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            picture: None,
        });
        let found = |touched| find(&all, 3, touched).unwrap().rect.width();
        assert_eq!(found(Some(pos2(10.0, 10.0))), 40.0);
        // With the keyboard, at the largest one.
        assert_eq!(found(None), 90.0);
        assert!(find(&all, 4, None).is_none());
    }
}
