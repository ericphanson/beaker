//! The filters, as a drawer over any list. Next to each choice is how many birds it would leave.

use egui::{vec2, RichText, Ui};

use super::{Action, Cx, Drawer, Tab, Tone};
use crate::collection::{
    direction, Clause, Doing, Filter, NameClass, Yours, HABITATS, MOST_DETAIL,
};
use crate::nav::Over;
use crate::style::{pencil, sans, BODY, SMALL};
use crate::widgets::{self, Button};
use beaker::sharpness;

#[derive(Default)]
pub struct Filters;

/// The parts of the drawer. What helps to choose photos comes first.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Name,
    Sharp,
    Doing,
    Looks,
    Where,
    Yours,
    When,
}

/// Those that the photos have an answer for.
fn parts(cx: &Cx) -> Vec<Part> {
    use Part::*;
    let filter = &cx.query.filter;
    let has = |part: &Part| match part {
        Doing => filter.doing.is_some() || cx.collection.has_poses(),
        Where => filter.habitat.is_some() || cx.collection.has_habitats(),
        _ => true,
    };
    let all = [Name, Sharp, Doing, Looks, Where, Yours, When];
    all.into_iter().filter(has).collect()
}

impl Drawer for Filters {
    fn tabs(&self, cx: &Cx) -> Vec<Tab> {
        let clauses = cx.query.filter.clauses();
        let tab = |part: Part| {
            let (name, any, clauses_of): (_, _, &[Clause]) = match part {
                Part::Name => ("Name", "Any", &[Clause::Text, Clause::Names]),
                Part::Sharp => ("Sharpness", "Any", &[Clause::Detail]),
                Part::Doing => ("Pose", "Anything", &[Clause::Doing]),
                Part::Looks => ("Facing", "Anywhere", &[Clause::Looks]),
                Part::Where => ("Habitat", "Anywhere", &[Clause::Habitat]),
                Part::Yours => ("Choice", "All", &[Clause::Yours]),
                Part::When => ("When", "Any time", &[Clause::When]),
            };
            let own = clauses.iter().find(|(one, _)| clauses_of.contains(one));
            let value = own.map_or(any.into(), |(_, text)| {
                // The name of the tab says already what it is about.
                super::photo::capital(text.trim_start_matches("looking "))
            });
            let tone = if own.is_some() { Tone::Own } else { Tone::Any };
            Tab { name, value, tone }
        };
        parts(cx).into_iter().map(tab).collect()
    }

    fn show(&mut self, tab: usize, ui: &mut Ui, cx: &mut Cx) {
        match parts(cx).get(tab) {
            Some(Part::Name) => names(ui, cx),
            Some(Part::Sharp) => head(ui, cx),
            Some(Part::Doing) => doing(ui, cx),
            Some(Part::Looks) => looks(ui, cx),
            Some(Part::Where) => habitat(ui, cx),
            Some(Part::Yours) => yours(ui, cx),
            Some(Part::When) => when(ui, cx),
            None => {}
        }
    }
}

fn change(cx: &mut Cx, change: impl FnOnce(&mut Filter)) {
    let mut filter = cx.query.filter.clone();
    change(&mut filter);
    cx.act(Action::Filter(filter));
}

/// Options, two beside each other. Returns the one that was touched.
fn options(ui: &mut Ui, all: &[(&str, bool, usize)], columns: usize) -> Option<usize> {
    const GAP: f32 = 6.0;
    let width = (ui.available_width() - GAP * (columns - 1) as f32) / columns as f32;
    let mut touched = None;
    ui.spacing_mut().item_spacing = vec2(GAP, GAP);
    for (row, some) in all.chunks(columns).enumerate() {
        ui.horizontal(|ui| {
            for (k, (text, is_on, count)) in some.iter().enumerate() {
                if widgets::option(ui, text, *is_on, Some(*count), width).clicked() {
                    touched = Some(row * columns + k);
                }
            }
        });
    }
    touched
}

fn names(ui: &mut Ui, cx: &mut Cx) {
    let text = cx.query.filter.text.trim();
    let shown = if text.is_empty() {
        "Species, family or file…".into()
    } else {
        format!("“{text}”")
    };
    let width = ui.available_width();
    let button = Button::new(&shown).font(sans(BODY)).wide(Some(width));
    let button = button.name("Find by name").show(ui);
    #[cfg(target_arch = "wasm32")]
    if matches!(cx.nav.over, None | Some(Over::Filter)) {
        let rect = button.interact_rect;
        crate::web::typing(rect.left(), rect.top(), rect.right(), rect.bottom());
    }
    if button.clicked() {
        cx.act(Action::Show(Over::Find));
    }
    ui.add_space(6.0);
    let filter = &cx.query.filter;
    let is_on = |class: NameClass| filter.without.len() == 3 && !filter.without.contains(&class);
    let all = NameClass::ALL.into_iter().zip(cx.shown.facets.names);
    let all = all.map(|(class, count)| (class.title(), is_on(class), count));
    let all = Vec::from_iter(all);
    if let Some(k) = options(ui, &all, 2) {
        let (class, was_on) = (NameClass::ALL[k], all[k].1);
        change(cx, |filter| {
            filter.without = NameClass::ALL.into_iter().collect();
            filter.without.retain(|other| !was_on && *other != class);
        });
    }
}

fn doing(ui: &mut Ui, cx: &mut Cx) {
    let chosen = cx.query.filter.doing;
    let all = Doing::ALL.into_iter().zip(cx.shown.facets.doing);
    let all = all.map(|(doing, count)| (doing.title(), chosen == Some(doing), count));
    if let Some(k) = options(ui, &Vec::from_iter(all), 2) {
        let doing = Some(Doing::ALL[k]).filter(|doing| chosen != Some(*doing));
        change(cx, |filter| filter.doing = doing);
    }
}

/// The habitats in which there are birds, and the one that is chosen.
fn habitat(ui: &mut Ui, cx: &mut Cx) {
    let chosen = cx.query.filter.habitat;
    let all = HABITATS.into_iter().zip(cx.shown.facets.habitat);
    let all = all.filter(|(habitat, count)| *count > 0 || chosen == Some(*habitat));
    let all = Vec::from_iter(all);
    let titles = Vec::from_iter(
        all.iter()
            .map(|(one, _)| super::photo::capital(&one.to_string())),
    );
    let rows = titles.iter().zip(&all);
    let rows = rows.map(|(title, (one, count))| (title.as_str(), chosen == Some(*one), *count));
    if let Some(k) = options(ui, &Vec::from_iter(rows), 2) {
        let habitat = Some(all[k].0).filter(|habitat| chosen != Some(*habitat));
        change(cx, |filter| filter.habitat = habitat);
    }
}

fn yours(ui: &mut Ui, cx: &mut Cx) {
    let chosen = cx.query.filter.yours;
    let all = Yours::ALL.into_iter().zip(cx.shown.facets.yours);
    let all = all.map(|(yours, count)| (yours.title(), chosen == Some(yours), count));
    if let Some(k) = options(ui, &Vec::from_iter(all), 2) {
        let yours = Some(Yours::ALL[k]).filter(|yours| chosen != Some(*yours));
        change(cx, |filter| filter.yours = yours);
    }
    let text = "The best shots are those that you keep, and what beaker suggests for the rest.";
    ui.add_space(6.0);
    ui.add(egui::Label::new(RichText::new(text).font(sans(SMALL)).color(pencil())).wrap());
}

fn looks(ui: &mut Ui, cx: &mut Cx) {
    let mut looks = cx.query.filter.looks;
    let counts = cx.shown.facets.looks;
    ui.horizontal_top(|ui| {
        let side = if cx.frame.is_desk() { 112.0 } else { 138.0 };
        if widgets::dial(ui, "Direction", &counts, &mut looks, side) {
            change(cx, |filter| filter.looks = looks);
        }
        ui.add_space(10.0);
        ui.vertical(|ui| {
            // Steps of the rose to the right and to the left, up to 45 degrees up and down.
            let half = counts.len() / 8;
            let around = |middle: usize| -> usize {
                let steps = middle + counts.len() - half..=middle + counts.len() + half;
                steps.map(|step| counts[step % counts.len()]).sum()
            };
            let sides = [
                ("To the left", [135.0, 225.0], around(counts.len() / 2)),
                ("To the right", [315.0, 45.0], around(0)),
            ];
            let all = sides.map(|(text, range, count)| (text, looks == Some(range), count));
            if let Some(k) = options(ui, &all, 1) {
                let range = Some(sides[k].1).filter(|range| looks != Some(*range));
                change(cx, |filter| filter.looks = range);
            }
            let text = match looks {
                Some([from, to]) if !all.iter().any(|(_, is_on, _)| *is_on) => {
                    let middle = from + (to - from).rem_euclid(360.0) / 2.0;
                    format!("Birds that look {}", direction(middle))
                }
                _ => "Or turn the dial. It shows where the birds look.".into(),
            };
            let text = RichText::new(text).font(sans(SMALL)).color(pencil());
            ui.add(egui::Label::new(text).wrap());
        });
    });
}

fn when(ui: &mut Ui, cx: &mut Cx) {
    let mut when = cx.query.filter.when;
    if widgets::calendar(ui, "When", &cx.shown.facets.when, &mut when) {
        change(cx, |filter| filter.when = when);
    }
}

/// Where a detail is on a line from the sharpest heads, at 0, to the most blurred ones, at 100.
pub fn along(detail: f32) -> f32 {
    100.0 * (1.0 - (detail / MOST_DETAIL).clamp(0.0, 1.0))
}

fn head(ui: &mut Ui, cx: &mut Cx) {
    let mut end = cx.query.filter.detail.map(along);
    let words = [(0.0, "sharp"), (100.0, "blurred")];
    let clauses = cx.query.filter.clauses();
    let own = clauses.iter().find(|(one, _)| *one == Clause::Detail);
    let text = own.map_or("All heads".into(), |(_, text)| super::photo::capital(text));
    let mut counts = cx.shown.facets.detail;
    counts.reverse();
    let name = "Least sharp heads to show";
    if widgets::histogram(ui, name, &counts, &mut end, &words, &text) {
        let detail = end.map(|end| {
            // The two limits of the verdicts are easy to hit.
            let near = |limit: &f32| (along(*limit) - end).abs() < 2.5;
            let own = MOST_DETAIL * (1.0 - end / 100.0);
            sharpness::LIMITS.into_iter().find(near).unwrap_or(own)
        });
        change(cx, |filter| filter.detail = detail);
    }
}
