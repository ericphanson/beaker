//! The column with the filters. Next to each choice is how many birds it would leave.

use egui::{pos2, vec2, Rect, ScrollArea, Ui, UiBuilder};

use super::{Action, Cx};
use crate::collection::{Filter, NameClass};
use crate::style::{sans, COLUMN, MARGIN, PENCIL};
use crate::widgets;
use beaker::sharpness;

/// Takes the column off the left side of `area` and fills it. It scrolls if it is too long. On a phone it takes the
/// whole width, so that nothing is left of `area`.
pub fn column(ui: &mut Ui, area: &mut Rect, content: impl FnOnce(&mut Ui)) {
    let left = area.left() + MARGIN;
    let right = match widgets::is_narrow(ui) {
        true => area.right() - MARGIN,
        false => left + COLUMN,
    };
    let column = Rect::from_min_max(pos2(left, area.top()), pos2(right, area.bottom()));
    area.set_left((column.right() + 8.0).min(area.right()));
    if widgets::is_narrow(ui) {
        area.set_left(area.right());
    }
    ui.scope_builder(UiBuilder::new().max_rect(column).id_salt("column"), |ui| {
        let area = ScrollArea::vertical().auto_shrink(false);
        area.show(ui, |ui| {
            ui.set_width(column.width());
            content(ui);
            ui.add_space(24.0);
        });
    });
}

fn title(ui: &mut Ui, text: &str) {
    ui.add_space(16.0);
    widgets::heading(ui, text);
    ui.add_space(2.0);
}

/// All filters.
pub fn filters(ui: &mut Ui, cx: &mut Cx) {
    names(ui, cx);
    parts(ui, cx);
}

/// The filters that also make sense for the birds of one species.
pub fn parts(ui: &mut Ui, cx: &mut Cx) {
    looks(ui, cx);
    when(ui, cx);
    head(ui, cx);
}

fn change(cx: &mut Cx, change: impl FnOnce(&mut Filter)) {
    let mut filter = cx.query.filter.clone();
    change(&mut filter);
    cx.act(Action::Filter(filter));
}

fn names(ui: &mut Ui, cx: &mut Cx) {
    title(ui, "Name");
    ui.spacing_mut().item_spacing.y = 0.0;
    let counts = cx.shown.facets.names;
    for (class, count) in NameClass::ALL.into_iter().zip(counts) {
        let is_on = !cx.query.filter.without.contains(&class);
        if count == 0 && is_on {
            continue;
        }
        if widgets::check(ui, class.title(), is_on, Some(count)) {
            change(cx, |filter| {
                if is_on {
                    filter.without.push(class);
                } else {
                    filter.without.retain(|other| *other != class);
                }
            });
        }
    }
    ui.spacing_mut().item_spacing.y = 6.0;
}

fn looks(ui: &mut Ui, cx: &mut Cx) {
    title(ui, "Direction");
    let mut looks = cx.query.filter.looks;
    ui.horizontal(|ui| {
        if widgets::dial(ui, "Direction", &cx.shown.facets.looks, &mut looks, 98.0) {
            change(cx, |filter| filter.looks = looks);
        }
        ui.add_space(6.0);
        let text = match looks {
            Some([from, to]) => {
                let middle = from + (to - from).rem_euclid(360.0) / 2.0;
                format!("Birds that look {}", crate::collection::direction(middle))
            }
            None => "Where the birds look. Drag around the dial to choose a direction.".into(),
        };
        ui.add(egui::Label::new(egui::RichText::new(text).font(sans(13.5)).color(PENCIL)).wrap());
    });
}

fn when(ui: &mut Ui, cx: &mut Cx) {
    title(ui, "When");
    let mut when = cx.query.filter.when;
    if widgets::calendar(ui, "When", &cx.shown.facets.when, &mut when) {
        change(cx, |filter| filter.when = when);
    }
}

fn head(ui: &mut Ui, cx: &mut Cx) {
    title(ui, "Head");
    let mut blur = cx.query.filter.blur;
    let [sharp, blurred] = sharpness::limits();
    let words = [
        (0.0, "sharp"),
        ((sharp + blurred) / 2.0, "soft"),
        ((blurred + 100.0) / 2.0, "blurred"),
    ];
    let counts = &cx.shown.facets.blur;
    // Room for half of the handle at the right edge.
    let place = Rect::from_min_size(ui.cursor().min, vec2(COLUMN - 8.0, 74.0));
    let inside = ui.scope_builder(UiBuilder::new().max_rect(place), |ui| {
        widgets::histogram(
            ui,
            "Most blur that a head may have",
            counts,
            &mut blur,
            &words,
        )
    });
    if inside.inner {
        // The two limits of the verdicts are easy to hit.
        let near = |limit: &f32| blur.is_some_and(|blur| (blur - limit).abs() < 1.5);
        let blur = [sharp, blurred].into_iter().find(near).or(blur);
        change(cx, |filter| filter.blur = blur);
    }
}
