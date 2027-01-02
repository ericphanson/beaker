//! Games shows the habitat as it was left. For a new tree, illustrate a visit
//! on a copy. Browsing the tab never advances a season or writes a save.
use beaker_tree::scene::Options;
use egui::{pos2, vec2, Rect, RichText, ScrollArea, Ui, UiBuilder};

use super::{Game, Tree};
use crate::{
    collection::Item,
    nav::Over,
    style::{ink, medium, pencil, sans, serif, BODY, SMALL},
    view::{Action, Aside, Cx, Title, Verb, View},
    widgets::{Button, Icon, Look},
};

pub(super) fn preparing(ui: &mut Ui, cx: &mut Cx, back: bool) {
    ui.vertical_centered(|ui| {
        ui.add_space(ui.available_height() * 0.32);
        ui.label(RichText::new("The Great Tree").font(serif(30.)));
        ui.spinner();
        ui.label(
            cx.status
                .short()
                .unwrap_or_else(|| "Preparing your cutouts…".to_owned()),
        );
        if back && Button::new("Back").show(ui).clicked() {
            cx.act(Action::Close);
        }
    });
}

impl View for Tree {
    fn title(&self, _: &Cx) -> Title {
        Title {
            text: "Games".into(),
            note: String::new(),
            aside: Aside::Nothing,
        }
    }
    fn all(&self, _: &Cx) -> Vec<Item> {
        Vec::new()
    }
    fn verbs(&self, _: &Cx) -> Vec<Verb> {
        Vec::new()
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(game) = self.game.as_mut() else {
            return preparing(ui, cx, false);
        };
        let area = ui.available_rect_before_wrap();
        let wide = area.width() >= 680.;
        let margin = cx.frame.margin();
        let w = (area.width() - margin * 2.).clamp(1., 1150.);
        let h = if wide {
            (area.height() - margin * 2.).clamp(290., 620.)
        } else {
            (w * 0.86).min(area.height() * 0.5).max(170.)
        };
        let column = if wide {
            (w * 0.37).clamp(258., 388.)
        } else {
            w
        };
        let gap = if wide { (w * 0.045).min(60.) } else { 0. };
        let picture = if wide { w - gap - column } else { w };
        let top = if wide {
            ((area.height() - h) * 0.45).max(8.)
        } else {
            10.
        };
        let left = area.center().x - w * 0.5;
        let mut switch = false;
        ScrollArea::vertical()
            .id_salt("games")
            .auto_shrink(false)
            .show(ui, |ui| {
                let y = ui.cursor().min.y + top;
                let rect = Rect::from_min_size(pos2(left, y), vec2(picture, h));
                let started = game.world.frame > 0 || !game.world.record.is_empty();
                let world = if started {
                    &game.world
                } else {
                    self.preview.get_or_insert_with(|| {
                        let mut sample = game.world.clone();
                        sample.advance(425, &game.cast.traits);
                        sample
                    })
                };
                let view = game.camera(rect, "fit").view(rect);
                let scene = world.picture(&game.cast.traits, &game.cast.art, &Options::default());
                game.plates
                    .draw(&ui.painter_at(rect), view, &scene, &mut game.cast);
                let at = if wide {
                    pos2(rect.right() + gap, y + (h - 290.).max(0.) * 0.45)
                } else {
                    pos2(left, rect.bottom() + 16.)
                };
                let words = Rect::from_min_size(at, vec2(column, 258.));
                ui.scope_builder(UiBuilder::new().max_rect(words), |ui| {
                    switch = entry(ui, cx, game, started, wide);
                });
                ui.advance_cursor_after_rect(rect.expand2(vec2(0., 8.)));
            });
        if switch {
            self.switch()
        }
    }
}

fn entry(ui: &mut Ui, cx: &mut Cx, game: &Game, started: bool, wide: bool) -> bool {
    ui.set_width(ui.available_width());
    ui.spacing_mut().item_spacing.y = 6.;
    ui.label(
        RichText::new("The Great Tree")
            .font(serif(if wide { 36. } else { 30. }))
            .color(ink()),
    );
    let story = if started {
        let visitors = game
            .world
            .birds
            .iter()
            .filter(|b| b.first.is_some())
            .count();
        let nests = game.world.birds.iter().filter(|b| b.home.is_some()).count();
        format!(
            "{} · {} · {}",
            beaker_tree::date(game.world.frame),
            beaker::count(visitors, "visitor"),
            beaker::count(nests, "nest")
        )
    } else {
        "Grow branches, dig pools and plant food. Watch who comes to feed and who stays to nest."
            .into()
    };
    ui.label(RichText::new(story).font(sans(BODY)).color(ink()));
    ui.add_space(8.);
    let (label, name) = if started {
        ("Continue", "Continue The Great Tree")
    } else {
        ("Play", "Play The Great Tree")
    };
    if Button::new(label)
        .name(name)
        .look(Look::Main)
        .icon(Some(Icon::Play))
        .font(medium(BODY))
        .height(46.)
        .wide(Some(148.))
        .show(ui)
        .clicked()
    {
        cx.act(Action::Show(Over::Tree));
    }
    ui.add_space(10.);
    let birds = if game.cast.included {
        "Included birds © Eric P. Hanson".to_owned()
    } else {
        format!(
            "{} from your photos",
            beaker::count(game.cast.traits.len(), "bird")
        )
    };
    ui.label(RichText::new(birds).font(medium(BODY)).color(pencil()));
    if game.has_photos {
        let label = if game.cast.included {
            "Use my birds"
        } else {
            "Use included birds"
        };
        let switch = Button::new(label).height(40.).show(ui).clicked();
        ui.label(
            RichText::new("Each set of birds keeps its own tree.")
                .font(sans(SMALL))
                .color(pencil()),
        );
        return switch;
    }
    ui.label(
        RichText::new("Add bird photos to play with your own birds.")
            .font(sans(SMALL))
            .color(pencil()),
    );
    false
}
