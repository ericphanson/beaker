//! Preview and edit the page with the credits in the save sheet.

use beaker::collage::page::Paper;
use egui::{pos2, vec2, Align2, Color32, CursorIcon, Rect, Role, Sense, Ui, WidgetInfo};

use super::collage::buttons;
use super::{choice, quiet};
use crate::collage::{Leaf, Make};
use crate::nav::Over;
use crate::settings;
use crate::style::{field, hair, hover, ink, pencil, red, sans, serif, CORNER, NAME, SMALL};
use crate::view::collages::text_field;
use crate::view::{Action, Cx, Verb};
use crate::widgets;

/// The width of the small picture of the page, and that of the large one, if there is so much room.
const USUAL: f32 = 240.0;
pub const WIDEST: f32 = 448.0;
pub const TITLE: &str = "A page with the credits";
const FIELD: f32 = 46.0;
const MIME: &str = "application/pdf";

#[derive(Default)]
pub struct Credits {
    pub leaf: Leaf,
    is_large: bool,
}

impl Credits {
    pub fn begin(&mut self) {
        self.is_large = false;
    }

    pub fn preview(&self, ui: &mut Ui, paper: Paper) -> bool {
        let size = vec2(72.0, 72.0 * paper.ratio());
        let width = ui.available_width();
        let (area, response) = ui.allocate_exact_size(vec2(width, size.y + 20.0), Sense::click());
        let painter = ui.painter();
        painter.rect_filled(
            area,
            CORNER,
            if response.hovered() { hover() } else { field() },
        );
        let page = Rect::from_min_size(area.min + vec2(12.0, 10.0), size);
        painter.rect_filled(page.expand(1.0), 0.0, hair());
        if let Some(picture) = &self.leaf.picture {
            painter.image(
                picture.id(),
                page,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let note = match (&self.leaf.problem, &self.leaf.picture) {
            (Some(_), _) => "The page couldn’t be made.",
            (_, None) => "Making the page…",
            _ => "A PDF to print and keep beside your picture.",
        };
        let room = (width - size.x - 62.0).max(1.0);
        let heading = painter.layout(TITLE.into(), serif(NAME), ink(), room);
        let words = painter.layout(note.into(), sans(SMALL), pencil(), room);
        let height = heading.size().y + 4.0 + words.size().y;
        let at = pos2(page.right() + 14.0, area.center().y - height / 2.0);
        let below = at + vec2(0.0, heading.size().y + 4.0);
        painter.galley(at, heading, ink());
        painter.galley(below, words, pencil());
        let tip = area.right_center() - vec2(14.0, 0.0);
        for y in [-5.0, 5.0] {
            painter.line_segment([tip - vec2(5.0, y), tip], egui::Stroke::new(1.6, pencil()));
        }
        widgets::focus_ring(ui, &response, area);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, TITLE));
        response.on_hover_cursor(CursorIcon::PointingHand).clicked()
    }

    /// The page. A touch makes it larger or smaller.
    fn picture(&mut self, ui: &mut Ui, paper: Paper) {
        let room = ui.available_width();
        let width = match self.is_large {
            true => room.min(WIDEST),
            false => room.min(USUAL),
        };
        let size = vec2(width, width * paper.ratio());
        let (rect, response) = ui.allocate_exact_size(vec2(room, size.y), Sense::click());
        let rect = Rect::from_center_size(rect.center(), size);
        let painter = ui.painter();
        match &self.leaf.picture {
            Some(picture) => {
                let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
                painter.image(picture.id(), rect, whole, Color32::WHITE);
            }
            None if self.leaf.problem.is_none() => {
                let middle = Align2::CENTER_CENTER;
                let text = "Making the page…";
                painter.text(rect.center(), middle, text, sans(SMALL), pencil());
            }
            None => {}
        }
        let edge = egui::Stroke::new(1.0_f32, hair());
        painter.rect_stroke(rect, 0.0, edge, egui::StrokeKind::Outside);
        widgets::focus_ring(ui, &response, rect);
        let name = match self.is_large {
            true => "Smaller",
            false => "Larger",
        };
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
        let cursor = match self.is_large {
            true => CursorIcon::ZoomOut,
            false => CursorIcon::ZoomIn,
        };
        if response.on_hover_cursor(cursor).clicked() {
            self.is_large = !self.is_large;
        }
    }
}

fn set(cx: &mut Cx, change: impl FnOnce(&mut settings::Credits)) {
    let mut settings = cx.settings.clone();
    change(&mut settings.credits);
    cx.act(Action::Set(Box::new(settings)));
}

impl Credits {
    pub fn edit(&mut self, ui: &mut Ui, cx: &mut Cx) {
        if widgets::link(ui, "Back to save options").clicked() {
            cx.act(Action::Show(Over::Collage));
        }
        ui.add_space(6.0);
        let now = cx.settings.credits.clone();
        let paper = now.paper();
        self.picture(ui, paper);
        ui.add_space(12.0);
        if let Some(problem) = &self.leaf.problem {
            quiet(ui, &format!("This does not work: {problem}"), red());
            ui.add_space(8.0);
        } else if self.leaf.pages > 1 {
            quiet(
                ui,
                &format!("The first of {} pages", self.leaf.pages),
                pencil(),
            );
            ui.add_space(8.0);
        }
        let [mut title, mut note] = self.leaf.words.clone();
        let usual = match self.leaf.title.as_str() {
            "" => "Title",
            title => title,
        };
        let is_changed = text_field(ui, "credits title", &mut title, usual, FIELD);
        ui.add_space(6.0);
        let hint = "A sentence about it";
        if text_field(ui, "credits note", &mut note, hint, FIELD) || is_changed {
            cx.act(Action::Make(Make::Words([title, note])));
        }
        if self.leaf.has_own {
            ui.add_space(6.0);
            let mut name = now.name.clone();
            if text_field(ui, "credits name", &mut name, "Who took the photos", FIELD) {
                set(cx, |credits| credits.name = name);
            }
        }
        ui.add_space(12.0);
        let chosen = usize::from(now.is_white);
        if let Some(k) = choice(ui, "", &["Tinted paper", "White"], chosen) {
            set(cx, |credits| credits.is_white = k == 1);
        }
        ui.add_space(8.0);
        let chosen = Paper::ALL.iter().position(|one| *one == paper);
        if let Some(k) = choice(ui, "", &["A4", "US Letter"], chosen.unwrap_or(0)) {
            set(cx, |credits| credits.paper = Some(Paper::ALL[k]));
        }
    }

    pub fn buttons(&self) -> Vec<Verb> {
        let Leaf {
            file,
            name,
            problem,
            ..
        } = &self.leaf;
        buttons(
            name,
            MIME,
            file.as_ref(),
            problem.is_some(),
            "Making the page…",
        )
    }
}
