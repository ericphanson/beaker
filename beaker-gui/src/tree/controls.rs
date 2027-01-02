use beaker_tree::{scene::Reading, Tool};
use egui::{
    pos2, vec2, Align2, Color32, CursorIcon, FontId, Pos2, Rect, RichText, ScrollArea, Sense, Ui,
    UiBuilder, WidgetInfo,
};
use serde_json::{json, Value};

use super::{Camera, Game, Pending, View};
use crate::style::{medium, sans, serif};

const PAPER: Color32 = Color32::from_rgb(250, 246, 229);
const INK: Color32 = Color32::from_rgb(31, 60, 48);
const MOSS: Color32 = Color32::from_rgb(54, 85, 62);
const LEAF: Color32 = Color32::from_rgb(225, 229, 206);
const GOLD: Color32 = Color32::from_rgb(254, 218, 144);

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

fn rect(at: Pos2, w: f32, h: f32) -> Rect {
    Rect::from_min_size(at, vec2(w, h))
}

fn button(ui: &mut Ui, area: Rect, label: &str, active: bool) -> bool {
    let r = ui
        .allocate_rect(area, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    r.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, label));
    let bg = if active {
        MOSS
    } else if r.hovered() {
        LEAF
    } else {
        PAPER
    };
    let fg = if active { PAPER } else { INK };
    ui.painter().rect_filled(area, 7., bg);
    let font = medium(if area.width() < 52. { 15. } else { 16. });
    ui.painter()
        .text(area.center(), Align2::CENTER_CENTER, label, font, fg);
    crate::widgets::focus_ring(ui, &r, area);
    r.clicked()
}

fn words(ui: &Ui, area: Rect, label: &str, font: FontId, color: Color32) {
    let p = ui.painter().with_clip_rect(area);
    let g = p.layout(label.into(), font, color, area.width());
    let top = area.center().y - g.size().y / 2.;
    p.galley(pos2(area.left(), top.max(area.top())), g, color);
}

impl Game {
    pub(super) fn draw(&mut self, ui: &mut Ui) -> bool {
        self.check_file(ui.ctx());
        let area = ui.ctx().content_rect();
        let narrow = area.width() < 650.;
        let small = area.height() < 485.;
        let header = if narrow && !small { 88. } else { 54. };
        let footer = if narrow && !small {
            150.
        } else if small {
            88.
        } else {
            108.
        };
        let field = area
            .with_min_y(area.top() + header)
            .with_max_y(area.bottom() - footer);
        let camera = self
            .player
            .camera
            .unwrap_or_else(|| self.camera(field, "fit"));
        let view = camera.view(field);
        let summary = self.world.summary(&self.cast.traits);
        self.dead = summary["dead"] == true;
        let lesson = self.lesson();
        let painter = ui.painter().with_clip_rect(field);
        let frame = self.picture();
        self.plates.draw(&painter, view, &frame, &mut self.cast);
        if !self.player.page.is_empty() {
            ui.painter()
                .rect_filled(area.with_max_y(field.top()), 0., PAPER);
            ui.painter()
                .rect_filled(area.with_min_y(field.bottom()), 0., PAPER);
            self.book(ui, area, field);
            return false;
        }
        self.map(ui, view, camera, &lesson, &summary);
        let top = area.with_max_y(field.top());
        let bottom = area.with_min_y(field.bottom());
        let exit = self.header(ui, top, &summary);
        self.footer(ui, bottom, &summary, &lesson);
        exit
    }

    fn header(&mut self, ui: &mut Ui, area: Rect, summary: &Value) -> bool {
        ui.painter().rect_filled(area, 0., PAPER);
        let wide = area.width() >= 900.;
        let two = area.height() > 60.;
        let top = if two {
            area.top() + 2.
        } else {
            area.top() + 7.
        };
        let left = area.left() + 6.;
        let right = area.right() - 6.;
        let exit = button(ui, rect(pos2(left, top), 54., 40.), "Back", false);
        if wide || two {
            words(
                ui,
                rect(pos2(left + 65., top), 176., 40.),
                "The Great Tree",
                serif(22.),
                INK,
            );
        }
        let book = if wide { "Field book" } else { "Book" };
        let width = if wide { 104. } else { 56. };
        if button(ui, rect(pos2(right - width, top), width, 40.), book, true) {
            self.action("book");
        }
        if button(
            ui,
            rect(pos2(right - width - 42., top), 38., 40.),
            "?",
            false,
        ) {
            self.action("help");
        }
        let end = if two { right } else { right - width - 48. };
        let row = if two { top + 42. } else { top };
        let play = if self.paused { "Play" } else { "Pause" };
        if button(ui, rect(pos2(end - 104., row), 60., 40.), play, false) {
            self.paused = !self.paused;
            self.save();
        }
        if button(
            ui,
            rect(pos2(end - 44., row), 44., 40.),
            &if self.at_half_speed() {
                "½×".into()
            } else {
                format!("{}×", self.speed)
            },
            false,
        ) {
            self.speed = match self.speed {
                _ if self.at_half_speed() => 1,
                1 => 3,
                3 => 8,
                _ => 1,
            };
            self.manual_speed = true;
        }
        let start = if two {
            left
        } else if wide {
            left + 258.
        } else {
            left + 62.
        };
        let available = end - 108. - start;
        let resources = format!("{} sap   ·   {} water", self.world.sap, self.world.water);
        let width = if available > 380. { 178. } else { 128. };
        let date = text(&summary["date"]);
        let time = if available > 430. {
            format!(
                "{date}   ·   {:02}:00   ·   {:?}",
                self.world.hour(),
                self.world.weather
            )
        } else {
            date.into()
        };
        if available > width + 65. {
            let at = rect(pos2(start + 5., row), available - width - 6., 40.);
            words(ui, at, &time, medium(15.), INK);
        }
        let stats = rect(pos2(end - 108. - width, row), width, 40.);
        if button(ui, stats, &resources, false) {
            self.action("tree");
        }
        exit
    }

    fn map(
        &mut self,
        ui: &mut Ui,
        view: View,
        mut camera: Camera,
        lesson: &Value,
        summary: &Value,
    ) {
        let area = view.area;
        let p = ui.painter().with_clip_rect(area);
        let response = ui.allocate_rect(area, Sense::click_and_drag());
        let grow = self.player.tool == Some(Tool::Grow);
        let cursor = if grow {
            CursorIcon::Crosshair
        } else {
            CursorIcon::Grab
        };
        let response = response.on_hover_cursor(cursor);
        if let Some(tool) = self.player.tool {
            for (x, y) in self.world.handles(tool) {
                p.circle(view.point([x, y]), 3., INK, (1.2, PAPER));
            }
        }
        let target = if self.player.message.is_empty() && self.guide {
            serde_json::from_value(lesson["target"].clone()).ok()
        } else {
            None
        };
        let pin = self
            .player
            .pin
            .or_else(|| self.player.mark.map(|i| self.world.point(i).into()))
            .or(target);
        if let Some(pin) = pin {
            let at = view.point(pin);
            p.circle_stroke(at, 18., (4., INK.gamma_multiply(0.55)));
            p.circle_stroke(at, 18., (2., GOLD));
            if let Some(Pending::Edit(input, _)) = self.player.pending {
                if grow {
                    let start = view.point(self.world.sites[input.site].wood(input.at).into());
                    p.line_segment([start, at], (5., GOLD));
                }
            } else if target.is_some() {
                if let Ok(end) = serde_json::from_value(lesson["end"].clone()) {
                    p.arrow(at, view.point(end) - at, (3., GOLD));
                }
            }
        }
        if response.drag_started() {
            self.player.dragging = ui.input(|i| i.pointer.press_origin());
        }
        if let Some(start) = self.player.dragging {
            if let Some(at) = response.interact_pointer_pos() {
                if grow {
                    p.line_segment([start, at], (3., GOLD));
                    p.circle_stroke(at, 14., (2., PAPER));
                } else {
                    let delta = response.drag_delta() / view.scale;
                    camera.x -= delta.x;
                    camera.y += delta.y;
                    self.player.camera = Some(camera);
                }
                if grow && response.drag_stopped() && area.contains(at) {
                    self.gesture(view, start, at);
                }
            }
            if !response.dragged() {
                self.player.dragging = None;
            }
        } else if response.clicked() {
            if let Some(at) = response.interact_pointer_pos() {
                self.gesture(view, at, at);
            }
        }

        let left = area.left() + 10.;
        let bottom = area.bottom() - 10.;
        if self.cast.included {
            let credit = "Birds © Eric P. Hanson";
            let box_at = rect(pos2(left, bottom - 24.), 141., 24.);
            p.rect_filled(box_at, 5., PAPER.gamma_multiply(0.9));
            p.text(
                box_at.center(),
                Align2::CENTER_CENTER,
                credit,
                medium(13.),
                INK,
            );
        }
        let x = area.right() - 136.;
        let y = bottom - 38.;
        let mut zoom = if response.hovered() {
            ui.input(|i| i.zoom_delta() * (i.smooth_scroll_delta.y * 0.003).exp())
        } else {
            1.
        };
        if button(ui, rect(pos2(x, y), 38., 38.), "−", false) {
            zoom = 0.8;
        }
        if button(ui, rect(pos2(x + 42., y), 42., 38.), "Fit", false) {
            self.player.camera = None;
        }
        if button(ui, rect(pos2(x + 88., y), 38., 38.), "+", false) {
            zoom = 1.25;
        }
        if zoom != 1. {
            let anchor = response.hover_pos().unwrap_or(area.center());
            let before = anchor - area.center();
            let span = (camera.span / zoom).clamp(170., 7200.);
            let offset = before * ((camera.span - span) / area.height());
            self.player.camera = Some(Camera {
                x: camera.x + offset.x,
                y: camera.y - offset.y,
                span,
            });
        }
        let warning = if self.failed {
            Some("Could not save your tree on this device.")
        } else {
            summary["health"].as_str()
        };
        if let Some(warning) = warning {
            let r = rect(
                pos2(left, area.top() + 8.),
                (area.width() - 20.).min(440.),
                42.,
            );
            p.rect_filled(r, 6., INK);
            words(ui, r.shrink2(vec2(8., 0.)), warning, medium(15.), GOLD);
        }
    }

    fn footer(&mut self, ui: &mut Ui, area: Rect, summary: &Value, lesson: &Value) {
        ui.painter().rect_filled(area, 0., PAPER);
        let two = area.height() > 120.;
        let row = if area.height() < 100. { 40. } else { 45. };
        let y = area.bottom() - row * if two { 2. } else { 1. } - 4.;
        let cols = if two { 4 } else { 8 };
        let width = (area.width() - 8.).min(cols as f32 * 100.);
        let w = width / cols as f32;
        let left = area.center().x - width / 2.;
        let tools = [
            ("Watch", None),
            ("Grow", Some(Tool::Grow)),
            ("Plant", Some(Tool::Plant)),
            ("Dig", Some(Tool::Dig)),
            ("Raise", Some(Tool::Raise)),
            ("Cut", Some(Tool::Cut)),
            ("Layers", None),
            ("Undo", None),
        ];
        for (i, (label, tool)) in tools.into_iter().enumerate() {
            let at = pos2(left + (i % cols) as f32 * w, y + (i / cols) as f32 * row);
            let area = rect(at, w, row).shrink(1.);
            let active = match label {
                "Layers" => !self.player.lens.is_empty(),
                "Undo" => false,
                _ => self.player.tool == tool && self.player.lens.is_empty(),
            };
            if label == "Undo" && self.world.record.is_empty() {
                ui.painter().text(
                    area.center(),
                    Align2::CENTER_CENTER,
                    label,
                    medium(16.),
                    MOSS.gamma_multiply(0.52),
                );
            } else if button(ui, area, label, active) {
                match label {
                    "Layers" => self.action("layers"),
                    "Undo" => self.ask_undo(),
                    _ => self.choose(tool),
                }
            }
        }
        let band = area.with_max_y(y - 3.);
        ui.painter().rect_filled(band, 0., INK);
        let width = band.width().min(790.);
        let band = Rect::from_center_size(band.center(), vec2(width - 16., band.height()));
        let mut message = self.player.message.clone();
        let mut action = "";
        let mut button_text = String::new();
        if let Some(pending) = &self.player.pending {
            button_text = match pending {
                Pending::Edit(_, cost) => {
                    if *cost > 0 {
                        format!("Use {cost} sap")
                    } else {
                        "Apply".into()
                    }
                }
                Pending::Undo => "Undo".into(),
                Pending::Checkpoint => "Save".into(),
                Pending::Opening(_) => "Cancel".into(),
                Pending::Import(_) => "Open".into(),
                Pending::Restart => "Start".into(),
            };
        } else if !message.is_empty() {
            button_text = "OK".into();
        } else if self.dead {
            message = "This tree has died. Undo the last change or start a new tree.".into();
            action = "help";
            button_text = "Saves".into();
        } else if let Some(warning) = summary["health"].as_str() {
            message = warning.into();
            action = "Grow";
        } else if !text(&lesson["text"]).is_empty() {
            message = text(&lesson["text"]).to_owned();
            action = text(&lesson["action"]);
        } else if !self.player.lens.is_empty() {
            let lens = &self.player.lens;
            message = format!(
                "{lens}   ·   {}",
                beaker_tree::scene::words(lens).join("   /   ")
            );
            action = "set/Clear";
            button_text = "Clear".into();
        } else {
            message = match self.player.tool {
                Some(Tool::Grow) => "Drag from a branch into the sky.",
                Some(Tool::Plant) => "Tap a branch or the shore to plant.",
                Some(Tool::Dig) => "Tap the shore to dig. Dig again to deepen a pool.",
                Some(Tool::Raise) => "Tap the shore to raise the ground.",
                Some(Tool::Cut) => "Tap a branch to cut it or a plant to clear it.",
                None => text(&summary["latest"]),
            }
            .into();
        }
        if let Some(Pending::Edit(_, cost)) = self.player.pending {
            message = message.replace(&format!(" · {cost} sap"), "");
        }
        let mut line = band;
        let h = (band.height() - 6.).min(40.);
        if !button_text.is_empty() {
            let w = if button_text.len() >= 8 { 94. } else { 62. };
            let at = pos2(line.right() - w, band.center().y - h / 2.);
            line.max.x = at.x - 8.;
            let pending = self.player.pending.is_some();
            if button(ui, rect(at, w, h), &button_text, false) {
                if pending {
                    self.confirm()
                } else {
                    self.action(action)
                }
            }
            if pending && !matches!(self.player.pending, Some(Pending::Opening(_))) {
                let cancel = rect(at - vec2(68., 0.), 64., h);
                line.max.x = cancel.left() - 5.;
                if button(ui, cancel, "Cancel", true) {
                    self.clear();
                }
            }
        } else if !action.is_empty() {
            let r = ui
                .allocate_rect(line, Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand);
            r.widget_info(|| WidgetInfo::labeled(egui::Role::Button, true, &message));
            if r.clicked() {
                self.action(action);
            }
        }
        let size = if line.width() < 310. { 14. } else { 16. };
        words(
            ui,
            line,
            &message,
            medium(size),
            if action.is_empty() { PAPER } else { GOLD },
        );
    }
}

impl Game {
    fn book(&mut self, ui: &mut Ui, area: Rect, field: Rect) {
        let p = ui.painter().clone();
        p.rect_filled(area, 0., INK.gamma_multiply(0.35));
        let size = vec2(
            (area.width() - 16.).min(460.),
            (area.height() - 16.).min(720.),
        );
        let center = if area.width() > 900. {
            pos2(area.right() - size.x * 0.5 - 20., area.center().y)
        } else {
            area.center()
        };
        let paper = Rect::from_center_size(center, size);
        let shade = ui.allocate_rect(area, Sense::click());
        if shade.clicked()
            && shade
                .interact_pointer_pos()
                .is_some_and(|at| !paper.contains(at))
        {
            self.clear();
            return;
        }
        p.rect_filled(paper, 13., PAPER);
        let key = self.player.page.clone();
        let data = match key.as_str() {
            "help" => json!({
                "title":"The Great Tree",
                "detail":"Grow a tree where birds can eat and raise young. Watch for landings, then tap a bird to learn what it needs. Each day lasts 72 seconds at normal speed.",
                "rows":[
                    {"title":"Save here","key":"checkpoint","detail":"Keep this moment separate from autosave."},
                    {"title":"Return to save","key":"restore","detail":"Replay that moment as often as you like."},
                    {"title":"Open a tree file","key":"import","detail":"Check a saved tree before replacing this one."},
                    {"title":"Save to file","key":"export","detail":"Keep a copy or take it to another device."},
                    {"title":"First spring","key":"guide","detail":if self.guide {"Hide the hints."} else {"Show the hints."}},
                    {"title":"Grow a branch","key":"Grow","detail":"Drag from living wood into the sky. Check the price before spending sap. Sunlit leaves make more."},
                    {"title":"Shape the shore","key":"Dig","detail":"Dig twice to make a fishing pool. Raise the bank to dry it out."},
                    {"title":"Look around","key":"set/Clear","detail":"Drag in Watch mode to move. Use + and − to zoom and Fit to see the tree again."},
                    {"title":"The field book","key":"book","detail":"Find visitors, read the journal and see which birds have nested."},
                    {"title":"Start a new tree","key":"restart","detail":"Replace the saved tree for these birds."}
                ]
            }),
            "layers" => json!({
                "title":"Layers","detail":"Choose a layer, then tap a spot to inspect it.",
                "rows": (["Light","Water","Food","Cover","Noise","Flights","Clear"].map(|name|
                    json!({"title":name,"key":format!("set/{name}"),"detail":beaker_tree::scene::words(name).join("   ·   ")})))
            }),
            _ if self.player.review.is_some() => {
                let (view, j, detail) = self.player.review.as_ref().unwrap();
                json!({"title":beaker_tree::date(view.frame),"detail":detail,"back":"rings",
                    "rows":j.map(|j|json!({"key":format!("bird/{j}"),"title":self.cast.traits[j].name})).into_iter().collect::<Vec<_>>()})
            }
            _ => self.world.panel(&key, &self.cast.traits),
        };
        let mut next = None;
        let inside = paper.shrink(14.);
        let top = inside.left_top();
        if button(
            ui,
            rect(pos2(inside.right() - 64., top.y), 64., 38.),
            "Close",
            true,
        ) {
            next = Some(String::new());
        }
        let back = text(&data["back"]);
        if !back.is_empty() && button(ui, rect(top, 62., 38.), "Back", false) {
            next = Some(back.to_owned());
        }
        if data["focus"] == true
            && button(
                ui,
                rect(top + vec2(68., 0.), 118., 38.),
                "Look closer",
                false,
            )
        {
            self.player.camera = Some(self.camera(field, &key.replace("mood/", "bird/")));
            next = Some(String::new());
        }
        let body = inside
            .with_min_y(top.y + 46.)
            .with_max_y(inside.bottom() - 24.);
        let mut page = ui.new_child(UiBuilder::new().max_rect(body).id_salt(&key));
        page.set_clip_rect(body);
        page.visuals_mut().override_text_color = Some(INK);
        ScrollArea::vertical()
            .auto_shrink(false)
            .show(&mut page, |ui| {
                ui.spacing_mut().item_spacing.y = 6.;
                if let Some((view, bird, _)) = &self.player.review {
                    let width = ui.available_width();
                    let (area, _) =
                        ui.allocate_exact_size(vec2(width, width * 0.75), Sense::hover());
                    let camera = view.portrait(
                        &self.cast.traits,
                        &self.cast.art,
                        area.aspect_ratio(),
                        *bird,
                    );
                    let camera: Camera = serde_json::from_value(camera).unwrap();
                    let frame =
                        view.picture(&self.cast.traits, &self.cast.art, &Default::default());
                    self.plates.draw(
                        &ui.painter_at(area),
                        camera.view(area),
                        &frame,
                        &mut self.cast,
                    );
                } else if let Some(j) = data["bird"].as_u64() {
                    let sprite = self.cast.sprite(ui.ctx(), j as usize);
                    let scale = (body.width() / sprite.texture.resolution_vec2().x)
                        .min(135. / sprite.texture.resolution_vec2().y);
                    ui.vertical_centered(|ui| {
                        ui.image((
                            sprite.texture.id(),
                            sprite.texture.resolution_vec2() * scale,
                        ));
                    });
                }
                ui.label(
                    RichText::new(text(&data["title"]))
                        .font(serif(27.))
                        .color(INK),
                );
                ui.label(
                    RichText::new(text(&data["detail"]))
                        .font(sans(17.))
                        .color(MOSS),
                );
                if key == "help" {
                    ui.add_space(6.);
                    ui.horizontal_wrapped(|ui| {
                        for (name, enabled) in
                            [("Bird calls", &mut self.calls), ("Music", &mut self.music)]
                        {
                            let state = if *enabled { "On" } else { "Off" };
                            let b = egui::Button::new(
                                RichText::new(format!("{name} · {state}"))
                                    .font(medium(17.))
                                    .color(INK),
                            )
                            .fill(if *enabled { GOLD } else { LEAF })
                            .min_size(vec2(115., 40.));
                            if ui.add(b).clicked() {
                                *enabled = !*enabled;
                            }
                        }
                    });
                    if self.has_photos {
                        let label = if self.cast.included {
                            "Use my birds"
                        } else {
                            "Use included birds"
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(label).font(medium(17.)).color(INK),
                                )
                                .fill(LEAF)
                                .min_size(vec2(160., 40.)),
                            )
                            .clicked()
                        {
                            self.switch_birds = true;
                            next = Some(String::new());
                        }
                        ui.label(
                            RichText::new("Each set of birds keeps its own tree.")
                                .font(sans(16.))
                                .color(MOSS),
                        );
                    }
                }
                if key == "book" {
                    ui.horizontal_wrapped(|ui| {
                        for (label, k) in [
                            ("Tree", "tree"),
                            ("Standing", "standing"),
                            ("Happiness", "happiness"),
                        ] {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new(label).color(INK).font(medium(16.)),
                                    )
                                    .fill(LEAF)
                                    .min_size(vec2(76., 36.)),
                                )
                                .clicked()
                            {
                                next = Some(k.into());
                            }
                        }
                    });
                }
                for row in data["rows"].as_array().into_iter().flatten() {
                    let k = text(&row["key"]);
                    ui.add_space(6.);
                    ui.separator();
                    let response = ui
                        .vertical(|ui| {
                            let title = text(&row["title"]);
                            let title = if k.is_empty() {
                                title.to_owned()
                            } else {
                                format!("{title}   ›")
                            };
                            ui.label(RichText::new(title).font(medium(18.)).color(INK));
                            if let Some(detail) = row["detail"].as_str().filter(|s| !s.is_empty()) {
                                ui.label(RichText::new(detail).font(sans(16.)).color(MOSS));
                            }
                        })
                        .response;
                    if !k.is_empty() {
                        let r = response
                            .interact(Sense::click())
                            .on_hover_cursor(CursorIcon::PointingHand);
                        r.widget_info(|| {
                            WidgetInfo::labeled(egui::Role::Button, true, text(&row["title"]))
                        });
                        if r.hovered() {
                            ui.painter()
                                .rect_filled(r.rect, 4., MOSS.gamma_multiply(0.08));
                        }
                        if r.clicked() {
                            next = Some(k.into());
                        }
                    }
                }
            });
        let credit = if self.cast.included {
            "Bird cutouts © Eric P. Hanson"
        } else {
            "Birds from your collage"
        };
        p.text(
            inside.left_bottom(),
            Align2::LEFT_BOTTOM,
            credit,
            sans(14.),
            MOSS,
        );
        if let Some(k) = next {
            if k == "import" {
                self.import_file(ui.ctx());
            } else if k == "export" {
                self.export_file();
            } else if k == "guide" {
                self.guide = !self.guide;
                if self.guide {
                    self.learned = 0;
                    self.speed = 1;
                    self.manual_speed = false;
                }
                self.clear();
                self.save();
            } else if let Some(j) = k.strip_prefix("feed/") {
                let hint = self.world.spring(
                    Reading {
                        feed: j.parse().ok(),
                        ..Default::default()
                    },
                    &self.cast.traits,
                    &self.cast.art,
                );
                self.action(text(&hint["action"]));
                self.player.message = text(&hint["text"]).to_owned();
                self.player.pin = serde_json::from_value(hint["target"].clone()).ok();
            } else {
                self.action(&k);
            }
        }
    }
}
