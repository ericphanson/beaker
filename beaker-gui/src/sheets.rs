//! Sheets: what comes from below over the view on a phone. On a computer it stands in the middle, or below the button of a menu. Each is a module. A
//! sheet returns its title and its buttons, and draws what is between them. Closing it changes nothing, so "Done" and
//! "Close" are the same.

pub mod animation;
pub mod collage;
pub mod credits;
pub mod find;
pub mod how;
pub mod licenses;
pub mod menu;
pub mod models;
pub mod name;
pub mod rules;
pub mod save;
pub mod settings;
pub mod view;
pub mod work;

use egui::{
    pos2, vec2, Align2, Area, Color32, CornerRadius, Id, Order, Rect, Role, Sense, Stroke,
    StrokeKind, Ui, UiBuilder, WidgetInfo,
};

use crate::collection::Item;
use crate::frame::{within, Frame};
use crate::nav::Over;
use crate::style::{
    dim, field, ground, hair, ink, medium, pencil, rail, sans, serif, BODY, NAME, ROUND, SMALL,
    TITLE,
};
use crate::view::collages::library::About;
use crate::view::{Action, Cx, Verb};
use crate::widgets::{self, Button, Look, Segmented};

pub trait Sheet {
    fn title(&self, cx: &Cx) -> String;

    /// The content, between margins of 16.
    fn body(&mut self, ui: &mut Ui, cx: &mut Cx);

    /// One or two buttons, which share the width.
    fn foot(&self, _: &Cx) -> Vec<Verb> {
        Vec::new()
    }

    /// Whether it always takes all of the height, so that it does not jump while its list changes.
    fn is_tall(&self) -> bool {
        false
    }

    /// How high its content is on a phone, if that does not depend on the content. A sheet that grew there would move
    /// everything in it under the finger.
    fn fixed(&self, _width: f32) -> Option<f32> {
        None
    }

    /// The word that closes it.
    fn close(&self) -> &'static str {
        "Close"
    }
}

const HEAD: f32 = 52.0;
const FOOT: f32 = 64.0;
const MARGIN: f32 = 16.0;
/// How far to pull a sheet down to close it.
const PULL: f32 = 90.0;
const WIDE: f32 = 480.0;
/// The width of a menu below its button, and what is above its first line.
const MENU: f32 = 340.0;
const PAD: f32 = 12.0;

#[derive(Default)]
pub struct Sheets {
    about: About,
    pub animation: animation::Save,
    pub collage: collage::Save,
    pub credits: credits::Credits,
    find: find::Find,
    how: how::How,
    licenses: licenses::Licenses,
    menu: menu::Menu,
    models: models::Models,
    name: name::Names,
    rules: rules::Choosing,
    pub save: save::Save,
    pub settings: settings::Page,
    view: view::Arrange,
    work: work::Work,
    /// The sheet that is on the screen, also while it goes away.
    shown: Option<Over>,
    /// The sheet has not reached its final position yet.
    is_moving: bool,
    /// How high its content is.
    content: f32,
    /// How far a finger has pulled it down.
    pulled: f32,
}

impl Sheets {
    fn sheet(&mut self, over: Over) -> Option<&mut dyn Sheet> {
        Some(match over {
            Over::About(_) => &mut self.about,
            Over::Animation => &mut self.animation,
            Over::Collage => &mut self.collage,
            Over::Credits => &mut self.credits,
            Over::Find => &mut self.find,
            Over::How => &mut self.how,
            Over::Licenses => &mut self.licenses,
            Over::Menu => &mut self.menu,
            Over::Models => &mut self.models,
            Over::Name => &mut self.name,
            Over::Rules => &mut self.rules,
            Over::Save => &mut self.save,
            Over::Settings => &mut self.settings,
            Over::View => &mut self.view,
            Over::Work => &mut self.work,
            Over::Filter | Over::Tree => return None,
        })
    }

    /// A tap can open or close a sheet after the frame has already been drawn.
    pub fn needs_frame(&self, over: Option<Over>) -> bool {
        over != Some(Over::Tree)
            && (self.is_moving || self.shown != over.filter(|over| *over != Over::Filter))
    }

    /// Shows the sheet that is open, over everything in `area`. `all` is what the view in front shows, for saving.
    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect, all: &[Item]) {
        let open = cx.nav.over.filter(|over| *over != Over::Filter);
        if open.is_some() && open != self.shown {
            // Going from one sheet to another starts at its top, but it does not come from below again.
            (self.shown, self.pulled) = (open, 0.0);
            match open {
                Some(Over::Find) => self.find = find::Find::default(),
                Some(Over::Credits) => self.credits.begin(),
                Some(Over::Name) => self.name = name::Names::default(),
                Some(Over::Save) => self.save.begin(cx),
                Some(Over::Settings) => self.settings.begin(),
                _ => {}
            }
        }
        if open == Some(Over::Save) {
            self.save.items = all.to_vec();
        }
        let id = Id::unique("sheet");
        let there = ui
            .ctx()
            .animate_bool_with_time_and_easing(id, open.is_some(), 0.24, ease);
        self.is_moving = there != f32::from(open.is_some());
        let Some(over) = self.shown.filter(|_| there > 0.0 || open.is_some()) else {
            self.shown = None;
            return;
        };
        let (before, content, pulled) = (cx.actions.len(), self.content, self.pulled);
        let Some(sheet) = self.sheet(over) else {
            return;
        };
        let screen = ui.ctx().viewport_rect();
        let is_desk = cx.frame == Frame::Desk;
        let foot = sheet.foot(cx);
        let foot_height = if foot.is_empty() { 0.0 } else { FOOT };
        let button = button_of(ui, over).filter(|_| is_desk);
        let most = area.height() - if is_desk { 96.0 } else { 36.0 };
        let head = if button.is_some() { PAD } else { HEAD };
        let left = if cx.frame == Frame::Side { 78.0 } else { 0.0 };
        let width = (area.width() - left).min(620.0);
        let fixed = sheet.fixed(width - 2.0 * MARGIN).filter(|_| !is_desk);
        let wanted = match fixed {
            Some(content) => head + content + FOOT,
            None => head + content + foot_height,
        };
        let height = if sheet.is_tall() {
            most
        } else {
            wanted.min(most)
        };
        let rect = if let Some(button) = button {
            // Below its button, or as near to it as there is room.
            let end = area.shrink(12.0).max - vec2(MENU, height);
            let min = button.left_bottom() + vec2(0.0, 4.0);
            Rect::from_min_size(min.min(end), vec2(MENU, height))
        } else if is_desk {
            let rise = (1.0 - there) * 40.0;
            Rect::from_center_size(area.center() + vec2(0.0, rise), vec2(WIDE, height))
        } else {
            let down = (1.0 - there) * height + pulled;
            let min = pos2(area.left() + left, area.bottom() - height + down);
            Rect::from_min_size(min, vec2(width, height))
        };
        let mut results = (content, pulled, false);
        let response = Area::new(id)
            .order(Order::Foreground)
            .fixed_pos(screen.min)
            .constrain(false)
            .show(ui.ctx(), |ui| {
                ui.set_clip_rect(screen);
                let (_, behind) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                if button.is_some() {
                    ui.multiply_opacity(there);
                } else {
                    // Photos that beaker works on stay clear behind what it says about them.
                    // And what a sheet changes in a list can be seen while it changes.
                    let share = match over {
                        Over::View | Over::Rules => 0.0,
                        Over::Models | Over::Work => 0.3,
                        _ => 1.0,
                    };
                    let dim = dim().gamma_multiply(share * there);
                    ui.painter().rect_filled(screen, 0.0, dim);
                }
                if behind.clicked() {
                    results.2 = true;
                }
                // It takes the touches, and a finger that pulls at its top pulls all of it.
                let place = Rect::from_min_max(
                    rect.min,
                    pos2(
                        rect.right(),
                        if is_desk {
                            rect.bottom()
                        } else {
                            screen.bottom()
                        },
                    ),
                );
                ui.interact(place, id.with("ground"), Sense::click_and_drag());
                let round = if is_desk {
                    CornerRadius::same(ROUND)
                } else {
                    CornerRadius {
                        nw: ROUND,
                        ne: ROUND,
                        ..CornerRadius::ZERO
                    }
                };
                ui.painter().rect_filled(place, round, ground());
                if button.is_some() {
                    let line = Stroke::new(1.0_f32, rail());
                    let outside = StrokeKind::Outside;
                    ui.painter().rect_stroke(place, round, line, outside);
                }
                let head = rect.with_max_y(rect.top() + head);
                results = body(ui, cx, sheet, [rect, head], foot, results, open.is_some());
            })
            .response;
        ui.ctx()
            .memory_mut(|memory| memory.set_modal_layer(response.layer_id));
        (self.content, self.pulled) = (results.0, results.1);
        if open.is_none() {
            // While it goes away, nothing in it works.
            cx.actions.truncate(before);
            ui.ctx().request_repaint();
        } else if results.2 {
            cx.act(Action::Close);
        }
        if open.is_some() && results.0 != content {
            self.is_moving = true;
            ui.ctx().request_repaint();
        }
    }
}

/// Notes where the button of a menu is. On a computer the menu opens below it.
pub fn note_button(ui: &Ui, over: Over, rect: Rect) {
    ui.data_mut(|data| data.insert_temp(Id::unique(("button", over)), rect));
}

fn button_of(ui: &Ui, over: Over) -> Option<Rect> {
    ui.data(|data| data.get_temp(Id::unique(("button", over))))
}

fn ease(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(3)
}

/// Returns how high the content is, how far it is pulled, and whether to close it.
fn body(
    ui: &mut Ui,
    cx: &mut Cx,
    sheet: &mut dyn Sheet,
    [rect, head]: [Rect; 2],
    foot: Vec<Verb>,
    (_, mut pulled, mut is_over): (f32, f32, bool),
    is_open: bool,
) -> (f32, f32, bool) {
    let is_desk = cx.frame == Frame::Desk;
    if !is_desk {
        let pull = ui.interact(head, ui.scope_id().with("pull"), Sense::drag());
        if pull.dragged() {
            pulled = (pulled + pull.drag_delta().y).max(0.0);
        } else if pulled > 0.0 {
            // A quick pull closes it, too.
            let speed = ui.input(|input| input.pointer.velocity().y);
            is_over |= pulled > PULL || pulled > 12.0 && speed > 500.0;
            pulled = if is_open && !is_over {
                // It springs back.
                ui.ctx().request_repaint();
                (pulled * 0.7 - 1.0).max(0.0)
            } else {
                pulled
            };
        }
        let grip = Rect::from_center_size(pos2(rect.center().x, rect.top() + 6.0), vec2(36.0, 4.0));
        ui.painter().rect_filled(grip, 2.0, rail());
    }
    let title = sheet.title(cx);
    is_over |= ui.input(|input| input.key_pressed(egui::Key::Escape));
    // A menu below its button needs no title.
    if head.height() > PAD + 1.0 {
        is_over |= title_line(ui, sheet, &title, head);
    }

    let foot_height = if foot.is_empty() { 0.0 } else { FOOT };
    let middle = Rect::from_min_max(
        pos2(rect.left(), head.bottom()),
        pos2(rect.right(), rect.bottom() - foot_height),
    );
    // The title may change while the sheet is open.
    let name = format!("{:?}", cx.nav.over);
    let content = within(ui, middle, "sheet body", |ui| {
        widgets::scroll(ui, &name, None, true, |ui, _| {
            let margin = egui::Margin {
                left: MARGIN as i8,
                right: MARGIN as i8,
                top: 0,
                bottom: 16,
            };
            egui::Frame::NONE.inner_margin(margin).show(ui, |ui| {
                ui.set_width(rect.width() - 2.0 * MARGIN);
                ui.spacing_mut().item_spacing.y = 0.0;
                sheet.body(ui, cx);
            });
        })
    });
    if !foot.is_empty() {
        let foot_rect = rect.with_min_y(rect.bottom() - FOOT);
        widgets::line(
            ui.painter(),
            rect.left(),
            rect.right(),
            foot_rect.top(),
            hair(),
        );
        let inner = foot_rect.shrink2(vec2(12.0, 9.0));
        within(ui, inner.expand(3.0), "foot", |ui| {
            ui.scope_builder(UiBuilder::new().max_rect(inner), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let wide = (inner.width() - 8.0 * (foot.len() - 1) as f32) / foot.len() as f32;
                    for verb in foot {
                        let Verb::Do {
                            text, act, look, ..
                        } = verb
                        else {
                            continue;
                        };
                        let button = Button::new(&text).look(look).font(medium(BODY));
                        let response = button.height(46.0).wide(Some(wide)).show(ui);
                        let is_free = ui.memory(|memory| memory.focused().is_none());
                        let is_pressed = look == Look::Main
                            && is_free
                            && ui.input(|input| input.key_pressed(egui::Key::Enter));
                        if response.clicked() || is_pressed {
                            cx.act(act);
                        }
                    }
                });
            });
        });
    }
    (content, pulled, is_over)
}

/// Returns whether to close it.
fn title_line(ui: &mut Ui, sheet: &dyn Sheet, title: &str, head: Rect) -> bool {
    let room = head.width() - 100.0;
    let title_shown = widgets::elided(ui.painter(), title, serif(TITLE), ink(), room);
    let y = head.center().y + 3.0;
    let at = pos2(head.left() + MARGIN, y - title_shown.size().y / 2.0);
    let place = Rect::from_min_size(at, title_shown.size());
    ui.painter().galley(at, title_shown, ink());
    widgets::painted_title(ui, place, ui.scope_id().with("title"), title);
    let close = Rect::from_min_max(pos2(head.right() - 80.0, head.top() + 6.0), head.max);
    let response = ui.interact(close, ui.scope_id().with("close"), Sense::click());
    let at = pos2(head.right() - MARGIN, y);
    ui.painter()
        .text(at, Align2::RIGHT_CENTER, sheet.close(), medium(BODY), ink());
    widgets::focus_ring(ui, &response, close.shrink(5.0));
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, sheet.close()));
    response.clicked()
}

/// What is at the right end of a line.
pub enum End<'a> {
    Nothing,
    Text(&'a str),
    /// A box with a check mark, or without one.
    Check(bool),
}

/// A line in a sheet: a title, a second line, and something at the right. Returns whether it was touched.
pub fn line(ui: &mut Ui, title: &str, note: &str, end: End) -> bool {
    line_with(ui, title, note, end, 0.0, |_, _| {})
}

/// A line with a picture at the left, `side` wide and high.
pub fn line_with(
    ui: &mut Ui,
    title: &str,
    note: &str,
    end: End,
    side: f32,
    picture: impl FnOnce(&mut Ui, Rect),
) -> bool {
    let width = ui.available_width();
    let right = match end {
        End::Check(_) => 34.0,
        End::Text(_) => 74.0,
        End::Nothing => 0.0,
    };
    let lead = if side > 0.0 { side + 10.0 } else { 0.0 };
    let painter = ui.painter().clone();
    let room = width - lead - right;
    let title_shown = widgets::elided(&painter, title, medium(BODY), ink(), room);
    let note_shown = (!note.is_empty())
        .then(|| widgets::lines(&painter, note, sans(SMALL), pencil(), room, 5, Some(18.0)));
    let own = title_shown.size().y + note_shown.as_ref().map_or(0.0, |note| note.size().y);
    let height = (own + 18.0).max(50.0).max(side + 10.0);
    let (rect, response) = ui.allocate_exact_size(vec2(width, height), Sense::click());
    if response.hovered() {
        painter.rect_filled(rect.expand2(vec2(8.0, 0.0)), 0.0, field());
    }
    widgets::line(
        &painter,
        rect.left(),
        rect.right(),
        rect.bottom() - 1.0,
        hair(),
    );
    let mut at = pos2(rect.left() + lead, rect.center().y - own / 2.0);
    let down = title_shown.size().y;
    painter.galley(at, title_shown, ink());
    at.y += down;
    if let Some(note) = note_shown {
        painter.galley(at, note, pencil());
    }
    let middle = rect.center().y;
    match end {
        End::Nothing => {}
        End::Text(text) => {
            let at = pos2(rect.right(), middle);
            painter.text(at, Align2::RIGHT_CENTER, text, sans(BODY), pencil());
        }
        End::Check(is_on) => {
            let place = Rect::from_center_size(pos2(rect.right() - 11.0, middle), vec2(18.0, 18.0));
            widgets::check_box(&painter, place, is_on);
        }
    }
    if side > 0.0 {
        let min = pos2(rect.left(), middle - side / 2.0);
        picture(ui, Rect::from_min_size(min, vec2(side, side)));
    }
    widgets::focus_ring(ui, &response, rect);
    response.widget_info(|| match end {
        End::Check(is_on) => WidgetInfo::selected(Role::CheckBox, true, is_on, title),
        _ => WidgetInfo::labeled(Role::Button, true, title),
    });
    response.clicked()
}

/// Text that explains.
pub fn say(ui: &mut Ui, text: &str) {
    let text = egui::RichText::new(text).font(sans(BODY)).color(ink());
    ui.add(egui::Label::new(text.line_height(Some(22.0))).wrap());
    ui.add_space(10.0);
}

pub fn quiet(ui: &mut Ui, text: &str, color: Color32) {
    let text = egui::RichText::new(text).font(sans(SMALL)).color(color);
    ui.add(egui::Label::new(text.line_height(Some(19.0))).wrap());
}

/// A title within a sheet.
pub fn section(ui: &mut Ui, title: &str) {
    ui.add_space(18.0);
    ui.label(egui::RichText::new(title).font(serif(NAME)));
    ui.add_space(3.0);
    let (left, right) = (ui.max_rect().left(), ui.max_rect().right());
    widgets::line(ui.painter(), left, right, ui.cursor().top(), hair());
}

/// One of a few choices, as wide as the sheet. Returns the one that was touched, if it is another one.
pub fn choice(ui: &mut Ui, title: &str, of: &[&str], chosen: usize) -> Option<usize> {
    if !title.is_empty() {
        ui.add_space(12.0);
        ui.label(egui::RichText::new(title).font(crate::style::bold(SMALL)));
        ui.add_space(4.0);
    }
    let width = ui.available_width();
    let choice = Segmented::new(of, chosen).height(44.0);
    choice.fill(width).show(ui).filter(|k| *k != chosen)
}

/// How far something is, with the numbers at the right.
pub fn bar(ui: &mut Ui, text: &str, numbers: &str, share: f32) {
    fact(ui, text, numbers);
    let response = crate::frame::progress(ui, share);
    let percent = f64::from(100.0 * share).round();
    response.widget_info(|| {
        let info = WidgetInfo::labeled(Role::ProgressIndicator, true, text);
        WidgetInfo {
            value: Some(percent),
            ..info
        }
    });
    ui.add_space(4.0);
}

/// Something that nobody can touch, and a number.
pub fn fact(ui: &mut Ui, text: &str, number: &str) {
    ui.add_space(8.0);
    let [text, number] = [text, number].map(|text| egui::RichText::new(text).font(sans(BODY)));
    crate::view::ends(ui, text, number.color(pencil()));
    ui.add_space(4.0);
}

/// The button in the foot that does what the sheet is for.
pub fn main(text: impl Into<String>, act: Action) -> Verb {
    Verb::new(text, act).look(Look::Main)
}
