//! Choosing the birds of a collage. This is not selecting photos: people compare the photos of one bird, look which of them
//! show all of it, and see the collage meanwhile. So there are close-ups of all birds beside the collage, and one touch puts
//! a bird in or takes it out. For a bird in the collage, the other photos of it are offered.

use std::collections::BTreeSet;

use egui::scroll_area::ScrollBarVisibility;
use egui::{
    pos2, vec2, Align, Align2, Color32, Id, Mesh, Rect, Role, ScrollArea, Sense, Ui, UiBuilder,
    WidgetInfo,
};

use super::cast::{best_first, is_at_edge};
use super::panels::row;
use super::Collages;
use crate::collage::Source;
use crate::collection::{around, Group, Item, Query};
use crate::frame::Frame;
use crate::style::{field, hair, ink, paper, pencil, sans, serif, BODY, SMALL};
use crate::view::{Action, Cx, Tab, Tone};
use crate::widgets::{self, columns, Button, Did, Grid, Tile, Tiles};

/// The space between tiles, and the room for a name of two lines below them.
const GAP: f32 = 8.0;
const NAMES: f32 = 48.0;
/// How high a line of a name is.
const LINE: f32 = 18.0;
/// On a phone, the collage above the birds has this share of the height.
const SHARE: f32 = 0.38;
/// Room for the three ways to begin, below each other.
const WAYS: [f32; 2] = [176.0, 148.0];
/// The side of the other photos of a bird, on a computer and on a phone. There, the last one that fits is cut off, so that
/// people see that there are more.
const TILE: [f32; 2] = [84.0, 96.0];

/// All birds of the photos that are shown.
#[derive(Default)]
pub struct Chooser {
    grid: Grid,
    /// For which photos the list was made.
    seen: Option<(u64, Query)>,
    /// Those of a species follow each other, best first.
    items: Vec<Item>,
    /// For each bird, its position among those of its species, and how many there are.
    places: Vec<[usize; 2]>,
    /// For the index.
    groups: Vec<Group>,
    /// A bird to scroll to.
    pub goal: Option<Item>,
    /// The bird whose other photos are shown.
    held: Option<u32>,
}

impl Chooser {
    fn look(&mut self, cx: &Cx) {
        let now = (cx.collection.version(), cx.query.clone());
        if self.seen.as_ref() == Some(&now) {
            return;
        }
        (self.items, self.places) = (Vec::new(), Vec::new());
        let mut starts = Vec::new();
        for kind in &cx.shown.kinds {
            starts.push(self.items.len());
            let birds = best_first(cx.collection, kind.items.clone());
            self.places
                .extend((0..birds.len()).map(|k| [k, birds.len()]));
            self.items.extend(birds);
        }
        starts.push(self.items.len());
        let groups = cx.shown.kind_groups.iter().map(|group| Group {
            start: starts[group.start],
            len: starts[group.start + group.len] - starts[group.start],
            ..group.clone()
        });
        self.groups = groups.collect();
        self.seen = Some(now);
    }
}

impl Collages {
    /// The page: the collage, and beside or below it all birds.
    pub fn choose_birds(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect) {
        self.chooser.look(cx);
        let margin = cx.frame.margin();
        let list = match cx.frame {
            Frame::Hand => {
                let width = area.width() - 2.0 * margin - WAYS[0] - 12.0;
                let [across, down] = self.format(cx.frame).size(self.screen);
                let high = (width * down as f32 / across as f32).min(SHARE * area.height());
                let top = area.with_max_y(area.top() + high.max(WAYS[1]) + 12.0);
                // Without room for both, the birds are more important.
                if area.height() < 2.2 * WAYS[1] {
                    area
                } else {
                    let inner = top.shrink2(vec2(margin, 6.0));
                    let ways = inner.with_min_x(inner.right() - WAYS[0]);
                    let canvas = inner.with_max_x(ways.left() - 12.0);
                    let canvas = self.small_canvas(ui, cx, canvas, Align2::LEFT_CENTER);
                    self.ways_at(ui, ways.with_min_x(canvas.right() + 12.0));
                    widgets::line(
                        ui.painter(),
                        area.left(),
                        area.right(),
                        top.bottom(),
                        hair(),
                    );
                    area.with_min_y(top.bottom() + 1.0)
                }
            }
            Frame::Side => {
                let list = area.with_min_x(area.left() + 0.42 * area.width());
                let left = area.with_max_x(list.left()).shrink2(vec2(margin, 0.0));
                let ways = left.with_min_y(left.bottom() - WAYS[1] - 6.0);
                let canvas = left.with_max_y(ways.top() - 6.0);
                self.small_canvas(ui, cx, canvas, Align2::CENTER_CENTER);
                self.ways_at(ui, ways);
                list
            }
            Frame::Desk => {
                let wide = (0.46 * area.width()).clamp(360.0, 640.0);
                let list = area.with_min_x(area.right() - wide);
                let left = area.with_max_x(list.left());
                let canvas = left
                    .shrink2(vec2(margin, 8.0))
                    .with_max_x(left.right() - 12.0);
                self.small_canvas(ui, cx, canvas, Align2::CENTER_CENTER);
                list
            }
        };
        let has_ways = list == area || cx.frame.is_desk();
        self.all_birds(ui, cx, list, has_ways);
    }

    /// The collage as it will be, in as much of `area` as it needs. Returns where it is.
    fn small_canvas(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect, align: Align2) -> Rect {
        let [width, height] = self.format(cx.frame).size(self.screen);
        let size = vec2(width as f32, height as f32);
        let scale = (area.size() / size).min_elem().max(0.01);
        let canvas = align.align_size_within_rect(size * scale, area);
        if self.list().is_empty() {
            let painter = ui.painter();
            painter.rect_filled(canvas, 0.0, paper());
            let edge = egui::Stroke::new(1.0_f32, hair());
            painter.rect_stroke(canvas, 0.0, edge, egui::StrokeKind::Outside);
            let (font, middle) = (sans(BODY), Align2::CENTER_CENTER);
            painter.text(canvas.center(), middle, "No birds yet", font, pencil());
            let response = ui.interact(canvas, ui.scope_id().with("no birds"), Sense::hover());
            response.widget_info(|| WidgetInfo::labeled(Role::Label, true, "No birds yet"));
            return canvas;
        }
        self.canvas(ui, cx, canvas);
        self.order(ui, cx.collection, canvas);
        canvas
    }

    /// The ways to begin below each other, in the middle of `area`.
    fn ways_at(&mut self, ui: &mut Ui, area: Rect) {
        let builder = UiBuilder::new().max_rect(area).id_salt("ways");
        let chosen = ui.scope_builder(builder, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            ui.add_space((area.height() - WAYS[1]) / 2.0);
            self.ways(ui, Some(area.width()))
        });
        if let Some(source) = chosen.inner {
            self.choose(source, BTreeSet::new());
        }
    }

    /// The buttons that let beaker choose, or nobody. Returns the one that was touched.
    fn ways(&self, ui: &mut Ui, wide: Option<f32>) -> Option<Source> {
        let is_theirs = self.choice.seats.is_none();
        let has_none = self.list().is_empty();
        let ways = [
            (
                "One of each species",
                Source::Species,
                is_theirs && self.cast.by != Source::Series,
            ),
            (
                "One of each series",
                Source::Series,
                is_theirs && self.cast.by == Source::Series,
            ),
            ("None", Source::Nobody, has_none),
        ];
        let mut chosen = None;
        for (text, source, is_on) in ways {
            let way = Button::new(text).on(is_on).wide(wide).font(sans(BODY));
            if way.height(widgets::touch_height(ui)).show(ui).clicked() && !is_on {
                chosen = Some(source);
            }
        }
        chosen
    }

    /// Close-ups of all birds. Those in the collage are marked.
    fn all_birds(&mut self, ui: &mut Ui, cx: &mut Cx, area: Rect, has_ways: bool) {
        let least = |width: f32| match cx.frame {
            Frame::Desk => 118.0 * cx.settings.size.scale(),
            _ => {
                let columns = 2.0 + cx.settings.size as usize as f32;
                (width + GAP) / columns - GAP - 0.1
            }
        };
        let count = self.chooser.items.len();
        let has_index = self.chooser.groups.len() > 1;
        let (grid, layout, index) = crate::view::tiles_of(area, cx, has_index, |width| {
            columns(count, width, least(width), GAP, 1.0, 2.0, NAMES)
        });
        let seats = self.seats();
        let left_out = self.left_out(&seats);
        let is_out = |bird: u32| left_out.iter().any(|(other, _)| *other == bird);
        let there = seats.iter().filter(|seat| !is_out(seat.bird));
        let there = BTreeSet::from_iter(there.map(|seat| self.cast.item(seat.bird)));
        let mut chooser = std::mem::take(&mut self.chooser);
        let (items, places) = (&chooser.items, &chooser.places);
        let is_in = |k: usize| there.contains(&items[k]);
        let collection = cx.collection;
        let note = |k: usize| {
            let number = self.cast.known(items[k]);
            let left_out = left_out.iter().find(|(bird, _)| Some(*bird) == number);
            let known = number.and_then(|number| self.cast.flaw(number));
            let is_at_edge = || is_at_edge(collection, items[k]).then_some("At the edge");
            left_out.map(|(_, why)| *why).or(known).or_else(is_at_edge)
        };
        let name = |k: usize| {
            let [place, all] = places[k];
            let title = title(collection, items[k]);
            let note = note(k).map_or(String::new(), |note| format!(", {}", note.to_lowercase()));
            format!("{title}, {} of {all}{note}", place + 1)
        };
        if let Some(goal) = chooser.goal.take() {
            if let Some(k) = items.iter().position(|item| *item == goal) {
                chooser.grid.go_to(k, &layout);
            }
        }
        let mut way = None;
        let was_selecting = std::mem::replace(&mut cx.is_selecting, true);
        let did = ui.scope_builder(UiBuilder::new().max_rect(grid), |ui| {
            ui.set_clip_rect(area.intersect(ui.clip_rect()));
            let tiles = Tiles {
                key: &|k| k,
                is_selected: &is_in,
                name: &name,
            };
            let paint = |ui: &mut Ui, cx: &mut Cx, tile: Tile| {
                let k = tile.index;
                let (item, note) = (items[k], note(k));
                cx.paint(ui, tile.rect, item.photo, part_of(collection, item));
                let is_first = places[k][0] == 0 || layout.cells[k].rect.left() == 0.0;
                if is_first {
                    // The name has as much room as the birds in this row that have it.
                    let top = layout.cells[k].rect.top();
                    let is_same = |other: &usize| {
                        places[*other][0] > 0 && layout.cells[*other].rect.top() == top
                    };
                    let count = 1 + (k + 1..items.len()).take_while(is_same).count();
                    let width = count as f32 * (tile.rect.width() + GAP) - GAP;
                    let rows = 1 + usize::from(count == 1 && note.is_none());
                    let text = title(collection, item);
                    let (font, painter) = (serif(BODY), ui.painter());
                    let text = widgets::lines(painter, &text, font, ink(), width, rows, Some(LINE));
                    painter.galley(tile.rect.left_bottom() + vec2(0.0, 5.0), text, ink());
                }
                if let Some(note) = note {
                    let (font, width) = (sans(SMALL), tile.rect.width());
                    let note = widgets::elided(ui.painter(), note, font, pencil(), width);
                    let at = tile.rect.left_bottom() + vec2(0.0, 5.0 + LINE);
                    ui.painter().galley(at, note, pencil());
                }
            };
            let head = |ui: &mut Ui, cx: &mut Cx| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.add_space(4.0);
                if has_ways {
                    row(ui, "ways", cx, 6.0, |ui, _| way = self.ways(ui, None));
                    ui.add_space(12.0);
                }
                crate::view::heading(ui, cx);
                if count == 0 {
                    super::quiet(ui, "No bird matches the filters.");
                }
            };
            let id = Id::unique("all birds");
            chooser.grid.show(ui, cx, &layout, id, &tiles, head, paint)
        });
        cx.is_selecting = was_selecting;
        if let Some(index) = index {
            chooser.grid.index(ui, index, &chooser.groups, &layout);
        }
        let (into, out) = match did.inner {
            Some(Did::Open(k) | Did::Toggle(k)) if is_in(k) => (vec![], vec![k]),
            Some(Did::Open(k) | Did::Toggle(k) | Did::Hold(k)) => (vec![k], vec![]),
            Some(Did::Select(all)) => (all, vec![]),
            Some(Did::Unselect(all)) => (vec![], all),
            None => (vec![], vec![]),
        };
        let into = Vec::from_iter(into.into_iter().filter(|k| !is_in(*k)));
        let [into, out] = [into, out].map(|all| {
            let numbers = all.into_iter().map(|k| self.cast.number(items[k]));
            Vec::from_iter(numbers)
        });
        self.chooser = chooser;
        if !into.is_empty() {
            self.put_in(into);
        }
        self.take_out(out);
        if let Some(source) = way {
            self.choose(source, BTreeSet::new());
        }
    }

    /// The photos that show the same bird as the one that is held, without those that have a place of their own.
    fn others(&self, cx: &Cx) -> Option<(Item, Vec<Item>)> {
        let held = self.cast.item(self.held_seat()?.bird);
        let seats = self.seats();
        let there = BTreeSet::from_iter(seats.iter().map(|seat| self.cast.item(seat.bird)));
        let mut others = self.cast.others(cx, held);
        others.retain(|item| *item == held || !there.contains(item));
        Some((held, others))
    }

    /// Says on a phone which photos `other_photos` shows.
    pub fn other_photos_tab(&self, cx: &Cx) -> Option<Tab> {
        let (held, others) = self.others(cx)?;
        let name = cx.collection.name(held).1;
        Some(Tab {
            name: match others.len() {
                1 => "No other photo of",
                _ => "Other photos of",
            },
            value: name.map_or("this bird".into(), |_| cx.collection.title_of(held)),
            tone: Tone::Set,
        })
    }

    /// Other photos of the bird that is held. One touch puts one of them in its place.
    pub fn other_photos(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some((held, others)) = self.others(cx) else {
            return;
        };
        let is_new = self.chooser.held != self.held;
        self.chooser.held = self.held;
        ui.spacing_mut().item_spacing.y = 0.0;
        if cx.frame.is_desk() {
            if let Some(Tab { name, value, .. }) = self.other_photos_tab(cx) {
                ui.horizontal(|ui| {
                    ui.add_space(3.0);
                    super::quiet(ui, &format!("{name} {value}"));
                });
                ui.add_space(4.0);
            }
        }
        let title = title(cx.collection, held);
        let count = others.len();
        let side = TILE[usize::from(!cx.frame.is_desk())];
        let area = ScrollArea::horizontal().id_salt("other photos");
        let area = area.auto_shrink([false, true]);
        let area = area.scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden);
        area.show(ui, |ui| {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = GAP;
                ui.add_space(3.0);
                for (k, item) in others.into_iter().enumerate() {
                    let is_it = item == held;
                    let number = self.cast.known(item);
                    let flaw = number.and_then(|number| self.cast.flaw(number));
                    let is_at_edge = is_at_edge(cx.collection, item);
                    let note = flaw.or(is_at_edge.then_some("At the edge")).unwrap_or("");
                    let size = vec2(side, side + 22.0);
                    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
                    let place = Rect::from_min_size(rect.min, vec2(side, side));
                    if ui.is_rect_visible(rect) {
                        let part = part_of(cx.collection, item);
                        cx.paint(ui, place, item.photo, part);
                        if is_it {
                            widgets::flag(ui.painter(), place);
                        }
                        let text = widgets::elided(ui.painter(), note, sans(SMALL), pencil(), side);
                        let at = pos2(place.left(), place.bottom() + 3.0);
                        ui.painter().galley(at, text, pencil());
                    }
                    widgets::focus_ring(ui, &response, place);
                    let mut name = format!("Photo {} of {count} of {title}", k + 1);
                    if !note.is_empty() {
                        name += &format!(", {}", note.to_lowercase());
                    }
                    response.widget_info(|| {
                        WidgetInfo::selected(Role::RadioButton, true, is_it, &name)
                    });
                    if is_new && is_it {
                        response.scroll_to_me(Some(Align::Center));
                    }
                    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
                    if response.clicked() && !is_it {
                        // They stay where they are, so that the next touch finds the one that is meant.
                        self.chooser.held = Some(self.cast.number(item));
                        response.scroll_to_me(None);
                        cx.act(Action::Make(crate::collage::Make::Swap(item)));
                    }
                }
                ui.add_space(3.0);
            });
        });
    }
}

/// What a bird is called in the list.
fn title(collection: &crate::collection::Collection, item: Item) -> String {
    match collection.name(item).1 {
        Some(_) => collection.title_of(item),
        None => "Not identified".into(),
    }
}

/// The part of its photo that shows a bird closely.
fn part_of(
    collection: &crate::collection::Collection,
    item: Item,
) -> Option<beaker::geometry::PixelRect> {
    let photo = &collection.photos[item.photo];
    let bird = photo.birds().get(item.bird?)?;
    Some(around(photo.size()?, bird, false, 1.0, 0.8))
}

/// Paints a bird from close by, as a round piece of its photo.
pub fn close_up(ui: &Ui, cx: &mut Cx, place: Rect, item: Item, opacity: f32) {
    let part = part_of(cx.collection, item);
    let picture = cx.picture(ui, place.size(), item.photo, part);
    let painter = ui.painter();
    let (center, radius) = (place.center(), place.width() / 2.0);
    let Some(picture) = picture else {
        painter.circle_filled(center, radius, field());
        return;
    };
    let mut mesh = Mesh::with_texture(picture.texture);
    let color = Color32::WHITE.gamma_multiply(opacity);
    let mut add = |pos: egui::Pos2| {
        let share = (pos - place.min) / place.size();
        let uv = picture.uv.min + share * picture.uv.size();
        mesh.vertices.push(egui::epaint::Vertex { pos, uv, color });
    };
    add(center);
    const SIDES: u32 = 48;
    for k in 0..SIDES {
        let angle = k as f32 / SIDES as f32 * std::f32::consts::TAU;
        add(center + egui::Vec2::angled(angle) * radius);
    }
    for k in 0..SIDES {
        mesh.indices.extend([0, 1 + k, 1 + (k + 1) % SIDES]);
    }
    painter.add(mesh);
}
