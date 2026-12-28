//! A grid of tiles that scrolls, with a cursor for the keyboard and a selection.

use std::ops::Range;

use egui::scroll_area::{DragScroll, ScrollBarVisibility, ScrollSource, State};
use egui::{
    pos2, Id, IdSalt, Key, Modifiers, PointerButton, Pos2, Rect, Role, ScrollArea, Sense, Stroke,
    Ui, WidgetInfo,
};

use super::{empty_flag, flag, flag_place, focus_ring, Index};
use crate::collection::Group;
use crate::style::blue;
use crate::view::{Action, Cx};

/// The place of a picture in the content of a grid. Captions are painted around it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    pub rect: Rect,
    pub row: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Layout {
    pub cells: Vec<Cell>,
    pub width: f32,
    pub height: f32,
    /// The room above each picture, for headings, and below it, for captions.
    pub above: f32,
    pub below: f32,
}

impl Layout {
    /// Where the row of a tile begins, or the end of the content after the last one.
    pub fn row_top(&self, index: usize) -> f32 {
        let cell = self.cells.get(index);
        cell.map_or(self.height, |cell| cell.rect.top() - self.above)
    }

    /// As if the tiles of a row were not beside but below each other: the second of two begins in the middle of the row.
    pub fn place(&self, index: usize) -> f32 {
        let Some(cell) = self.cells.get(index) else {
            return self.height;
        };
        let pitch = self.above + cell.rect.height() + self.below;
        self.row_top(index) + pitch * cell.rect.left() / self.width.max(1.0)
    }

    /// The tiles whose pictures are in this part of the content.
    pub fn tiles_in(&self, part: &Range<f32>) -> Range<usize> {
        let is_above = |cell: &Cell| cell.rect.bottom() <= part.start;
        let is_begun = |cell: &Cell| cell.rect.top() < part.end;
        self.cells.partition_point(is_above)..self.cells.partition_point(is_begun)
    }
}

/// Tiles of the same size in as many columns as fit.
pub fn columns(
    count: usize,
    width: f32,
    least: f32,
    gap: f32,
    tall: f32,
    above: f32,
    below: f32,
) -> Layout {
    let columns = (((width + gap) / (least + gap)) as usize).max(1);
    let wide = ((width + gap) / columns as f32 - gap).max(1.0);
    let height = (wide * tall).round();
    let pitch = above + height + below;
    let cell = |i: usize| {
        let (row, column) = (i / columns, i % columns);
        // Whole points, so that the edges of pictures are not blurred.
        let left = (column as f32 * (wide + gap)).round();
        let right = (column as f32 * (wide + gap) + wide).round();
        let top = row as f32 * pitch + above;
        Cell {
            rect: Rect::from_min_max(pos2(left, top), pos2(right, top + height)),
            row,
        }
    };
    Layout {
        cells: (0..count).map(cell).collect(),
        width,
        height: count.div_ceil(columns) as f32 * pitch,
        above,
        below,
    }
}

/// Rows of pictures with their own shapes, scaled so that each row fills the width. `shapes` are width by height, and
/// `target` is about how high the rows are. The breaks are chosen for all rows together, so that no picture is left alone
/// in the last row.
pub fn justified(
    shapes: impl Iterator<Item = f32>,
    width: f32,
    target: f32,
    gap: f32,
    above: f32,
    below: f32,
) -> Layout {
    /// How high and how low a row may be, compared with the target, and what it costs to leave the last row open.
    const HIGHEST: f32 = 2.0;
    const LOWEST: f32 = 0.55;
    const OPEN: f32 = 1.0;
    let shapes = Vec::from_iter(shapes);
    let count = shapes.len();
    // The least cost of all rows up to each picture, where the last of them begins, and its height.
    let mut best = vec![(0.0_f32, 0, target)];
    for end in 1..=count {
        let (mut row, mut found) = (0.0, (f32::INFINITY, end - 1, target));
        for start in (0..end).rev() {
            row += shapes[start];
            let height = (width - gap * (end - start - 1) as f32) / row;
            let is_low = height < LOWEST * target;
            if is_low && start + 1 < end {
                break;
            }
            let off = (height / target).ln();
            let (cost, height) = if height <= HIGHEST * target {
                (off * off, height)
            } else {
                (if end == count { OPEN } else { 9.0 }, target)
            };
            let cost = best[start].0 + cost;
            if cost < found.0 {
                found = (cost, start, height);
            }
        }
        best.push(found);
    }
    let mut rows = Vec::new();
    let mut end = count;
    while end > 0 {
        let (_, start, height) = best[end];
        rows.push((start..end, height));
        end = start;
    }
    let (mut cells, mut top) = (Vec::with_capacity(count), 0.0);
    for (row, (range, height)) in rows.into_iter().rev().enumerate() {
        let mut left = 0.0;
        for shape in &shapes[range] {
            let right = left + shape * height;
            let min = pos2(f32::round(left), top + above);
            let max = pos2(f32::round(right), min.y + height.round());
            let rect = Rect::from_min_max(min, max);
            cells.push(Cell { rect, row });
            left = right + gap;
        }
        top += above + height.round() + below;
    }
    Layout {
        cells,
        width,
        height: top,
        above,
        below,
    }
}

/// Puts a layout for each group below the other, with room for a heading above each.
pub fn sections(
    groups: &[Group],
    heading: f32,
    section: impl Fn(Range<usize>) -> Layout,
) -> Layout {
    let mut all = Layout {
        above: heading,
        ..Layout::default()
    };
    let mut rows = 0;
    for group in groups {
        let part = section(group.start..group.start + group.len);
        let down = egui::vec2(0.0, all.height + heading);
        all.cells.extend(part.cells.iter().map(|cell| Cell {
            rect: cell.rect.translate(down),
            row: rows + cell.row,
        }));
        rows = all.cells.last().map_or(rows, |last| last.row + 1);
        all.height += heading + part.height;
        (all.width, all.below) = (part.width, part.below);
    }
    all
}

/// What somebody did with a tile.
#[derive(Debug, Clone, PartialEq)]
pub enum Did {
    Open(usize),
    Toggle(usize),
    /// Selecting begins with a tile that was held.
    Hold(usize),
    /// Tiles to add to the selection, or to take out of it.
    Select(Vec<usize>),
    Unselect(Vec<usize>),
}

/// How long to hold a tile until it is selected, and how far the finger may move meanwhile.
const HOLD: f64 = 0.42;
const STILL: f32 = 6.0;

/// A finger or the mouse is down on a tile.
#[derive(Debug)]
struct Press {
    index: usize,
    at: Pos2,
    time: f64,
    is_held: bool,
    /// The last tile that a finger has passed while selecting. From then on the list does not scroll.
    slid_to: Option<usize>,
    /// Whether the tile was selected before.
    was_selected: bool,
}

/// A tile to paint. `rect` is the place of its picture.
#[derive(Debug, Clone, Copy)]
pub struct Tile {
    pub index: usize,
    pub rect: Rect,
    pub is_selected: bool,
}

/// What a grid has to know about its tiles, by their index.
pub struct Tiles<'a> {
    /// A number that stays the same when the tile gets another place.
    pub key: &'a dyn Fn(usize) -> usize,
    pub is_selected: &'a dyn Fn(usize) -> bool,
    /// What a screen reader says.
    pub name: &'a dyn Fn(usize) -> String,
}

/// Where a grid is scrolled to and which tile the keyboard acts on. A view keeps one between frames.
#[derive(Debug, Default)]
pub struct Grid {
    pub cursor: Option<usize>,
    /// The key of the tile with the cursor.
    cursor_key: usize,
    /// The first tile that was visible in the last frame, its key, and how far its row was from the top.
    first: Option<(usize, usize, f32)>,
    /// Where Shift begins to select.
    anchor: Option<usize>,
    /// Where to scroll to in the next frame.
    goal: Option<f32>,
    /// The part of the content that was visible in the last frame.
    visible: Range<f32>,
    /// The corner from which tiles are being selected with the mouse, in the content.
    drag: Option<Pos2>,
    press: Option<Press>,
    /// Whether the last touch came from a finger, not from a mouse.
    has_finger: Option<bool>,
    /// The height of what is above the tiles, and how much of the view lies behind the first line and behind the strip.
    head: f32,
    room: f32,
    foot: f32,
    /// By how much two fingers have moved apart.
    zoom: f32,
    /// Where the content is while it follows a finger or a wheel. See `follow_finger`.
    offset: Option<f32>,
    /// How far one can scroll.
    most: f32,
    index: Index,
}

impl Grid {
    pub fn scroll_to(&mut self, y: f32) {
        self.goal = Some(y);
    }

    /// The index for this grid, in all of `rect`: names on a computer, and marks on a phone, which show the names when
    /// they are touched. Call it after `show`.
    pub fn index(&mut self, ui: &mut Ui, rect: Rect, groups: &[Group], layout: &Layout) {
        let goal = self.index.show(ui, rect, groups, layout, &self.visible);
        if let Some(goal) = goal {
            self.goal = Some((goal - self.room).max(0.1));
            ui.request_repaint();
        }
    }

    /// Moves the cursor to a tile and scrolls there.
    pub fn go_to(&mut self, index: usize, layout: &Layout) {
        self.cursor = Some(index);
        let Some(cell) = layout.cells.get(index) else {
            return;
        };
        let (top, bottom) = (
            cell.rect.top() - layout.above,
            cell.rect.bottom() + layout.below,
        );
        let height = self.visible.end - self.visible.start;
        if top < self.visible.start + self.room {
            self.goal = Some(top - self.room);
        } else if bottom > self.visible.end - self.foot {
            self.goal = Some(bottom + self.foot - height);
        }
    }

    /// Finds the tiles of the last frame again after others were added or the size has changed, so that the cursor and
    /// what is in view stay the same.
    fn follow(&mut self, layout: &Layout, key: &dyn Fn(usize) -> usize) {
        let find = |index: usize, own: usize| {
            let all = 0..layout.cells.len();
            let is_same = |&index: &usize| all.contains(&index) && key(index) == own;
            Some(index)
                .filter(is_same)
                .or_else(|| all.clone().find(|&index| key(index) == own))
        };
        self.cursor = self.cursor.and_then(|cursor| find(cursor, self.cursor_key));
        // At the top one stays there, to see what is new.
        let first = self
            .first
            .filter(|_| self.visible.start > 0.0 && self.goal.is_none());
        if let Some((index, away)) =
            first.and_then(|(index, own, away)| Some((find(index, own)?, away)))
        {
            let start = layout.cells[index].rect.top() - layout.above + away;
            if (start - self.visible.start).abs() > 0.5 {
                self.goal = Some(start);
            }
        }
    }

    /// Shows the tiles that are in view, below `head`, which scrolls with them. `paint` draws the picture and the text
    /// of one tile.
    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut Ui,
        cx: &mut Cx,
        layout: &Layout,
        id: Id,
        tiles: &Tiles,
        head: impl FnOnce(&mut Ui, &mut Cx),
        mut paint: impl FnMut(&mut Ui, &mut Cx, Tile),
    ) -> Option<Did> {
        let Tiles {
            key,
            is_selected,
            name,
        } = tiles;
        let view = ui.available_rect_before_wrap();
        (self.room, self.foot) = (cx.room, cx.foot);
        self.visible.end = self.visible.start + view.height();
        self.follow(layout, key);
        let mut did = self.keys(ui, layout, id, key, is_selected);
        self.pinch(ui, cx, view);
        let has_two_fingers = ui.input(|input| input.multi_touch().is_some());
        let is_sliding = |press: &Press| press.is_held || press.slid_to.is_some();
        let is_still = has_two_fingers || self.press.as_ref().is_some_and(is_sliding);
        let has_finger = self.has_finger(ui, cx);
        let mut area = ScrollArea::vertical()
            .id_salt(id)
            .auto_shrink(false)
            .scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden)
            .scroll_source(ScrollSource {
                scroll_bar: false,
                drag: if has_finger && !is_still {
                    DragScroll::Always
                } else {
                    DragScroll::Never
                },
                ..ScrollSource::default()
            });
        let most = (self.head + layout.height + self.foot - view.height()).max(0.0);
        if let Some(goal) = self.goal.take() {
            // At the first tile one also sees what is above it.
            let goal = if goal > 0.0 { goal + self.head } else { 0.0 };
            area = area.vertical_scroll_offset(goal.min(most));
            self.offset = None;
        } else if let Some(offset) = self.follow_finger(ui, id, view) {
            area = area.vertical_scroll_offset(offset);
        }
        let output = area.show_viewport(ui, |ui, visible| {
            ui.set_width(view.width());
            let top = ui.max_rect().min;
            // Behind the head and the tiles, which take clicks. A mouse selects there, and a finger scrolls.
            let sense = if has_finger {
                Sense::hover()
            } else {
                Sense::DRAG
            };
            let ground = ui.interact(ui.clip_rect(), id.with("ground"), sense);
            let above = ui.scope(|ui| head(ui, cx)).response.rect;
            self.head = above.height().max(0.0);
            // The head has already taken its place.
            ui.set_min_height(layout.height + self.foot);
            cx.scrolled = visible.min.y;
            let visible = visible.translate(egui::vec2(0.0, -self.head));
            self.visible = visible.min.y..visible.max.y;
            let origin = top + egui::vec2(0.0, self.head);
            let selecting = cx.is_selecting;
            let slid = self.touch(ui, layout, origin, selecting, is_selected);
            did = did.take().or(slid);
            let dragged = self.drag(ui, &ground, origin);
            let is_in = |cell: &Cell| dragged.is_some_and(|area| area.intersects(cell.rect));
            if ui.input(|input| input.pointer.primary_released()) && self.drag.take().is_some() {
                let tiles = layout
                    .cells
                    .iter()
                    .enumerate()
                    .filter(|(_, cell)| is_in(cell));
                did = Some(Did::Select(tiles.map(|(index, _)| index).collect()));
            }
            // Rows are sorted from top to bottom, so the visible ones follow each other.
            let above = |cell: &Cell| cell.rect.bottom() + layout.below < visible.min.y;
            let first = layout.cells.partition_point(above);
            let shown = layout.cells[first..].iter().enumerate();
            let away = |cell: &Cell| visible.min.y - (cell.rect.top() - layout.above);
            self.first = layout
                .cells
                .get(first)
                .map(|cell| (first, key(first), away(cell)));
            for (k, cell) in
                shown.take_while(|(_, cell)| cell.rect.top() - layout.above < visible.max.y)
            {
                let (index, rect) = (first + k, cell.rect.translate(origin.to_vec2()));
                let below = rect.with_max_y(rect.bottom() + layout.below);
                // Only one tile is reached with Tab. The arrow keys move on from there.
                let is_cursor = self.cursor.map_or(k == 0, |cursor| cursor == index);
                let mut sense = Sense::CLICK;
                if is_cursor {
                    sense |= Sense::FOCUSABLE;
                }
                let response = ui.interact(below, id.with(key(index)), sense);
                let is_hovered = response.hovered() && self.drag.is_none();
                let slid = self.press.as_ref().and_then(|press| {
                    let to = press.slid_to?;
                    let range = press.index.min(to)..=press.index.max(to);
                    range.contains(&index).then_some(!press.was_selected)
                });
                let tile = Tile {
                    index,
                    rect,
                    is_selected: slid.unwrap_or(is_selected(index) || is_in(cell)),
                };
                paint(ui, cx, tile);
                if tile.is_selected {
                    flag(ui.painter(), rect);
                } else if selecting || is_hovered && cx.frame.is_desk() {
                    empty_flag(ui.painter(), rect);
                }
                focus_ring(ui, &response, rect);
                response.widget_info(|| {
                    WidgetInfo::selected(Role::ListBoxOption, true, tile.is_selected, name(index))
                });
                let was_held = self.press.as_ref().is_some_and(is_sliding);
                if response.clicked() && !was_held {
                    let pointer = response.interact_pointer_pos();
                    did = Some(self.click(ui, index, rect, pointer, selecting));
                }
                if is_hovered {
                    ui.set_cursor_icon(egui::CursorIcon::PointingHand);
                }
            }
            if let Some(area) = dragged {
                let area = area.translate(origin.to_vec2());
                let stroke = Stroke::new(1.0_f32, blue());
                ui.painter().rect(
                    area,
                    0.0,
                    blue().gamma_multiply(0.12),
                    stroke,
                    egui::StrokeKind::Inside,
                );
            }
        });
        self.most = (output.content_size.y - output.inner_rect.height()).max(0.0);
        if !ui.input(|input| input.pointer.primary_down()) {
            self.press = None;
        }
        if let Some(cursor) = self.cursor {
            self.cursor_key = key(cursor);
        }
        did
    }

    /// Where to scroll to in this frame. `ScrollArea` moves its content by the way of a finger or a wheel only in the
    /// next frame, so the content would be one frame more behind the finger than necessary. This does it at once, and
    /// leaves the momentum and what is beyond the edges to `ScrollArea`.
    fn follow_finger(&mut self, ui: &Ui, id: Id, view: Rect) -> Option<f32> {
        let id = ui.make_persistent_id(IdSalt::new(id));
        let is_dragged = ui.ctx().is_being_dragged(id.with("area"));
        let by = if is_dragged {
            ui.input(|input| input.pointer.delta().y)
        } else if ui.ctx().dragged_id().is_none() && ui.rect_contains_pointer(view) {
            ui.input(|input| input.smooth_scroll_delta().y)
        } else {
            0.0
        };
        // What `ScrollArea` has kept includes the way of the last frame for a second time.
        let last = self.offset.take();
        if by == 0.0 && !is_dragged {
            return last;
        }
        let known = || Some(State::load(ui.ctx(), id)?.unclamped_offset().y);
        let offset = last.or_else(known)? - by;
        if (0.0..=self.most).contains(&offset) {
            self.offset = Some(offset);
            return self.offset;
        }
        last
    }

    /// Two fingers, or Ctrl and the wheel, make the tiles larger or smaller.
    fn pinch(&mut self, ui: &Ui, cx: &mut Cx, view: Rect) {
        let (zoom, is_over, has_fingers) = ui.input(|input| {
            let pointer = input.pointer.latest_pos();
            let is_over = pointer.is_some_and(|pointer| view.contains(pointer));
            (input.zoom_delta(), is_over, input.multi_touch().is_some())
        });
        if zoom == 1.0 && !has_fingers || self.zoom == 0.0 {
            self.zoom = 1.0;
        }
        if !is_over || !super::has_keys(ui) {
            return;
        }
        self.zoom *= zoom;
        let by = if self.zoom > 1.25 {
            1
        } else if self.zoom < 0.8 {
            -1
        } else {
            return;
        };
        self.zoom = 1.0;
        cx.act(Action::Resize(cx.settings.size.zoomed(by)));
    }

    /// Holding a tile, and sliding over several while selecting.
    fn touch(
        &mut self,
        ui: &Ui,
        layout: &Layout,
        origin: Pos2,
        is_selecting: bool,
        is_selected: &dyn Fn(usize) -> bool,
    ) -> Option<Did> {
        let (time, pointer, is_touch, has_two_fingers) = ui.input(|input| {
            let has_two = input.multi_touch().is_some();
            (
                input.time,
                input.pointer.clone(),
                input.any_touches(),
                has_two,
            )
        });
        let here = pointer.interact_pos();
        let tile_at = |at: Pos2| {
            let at = at - origin.to_vec2();
            let is_above = |cell: &Cell| cell.rect.bottom() + layout.below <= at.y;
            let first = layout.cells.partition_point(is_above);
            let row = layout.cells.get(first)?.row;
            let in_row = layout.cells[first..]
                .iter()
                .take_while(|cell| cell.row == row);
            let left = in_row.take_while(|cell| cell.rect.left() <= at.x).count();
            Some(first + left.max(1) - 1)
        };
        if pointer.primary_pressed() {
            let view = ui.clip_rect();
            let at = here.filter(|at| view.contains(*at) && super::has_keys(ui));
            let on_tile = at.and_then(|at| {
                let index = tile_at(at)?;
                let cell = layout.cells[index].rect.translate(origin.to_vec2());
                let place = cell.with_max_y(cell.bottom() + layout.below);
                let has_layer = ui.ctx().layer_id_at(at) == Some(ui.layer_id());
                (place.contains(at) && has_layer).then_some((index, at))
            });
            self.press = on_tile.map(|(index, at)| Press {
                index,
                at,
                time,
                is_held: false,
                slid_to: None,
                was_selected: is_selected(index),
            });
        }
        if has_two_fingers && !self.press.as_ref().is_some_and(|press| press.is_held) {
            self.press = None;
        }
        let press = self.press.as_mut()?;
        if !pointer.primary_down() {
            let to = press.slid_to?;
            let range = Vec::from_iter(press.index.min(to)..=press.index.max(to));
            return Some(if press.was_selected {
                Did::Unselect(range)
            } else {
                Did::Select(range)
            });
        }
        let here = here?;
        let by = here - press.at;
        let mut did = None;
        if !press.is_held && press.slid_to.is_none() && by.length() < STILL {
            let left = press.time + HOLD - time;
            if left > 0.0 {
                let left = std::time::Duration::from_secs_f64(left);
                ui.ctx().request_repaint_after(left);
            } else {
                press.is_held = true;
                self.anchor = Some(press.index);
                crate::buzz(12);
                did = Some(Did::Hold(press.index));
            }
        }
        let is_sideways = by.x.abs() > 12.0 && by.x.abs() > by.y.abs();
        let slides = press.slid_to.is_some()
            || press.is_held && by.length() > 12.0
            || is_selecting && is_touch && is_sideways;
        if slides {
            press.slid_to = tile_at(here).or(press.slid_to);
            // Goes on at the edges.
            let view = ui.clip_rect();
            let beyond =
                (here.y - view.bottom() + 40.0).max(0.0) - (view.top() + 40.0 - here.y).max(0.0);
            if beyond != 0.0 {
                self.goal = Some(self.visible.start + beyond.clamp(-40.0, 40.0) * 0.3);
                ui.request_repaint();
            }
        }
        did
    }

    fn click(
        &mut self,
        ui: &Ui,
        index: usize,
        rect: Rect,
        pointer: Option<Pos2>,
        is_selecting: bool,
    ) -> Did {
        let modifiers = ui.input(|input| input.modifiers);
        let from = self.anchor.or(self.cursor).unwrap_or(index);
        self.cursor = Some(index);
        // The corner takes clicks a little beside the flag, too.
        let is_corner =
            pointer.is_some_and(|pointer| flag_place(rect).expand(6.0).contains(pointer));
        if modifiers.shift {
            return Did::Select((from.min(index)..=from.max(index)).collect());
        }
        self.anchor = Some(index);
        if is_selecting || is_corner && !super::is_phone(ui) || modifiers.command {
            Did::Toggle(index)
        } else {
            Did::Open(index)
        }
    }

    /// Whether a finger touches the tiles, or did so last, before the first touch as far as the system knows.
    fn has_finger(&mut self, ui: &Ui, cx: &Cx) -> bool {
        let is_touch = |event: &egui::Event| matches!(event, egui::Event::Touch { .. });
        let (is_touch, has_moved) = ui.input(|input| {
            let is_touch = input.any_touches() || input.events.iter().any(is_touch);
            (is_touch, input.pointer.is_moving())
        });
        let has_finger = self
            .has_finger
            .unwrap_or_else(|| !cx.frame.is_desk() || crate::has_finger());
        let has_finger = is_touch || has_finger && !has_moved;
        self.has_finger = Some(has_finger);
        has_finger
    }

    /// The area in which tiles are being selected with the mouse, in the content.
    fn drag(&mut self, ui: &mut Ui, ground: &egui::Response, origin: Pos2) -> Option<Rect> {
        let pointer = ui.input(|input| input.pointer.clone());
        // A quick touch begins and ends in one frame.
        let is_touch = ui.input(|input| {
            let is_touch = |event: &egui::Event| matches!(event, egui::Event::Touch { .. });
            input.any_touches() || input.events.iter().any(is_touch)
        });
        if ground.drag_started_by(PointerButton::Primary) && !is_touch {
            let start = pointer.press_origin().unwrap_or(origin);
            self.drag = Some(start - origin.to_vec2());
        }
        let (start, end) = (self.drag?, pointer.interact_pos()?);
        // Goes on at the edges.
        let clip = ui.clip_rect();
        let beyond = (end.y - clip.bottom()).max(0.0) - (clip.top() - end.y).max(0.0);
        if beyond != 0.0 {
            self.goal = Some(self.visible.start + beyond.clamp(-40.0, 40.0));
            ui.request_repaint();
        }
        Some(Rect::from_two_pos(start, end - origin.to_vec2()))
    }

    fn keys(
        &mut self,
        ui: &mut Ui,
        layout: &Layout,
        id: Id,
        tile_key: &dyn Fn(usize) -> usize,
        is_selected: &dyn Fn(usize) -> bool,
    ) -> Option<Did> {
        let focused = ui.memory(|memory| memory.focused());
        let is_own =
            focused.is_some() && focused == self.cursor.map(|cursor| id.with(tile_key(cursor)));
        if layout.cells.is_empty() || !(is_own || focused.is_none() && super::has_keys(ui)) {
            return None;
        }
        let height = self.visible.end - self.visible.start;
        let pressed = |modifiers: Modifiers, key: Key| {
            ui.input_mut(|input| input.consume_key(modifiers, key))
        };
        for (key, y) in [
            (Key::PageUp, Some(self.visible.start - 0.9 * height)),
            (Key::PageDown, Some(self.visible.start + 0.9 * height)),
        ] {
            if pressed(Modifiers::NONE, key) {
                self.goal = y;
                return None;
            }
        }
        if let Some(cursor) = self.cursor {
            if pressed(Modifiers::NONE, Key::Space) {
                self.anchor = Some(cursor);
                return Some(Did::Toggle(cursor));
            }
            if pressed(Modifiers::NONE, Key::Enter) {
                return Some(Did::Open(cursor));
            }
        }
        let keys = [
            Key::ArrowLeft,
            Key::ArrowRight,
            Key::ArrowUp,
            Key::ArrowDown,
            Key::Home,
            Key::End,
        ];
        for key in keys {
            let extends = pressed(Modifiers::SHIFT, key);
            if !extends && !pressed(Modifiers::NONE, key) {
                continue;
            }
            let from = self.cursor;
            // The first key only shows where the cursor is.
            let to = from.map_or_else(
                || self.first_visible(layout),
                |from| step(layout, from, key),
            );
            self.go_to(to, layout);
            ui.memory_mut(|memory| memory.request_focus(id.with(tile_key(to))));
            if !extends {
                self.anchor = Some(to);
                return None;
            }
            let anchor = self.anchor.or(from).unwrap_or(to);
            self.anchor = Some(anchor);
            let range = Vec::from_iter(anchor.min(to)..=anchor.max(to));
            return range
                .iter()
                .any(|&index| !is_selected(index))
                .then_some(Did::Select(range));
        }
        None
    }

    fn first_visible(&self, layout: &Layout) -> usize {
        let above = |cell: &Cell| cell.rect.top() < self.visible.start;
        layout
            .cells
            .partition_point(above)
            .min(layout.cells.len() - 1)
    }
}

/// The tile next to another one. Up and down go to the one that is closest in the next row.
fn step(layout: &Layout, from: usize, key: Key) -> usize {
    let cells = &layout.cells;
    let last = cells.len() - 1;
    let row = cells[from].row;
    let row = match key {
        Key::ArrowLeft => return from.saturating_sub(1),
        Key::ArrowRight => return (from + 1).min(last),
        Key::Home => return 0,
        Key::End => return last,
        Key::ArrowUp => row.checked_sub(1),
        _ => Some(row + 1).filter(|&row| row <= cells[last].row),
    };
    let Some(row) = row else {
        return from;
    };
    let start = cells.partition_point(|cell| cell.row < row);
    let end = cells.partition_point(|cell| cell.row <= row);
    let x = cells[from].rect.center().x;
    let off = |&index: &usize| (cells[index].rect.center().x - x).abs();
    (start..end)
        .min_by(|a, b| off(a).total_cmp(&off(b)))
        .unwrap_or(from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_fill_the_width() {
        let layout = columns(10, 1264.0, 138.0, 11.0, 1.1, 26.0, 66.0);
        let row = layout.cells.iter().filter(|cell| cell.row == 0);
        let last = row.max_by_key(|cell| cell.rect.right() as u32).unwrap();
        assert_eq!(last.rect.right(), 1264.0);
        assert_eq!(layout.cells[9].row, 1);
        assert_eq!(columns(0, 500.0, 138.0, 11.0, 1.1, 26.0, 66.0).height, 0.0);
        // Narrower than one tile.
        assert_eq!(
            columns(2, 100.0, 138.0, 11.0, 1.1, 0.0, 0.0).cells[1].row,
            1
        );
    }

    #[test]
    fn the_index_knows_which_tiles_are_in_view() {
        let layout = columns(9, 320.0, 100.0, 10.0, 1.0, 20.0, 30.0);
        assert_eq!(layout.tiles_in(&(0.0..150.0)), 0..3);
        // The captions of the first row and the headings of the third are not enough.
        assert_eq!(layout.tiles_in(&(125.0..315.0)), 3..6);
        assert_eq!((layout.row_top(4), layout.row_top(9)), (150.0, 450.0));
        assert!(layout.place(3) == 150.0 && (190.0..260.0).contains(&layout.place(4)));
    }

    #[test]
    fn the_last_row_of_photos_is_not_a_single_photo() {
        for count in 4..40 {
            let shapes = (0..count).map(|k| if k % 5 == 3 { 0.67 } else { 1.5 });
            let layout = justified(shapes, 1000.0, 180.0, 8.0, 0.0, 0.0);
            let last = layout.cells.last().unwrap().row;
            let in_last = layout.cells.iter().filter(|cell| cell.row == last);
            assert!(in_last.count() > 1, "{count} photos");
        }
    }

    #[test]
    fn rows_of_photos_fill_the_width_but_the_last_is_not_blown_up() {
        let shapes = [1.5, 0.67, 1.5, 1.5, 1.5];
        let layout = justified(shapes.into_iter(), 1000.0, 232.0, 8.0, 24.0, 20.0);
        let row = |row| Vec::from_iter(layout.cells.iter().filter(move |cell| cell.row == row));
        assert_eq!(row(0).last().unwrap().rect.right(), 1000.0);
        let last = row(layout.cells[4].row);
        assert!(last[0].rect.height() <= 464.0);
        assert_eq!(layout.height, last[0].rect.bottom() + 20.0);
    }

    #[test]
    fn the_cursor_goes_to_the_closest_tile_above_and_below() {
        let layout = columns(7, 320.0, 100.0, 10.0, 1.0, 0.0, 0.0);
        let to = |from, key| step(&layout, from, key);
        assert_eq!(
            [Key::ArrowDown, Key::ArrowRight, Key::ArrowUp].map(|key| to(1, key)),
            [4, 2, 1]
        );
        // The last row has one tile.
        assert_eq!(
            (
                to(5, Key::ArrowDown),
                to(6, Key::ArrowDown),
                to(6, Key::End)
            ),
            (6, 6, 6)
        );
    }
}
