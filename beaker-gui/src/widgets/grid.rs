//! A grid of tiles that scrolls, with a cursor for the keyboard and a selection.

use std::ops::Range;

use egui::scroll_area::{ScrollBarVisibility, ScrollSource};
use egui::{
    pos2, Id, Key, Modifiers, PointerButton, Pos2, Rect, Role, ScrollArea, Sense, Stroke, Ui,
    WidgetInfo,
};

use super::{empty_flag, flag, flag_place, focus_ring};
use crate::collection::Group;
use crate::style::BLUE;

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

/// Rows of pictures with their own shapes, scaled so that each row fills the width. `shapes` are width by height.
pub fn justified(
    shapes: impl Iterator<Item = f32>,
    width: f32,
    target: f32,
    gap: f32,
    above: f32,
    below: f32,
) -> Layout {
    let (mut cells, mut row, mut top) = (Vec::new(), Vec::new(), 0.0);
    let mut rows = 0;
    let mut end_row = |row: &mut Vec<f32>, is_full: bool| {
        let room = width - gap * (row.len() as f32 - 1.0);
        let fitting = room / row.iter().sum::<f32>();
        let height = if is_full {
            fitting
        } else {
            fitting.min(target)
        };
        let mut left = 0.0;
        for shape in row.drain(..) {
            let right = left + shape * height;
            let min = pos2(f32::round(left), top + above);
            cells.push(Cell {
                rect: Rect::from_min_max(min, pos2(right.round(), min.y + height.round())),
                row: rows,
            });
            left = right + gap;
        }
        rows += 1;
        top += above + height.round() + below;
    };
    for shape in shapes {
        row.push(shape);
        if row.iter().sum::<f32>() * target + gap * (row.len() as f32 - 1.0) >= width {
            end_row(&mut row, true);
        }
    }
    if !row.is_empty() {
        end_row(&mut row, false);
    }
    Layout {
        cells,
        width,
        height: top,
        above,
        below,
    }
}

/// What somebody did with a tile.
#[derive(Debug, Clone, PartialEq)]
pub enum Did {
    Open(usize),
    Toggle(usize),
    /// Tiles to add to the selection.
    Select(Vec<usize>),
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
    /// The corner from which tiles are being selected with the pointer, in the content.
    drag: Option<Pos2>,
}

impl Grid {
    pub fn scroll_to(&mut self, y: f32) {
        self.goal = Some(y);
    }

    /// The index for this grid, in all of `rect`.
    pub fn index(&mut self, ui: &mut Ui, rect: Rect, groups: &[Group], layout: &Layout) {
        let goal = super::index::index(ui, rect, groups, layout, &self.visible);
        self.goal = goal.or(self.goal);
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
        if top < self.visible.start {
            self.goal = Some(top);
        } else if bottom > self.visible.end {
            self.goal = Some(bottom - height);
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

    /// Shows the tiles that are in view. `paint` draws the picture and the text of one.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        layout: &Layout,
        id: Id,
        tiles: &Tiles,
        mut paint: impl FnMut(&mut Ui, Tile),
    ) -> Option<Did> {
        let Tiles {
            key,
            is_selected,
            name,
        } = tiles;
        let view = ui.available_rect_before_wrap();
        self.visible.end = self.visible.start + view.height();
        self.follow(layout, key);
        let mut did = self.keys(ui, layout, id, key, is_selected);
        let mut area = ScrollArea::vertical()
            .id_salt(id)
            .auto_shrink(false)
            .scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden)
            .scroll_source(ScrollSource {
                scroll_bar: false,
                ..ScrollSource::default()
            });
        if let Some(goal) = self.goal.take() {
            let most = (layout.height - view.height()).max(0.0);
            area = area.vertical_scroll_offset(goal.clamp(0.0, most));
        }
        area.show_viewport(ui, |ui, visible| {
            ui.set_width(view.width());
            ui.set_height(layout.height);
            self.visible = visible.min.y..visible.max.y;
            let origin = ui.max_rect().min;
            let dragged = self.drag(ui, id, origin);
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
                let tile = Tile {
                    index,
                    rect,
                    is_selected: is_selected(index) || is_in(cell),
                };
                paint(ui, tile);
                if tile.is_selected {
                    flag(ui.painter(), rect);
                } else if is_hovered {
                    empty_flag(ui.painter(), rect);
                }
                focus_ring(ui, &response, rect);
                response.widget_info(|| {
                    WidgetInfo::selected(Role::ListBoxOption, true, tile.is_selected, name(index))
                });
                if response.clicked() {
                    did = Some(self.click(ui, index, rect, response.interact_pointer_pos()));
                }
                if is_hovered {
                    ui.set_cursor_icon(egui::CursorIcon::PointingHand);
                }
            }
            if let Some(area) = dragged {
                let area = area.translate(origin.to_vec2());
                let stroke = Stroke::new(1.0_f32, BLUE);
                ui.painter().rect(
                    area,
                    0.0,
                    BLUE.gamma_multiply(0.12),
                    stroke,
                    egui::StrokeKind::Inside,
                );
            }
        });
        if let Some(cursor) = self.cursor {
            self.cursor_key = key(cursor);
        }
        did
    }

    fn click(&mut self, ui: &Ui, index: usize, rect: Rect, pointer: Option<Pos2>) -> Did {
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
        if is_corner || modifiers.command {
            Did::Toggle(index)
        } else {
            Did::Open(index)
        }
    }

    /// The area in which tiles are being selected with the mouse, in the content.
    fn drag(&mut self, ui: &mut Ui, id: Id, origin: Pos2) -> Option<Rect> {
        // Behind the tiles, which take clicks. Touching the content scrolls instead.
        let ground = ui.interact(ui.clip_rect(), id.with("ground"), Sense::DRAG);
        let pointer = ui.input(|input| input.pointer.clone());
        if ground.drag_started_by(PointerButton::Primary) && !ui.input(|input| input.any_touches())
        {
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
    fn rows_of_photos_fill_the_width_but_the_last_is_not_blown_up() {
        let shapes = [1.5, 0.67, 1.5, 1.5, 1.5];
        let layout = justified(shapes.into_iter(), 1000.0, 232.0, 8.0, 24.0, 20.0);
        let row = |row| Vec::from_iter(layout.cells.iter().filter(move |cell| cell.row == row));
        assert_eq!(row(0).last().unwrap().rect.right(), 1000.0);
        let last = row(layout.cells[4].row);
        assert!(last[0].rect.height() <= 232.0);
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
