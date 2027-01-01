//! Things beside each other. If they need more room than there is, a finger, a mouse or its wheel moves them to the side,
//! and one can see that: the row fades out where it goes on, and the last visible thing is clearly cut.

use egui::epaint::Mesh;
use egui::scroll_area::{DragScroll, ScrollBarVisibility, ScrollSource};
use egui::style::ScrollAnimation;
use egui::{vec2, Color32, Id, Painter, Rangef, Rect, ScrollArea, Shape, Ui, Vec2};

use super::finger;
use crate::style::ground;

/// The space before the first thing and behind the last one, for the lines around what is chosen.
const EDGE: f32 = 3.0;
/// How wide the part is in which a row fades out.
const FADE: f32 = 28.0;

pub struct Row<'a> {
    pub ui: &'a mut Ui,
    widths: Vec<f32>,
    /// The number of the chosen thing and where it is.
    chosen: Option<(usize, Rangef)>,
    /// Whether several things can be chosen. Then the row stays where it is when a person chooses one.
    pub is_still: bool,
}

impl Row<'_> {
    /// Shows one thing. The chosen one is scrolled into view when the row appears or gets another width, or when another one
    /// is chosen.
    pub fn item<R>(&mut self, is_chosen: bool, show: impl FnOnce(&mut Ui) -> R) -> R {
        let left = self.ui.cursor().left();
        let result = show(self.ui);
        let sides = Rangef::new(left, self.ui.min_rect().right());
        if is_chosen {
            self.chosen = Some((self.widths.len(), sides));
        }
        self.widths.push(sides.span());
        result
    }

    /// Shows things of the same size, of which there can be thousands: only those in sight.
    pub fn items(
        &mut self,
        count: usize,
        size: Vec2,
        chosen: Option<usize>,
        mut show: impl FnMut(&mut Ui, usize, Rect),
    ) {
        let each = size.x + self.ui.spacing().item_spacing.x;
        let all = vec2(count as f32 * each - (each - size.x), size.y);
        let (_, all) = self.ui.allocate_space(all);
        let place = |k: usize| Rect::from_min_size(all.min + vec2(k as f32 * each, 0.0), size);
        if let Some(k) = chosen {
            self.chosen = Some((self.widths.len() + k, place(k).x_range()));
        }
        self.widths.extend(std::iter::repeat_n(size.x, count));
        let seen = self.ui.clip_rect().x_range();
        let number = |x: f32| ((x - all.left()) / each).max(0.0) as usize;
        for k in number(seen.min)..count.min(number(seen.max) + 1) {
            show(self.ui, k, place(k));
        }
    }
}

/// What a row knows about its last frame.
#[derive(Clone)]
struct Last {
    widths: Vec<f32>,
    chosen: Option<usize>,
    room: f32,
    pass: u64,
}

/// The row that gets the wheel, because the pointer was moved onto it. Whoever scrolls a page does not get stuck in a row
/// that comes under the pointer.
#[derive(Clone, Copy)]
pub struct Wheel {
    row: Id,
    /// How far it goes on to the left and to the right.
    more: [f32; 2],
    pass: u64,
}

impl Wheel {
    /// The one of the last frame.
    pub fn of(ui: &Ui) -> Option<Self> {
        let wheel = ui.data(|data| data.get_temp::<Self>(Id::unique("wheel")))?;
        (wheel.pass + 1 == ui.ctx().cumulative_pass_nr()).then_some(wheel)
    }

    /// Whether the row goes on where the wheel turns. At its end, the page moves.
    pub fn moves(self, ui: &Ui) -> bool {
        let by = ui.input(|input| input.smooth_scroll_delta());
        self.more[if by.x + by.y > 0.0 { 0 } else { 1 }] > 1.0
    }
}

/// A row with about this gap between its things. If it `wraps`, it goes on in the next line instead.
pub fn row<R>(
    ui: &mut Ui,
    name: impl std::hash::Hash + std::fmt::Debug,
    gap: f32,
    wraps: bool,
    content: impl FnOnce(&mut Row) -> R,
) -> R {
    let id = ui.scope_id().with(("row", name));
    let (mut content, mut result) = (Some(content), None);
    let mut once = |row: &mut Row| {
        if let Some(content) = content.take() {
            result = Some(content(row));
        }
    };
    show(ui, id, gap, wraps, &mut once);
    result.expect("a row shows its content once")
}

/// There are many rows, and this is in the program only once.
fn show(ui: &mut Ui, id: Id, gap: f32, wraps: bool, content: &mut dyn FnMut(&mut Row)) {
    let mut show = |ui: &mut Ui| {
        let mut row = Row {
            ui,
            widths: vec![],
            chosen: None,
            is_still: false,
        };
        content(&mut row);
        (row.widths, row.chosen, row.is_still)
    };
    if wraps {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, gap);
            show(ui);
        });
        return;
    }
    let pass = ui.ctx().cumulative_pass_nr();
    let last = ui.data(|data| data.get_temp::<Last>(id));
    let last = last.unwrap_or(Last {
        widths: vec![],
        chosen: None,
        room: 0.0,
        pass: 0,
    });
    let room = ui.available_width();
    let used = fitting(&last.widths, gap, room);
    let wheel = Wheel::of(ui).filter(|wheel| wheel.row == id);
    if wheel.is_some_and(|wheel| wheel.moves(ui)) {
        ui.input_mut(|input| {
            let by = &mut input.smooth_scroll_delta;
            *by = vec2(by.x + by.y, 0.0);
        });
    }
    let area = ScrollArea::horizontal()
        .id_salt(id)
        .auto_shrink([false, true])
        .scroll_bar_visibility(ScrollBarVisibility::AlwaysHidden)
        .scroll_source(ScrollSource {
            drag: DragScroll::Always,
            ..ScrollSource::default()
        });
    // With less room, such as beside a panel that has just come, the chosen one could be out of sight.
    let is_same = last.pass + 1 == pass && (last.room - room).abs() < 1.0;
    let before = last.chosen.filter(|_| is_same);
    let contents = |ui: &mut Ui| {
        let line = ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(EDGE);
            ui.spacing_mut().item_spacing.x = used;
            let done = show(ui);
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(EDGE - used);
            done
        });
        let (widths, chosen, is_still) = line.inner;
        if fitting(&widths, gap, room) != used {
            // Then nobody sees this frame.
            ui.ctx().request_discard("the gap of a row");
            return (widths, None);
        }
        let number = chosen.map(|(k, _)| k);
        let is_new = number != before && !(is_still && is_same);
        if let Some((_, sides)) = chosen.filter(|_| is_new) {
            let animation = match before {
                Some(_) => ui.style().scroll_animation,
                None => ScrollAnimation::none(),
            };
            // With a part of the things beside it. `scroll_to_rect` would also move the page.
            let (view, more) = (ui.clip_rect(), used + FADE);
            let by = (view.left() - sides.min + more).max(0.0);
            let by = by + (view.right() - sides.max - more).min(0.0);
            ui.scroll_with_delta_animation(vec2(by, 0.0), animation);
        }
        (widths, number)
    };
    let output = ui.scope(|ui| {
        // Below the first screen of a page that scrolls, no height is left, and the row would seem to have none.
        ui.set_max_height(1000.0);
        area.show(ui, contents)
    });
    let output = output.inner;
    finger::pass_on(ui, output.id.with("area"));
    let (widths, chosen) = output.inner;
    let most = output.content_size.x - output.inner_rect.width();
    let offset = output.state.clamped_offset().x;
    let more = [offset, most - offset];
    // The area has all of the height that it could have used.
    let mut view = output.inner_rect;
    view.set_height(output.content_size.y);
    fade(ui.painter(), view, more, 0);
    let is_new = || !ui.input(|input| input.is_scrolling());
    if ui.rect_contains_pointer(view) && (wheel.is_some() || is_new()) {
        let wheel = Wheel {
            row: id,
            more,
            pass,
        };
        ui.data_mut(|data| data.insert_temp(Id::unique("wheel"), wheel));
    }
    let now = Last {
        widths,
        chosen,
        room,
        pass,
    };
    ui.data_mut(|data| data.insert_temp(id, now));
}

/// The gap between things of these widths, which is about as wide as `gap`. If possible, all of them fit. Otherwise the
/// last visible one is clearly cut, because a row that ends at a gap looks complete.
fn fitting(widths: &[f32], gap: f32, room: f32) -> f32 {
    let gaps = widths.len().saturating_sub(1) as f32;
    let rest = room - 2.0 * EDGE - widths.iter().sum::<f32>();
    if rest >= gaps * gap / 2.0 {
        return if gaps > 0.0 {
            gap.min(rest / gaps)
        } else {
            gap
        };
    }
    let near = (0..40).flat_map(|by| [gap - by as f32, gap + by as f32]);
    let mut cutting = near.filter(|one| *one >= gap / 2.0 && is_cut(widths, *one, room));
    cutting.next().unwrap_or(gap)
}

/// Whether one can see at the right end that a thing goes on there.
fn is_cut(widths: &[f32], gap: f32, room: f32) -> bool {
    let mut left = EDGE;
    widths.iter().any(|width| {
        let least = (0.3 * width).min(20.0);
        let is_here = left + least <= room && left + width - least >= room;
        left += width + gap;
        is_here
    })
}

/// Fades out both ends of something that scrolls, where it goes on for this long. The `axis` is 0 for a row and 1 for a
/// column.
pub fn fade(painter: &Painter, rect: Rect, more: [f32; 2], axis: usize) {
    let (min, max) = (rect.min[axis], rect.max[axis]);
    for (more, from, to) in [(more[0], min, min + FADE), (more[1], max, max - FADE)] {
        let share = (more / FADE).clamp(0.0, 1.0);
        if share == 0.0 {
            continue;
        }
        let mut mesh = Mesh::default();
        for (at, color) in [
            (from, ground().gamma_multiply(share)),
            (to, Color32::TRANSPARENT),
        ] {
            for mut corner in [rect.min, rect.max] {
                corner[axis] = at;
                mesh.colored_vertex(corner, color);
            }
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(1, 2, 3);
        painter.add(Shape::mesh(mesh));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;

    #[test]
    fn the_chosen_thing_stays_in_sight_when_there_is_less_room() {
        let show = |ui: &mut Ui, (room, chosen): &mut (f32, Rangef)| {
            ui.allocate_ui(vec2(*room, 100.0), |ui| {
                row(ui, "things", 8.0, false, |row| {
                    for k in 0..20 {
                        let (_, rect) = row.item(k == 9, |ui| ui.allocate_space(vec2(60.0, 40.0)));
                        if k == 9 {
                            *chosen = rect.x_range();
                        }
                    }
                });
            });
        };
        let mut gui = Harness::new_ui_state(show, (700.0, Rangef::NOTHING));
        for room in [700.0, 300.0, 500.0] {
            gui.state_mut().0 = room;
            gui.run();
            let Rangef { min, max } = gui.state().1;
            assert!(min > 0.0 && max < room, "from {min} to {max} in {room}");
        }
    }

    #[test]
    fn a_row_fits_or_is_cut_on_every_phone() {
        let rows: [(f32, &[f32]); 6] = [
            (6.0, &[132.0, 124.0, 91.0, 110.0, 122.0]),
            (8.0, &[84.0; 20]),
            (8.0, &[76.0, 76.0, 76.0, 76.0, 56.0]),
            (4.0, &[44.0; 12]),
            (6.0, &[92.0, 92.0, 56.0, 56.0, 56.0, 56.0, 56.0, 56.0]),
            (0.0, &[62.0, 58.0, 118.0, 104.0, 71.0, 66.0]),
        ];
        for (gap, widths) in rows {
            for room in 292..=412 {
                let room = room as f32;
                let used = fitting(widths, gap, room);
                let long = widths.iter().sum::<f32>() + used * (widths.len() - 1) as f32;
                assert!(
                    long + 2.0 * EDGE <= room + 0.01 || is_cut(widths, used, room),
                    "{widths:?} with {used} in {room}"
                );
                assert!(used < gap + 24.0, "{widths:?} with {used} in {room}");
            }
        }
    }

    #[test]
    fn things_move_together_if_all_of_them_fit_then() {
        assert_eq!(fitting(&[100.0, 100.0, 100.0], 6.0, 400.0), 6.0);
        assert_eq!(fitting(&[100.0, 100.0, 100.0], 6.0, 314.0), 4.0);
        assert!(fitting(&[100.0, 100.0, 100.0], 6.0, 311.0) > 6.0);
        assert_eq!(fitting(&[100.0], 6.0, 400.0), 6.0);
        assert_eq!(fitting(&[], 6.0, 400.0), 6.0);
    }
}
