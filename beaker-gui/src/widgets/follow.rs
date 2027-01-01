//! Scrolling that stays with the finger. `ScrollArea` moves its content by the way of a finger or a wheel only in the next
//! frame, so the content is one frame more behind the finger than necessary.

use egui::{scroll_area::State, Id, IdSalt, Rect, ScrollArea, Ui};

use super::finger;
use super::row::Wheel;
use crate::frame::keyboard;

/// Where the content of a `ScrollArea` is while it follows a finger or a wheel.
#[derive(Debug, Clone, Default)]
pub struct Follow {
    offset: Option<f32>,
    /// How far one can scroll.
    pub most: f32,
}

impl Follow {
    /// Where to scroll to in this frame. It leaves the momentum and what is beyond the edges to `ScrollArea`. `id` is the
    /// salt of the area, and `view` where it is.
    pub fn next(&mut self, ui: &Ui, id: Id, view: Rect) -> Option<f32> {
        let id = ui.make_persistent_id(IdSalt::new(id));
        let area = id.with("area");
        let is_dragged = ui.ctx().is_being_dragged(area);
        let by = if is_dragged {
            ui.input(|input| input.pointer.delta().y) + finger::take(ui, area)
        } else if ui.ctx().dragged_id().is_none()
            && ui.rect_contains_pointer(view)
            && !Wheel::of(ui).is_some_and(|wheel| wheel.moves(ui))
        {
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

    /// After something else has scrolled.
    pub fn forget(&mut self) {
        self.offset = None;
    }
}

/// Shows something that scrolls up and down. `goal` is where to scroll to. The contents get the part that is visible.
/// Returns their height.
pub fn scroll(
    ui: &mut Ui,
    name: &str,
    goal: Option<f32>,
    has_bar: bool,
    contents: impl FnOnce(&mut Ui, Rect),
) -> f32 {
    use egui::scroll_area::ScrollBarVisibility::{AlwaysHidden, VisibleWhenNeeded};
    let id = ui.scope_id().with(name);
    let view = ui.available_rect_before_wrap();
    let mut follow = ui
        .data(|data| data.get_temp::<Follow>(id))
        .unwrap_or_default();
    if goal.is_some() {
        follow.forget();
    }
    let mut area = ScrollArea::vertical()
        .auto_shrink(false)
        .min_scrolled_height(0.0)
        .id_salt(id)
        // Above a keyboard, a field has its place at once.
        .animated(keyboard(ui) == 0.0)
        .scroll_bar_visibility(if has_bar {
            VisibleWhenNeeded
        } else {
            AlwaysHidden
        });
    if let Some(offset) = goal.or_else(|| follow.next(ui, id, view)) {
        area = area.vertical_scroll_offset(offset);
    }
    let drag = ui.make_persistent_id(IdSalt::new(id)).with("area");
    let output = area.show_viewport(ui, |ui, visible| {
        finger::inside(ui, drag, |ui| contents(ui, visible));
    });
    follow.most = (output.content_size.y - output.inner_rect.height()).max(0.0);
    ui.data_mut(|data| data.insert_temp(id, follow));
    output.content_size.y
}
