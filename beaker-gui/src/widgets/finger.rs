//! Fingers on what moves only to the side, such as a knob, a slider, or a row, inside something that scrolls up and down.
//! A finger that moves up or down scrolls, wherever it was put down.

use egui::{vec2, Event, Id, Pos2, Rangef, Response, Ui, Vec2};

/// How far a finger moves until it is clear what it wants.
const CLEAR: f32 = 8.0;

#[derive(Clone, Copy, PartialEq)]
enum Way {
    /// It is not clear yet.
    Open,
    Side,
    Scroll,
}

#[derive(Clone, Copy)]
struct Press {
    /// Where it began. For a finger that moves to the side, that is where this was clear, so that nothing jumps.
    at: Pos2,
    /// What the thing was set to.
    value: f32,
    is_finger: bool,
    way: Way,
}

impl Press {
    /// The one on `id`, after this frame. `value` is for a new one.
    fn of(ui: &Ui, id: Id, value: f32) -> Option<(Self, Pos2)> {
        let (to, origin, is_new, is_down, is_finger) = ui.input(|input| {
            let pointer = &input.pointer;
            let is_touch = |event: &Event| matches!(event, Event::Touch { .. });
            (
                // A finger that lets go has no latest position.
                pointer.interact_pos(),
                pointer.press_origin(),
                pointer.any_pressed(),
                pointer.any_down(),
                input.any_touches() || input.events.iter().any(is_touch) || crate::is_finger(),
            )
        });
        let id = id.with("press");
        // One that lets go in the same frame began nowhere.
        let mut press = match origin.or(to).filter(|_| is_new) {
            Some(at) => Self {
                at,
                value,
                is_finger,
                way: Way::Open,
            },
            None => ui.data(|data| data.get_temp(id))?,
        };
        let to = to?;
        let moved = to - press.at;
        // What is handed over in the last frame would never be let go.
        let is_open = press.way == Way::Open && press.is_finger && is_down;
        if is_open && moved.abs().max_elem() >= CLEAR {
            if moved.x.abs() > moved.y.abs() {
                press.way = Way::Side;
                press.at.x += CLEAR.copysign(moved.x);
            } else {
                press.way = Way::Scroll;
                if let Some(area) = ui.data(|data| data.get_temp::<Id>(around())) {
                    // From now on, the finger drags the area, which also gets what it has moved by already.
                    ui.ctx().set_dragged_id(area);
                    let by = moved.y - CLEAR.copysign(moved.y);
                    ui.data_mut(|data| data.insert_temp(area, by));
                }
            }
        }
        ui.data_mut(|data| data.insert_temp(id, press));
        Some((press, to))
    }
}

/// How something is being dragged.
pub struct Drag {
    /// What it was set to in the beginning.
    pub from: f32,
    /// How far it was dragged. For a finger, only what is to the side counts.
    pub by: Vec2,
    /// The mouse or the finger has let go.
    pub is_done: bool,
}

/// Call it in every frame for what can be clicked and dragged and is set to `value`. A finger drags only after it has moved
/// to the side.
pub fn drag(ui: &Ui, response: &Response, value: f32) -> Option<Drag> {
    let is_done = response.drag_stopped();
    let is_down = response.is_pointer_button_down_on();
    if !(is_down || response.dragged() || response.clicked() || is_done) {
        return None;
    }
    let (press, to) = Press::of(ui, response.id, value)?;
    let has_begun = match press.is_finger {
        true => press.way == Way::Side,
        false => response.dragged() || is_done,
    };
    let by = to - press.at;
    has_begun.then_some(Drag {
        from: press.value,
        by: if press.is_finger { vec2(by.x, 0.0) } else { by },
        is_done,
    })
}

/// The same for a `value` from 0 to 1 on a `line`, and whether it is still being held. A mouse brings it to where it
/// clicks. A finger only moves it from where it is, because one that scrolls or taps can be anywhere on the line.
pub fn slide(ui: &Ui, response: &Response, value: f32, line: Rangef) -> Option<(f32, bool)> {
    let drag = drag(ui, response, value);
    let pointer = response.interact_pointer_pos()?;
    let press = ui.data(|data| data.get_temp::<Press>(response.id.with("press")));
    let (value, is_held) = if press.is_some_and(|press| press.is_finger) {
        let drag = drag?;
        (drag.from + drag.by.x / line.span(), !drag.is_done)
    } else {
        let is_held = !response.drag_stopped() && !response.clicked();
        ((pointer.x - line.min) / line.span(), is_held)
    };
    Some((value.clamp(0.0, 1.0), is_held))
}

/// For a row that is dragged as `area`.
pub fn pass_on(ui: &Ui, area: Id) {
    if ui.ctx().is_being_dragged(area) {
        Press::of(ui, area, 0.0);
    }
}

/// Where the area is kept that scrolls up and down around what is being shown.
fn around() -> Id {
    Id::unique("scrolls up and down")
}

/// Shows `contents` inside `area`.
pub fn inside<R>(ui: &mut Ui, area: Id, contents: impl FnOnce(&mut Ui) -> R) -> R {
    let before = ui.data(|data| data.get_temp::<Id>(around()));
    ui.data_mut(|data| data.insert_temp(around(), area));
    let result = contents(ui);
    ui.data_mut(|data| {
        data.remove::<Id>(around());
        if let Some(before) = before {
            data.insert_temp(around(), before);
        }
    });
    result
}

/// What `area` got.
pub fn take(ui: &Ui, area: Id) -> f32 {
    ui.data_mut(|data| data.remove_temp(area)).unwrap_or(0.0)
}

#[cfg(test)]
pub mod tests {
    use egui::{pos2, Modifiers, PointerButton, Rect, TouchPhase};
    use egui_kittest::Harness;

    use super::*;
    use crate::widgets::{dial, histogram, knob, row, scroll, Slider, Turned, KNOB};

    /// A finger on a phone.
    pub fn touch<State>(gui: &mut Harness<State>, phase: TouchPhase, at: [f32; 2]) {
        let pos = at.into();
        gui.event(Event::Touch {
            device_id: egui::TouchDeviceId(0),
            id: egui::TouchId(0),
            phase,
            pos,
            force: None,
        });
        match phase {
            TouchPhase::Start => {
                gui.event(Event::PointerMoved(pos));
                gui.event(button(pos, true));
            }
            TouchPhase::Move => gui.event(Event::PointerMoved(pos)),
            // In a browser, both come in the same frame.
            _ => {
                let events = [button(pos, false), Event::PointerGone];
                gui.input_mut().events.extend(events);
                gui.run_steps(2);
            }
        }
        gui.step();
    }

    pub fn button(pos: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    const SLIDER: usize = 0;
    const TURNED: usize = 1;
    const LIMIT: usize = 2;
    const DIAL: usize = 3;
    const ROW: usize = 4;

    /// A page with everything that moves only to the side.
    #[derive(Debug, Clone, PartialEq)]
    struct Page {
        slider: f32,
        knob: f32,
        limit: Option<f32>,
        range: Option<[f32; 2]>,
        /// How often a value was final.
        done: usize,
    }

    /// The page, where its things are, how far it has scrolled, and where its row begins.
    type Shown = (Page, [Rect; 5], f32, f32);

    fn show(ui: &mut Ui, (page, places, top, left): &mut Shown) {
        if ui.ctx().cumulative_pass_nr() == 0 {
            // The fonts are there in the next frame.
            return crate::style::apply(ui.ctx());
        }
        scroll(ui, "page", None, true, |ui, visible| {
            *top = visible.top();
            ui.add_space(200.0);
            let mut place = |k: usize, ui: &mut Ui, show: &mut dyn FnMut(&mut Ui)| {
                places[k] = ui.scope(|ui| show(ui)).response.rect;
            };
            place(SLIDER, ui, &mut |ui| {
                let slider = Slider {
                    name: "Size",
                    value: page.slider,
                    text: "Size",
                    is_own: false,
                    step: 0.1,
                    ends: ["", ""],
                };
                if let Some((value, is_held)) = slider.show(ui) {
                    page.slider = value;
                    page.done += usize::from(!is_held);
                }
            });
            place(TURNED, ui, &mut |ui| {
                let range = [0.0, 1.0, 0.1];
                match knob(ui, KNOB.x, "Space", "", page.knob, range, false, false) {
                    Some(Turned::To(value)) => page.knob = value,
                    Some(Turned::Done(value)) => (page.knob, page.done) = (value, page.done + 1),
                    Some(Turned::Reset) | None => {}
                }
            });
            place(LIMIT, ui, &mut |ui| {
                histogram(ui, "Blur", &[1, 2, 3], &mut page.limit, &[], "All");
            });
            place(DIAL, ui, &mut |ui| {
                dial(ui, "Direction", &[1, 2, 3, 4], &mut page.range, 120.0);
            });
            place(ROW, ui, &mut |ui| {
                row(ui, "chips", 6.0, false, |row| {
                    *left = row.ui.min_rect().left();
                    for _ in 0..20 {
                        row.item(false, |ui| ui.button("As in the photo"));
                    }
                });
            });
            ui.add_space(1000.0);
        });
    }

    fn page() -> (Harness<'static, Shown>, Page) {
        let page = Page {
            slider: 0.5,
            knob: 0.5,
            limit: Some(50.0),
            range: None,
            done: 0,
        };
        let shown = (page.clone(), [Rect::NOTHING; 5], 0.0, 0.0);
        let builder = Harness::builder().with_size([390.0, 800.0]);
        let builder = builder.with_step_dt(1.0 / 60.0);
        let mut gui = builder.build_ui_state(show, shown);
        // It has a touch screen only after the first touch.
        touch(&mut gui, TouchPhase::Start, [5.0, 5.0]);
        touch(&mut gui, TouchPhase::End, [5.0, 5.0]);
        (gui, page)
    }

    /// Moves a finger from `at` by `by`, in six steps.
    fn swipe(gui: &mut Harness<Shown>, at: Pos2, by: Vec2) {
        touch(gui, TouchPhase::Start, at.into());
        for k in 1..=6 {
            touch(gui, TouchPhase::Move, (at + by * k as f32 / 6.0).into());
        }
        gui.step();
    }

    /// Lets go after a rest, so that nothing goes on moving.
    fn lift(gui: &mut Harness<Shown>, at: Pos2) {
        gui.run_steps(12);
        touch(gui, TouchPhase::End, at.into());
        gui.run_steps(3);
    }

    #[test]
    fn a_finger_scrolls_wherever_it_was_put_down() {
        for k in [SLIDER, TURNED, LIMIT, DIAL, ROW] {
            for by in [vec2(0.0, -90.0), vec2(0.0, 30.0), vec2(40.0, -90.0)] {
                let (mut gui, before) = page();
                // Something to scroll back to.
                swipe(&mut gui, pos2(200.0, 150.0), vec2(0.0, -60.0));
                lift(&mut gui, pos2(200.0, 90.0));
                let (top, at) = (gui.state().2, gui.state().1[k].center());
                assert!(top > 0.0);
                swipe(&mut gui, at, by);
                let moved = top - gui.state().2;
                let clear = by.y - CLEAR.copysign(by.y);
                assert!((moved - clear).abs() < 1.0, "{k}: {moved} by {by}");
                lift(&mut gui, at + by);
                assert_eq!(gui.state().0, before, "{k} by {by}");
            }
        }
    }

    #[test]
    fn a_finger_to_the_side_changes_the_value() {
        for by in [vec2(60.0, 0.0), vec2(60.0, -40.0), vec2(-60.0, 40.0)] {
            let far = by.x - CLEAR.copysign(by.x);
            for k in [SLIDER, TURNED, LIMIT, DIAL, ROW] {
                let (mut gui, before) = page();
                let place = gui.state().1[k];
                let left = gui.state().3;
                // Away from the handle, which doesn't jump to the finger.
                let at = match k {
                    SLIDER | LIMIT => place.left_center() + vec2(70.0, 0.0),
                    _ => place.center(),
                };
                swipe(&mut gui, at, by);
                // Then it can go anywhere.
                let end = at + by + vec2(0.0, 50.0);
                touch(&mut gui, TouchPhase::Move, end.into());
                lift(&mut gui, end);
                let (after, _, top, now) = gui.state();
                assert_eq!(*top, 0.0, "{k} by {by}");
                let is_near = |from: f32, to: f32| (to - from - far).abs() < 2.0;
                match k {
                    SLIDER => {
                        let long = place.width() - 66.0;
                        assert!(is_near(0.5 * long, after.slider * long), "{after:?}");
                        assert_eq!(after.done, 1);
                    }
                    TURNED => {
                        assert!(is_near(0.5 * 230.0, after.knob * 230.0), "{after:?}");
                        assert_eq!(after.done, 1);
                    }
                    LIMIT => {
                        let to = after.limit.unwrap() / 100.0 * place.width();
                        assert!(is_near(0.5 * place.width(), to), "{after:?}");
                    }
                    DIAL => assert!(after.range.is_some()),
                    _ => {
                        // It is at its beginning.
                        assert!(by.x > 0.0 || now - left < -50.0, "{now} from {left}");
                        assert_eq!(*after, before);
                    }
                }
            }
        }
    }

    #[test]
    fn a_tap_moves_nothing_and_a_mouse_does_as_before() {
        let (mut gui, before) = page();
        let places = gui.state().1;
        for k in [SLIDER, TURNED, LIMIT] {
            let at = places[k].left_center() + vec2(40.0, 0.0);
            // A finger is never quite still.
            touch(&mut gui, TouchPhase::Start, at.into());
            touch(&mut gui, TouchPhase::Move, (at + vec2(3.0, 2.0)).into());
            touch(&mut gui, TouchPhase::End, (at + vec2(3.0, 2.0)).into());
            assert_eq!(gui.state().0, before, "{k}");
        }
        // A slow computer sees a whole tap in one frame, and with a mouse it does not matter what was there before.
        let at = places[SLIDER].left_center() + vec2(40.0, 0.0);
        let finger = |phase| Event::Touch {
            device_id: egui::TouchDeviceId(0),
            id: egui::TouchId(0),
            phase,
            pos: at,
            force: None,
        };
        let tap = [
            button(at, true),
            finger(TouchPhase::Start),
            button(at, false),
        ];
        let tap = tap
            .into_iter()
            .chain([Event::PointerGone, finger(TouchPhase::End)]);
        gui.input_mut().events.extend(tap);
        gui.run_steps(2);
        assert_eq!(gui.state().0, before);
        let click = [Event::PointerMoved(at), button(at, true), button(at, false)];
        gui.input_mut().events.extend(click);
        gui.run_steps(2);
        assert!(gui.state().0.slider < 0.1);
        gui.state_mut().0 = before.clone();
        // It moves far enough only in the frame in which it lets go.
        let at = places[SLIDER].center();
        touch(&mut gui, TouchPhase::Start, at.into());
        touch(&mut gui, TouchPhase::Move, (at + vec2(0.0, 7.0)).into());
        let end = at + vec2(0.0, 20.0);
        gui.input_mut().events.push(Event::PointerMoved(end));
        touch(&mut gui, TouchPhase::End, end.into());
        assert_eq!(gui.ctx.dragged_id(), None);
        assert_eq!(gui.state().0, before);
        let mut mouse = |at: Pos2, by: Vec2| {
            for event in [Event::PointerMoved(at), button(at, true)] {
                gui.event(event);
                gui.step();
            }
            gui.event(Event::PointerMoved(at + by));
            gui.step();
            gui.event(button(at + by, false));
            gui.step();
            gui.state().0.clone()
        };
        let line = places[SLIDER];
        let after = mouse(pos2(line.left() + 33.0, line.center().y), Vec2::ZERO);
        assert!(after.slider < 0.01, "{after:?}");
        let after = mouse(places[TURNED].center(), vec2(0.0, -46.0));
        assert!((after.knob - 0.7).abs() < 0.01, "{after:?}");
        let bars = places[LIMIT];
        let after = mouse(
            bars.left_center() + vec2(0.2 * bars.width(), 0.0),
            Vec2::ZERO,
        );
        assert_eq!(after.limit, Some(20.0));
        assert_eq!(gui.state().2, 0.0);
    }
}
