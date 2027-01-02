//! What is tapped answers a little, and then everything is as it was.

use egui::{Pos2, Role, Shape, TouchPhase};

use super::animation::{show, watch};
use super::scene::at_scene;
use super::*;
use crate::nav::Step;
use crate::stir;

/// The corners of all pictures on the canvas of the collage.
fn corners(gui: &Gui) -> Vec<Vec<Pos2>> {
    corners_on(gui, gui.state().views.collages.canvas_on_screen())
}

fn corners_on(gui: &Gui, canvas: egui::Rect) -> Vec<Vec<Pos2>> {
    let on_canvas = |mesh: &egui::Mesh| {
        // Of a bird at the edge of a scene, there can be only a small part.
        let is_there = mesh.calc_bounds().intersects(canvas.shrink(1.0));
        is_there.then(|| {
            let corners = mesh.vertices.iter();
            corners.map(|one| one.pos - canvas.min.to_vec2()).collect()
        })
    };
    let of_picture = |shape: &Shape| match shape {
        Shape::Mesh(mesh) => on_canvas(mesh),
        _ => None,
    };
    let shapes = gui.output().shapes.iter();
    shapes
        .filter_map(|shape| of_picture(&shape.shape))
        .collect()
}

/// Which pictures are elsewhere, and how far their corners are from where they were.
fn moved_by(before: &[Vec<Pos2>], now: &[Vec<Pos2>]) -> Vec<f32> {
    assert_eq!(before.len(), now.len());
    let far = before.iter().zip(now).map(|(before, now)| {
        let both = before.iter().zip(now);
        both.map(|(before, now)| before.distance(*now))
            .fold(0.0, f32::max)
    });
    far.filter(|far| *far > 0.01).collect()
}

/// Whether the page asks for more frames.
fn goes_on(gui: &Gui) -> bool {
    let mut screens = gui.output().viewport_output.values();
    screens.any(|screen| screen.repaint_delay < Duration::from_millis(100))
}

/// Waits until nothing moves and the page asks for no more frames. What a slow computer finishes late, such as a better
/// cutout, can still arrange the birds anew after they have come to rest.
fn be_quiet(gui: &mut Gui) {
    for _ in 0..40 {
        rest(gui);
        let before = corners(gui);
        gui.run_steps(30);
        if !goes_on(gui) && corners(gui) == before {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("something goes on");
}

pub(super) fn tap_at(gui: &mut Gui, at: [f32; 2]) {
    touch(gui, TouchPhase::Start, at);
    touch(gui, TouchPhase::End, at);
}

#[test]
fn a_bird_of_a_collage_answers_and_its_neighbors_stay() {
    let mut gui = collages_at(60.0, PHONE);
    be_quiet(&mut gui);
    // The first tap opens the panel of the bird, and the second one closes it.
    for _ in 0..2 {
        assert!(!goes_on(&gui), "nobody taps, so nothing is drawn anew");
        let at = gui.state().views.collages.a_bird();
        let before = corners(&gui);
        let pose = birds(&gui);
        tap_at(&mut gui, at);
        assert_eq!(stir::count(&gui.ctx), 1);
        let mut far = 0.0_f32;
        for _ in 0..60 {
            gui.step();
            let all = moved_by(&before, &corners(&gui));
            assert!(all.len() <= 1, "{all:?}");
            far = all.into_iter().fold(far, f32::max);
            assert_eq!(moved(&pose, &birds(&gui)), 0);
        }
        assert!((0.5..20.0).contains(&far), "{far}");
        assert_eq!(corners(&gui), before);
        assert_eq!(stir::count(&gui.ctx), 0);
        be_quiet(&mut gui);
    }
}

#[test]
fn a_finger_that_moves_a_bird_gets_no_answer() {
    let mut gui = collages_at(60.0, PHONE);
    rest(&mut gui);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, TouchPhase::Start, at);
    for by in 1..10 {
        touch(&mut gui, TouchPhase::Move, [at[0] + 3.0 * by as f32, at[1]]);
    }
    touch(&mut gui, TouchPhase::End, [at[0] + 27.0, at[1]]);
    gui.step();
    assert_eq!(stir::count(&gui.ctx), 0);
}

#[test]
fn a_pattern_answers_where_it_is_tapped() {
    let mut gui = collages_at(60.0, PHONE);
    gui.state_mut().views.collages.choose_design(Kind::Rosette);
    be_quiet(&mut gui);
    let before = corners(&gui);
    let canvas = gui.state().views.collages.canvas_on_screen();
    tap_at(&mut gui, canvas.center().into());
    assert_eq!(stir::count(&gui.ctx), 1);
    gui.run_steps(3);
    // A part of the picture is painted above it.
    assert_eq!(corners(&gui).len(), before.len() + 1);
    gui.run_steps(60);
    assert_eq!(corners(&gui), before);
}

#[test]
fn a_picture_in_a_grid_gives_way_and_a_scrolling_finger_gets_no_answer() {
    let mut gui = analyzed_at(PHONE);
    let ctx = gui.ctx.clone();
    for act in [Action::Go(Place::Photos), Action::Selecting(true)] {
        gui.state_mut().apply(act, &ctx);
    }
    gui.run_steps(5);
    let mut tiles = gui.get_all_by_role(Role::ListBoxOption);
    let at = tiles.next().unwrap().rect().center();
    drop(tiles);
    touch(&mut gui, TouchPhase::Start, at.into());
    for by in 1..10 {
        touch(&mut gui, TouchPhase::Move, [at.x, at.y - 4.0 * by as f32]);
    }
    touch(&mut gui, TouchPhase::End, [at.x, at.y - 36.0]);
    gui.step();
    assert_eq!(stir::count(&gui.ctx), 0);
    gui.run_steps(60);
    tap_at(&mut gui, at.into());
    assert_eq!(stir::count(&gui.ctx), 1);
    gui.run_steps(60);
    assert_eq!(stir::count(&gui.ctx), 0);
}

#[test]
fn a_bird_in_its_photo_gets_a_little_larger() {
    let mut gui = gui_at(60.0, PHONE, Vec::new(), Folders::default());
    gui.state_mut().show_examples();
    gui.step();
    let ctx = gui.ctx.clone();
    let item = Item::bird(3, 0);
    let page = Action::Visit(Place::Photos, Step::Photo(item));
    gui.state_mut().apply(page, &ctx);
    gui.run_steps(60);
    let middle = gui.get_by_label_contains("Touch it to go closer").rect();
    tap_at(&mut gui, middle.center().into());
    assert_eq!(stir::count(&gui.ctx), 1);
    gui.run_steps(90);
    assert_eq!(stir::count(&gui.ctx), 0);
}

/// Taps something while the animation is paused. At most so many pictures move, and then they are where they were.
fn taps_while_paused(gui: &mut Gui, picture: &str, at: [f32; 2], most: usize) {
    let all = |gui: &Gui| corners_on(gui, gui.get_by_label_contains(picture).rect());
    // The birds come to rest in the picture at which it was paused. Until all have the meshes that were ordered before that,
    // some can still move by a pixel.
    let has_all = |gui: &Gui| {
        let collages = &gui.state().views.collages;
        match collages.shown_design() == Kind::Scene {
            true => collages.is_scene_done(),
            false => collages.can_all_move(),
        }
    };
    let mut before = all(gui);
    loop {
        wait_until(gui, has_all);
        gui.run_steps(30);
        let now = all(gui);
        let is_still = now == before && has_all(gui);
        before = now;
        if is_still {
            break;
        }
    }
    tap_at(gui, at);
    assert_eq!(stir::count(&gui.ctx), 1);
    let mut far = 0.0_f32;
    for _ in 0..70 {
        gui.step();
        let moved = moved_by(&before, &all(gui));
        assert!(moved.len() <= most, "{moved:?}");
        far = moved.into_iter().fold(far, f32::max);
    }
    assert!((0.3..20.0).contains(&far), "{far}");
    assert_eq!(all(gui), before);
    assert_eq!(stir::count(&gui.ctx), 0);
}

#[test]
fn a_bird_in_a_scene_answers() {
    let mut gui = at_scene(60.0, PHONE);
    click(&mut gui, "Pause");
    gui.run_steps(10);
    let (_, at) = gui.state().views.collages.birds_in_scene()[0];
    // The bird and its reflection.
    taps_while_paused(&mut gui, "Scene: ", at, 2);
}

#[test]
fn birds_and_decorations_of_a_collage_that_moves_answer() {
    let mut gui = collages_at(60.0, PHONE);
    rest(&mut gui);
    decorate(&mut gui, "Moon");
    show(&mut gui, "Design");
    click(&mut gui, "Natural");
    settle(&mut gui);
    watch(&mut gui, 20);
    click(&mut gui, "Pause");
    gui.run_steps(10);
    let collages = |gui: &Gui| {
        let all = &gui.state().views.collages;
        [all.a_point_of_decoration(Decoration::Moon), all.a_bird()]
    };
    for at in collages(&gui) {
        taps_while_paused(&mut gui, ": 20 birds", at, 1);
    }
}
