//! What a person does to one bird of a scene changes that bird, and nothing else.

use std::collections::{BTreeMap, BTreeSet};

use beaker::collage::Point;
use beaker_animation::scene::paint::Look;
use egui::TouchPhase::{End, Move, Start};

use super::scene::at_scene;
use super::*;

/// Every bird as it is in the first frame, with its shadow and the rings around it.
fn birds(gui: &Gui) -> BTreeMap<usize, Vec<Vec<Point>>> {
    let mut birds = BTreeMap::<_, Vec<_>>::new();
    let mut last = (0, 0);
    for (look, points) in gui.state().views.collages.scene_begins() {
        if let Look::Foot(bird) = look {
            last = (bird, points.len() + 1);
        }
        if last.1 > 0 {
            last.1 -= 1;
            birds.entry(last.0).or_default().push(points);
        }
    }
    birds
}

/// The birds of which something is different.
fn changed(gui: &Gui, before: &BTreeMap<usize, Vec<Vec<Point>>>) -> BTreeSet<usize> {
    let now = birds(gui);
    let all = before.keys().chain(now.keys());
    let changed = all.filter(|bird| now.get(bird) != before.get(bird));
    gather(changed.copied())
}

fn foot(gui: &Gui, bird: u32) -> [f32; 2] {
    gui.state().views.collages.feet_in_scene()[&bird]
}

fn away(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Carries a bird with a finger, which doesn't come up again, and checks that the bird stays under it.
fn carry(gui: &mut Gui, bird: u32, by: [f32; 2]) -> [f32; 2] {
    let at = place(gui, bird);
    touch(gui, Start, at);
    let (mut off, mut finger) = (None, at);
    for k in 1..=20 {
        let part = k as f32 / 20.0;
        finger = [at[0] + part * by[0], at[1] + part * by[1]];
        touch(gui, Move, finger);
        // Before that, it could still be a tap.
        if (part * by[0]).hypot(part * by[1]) > 9.0 {
            let foot = foot(gui, bird);
            let now = [foot[0] - finger[0], foot[1] - finger[1]];
            let off = *off.get_or_insert(now);
            assert!(away(off, now) < 3.0, "it was at {off:?} and is at {now:?}");
        }
    }
    finger
}

fn place(gui: &Gui, bird: u32) -> [f32; 2] {
    let all = gui.state().views.collages.birds_in_scene();
    all.into_iter().find(|(own, _)| *own == bird).unwrap().1
}

/// A bird that doesn't only pass by, because that one may be at the edge or gone when a finger comes.
fn one_that_stays(gui: &Gui) -> u32 {
    let collages = &gui.state().views.collages;
    let mut all = collages.birds_in_scene().into_iter().map(|(bird, _)| bird);
    all.find(|bird| !collages.passes_by(*bird)).unwrap()
}

fn select(gui: &mut Gui, bird: u32) {
    if gui.state().views.collages.selected() != Some(bird) {
        let at = place(gui, bird);
        touch(gui, Start, at);
        touch(gui, End, at);
        gui.run_steps(3);
    }
    assert_eq!(gui.state().views.collages.selected(), Some(bird));
}

fn undo(gui: &mut Gui) {
    click(gui, "Undo");
    settle(gui);
}

#[test]
fn a_change_of_one_bird_in_a_scene_leaves_the_others_alone() {
    let size = [1280.0, 800.0];
    let mut gui = at_scene(30.0, size);
    click(&mut gui, "Pause");
    click(&mut gui, "Shuffle");
    settle(&mut gui);
    let all = gui.state().views.collages.birds_in_scene();
    let all = Vec::from_iter(all.into_iter().map(|(bird, _)| bird));
    for (k, what) in ["carry", "+", "−", "Flip", "stay"].into_iter().enumerate() {
        let before = birds(&gui);
        // Those that go around can't be turned.
        let mut others = all.iter().copied().cycle().skip(k).take(all.len());
        let bird = others.find(|bird| {
            select(&mut gui, *bird);
            match what {
                "Flip" => sees(&gui, "Flip"),
                "stay" => {
                    let actor = gui.state().views.collages.acting(*bird);
                    actor.way != beaker_animation::Way::Stay
                        && actor.ways.contains(&beaker_animation::Way::Stay)
                }
                _ => true,
            }
        });
        let bird = bird.expect("some birds stay in their places");
        match what {
            "carry" => {
                let to = carry(&mut gui, bird, [-12.0, -14.0]);
                touch(&mut gui, End, to);
            }
            "stay" => {
                open_tab(&mut gui, "What it does");
                click(&mut gui, "Stays");
            }
            what => click(&mut gui, what),
        }
        let at = foot(&gui, bird);
        let passes_by = gui.state().views.collages.passes_by(bird);
        settle(&mut gui);
        assert_eq!(gui.state().views.collages.selected(), Some(bird));
        let now = changed(&gui, &before);
        let told = format!("{what} of {bird} at {size:?}: {now:?}");
        assert!(gui.state().views.collages.blends(), "{told}");
        if what == "stay" {
            assert_eq!(
                gui.state().views.collages.acting(bird).way,
                beaker_animation::Way::Stay
            );
            assert!(now.len() <= 1, "{told}");
        } else {
            assert_eq!(now.len(), 1, "{told}");
            // It stays where it seemed to be, or sits on what is there. One that passed by circles around this point.
            let is_there = away(at, foot(&gui, bird)) < 0.03 * size[1];
            assert!(is_there || passes_by, "{told}");
        }
        undo(&mut gui);
        assert!(changed(&gui, &before).is_empty(), "{told}");
    }
}

#[test]
fn a_bird_of_a_scene_can_be_as_beaker_had_it() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    click(&mut gui, "Pause");
    // The next ones begin with their first frame.
    click(&mut gui, "Shuffle");
    settle(&mut gui);
    let before = birds(&gui);
    let (bird, _) = gui.state().views.collages.birds_in_scene()[0];
    let to = carry(&mut gui, bird, [60.0, -40.0]);
    touch(&mut gui, End, to);
    settle(&mut gui);
    click(&mut gui, "+");
    click(&mut gui, "+");
    settle(&mut gui);
    assert_eq!(changed(&gui, &before).len(), 1);
    click(&mut gui, "Reset bird");
    settle(&mut gui);
    assert!(changed(&gui, &before).is_empty());
    assert!(gui.query_by_label("Reset bird").is_none());
}

/// Nobody has to wait for the studio to go on.
#[test]
fn birds_can_be_moved_while_the_next_scene_is_made() {
    let size = PHONE;
    let mut gui = at_scene(30.0, size);
    click(&mut gui, "Pause");
    let mut all = gui.state().views.collages.birds_in_scene();
    all.retain(|(bird, _)| !gui.state().views.collages.passes_by(*bird));
    let mut feet = Vec::new();
    for (bird, _) in all.into_iter().take(3) {
        let to = carry(&mut gui, bird, [16.0, -18.0]);
        touch(&mut gui, End, to);
        assert_eq!(gui.state().views.collages.selected(), Some(bird));
        feet.push((bird, foot(&gui, bird)));
    }
    settle(&mut gui);
    for (bird, at) in feet {
        let now = foot(&gui, bird);
        assert!(away(at, now) < 0.03 * size[1], "{bird}: {at:?} {now:?}");
    }
}

/// Whatever it stood or sat on before, it doesn't hop when the finger lets go of it, and no other bird fades for that.
#[test]
fn a_bird_stays_as_it_is_when_a_finger_lets_go_of_it() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    let mut all = gui.state().views.collages.birds_in_scene();
    all.retain(|(bird, _)| !gui.state().views.collages.passes_by(*bird));
    // Some of them walk, and others sit on the wire. Each one gets its own place on the sand or in the sky, so that none is hidden
    // behind the others.
    let places = [
        [300.0, 160.0],
        [440.0, 520.0],
        [580.0, 160.0],
        [720.0, 520.0],
    ];
    for ((bird, _), to) in all.into_iter().zip(places) {
        let at = place(&gui, bird);
        let finger = carry(&mut gui, bird, [to[0] - at[0], to[1] - at[1]]);
        // It gets larger or smaller with the distance, and this point of its box stays where it is.
        let held = |gui: &Gui| gui.state().views.collages.held_at(bird);
        let (before, at) = (held(&gui), foot(&gui, bird));
        touch(&mut gui, End, finger);
        settle(&mut gui);
        let now = held(&gui);
        let told = format!("{bird} at {to:?}: {before:?} {now:?}");
        assert!(away(before, now) < 0.15, "{told}");
        assert!(away(at, foot(&gui, bird)) < 0.03 * 800.0, "{told}");
        assert!(gui.state().views.collages.blends(), "{told}");
    }
}

/// A bird that somebody has put somewhere stays there, unless they want the best places for all.
#[test]
fn only_auto_position_moves_a_bird_that_was_put_somewhere() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    click(&mut gui, "Pause");
    let bird = one_that_stays(&gui);
    let to = carry(&mut gui, bird, [90.0, -70.0]);
    touch(&mut gui, End, to);
    settle(&mut gui);
    click(&mut gui, "Done");
    let wish = |gui: &Gui| gui.state().views.collages.wish_of_scene();
    let at = wish(&gui).hands[&bird].at;
    assert!(at.is_some());
    click(&mut gui, "Shuffle");
    settle(&mut gui);
    assert_eq!(wish(&gui).hands[&bird].at, at);
    assert!(foot(&gui, bird)[0].is_finite(), "it is there");
    click(&mut gui, "Auto position");
    settle(&mut gui);
    assert!(wish(&gui).hands.is_empty());
}

/// A finger can go further than the picture, but nobody loses a bird there.
#[test]
fn a_bird_of_a_scene_stays_in_the_picture() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    click(&mut gui, "Pause");
    let bird = one_that_stays(&gui);
    for by in [[0.0, -900.0], [-1400.0, 0.0], [1400.0, 900.0]] {
        let at = place(&gui, bird);
        touch(&mut gui, Start, at);
        for part in [0.02, 0.05, 1.0, 1.0] {
            touch(&mut gui, Move, [at[0] + part * by[0], at[1] + part * by[1]]);
        }
        touch(&mut gui, End, [at[0] + by[0], at[1] + by[1]]);
        settle(&mut gui);
        let here = gui.state().views.collages.birds_in_scene();
        assert!(here.iter().any(|(own, _)| *own == bird), "{by:?}: {here:?}");
    }
}

/// The same in a collage of each kind.
#[test]
fn a_bird_of_a_collage_can_be_as_beaker_had_it() {
    let mut gui = collages_at(30.0, [1280.0, 800.0]);
    for design in [Kind::Circle, Kind::Branch, Kind::Group] {
        gui.state_mut().views.collages.choose_design(design);
        settle(&mut gui);
        let before = super::birds(&gui);
        let at = gui.state().views.collages.a_bird();
        let by = inward(&gui, at, [40.0, 30.0]);
        drag(&mut gui, at, by, false);
        settle(&mut gui);
        for what in ["+", "Flip", "−"] {
            click(&mut gui, what);
            settle(&mut gui);
        }
        assert_eq!(moved(&before, &super::birds(&gui)), 1, "{design:?}");
        click(&mut gui, "Reset bird");
        settle(&mut gui);
        assert_eq!(moved(&before, &super::birds(&gui)), 0, "{design:?}");
    }
}

#[test]
fn the_actions_of_a_bird_fit_on_a_short_phone() {
    let size = [390.0, 660.0];
    let mut gui = collages_at(30.0, size);
    click(&mut gui, "Natural");
    settle(&mut gui);
    open_tab(&mut gui, "Birds");
    choose_in_row(&mut gui, "Killdeer");
    let seat = gui.state().views.collages.held.unwrap();
    // Only the controls depend on the design. Keep the same bird and the same plan.
    gui.bench.hold("picture");
    for kind in Kind::ALL.into_iter().filter(|kind| kind.can_move()) {
        let page = &mut gui.state_mut().views.collages;
        page.choose_design(kind);
        page.hold(seat);
        press(&mut gui, Key::Equals);
        let mut places = Vec::new();
        for name in gui.state().views.collages.bird_actions() {
            let at = gui.get_by_label(&name).rect();
            let fits = at.left() >= 0.0
                && at.right() <= size[0]
                && at.top() >= 0.0
                && at.bottom() <= size[1];
            assert!(
                fits && at.height() >= 44.0 && at.width() >= 44.0,
                "{kind:?} {name}: {at:?}"
            );
            assert!(
                places
                    .iter()
                    .all(|other| !at.intersect(*other).is_positive()),
                "{kind:?} {name}: {at:?} {places:?}"
            );
            places.push(at);
        }
    }
}

#[test]
fn a_moving_collage_changes_only_the_way_of_the_chosen_bird() {
    use beaker_animation::Way;
    let mut gui = collages_at(30.0, [390.0, 660.0]);
    click(&mut gui, "Natural");
    settle(&mut gui);
    click(&mut gui, "Pause");
    let page = &gui.state().views.collages;
    let before = page.places_now();
    let seat = page
        .chosen()
        .into_iter()
        .find(|&n| page.acting(n).ways.contains(&Way::Leave))
        .unwrap();
    gui.state_mut().views.collages.hold(seat);
    step(&mut gui);
    if !sees(&gui, Way::Leave.description()) {
        open_tab(&mut gui, "What it does");
    }
    click(&mut gui, Way::Leave.description());
    settle(&mut gui);
    let page = &gui.state().views.collages;
    assert_eq!(page.places_now(), before);
    for &n in before.keys() {
        assert_eq!(page.acting(n).way == Way::Leave, n == seat);
    }
    undo(&mut gui);
    assert_eq!(gui.state().views.collages.acting(seat).way, Way::Stay);
    assert_eq!(gui.state().views.collages.places_now(), before);
}
