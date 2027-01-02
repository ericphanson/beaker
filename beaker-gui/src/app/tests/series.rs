//! The two sides of a series: the best shot is always at the left or above, and the shot in front at the right or below.

use beaker::photo::Source;

use super::*;

const DESK: [f32; 2] = [1280.0, 800.0];

/// 15 shots of an egret, of which the third is the sharpest and the sixth the second sharpest. The limit for the detail
/// can leave out the third.
fn shots(size: [f32; 2]) -> Gui<'static> {
    let mut gui = gui(size, Vec::new(), Folders::default());
    let source = |k| Source {
        path: format!("/birds/marsh/{k}.jpg").into(),
        relative: format!("{k}.jpg").into(),
    };
    let found = Found {
        photos: (0..15).map(source).collect(),
        ..Found::default()
    };
    let app = gui.state_mut();
    app.paths = vec!["/birds/marsh".into()];
    app.status.begin();
    let answers = found.photos.iter().enumerate().map(|(k, source)| {
        let blur = [(2, 5.0), (5, 10.0)].into_iter().find(|own| own.0 == k);
        let mut bird = bird(Some(EGRET), blur.map_or(40.0 + k as f32, |own| own.1), 0.0);
        if k == 5 {
            bird.sharpness.as_mut().unwrap().sharpness.detail = Some(30.0);
        }
        let record = record(source, (2023, 5, 1), k as u32, vec![bird]);
        News::Analyzed(k, Ok(record))
    });
    let answers = Vec::from_iter(answers);
    let known = News::Known(Known::default());
    send(&mut gui, [News::Found(Arc::new(found)), known]);
    send(&mut gui, answers.into_iter().chain([News::Ended(Ok(()))]));
    gui
}

fn act(gui: &mut Gui, action: Action) {
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(action, &ctx);
    step(gui);
}

/// What a screen reader says about the pictures, from the left to the right or from the top to the bottom.
fn sides(gui: &Gui) -> Vec<String> {
    let images = gui.query_all_by_role(egui::Role::Image);
    let images =
        images.filter_map(|image| Some((image.rect().min, image.accesskit_node().label()?)));
    let mut shots = Vec::from_iter(images.filter(|(_, name)| name.starts_with("Shot ")));
    shots.sort_by(|(a, _), (b, _)| (a.x + a.y).total_cmp(&(b.x + b.y)));
    shots.into_iter().map(|(_, name)| name).collect()
}

#[track_caller]
fn assert_sides(gui: &Gui, best: usize, front: usize) {
    let expected = [
        format!("Shot {best}, for comparison"),
        format!("Shot {front}"),
    ];
    assert_eq!(sides(gui), expected);
    let Some(Step::Series(0, photo)) = gui.state().nav.steps().last() else {
        panic!("this is not the series");
    };
    assert_eq!(photo + 1, front, "keys and buttons are about another shot");
}

/// Touches a shot in the film.
fn touch_film(gui: &mut Gui, shot: usize) {
    let name = format!("Shot {shot} of 15");
    click_at(gui, gui.get_by_label_contains(&name).rect().center());
}

fn click_at(gui: &mut Gui, at: egui::Pos2) {
    gui.event(Event::PointerMoved(at));
    gui.event(button(at, true));
    step(gui);
    gui.event(button(at, false));
    step(gui);
}

/// The steps of a recording from 2 January 2027, in which the best shot went to the front on the left, and the shot
/// before it stayed on the right.
#[test]
fn the_best_shot_stays_while_arrow_keys_lead_past_it() {
    for size in [DESK, PHONE] {
        let mut gui = shots(size);
        act(&mut gui, Action::Rate(vec![4], Some(5)));
        act(&mut gui, Action::Visit(Place::Series, Step::Series(0, 1)));
        if size == PHONE {
            assert_eq!(sides(&gui), ["Shot 2"]);
            click(&mut gui, "Compare with the best shot");
        }
        touch_film(&mut gui, 1);
        assert_sides(&gui, 3, 1);
        for front in 2..=5 {
            press(&mut gui, Key::ArrowRight);
            assert_sides(&gui, 3, front);
        }
        for front in (1..=4).rev() {
            press(&mut gui, Key::ArrowLeft);
            assert_sides(&gui, 3, front);
        }
        // Touching it again in the film changes nothing either.
        for _ in 0..2 {
            touch_film(&mut gui, 3);
            assert_sides(&gui, 3, 3);
        }
        // Each side has a label of its own.
        assert_sees(&gui, &["Shot 3, best, sharp, beaker keeps it. Open"]);
        assert_sees(&gui, &["Shot 3, sharp, beaker keeps it. Open"]);
    }
}

#[test]
fn a_series_does_not_open_with_the_same_shot_twice() {
    let mut gui = shots(DESK);
    act(&mut gui, Action::Go(Place::Series));
    click(&mut gui, "Go through them");
    assert_sides(&gui, 3, 6);
    // From the page of the best shot
    act(
        &mut gui,
        Action::Visit(Place::Photos, Step::Photo(Item::bird(2, 0))),
    );
    click(&mut gui, "15 shots");
    assert_sides(&gui, 3, 6);
    act(
        &mut gui,
        Action::Visit(Place::Photos, Step::Photo(Item::bird(8, 0))),
    );
    click(&mut gui, "15 shots");
    assert_sides(&gui, 3, 9);
    // Another shot that the owner keeps comes before the second best one.
    act(&mut gui, Action::Rate(vec![4], Some(5)));
    act(&mut gui, Action::Home(Place::Series));
    click(&mut gui, "Result");
    act(&mut gui, Action::Home(Place::Series));
    gui.get_by_label_contains("Great Egret, ").click();
    step(&mut gui);
    assert_sides(&gui, 3, 5);

    // With one side, it is the best shot, and the button for comparing brings the second best.
    let mut gui = shots(PHONE);
    act(&mut gui, Action::Go(Place::Series));
    click(&mut gui, "Go through them");
    assert_eq!(sides(&gui), ["Shot 3"]);
    click(&mut gui, "Compare with the best shot");
    assert_sides(&gui, 3, 6);
    click(&mut gui, "Show only the current shot");
    assert_eq!(sides(&gui), ["Shot 6"]);
}

#[test]
fn decisions_and_the_limit_change_only_the_side_of_the_best_shot() {
    let mut gui = shots(DESK);
    act(&mut gui, Action::Visit(Place::Series, Step::Series(0, 2)));
    assert_sides(&gui, 3, 3);
    press(&mut gui, Key::X);
    assert_sides(&gui, 6, 3);
    command(&mut gui, Key::Z);
    assert_sides(&gui, 3, 3);
    touch_film(&mut gui, 9);
    press(&mut gui, Key::O);
    assert_sides(&gui, 9, 9);
    command(&mut gui, Key::Z);
    assert_sides(&gui, 3, 9);
    let mut settings = gui.state().settings.clone();
    settings.rules = crate::sheets::rules::with_limit(settings.rules, Some(25.0));
    act(&mut gui, Action::Set(Box::new(settings)));
    assert_sides(&gui, 6, 9);
}

#[test]
fn a_click_on_the_best_shot_changes_only_how_close_it_is() {
    let mut gui = shots(DESK);
    act(&mut gui, Action::Visit(Place::Series, Step::Series(0, 2)));
    let near = |gui: &Gui| {
        let is_on = |name: &&str| {
            let toggled = gui.get_by_label(name).accesskit_node().toggled();
            toggled == Some(egui::accesskit::Toggled::True)
        };
        ["Photo", "Bird", "Head", "Eye"].into_iter().find(is_on)
    };
    for front in [3, 4] {
        touch_film(&mut gui, front);
        let before = near(&gui);
        let left = gui.get_by_label("Shot 3, for comparison").rect();
        click_at(&mut gui, left.center());
        assert_sides(&gui, 3, front);
        assert_ne!(near(&gui), before);
    }
}
