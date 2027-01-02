//! Birds that move through a scene, on the page of the animation.

use std::sync::Mutex;

use beaker::collage::{Decoration, Scenery};
use beaker_animation::scene::paint::{Layer, Look};
use beaker_animation::scene::Stage;

use super::animation::{go, knob, save, shapes, turn, watch};
use super::library::pictures;
use super::*;
use crate::collage::animation::{FileKind, SECONDS};
use crate::nav::Step;
use crate::view::collages::library::{Shelf, What};

pub(super) fn at_scene(frames: f32, size: [f32; 2]) -> Gui<'static> {
    let mut gui = collages_at(frames, size);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    wait(&mut gui);
    gui
}

/// Until the scene that was ordered last is on the screen and goes on, and nothing else is on its way. What a slow computer
/// finishes late, such as the bones, can still lead to another scene, and the button to play comes after that.
pub(super) fn wait(gui: &mut Gui) {
    gui.run_steps(2);
    for _ in 0..20 {
        wait_until(gui, |gui| {
            let app = gui.state();
            app.views.collages.is_scene_done() && !app.status.wait.is_on()
        });
        gui.run_steps(20);
        if !gui.state().status.wait.is_on() {
            return;
        }
    }
    panic!("beaker goes on working: {}", all(gui));
}

/// The same while photos are still being analyzed, so that something is always on its way.
fn wait_in_between(gui: &mut Gui) {
    gui.run_steps(2);
    wait_until(gui, |gui| gui.state().views.collages.is_scene_done());
    gui.run_steps(20);
}

fn layers(gui: &Gui) -> Vec<Layer> {
    gui.state().views.collages.scene_now()
}

/// Where the birds are, without those that are partly under water and their reflections.
fn places(gui: &Gui) -> Vec<(usize, [f32; 2])> {
    let layers = layers(gui).into_iter();
    let places = layers.filter_map(|layer| match layer.look {
        Look::Bird(bird) if layer.opacity.is_empty() => {
            Some((bird, [layer.points[0].x, layer.points[0].y]))
        }
        _ => None,
    });
    places.collect()
}

/// The button that opens the page with all backgrounds.
fn all_backgrounds() -> String {
    format!("All {}", Stage::sceneries().count())
}

/// Opens the page with all backgrounds.
pub(super) fn open_backgrounds(gui: &mut Gui) {
    gui.get_by_label(&all_backgrounds()).click_accesskit();
    wait(gui);
    assert_eq!(gui.state().nav.steps(), [Step::Library(Shelf::Scenes)]);
}

/// Chooses a background from the page with all of them.
pub(super) fn put_behind(gui: &mut Gui, scenery: Scenery) {
    open_backgrounds(gui);
    choose_in_row(gui, &format!("{}: ", What::Background(scenery).title()));
    wait(gui);
    click(gui, "Done");
    wait(gui);
}

#[test]
fn birds_move_through_a_scene_until_they_are_paused() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        assert_sees(&gui, &["Pause", "Shuffle"]);
        assert!(can_save(&gui));
        assert_sees(&gui, &["Scene: ", "Auto", &all_backgrounds()]);
        let first = places(&gui);
        assert!(!first.is_empty());
        gui.run_steps(30);
        assert_ne!(places(&gui), first);
        click(&mut gui, "Pause");
        let still = places(&gui);
        gui.run_steps(30);
        assert_eq!(places(&gui), still);
        // Nothing is drawn any more, either.
        assert!(gui.try_run().is_ok());
        click(&mut gui, "Play");
        gui.run_steps(30);
        assert_ne!(places(&gui), still);
    }
}

#[test]
fn grasses_move_in_the_wind() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    let stage = |gui: &Gui| {
        let mut layers = layers(gui).into_iter();
        let stage = layers.find(|layer| layer.look == Look::Stage);
        stage.map(|stage| stage.points)
    };
    put_behind(&mut gui, Scenery::Grasses);
    let first = stage(&gui);
    assert!(first.is_some());
    gui.run_steps(30);
    assert_ne!(stage(&gui), first);
    let is_there = |gui: &Gui| sees(gui, "Wind: ");
    assert!(is_there(&gui));
    // The same birds are at the same places without wind, and it can be stronger again.
    let birds = BTreeSet::from_iter(who(&gui));
    turn(&mut gui, "Wind", -25);
    wait(&mut gui);
    assert_eq!(gui.state().views.collages.wish_of_scene().wind, 0.0);
    let calm = stage(&gui);
    gui.run_steps(30);
    assert_eq!(stage(&gui), calm);
    assert_eq!(BTreeSet::from_iter(who(&gui)), birds);
    assert!(is_there(&gui));
    put_behind(&mut gui, Scenery::Sea);
    assert_eq!(stage(&gui), None);
    assert!(!is_there(&gui));
    // Something in front of it can move.
    click(&mut gui, "Plants that suit");
    for (plant, can_move) in [("Larch", true), ("Log", false)] {
        // Once more takes it away again.
        for has_plant in [true, false] {
            gui.get_by_label(plant).click_accesskit();
            wait(&mut gui);
            assert_eq!(is_there(&gui), has_plant && can_move, "{plant}");
            if !has_plant {
                click(&mut gui, "Plants that suit");
            }
        }
    }
}

#[test]
fn birds_can_get_less_of_the_light_of_a_place() {
    let has_light = |one: &Scenery| {
        let light = Stage::of(*one).light;
        light.is_some_and(|light| !light.is_none())
    };
    let place = Stage::sceneries().find(has_light).unwrap();
    for size in [PHONE, [390.0, 660.0], [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        let is_there = |gui: &Gui| {
            gui.query_by_role_and_label(egui::Role::Slider, "Light")
                .is_some()
        };
        assert!(!is_there(&gui));
        put_behind(&mut gui, place);
        assert!(is_there(&gui));
        assert!(crate::frame::TOO_HIGH.get() < 0.5);
        let light = |gui: &Gui| gui.state().views.collages.wish_of_scene().light;
        assert_eq!(light(&gui), 1.0);
        turn(&mut gui, "Light", -2);
        wait(&mut gui);
        assert_eq!(light(&gui), 0.8);
        click(&mut gui, "Undo");
        wait(&mut gui);
        assert_eq!(light(&gui), 0.9);
        put_behind(&mut gui, Scenery::Sea);
        assert!(!is_there(&gui));
    }
}

#[test]
fn a_few_backgrounds_are_in_the_panel_and_all_of_them_on_their_page() {
    for size in [PHONE, [390.0, 660.0], [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        let scenery = |gui: &Gui| gui.state().views.collages.scenery_of_scene();
        let title = |scenery| What::Background(scenery).title();
        let few = pictures(&gui);
        assert_eq!(few.len(), 7, "{few:?}");
        assert!(!few.iter().any(|(_, is_in)| *is_in), "{few:?}");
        // Beaker has chosen the first one.
        let first = scenery(&gui);
        assert_eq!(title(first), few[0].0);
        open_backgrounds(&mut gui);
        let there = BTreeSet::from_iter(pictures(&gui).into_iter().map(|(name, _)| name));
        assert_eq!(there.len(), Stage::sceneries().count());
        // Here, the scene only shows what it will look like.
        assert!(!sees(&gui, "Pause"));
        let is_other = |one: &Scenery| !few.iter().any(|(name, _)| *name == title(*one));
        let other = Stage::sceneries().find(is_other).unwrap();
        choose_in_row(&mut gui, &format!("{}: ", title(other)));
        wait(&mut gui);
        assert_eq!(scenery(&gui), other);
        assert_sees(&gui, &[&format!("About {}", title(other))]);
        click(&mut gui, "Done");
        wait(&mut gui);
        // It takes the place of the last one.
        let now = pictures(&gui);
        assert_eq!(now[0], (title(other), true));
        assert_eq!(now[1..], few[..6]);
        // Another one of them changes nothing in the panel.
        gui.get_by_label(&few[2].0).click_accesskit();
        wait(&mut gui);
        let names = |all: &[(String, bool)]| Vec::from_iter(all.iter().map(|one| one.0.clone()));
        let then = pictures(&gui);
        assert_eq!(names(&then), names(&now));
        assert!(then[3].1, "{then:?}");
        gui.get_by_label("Auto").click_accesskit();
        wait(&mut gui);
        assert_eq!(scenery(&gui), first);
        assert!(!pictures(&gui).iter().any(|(_, is_in)| *is_in));
    }
}

#[test]
fn the_few_backgrounds_stay_while_birds_come() {
    let (mut gui, records) = analyzing_at([1280.0, 800.0]);
    gui.state_mut().views.collages.choose_scene(true);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    let mut first = Vec::new();
    for photo in 0..records.len() {
        send(&mut gui, [found_in(&records, photo)]);
        std::thread::sleep(Duration::from_millis(50));
        gui.run_steps(5);
        let now = pictures(&gui);
        if first.is_empty() {
            first = now;
        } else {
            assert_eq!(now, first, "photo {photo}");
        }
    }
    assert_eq!(first.len(), 7);
}

#[test]
fn nothing_in_the_panel_of_a_scene_has_to_be_scrolled_on_a_laptop() {
    // In front of the photo of a place, there is also a line about plants.
    for scenery in [None, Some(Scenery::Grasses), Some(Scenery::Park)] {
        let mut gui = at_scene(30.0, [1280.0, 800.0]);
        if let Some(scenery) = scenery {
            put_behind(&mut gui, scenery);
            click(&mut gui, "Plants that suit");
            wait(&mut gui);
        }
        let too_high = crate::frame::TOO_HIGH.get();
        assert!(too_high < 0.5, "{scenery:?}: {too_high}");
    }
}

#[test]
fn birds_sit_on_plants_in_a_scene() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        let plants = |gui: &Gui| {
            let layers = layers(gui).into_iter();
            let is_plant = |layer: &Layer| matches!(layer.look, Look::Plant(_));
            layers.filter(is_plant).count()
        };
        assert_eq!(plants(&gui), 0);
        if size == PHONE {
            open_tab(&mut gui, "Plants");
        }
        click(&mut gui, "Plants that suit");
        wait(&mut gui);
        assert_eq!(plants(&gui), 1);
        // The chosen one stays with the next scene.
        gui.get_by_label("Larch").click_accesskit();
        gui.run_steps(3);
        click(&mut gui, "Shuffle");
        wait(&mut gui);
        assert_eq!(plants(&gui), 1);
        let wish = gui.state().views.collages.wish_of_scene();
        assert_eq!(wish.plants, Some(vec![Decoration::Larch]));
        save(&mut gui, FileKind::Gif);
        wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
        if size == PHONE {
            // The last one that was chosen is in sight when somebody comes back.
            // Some of them are beyond the edge, where a finger doesn't reach them yet.
            for name in ["Apple", "Larch", "Nutmeg"] {
                gui.get_by_label(name).click_accesskit();
                gui.run_steps(3);
            }
            wait(&mut gui);
            let wish = gui.state().views.collages.wish_of_scene();
            let two = [Decoration::Apple, Decoration::Nutmeg];
            assert_eq!(wish.plants.as_deref(), Some(&two[..]));
            for tab in ["Motion", "Plants"] {
                open_tab(&mut gui, tab);
            }
            let place = gui.get_by_label("Nutmeg").rect();
            assert!(place.left() > 0.0 && place.right() < size[0], "{place:?}");
        }
        gui.get_by_label("No plants").click_accesskit();
        wait(&mut gui);
        assert_eq!(plants(&gui), 0);
    }
}

#[test]
fn the_same_choices_give_the_same_scene() {
    let begin = |gui: &mut Gui, step: &str| {
        click(gui, step);
        wait(gui);
        gui.state().views.collages.scene_begins()
    };
    // Whether the device is fast does not matter.
    let scenes = [20.0, 60.0].map(|frames| {
        let mut gui = at_scene(frames, [1280.0, 800.0]);
        // The next ones stay at their first frame.
        click(&mut gui, "Pause");
        let second = begin(&mut gui, "Shuffle");
        let first = begin(&mut gui, "Undo");
        assert!(first.len() > 3);
        assert_ne!(first, second);
        assert_eq!(begin(&mut gui, "Shuffle"), second);
        let resting = begin(&mut gui, "Quiet");
        put_behind(&mut gui, Scenery::Dunes);
        let on_dunes = gui.state().views.collages.scene_begins();
        assert_eq!(begin(&mut gui, "Auto"), resting);
        [first, second, resting, on_dunes]
    });
    assert!(scenes[0] == scenes[1]);
}

/// The birds that can be seen.
fn who(gui: &Gui) -> Vec<u32> {
    let birds = gui.state().views.collages.birds_in_scene();
    birds.into_iter().map(|(bird, _)| bird).collect()
}

type Shapes = BTreeMap<u32, Vec<beaker::collage::Point>>;

/// Selects a bird in the scene.
fn select(gui: &mut Gui) -> u32 {
    let (bird, at) = gui.state().views.collages.birds_in_scene()[0];
    touch(gui, egui::TouchPhase::Start, at);
    touch(gui, egui::TouchPhase::End, at);
    gui.run_steps(3);
    assert_eq!(gui.state().views.collages.selected(), Some(bird));
    bird
}

#[test]
fn a_bird_that_was_taken_out_of_a_scene_comes_back() {
    for (size, pace) in [(PHONE, "Lively"), ([1280.0, 800.0], "Quiet")] {
        let mut gui = at_scene(30.0, size);
        click(&mut gui, pace);
        wait(&mut gui);
        click(&mut gui, "Pause");
        // The next ones stay at their first frame.
        click(&mut gui, "Shuffle");
        wait(&mut gui);
        let begin = |gui: &Gui| gui.state().views.collages.scene_begins();
        let before = begin(&gui);
        for _ in 0..2 {
            let bird = select(&mut gui);
            click(&mut gui, "Take out");
            wait(&mut gui);
            assert!(!who(&gui).contains(&bird));
            click(&mut gui, "Undo");
            wait(&mut gui);
            assert!(begin(&gui) == before);
        }
        // Who is quick does not wait for the scenes between.
        for step in ["Shuffle", "Undo", "Shuffle", "Undo"] {
            click(&mut gui, step);
        }
        wait(&mut gui);
        assert!(begin(&gui) == before);
    }
}

#[test]
fn the_others_stay_when_birds_come_or_go() {
    for (size, pace) in [(PHONE, "Natural"), ([1280.0, 1000.0], "Quiet")] {
        let mut gui = at_scene(30.0, size);
        click(&mut gui, pace);
        wait(&mut gui);
        click(&mut gui, "Pause");
        // The next ones stay at their first frame.
        click(&mut gui, "Shuffle");
        wait(&mut gui);
        let shapes = |gui: &Gui| gui.state().views.collages.shapes_in_scene();
        let count = |gui: &Gui| gui.state().views.collages.count_in_scene();
        let (all, first) = (shapes(&gui), count(&gui));
        let at_first = gui.state().views.collages.scene_begins();
        #[track_caller]
        fn assert_stay(before: &Shapes, now: &Shapes) {
            assert!(!now.is_empty());
            for (bird, shape) in now {
                assert!(before.get(bird).is_none_or(|old| old == shape), "{bird}");
            }
        }
        // Nobody comes in place of these.
        for gone in 1..=2 {
            let bird = select(&mut gui);
            click(&mut gui, "Take out");
            wait(&mut gui);
            let now = shapes(&gui);
            assert!(!now.contains_key(&bird) && now.keys().all(|bird| all.contains_key(bird)));
            assert_eq!(count(&gui), first - gone);
            assert_stay(&all, &now);
        }
        if size == PHONE {
            open_tab(&mut gui, "Birds");
        }
        for back in 1..=2 {
            let before = shapes(&gui);
            click_first(&mut gui, "Taken out. Put it in");
            wait(&mut gui);
            assert_eq!(count(&gui), first - 2 + back);
            assert_stay(&before, &shapes(&gui));
        }
        for steps in [-4, 2, 4] {
            let before = shapes(&gui);
            turn(&mut gui, "How many", steps);
            wait(&mut gui);
            assert_ne!(shapes(&gui).len(), before.len());
            assert_stay(&before, &shapes(&gui));
        }
        // All get new places if somebody wants that, and it is the same scene again if it is undone.
        let begin = |gui: &Gui| gui.state().views.collages.scene_begins();
        let before = (count(&gui), begin(&gui));
        click(&mut gui, "Auto position");
        wait(&mut gui);
        assert_eq!(count(&gui), before.0);
        assert!(begin(&gui) != before.1);
        click(&mut gui, "Undo");
        wait(&mut gui);
        assert!(begin(&gui) == before.1);
        for _ in 0..14 {
            click(&mut gui, "Undo");
        }
        wait(&mut gui);
        assert!(begin(&gui) == at_first);
    }
}

#[test]
fn birds_that_come_later_find_places_between_the_first_ones() {
    let (mut gui, records) = analyzing_at([1280.0, 800.0]);
    send(&mut gui, (0..8).map(|photo| found_in(&records, photo)));
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    wait_in_between(&mut gui);
    click(&mut gui, "Pause");
    let middles = |gui: &Gui| {
        let shapes = gui.state().views.collages.shapes_in_scene().into_iter();
        let middles = shapes.map(|(bird, points)| {
            let sum = points
                .iter()
                .fold([0.0, 0.0], |[x, y], at| [x + at.x, y + at.y]);
            (bird, sum.map(|sum| sum / points.len() as f32))
        });
        middles.collect::<BTreeMap<_, _>>()
    };
    let first = middles(&gui);
    send(&mut gui, (8..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    wait(&mut gui);
    let all = middles(&gui);
    assert!(all.len() > first.len());
    // With their joints, which come last, some birds do something else.
    let stay = first.iter().filter(|(bird, [x, y])| {
        let now = all.get(bird);
        now.is_some_and(|now| (now[0] - x).abs() < 20.0 && (now[1] - y).abs() < 20.0)
    });
    assert!(4 * stay.count() >= 3 * first.len(), "{first:?} {all:?}");
}

/// Draws a frame only when one was asked for, as on a screen.
fn watch_alone(gui: &mut Gui, is_there: impl Fn(&Gui) -> bool) {
    let next = Arc::new(Mutex::new(Some(Instant::now())));
    let asked = next.clone();
    gui.ctx.set_request_repaint_callback(move |info| {
        let mut next = asked.lock().unwrap();
        let at = Instant::now().checked_add(info.delay);
        *next = next.into_iter().chain(at).min();
    });
    let start = Instant::now();
    while !is_there(gui) {
        assert!(start.elapsed() < Duration::from_secs(40), "{}", all(gui));
        let is_due = |at: &mut Instant| *at <= Instant::now();
        let due = next.lock().unwrap().take_if(is_due);
        match due {
            Some(_) => gui.step(),
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

#[test]
fn a_scene_appears_while_the_animation_is_paused() {
    let mut gui = collages_at(30.0, PHONE);
    let ctx = gui.ctx.clone();
    gui.state_mut().views.collages.choose_scene(false);
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    settle(&mut gui);
    click(&mut gui, "Pause");
    click(&mut gui, "Scene");
    watch_alone(&mut gui, |gui| {
        // The page asks for the next frame itself. The studio only does so while it still has something to send.
        let mut screens = gui.output().viewport_output.values();
        let goes_on = screens.any(|screen| screen.repaint_delay < Duration::from_millis(100));
        let collages = &gui.state().views.collages;
        assert!(goes_on || !collages.is_scene_appearing());
        collages.is_scene_done()
    });
}

#[test]
fn a_scene_comes_while_a_bird_of_the_collage_is_held() {
    let mut gui = collages_at(30.0, PHONE);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, egui::TouchPhase::Start, at);
    for by in [10.0, 20.0, 30.0] {
        touch(&mut gui, egui::TouchPhase::Move, [at[0] + by, at[1]]);
    }
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    wait(&mut gui);
}

#[test]
fn a_scene_does_not_need_a_design_whose_birds_move() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        let collages = &mut gui.state_mut().views.collages;
        collages.choose_design(Kind::Kaleidoscope);
        click(&mut gui, "Collage");
        settle(&mut gui);
        assert_sees(&gui, &["Other designs", "Change design"]);
        assert!(!can_save(&gui) && !sees(&gui, "How much"));
        click(&mut gui, "Scene");
        wait(&mut gui);
        assert!(can_save(&gui));
    }
}

#[test]
fn a_bird_has_no_name_once_its_photo_is_closed() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    click(&mut gui, "Show why");
    click(&mut gui, "Pause");
    gui.run_steps(40);
    let (bird, at) = gui.state().views.collages.birds_in_scene()[0];
    gui.hover_at(at.into());
    gui.run_steps(20);
    assert_sees(&gui, &[" your photo"]);
    // Other photos are opened, and the scene is still on the screen.
    let photo = gui.state().views.collages.photo_of(bird);
    let photos = gui.state().collection.photos.iter().enumerate();
    let others = photos.filter(|(other, _)| *other != photo);
    let photos = others.map(|(_, photo)| photo.source.clone()).collect();
    let found = Found {
        photos,
        ..Found::default()
    };
    gui.state_mut().status.begin();
    send(&mut gui, [News::Found(Arc::new(found))]);
    gui.run_steps(5);
}

#[test]
fn a_gif_of_a_scene_stays_while_the_picture_gets_another_size() {
    for sizes in [
        [PHONE, [844.0, 390.0], [390.0, 790.0]],
        [[1280.0, 800.0], [1200.0, 800.0], [1210.0, 760.0]],
    ] {
        let mut gui = at_scene(30.0, sizes[0]);
        save(&mut gui, FileKind::Gif);
        for [x, y] in sizes.into_iter().skip(1) {
            gui.set_size([x, y].into());
            wait(&mut gui);
            wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
        }
        click(&mut gui, "Quiet");
        wait(&mut gui);
        assert!(gui.state().views.collages.gif().is_none());
    }
}

#[test]
fn a_gif_that_stops_the_studio_says_so() {
    let mut gui = at_scene(30.0, PHONE);
    for _ in 0..2 {
        save(&mut gui, FileKind::Gif);
        wait_for(&mut gui, "Making the GIF");
        gui.state_mut().views.collages.break_down();
        gui.run_steps(2);
        wait_until(&mut gui, |gui| !gui.state().views.collages.is_cutting());
        wait(&mut gui);
        assert_sees(&gui, &["The GIF could not be made"]);
        click(&mut gui, "Close");
        assert!(can_save(&gui));
    }
}

/// Opens the photos again that are open, as when others are added.
fn open_again(gui: &mut Gui) {
    let photos = &gui.state().collection.photos;
    let sources = Vec::from_iter(photos.iter().map(|photo| photo.source.clone()));
    let records = Vec::from_iter(photos.iter().map(|photo| photo.record.clone()));
    let collage = gui.state_mut().collage();
    gui.state_mut().close();
    gui.state_mut().last_collage = collage;
    gui.state_mut().status.begin();
    let found = Found {
        photos: sources,
        ..Found::default()
    };
    let begin = [News::Found(Arc::new(found)), News::Known(Known::default())];
    let records = records.into_iter().enumerate();
    let records = records.map(|(photo, record)| News::Analyzed(photo, Ok(record)));
    let news = begin.into_iter().chain(records);
    send(gui, news.chain([News::Ended(Ok(()))]));
}

#[test]
fn the_photo_behind_a_scene_comes_after_other_photos_were_added() {
    let mut gui = at_scene(30.0, PHONE);
    gui.state_mut().views.collages.put_photo_behind(0);
    gui.step();
    assert!(gui.state().views.collages.waits_for_photo());
    open_again(&mut gui);
    wait_until(&mut gui, |gui| {
        let collages = &gui.state().views.collages;
        collages.is_scene_done() && collages.is_before_photo()
    });
}

#[test]
fn birds_that_come_after_a_change_are_offered() {
    for size in [PHONE, [1280.0, 800.0]] {
        let (mut gui, records) = analyzing_at(size);
        send(&mut gui, (0..8).map(|photo| found_in(&records, photo)));
        wait_for_birds(&mut gui);
        let ctx = gui.ctx.clone();
        gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
        wait_in_between(&mut gui);
        // Nobody has to wait for the last photo to save the animation.
        assert!(gui.state().views.collages.film_to_save().is_some());
        select(&mut gui);
        click(&mut gui, "Take out");
        wait_in_between(&mut gui);
        let before = who(&gui).len();
        send(&mut gui, (8..25).map(|photo| found_in(&records, photo)));
        send(&mut gui, [News::Ended(Ok(()))]);
        wait_for(&mut gui, "not in it yet");
        click(&mut gui, "Collage");
        settle(&mut gui);
        assert_sees(&gui, &["Animation: ", "not in it yet"]);
        click(&mut gui, "Scene");
        wait(&mut gui);
        click(&mut gui, "Add");
        wait_until(&mut gui, |gui| who(gui).len() > before);
        assert!(!sees(&gui, "not in it yet"));
    }
}

#[test]
fn the_space_bar_is_for_the_button_that_has_the_focus() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    let seed = |gui: &Gui| gui.state().views.collages.seed();
    let first = seed(&gui);
    gui.get_by_label("Shuffle").focus();
    gui.step();
    press(&mut gui, Key::Space);
    assert_eq!(seed(&gui), first + 1);
    assert_sees(&gui, &["Pause"]);
    // Whoever uses a mouse pauses with it, whatever was clicked last.
    press(&mut gui, Key::Escape);
    let at = gui.get_by_label("Shuffle").rect().center();
    for is_down in [true, false] {
        gui.event(Event::PointerMoved(at));
        gui.event(button(at, is_down));
        gui.step();
    }
    assert_eq!(seed(&gui), first + 2);
    press(&mut gui, Key::Space);
    assert_eq!(seed(&gui), first + 2);
    assert_sees(&gui, &["Play"]);
}

#[test]
fn birds_can_be_chosen_from_the_animation() {
    let mut gui = at_scene(30.0, PHONE);
    let ctx = gui.ctx.clone();
    let none = Action::Make(Make::Of(Vec::new()));
    gui.state_mut().apply(none, &ctx);
    gui.state_mut().apply(Action::Go(Place::Animation), &ctx);
    step(&mut gui);
    click(&mut gui, "Choose birds");
    click(&mut gui, "One of each species");
    assert_eq!(gui.state().nav.place, Place::Animation);
    assert_eq!(gui.state().nav.steps(), [Step::Birds]);
    assert_sees(&gui, &["Choose birds"]);
    assert!(!sees(&gui, "Shuffle") && !can_save(&gui));
    click(&mut gui, "Done");
    wait(&mut gui);
    assert!(can_save(&gui));
}

#[test]
fn another_photo_takes_the_place_of_a_bird() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        click(&mut gui, "Quiet");
        wait(&mut gui);
        click(&mut gui, "Pause");
        let mut birds = gui.state().views.collages.birds_in_scene().into_iter();
        let others = birds.find_map(|(_, at)| {
            touch(&mut gui, egui::TouchPhase::Start, at);
            touch(&mut gui, egui::TouchPhase::End, at);
            gui.run_steps(3);
            assert_sees(&gui, &["Done", "Take out"]);
            let has_others = sees(&gui, "Photo 2 of ");
            // Nothing is offered if there is no other photo.
            assert_eq!(sees(&gui, "Photo 1 of "), has_others);
            let bird = gui.state().views.collages.selected();
            has_others.then_some(bird.expect("it is there"))
        });
        let bird = others.expect("some species have several photos");
        let shapes = |gui: &Gui| gui.state().views.collages.shapes_in_scene();
        let before = shapes(&gui);
        click_first(&mut gui, "Photo 2 of ");
        wait_until(&mut gui, |gui| {
            let collages = &gui.state().views.collages;
            collages.is_scene_done() && collages.selected() != Some(bird)
        });
        assert!(!who(&gui).contains(&bird));
        let now = shapes(&gui);
        let same = now.iter().filter(|one| before.get(one.0) == Some(one.1));
        assert_eq!(same.count(), before.len() - 1, "the others stay");
        if !sees(&gui, "Photo 1 of ") {
            // If the scene has no place for the other one, a phone shows why first.
            click_first(&mut gui, "Other photos of");
        }
        // The page has to get the picture of the first one again.
        click_first(&mut gui, "Photo 1 of ");
        wait(&mut gui);
        assert!(who(&gui).contains(&bird));
        click(&mut gui, "Done");
        assert!(can_save(&gui));
    }
}

#[test]
fn a_scene_shows_how_it_is_made() {
    let mut gui = at_scene(30.0, [1280.0, 800.0]);
    let has = |gui: &Gui, is_it: fn(&Look) -> bool| layers(gui).iter().any(|one| is_it(&one.look));
    let (bones, tags) = (
        |look: &Look| matches!(look, Look::Bones(_)),
        |look: &Look| matches!(look, Look::Tag(_)),
    );
    assert!(!has(&gui, bones));
    click(&mut gui, "Show why");
    gui.run_steps(40);
    assert!(has(&gui, bones) && has(&gui, tags));
    assert_sees(&gui, &["Point at a bird"]);
    click(&mut gui, "Pause");
    let (_, at) = gui.state().views.collages.birds_in_scene()[0];
    gui.hover_at(at.into());
    gui.run_steps(20);
    assert_sees(&gui, &[" your photo"]);
    click(&mut gui, "Show why");
    gui.run_steps(20);
    assert!(!has(&gui, bones));
    // Why birds are not in it.
    assert_sees(&gui, &["left out: Scene is full"]);
}

#[test]
fn a_gif_of_a_scene_is_as_long_as_the_scene() {
    let mut gui = at_scene(30.0, PHONE);
    save(&mut gui, FileKind::Gif);
    click(&mut gui, "Stop");
    assert!(can_save(&gui));
    save(&mut gui, FileKind::Gif);
    // The birds move meanwhile.
    let before = places(&gui);
    wait_until(&mut gui, |gui| places(gui) != before);
    assert!(gui.state().views.collages.gif().is_none());
    wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
    assert_sees(&gui, &["Save…"]);
    let bytes = gui.state().views.collages.gif().unwrap();
    let mut file = gif::DecodeOptions::new().read_info(&bytes[..]).unwrap();
    assert_eq!(file.width().max(file.height()), 800);
    let mut hundredths = 0;
    while let Some(frame) = file.next_frame_info().unwrap() {
        hundredths += u32::from(frame.delay);
    }
    assert_eq!(hundredths, (100.0 * SECONDS) as u32);
    // Another scene makes it outdated.
    click(&mut gui, "Quiet");
    wait(&mut gui);
    assert!(can_save(&gui));
}

#[test]
fn a_scene_is_as_lively_as_somebody_wants() {
    // In a low window, the knobs are below the edge, where a finger doesn't reach them.
    for size in [PHONE, [1280.0, 1200.0]] {
        let mut gui = at_scene(30.0, size);
        let wish = |gui: &Gui| gui.state().views.collages.wish_of_scene();
        let first = wish(&gui);
        if size == PHONE {
            open_tab(&mut gui, "Motion");
        }
        // While a finger is on the knob, the scene stays.
        let [x, y]: [f32; 2] = knob(&gui, "How often").rect().center().into();
        touch(&mut gui, egui::TouchPhase::Start, [x, y]);
        for k in 1..=10 {
            touch(&mut gui, egui::TouchPhase::Move, [x + 8.0 * k as f32, y]);
        }
        wait(&mut gui);
        assert!(wish(&gui) == first);
        touch(&mut gui, egui::TouchPhase::End, [x + 80.0, y]);
        wait(&mut gui);
        let second = wish(&gui);
        assert!(second.lively.often > 1.5, "{:?}", second.lively);
        assert_eq!(second.seed, first.seed);
        if size == PHONE {
            open_tab(&mut gui, "Birds");
        }
        assert!(who(&gui).len() > 5);
        turn(&mut gui, "How many", -7);
        wait(&mut gui);
        assert!(wish(&gui).most <= 5 && gui.state().views.collages.count_in_scene() <= 5);
        for _ in 0..8 {
            click(&mut gui, "Undo");
        }
        wait(&mut gui);
        assert!(wish(&gui) == first);
        // The page Collages has nothing of that.
        go(&mut gui, Place::Collages);
        settle(&mut gui);
        if size == PHONE {
            open_tab(&mut gui, "Birds");
        }
        assert_sees(&gui, &["Choose birds"]);
        assert!(!sees(&gui, "How many"));
    }
}

#[test]
fn the_collage_moves_if_somebody_wants_that() {
    let mut gui = at_scene(30.0, PHONE);
    click(&mut gui, "Collage");
    settle(&mut gui);
    wait_until(&mut gui, |gui| gui.state().views.collages.can_all_move());
    assert_sees(&gui, &["Animation: ", "Pause"]);
    assert!(!sees(&gui, "Shuffle"));
    let moves = |gui: &mut Gui| {
        // They go from the old motion to the new one in a moment.
        watch(gui, 40);
        let before = shapes(gui);
        watch(gui, 20);
        shapes(gui) != before
    };
    assert!(moves(&mut gui));
    // Then there is nothing to play.
    click(&mut gui, "Still");
    assert!(!moves(&mut gui));
    assert!(!sees(&gui, "Pause") && !sees(&gui, "Play"));
    // Where the birds are and how they move are taken back one after the other.
    click(&mut gui, "Undo");
    assert!(moves(&mut gui));
    click(&mut gui, "Undo");
    gui.run_steps(5);
    assert!(gui.state().views.collages.shows_scene());
    assert_sees(&gui, &["Scene: ", "Shuffle"]);
}

/// Puts a photo behind the birds in which beaker sees ground. Nobody has to say where that is.
fn choose_photo(gui: &mut Gui) {
    assert_sees(gui, &["Background", "Photos with water, grass or sky"]);
    click_first(gui, "killdeer-");
    wait(gui);
    assert!(gui.state().nav.steps().is_empty());
    assert!(!places(gui).is_empty());
}

#[test]
fn birds_have_places_in_a_photo_at_once_and_a_person_can_change_them() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = at_scene(30.0, size);
        click(&mut gui, "Your photo");
        choose_photo(&mut gui);
        assert!(can_save(&gui));
        // It says that birds are missing, and the button beside that leads to where it can be changed.
        assert_sees(&gui, &["left out"]);
        click(&mut gui, "Places for birds");
        let edge = |gui: &Gui, name: &str| gui.get_by_label_contains(name).rect().center();
        let top = |gui: &Gui| edge(gui, "Top of the ground").y;
        // With a finger.
        let from = edge(&gui, "Top of the ground");
        touch(&mut gui, egui::TouchPhase::Start, from.into());
        gui.step();
        for by in [10.0, 20.0, 30.0] {
            touch(&mut gui, egui::TouchPhase::Move, [from.x, from.y - by]);
            gui.step();
        }
        touch(&mut gui, egui::TouchPhase::End, [from.x, from.y - 30.0]);
        gui.run_steps(3);
        assert!((top(&gui) - (from.y - 30.0)).abs() < 1.0);
        // With the keyboard. Its name says where the edge is.
        let bottom = |gui: &Gui| {
            let edge = gui.get_by_label_contains("Bottom of the ground");
            edge.accesskit_node().label().unwrap()
        };
        let lower = bottom(&gui);
        gui.get_by_label_contains("Bottom of the ground").focus();
        gui.run_steps(2);
        press(&mut gui, Key::ArrowUp);
        let upper = bottom(&gui);
        assert_ne!(upper, lower);
        // Each of these is one step.
        click(&mut gui, "Undo");
        assert_eq!(bottom(&gui), lower);
        assert!(top(&gui) < from.y - 29.0);
        click(&mut gui, "Undo");
        assert_eq!(top(&gui), from.y);
        gui.get_by_label_contains("Bottom of the ground").focus();
        gui.run_steps(2);
        press(&mut gui, Key::ArrowUp);
        click(&mut gui, "Done");
        wait(&mut gui);
        // Another background, and back without marking everything again.
        put_behind(&mut gui, Scenery::Clouds);
        assert!(!sees(&gui, "Places for birds"));
        click_first(&mut gui, ".webp");
        wait(&mut gui);
        click(&mut gui, "Places for birds");
        assert_eq!(bottom(&gui), upper);
    }
}

#[test]
fn the_page_for_places_needs_a_photo() {
    let mut gui = at_scene(30.0, PHONE);
    click(&mut gui, "Your photo");
    choose_photo(&mut gui);
    click(&mut gui, "Places for birds");
    click(&mut gui, "Undo");
    assert_sees(&gui, &["No photo selected"]);
    click(&mut gui, "Your photos");
    choose_photo(&mut gui);
}

/// A scene in front of this photo, and what beaker is asked about it. Nobody answers except the test.
fn behind(gui: &mut Gui, lists: &Receiver<Wants>, photo: usize) -> Survey {
    gui.state_mut().views.collages.put_photo_behind(photo);
    gui.step();
    let asked = lists
        .try_iter()
        .last()
        .expect("it is a new question")
        .surveys;
    let [survey] = <[Survey; 1]>::try_from(asked).expect("it is the only one");
    assert_eq!(survey.photo, photo);
    survey
}

/// Beaker sees only water in the photo, from this height down to the lower edge, or nothing.
fn see(gui: &mut Gui, survey: Survey, far: Option<f32>) {
    let water = far.map(|far| [far, 1.0]);
    let stage = Stage::by_hand(None, water, None, survey.ratio, survey.birds.clone());
    gui.state().post.send(News::Surveyed(survey, Ok(stage)));
    gui.run_steps(3);
}

fn stage_of_scene(gui: &Gui) -> Stage {
    let wish = gui.state().views.collages.wish_of_scene();
    wish.photo.expect("there is a photo behind the birds").stage
}

/// Somebody chooses three photos before beaker has looked at the first one.
#[test]
fn what_beaker_sees_in_a_photo_never_reaches_another_one() {
    let mut gui = at_scene(30.0, PHONE);
    let lists = cut_by_hand(&mut gui);
    let surveys = [0, 1, 2].map(|photo| behind(&mut gui, &lists, photo));
    let water = [0.2, 0.3, 0.4];
    for photo in [1, 2, 0] {
        see(&mut gui, surveys[photo].clone(), Some(water[photo]));
    }
    wait(&mut gui);
    assert_eq!(stage_of_scene(&gui).water, Some([water[2], 1.0]));
    // What came too late is known when somebody goes back.
    gui.state_mut().views.collages.put_photo_behind(0);
    wait(&mut gui);
    assert_eq!(stage_of_scene(&gui).water, Some([water[0], 1.0]));
    assert!(lists.try_iter().all(|wants| wants.surveys.is_empty()));
}

/// The page can be used while beaker still looks at the photo.
#[test]
fn what_a_person_has_marked_stays() {
    let mut gui = at_scene(30.0, PHONE);
    let lists = cut_by_hand(&mut gui);
    let survey = behind(&mut gui, &lists, 0);
    let ctx = gui.ctx.clone();
    gui.state_mut().apply(Action::Enter(Step::Places), &ctx);
    gui.run_steps(3);
    assert_sees(&gui, &["Looking for"]);
    click(&mut gui, "Ground");
    gui.get_by_label_contains("Top of the ground").focus();
    gui.run_steps(2);
    press(&mut gui, Key::ArrowUp);
    let top = |gui: &Gui| gui.get_by_label_contains("Top of the ground").rect();
    let own = top(&gui);
    see(&mut gui, survey, Some(0.2));
    assert_eq!(top(&gui), own);
    assert!(!sees(&gui, "Top of the water"));
    click(&mut gui, "Done");
    wait(&mut gui);
    let stage = stage_of_scene(&gui);
    assert!(stage.water.is_none() && stage.ground.is_some());
}

#[test]
fn beaker_asks_for_places_once_if_it_finds_none() {
    let mut gui = at_scene(30.0, PHONE);
    let lists = cut_by_hand(&mut gui);
    let survey = behind(&mut gui, &lists, 0);
    see(&mut gui, survey, None);
    wait_until(&mut gui, |gui| gui.state().nav.steps() == [Step::Places]);
    gui.run_steps(3);
    assert_sees(&gui, &["Tap Water or Ground"]);
    click(&mut gui, "Done");
    wait(&mut gui);
    assert!(gui.state().nav.steps().is_empty());
}

/// Whoever looks for a photo doesn't have to wait after choosing it.
#[test]
fn photos_that_are_offered_are_looked_at_before_somebody_chooses_one() {
    let mut gui = at_scene(30.0, PHONE);
    let lists = cut_by_hand(&mut gui);
    click(&mut gui, "Your photo");
    let wanted = lists.try_iter().last().unwrap().surveys;
    assert!(wanted.len() > 1);
    for survey in wanted {
        see(&mut gui, survey, Some(0.5));
    }
    choose_photo(&mut gui);
    assert_eq!(stage_of_scene(&gui).water, Some([0.5, 1.0]));
}

#[test]
fn the_page_for_backgrounds_needs_a_scene() {
    let mut gui = at_scene(30.0, PHONE);
    open_backgrounds(&mut gui);
    gui.state_mut().views.collages.choose_scene(false);
    gui.run_steps(5);
    assert!(gui.state().nav.steps().is_empty());
}

#[test]
fn a_paused_animation_has_a_large_button_to_play_it() {
    const PLAY: &str = "Play the animation";
    const WHY: &str = "Paused: your device is set to reduce motion";
    crate::WANTS_CALM.set(true);
    for size in [[390.0, 660.0], [1280.0, 800.0]] {
        for way in ["Scene", "Collage"] {
            let mut gui = at_scene(30.0, size);
            let go = |gui: &mut Gui, way: &str| {
                click(gui, way);
                if way == "Collage" {
                    settle(gui);
                    wait_until(gui, |gui| gui.state().views.collages.can_all_move());
                } else {
                    wait(gui);
                }
            };
            if way == "Collage" {
                go(&mut gui, way);
            }
            // It doesn't start by itself, and says why, but only for a few seconds.
            assert_sees(&gui, &["Play", PLAY]);
            assert!(sees(&gui, WHY) || way == "Collage");
            let button = gui.get_by_label(PLAY).rect();
            let picture = gui.get_by_label_contains(if way == "Collage" {
                "Animation: "
            } else {
                "Scene: "
            });
            assert!(picture.rect().contains_rect(button), "{button} on {size:?}");
            gui.run_steps(200);
            assert!(sees(&gui, PLAY) && !sees(&gui, WHY));

            // A bird can still be selected, and then nothing covers it.
            let at = match way {
                "Collage" => {
                    // At the lower edge there can be a question.
                    let collages = &gui.state().views.collages;
                    let canvas = collages.canvas_on_screen();
                    let free = canvas.with_max_y(canvas.bottom() - 0.3 * canvas.height());
                    let is_free =
                        |at: egui::Pos2| free.contains(at) && !button.expand(10.0).contains(at);
                    let mut birds = collages.where_birds_are().into_values();
                    let bird = birds.find(|at| is_free((*at).into()));
                    bird.expect("a bird beside the button")
                }
                _ => {
                    let birds = gui.state().views.collages.birds_in_scene().into_iter();
                    let mut free = birds.filter(|(_, at)| !button.contains((*at).into()));
                    free.next().expect("a bird beside the button").1
                }
            };
            touch(&mut gui, egui::TouchPhase::Start, at);
            touch(&mut gui, egui::TouchPhase::End, at);
            gui.run_steps(3);
            assert!(gui.state().views.collages.selected().is_some());
            assert!(!sees(&gui, PLAY) && !sees(&gui, WHY));
            assert_sees(&gui, &["Play"]);
            click(&mut gui, "Done");

            // It plays after a tap on it, and goes on in the others.
            let at = button.center().into();
            touch(&mut gui, egui::TouchPhase::Start, at);
            touch(&mut gui, egui::TouchPhase::End, at);
            gui.run_steps(3);
            assert_eq!(gui.state().views.collages.selected(), None);
            for way in ["Scene", "Collage"] {
                go(&mut gui, way);
                assert_sees(&gui, &["Pause"]);
                assert!(!sees(&gui, PLAY));
            }
            // The next visit plays at once, too.
            assert!(gui.state().settings.plays);
            // Somebody who pauses it knows why it is paused.
            click(&mut gui, "Pause");
            assert_sees(&gui, &[PLAY]);
            assert!(!sees(&gui, WHY) && !gui.state().settings.plays);
        }
    }
}

#[test]
fn a_bird_that_is_left_out_of_a_scene_says_why() {
    let mut gui = at_scene(30.0, PHONE);
    assert_sees(&gui, &["left out"]);
    open_tab(&mut gui, "Birds");
    // Each has its own reason.
    let left_out = gui.state().views.collages.left_out_of_scene();
    assert!(left_out.len() > 5 && left_out.iter().all(|(_, why)| !why.is_empty()));
    let labels = gui.get_all_by_label_contains(", left out: ").count();
    assert_eq!(labels, left_out.len(), "{left_out:?}, {}", all(&gui));
    click_first(&mut gui, ", left out: Scene is full");
    gui.run_steps(5);
    // It has a place among the birds, so it isn't put in, but selected.
    assert_sees(&gui, &["which are clearer or of other species", "Done"]);
    let count = gui.state().views.collages.count_in_scene();
    click(&mut gui, "Take out");
    wait(&mut gui);
    // The others stay as beaker has chosen them. None of them was put in by hand.
    let collages = &gui.state().views.collages;
    assert_eq!(collages.count_in_scene(), count);
    assert!(collages.wish_of_scene().wanted.is_empty());
}
