//! Collages whose birds move.

use beaker::collage::Point;
use beaker_animation::Joint;

use super::*;
use crate::collage::animation::{FileKind, Move, Pace};
use crate::collage::Format;

/// A collage of the example photos, once all birds have begun to move.
fn animation(size: [f32; 2]) -> Gui<'static> {
    let mut gui = collages_at(20.0, size);
    click(&mut gui, "Natural");
    settle(&mut gui);
    watch(&mut gui, 20);
    gui
}

/// Whether a button is there and not gray.
fn can_click(gui: &Gui, label: &str) -> bool {
    let button = gui.query_by_label(label);
    button.is_some_and(|button| !button.accesskit_node().is_disabled())
}

/// Clicks "Save" as soon as that is possible. It is gray while something is still to come.
fn open_sheet(gui: &mut Gui) {
    wait_until(gui, |gui| can_click(gui, "Save"));
    click(gui, "Save");
    // The sheet comes from below.
    gui.run_steps(5);
}

/// Makes a file with the animation.
pub(super) fn save(gui: &mut Gui, kind: FileKind) {
    open_sheet(gui);
    // A still scene is always a picture.
    if kind != FileKind::Picture {
        click(gui, kind.title());
    }
    click(gui, &format!("Make the {}", kind.noun()));
    // It goes away again.
    gui.run_steps(5);
}

/// Lets so many frames of the screen pass. A step here takes less time than the studio has on a real screen.
pub(super) fn watch(gui: &mut Gui, frames: usize) {
    for _ in 0..frames.div_ceil(10) {
        wait_until(gui, |gui| gui.state().views.collages.can_all_move());
        gui.run_steps(10);
    }
}

/// The birds in the picture, wherever that is on the screen. On a computer, it is larger here than beside the designs.
fn in_picture(gui: &Gui) -> Vec<Pose> {
    let poses = gui.state().views.collages.poses().into_iter();
    let pose = |(_, place): (_, beaker::collage::Place)| {
        let at = egui::pos2(place.at.x, place.at.y);
        (place.bird, at, place.turn, place.is_mirrored)
    };
    poses.map(pose).collect()
}

/// Opens a tab on a phone. A computer shows all of them below each other.
pub(super) fn show(gui: &mut Gui, tab: &str) {
    if gui.query_by_role_and_label(egui::Role::Tab, tab).is_some() {
        open_tab(gui, tab);
    }
}

type Shapes = BTreeMap<u32, Vec<Point>>;

pub(super) fn shapes(gui: &Gui) -> Shapes {
    gui.state().views.collages.shapes()
}

/// The birds that are not as they were.
fn others(before: &Shapes, now: &Shapes) -> Vec<u32> {
    assert_eq!(before.len(), now.len());
    let has_moved = |(bird, shape): &(&u32, &Vec<Point>)| {
        let old = before[bird].iter().zip(*shape);
        old.map(|(a, b)| (*a - *b).length()).fold(0.0, f32::max) > 0.001
    };
    let moved = now.iter().filter(has_moved);
    moved.map(|(bird, _)| *bird).collect()
}

/// Selects a bird that has a neck, and returns it. All others stay as they are.
fn select(gui: &mut Gui) -> u32 {
    let at = gui.state().views.collages.a_bird();
    touch(gui, egui::TouchPhase::Start, at);
    touch(gui, egui::TouchPhase::End, at);
    gui.run_steps(3);
    if !sees(gui, "Sitting") {
        show(gui, "Joints");
    }
    assert_sees(gui, &["Sitting", "Flying", "Back to beaker's joints"]);
    gui.state().views.collages.selected().unwrap()
}

/// The same for a bird whose joints are to be corrected.
fn correct(gui: &mut Gui) -> u32 {
    let bird = select(gui);
    click(gui, "Correct the joints");
    bird
}

/// Drags a joint of the selected bird by some points.
fn drag_joint(gui: &mut Gui, joint: Joint, by: [f32; 2]) {
    use egui::TouchPhase::{End, Move, Start};
    let joints = gui.state().views.collages.joints_on_screen();
    let (_, at) = joints.into_iter().find(|(own, _)| *own == joint).unwrap();
    touch(gui, Start, at);
    for k in 1..=10 {
        let part = k as f32 / 10.0;
        touch(gui, Move, [at[0] + part * by[0], at[1] + part * by[1]]);
    }
    let to = [at[0] + by[0], at[1] + by[1]];
    let now = gui.state().views.collages.joints_on_screen();
    let (_, now) = now.into_iter().find(|(own, _)| *own == joint).unwrap();
    let off = (now[0] - to[0]).hypot(now[1] - to[1]);
    assert!(off < 0.5, "it is {off} points from the finger");
    touch(gui, End, to);
}

#[test]
fn the_birds_of_the_collage_move_until_they_are_paused() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = collages_at(20.0, size);
        let places = birds(&gui);
        let there = places.len();
        // Nothing moves by itself.
        assert!(!sees(&gui, "Pause") && !sees(&gui, "How often"));
        click(&mut gui, "Natural");
        settle(&mut gui);
        watch(&mut gui, 20);
        assert_sees(&gui, &["Pause"]);
        assert!(can_save(&gui));
        show(&mut gui, "Motion");
        let knobs = ["How often", "How much", "Speed"];
        assert_sees(&gui, &knobs);
        assert_sees(&gui, &["Nod", "Look around", "Hop"]);
        assert_eq!(moved(&places, &birds(&gui)), 0);
        let first = shapes(&gui);
        assert_eq!(first.len(), there);
        watch(&mut gui, 20);
        assert!(2 * others(&first, &shapes(&gui)).len() > there);

        click(&mut gui, "Pause");
        let still = shapes(&gui);
        gui.run_steps(60);
        assert!(others(&still, &shapes(&gui)).is_empty());
        // Nothing is drawn any more, either.
        assert!(gui.try_run().is_ok());
        click(&mut gui, "Play");
        watch(&mut gui, 20);
        assert!(2 * others(&still, &shapes(&gui)).len() > there);

        // Without any motion, all are as in their photos.
        for one in Move::ALL.into_iter().filter(|one| *one != Move::Hop) {
            // On a computer, they are below the edge of the panel.
            gui.get_by_label(one.title()).click_accesskit();
            gui.run_steps(3);
        }
        watch(&mut gui, 10);
        let still = shapes(&gui);
        gui.run_steps(60);
        assert!(others(&still, &shapes(&gui)).is_empty());
        click(&mut gui, "Undo");
        watch(&mut gui, 20);
        // The last one was "Blink".
        assert!(!others(&still, &shapes(&gui)).is_empty());
        assert_eq!(moved(&places, &birds(&gui)), 0, "they stay in their places");
    }
}

#[test]
fn another_design_moves_as_the_last_one_if_it_can() {
    let mut gui = animation([1280.0, 800.0]);
    let first = birds(&gui).len();
    click(&mut gui, "Circle");
    settle(&mut gui);
    watch(&mut gui, 20);
    let at = gui.state().views.collages.a_bird();
    touch(&mut gui, egui::TouchPhase::Start, at);
    touch(&mut gui, egui::TouchPhase::End, at);
    gui.run_steps(3);
    click(&mut gui, "Take out");
    settle(&mut gui);
    watch(&mut gui, 20);
    assert_eq!(birds(&gui).len(), first - 1);
    // A print is one picture. The birds move without it.
    gui.state_mut().views.collages.print_dots();
    settle(&mut gui);
    watch(&mut gui, 20);
    assert_eq!(birds(&gui).len(), first - 1);
    // In a kaleidoscope, there are no birds that could move.
    let choose = |gui: &mut Gui, kind: Kind| {
        gui.state_mut().views.collages.choose_design(kind);
        settle(gui);
    };
    choose(&mut gui, Kind::Kaleidoscope);
    assert!(can_save(&gui) && !sees(&gui, "Pause") && !sees(&gui, "Natural"));
    choose(&mut gui, Kind::Circle);
    watch(&mut gui, 20);
    // Then there is nothing to play, and it is a print again.
    click(&mut gui, "Still");
    settle(&mut gui);
    assert!(!sees(&gui, "Pause") && !sees(&gui, "Play"));
    assert!(gui.state().views.collages.is_print());
    // The movement is taken back by itself.
    click(&mut gui, "Undo");
    settle(&mut gui);
    watch(&mut gui, 20);
    assert_eq!(birds(&gui).len(), first - 1);
}

#[test]
fn decorations_stand_still_between_the_birds() {
    let mut gui = collages_at(60.0, [1280.0, 800.0]);
    rest(&mut gui);
    let there = birds(&gui).len();
    decorate(&mut gui, "Fern");
    let places = in_picture(&gui);
    assert_eq!(places.len(), there + 1);
    // The fern is still selected, but it has no joints.
    click(&mut gui, "Natural");
    settle(&mut gui);
    watch(&mut gui, 20);
    assert_sees(&gui, &["Nod"]);
    assert!(can_save(&gui));
    assert_eq!(moved(&places, &in_picture(&gui)), 0);
    assert_eq!(shapes(&gui).len(), there);
}

#[test]
fn a_joint_that_is_dragged_changes_only_its_bird() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = animation(size);
        // So that every bird turns its head within a few seconds.
        show(&mut gui, "Motion");
        turn(&mut gui, "How often", 20);
        watch(&mut gui, 10);
        click(&mut gui, "Pause");
        let before = shapes(&gui);
        let places = birds(&gui);
        let bird = correct(&mut gui);
        assert!(others(&before, &shapes(&gui)).is_empty());
        let joint = gui.state().views.collages.joints_on_screen()[0].0;
        drag_joint(&mut gui, joint, [7.0, 5.0]);
        wait_until(&mut gui, |gui| gui.state().views.collages.can_all_move());
        assert_eq!(moved(&places, &birds(&gui)), 0);
        // While it is corrected, it is as in its photo.
        let moved = |gui: &mut Gui, step: &str| {
            let still = shapes(gui);
            click(gui, "Play");
            // The neck only matters while the head is turned.
            let is_turned = |gui: &mut Gui| {
                let now = shapes(gui);
                let pairs = still.iter().zip(&now).filter(|((own, _), _)| **own == bird);
                let points = pairs.flat_map(|((_, old), (_, new))| old.iter().zip(new));
                points
                    .map(|(a, b)| (*a - *b).length())
                    .any(|away| away > 0.05)
            };
            let has_turned = (0..100).any(|_| {
                watch(gui, 10);
                is_turned(gui)
            });
            assert!(has_turned);
            click(gui, "Pause");
            let before = shapes(gui);
            click(gui, step);
            wait_until(gui, |gui| gui.state().views.collages.can_all_move());
            gui.run_steps(3);
            others(&before, &shapes(gui))
        };
        // The same moment with and without the correction.
        assert_eq!(moved(&mut gui, "Undo"), [bird]);
        assert!(!gui.state().views.collages.is_fixed(bird));
        click(&mut gui, "Done");
        assert!(can_save(&gui));

        let bird = correct(&mut gui);
        drag_joint(&mut gui, joint, [-7.0, 5.0]);
        assert_eq!(moved(&mut gui, "Back to beaker's joints"), [bird]);
        assert!(!gui.state().views.collages.is_fixed(bird));
        let is_flying = gui.state().views.collages.is_flying(bird);
        click(&mut gui, if is_flying { "Sitting" } else { "Flying" });
        wait_until(&mut gui, |gui| gui.state().views.collages.can_all_move());
        assert_ne!(gui.state().views.collages.is_flying(bird), is_flying);
    }
}

#[test]
fn bones_and_reasons_show_how_the_birds_are_moved() {
    for size in [PHONE, [1280.0, 800.0]] {
        let mut gui = animation(size);
        let shown = |gui: &Gui| gui.state().settings.shows_bones;
        assert!(!shown(&gui));
        click(&mut gui, "Show why");
        assert!(shown(&gui) && gui.state().settings.boxes.is_none());
        let bird = select(&mut gui);
        let is_flying = gui.state().views.collages.is_flying(bird);
        show(&mut gui, "Why");
        assert_sees(&gui, &["your photo"]);
        show(&mut gui, "Joints");
        // What somebody has chosen is the reason now.
        click(&mut gui, if is_flying { "Sitting" } else { "Flying" });
        wait_until(&mut gui, |gui| gui.state().views.collages.can_all_move());
        show(&mut gui, "Why");
        assert_sees(&gui, &["because you chose"]);
        click(&mut gui, "Done");
        click(&mut gui, "Show why");
        assert!(!shown(&gui) && !sees(&gui, "because you chose"));
    }
    let mut gui = animation([1280.0, 800.0]);
    press(&mut gui, Key::B);
    assert_sees(&gui, &["Show why", "Point at a bird"]);
    // The pointer doesn't have to select a bird.
    let at = gui.state().views.collages.a_bird();
    gui.hover_at(at.into());
    gui.run_steps(20);
    assert_sees(&gui, &[" your photo"]);
    assert_eq!(gui.state().views.collages.selected(), None);
}

/// Shows the bones, and returns the tags. None covers a head, and all stay while the birds move.
fn tags(gui: &mut Gui) -> Vec<(String, egui::Rect)> {
    settle(gui);
    watch(gui, 20);
    click(gui, "Show why");
    gui.run_steps(3);
    let (tags, heads) = gui.state().views.collages.tags();
    for (text, place) in &tags {
        let is_on_head = heads.iter().any(|head| head.intersects(*place));
        assert!(!text.is_empty() && !is_on_head, "{text}");
    }
    let before = shapes(gui);
    watch(gui, 20);
    assert!(!others(&before, &shapes(gui)).is_empty());
    assert_eq!(gui.state().views.collages.tags().0, tags);
    click(gui, "Show why");
    tags
}

#[test]
fn all_birds_have_a_tag_or_none_has() {
    let mut gui = animation([1280.0, 800.0]);
    let all = birds(&gui).len();
    assert!(all > 15 && tags(&mut gui).is_empty());
    while birds(&gui).len() > 4 {
        let at = gui.state().views.collages.a_bird();
        touch(&mut gui, egui::TouchPhase::Start, at);
        touch(&mut gui, egui::TouchPhase::End, at);
        gui.run_steps(3);
        click(&mut gui, "Take out");
        rest(&mut gui);
    }
    decorate(&mut gui, "Fern"); // It has no reasons, and doesn't count
    assert_eq!(tags(&mut gui).len(), 4);
}

#[test]
fn a_gif_has_the_birds_of_the_collage() {
    let mut gui = animation(PHONE);
    let number = birds(&gui).len();
    save(&mut gui, FileKind::Gif);
    assert!(!can_save(&gui));
    click(&mut gui, "Stop");
    assert!(can_save(&gui));
    save(&mut gui, FileKind::Gif);
    // The birds move meanwhile.
    let before = shapes(&gui);
    watch(&mut gui, 10);
    assert!(!others(&before, &shapes(&gui)).is_empty());
    wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
    assert_sees(&gui, &["Save…"]);
    let bytes = gui.state().views.collages.gif().unwrap();

    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut file = options.read_info(&bytes[..]).unwrap();
    let [width, height] = [file.width(), file.height()].map(usize::from);
    assert_eq!(width.max(height), 800);
    let mut shown = vec![[0_u8; 4]; width * height];
    let (mut first, mut has_changed) = (None, vec![false; width * height]);
    while let Some(frame) = file.read_next_frame().unwrap() {
        let columns = usize::from(frame.width);
        for (k, pixel) in frame.buffer.as_chunks::<4>().0.iter().enumerate() {
            let x = usize::from(frame.left) + k % columns;
            let y = usize::from(frame.top) + k / columns;
            if pixel[3] > 0 {
                shown[y * width + x] = *pixel;
                has_changed[y * width + x] |= first.is_some();
            }
        }
        first.get_or_insert_with(|| shown.clone());
    }
    let first = first.unwrap();
    assert!(first.iter().all(|pixel| pixel[3] == 255));
    let ground = first[0];
    let there = gui.state().views.collages.birds_in_picture();
    assert_eq!(there.len(), number);
    let mut moving = 0;
    for [left, top, right, bottom] in there {
        let row = |y: usize| {
            let from = (left * width as f32) as usize;
            let to = ((right * width as f32) as usize).min(width);
            y * width + from..y * width + to
        };
        let rows = (top * height as f32) as usize..((bottom * height as f32) as usize).min(height);
        let its = Vec::from_iter(rows.flat_map(row));
        // A thin bird covers little of the box around it.
        let covered = its.iter().filter(|&&k| first[k] != ground).count();
        assert!(5 * covered > its.len(), "{covered} of {}", its.len());
        let changed = its.iter().filter(|&&k| has_changed[k]).count();
        moving += usize::from(20 * changed > its.len());
    }
    assert!(10 * moving > 9 * number, "{moving} of {number} move");

    // A change makes the file outdated.
    show(&mut gui, "Motion");
    click(&mut gui, "Tail");
    gui.run_steps(3);
    assert!(can_save(&gui));
}

#[test]
fn a_gif_of_the_collage_stays_while_the_phone_is_turned() {
    let mut gui = animation(PHONE);
    save(&mut gui, FileKind::Gif);
    for [x, y] in [[844.0, 390.0], PHONE, [390.0, 790.0]] {
        gui.set_size([x, y].into());
        settle(&mut gui);
        watch(&mut gui, 10);
        wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
    }
    // Somebody who chooses a format wants that one.
    gui.state_mut().views.collages.choose_format(Format::Square);
    settle(&mut gui);
    watch(&mut gui, 10);
    assert!(gui.state().views.collages.gif().is_none());
}

#[test]
fn no_tab_has_to_be_scrolled_on_a_phone() {
    for size in [PHONE, [390.0, 660.0]] {
        let mut gui = animation(size);
        for kind in [Kind::Circle, Kind::Scene] {
            gui.state_mut().views.collages.choose_design(kind);
            // Then a scene also says which birds are left out.
            settle(&mut gui);
            let its = match kind {
                Kind::Scene => ["Background", "Plants"],
                _ => ["Title", "Decor"],
            };
            for tab in ["Birds", "Design", "Motion", "Format"]
                .into_iter()
                .chain(its)
            {
                open_tab(&mut gui, tab);
                let too_high = crate::frame::TOO_HIGH.get();
                assert!(too_high < 0.5, "{tab}: {too_high} on {size:?}");
            }
        }
        // The same for a bird.
        gui.state_mut().views.collages.choose_design(Kind::Circle);
        settle(&mut gui);
        watch(&mut gui, 20);
        correct(&mut gui);
        let too_high = crate::frame::TOO_HIGH.get();
        assert!(too_high < 0.5, "{too_high} on {size:?}");
    }
}

#[test]
fn a_hint_is_shown_once() {
    let mut gui = collages_at(20.0, PHONE);
    wait_for(&mut gui, "Touch a bird to change it");
    gui.run_steps(300);
    for tab in ["Birds", "Format", "Design"] {
        open_tab(&mut gui, tab);
        assert!(!sees(&gui, "Touch a bird"), "{tab}");
    }
    click(&mut gui, "Natural");
    settle(&mut gui);
    for is_first in [true, false] {
        click(&mut gui, "Show why");
        assert_eq!(sees(&gui, "Touch a bird to see why"), is_first);
        gui.run_steps(300);
        click(&mut gui, "Show why");
        assert!(!sees(&gui, "Touch a bird"));
    }
    // Whoever has touched one knows it.
    let mut gui = animation(PHONE);
    select(&mut gui);
    click(&mut gui, "Done");
    assert!(!sees(&gui, "Touch a bird"));
}

/// The knob with this name. Its label also has the value.
pub(super) fn knob<'a>(gui: &'a Gui, name: &str) -> egui_kittest::Node<'a> {
    let mut knobs = gui.get_all_by_role(egui::Role::Slider);
    let is_it = |knob: &egui_kittest::Node| {
        let label = knob.accesskit_node().label();
        label.is_some_and(|label| label.starts_with(name))
    };
    knobs.find(is_it).expect(name)
}

/// Turns the knob with this name by so many steps.
pub(super) fn turn(gui: &mut Gui, name: &str, steps: i32) {
    knob(gui, name).focus();
    gui.run_steps(2);
    let key = match steps > 0 {
        true => Key::ArrowRight,
        false => Key::ArrowLeft,
    };
    for _ in 0..steps.abs() {
        press(gui, key);
    }
}

#[test]
fn birds_do_not_jump_when_they_move_in_another_way() {
    let mut gui = animation([1280.0, 800.0]);
    let jump = |gui: &mut Gui| gui.state_mut().views.collages.furthest_jump();
    let first = shapes(&gui);
    jump(&mut gui);
    for (name, steps) in [
        ("Speed", 3),
        ("How much", 3),
        ("How often", 3),
        ("Speed", -3),
    ] {
        turn(&mut gui, name, steps);
        watch(&mut gui, 60);
    }
    let far = jump(&mut gui);
    assert!(0.0 < far && far < 0.03, "{far}");
    assert!(!others(&first, &shapes(&gui)).is_empty());
    // They also stay as they are if they get sharper pictures.
    click(&mut gui, "Pause");
    watch(&mut gui, 10);
    jump(&mut gui);
    gui.set_size([2000.0, 1400.0].into());
    settle(&mut gui);
    watch(&mut gui, 10);
    let far = jump(&mut gui);
    assert!(far < 0.03, "{far}");
}

#[test]
fn birds_get_their_joints_once_they_move() {
    let mut gui = collages_at(20.0, PHONE);
    let joints = |gui: &Gui| gui.state().views.collages.rounds_of_joints();
    assert_eq!(joints(&gui), 0);
    // They stay known.
    for pace in ["Natural", "Still", "Lively"] {
        click(&mut gui, pace);
        settle(&mut gui);
        assert_eq!(joints(&gui), 1);
    }
}

/// A collage and a scene as files for a website, in which a browser draws them.
#[test]
fn a_website_gets_a_script_or_a_page() {
    for choice in ["Natural", "Scene"] {
        let mut gui = collages_at(20.0, PHONE);
        click(&mut gui, choice);
        settle(&mut gui);
        open_sheet(&mut gui);
        click(&mut gui, "Script");
        assert_sees(
            &gui,
            &["<script src=\"", ".js\"></script>", "Copy this line"],
        );
        click(&mut gui, "Close");
        gui.run_steps(5);
        for kind in [FileKind::Script, FileKind::Page] {
            save(&mut gui, kind);
            assert_sees(&gui, &[&format!("Making the {}", kind.noun())]);
            wait_until(&mut gui, |gui| gui.state().views.collages.gif().is_some());
            let file = gui.state().views.collages.gif().unwrap();
            let file = std::str::from_utf8(&file).unwrap();
            assert_eq!(file.starts_with("<!DOCTYPE html>"), kind == FileKind::Page);
            assert!(file.contains("\"pictures\":") && file.contains("Animation of "));
            wait_for(&mut gui, " MB");
            click(&mut gui, "Close");
        }
    }
}

/// What somebody sees who wants the birds to move: "Save" is gray until the birds have their bones and the last scene is there. Once
/// it can be clicked, it stays so and opens its sheet.
#[test]
fn save_is_ready_once_and_opens_its_sheet() {
    for (kind, pace) in [
        (Kind::Circle, Pace::Natural),
        (Kind::Scene, Pace::Natural),
        (Kind::Scene, Pace::Still),
    ] {
        let mut gui = collages_at(20.0, PHONE);
        gui.state_mut().views.collages.begin_with(kind, pace);
        let (mut ready, mut rests) = (Vec::new(), 0);
        let start = Instant::now();
        while rests < 100 {
            assert!(start.elapsed().as_secs() < 120, "{}", all(&gui));
            std::thread::sleep(Duration::from_millis(5));
            // Every single frame counts.
            gui.step();
            ready.push(can_click(&gui, "Save"));
            let is_waiting = gui.state().status.wait.share().is_some();
            rests = if is_waiting { 0 } else { rests + 1 };
        }
        ready.dedup();
        assert_eq!(ready, [false, true], "{kind:?}, {pace:?}");
        open_sheet(&mut gui);
        assert_sees(
            &gui,
            &match pace {
                Pace::Still => ["Save the picture", "Make the picture"],
                _ => ["Save the animation", "Make the GIF"],
            },
        );
    }
}
