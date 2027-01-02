//! The settings of a piece are in tabs. `view/collages/table.rs` checks what is in them, and this how they look.

use beaker::collage::print::Technique;

use super::*;
use crate::collage::animation::Pace;
use crate::frame::TOO_HIGH;

const SIZES: [[f32; 2]; 3] = [[1280.0, 800.0], PHONE, [390.0, 660.0]];

/// Only a scene needs a picture to decide which controls to show, for the light and wind.
fn show_design(gui: &mut Gui, kind: Kind) {
    gui.state_mut().views.collages.choose_design(kind);
    gui.draw();
    if kind.has_ground() {
        settle(gui);
    }
}

/// Touches a tab, or the button for its other page. The next frame shows what is there then.
fn turn_to(gui: &mut Gui, name: &str, role: egui::Role) {
    gui.get_by_role_and_label(role, name).click_accesskit();
    gui.draw();
    gui.draw();
}

/// Says by how much the tab that is open is too high for its place.
fn too_high(about: &str) -> Option<String> {
    let by = TOO_HIGH.get();
    (by > 0.5).then(|| format!("{about}: {by}"))
}

#[test]
fn nobody_has_to_scroll() {
    let mut all = Vec::new();
    for size in SIZES {
        let mut gui = collages_at(20.0, size);
        for kind in Kind::ALL {
            show_design(&mut gui, kind);
            for (pace, print) in [
                (Pace::Still, None),
                (Pace::Still, Some(Technique::Inks)),
                (Pace::Lively, None),
            ] {
                gui.state_mut().views.collages.set(|recipe| {
                    recipe.title = "A walk in May".into();
                    (recipe.motion.pace, recipe.print) = (Some(pace), print);
                });
                gui.draw();
                for tab in tabs(&gui) {
                    turn_to(&mut gui, tab, egui::Role::Tab);
                    let about = format!("{tab} of {kind:?}, {pace:?}, {print:?}, {size:?}");
                    all.extend(too_high(&about));
                    for button in ["More", "Back"] {
                        if gui.query_by_label(button).is_some() {
                            turn_to(&mut gui, button, egui::Role::Button);
                            all.extend(too_high(&format!("{button} in {about}")));
                        }
                    }
                }
            }
        }
    }
    assert!(all.is_empty(), "{}", all.join("\n"));
}

/// On a phone, a finger that slides over them turns one, so it could not get to those beyond the edge.
#[test]
fn all_knobs_are_in_sight() {
    for [width, height] in [[360.0, 740.0], [1280.0, 800.0]] {
        let mut gui = collages([width, height]);
        open_tab(&mut gui, "Birds");
        let painter = gui.ctx.layer_painter(egui::LayerId::background());
        let mut count = 0;
        for kind in Kind::ALL {
            show_design(&mut gui, kind);
            let collages = &mut gui.state_mut().views.collages;
            collages.set(|recipe| recipe.motion.pace = Some(Pace::Lively));
            gui.draw();
            for tab in tabs(&gui) {
                turn_to(&mut gui, tab, egui::Role::Tab);
                loop {
                    let knobs = gui.query_all_by_role(egui::Role::Slider);
                    let name = |knob: &egui_kittest::Node| knob.accesskit_node().label();
                    let knobs = knobs.map(|knob| (name(&knob).unwrap(), knob.rect()));
                    let knobs = Vec::from_iter(knobs);
                    for (k, (name, knob)) in knobs.iter().enumerate() {
                        let is_inside = knob.left() > 0.0 && knob.right() < width;
                        let is_apart = knobs[..k].iter().all(|(_, one)| !one.intersects(*knob));
                        assert!(is_inside && is_apart, "{kind:?} {tab} {knobs:?}");
                        let title = name.split(':').next().unwrap().to_string();
                        let font = crate::style::sans(crate::style::BODY - 1.0);
                        let text = painter.layout_no_wrap(title, font, egui::Color32::BLACK);
                        // There are 8 points between two knobs.
                        let has_room = text.size().x < knob.width() + 8.0;
                        assert!(has_room, "{kind:?} {name} {knob}");
                    }
                    count += knobs.len();
                    if gui.query_by_label("More").is_none() {
                        break;
                    }
                    turn_to(&mut gui, "More", egui::Role::Button);
                }
            }
        }
        assert!(count > 0);
    }
}

#[test]
fn another_design_keeps_the_tab_that_is_open() {
    for size in SIZES {
        let mut gui = collages_at(20.0, size);
        let is_open = |gui: &Gui, name: &str| {
            let tab = gui.query_by_role_and_label(egui::Role::Tab, name);
            tab.is_some_and(|tab| {
                let toggled = tab.accesskit_node().toggled();
                toggled == Some(egui::accesskit::Toggled::True)
            })
        };
        for name in ["Birds", "Place", "Title", "Paper"] {
            gui.state_mut().views.collages.choose_design(Kind::Circle);
            gui.draw();
            turn_to(&mut gui, name, egui::Role::Tab);
            // Some have no title. It is open again as soon as there is one.
            for kind in Kind::ALL.into_iter().chain([Kind::Heart]) {
                gui.state_mut().views.collages.choose_design(kind);
                gui.draw();
                let has_it = tabs(&gui).contains(&name);
                assert_eq!(is_open(&gui, name), has_it, "{name} of {kind:?}, {size:?}");
            }
        }
    }
}
