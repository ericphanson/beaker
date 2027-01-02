//! The page with all backgrounds or decorations, the few in the panels, and where each of them comes from.

use egui::accesskit::Toggled;

use super::*;
use crate::nav::{Over, Step};
use crate::view::collages::library::{Shelf, What};

const SIZES: [[f32; 2]; 3] = [PHONE, [844.0, 390.0], [1280.0, 800.0]];

/// What can be chosen in the panel or on the page, in the order of reading, and whether it is chosen.
fn choices(gui: &Gui, role: egui::Role) -> Vec<(String, bool)> {
    let nodes = gui.query_all_by_role(role).filter_map(|node| {
        let (node, place) = (node.accesskit_node(), node.rect());
        let name = node.label()?.split(": ").next()?.to_string();
        let at = (place.top() as i32, place.left() as i32);
        Some((at, name, node.toggled() == Some(Toggled::True)))
    });
    let mut nodes = Vec::from_iter(nodes);
    nodes.sort();
    let nodes = nodes.into_iter();
    nodes.map(|(_, name, is_in)| (name, is_in)).collect()
}

/// Only the backgrounds.
pub(super) fn pictures(gui: &Gui) -> Vec<(String, bool)> {
    let is_picture = |name: &str| {
        let mut all = Scenery::ALL.iter();
        all.any(|scenery| What::Background(*scenery).title() == name)
    };
    let all = choices(gui, egui::Role::RadioButton).into_iter();
    all.filter(|(name, _)| is_picture(name)).collect()
}

#[test]
fn a_panel_shows_a_few_backgrounds_and_the_page_all_of_them() {
    for size in SIZES {
        let mut gui = collages(size);
        let paper = |gui: &Gui| gui.state().views.collages.shown_paper();
        open_tab(&mut gui, "Place");
        settle(&mut gui);
        let few = pictures(&gui);
        assert!((4..=7).contains(&few.len()), "{few:?}");
        assert!(!few.iter().any(|(_, is_in)| *is_in), "{few:?}");
        let all = format!("All {}", Scenery::ALL.len());
        gui.get_by_label(&all).click_accesskit();
        settle(&mut gui);
        assert_eq!(gui.state().nav.steps(), [Step::Library(Shelf::Backgrounds)]);
        // The groups have all of them, and those that suit the birds are also at the top.
        let there = pictures(&gui);
        let names = BTreeSet::from_iter(there.iter().map(|(name, _)| name));
        assert_eq!(names.len(), Scenery::ALL.len());
        assert_eq!(there[0], few[0]);
        // One that isn't among the few.
        let last = Scenery::ALL.iter().rev().find(|scenery| {
            let name = What::Background(**scenery).title();
            !few.iter().any(|(other, _)| *other == name)
        });
        let last = *last.unwrap();
        let what = What::Background(last);
        let label = format!("{}: {}", what.title(), what.credit());
        gui.get_all_by_label(&label)
            .next()
            .unwrap()
            .click_accesskit();
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(Paper::Picture(last)));
        // Nothing has moved.
        let names =
            |all: &[(String, bool)]| Vec::from_iter(all.iter().map(|(name, _)| name.clone()));
        assert_eq!(names(&pictures(&gui)), names(&there));
        let about = format!("About {}", what.title());
        assert_sees(&gui, &[&about]);

        // In the panel, it has the first place, in front of those that were there.
        click(&mut gui, "Done");
        settle(&mut gui);
        assert!(gui.state().nav.steps().is_empty());
        let now = pictures(&gui);
        assert_eq!(now[0], (what.title(), true));
        assert_eq!(names(&now)[1..4], names(&few)[..3]);
        // A phone has no room for that here.
        assert_eq!(sees(&gui, &about), size == SIZES[2]);
        click(&mut gui, "Undo");
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(Paper::Auto));
    }
}

#[test]
fn the_small_collage_leads_back_to_the_large_one() {
    let mut gui = collages(PHONE);
    open_tab(&mut gui, "Place");
    settle(&mut gui);
    click(&mut gui, &format!("All {}", Scenery::ALL.len()));
    settle(&mut gui);
    assert_eq!(gui.state().nav.steps().len(), 1);
    let small = gui.get_by_label("Back to the collage").rect().center();
    super::tap::tap_at(&mut gui, small.into());
    gui.run_steps(5);
    assert!(gui.state().nav.steps().is_empty());
}

#[test]
fn decorations_are_put_into_the_picture_on_their_page() {
    for size in SIZES {
        let mut gui = collages(size);
        open_tab(&mut gui, "Place");
        settle(&mut gui);
        let few = choices(&gui, egui::Role::CheckBox);
        assert!((4..=7).contains(&few.len()), "{few:?}");
        let all = format!("All {}", Decoration::ALL.len());
        gui.get_by_label(&all).click_accesskit();
        settle(&mut gui);
        let there = |gui: &Gui| {
            let all = gui.state().views.collages.decorations().into_iter();
            Vec::from_iter(all.map(|(what, _)| what))
        };
        for one in [Decoration::Kite, Decoration::Larch] {
            let what = What::Decoration(one);
            let label = format!("{}: {}", what.title(), what.credit());
            gui.get_all_by_label(&label)
                .next()
                .unwrap()
                .click_accesskit();
            settle(&mut gui);
            assert_sees(&gui, &[&format!("About {}", what.title())]);
        }
        assert_eq!(there(&gui), [Decoration::Kite, Decoration::Larch]);
        click(&mut gui, "Done");
        settle(&mut gui);
        let now = choices(&gui, egui::Role::CheckBox);
        for name in ["Kite", "Western larch"] {
            assert!(now.contains(&(name.to_string(), true)), "{now:?}");
        }
        // Once more takes one away, and it stays in the panel, so that it can come back.
        decorate(&mut gui, "Kite");
        assert_eq!(there(&gui), [Decoration::Larch]);
        let now = choices(&gui, egui::Role::CheckBox);
        assert!(now.contains(&("Kite".to_string(), false)), "{now:?}");
    }
}

#[test]
fn a_sheet_says_where_a_picture_comes_from() {
    for size in SIZES {
        let mut gui = collages(size);
        let ctx = gui.ctx.clone();
        open_tab(&mut gui, "Place");
        settle(&mut gui);
        let (first, _) = pictures(&gui).swap_remove(0);
        gui.get_by_label(&first).click_accesskit();
        settle(&mut gui);
        let about = format!("About {first}");
        if !sees(&gui, &about) {
            // A phone only has it on the page with all of them.
            gui.get_by_label(&format!("All {}", Scenery::ALL.len()))
                .click_accesskit();
            settle(&mut gui);
        }
        gui.get_by_label(&about).click_accesskit();
        gui.run_steps(5);
        let about = match gui.state().nav.over {
            Some(Over::About(what)) => what.title(),
            other => panic!("{other:?} is open"),
        };
        assert_eq!(about, first);
        press(&mut gui, Key::Escape);
        assert_eq!(gui.state().nav.over, None);
        for (what, texts) in [
            (
                What::Background(Scenery::Sea),
                [
                    "Calm Sea",
                    "Gustave Courbet, 1866",
                    "In the public domain",
                    "Its page at the museum",
                ],
            ),
            (
                What::Background(Scenery::Dunes),
                [
                    "Dunes",
                    "Photo by Peter Heeling",
                    "(CC0)",
                    "Its page on the web",
                ],
            ),
            (
                What::Decoration(Decoration::Reeds),
                [
                    "Cut out of this picture",
                    "Yellow-breasted Rail",
                    "Robert Havell",
                    "In the public domain",
                ],
            ),
        ] {
            gui.state_mut().apply(Action::Show(Over::About(what)), &ctx);
            gui.run_steps(5);
            assert_sees(&gui, &texts);
        }
    }
}

#[test]
fn the_pictures_keep_their_order_while_birds_are_found() {
    let (mut gui, records) = analyzing_at([390.0, 664.0]);
    send(&mut gui, (0..4).map(|photo| found_in(&records, photo)));
    settle(&mut gui);
    open_tab(&mut gui, "Place");
    let few = pictures(&gui);
    let all = format!("All {}", Scenery::ALL.len());
    send(&mut gui, (4..12).map(|photo| found_in(&records, photo)));
    settle(&mut gui);
    assert_eq!(pictures(&gui), few);
    gui.get_by_label(&all).click_accesskit();
    gui.run_steps(5);
    let there = pictures(&gui);
    send(&mut gui, (12..25).map(|photo| found_in(&records, photo)));
    send(&mut gui, [News::Ended(Ok(()))]);
    settle(&mut gui);
    assert_eq!(pictures(&gui), there);
}

#[test]
fn a_photo_of_ones_own_can_be_behind_the_birds() {
    for size in SIZES {
        let mut gui = collages(size);
        let ctx = gui.ctx.clone();
        let paper = |gui: &Gui| gui.state().views.collages.shown_paper();
        open_tab(&mut gui, "Place");
        settle(&mut gui);
        gui.get_by_role_and_label(egui::Role::Button, "Your photo")
            .click_accesskit();
        gui.run_steps(5);
        assert_eq!(gui.state().nav.steps(), [Step::Background]);
        // Any photo will do.
        let tiles = gui.query_all_by_label_contains(".webp, ");
        let first = tiles.into_iter().next().unwrap();
        let name = first.accesskit_node().label().unwrap();
        let name = name.split(", ").next().unwrap().to_string();
        first.click_accesskit();
        settle(&mut gui);
        assert!(gui.state().nav.steps().is_empty());
        let Some(Paper::Photo(_)) = paper(&gui) else {
            panic!("{:?} is behind the birds", paper(&gui));
        };
        let own = paper(&gui);
        assert!(gui.state().views.collages.shown_ground().unwrap().1);
        let chosen = (name.clone(), true);
        assert!(choices(&gui, egui::Role::RadioButton).contains(&chosen));
        gui.state_mut().apply(Action::Show(Over::Collage), &ctx);
        let offer = file(&mut gui);
        assert!(offer.command.contains("--background "), "{}", offer.command);
        assert!(offer.command.contains(&name), "{}", offer.command);
        let app = gui.state();
        let piece = &app.views.collages;
        let Paper::Photo(number) = piece.shown_paper().unwrap() else {
            unreachable!()
        };
        let photo = &app.collection.photos[piece.item(number).photo];
        let example = crate::examples::at(&photo.source.path).unwrap();
        let file = piece.leaf().file.unwrap();
        assert!(
            String::from_utf8_lossy(&file).contains(&example.source),
            "{}",
            example.title
        );
        press(&mut gui, Key::Escape);
        // The settings are for other collages, too.
        assert!(!matches!(
            gui.state().settings.collage.paper,
            Paper::Photo(_)
        ));
        click(&mut gui, "Undo");
        settle(&mut gui);
        assert_eq!(paper(&gui), Some(Paper::Auto));
        // It can be chosen again in the panel.
        gui.get_by_role_and_label(egui::Role::RadioButton, &name)
            .click_accesskit();
        settle(&mut gui);
        assert_eq!(paper(&gui), own);
    }
}
