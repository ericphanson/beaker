//! Corrects the name of a bird: beaker's guesses, or any species.

use beaker::species::Name;
use egui::{Id, Ui};

use super::{line, quiet, End, Sheet};
use crate::collection::Item;
use crate::names::{are_here, relatives, search};
use crate::style::pencil;
use crate::view::photo::percent;
use crate::view::{Action, Cx};
use crate::widgets;

#[derive(Default)]
pub struct Names {
    text: String,
    has_begun: bool,
}

/// Nobody reads more.
const MOST: usize = 40;

impl Sheet for Names {
    fn title(&self, _: &Cx) -> String {
        "What is it?".into()
    }

    fn is_tall(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let Some(item) = cx.nav.photo() else {
            return;
        };
        let id = Id::unique("another name");
        if !self.has_begun && !ui.is_sizing_pass() {
            self.has_begun = true;
            // On a phone, the keyboard would cover the guesses.
            if cx.frame.is_desk() {
                ui.memory_mut(|memory| memory.request_focus(id));
            }
        }
        let field = widgets::search(ui, id, &mut self.text, "Type a name", 46.0);
        ui.add_space(6.0);
        let is_done = field.lost_focus() && ui.input(|input| input.key_pressed(egui::Key::Enter));
        let bird = item
            .bird
            .and_then(|bird| cx.collection.photos[item.photo].birds().get(bird));
        let guesses = bird.and_then(|bird| bird.species.as_ref());
        let guesses = guesses.map_or(&[][..], |answer| &answer.guesses);
        let loading = || (!are_here()).then_some("Loading the names of all species");
        let typed = self.text.trim();
        if typed.is_empty() {
            for guess in guesses {
                let share = (100.0 * guess.probability).floor();
                let share = match share {
                    1.0.. => format!("{share:.0}%"),
                    _ => String::new(),
                };
                choose(ui, cx, item, guess, &share, false);
            }
            let first = guesses.first().map(|guess| relatives(&guess.scientific));
            let is_new = |name: &&Name| {
                let mut known = guesses.iter();
                known.all(|guess| guess.scientific != name.scientific)
            };
            let near = first.into_iter().flatten().filter(is_new);
            for name in Vec::from_iter(near.take(MOST)) {
                choose(ui, cx, item, name, "", false);
            }
            if let Some(note) = loading() {
                quiet(ui, note, pencil());
            }
            return;
        }
        let found = search(typed, MOST + 1);
        for (k, name) in found.iter().take(MOST).enumerate() {
            let known = guesses
                .iter()
                .find(|guess| guess.scientific == name.scientific);
            let note = known.map_or(String::new(), |guess| percent(guess.probability));
            choose(ui, cx, item, name, &note, is_done && k == 0);
        }
        if let Some(note) = loading() {
            quiet(ui, note, pencil());
        } else if found.len() > MOST {
            ui.add_space(10.0);
            quiet(ui, "There are more. Type another word.", pencil());
        }
        // Subspecies, hybrids, and birds that beaker does not know.
        let own = Name {
            scientific: typed.into(),
            english: None,
            probability: 1.0,
        };
        let title = format!("Use “{typed}”");
        let is_only = are_here() && found.is_empty() && is_done;
        if line(ui, &title, "As you typed it", End::Nothing) || is_only {
            give(cx, item, own);
        }
    }
}

fn choose(ui: &mut Ui, cx: &mut Cx, item: Item, name: &Name, note: &str, is_done: bool) {
    let title = name.english.as_ref().unwrap_or(&name.scientific);
    if line(ui, title, &name.scientific, End::Text(note)) || is_done {
        let name = Name {
            probability: 1.0,
            ..name.clone()
        };
        give(cx, item, name);
    }
}

fn give(cx: &mut Cx, item: Item, name: Name) {
    cx.act(Action::Close);
    cx.act(Action::Name(vec![(item, Some(name))]));
}
