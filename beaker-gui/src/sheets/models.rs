//! Asks before the models are downloaded, because phones often are on mobile data.

use beaker::models::Role;
use beaker::watch::megabytes;
use egui::Ui;

use super::{line, main, say, End, Sheet};
use crate::view::{Action, Cx, Verb};
use crate::work::{self, ROLES};

#[derive(Default)]
pub struct Models;

/// The models that beaker needs for these options, with their sizes if they still have to be downloaded.
pub fn needed(cx: &Cx) -> Vec<(Role, Option<u64>)> {
    let roles = ROLES.iter().copied();
    let roles = roles.filter(|role| *role != Role::Identify || cx.settings.options.names);
    roles.map(|role| (role, work::missing(role))).collect()
}

pub fn missing(cx: &Cx) -> u64 {
    needed(cx).iter().filter_map(|(_, bytes)| *bytes).sum()
}

impl Sheet for Models {
    fn title(&self, cx: &Cx) -> String {
        match missing(cx) {
            0 => "The models are here".into(),
            _ => "Find the birds".into(),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let photos = cx.collection.photos.len();
        let of = match photos {
            _ if cx.has_examples => "your photos".into(),
            0 | 1 => "your photo".into(),
            _ => format!("your {}", beaker::count(photos, "photo")),
        };
        let needed = needed(cx);
        let size = match missing(cx) {
            0 => "Beaker keeps its models in this browser, so it works offline.".into(),
            bytes => format!(
                "For that, it downloads {}\u{a0}MB once. After that it works offline.",
                megabytes(bytes)
            ),
        };
        let does = if ROLES.contains(&Role::Identify) {
            "finds and names the birds"
        } else {
            "finds the birds"
        };
        say(
            ui,
            &format!(
                "Beaker {does} in {of} and checks which of them are sharp. {size} Your photos stay on this device."
            ),
        );
        for (role, bytes) in needed.into_iter().filter(|_| ROLES.len() > 1) {
            let (title, note) = match role {
                Role::Detect => ("Finding birds", "Also heads, directions and sharpness"),
                Role::Identify => ("Naming species", "Most species of the world"),
                Role::Cutout => ("Cutting out birds", "For collages"),
                Role::Quality => ("Technical quality", "Scores the whole photo"),
            };
            let end = match bytes {
                Some(bytes) => format!("{} MB", megabytes(bytes)),
                None => "Here".into(),
            };
            line(ui, title, note, End::Text(&end));
        }
        if !ROLES.contains(&Role::Identify) {
            super::quiet(
                ui,
                "Beaker cannot name species in a browser yet.",
                crate::style::pencil(),
            );
        }
    }

    fn foot(&self, cx: &Cx) -> Vec<Verb> {
        match missing(cx) {
            0 => Vec::new(),
            bytes => vec![
                Verb::new("Not now", Action::Download(false)),
                main(
                    format!("Download {} MB", megabytes(bytes)),
                    Action::Download(true),
                ),
            ],
        }
    }
}
