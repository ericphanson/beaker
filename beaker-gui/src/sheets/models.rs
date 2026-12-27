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
        match needed(cx)
            .iter()
            .filter(|(_, bytes)| bytes.is_some())
            .count()
        {
            0 => "The models are here".into(),
            1 => "Beaker needs a model".into(),
            _ => "Beaker needs two models".into(),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        say(
            ui,
            "Models are downloaded once and kept in this browser. After that beaker works offline. It looks at your \
             photos on this device and sends them nowhere.",
        );
        for (role, bytes) in needed(cx) {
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
            ui.add_space(10.0);
            super::quiet(
                ui,
                "Beaker cannot name species in a browser yet.",
                crate::style::PENCIL,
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
