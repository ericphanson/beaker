//! Asks before the models are downloaded, because phones often are on mobile data.

use beaker::models::Role;
use beaker::watch::{grouped, megabytes};
use egui::Ui;

use super::{line, main, say, End, Sheet};
use crate::status::{Load, Status};
use crate::view::{Action, Cx, Verb};
use crate::work::{self, Options};

#[derive(Default)]
pub struct Models;

/// The models that beaker uses with these options, with their sizes if they still have to be downloaded.
pub fn needed(cx: &Cx) -> Vec<(Role, Option<u64>)> {
    let mut roles = Vec::from_iter(cx.settings.options.roles());
    roles.push(Role::Cutout);
    let roles = roles.into_iter();
    let options = &cx.settings.options;
    roles
        .map(|role| (role, work::missing_of(role, options)))
        .collect()
}

pub fn missing(cx: &Cx) -> u64 {
    needed(cx).iter().filter_map(|(_, bytes)| *bytes).sum()
}

/// How far a model is, with all its files.
pub fn load(role: Role, status: &Status, options: &Options) -> Option<Load> {
    let is_own = |load: &&Load| work::files(role).any(|file| file == load.role);
    let mut load = *status.loads.iter().find(is_own)?;
    if load.is_downloading() {
        let others = work::files(role).filter(|file| *file != load.role);
        let others: u64 = others.filter_map(|file| work::missing(file, options)).sum();
        load.total = load.total.map(|all| all + others);
    }
    Some(load)
}

/// What a model does.
pub fn about(role: Role) -> (&'static str, &'static str) {
    match role {
        Role::Detect | Role::Joints | Role::Surfaces => (
            "Finding birds",
            "Also heads, directions, poses, sharpness and bones",
        ),
        Role::Identify => ("Naming species", "Most species of the world"),
        Role::Cutout => ("Cutting out birds", "For cutouts and collages"),
        Role::Quality => ("Technical quality", "Scores the whole photo"),
    }
}

impl Sheet for Models {
    fn title(&self, cx: &Cx) -> String {
        match cx.collection.photos.len() {
            0 => "Finding birds".into(),
            1 => "Your photo".into(),
            photos => format!("Your {} photos", grouped(photos as u64)),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let needed = needed(cx);
        let is_missing = |wanted| {
            needed
                .iter()
                .any(|(role, bytes)| *role == wanted && bytes.is_some())
        };
        let does = match (is_missing(Role::Detect), is_missing(Role::Identify)) {
            (true, true) => "finds and names the birds",
            (true, false) => "finds the birds",
            (false, true) => "names the birds",
            _ => "scores the technical quality",
        };
        let photos = match cx.collection.photos.len() {
            0 => "your photos".into(),
            1 => "your photo".into(),
            photos => format!("your {} photos", grouped(photos as u64)),
        };
        let text = match missing(cx) {
            0 => "Beaker has everything it needs for your photos, also when you are offline.".into(),
            bytes => format!(
                "Beaker {does} in {photos}. For that it downloads {}\u{a0}MB once, and then works offline. Your photos stay \
                 on this device.",
                megabytes(bytes)
            ),
        };
        say(ui, &text);
        for (role, bytes) in needed {
            let (title, note) = about(role);
            let end = match bytes {
                Some(bytes) => format!("{} MB", megabytes(bytes)),
                None => "Here".into(),
            };
            line(ui, title, note, End::Text(&end));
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

#[cfg(test)]
mod tests {
    use super::*;
    use beaker::watch::Event;

    #[test]
    fn bones_water_and_ground_are_a_part_of_the_model_that_finds_birds() {
        let files = Vec::from_iter(work::files(Role::Detect));
        assert_eq!(files, [Role::Detect, Role::Joints, Role::Surfaces]);
        assert_eq!(Vec::from_iter(work::files(Role::Cutout)), [Role::Cutout]);
        let mut status = Status::default();
        status.hear(Event::Downloading {
            role: Role::Joints,
            done: 300_000,
            total: Some(785_399),
        });
        let load = |role| load(role, &status, &Options::default());
        let detector = load(Role::Detect).unwrap();
        assert!(detector.done == 300_000 && detector.total >= Some(785_399));
        assert_eq!(load(Role::Cutout), None);
    }
}
