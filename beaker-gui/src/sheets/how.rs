//! Explains what happens to the photos, for people who have never heard of machine learning.

use beaker::models::{default_model, Role};
use beaker::watch::megabytes;
use egui::{OpenUrl, Ui};

use super::{line, models, quiet, say, section, End, Sheet};
use crate::style::pencil;
use crate::view::Cx;

#[derive(Default)]
pub struct How;

const MORE: &str = "https://github.com/ericphanson/beaker/blob/main/docs/models.md";

/// The multiplications of each model in billions, for one photo or one bird, from `tools/operations.py`. There are about
/// as many additions. A new model needs new numbers, so this has the names of those that were counted.
const WORK: [(Role, &str, f64, &str); 4] = [
    (
        Role::Detect,
        "bird-orientation-detector-v3.1.0",
        12.6,
        "photo",
    ),
    (Role::Identify, "bird-species-model-v2.1.0", 6.9, "bird"),
    (Role::Cutout, "bird-cutout-768", 2.0, "bird"),
    (Role::Quality, "quality-model-v2.1", 0.3, "photo"),
];
/// The same for the additions to the model that finds birds, without what that model does.
const ADDITIONS: [(Role, &str, f64, &str); 1] =
    [(Role::Joints, "bird-joints-v1.0.0", 0.154, "bird")];

/// A line for each of these models.
fn list(ui: &mut Ui, all: &[(Role, &str, f64, &str)]) {
    for &(role, _, billions, each) in all {
        let (title, does) = models::about(role);
        let note = format!("{does}. {billions:.1} billion multiplications per {each}");
        let size = format!("{} MB", megabytes(default_model(role).bytes));
        line(ui, title, &note, End::Text(&size));
    }
}

/// `0.4 seconds`, `12 seconds`
fn seconds(time: f64) -> String {
    match time {
        10.0.. => format!("{time:.0} seconds"),
        0.1.. => format!("{time:.1} seconds"),
        _ => "less than 0.1 seconds".into(),
    }
}

impl Sheet for How {
    fn title(&self, _: &Cx) -> String {
        "How it works".into()
    }

    fn is_tall(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        say(
            ui,
            match cfg!(target_arch = "wasm32") {
                true => {
                    "Beaker finds, names and cuts out birds with four small models. Your browser downloads them when you \
                     add photos, and after that, it even works offline. The models run right here on your device, so \
                     nobody else gets to see your photos."
                }
                false => {
                    "Beaker finds, names and cuts out birds with four small models. They run on this computer, so nobody \
                     else gets to see your photos, and it even works offline."
                }
            },
        );
        section(ui, "Learning from examples");
        ui.add_space(8.0);
        say(
            ui,
            "You could try to write down how to recognize a magpie: black and white, long tail, and so on. But in photos, \
             birds turn away, sit in the shade or hide behind a branch. So nobody wrote rules for this. Each model looked \
             at many photos, up to 1.4 million of them. Whenever its answer was wrong, a computer adjusted the numbers \
             in the model a little, until most answers were right.",
        );
        say(
            ui,
            "The result is a long list of multiplications and additions. The colors of your photo go in at one end, and \
             an answer comes out at the other, such as where the bird is, or that it is probably a magpie.",
        );
        say(
            ui,
            "What a model has learned fits into a surprisingly small file. The one that tells 7,306 species apart has 21 \
             MB, and the others only have 2 to 13 MB. A single photo from a good camera can be larger than that.",
        );
        say(
            ui,
            "That is all there is to it. A model does its one task and nothing else, and it doesn't learn from your \
             photos. It can be wrong, especially with rare birds and blurry photos.",
        );
        section(ui, "Four small models");
        list(ui, &WORK);
        ui.add_space(12.0);
        // Phones differ, so there is only a time if it was measured here.
        let text = match cx.status.speed {
            Some(speed) => format!(
                "Billions sound like a lot, but this device finds the birds in a photo in {}.",
                seconds(1.0 / speed)
            ),
            None => "Billions sound like a lot, but a recent phone can do more than a trillion multiplications per \
                     second."
                .into(),
        };
        quiet(ui, &text, pencil());
        section(ui, "Small additions");
        ui.add_space(8.0);
        say(
            ui,
            "The model that finds birds sees more in a photo than where they are. A small addition uses this for another task, \
             while the model looks at the photo once more. So it is much smaller than a model of its own.",
        );
        list(ui, &ADDITIONS);
        section(ui, "Collages");
        ui.add_space(8.0);
        say(
            ui,
            "No model arranges the birds in a collage. Beaker calculates where each one fits, from its outline and the \
             direction it is facing. This works like a recipe: the same birds with the same settings always result in \
             the same collage. Shuffle only starts from a different number.",
        );
        section(ui, "Bones");
        ui.add_space(8.0);
        say(
            ui,
            &format!(
                "On a photo, \"Bones\" shows where the neck, the back, the tail, the legs and the spread wings of a bird are. \
                 A small addition to the model that finds birds marks these places.{} It learned from about 1,900 birds, and \
                 still misses some places, most often feet. Beaker doesn't draw what it isn't sure of.",
                match cfg!(target_arch = "wasm32") {
                    true => " Your browser only downloads it (1 MB) when you use \"Bones\" or let birds move.",
                    false => "",
                }
            ),
        );
        section(ui, "Birds that move");
        ui.add_space(8.0);
        say(
            ui,
            "In an animation, birds fly, swim and walk through a scene, or move in their places in a collage, but each one is \
             still a photo. Beaker covers it with a mesh of small triangles, which works like a sheet of rubber. The places \
             that \"Bones\" shows are its joints: when a wing turns around the shoulder, the mesh stretches, and the picture on \
             it bends along. Nothing is drawn or added: every feather comes from your photos.",
        );
        say(
            ui,
            "What a bird does follows from its photo and a few simple rules. If it was flying, it beats its wings, if it was \
             swimming, it swims, and if it was sitting, it looks around and flicks its tail. A bird only flies away if there \
             is also a photo of its species in the air. A wing holds still if beaker can't find it, or if moving it would \
             tear the picture. Only the moments and the places are left to chance. Turn on \"Show why\" to see the joints, and \
             the reasons for what each bird does. An open circle is only a guess from the outline.",
        );
        section(ui, "What about generative AI?");
        ui.add_space(8.0);
        say(
            ui,
            "Beaker doesn't use it on your photos. The models behind chatbots and image generators are often thousands \
             of times larger and run in data centers. Recognizing things in photos is an older kind of machine learning. \
             It is good at one task at a time, and efficient enough for a phone. Nothing is made up, either: the birds \
             in a collage are cut out of your photos, and prints are calculated from them.",
        );
        say(
            ui,
            "Generative AI did help a lot with making beaker. Claude wrote most of the code, and larger AI models \
             labeled many of the photos that the small models learned from.",
        );
        let note = "How they were trained, and how often they are right";
        if line(ui, "More about the models", note, End::Text("Open")) {
            ui.ctx().open_url(OpenUrl::new_tab(MORE));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_numbers_belong_to_the_models_that_are_used() {
        for (role, name, ..) in WORK.into_iter().chain(ADDITIONS) {
            assert_eq!(default_model(role).name, name, "count its operations");
        }
    }

    #[test]
    fn times_are_short_to_read() {
        let texts = [0.04, 0.43, 3.0, 12.4].map(seconds);
        let expected = [
            "less than 0.1 seconds",
            "0.4 seconds",
            "3.0 seconds",
            "12 seconds",
        ];
        assert_eq!(texts, expected);
    }
}
