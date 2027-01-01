//! Where the example photos, the fonts and the models come from.

use beaker::collage::{Decoration, Scenery, Typeface};
use egui::{OpenUrl, Ui};

use super::{line, line_with, quiet, say, section, End, Sheet};
use crate::collection::around;
use crate::examples;
use crate::style::pencil;
use crate::view::collages;
use crate::view::Cx;

#[derive(Default)]
pub struct Licenses;

/// What beaker contains or downloads, with the license and the source.
const PARTS: [(&str, &str, &str); 6] = [
    (
        "Models for finding, naming and cutting out birds",
        "Made for beaker. For non-commercial research and education only, because of the photos that they learned from",
        "https://github.com/ericphanson/beaker#license",
    ),
    (
        "Model for the quality of photos",
        "Made for beaker with scores from PaQ-2-PiQ by Zhenqiang Ying. Apache License 2.0",
        "https://github.com/ericphanson/beaker#license",
    ),
    (
        "ONNX Runtime",
        "Runs the models. By Microsoft, MIT License",
        "https://github.com/microsoft/onnxruntime",
    ),
    (
        "Literata",
        "By the Literata Project Authors, SIL Open Font License",
        "https://github.com/googlefonts/literata",
    ),
    (
        "Source Sans 3",
        "By Adobe, SIL Open Font License",
        "https://github.com/adobe-fonts/source-sans",
    ),
    (
        "Noto Sans",
        "By the Noto Project Authors, SIL Open Font License",
        "https://github.com/notofonts/latin-greek-cyrillic",
    ),
];

fn open(ui: &Ui, url: &str) {
    ui.ctx().open_url(OpenUrl::new_tab(url));
}

impl Sheet for Licenses {
    fn title(&self, _: &Cx) -> String {
        "Sources and licenses".into()
    }

    fn is_tall(&self) -> bool {
        true
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        section(ui, "The example photos");
        ui.add_space(8.0);
        say(
            ui,
            "The photographers gave these photos to the public domain (CC0) on iNaturalist. You may use them for \
             anything.",
        );
        for (photo, example) in examples::list().iter().enumerate() {
            let note = format!("By {}, {}", example.author, example.license);
            let side = if cx.has_examples { 40.0 } else { 0.0 };
            let is_clicked = line_with(
                ui,
                &example.title,
                &note,
                End::Text("Source"),
                side,
                |ui, rect| {
                    let one = &cx.collection.photos[photo];
                    let square = one
                        .size()
                        .zip(one.best_bird())
                        .map(|(size, bird)| around(size, &one.birds()[bird], false, 1.0, 0.8));
                    cx.paint(ui, rect, photo, square);
                },
            );
            if is_clicked {
                open(ui, &example.source);
            }
        }
        section(ui, "The backgrounds of collages");
        ui.add_space(8.0);
        say(
            ui,
            "These pictures are in the public domain. The museums and the photographers have released the scans and the photos \
             under CC0, so you may use them for anything.",
        );
        for scenery in Scenery::ALL {
            let origin = scenery.origin();
            let (author, license) = (origin.author, origin.license);
            let (Some(year), Some(source)) = (origin.year, origin.source) else {
                let note = format!("By {author}, {license}");
                line(ui, origin.title, &note, End::Nothing);
                continue;
            };
            let title = format!("{}: {}", collages::title(scenery.name()), origin.title);
            let note = format!("By {author}, {year}, {license}");
            if line(ui, &title, &note, End::Text("Source")) {
                open(ui, source);
            }
        }
        section(ui, "The decorations of collages");
        ui.add_space(8.0);
        say(
            ui,
            "They were cut out of old paintings, prints and photographs in the public domain, so you may use them for anything.",
        );
        for decoration in Decoration::ALL {
            let origin = decoration.origin();
            let note = format!("By {}, {}, {}", origin.author, origin.year, origin.license);
            let title = format!("{}: {}", collages::title(decoration.name()), origin.title);
            if line(ui, &title, &note, End::Text("Source")) {
                open(ui, origin.source);
            }
        }
        section(ui, "The fonts of collages");
        for font in Typeface::ALL {
            let [family, author, source] = font.origin();
            let note = format!("By {author}, {}", font.license());
            if line(ui, family, &note, End::Text("Source")) {
                open(ui, source);
            }
        }
        section(ui, "What beaker is made of");
        for (title, note, url) in PARTS {
            if line(ui, title, note, End::Text("Source")) {
                open(ui, url);
            }
        }
        // `just web-licenses` puts it into the published site.
        let all = "All other software, with the texts of the licenses";
        if cfg!(target_arch = "wasm32") && line(ui, "Everything else", all, End::Text("Open")) {
            open(ui, "THIRD-PARTY.txt");
        }
        ui.add_space(12.0);
        quiet(
            ui,
            "Beaker itself is open source, under the Apache License 2.0.",
            pencil(),
        );
    }
}
