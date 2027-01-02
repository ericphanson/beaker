//! Colors, type and spacing. All grays are neutral, so that they do not tint the photos. There are two colors: blue for
//! what the owner does, and red for what is rejected or failed. Two sets of the same few values follow the appearance of
//! the system. [gui.md](../../docs/development/gui.md) says when to use which.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use egui::epaint::text::VariationCoords;
use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, FontTweak, Stroke, Theme,
    ThemePreference,
};

struct Palette {
    ground: Color32,
    field: Color32,
    hover: Color32,
    raised: Color32,
    hair: Color32,
    rail: Color32,
    pencil: Color32,
    ink: Color32,
    paper: Color32,
    blue: Color32,
    red: Color32,
    dim: Color32,
}

const LIGHT: Palette = Palette {
    ground: Color32::from_gray(0xfa),
    field: Color32::from_gray(0xe9),
    hover: Color32::from_gray(0xdf),
    raised: Color32::WHITE,
    hair: Color32::from_gray(0xda),
    rail: Color32::from_gray(0xa6),
    pencil: Color32::from_gray(0x5c),
    ink: Color32::from_gray(0x12),
    paper: Color32::WHITE,
    blue: Color32::from_rgb(0x1c, 0x39, 0xc2),
    red: Color32::from_rgb(0xb0, 0x20, 0x0f),
    dim: Color32::from_black_alpha(0x66),
};

const DARK: Palette = Palette {
    ground: Color32::from_gray(0x1e),
    field: Color32::from_gray(0x33),
    hover: Color32::from_gray(0x40),
    raised: Color32::from_gray(0x5a),
    hair: Color32::from_gray(0x3a),
    rail: Color32::from_gray(0x7a),
    pencil: Color32::from_gray(0xb0),
    ink: Color32::from_gray(0xf0),
    paper: Color32::from_gray(0x12),
    blue: Color32::from_rgb(0x6d, 0x8b, 0xff),
    red: Color32::from_rgb(0xf0, 0x6a, 0x55),
    dim: Color32::from_black_alpha(0xa0),
};

static IS_DARK: AtomicBool = AtomicBool::new(false);

fn palette() -> &'static Palette {
    match IS_DARK.load(Ordering::Relaxed) {
        true => &DARK,
        false => &LIGHT,
    }
}

/// Follows the settings, or else the appearance of the system. Call it before anything is drawn.
pub fn follow(ctx: &egui::Context, is_dark: Option<bool>) {
    let wanted = match is_dark {
        None => ThemePreference::System,
        Some(true) => ThemePreference::Dark,
        Some(false) => ThemePreference::Light,
    };
    if ctx.options(|options| options.theme_preference) != wanted {
        ctx.set_theme(wanted);
    }
    IS_DARK.store(ctx.theme() == Theme::Dark, Ordering::Relaxed);
}

/// The ground of everything but single photos, series and collages: pages, bars and sheets.
pub fn ground() -> Color32 {
    palette().ground
}

/// What stands out from the ground: buttons, text fields, controls, and tiles whose picture is not there yet.
pub fn field() -> Color32 {
    palette().field
}

/// A button under the pointer.
pub fn hover() -> Color32 {
    palette().hover
}

/// The chosen part of a control.
pub fn raised() -> Color32 {
    palette().raised
}

/// Lines between parts of a page.
pub fn hair() -> Color32 {
    palette().hair
}

/// Lines that are not set, such as the rail of a slider.
pub fn rail() -> Color32 {
    palette().rail
}

/// Secondary text.
pub fn pencil() -> Color32 {
    palette().pencil
}

/// Text, and the one main button of a screen.
pub fn ink() -> Color32 {
    palette().ink
}

/// Text on ink, blue or red.
pub fn paper() -> Color32 {
    palette().paper
}

/// What the owner does: selection, stars, limits.
pub fn blue() -> Color32 {
    palette().blue
}

/// Rejected or failed, and nothing else.
pub fn red() -> Color32 {
    palette().red
}

/// Lies over everything behind a sheet.
pub fn dim() -> Color32 {
    palette().dim
}

/// Behind single photos, series and collages, where somebody judges what they see. The first is the usual one.
pub const STAGES: [Color32; 4] = [
    Color32::from_gray(0x76),
    Color32::from_gray(0xd0),
    Color32::from_gray(0x1a),
    Color32::WHITE,
];

/// The sizes of all text. Numbers, controls and explanations are in Source Sans, and names of birds and titles in
/// Literata.
pub const SMALL: f32 = 14.0;
pub const BODY: f32 = 16.0;
pub const NAME: f32 = 17.0;
pub const TITLE: f32 = 23.0;
pub const HEADLINE: f32 = 36.0;

pub const MARGIN: f32 = 24.0;
pub const INDEX: f32 = 136.0;
pub const BUTTON: f32 = 32.0;
/// Of buttons and other controls. Photos have square corners.
pub const CORNER: CornerRadius = CornerRadius::same(8);
/// Of sheets.
pub const ROUND: u8 = 14;

/// Text in Source Sans, for controls and numbers.
pub fn sans(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Medium".into()))
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Bold".into()))
}

/// Text in Literata, for the sentence, names of species and titles.
pub fn serif(size: f32) -> FontId {
    // The letters of large text are drawn finer.
    let name = if size > 28.0 { "Display" } else { "Serif" };
    FontId::new(size, FontFamily::Name(name.into()))
}

/// For scientific names.
pub fn italic(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Italic".into()))
}

/// The files of Source Sans, Literata and the italic of Literata.
type Files = [&'static [u8]; 3];

#[cfg(any(test, not(target_arch = "wasm32")))]
const ALL_LETTERS: Files = [
    include_bytes!("../fonts/SourceSans3.ttf"),
    include_bytes!("../fonts/Literata.ttf"),
    include_bytes!("../fonts/Literata-Italic.ttf"),
];

/// Only the Latin letters. Visitors of the website wait for the program, and few of them need the others.
#[cfg(any(test, target_arch = "wasm32"))]
const LATIN: Files = [
    include_bytes!("../fonts/latin/SourceSans3.ttf"),
    include_bytes!("../fonts/latin/Literata.ttf"),
    include_bytes!("../fonts/latin/Literata-Italic.ttf"),
];

fn fonts([sans, serif, italic]: Files) -> FontDefinitions {
    let faces = [
        ("Sans", sans, Some(("wght", 400.0))),
        ("Medium", sans, Some(("wght", 500.0))),
        ("Bold", sans, Some(("wght", 600.0))),
        ("Serif", serif, Some(("opsz", 18.0))),
        ("Display", serif, Some(("opsz", 36.0))),
        ("Italic", italic, None),
    ];
    let mut fonts = FontDefinitions::empty();
    for (name, bytes, axis) in faces {
        let tweak = FontTweak {
            coords: VariationCoords::new(axis),
            ..FontTweak::default()
        };
        let data = FontData::from_static(bytes).tweak(tweak);
        fonts.font_data.insert(name.into(), Arc::new(data));
        // Sans has more letters than Serif.
        let list = Vec::from_iter([name, "Sans"].map(String::from));
        let family = match name {
            "Sans" => FontFamily::Proportional,
            _ => FontFamily::Name(name.into()),
        };
        fonts.families.insert(family, list);
    }
    fonts
        .families
        .insert(FontFamily::Monospace, vec!["Sans".into()]);
    fonts
}

/// Replaces the Latin letters by the complete fonts, whose files arrive the first time that a text needs another one.
#[cfg(target_arch = "wasm32")]
pub fn add_letters(ctx: &egui::Context, files: [Vec<u8>; 3]) {
    ctx.set_fonts(fonts(files.map(|file| &*file.leak())));
}

pub fn apply(ctx: &egui::Context) {
    #[cfg(not(target_arch = "wasm32"))]
    ctx.set_fonts(fonts(ALL_LETTERS));
    #[cfg(target_arch = "wasm32")]
    ctx.set_fonts(fonts(LATIN));
    ctx.options_mut(|options| {
        options.theme_preference = ThemePreference::System;
        options.fallback_theme = Theme::Light;
    });
    for (theme, colors) in [(Theme::Light, &LIGHT), (Theme::Dark, &DARK)] {
        ctx.style_mut_of(theme, |style| dress(style, colors));
    }
}

fn dress(style: &mut egui::Style, colors: &Palette) {
    for (text, font) in &mut style.text_styles {
        *font = match text {
            egui::TextStyle::Button => medium(BODY),
            egui::TextStyle::Heading => serif(TITLE),
            egui::TextStyle::Small => sans(SMALL),
            _ => sans(BODY),
        };
    }
    let spacing = &mut style.spacing;
    spacing.item_spacing = egui::vec2(8.0, 6.0);
    spacing.button_padding = egui::vec2(11.0, 4.0);
    spacing.interact_size.y = BUTTON;
    spacing.menu_margin = egui::Margin::same(6);
    spacing.window_margin = egui::Margin::same(20);
    style.interaction.selectable_labels = false;
    style.interaction.tooltip_delay = 0.4;
    let (ink, visuals) = (Stroke::new(1.0_f32, colors.ink), &mut style.visuals);
    visuals.panel_fill = colors.ground;
    visuals.window_fill = colors.ground;
    visuals.window_stroke = Stroke::new(1.0_f32, colors.rail);
    visuals.window_corner_radius = CORNER;
    visuals.menu_corner_radius = CORNER;
    visuals.window_shadow = egui::Shadow::NONE;
    visuals.popup_shadow = egui::Shadow::NONE;
    visuals.extreme_bg_color = colors.field;
    visuals.selection.bg_fill = colors.blue.gamma_multiply(0.25);
    visuals.selection.stroke = ink;
    visuals.hyperlink_color = colors.ink;
    visuals.error_fg_color = colors.red;
    visuals.text_cursor.stroke = Stroke::new(1.5_f32, colors.ink);
    let widgets = &mut visuals.widgets;
    for (state, fill) in [
        (&mut widgets.noninteractive, colors.field),
        (&mut widgets.inactive, colors.field),
        (&mut widgets.hovered, colors.hover),
        (&mut widgets.active, colors.hover),
        (&mut widgets.open, colors.hover),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.fg_stroke = ink;
        state.bg_stroke = Stroke::NONE;
        state.corner_radius = CORNER;
        state.expansion = 0.0;
    }
    widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, colors.hair);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::epaint::text::{Fonts, TextOptions};

    /// The website shows the names of all birds in the same way as the desktop app, without waiting for more letters.
    #[test]
    fn the_latin_letters_are_enough_for_the_names_of_birds() {
        let mut both =
            [ALL_LETTERS, LATIN].map(|files| Fonts::new(TextOptions::default(), fonts(files)));
        for font in [
            sans(SMALL),
            medium(BODY),
            bold(BODY),
            serif(NAME),
            italic(NAME),
        ] {
            for line in include_str!("../assets/species.txt").lines() {
                let [all, latin] = both.each_mut().map(|fonts| {
                    assert!(fonts.has_glyphs(&font, &line.replace('\t', "")), "{line}");
                    let mut fonts = fonts.with_pixels_per_point(2.0);
                    let text = fonts.layout_no_wrap(line.into(), font.clone(), Color32::BLACK);
                    text.size()
                });
                assert_eq!(all, latin, "{line}");
            }
        }
    }
}
