//! Colors, type and spacing. The window is a photographer's gray card: all grays are neutral so that they do not tint
//! the photos. There are two colors, blue for what the owner does and red for what is rejected or failed.

use std::sync::Arc;

use egui::epaint::text::VariationCoords;
use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, FontTweak, Stroke, Theme,
};

pub const PAGE: Color32 = Color32::from_gray(0xcd);
/// The bands at the top and the bottom.
pub const BAND: Color32 = Color32::from_gray(0xb8);
/// Buttons, menus and panels.
pub const LABEL: Color32 = Color32::from_gray(0xf1);
pub const FIELD: Color32 = Color32::from_gray(0xcf);
/// The ground of segmented controls.
pub const WELL: Color32 = Color32::from_gray(0x9d);
/// Lines that are not set, such as the rail of a slider.
pub const RAIL: Color32 = Color32::from_gray(0x8f);
/// A tile whose picture is not there yet.
pub const EMPTY: Color32 = Color32::from_gray(0xc2);
pub const INK: Color32 = Color32::from_gray(0x12);
/// Secondary text.
pub const PENCIL: Color32 = Color32::from_gray(0x45);
/// What the owner does: selection, stars, limits.
pub const BLUE: Color32 = Color32::from_rgb(0x1c, 0x39, 0xc2);
/// Rejected or failed, and nothing else.
pub const RED: Color32 = Color32::from_rgb(0xb0, 0x20, 0x0f);
/// Lies over everything behind a sheet.
pub const DIM: Color32 = Color32::from_rgba_premultiplied(0x21, 0x21, 0x21, 0x8c);
/// The lines between the lines of a sheet.
pub const HAIR: Color32 = Color32::from_gray(0xda);
/// `WELL` on the light ground of a sheet.
pub const WELL_IN_SHEET: Color32 = Color32::from_gray(0xc8);
/// Behind single photos and collages.
pub const STAGES: [Color32; 4] = [
    Color32::from_gray(0x76),
    PAGE,
    Color32::from_gray(0x1a),
    Color32::WHITE,
];

pub const MARGIN: f32 = 24.0;
pub const INDEX: f32 = 136.0;
pub const BUTTON: f32 = 32.0;
pub const CORNER: CornerRadius = CornerRadius::same(3);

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

fn fonts() -> FontDefinitions {
    let sans: &[u8] = include_bytes!("../fonts/SourceSans3.ttf");
    let serif: &[u8] = include_bytes!("../fonts/Literata.ttf");
    let italic: &[u8] = include_bytes!("../fonts/Literata-Italic.ttf");
    let faces = [
        ("Sans", sans, "wght", 400.0),
        ("Medium", sans, "wght", 500.0),
        ("Bold", sans, "wght", 600.0),
        ("Serif", serif, "opsz", 18.0),
        ("Display", serif, "opsz", 36.0),
        ("Italic", italic, "opsz", 18.0),
    ];
    let mut fonts = FontDefinitions::empty();
    for (name, bytes, axis, value) in faces {
        let tweak = FontTweak {
            coords: VariationCoords::new([(axis, value)]),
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

pub fn apply(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_theme(Theme::Light);
    ctx.style_mut_of(Theme::Light, |style| {
        for (text, font) in &mut style.text_styles {
            *font = match text {
                egui::TextStyle::Button => medium(15.0),
                egui::TextStyle::Heading => serif(21.0),
                egui::TextStyle::Small => sans(13.5),
                _ => sans(15.0),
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
        let visuals = &mut style.visuals;
        visuals.panel_fill = PAGE;
        visuals.window_fill = LABEL;
        visuals.window_stroke = Stroke::new(1.0_f32, INK);
        visuals.window_corner_radius = CORNER;
        visuals.menu_corner_radius = CORNER;
        visuals.window_shadow = egui::Shadow::NONE;
        visuals.popup_shadow = egui::Shadow::NONE;
        visuals.extreme_bg_color = FIELD;
        visuals.selection.bg_fill = BLUE.gamma_multiply(0.25);
        visuals.selection.stroke = Stroke::new(1.0_f32, INK);
        visuals.hyperlink_color = INK;
        visuals.error_fg_color = RED;
        visuals.text_cursor.stroke = Stroke::new(1.5_f32, INK);
        let widgets = &mut visuals.widgets;
        for (state, fill) in [
            (&mut widgets.noninteractive, LABEL),
            (&mut widgets.inactive, LABEL),
            (&mut widgets.hovered, Color32::WHITE),
            (&mut widgets.active, Color32::WHITE),
            (&mut widgets.open, Color32::WHITE),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.fg_stroke = Stroke::new(1.0_f32, INK);
            state.bg_stroke = Stroke::NONE;
            state.corner_radius = CORNER;
            state.expansion = 0.0;
        }
        widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, WELL);
    });
}
