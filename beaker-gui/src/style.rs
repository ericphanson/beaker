//! Neutral greys, so that the window does not tint the photos, as on the sheet of `beaker cull`.

use std::sync::Arc;

use egui::{Color32, FontData, FontDefinitions, FontFamily, Rounding, Stroke, Theme};

/// Behind the photo.
pub const GROUND: Color32 = Color32::from_gray(0x1a);
pub const PANEL: Color32 = Color32::from_gray(0x26);
const BUTTON: Color32 = Color32::from_gray(0x3a);
const HOVERED: Color32 = Color32::from_gray(0x4a);
/// A button that is switched on.
const ON: Color32 = Color32::from_gray(0x68);
pub const TEXT: Color32 = Color32::from_gray(0xe6);
pub const QUIET: Color32 = Color32::from_gray(0xa8);
/// What the photographer rejects, and what went wrong.
pub const RED: Color32 = Color32::from_rgb(0xff, 0x6b, 0x57);

pub fn apply(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let noto = FontData::from_static(include_bytes!("../fonts/NotoSans-Regular.ttf"));
    fonts.font_data.insert("Noto Sans".into(), Arc::new(noto));
    let family = fonts.families.entry(FontFamily::Proportional).or_default();
    // Hack has the arrows.
    family.splice(0..0, ["Noto Sans".into(), "Hack".into()]);
    ctx.set_fonts(fonts);

    ctx.set_theme(Theme::Dark);
    ctx.style_mut_of(Theme::Dark, |style| {
        for font in style.text_styles.values_mut() {
            font.size = 14.0;
        }
        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 30.0;
        let visuals = &mut style.visuals;
        visuals.panel_fill = PANEL;
        visuals.window_fill = PANEL;
        visuals.extreme_bg_color = GROUND;
        visuals.selection.bg_fill = ON;
        visuals.selection.stroke = Stroke::new(0.0_f32, TEXT);
        let widgets = &mut visuals.widgets;
        widgets.noninteractive.fg_stroke.color = TEXT;
        widgets.inactive.weak_bg_fill = BUTTON;
        widgets.inactive.fg_stroke.color = TEXT;
        widgets.hovered.weak_bg_fill = HOVERED;
        widgets.active.weak_bg_fill = HOVERED;
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
            &mut widgets.open,
        ] {
            state.rounding = Rounding::same(4.0);
            state.bg_stroke = Stroke::NONE;
            state.expansion = 0.0;
        }
        // Also the one that the tab key led to.
        widgets.active.bg_stroke = Stroke::new(1.0_f32, TEXT);
    });
}
