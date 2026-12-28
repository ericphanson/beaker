//! The years and the months, as dots that are as large as the number of birds in them.

use std::collections::BTreeMap;

use egui::{pos2, vec2, Align2, Role, ScrollArea, Sense, Ui, WidgetInfo};

use super::focus_ring;
use crate::collection::{When, MONTHS};
use crate::style::{blue, bold, ink, pencil, rail, sans, SMALL};

const ROW: f32 = 58.0;

/// A touch on a year or a month chooses it, and another one takes the choice back. Returns whether it changed.
pub fn calendar(
    ui: &mut Ui,
    name: &str,
    counts: &BTreeMap<i32, [usize; 12]>,
    when: &mut Option<When>,
) -> bool {
    if counts.is_empty() {
        super::note(ui, "These photos have no dates");
        return false;
    }
    let before = *when;
    let chosen = before.unwrap_or_default();
    let fits = |year: i32, month: Option<usize>| {
        chosen.year.is_none_or(|one| one == year)
            && chosen
                .month
                .zip(month)
                .is_none_or(|(one, month)| one as usize == month + 1)
    };
    ui.spacing_mut().item_spacing = vec2(0.0, 6.0);
    let width = ui.available_width();
    let mut touched = None;
    let years = Vec::from_iter(counts.iter().map(|(year, months)| {
        let own = months.iter().enumerate();
        let own = own.filter(|(month, _)| chosen.month.is_none_or(|one| one as usize == month + 1));
        let count: usize = own.map(|(_, count)| count).sum();
        let label = if counts.len() > 5 {
            format!("’{:02}", year.rem_euclid(100))
        } else {
            year.to_string()
        };
        (*year, label, count)
    }));
    let area = ScrollArea::horizontal()
        .id_salt("years")
        .auto_shrink([false, true]);
    area.show(ui, |ui| {
        ui.horizontal(|ui| {
            let wide = (width / years.len() as f32).clamp(36.0, 90.0);
            let most = years.iter().map(|(_, _, count)| *count).max();
            for (year, label, count) in &years {
                let is_own = chosen.year == Some(*year);
                let title = format!("{name}: {year}");
                let share = *count as f32 / most.unwrap_or(0).max(1) as f32;
                if dot(ui, wide, &title, label, share, is_own, fits(*year, None)) {
                    let year = (!is_own).then_some(*year);
                    touched = Some(When { year, ..chosen });
                }
            }
        });
    });
    ui.horizontal(|ui| {
        let of = |month: usize| -> usize {
            let years = counts.iter().filter(|(year, _)| fits(**year, None));
            years.map(|(_, months)| months[month]).sum()
        };
        let most = (0..12).map(of).max().unwrap_or(0).max(1) as f32;
        for (month, title) in MONTHS.iter().enumerate() {
            let is_own = chosen.month == Some(month as u32 + 1);
            let share = of(month) as f32 / most;
            let is_in = chosen.month.is_none() || is_own;
            let label = &title[..1];
            let title = format!("{name}: {title}");
            if dot(ui, width / 12.0, &title, label, share, is_own, is_in) {
                let month = (!is_own).then_some(month as u32 + 1);
                touched = Some(When { month, ..chosen });
            }
        }
    });
    if let Some(touched) = touched {
        *when = Some(touched).filter(|when| *when != When::default());
    }
    *when != before
}

/// A dot over its label. Returns whether it was touched.
fn dot(
    ui: &mut Ui,
    width: f32,
    title: &str,
    label: &str,
    share: f32,
    is_own: bool,
    is_in: bool,
) -> bool {
    let (rect, response) = ui.allocate_exact_size(vec2(width, ROW), Sense::click());
    let painter = ui.painter();
    let center = pos2(rect.center().x, rect.top() + 18.0);
    let radius = if share > 0.0 {
        2.5 + (width / 2.0 - 5.0).min(11.0) * share.sqrt()
    } else {
        1.5
    };
    let color = match (is_own, is_in && share > 0.0) {
        (true, _) => blue(),
        (false, true) => ink(),
        (false, false) => rail(),
    };
    painter.circle_filled(center, radius, color);
    let font = if is_own { bold(SMALL) } else { sans(SMALL) };
    let color = if is_own { blue() } else { pencil() };
    let at = pos2(rect.center().x, rect.bottom() - 11.0);
    painter.text(at, Align2::CENTER_CENTER, label, font, color);
    focus_ring(ui, &response, rect.shrink(1.0));
    response.widget_info(|| WidgetInfo::selected(Role::Button, true, is_own, title));
    response.clicked()
}
