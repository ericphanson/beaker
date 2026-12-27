//! Years by months, with a dot for the number of birds in each month.

use std::collections::BTreeMap;

use egui::{pos2, vec2, Align2, Key, Rect, Role, Sense, Stroke, Ui, WidgetInfo};

use super::{focus_ring, steps};
use crate::collection::{When, MONTHS};
use crate::style::{bold, sans, BLUE, INK, PENCIL, RAIL};

const ROW: f32 = 17.5;
const COLUMN: f32 = 18.6;
const LEFT: f32 = 46.0;

/// A click on a dot, a year or a month chooses it, and another click removes the choice. Returns whether it changed.
pub fn calendar(
    ui: &mut Ui,
    name: &str,
    counts: &BTreeMap<i32, [usize; 12]>,
    when: &mut Option<When>,
) -> bool {
    let (Some((&first, _)), Some((&last, _))) = (counts.first_key_value(), counts.last_key_value())
    else {
        super::note(ui, "No dates");
        return false;
    };
    // Cameras with a wrong clock write years like 1980. Then the empty years in between are left out.
    let years = if last - first <= 20 {
        Vec::from_iter(first..=last)
    } else {
        Vec::from_iter(counts.keys().copied())
    };
    let size = vec2(LEFT + 12.0 * COLUMN, ROW * (years.len() + 1) as f32);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let before = *when;
    let cell = |x: f32, y: f32| {
        let month = ((x - rect.left() - LEFT) / COLUMN + 0.5).floor();
        let year = years
            .get(((y - rect.top()) / ROW).floor().max(0.0) as usize)
            .copied();
        let month = (0.0..12.0).contains(&month).then_some(month as u32 + 1);
        When { year, month }
    };
    if response.clicked() {
        let pointer = response.interact_pointer_pos();
        let chosen = pointer.map(|pointer| cell(pointer.x, pointer.y));
        let chosen = chosen.filter(|chosen| *chosen != When::default());
        *when = if chosen == *when { None } else { chosen };
    }
    let by_year = steps(ui, &response, [Key::ArrowUp], [Key::ArrowDown]);
    let by_month = steps(ui, &response, [Key::ArrowLeft], [Key::ArrowRight]);
    if by_year != 0.0 || by_month != 0.0 {
        let chosen = when.get_or_insert(When {
            year: Some(last),
            month: None,
        });
        if by_year != 0.0 {
            let year = chosen.year.map_or(last, |year| year + by_year as i32);
            chosen.year = Some(year.clamp(first, last));
        }
        if by_month != 0.0 {
            // Before January come all months.
            let month = chosen.month.unwrap_or(0) as i32 + by_month as i32;
            chosen.month = u32::try_from(month.min(12)).ok().filter(|&month| month > 0);
        }
    }

    let painter = ui.painter();
    let is_chosen = |year: i32, month: u32| {
        when.is_some_and(|when| {
            when.year.is_none_or(|one| one == year) && when.month.is_none_or(|one| one == month)
        })
    };
    let most = counts.values().flatten().copied().max().unwrap_or(1).max(1) as f32;
    for (row, year) in years.iter().enumerate() {
        let y = rect.top() + (row as f32 + 0.5) * ROW;
        let is_own = when.is_some_and(|when| when.year == Some(*year));
        let (font, color) = if is_own {
            (bold(13.5), BLUE)
        } else {
            (sans(13.5), INK)
        };
        painter.text(pos2(rect.left(), y), Align2::LEFT_CENTER, year, font, color);
        for month in 0..12 {
            let center = pos2(rect.left() + LEFT + month as f32 * COLUMN, y);
            let count = counts.get(year).map_or(0, |months| months[month]);
            let radius = if count > 0 {
                2.0 + 5.5 * (count as f32 / most).sqrt()
            } else {
                1.0
            };
            let color = match (count, is_chosen(*year, month as u32 + 1)) {
                (0, _) => RAIL,
                (_, true) => BLUE,
                (_, false) if when.is_some() => RAIL,
                (_, false) => INK,
            };
            painter.circle_filled(center, radius, color);
        }
    }
    let y = rect.bottom() - 0.5 * ROW;
    for (month, title) in MONTHS.iter().enumerate() {
        let is_own = when.is_some_and(|when| when.month == Some(month as u32 + 1));
        let (font, color) = if is_own {
            (bold(12.5), BLUE)
        } else {
            (sans(12.5), PENCIL)
        };
        let at = pos2(rect.left() + LEFT + month as f32 * COLUMN, y);
        painter.text(at, Align2::CENTER_CENTER, &title[..1], font, color);
    }
    if let Some(pointer) = response.hover_pos() {
        let When { year, month } = cell(pointer.x, pointer.y);
        let (row, column) = (
            year.and_then(|year| years.iter().position(|one| *one == year)),
            month,
        );
        if let (Some(row), Some(column)) = (row, column) {
            let center = pos2(
                rect.left() + LEFT + (column - 1) as f32 * COLUMN,
                rect.top() + (row as f32 + 0.5) * ROW,
            );
            let place = Rect::from_center_size(center, vec2(COLUMN, ROW));
            painter.rect_stroke(
                place,
                2.0,
                Stroke::new(1.0_f32, INK),
                egui::StrokeKind::Inside,
            );
        }
    }
    focus_ring(ui, &response, rect.expand(3.0));
    response.widget_info(|| {
        let chosen = when.map(|when| when.text());
        let text = format!("{name}: {}", chosen.unwrap_or("any time".into()));
        WidgetInfo::labeled(Role::Slider, true, text)
    });
    if let Some(pointer) = response.hover_pos() {
        let here = cell(pointer.x, pointer.y);
        let of_year = |year: i32| counts.get(&year).copied().unwrap_or_default();
        let count: usize = match (here.year, here.month) {
            (Some(year), Some(month)) => of_year(year)[month as usize - 1],
            (Some(year), None) => of_year(year).iter().sum(),
            (None, Some(month)) => counts
                .values()
                .map(|months| months[month as usize - 1])
                .sum(),
            (None, None) => 0,
        };
        if here != When::default() {
            let text = format!("{}: {}", here.text(), beaker::count(count, "bird"));
            response.on_hover_text_at_pointer(text);
        }
    }
    *when != before
}
