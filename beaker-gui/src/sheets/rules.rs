//! How beaker groups shots into series, and which it keeps.

use beaker::series::KEEP;
use egui::{RichText, Ui};

use super::{choice, line, quiet, End, Sheet};
use crate::collection::Rules;
use crate::style::{bold, pencil, SMALL};
use crate::view::{Action, Cx};
use crate::widgets::Slider;

/// Seconds between two shots, and how many of a series are kept.
const GAPS: [(f64, &str); 4] = [(1.0, "1 s"), (2.0, "2 s"), (5.0, "5 s"), (30.0, "30 s")];
const KEEPS: [(u16, &str); 4] = [(1, "1"), (2, "2"), (3, "3"), (u16::MAX, "All")];
/// The highest limit for the detail.
pub const MOST: f32 = 30.0;

#[derive(Default)]
pub struct Choosing {
    /// The limit while the finger holds it.
    detail: Option<f32>,
}

/// Changes the rules at once, which moves nothing but beaker's proposals.
pub fn set(cx: &mut Cx, rules: Rules) {
    let mut settings = cx.settings.clone();
    settings.rules = rules;
    cx.act(Action::Set(Box::new(settings)));
}

impl Sheet for Choosing {
    fn title(&self, _: &Cx) -> String {
        "How beaker chooses".into()
    }

    fn close(&self) -> &'static str {
        "Done"
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rules = cx.settings.rules;
        let near = |gap: f64| {
            let off = |(own, _): &(f64, &str)| (own / gap).ln().abs();
            let all = GAPS.iter().enumerate();
            let best = all.min_by(|a, b| off(a.1).total_cmp(&off(b.1)));
            best.map_or(0, |(k, _)| k)
        };
        if let Some(k) = choice(
            ui,
            "A new series begins after",
            &GAPS.map(|g| g.1),
            near(rules.gap),
        ) {
            let gap = GAPS[k].0;
            set(cx, Rules { gap, ..rules });
        }
        let note =
            "Each pose of the bird becomes its own series. Works best with one bird per photo.";
        ui.add_space(6.0);
        if line(ui, "Split series by pose", note, End::Check(rules.by_pose)) {
            let by_pose = !rules.by_pose;
            set(cx, Rules { by_pose, ..rules });
        }
        let own = KEEPS.iter().position(|(keep, _)| *keep == rules.keep);
        let title = "Of each series beaker keeps at most";
        if let Some(k) = choice(ui, title, &KEEPS.map(|k| k.1), own.unwrap_or(KEEP as usize)) {
            let keep = KEEPS[k].0;
            set(cx, Rules { keep, ..rules });
        }
        ui.add_space(14.0);
        ui.label(RichText::new("Least detail").font(bold(SMALL)));
        let own = self.detail.or(rules.detail).unwrap_or(0.0);
        let text = if own > 0.0 {
            format!("{own:.0}")
        } else {
            "Any".into()
        };
        let share = own / MOST;
        let slider = Slider {
            name: "Least detail",
            value: share,
            text: &text,
            is_own: own > 0.0,
            step: 1.0 / MOST,
            ends: ["", "30"],
        };
        let new = slider.show(ui);
        if let Some((share, is_held)) = new {
            let detail = (share * MOST).round();
            self.detail = is_held.then_some(detail);
            let detail = Some(detail).filter(|detail| *detail > 0.0);
            if detail != rules.detail {
                set(cx, Rules { detail, ..rules });
            }
        }
        ui.add_space(4.0);
        let text = "Shots whose heads show less detail are not kept, even if they are the best of their series. Birds that are far away show less.";
        quiet(ui, text, pencil());
    }
}
