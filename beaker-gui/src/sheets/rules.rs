//! How beaker groups shots into series, and which it keeps.

use beaker::series::KEEP;
use egui::{RichText, Ui};

use super::{choice, line, quiet, End, Sheet};
use crate::collection::Rules;
use crate::style::{bold, pencil, SMALL};
use crate::view::{Action, Cx};
use crate::widgets::Slider;

/// Seconds between two shots.
const GAPS: [(f64, &str); 4] = [(1.0, "1 s"), (2.0, "2 s"), (5.0, "5 s"), (30.0, "30 s")];
/// The first limit for the detail. `evaluation/cull/RESULTS.md` says how many good and blurry shots it rejects.
const LIMIT: f32 = 11.5;
/// The highest limit for the detail.
pub const MOST: f32 = 30.0;

#[derive(Default)]
pub struct Choosing {
    /// The limit while the finger holds it.
    detail: Option<f32>,
}

/// Keeps all shots with at least this much detail, or only the best shot of each series if there is no limit.
pub fn with_limit(rules: Rules, detail: Option<f32>) -> Rules {
    let keep = detail.map_or(KEEP, |_| u16::MAX);
    Rules {
        keep,
        detail,
        ..rules
    }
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
        self.keep(ui, cx);
    }
}

impl Choosing {
    /// Which shots of a series beaker keeps.
    pub fn keep(&mut self, ui: &mut Ui, cx: &mut Cx) {
        let rules = cx.settings.rules;
        let title = "Of each series beaker keeps";
        let names = ["The best shot", "All sharp ones"];
        if let Some(k) = choice(ui, title, &names, rules.detail.is_some().into()) {
            set(cx, with_limit(rules, (k == 1).then_some(LIMIT)));
        }
        let Some(own) = self.detail.or(rules.detail) else {
            return;
        };
        ui.add_space(14.0);
        ui.label(RichText::new("Least sharpness").font(bold(SMALL)));
        let slider = Slider {
            name: "Least sharpness",
            value: own / MOST,
            text: &own.to_string(),
            is_own: true,
            step: 1.0 / MOST,
            ends: ["", "30"],
        };
        let new = slider.show(ui);
        if let Some((share, is_held)) = new {
            let detail = (share * MOST).round().max(1.0);
            self.detail = is_held.then_some(detail);
            if Some(detail) != rules.detail {
                set(cx, with_limit(rules, Some(detail)));
            }
        }
        ui.add_space(4.0);
        let text = "Beaker keeps every shot whose head shows this much detail, and no other. Birds that are far away show less.";
        quiet(ui, text, pencil());
    }
}
