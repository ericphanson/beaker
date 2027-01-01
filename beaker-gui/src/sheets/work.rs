//! What beaker is doing, what it saved, and which photos failed.

use beaker::watch::{grouped, megabytes};
use beaker::{count, models::Role};
use egui::{RichText, Ui};

use super::{bar, fact, line, main, quiet, say, End, Sheet};
use crate::collection::Item;
use crate::nav::Step;
use crate::status::{Load, State, Status};
use crate::style::{field, medium, pencil, red, sans, BODY};
use crate::view::{Action, Cx, Verb};
use crate::widgets::Button;
use crate::work::{self, Options};

#[derive(Default)]
pub struct Work;

impl Sheet for Work {
    fn title(&self, cx: &Cx) -> String {
        let status = cx.status;
        let photos = count(status.all, "photo");
        let left = status.all - status.done;
        match &status.state {
            State::Idle if status.lacks_program() => "Loading failed".into(),
            State::Idle if status.is_fetching() => "Downloading models".into(),
            State::Idle if status.unfetched.is_some() => "The models are missing".into(),
            State::Working if status.all == 0 => "Looking for photos".into(),
            State::Working => format!("Finding birds in {photos}"),
            State::Stopping => "Stopping".into(),
            State::Stopped => "Stopped".into(),
            State::Failed(_) => "Beaker had to stop".into(),
            State::Idle if left > 0 => format!("{} not analyzed yet", count(left, "photo")),
            State::Idle if status.unnamed > 0 => {
                format!("{} not named yet", count(status.unnamed, "photo"))
            }
            State::Idle if status.trouble.is_some() => "Something went wrong".into(),
            State::Idle => format!("Finished {photos}"),
        }
    }

    fn body(&mut self, ui: &mut Ui, cx: &mut Cx) {
        progress(ui, cx);
        saving(ui, cx);
        problems(ui, cx);
        let status = cx.status;
        let is_open =
            status.is_fetching() || status.unfetched.is_some() || status.program.is_some();
        let is_done = status.state == State::Idle && !status.has_rest() && !is_open;
        if is_done && status.failed + status.lost.len() == 0 && status.trouble.is_none() {
            say(
                ui,
                "Beaker has looked at every photo, and none of them failed.",
            );
        }
    }

    fn foot(&self, cx: &Cx) -> Vec<Verb> {
        let what = if cx.status.done > 0 {
            "birds"
        } else {
            "photos"
        };
        let look = main(format!("Look at the {what}"), Action::Close);
        let has_rest = cx.status.has_rest();
        match &cx.status.state {
            State::Working => vec![Verb::new("Stop", Action::Stop), look],
            State::Idle if cx.status.is_fetching() => vec![Verb::new("Stop", Action::Stop)],
            State::Idle if cx.status.unfetched.is_some() => {
                vec![main("Try again", Action::Download(true))]
            }
            State::Failed(_) => vec![main("Try again", Action::GoOn)],
            State::Stopped | State::Idle if has_rest => vec![main("Go on", Action::GoOn)],
            _ => Vec::new(),
        }
    }
}

fn failed(ui: &mut Ui, text: &str) {
    let text = RichText::new(text).font(sans(BODY)).color(red());
    ui.add(egui::Label::new(text.line_height(Some(20.0))).wrap());
}

fn small_button(ui: &mut Ui, text: &str, name: &str) -> bool {
    ui.add_space(8.0);
    let button = Button::new(text).fill(field()).name(name);
    let is_clicked = button.show(ui).clicked();
    ui.add_space(8.0);
    is_clicked
}

fn progress(ui: &mut Ui, cx: &mut Cx) {
    let status = cx.status;
    let mut loads = status.loads.iter();
    let is_waiting = status.program.is_some()
        || loads.any(|load| load.role == Role::Detect || status.state == State::Idle);
    match &status.state {
        State::Working | State::Idle if status.program.is_some() => {
            say(
                ui,
                "Beaker is still downloading the code that analyzes photos.",
            );
        }
        State::Working | State::Idle if is_waiting => {
            let mut text = "Beaker downloads its models once, and then works offline.".to_string();
            text += match status.state {
                State::Idle => " You don't have to wait before you add photos.",
                _ => " Meanwhile you can look at your photos.",
            };
            say(ui, &text);
        }
        State::Working => {
            let left = status.left().map(|left| format!("About {left}. "));
            let mut text = left.unwrap_or_default() + "You can look at everything that is done.";
            if cfg!(target_arch = "wasm32") {
                text += " The work stops when you leave this page, and goes on when you come back.";
            }
            say(ui, &text);
        }
        State::Stopping => say(ui, "Beaker finishes the photos it has started."),
        State::Failed(problem) => failed(ui, problem),
        State::Stopped | State::Idle => {}
    }
    if let Some(program) = &status.program {
        let title = "Beaker";
        bar(ui, title, &program.numbers(), program.share());
        if let Some(problem) = &program.problem {
            failed(ui, problem);
            quiet(ui, "Beaker will try again automatically.", pencil());
        }
    }
    if status.is_working() || status.is_fetching() {
        models(ui, status, &cx.settings.options);
    } else if let Some(problem) = &status.unfetched {
        failed(ui, problem);
    }
    if status.all > 0 && status.done < status.all {
        let numbers = status.numbers();
        // In a browser, names come later.
        let title = if cfg!(target_arch = "wasm32") || !cx.settings.options.names {
            "Finding birds"
        } else {
            "Finding and naming birds"
        };
        // A bar moves, which would say that something happens there.
        if status.is_working() && !is_waiting {
            bar(ui, title, &numbers, status.done as f32 / status.all as f32);
        } else {
            fact(ui, title, &numbers);
        }
    }
    if status.is_working() && status.done == status.all && status.unnamed > 0 {
        let named = status.all - status.unnamed;
        let of = [named, status.all]
            .map(|count| grouped(count as u64))
            .join(" of ");
        bar(ui, "Naming birds", &of, named as f32 / status.all as f32);
    }
    if let (State::Idle, Some(text)) = (&status.state, status.wait.text()) {
        // The pictures of the birds come after the photos.
        bar(ui, text, "", status.wait.share().unwrap_or_default());
    }
    if let Some(problem) = &status.nameless {
        ui.add_space(10.0);
        failed(ui, "Species are not named");
        quiet(ui, problem, pencil());
        let can_retry = !status.is_working();
        if can_retry && small_button(ui, "Try again", "Try to name them again") {
            cx.act(Action::GoOn);
        }
    }
}

/// The models that are on their way, and what comes after them.
fn models(ui: &mut Ui, status: &Status, options: &Options) {
    let title = |role| match role {
        Role::Detect => "Model for finding birds",
        Role::Identify => "Model for names",
        Role::Quality => "Model for technical quality",
        Role::Cutout => "Model for cutouts",
        Role::Joints => "Model for bones",
        Role::Surfaces => "Model for water and ground",
    };
    for load in &status.loads {
        bar(ui, title(load.role), &load.numbers(), load.share());
    }
    if status.loads.iter().any(Load::is_stuck) {
        quiet(ui, "No data arrives. What has arrived is kept.", pencil());
    }
    for &role in &status.fetching {
        let is_loading = status.loads.iter().any(|load| load.role == role);
        if let Some(bytes) = work::missing(role, options).filter(|_| !is_loading) {
            fact(ui, title(role), &format!("{} MB", megabytes(bytes)));
        }
    }
}

fn saving(ui: &mut Ui, cx: &mut Cx) {
    let status = cx.status;
    if let Some((text, share)) = status.progress() {
        ui.add_space(8.0);
        bar(ui, &text, "", share);
        if small_button(ui, "Stop", "Stop saving") {
            cx.act(Action::StopSaving);
        }
    }
    let Some(saved) = status.saved.as_ref().filter(|_| status.has_saved()) else {
        return;
    };
    super::section(ui, "Saved files");
    ui.add_space(6.0);
    match saved {
        Ok(saved) => {
            if let Some(text) = status.outcome() {
                say(ui, &text);
            }
            for error in &saved.errors {
                failed(ui, error);
            }
        }
        Err(problem) => failed(ui, problem),
    }
    if small_button(ui, "Dismiss", "Dismiss") {
        cx.act(Action::Dismiss);
    }
}

fn problems(ui: &mut Ui, cx: &mut Cx) {
    for trouble in cx.status.trouble.iter().chain(&cx.status.lost) {
        ui.add_space(10.0);
        failed(ui, trouble);
    }
    let failed = cx.status.failed;
    if failed == 0 {
        return;
    }
    ui.add_space(12.0);
    let title = format!("{} could not be read", count(failed, "photo"));
    ui.label(RichText::new(title).color(red()).font(medium(BODY)));
    ui.add_space(4.0);
    // Nobody reads hundreds of them, and each takes time to draw.
    const MOST: usize = 100;
    for (photo, problem) in cx.collection.failed().take(MOST) {
        let name = cx.collection.photos[photo].file_name();
        if line(ui, &name, problem, End::Nothing) {
            cx.act(Action::Enter(Step::Photo(Item { photo, bird: None })));
        }
    }
    if failed > MOST {
        let text = format!("and {} more", grouped((failed - MOST) as u64));
        quiet(ui, &text, pencil());
    }
    let name = "Read the failed photos again";
    if !cx.status.is_working() && small_button(ui, "Try again", name) {
        cx.act(Action::TryAgain);
    }
    quiet(ui, "Beaker never changes your photos.", pencil());
}
