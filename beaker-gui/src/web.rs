//! What a browser does for beaker. `web/page.js` has the functions below: it knows the files, the web worker, the history
//! and the screen.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::Arc;

use egui::epaint::text::FallbackRequest;
use egui::{Event, MouseWheelUnit};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::app::{App, Folders};
use crate::coming::Coming;
use crate::nav::Via;
use crate::work::web as work;

#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    #[wasm_bindgen(catch, js_name = pickTree)]
    pub async fn pick_tree() -> Result<JsValue, JsValue>;
    /// Shows a file dialog and returns the paths of what was chosen.
    #[wasm_bindgen(catch)]
    pub async fn pick(folder: bool) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(js_name = canPickFolders)]
    pub fn can_pick_folders() -> bool;
    /// The addresses of the directories with the models and with what runs them (`just web-runtime`).
    pub fn models() -> String;
    pub fn runtime() -> String;

    /// Whether the browser says that downloads may cost money: on mobile data, or if somebody wants to save data.
    #[wasm_bindgen(js_name = isCostly)]
    pub fn is_costly() -> bool;
    /// Whether the browser says that the connection is good and costs nothing.
    #[wasm_bindgen(js_name = isFast)]
    pub fn is_fast() -> bool;

    /// What is stored of the owner's photos, as JSON for `work::web::Own`.
    pub async fn own() -> JsValue;
    #[wasm_bindgen(js_name = removeOwn)]
    pub fn remove_own(kept: Vec<String>);
    /// Deletes everything but the settings, and loads the page again. Returns `false` if another tab uses a file.
    #[wasm_bindgen(js_name = startAnew)]
    pub async fn start_anew() -> JsValue;
    /// Sends an order to the worker. See `work::web`.
    pub fn order(text: &str);
    /// Says that beaker cannot start here, because the browser cannot draw.
    pub fn fail();
    /// Adds lines to a file that is stored about the photos.
    pub fn append(name: &str, text: &str);
    /// How much of the workers' program has arrived, as JSON for `work::Program`. Nothing once it is there.
    pub fn program() -> Option<String>;
    /// The pixels of an example photo in this size. `part` has the four sides of a part of it, or is empty. Fails in browsers
    /// that don't return the real pixels of a canvas.
    #[wasm_bindgen(catch)]
    pub async fn tile(
        path: &str,
        part: Vec<u32>,
        width: u32,
        height: u32,
    ) -> Result<JsValue, JsValue>;

    /// The file with this cutout of an example. The first call loads it, and there is a new frame when it has arrived.
    pub fn cutout(name: &str) -> Option<Vec<u8>>;
    /// The file with this background of a collage, in the same way.
    pub fn background(name: &str) -> Option<Vec<u8>>;
    /// The file with this font for titles, in the same way.
    pub fn font(name: &str) -> Option<Vec<u8>>;
    /// Whether this file could not be loaded. The next frame after a few seconds tries it again.
    #[wasm_bindgen(js_name = isMissing)]
    pub fn is_missing(name: &str) -> bool;
    /// The list with this name, in the same way: `species` from `assets`, or the tables of the library.
    pub fn list(name: &str) -> Option<Vec<u8>>;
    /// Loads the complete fonts for `has_letters`.
    #[wasm_bindgen(js_name = askForLetters)]
    fn ask_for_letters();

    /// Keeps the screen on, or no longer.
    #[wasm_bindgen(js_name = stayAwake)]
    pub async fn stay_awake(is_wanted: bool);

    fn address() -> String;
    fn via() -> usize;
    fn push(address: &str, via: usize);
    fn replace(address: &str, via: usize);
    fn back();

    #[wasm_bindgen(js_name = covered)]
    fn covered_sides() -> Vec<f32>;
    #[wasm_bindgen(js_name = dropped)]
    fn dropped_paths() -> js_sys::Array;
    /// Whether somebody has asked their system for less motion.
    #[wasm_bindgen(js_name = isCalm)]
    pub fn is_calm() -> bool;
    /// Whether the address asks for the number of pictures a second: `?fps`.
    #[wasm_bindgen(js_name = showsRate)]
    pub fn shows_rate() -> bool;
    /// Whether this device is mainly used with fingers.
    #[wasm_bindgen(js_name = hasFinger)]
    pub fn has_finger() -> bool;
    /// Whether a finger pressed something last, and not a mouse.
    #[wasm_bindgen(js_name = isFinger)]
    pub fn is_finger() -> bool;
    /// Whether the last scroll came from a mouse wheel with notches, not from a trackpad.
    #[wasm_bindgen(js_name = hasNotches)]
    fn has_notches() -> bool;
    pub fn buzz(milliseconds: u32);
    /// Where a button is that opens a text field, for the on-screen keyboard.
    pub fn typing(left: f32, top: f32, right: f32, bottom: f32);
    /// Whether the phone has a share sheet that takes files like this one.
    #[wasm_bindgen(js_name = canShare)]
    pub fn can_share(name: &str, mime: &str) -> bool;
    /// Whether it takes all the files that the worker has made.
    #[wasm_bindgen(js_name = canShareFiles)]
    pub fn can_share_files() -> bool;
    /// Opens the share sheet with these files, which has to be right after a touch, or downloads them.
    #[wasm_bindgen(js_name = handOver)]
    pub fn hand_over(is_shared: bool);
    /// Opens the share sheet with one file, right after a touch.
    pub fn share(name: &str, mime: &str, bytes: &[u8]);
    pub fn download(name: &str, mime: &str, bytes: &[u8]);
    pub fn stored(key: &str) -> Option<String>;
    pub fn store(key: &str, text: &str);
}

/// The history of the browser.
#[derive(Debug, Default)]
pub struct History;

impl History {
    pub fn here(&self) -> (String, Via) {
        let via = if via() == 0 { Via::In } else { Via::Tab };
        (address(), via)
    }

    pub fn push(&mut self, address: &str, via: Via) {
        push(address, via as usize);
    }

    pub fn replace(&mut self, address: &str, via: Via) {
        replace(address, via as usize);
    }

    pub fn back(&mut self) {
        back();
    }
}

/// The parts of the screen that a phone covers.
pub fn covered() -> egui::SafeAreaInsets {
    let sides = covered_sides();
    let side = |k: usize| sides.get(k).copied().unwrap_or(0.0);
    egui::SafeAreaInsets(egui::epaint::MarginF32 {
        top: side(0),
        right: side(1),
        bottom: side(2),
        left: side(3),
    })
}

/// Lets the page follow a trackpad at once. egui takes every step of 8 points or more for a notch of a mouse wheel and
/// spreads it over a tenth of a second, so that the page would lag behind the fingers. Smaller steps are not spread.
pub fn follow_trackpad(events: &mut Vec<Event>) {
    let is_large = |event: &Event| {
        let unit = MouseWheelUnit::Point;
        matches!(event, Event::MouseWheel { unit: own, delta, .. } if *own == unit && delta.length() >= SMALL)
    };
    if !events.iter().any(is_large) || has_notches() {
        return;
    }
    *events = std::mem::take(events)
        .into_iter()
        .flat_map(|event| {
            let steps = match &event {
                Event::MouseWheel { delta, .. } if is_large(&event) => {
                    (delta.length() / SMALL).ceil() as usize
                }
                _ => 1,
            };
            let mut step = event;
            if let (Event::MouseWheel { delta, .. }, 2..) = (&mut step, steps) {
                *delta /= steps as f32;
            }
            std::iter::repeat_n(step, steps)
        })
        .collect();
}

/// The photos that were dropped on the page since the last call.
pub fn dropped() -> Vec<PathBuf> {
    let paths = dropped_paths().into_iter();
    let paths = paths.filter_map(|path| path.as_string());
    paths.map(PathBuf::from).collect()
}

const SMALL: f32 = 7.9;

thread_local! {
    static CTX: RefCell<Option<egui::Context>> = const { RefCell::new(None) };
    static RUNNER: RefCell<Option<eframe::WebRunner>> = const { RefCell::new(None) };
}

/// What is still to come by itself, in words: see [`crate::coming`]. The page knows what it loads.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn to_come() -> Vec<String> {
    let app = RUNNER.with_borrow(|runner| match runner {
        Some(runner) => runner.app_mut::<App>().map(|app| app.to_come()),
        None => Some(vec![Coming::Frame]), // The first one
    });
    // Nothing comes from a program that cannot draw.
    let app = app.unwrap_or_default().into_iter();
    let all = app.chain(work::is_asking().then_some(Coming::Photos));
    all.map(|what| what.to_string()).collect()
}

/// What is on the screen, as JSON: see [`App::on_screen`].
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn say() -> Option<String> {
    RUNNER.with_borrow(|runner| {
        let app = runner.as_ref()?.app_mut::<App>()?;
        Some(app.on_screen().to_string())
    })
}

/// The controls of the last frame, as egui describes them for screen readers.
#[derive(Default)]
struct Controls(Vec<egui::accesskit::Node>);

impl egui::Plugin for Controls {
    fn debug_name(&self) -> &'static str {
        "controls"
    }

    fn output_hook(&mut self, _: &egui::Context, output: &mut egui::FullOutput) {
        let tree = output.platform_output.accesskit_update.take();
        self.0 = tree.map_or(Vec::new(), |tree| {
            tree.nodes.into_iter().map(|(_, node)| node).collect()
        });
    }
}

/// The controls and the texts on the screen, as JSON: what each one is, its name, its four sides, and whether it can be used. So tests can
/// touch them by their names. They are only collected after the first call, which returns nothing.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn controls() -> Option<String> {
    let ctx = CTX.with_borrow(Clone::clone)?;
    let Some(controls) = ctx.plugin_opt::<Controls>() else {
        ctx.add_plugin(Controls::default());
        ctx.enable_accesskit();
        ctx.request_repaint();
        return None;
    };
    let controls = controls.lock();
    let all = controls.0.iter().filter_map(|node| {
        let (name, sides) = (node.label().or(node.value())?, node.bounds()?);
        let sides = [sides.x0, sides.y0, sides.x1, sides.y1];
        let role = format!("{:?}", node.role());
        Some((role, name, sides, !node.is_disabled()))
    });
    serde_json::to_string(&Vec::from_iter(all)).ok()
}

/// Draws again, because something happened that egui does not know of.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn wake() {
    CTX.with_borrow(|ctx| {
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
    });
}

/// The complete files of the fonts, which `ask_for_letters` has loaded.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn has_letters(sans: Vec<u8>, serif: Vec<u8>, italic: Vec<u8>) {
    CTX.with_borrow(|ctx| {
        if let Some(ctx) = ctx {
            crate::style::add_letters(ctx, [sans, serif, italic]);
            ctx.request_repaint();
        }
    });
}

pub fn start() {
    console_error_panic_hook::set_once();
    // Alone, a program does not have the code of the other one.
    let is_page = cfg!(feature = "page");
    if cfg!(feature = "workers") || !is_page && web_sys::window().is_none() {
        return work::worker::start();
    }
    let document = web_sys::window().and_then(|window| window.document());
    let canvas = document.and_then(|document| document.get_element_by_id("beaker"));
    let canvas = canvas.expect("the page has a canvas").unchecked_into();
    spawn_local(async {
        work::look().await;
        let app = |cc: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
            CTX.set(Some(cc.egui_ctx.clone()));
            // egui asks for the first letter that the fonts lack. Until they have it, the browser draws it in its own font.
            let ask = |_: &FallbackRequest| {
                ask_for_letters();
                None
            };
            cc.egui_ctx.add_font_provider(Arc::new(ask));
            Ok(Box::new(App::new(
                &cc.egui_ctx,
                work::own().paths,
                Folders::default(),
            )))
        };
        let runner = eframe::WebRunner::new();
        // Dithering costs time for every pixel, and there are only short gradients.
        let options = eframe::WebOptions {
            dithering: false,
            ..Default::default()
        };
        let started = runner.start(canvas, options, Box::new(app));
        if let Err(error) = started.await {
            web_sys::console::error_1(&error);
            fail();
        }
        RUNNER.set(Some(runner));
    });
}
