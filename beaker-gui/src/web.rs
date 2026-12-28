//! What a browser does for beaker. `web/page.js` has the functions below: it reads files, makes tiles, runs the model,
//! and knows the history and the screen.

use std::cell::RefCell;
use std::path::PathBuf;

use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::app::{App, Folders};
use crate::nav::Via;

#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    /// Shows a file dialog and returns the paths of what was chosen.
    #[wasm_bindgen(catch)]
    pub async fn pick(folder: bool) -> Result<JsValue, JsValue>;
    #[wasm_bindgen(js_name = canPickFolders)]
    pub fn can_pick_folders() -> bool;
    /// The contents of a chosen file or of an example photo.
    #[wasm_bindgen(catch)]
    pub async fn read(path: &str) -> Result<JsValue, JsValue>;
    /// The pixels of a part of a photo in another size, as RGBA. A width of 0 stands for all of the photo.
    #[wasm_bindgen(catch)]
    #[allow(clippy::too_many_arguments)]
    pub async fn tile(
        path: &str,
        x: u32,
        y: u32,
        part_width: u32,
        part_height: u32,
        width: u32,
        height: u32,
    ) -> Result<JsValue, JsValue>;

    /// Whether the detector was downloaded before.
    #[wasm_bindgen(js_name = hasDetector)]
    pub fn has_detector() -> bool;
    /// The detector's ONNX file. `tell` hears how many bytes there are, and of how many.
    #[wasm_bindgen(catch)]
    pub async fn detector(tell: &js_sys::Function) -> Result<JsValue, JsValue>;
    /// The detector's outputs, as `Float32Array`s, for a square input with sides of `side` pixels.
    #[wasm_bindgen(catch)]
    pub async fn detect(input: js_sys::Float32Array, side: usize) -> Result<JsValue, JsValue>;
    /// Keeps the screen on, or no longer.
    #[wasm_bindgen(js_name = stayAwake)]
    pub async fn stay_awake(is_wanted: bool);

    fn address() -> String;
    fn via() -> usize;
    fn push(address: &str, via: usize, is_own: bool);
    fn replace(address: &str, via: usize, is_own: bool);
    fn back();

    #[wasm_bindgen(js_name = covered)]
    fn covered_sides() -> Vec<f32>;
    #[wasm_bindgen(js_name = dropped)]
    fn dropped_paths() -> js_sys::Array;
    /// Whether somebody has asked their system for less motion.
    #[wasm_bindgen(js_name = isCalm)]
    pub fn is_calm() -> bool;
    /// Whether this device is mainly used with fingers.
    #[wasm_bindgen(js_name = hasFinger)]
    pub fn has_finger() -> bool;
    pub fn buzz(milliseconds: u32);
    /// Where a button is that opens a text field, for the on-screen keyboard.
    pub fn typing(left: f32, top: f32, right: f32, bottom: f32);
    pub fn stored(key: &str) -> Option<String>;
    pub fn store(key: &str, text: &str);
}

/// The history of the browser.
#[derive(Debug, Default)]
pub struct History {
    /// Whether the addresses are in the owner's photos. They lead nowhere after a reload.
    pub is_own: bool,
}

impl History {
    pub fn here(&self) -> (String, Via) {
        let via = if via() == 0 { Via::In } else { Via::Tab };
        (address(), via)
    }

    pub fn push(&mut self, address: &str, via: Via) {
        push(address, via as usize, self.is_own);
    }

    pub fn replace(&mut self, address: &str, via: Via) {
        replace(address, via as usize, self.is_own);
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

/// The photos that were dropped on the page since the last call.
pub fn dropped() -> Vec<PathBuf> {
    let paths = dropped_paths().into_iter();
    let paths = paths.filter_map(|path| path.as_string());
    paths.map(PathBuf::from).collect()
}

thread_local! {
    static CTX: RefCell<Option<egui::Context>> = const { RefCell::new(None) };
}

/// Draws again, because something happened that egui does not know of.
#[wasm_bindgen]
pub fn wake() {
    CTX.with_borrow(|ctx| {
        if let Some(ctx) = ctx {
            ctx.request_repaint();
        }
    });
}

pub fn start() {
    console_error_panic_hook::set_once();
    let document = web_sys::window().and_then(|window| window.document());
    let canvas = document.and_then(|document| document.get_element_by_id("beaker"));
    let canvas = canvas.expect("the page has a canvas").unchecked_into();
    spawn_local(async {
        let app = |cc: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
            CTX.set(Some(cc.egui_ctx.clone()));
            Ok(Box::new(App::new(
                &cc.egui_ctx,
                Vec::new(),
                Folders::default(),
            )))
        };
        let runner = eframe::WebRunner::new();
        let started = runner.start(canvas, Default::default(), Box::new(app));
        started.await.expect("the browser can draw");
    });
}
