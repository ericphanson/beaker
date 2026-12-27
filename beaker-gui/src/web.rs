//! Starts the window in a browser. Reading files and running the model are left to `web/index.html`.

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};

use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

use crate::app::App;
use crate::photos::Pick;
use crate::recent::Recent;

/// Implemented in `web/index.html`.
#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    /// Shows a file dialog and returns the paths of what was chosen.
    #[wasm_bindgen(catch)]
    async fn pick(folder: bool) -> Result<JsValue, JsValue>;
    /// The contents of a chosen file.
    #[wasm_bindgen(catch)]
    pub async fn read(path: &str) -> Result<JsValue, JsValue>;
    /// The detector's ONNX file.
    #[wasm_bindgen(catch)]
    pub async fn detector() -> Result<JsValue, JsValue>;
    /// The detector's outputs, as `Float32Array`s, for a square input with sides of `side` pixels.
    #[wasm_bindgen(catch)]
    pub async fn detect(input: js_sys::Float32Array, side: usize) -> Result<JsValue, JsValue>;
}

pub fn start() {
    console_error_panic_hook::set_once();
    let document = web_sys::window().and_then(|window| window.document());
    let canvas = document.and_then(|document| document.get_element_by_id("beaker"));
    let canvas = canvas.expect("the page has a canvas").unchecked_into();
    spawn_local(async {
        let app = |cc: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
            let recent = Recent::load(PathBuf::new());
            Ok(Box::new(App::new(&cc.egui_ctx, Vec::new(), recent)))
        };
        let runner = eframe::WebRunner::new();
        let started = runner.start(canvas, Default::default(), Box::new(app));
        started.await.expect("the browser can draw");
    });
}

/// The page's file dialog. Browsers have no dialog for choosing where to save, so `FolderIn` opens the same one.
pub fn ask(ctx: &egui::Context, what: Pick) -> Receiver<Vec<PathBuf>> {
    let (answer, dialog) = channel();
    let ctx = ctx.clone();
    spawn_local(async move {
        let paths = pick(!matches!(what, Pick::Files)).await;
        let paths = js_sys::Array::from(&paths.unwrap_or_default());
        let paths = paths.iter().filter_map(|path| path.as_string());
        let _ = answer.send(paths.map(PathBuf::from).collect());
        ctx.request_repaint();
    });
    dialog
}
