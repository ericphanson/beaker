//! beaker's GUI: name the birds in a set of photos, pick the best shots, cut the birds out and make collages. See
//! docs/window.md for how it is built.

// Otherwise Windows opens a console beside it.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
// The website is built as two programs, and each of them leaves some code unused. Without these features, clippy finds
// what neither of them uses.
#![cfg_attr(
    any(feature = "page", feature = "workers"),
    allow(dead_code, unused_imports)
)]

mod app;
mod bones;
mod collage;
mod collection;
// Only the site has them, but tests and the list of sources use them everywhere.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod examples;
mod flight;
mod flock;
mod frame;
mod full;
// Browsers keep the same lines, but `work/web` stores them, so the part for files is not used there.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
mod kept;
mod names;
mod nav;
mod outline;
mod parts;
mod picture;
mod recent;
mod save;
mod settings;
mod sheets;
mod status;
mod stir;
mod style;
mod tiles;
mod view;
mod why;
mod widgets;
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
mod work;

#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(any(test, target_arch = "wasm32"))]
mod zip;

/// Buzzes for this many milliseconds, if this device can.
fn buzz(milliseconds: u32) {
    #[cfg(target_arch = "wasm32")]
    web::buzz(milliseconds);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = milliseconds;
}

/// Whether somebody has asked their system for less motion.
fn is_calm() -> bool {
    #[cfg(target_arch = "wasm32")]
    return web::is_calm();
    #[cfg(all(test, not(target_arch = "wasm32")))]
    return WANTS_CALM.get();
    #[cfg(not(any(test, target_arch = "wasm32")))]
    false
}

#[cfg(test)]
thread_local! {
    /// What the system says in a test.
    static WANTS_CALM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether to show how many pictures a second the screen gets.
fn shows_rate() -> bool {
    #[cfg(target_arch = "wasm32")]
    return web::shows_rate();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Whether it was a finger that last pressed something. A browser says so one frame before egui hears of a touch.
fn is_finger() -> bool {
    #[cfg(target_arch = "wasm32")]
    return web::is_finger();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Whether it was a finger that last pressed something. A browser says so one frame before egui hears of a touch.
fn is_finger() -> bool {
    #[cfg(target_arch = "wasm32")]
    return web::is_finger();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Whether this device is mainly used with fingers.
fn has_finger() -> bool {
    #[cfg(target_arch = "wasm32")]
    return web::has_finger();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    native::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::PathBuf;

    use beaker::models::{locate, Choice, Role};
    use clap::Parser;

    use crate::app::{App, Folders};

    /// Name the birds in your photos, pick the best shots, cut the birds out and make collages
    #[derive(Parser)]
    #[command(version)]
    struct Args {
        /// Photos and folders to open, or files with the output of `beaker --json`
        photos: Vec<PathBuf>,
        /// Only download the models, to this folder. Beaker doesn't need the internet if they are in a folder `models`
        /// beside it
        #[arg(long, value_name = "FOLDER")]
        download_models: Option<PathBuf>,
    }

    fn download(folder: PathBuf) {
        let choice = Choice {
            cache: Some(folder),
            ..Choice::default()
        };
        let roles = [Role::Detect, Role::Identify, Role::Cutout, Role::Quality];
        for role in roles.into_iter().chain([Role::Joints, Role::Surfaces]) {
            if let Err(error) = locate(role, &choice, &Default::default()) {
                eprintln!("{error:#}");
                std::process::exit(1);
            }
        }
    }

    /// A Mac takes the icon from the app, and `cargo run` has none there.
    fn icon() -> egui::IconData {
        if cfg!(target_os = "macos") {
            return egui::IconData::default();
        }
        let png = include_bytes!("../assets/icon.png");
        eframe::icon_data::from_png_bytes(png).expect("the icon is a PNG file")
    }

    pub fn main() -> eframe::Result {
        let args = Args::parse();
        if let Some(folder) = args.download_models {
            download(folder);
            return Ok(());
        }
        let folder = |folder: Option<PathBuf>| Some(folder?.join("beaker-gui"));
        let folders = Folders {
            config: folder(dirs::config_dir()),
            cache: folder(dirs::cache_dir()),
            data: folder(dirs::data_dir()),
        };
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([1280.0, 800.0])
                .with_min_inner_size([360.0, 480.0])
                .with_icon(icon()),
            ..Default::default()
        };
        // The menu that a Mac gets otherwise would quit while beaker is saving.
        #[cfg(target_os = "macos")]
        let options = eframe::NativeOptions {
            event_loop_builder: Some(Box::new(|builder| {
                use winit::platform::macos::EventLoopBuilderExtMacOS;
                builder.with_default_menu(false);
            })),
            ..options
        };
        let app = |cc: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
            // X11 ignores this among the options.
            cc.egui_ctx
                .send_viewport_cmd(egui::ViewportCommand::Maximized(true));
            Ok(Box::new(App::new(&cc.egui_ctx, args.photos, folders)))
        };
        eframe::run_native("Beaker", options, Box::new(app))
    }
}
