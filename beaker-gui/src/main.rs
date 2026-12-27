//! A window that goes through photos of birds, series by series, to pick the ones to keep.

mod app;
mod choice;
mod photos;
mod picture;
mod recent;
mod style;
mod work;

#[cfg(target_arch = "wasm32")]
mod web;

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

    use clap::Parser;

    use crate::{app, recent};

    /// Goes through photos of birds, series by series, to pick the ones to keep
    #[derive(Parser)]
    #[command(version)]
    struct Args {
        /// Photos and folders to open, or files with the lines that `beaker --json` prints
        photos: Vec<PathBuf>,
    }

    pub fn main() -> eframe::Result {
        let args = Args::parse();
        let recent = dirs::config_dir()
            .unwrap_or_default()
            .join("beaker-gui/recent.json");
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_inner_size([1280.0, 800.0])
                .with_min_inner_size([700.0, 400.0]),
            ..Default::default()
        };
        // The menu that a Mac gets otherwise would quit without a word about decisions not yet saved.
        #[cfg(target_os = "macos")]
        let options = eframe::NativeOptions {
            event_loop_builder: Some(Box::new(|builder| {
                use winit::platform::macos::EventLoopBuilderExtMacOS;
                builder.with_default_menu(false);
            })),
            ..options
        };
        eframe::run_native(
            "Beaker",
            options,
            Box::new(|cc| {
                let recent = recent::Recent::load(recent);
                Ok(Box::new(app::App::new(&cc.egui_ctx, args.photos, recent)))
            }),
        )
    }
}
