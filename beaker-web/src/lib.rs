//! JavaScript bindings for beaker. The page reads the files and runs the models; everything else happens here.

#[cfg(target_arch = "wasm32")]
mod page;
pub mod parts;

/// In JavaScript, call `await initThreadPool(4)` before the first photo.
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
pub use wasm_bindgen_rayon::init_thread_pool;
