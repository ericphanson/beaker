//! Progress bars, all drawn by one `MultiProgress` so that log lines do not tear them.

use std::sync::LazyLock;

use indicatif::{MultiProgress, ProgressBar, ProgressStyle};

static BARS: LazyLock<MultiProgress> = LazyLock::new(MultiProgress::new);

/// The bars of the whole program. A clone is another handle to the same ones.
pub fn global_mp() -> MultiProgress {
    BARS.clone()
}

/// A bar on standard error that counts photos.
pub fn photos(total: usize) -> ProgressBar {
    let style = ProgressStyle::with_template("{bar:30} {pos}/{len} photos, {eta} left")
        .expect("the template is valid");
    BARS.add(ProgressBar::new(total as u64).with_style(style))
}
