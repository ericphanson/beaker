//! The native side of `evaluation/web/parts.mjs`: `cargo run --release --example parts photos/*.jpg`

use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let start = Instant::now();
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path)?;
        let name = Path::new(&path).file_name().unwrap_or_default();
        let clock = || start.elapsed().as_secs_f64() * 1000.0;
        let line = beaker_web::parts::parts(&bytes, &name.to_string_lossy(), clock);
        println!("{}", line.unwrap_or_else(|error| format!("{error:#}")));
    }
    Ok(())
}
