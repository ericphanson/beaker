# Beaker GUI

A window that shows what `beaker detect` finds in a photo. It uses the `beaker` crate as a library.

```bash
cargo run --release --manifest-path beaker-gui/Cargo.toml -- --image example.jpg
just gui-ci    # format, clippy, build, tests
```

| File | What it does |
|---|---|
| `src/main.rs` | arguments, window, macOS menu bar |
| `src/app.rs` | the open view, opening files |
| `src/recent_files.rs` | the files opened last |
| `src/views/welcome.rs` | the first screen: drop or choose a photo |
| `src/views/detection.rs` | the photo with its boxes, and the list of parts found |
| `src/style.rs` | colours and spacing |

Views check their own invariants with `assert!`, and `tests/gui_tests.rs` runs them without a
window. Linux needs Vulkan (`mesa-vulkan-drivers libvulkan1`). On a Mac, `USE_EGUI_MENU=1` shows
egui's menu instead of the system's.
