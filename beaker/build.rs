use std::env;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(intel_mac)");
    let target = |name: &str| env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "macos" {
        return;
    }
    if target("CARGO_CFG_TARGET_ARCH") == "x86_64" {
        println!("cargo::rustc-cfg=intel_mac");
    } else if let Some(folder) = clang_libraries() {
        // The CoreML part of ONNX Runtime calls clang's own library, which rustc does not link.
        println!("cargo::rustc-link-search=native={folder}/lib/darwin");
        println!("cargo::rustc-link-lib=clang_rt.osx");
    }
}

fn clang_libraries() -> Option<String> {
    let output = Command::new("clang").arg("--print-search-dirs").output();
    let text = String::from_utf8(output.ok()?.stdout).ok()?;
    let folders = text.lines().find_map(|l| l.strip_prefix("libraries: ="))?;
    Some(folders.split(':').next()?.to_string())
}
