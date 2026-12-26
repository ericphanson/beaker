use std::process::Command;

/// The CoreML part of ONNX Runtime calls clang's own library, which rustc does not link.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        if let Some(folder) = clang_libraries() {
            println!("cargo::rustc-link-search=native={folder}/lib/darwin");
            println!("cargo::rustc-link-lib=clang_rt.osx");
        }
    }
}

fn clang_libraries() -> Option<String> {
    let output = Command::new("clang").arg("--print-search-dirs").output();
    let text = String::from_utf8(output.ok()?.stdout).ok()?;
    let folders = text.lines().find_map(|l| l.strip_prefix("libraries: ="))?;
    Some(folders.split(':').next()?.to_string())
}
