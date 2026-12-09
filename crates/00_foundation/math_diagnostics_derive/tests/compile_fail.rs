//! Compile-fail tests verifying `#[diagnostic(umbrella)]` rejects invalid umbrella definitions.
#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_artifact(deps_dir: &Path, prefix: &str, ext: &str) -> PathBuf {
    let mut matches: Vec<PathBuf> = fs::read_dir(deps_dir)
        .expect("read deps dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                return false;
            };
            name.starts_with(prefix) && name.ends_with(ext)
        })
        .collect();
    matches.sort_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok());
    matches
        .pop()
        .unwrap_or_else(|| panic!("missing {prefix}*{ext} in {}", deps_dir.display()))
}

fn compile_expect_err(name: &str, source: &str) -> String {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let dylib_ext = if cfg!(target_os = "macos") {
        ".dylib"
    } else if cfg!(target_os = "windows") {
        ".dll"
    } else {
        ".so"
    };
    let derive_prefix = if cfg!(target_os = "windows") {
        "math_diagnostics_derive-"
    } else {
        "libmath_diagnostics_derive-"
    };
    let derive_lib = find_artifact(deps_dir, derive_prefix, dylib_ext);

    let work_dir = std::env::temp_dir().join(format!("math_diag_derive_cf_{name}"));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create temp dir");
    let src_path = work_dir.join("lib.rs");
    fs::write(&src_path, source).expect("write snippet");

    let output = Command::new("rustc")
        .arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg("--emit=metadata")
        .arg("-o")
        .arg(work_dir.join("out.rmeta"))
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()))
        .arg(format!(
            "--extern=math_diagnostics_derive={}",
            derive_lib.display()
        ))
        .arg(&src_path)
        .output()
        .expect("invoke rustc");

    let _ = fs::remove_dir_all(&work_dir);
    assert!(
        !output.status.success(),
        "expected compile failure for {name}, but rustc succeeded"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn umbrella_rejects_missing_non_exhaustive() {
    let code = r#"
use core::fmt;
use math_diagnostics_derive::Diagnostic;

#[derive(Debug, Diagnostic)]
pub struct LeafErr;
impl fmt::Display for LeafErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("leaf") }
}
impl core::error::Error for LeafErr {}

#[derive(Debug, Diagnostic)]
#[diagnostic(umbrella)]
pub enum BadUmbrella {
    Leaf(LeafErr),
}
impl fmt::Display for BadUmbrella {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("bad") }
}
impl core::error::Error for BadUmbrella {}
"#;
    let stderr = compile_expect_err("missing_non_exhaustive", code);
    assert!(
        stderr.contains("requires `#[non_exhaustive]`"),
        "unexpected stderr:\n{stderr}"
    );
}

#[test]
fn umbrella_rejects_error_transparent() {
    let code = r#"
use core::fmt;
use math_diagnostics_derive::Diagnostic;

#[derive(Debug, Diagnostic)]
pub struct LeafErr;
impl fmt::Display for LeafErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("leaf") }
}
impl core::error::Error for LeafErr {}

#[non_exhaustive]
#[derive(Debug, Diagnostic)]
#[diagnostic(umbrella)]
pub enum BadTransparentUmbrella {
    #[error(transparent)]
    Leaf(LeafErr),
}
impl fmt::Display for BadTransparentUmbrella {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("bad") }
}
impl core::error::Error for BadTransparentUmbrella {}
"#;
    let stderr = compile_expect_err("error_transparent", code);
    assert!(
        stderr.contains("forbids `#[error(transparent)]`"),
        "unexpected stderr:\n{stderr}"
    );
}
