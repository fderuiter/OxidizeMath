//! Integration tests verifying `check-maturity` AST parity on `#[derive(Theory)]` structs.

#![cfg(all(not(target_arch = "wasm32"), feature = "ast-analysis"))]

use oxidize_core::traceability::{
    AstCache, MaturityRegistry, evaluate_maturity_with_registry_and_cache,
};
use std::fs;
use std::path::PathBuf;

fn temp_maturity_workspace(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "oxidizemath_maturity_parity_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    let crate_dir = dir.join("crates/03_domains/pure_math/src");
    fs::create_dir_all(&crate_dir).expect("create temp crate src dir");
    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/03_domains/pure_math\"]\n",
    )
    .expect("write workspace Cargo.toml");
    fs::write(
        dir.join("crates/03_domains/pure_math/Cargo.toml"),
        "[package]\nname = \"pure_math\"\nversion = \"0.4.0\"\nedition = \"2024\"\n",
    )
    .expect("write crate Cargo.toml");
    dir
}

#[test]
fn check_maturity_rejects_omitted_and_downward_mismatched_derive_theory_tiers() {
    let ws = temp_maturity_workspace("omitted_and_downward");
    let toml_text = r#"
[semver_lock]
certified_baseline_version = "0.4.0"

[links]
pure_math = "pure_math.tex"

[crates]
pure_math = "Certified"

[modules]
pure_math = "Certified"
"#;
    let registry = MaturityRegistry::parse_toml_str(toml_text);
    let rust_src = r#"
use verified_engine::Theory;

#[derive(Theory)]
#[theory(description = "Missing maturity", citation = "Ref (2026)")]
pub struct MissingTierModel {
    #[theory(min = 0.0, max = 1.0, step = 0.1)]
    pub x: f64,
}

#[derive(Theory)]
#[theory(description = "Downward mismatch", citation = "Ref (2026)", maturity = "Experimental")]
pub struct WrongLowerTierModel {
    #[theory(min = 0.0, max = 1.0, step = 0.1)]
    pub x: f64,
}
"#;
    fs::write(ws.join("crates/03_domains/pure_math/src/lib.rs"), rust_src)
        .expect("write model source");

    let mut cache = AstCache::new();
    let report = evaluate_maturity_with_registry_and_cache(&ws, registry, &mut cache);
    let _ = fs::remove_dir_all(&ws);

    assert!(
        report
            .violations
            .iter()
            .any(|v| v.contains("`MissingTierModel` omits required `maturity = \"Certified\"`")),
        "expected omitted maturity violation, got: {:?}",
        report.violations
    );
    assert!(
        report.violations.iter().any(|v| v.contains(
            "`WrongLowerTierModel` declares `Experimental` maturity inside `Certified` module"
        )),
        "expected downward maturity mismatch violation, got: {:?}",
        report.violations
    );
}
