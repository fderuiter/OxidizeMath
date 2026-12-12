use super::cohesion::{CohesionFileVisitor, audit_file_cohesion, audit_member_impl_shards};
use super::run_policy_audit_with_whitelist;
use crate::utils::test_utils::TempTestDir;
use crate::whitelist::{CohesionConfig, VerificationWhitelist};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use syn::visit::Visit;

fn seed_member_crate(dir: &TempTestDir, pkg_name: &str) {
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[lints]\nworkspace = true\n"
        ),
    )
    .unwrap();
}

#[test]
fn test_inherent_impl_shard_limit_blocks_fifth_file_and_allows_ratchet() {
    let dir = TempTestDir::new("cohesion_impl_shards");
    seed_member_crate(&dir, "sample_cohesion");
    fs::write(
        dir.join("src/lib.rs"),
        "mod a;\nmod b;\nmod c;\nmod d;\n/// Widget.\npub struct Widget;\nimpl Widget { pub fn f0(&self) {} }\n",
    )
    .unwrap();
    for (name, f) in [("a", "f1"), ("b", "f2"), ("c", "f3")] {
        fs::write(
            dir.join(format!("src/{name}.rs")),
            format!("use crate::Widget;\nimpl Widget {{ pub fn {f}(&self) {{}} }}\n"),
        )
        .unwrap();
    }
    // 4th file has only a trait impl + #[cfg(test)] impl -> should NOT count as 5th inherent impl file.
    fs::write(
        dir.join("src/d.rs"),
        "use crate::Widget;\nimpl Default for Widget { fn default() -> Self { Self } }\n#[cfg(test)]\nimpl Widget { fn test_only(&self) {} }\n",
    )
    .unwrap();

    let wl_path = dir.join("verification_whitelist.toml");
    fs::write(&wl_path, "").unwrap();
    assert!(
        run_policy_audit_with_whitelist(&["."], &wl_path),
        "4 inherent impl files (+ trait/cfg(test) impl) should pass"
    );

    // Adding a 5th inherent impl file fails without a ratchet entry.
    fs::write(
        dir.join("src/d.rs"),
        "use crate::Widget;\nimpl Widget { pub fn f4(&self) {} }\n",
    )
    .unwrap();
    assert!(
        !run_policy_audit_with_whitelist(&["."], &wl_path),
        "5th inherent impl file must fail policy audit"
    );

    // Ratcheting at 5 passes; ratcheting at 6 fails (downward-only ratchet).
    fs::write(
        &wl_path,
        "[cohesion.impl_shard_caps]\n\"sample_cohesion:Widget\" = 5\n",
    )
    .unwrap();
    assert!(
        run_policy_audit_with_whitelist(&["."], &wl_path),
        "exact ratcheted cap = 5 should pass"
    );

    fs::write(
        &wl_path,
        "[cohesion.impl_shard_caps]\n\"sample_cohesion:Widget\" = 6\n",
    )
    .unwrap();
    assert!(
        !run_policy_audit_with_whitelist(&["."], &wl_path),
        "unratcheted cap = 6 for 5 actual files must fail"
    );
}

#[test]
fn test_guarded_path_attributes_are_allowed() {
    let guarded_src = r#"
#[cfg(target_arch = "wasm32")]
#[path = "wasm_impl.rs"]
mod backend;

#[cfg(not(target_arch = "wasm32"))]
#[path = "native_impl.rs"]
mod backend;

#[cfg(target_os = "linux")]
#[path = "linux_impl.rs"]
mod os_backend;

#[cfg(test)]
#[path = "extra_tests.rs"]
mod extra_tests;
"#;
    let ast = syn::parse_file(guarded_src).unwrap();
    let mut visitor = CohesionFileVisitor::new("crates/demo/src/lib.rs");
    visitor.visit_file(&ast);
    assert!(
        visitor.unguarded_path_lines.is_empty(),
        "guarded #[path] attrs must be allowed: {:?}",
        visitor.unguarded_path_lines
    );
}

#[test]
fn test_unguarded_path_attribute_rejected_and_ratcheted_downward() {
    let unguarded_src = r#"
#[path = "sidecar.rs"]
mod sidecar;

#[cfg(feature = "foo")]
#[path = "feat_sidecar.rs"]
mod feat_sidecar;
"#;
    let ast = syn::parse_file(unguarded_src).unwrap();
    let mut wl = VerificationWhitelist::default();
    let mut type_files = BTreeMap::new();
    let mut matched = HashSet::new();
    assert!(
        !audit_file_cohesion(
            &ast,
            "crates/demo/src/lib.rs",
            &wl,
            &mut type_files,
            &mut matched
        ),
        "unguarded #[path] must fail when unwhitelisted"
    );

    let mut cfg = CohesionConfig::default();
    cfg.unguarded_path_caps
        .insert("crates/demo/src/lib.rs".to_string(), 2);
    wl.cohesion = Some(cfg);
    assert!(audit_file_cohesion(
        &ast,
        "crates/demo/src/lib.rs",
        &wl,
        &mut type_files,
        &mut matched
    ));

    wl.cohesion
        .as_mut()
        .unwrap()
        .unguarded_path_caps
        .insert("crates/demo/src/lib.rs".to_string(), 3);
    assert!(!audit_file_cohesion(
        &ast,
        "crates/demo/src/lib.rs",
        &wl,
        &mut type_files,
        &mut matched
    ));
}

#[test]
fn test_audit_member_impl_shards_reports_stale_cap() {
    let mut cfg = CohesionConfig::default();
    cfg.impl_shard_caps
        .insert("demo_pkg:GhostStruct".to_string(), 5);
    let wl = VerificationWhitelist {
        cohesion: Some(cfg),
        ..Default::default()
    };
    let type_files: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    assert!(
        !audit_member_impl_shards(
            Some("demo_pkg"),
            std::path::Path::new("apps/demo_pkg"),
            &type_files,
            &wl,
            true
        ),
        "stale impl shard cap must fail full audit"
    );
}
