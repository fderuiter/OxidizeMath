use std::collections::HashSet;
use std::fs;
use std::path::Path;

fn read_build_script_output(out_dir: &Path) -> String {
    let parent_dir = out_dir
        .parent()
        .expect("OUT_DIR must have a parent build directory");
    let build_output_path = [
        parent_dir.join("output"),
        parent_dir.join("run").join("stdout"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .expect("Cargo build script output file must exist");
    fs::read_to_string(&build_output_path).expect("Cargo build script output file must be readable")
}

fn find_gui_framework_out_dir() -> std::path::PathBuf {
    let own = Path::new(env!("OUT_DIR"));
    if own.join("traceability_manifest.json").exists() {
        return own.to_path_buf();
    }
    let root = own.parent().and_then(Path::parent).expect("build root");
    fs::read_dir(root)
        .expect("read build root")
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("gui_framework-")
        })
        .map(|e| e.path().join("out"))
        .filter(|p| p.join("traceability_manifest.json").is_file())
        .max_by_key(|p| {
            fs::metadata(p.join("traceability_manifest.json"))
                .and_then(|m| m.modified())
                .ok()
        })
        .expect("gui_framework OUT_DIR with traceability_manifest.json")
}

#[test]
fn test_build_script_emits_scoped_rerun_directives() {
    assert!(!Path::new(env!("OUT_DIR"))
        .join("generated_tabs.rs")
        .exists());
    let out_dir = find_gui_framework_out_dir();
    let manifest = fs::read_to_string(out_dir.join("traceability_manifest.json"))
        .expect("traceability_manifest.json from gui_framework build.rs");
    assert!(manifest.contains("\"paper_coverage\""));

    let build_output = read_build_script_output(&out_dir);
    let rerun_paths: HashSet<&str> = build_output
        .lines()
        .filter_map(|line| line.strip_prefix("cargo:rerun-if-changed="))
        .collect();
    for path in &rerun_paths {
        assert!(
            !path.trim().is_empty() && !path.contains('\\'),
            "bad rerun: {path}"
        );
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ws_root = oxidize_traceability::workspace::find_workspace_root_from(manifest_dir)
        .expect("workspace root");
    let canon_manifest =
        fs::canonicalize(manifest_dir).unwrap_or_else(|_| manifest_dir.to_path_buf());
    let canon_ws = fs::canonicalize(&ws_root).unwrap_or_else(|_| ws_root.clone());
    let depth = canon_manifest
        .strip_prefix(&canon_ws)
        .expect("in workspace")
        .components()
        .count();
    let rel_prefix = "../".repeat(depth);

    for local_expected in ["build.rs", "build_snapshot.rs", "build_stage.rs", "src"] {
        assert!(
            rerun_paths.contains(local_expected),
            "Missing {local_expected}"
        );
    }

    for ws_expected in ["traceability.toml", "papers"] {
        let expected = format!("{rel_prefix}{ws_expected}");
        assert!(
            rerun_paths.contains(expected.as_str()),
            "Missing expected cargo:rerun-if-changed={expected} in math_explorer_gui output"
        );
    }
    assert_scoped_package_rerun_directives(&ws_root, &rel_prefix, &rerun_paths);
}

fn assert_scoped_package_rerun_directives(
    ws_root: &Path,
    rel_prefix: &str,
    rerun_paths: &HashSet<&str>,
) {
    let packages = oxidize_traceability::workspace::discover_workspace_packages(ws_root)
        .expect("workspace packages must load");
    let member_of = |pkg_name: &str| -> String {
        packages
            .iter()
            .find(|p| p.package_name == pkg_name)
            .map(|p| format!("{rel_prefix}{}/src", p.member_path))
            .expect("expected package in workspace")
    };

    for expected_pkg in [
        "math_rng",
        "engine_linalg",
        "federated_registry",
        "oxidize_core",
        "math_commons",
        "scientific_metadata",
        "diagnostics",
    ] {
        let expected = member_of(expected_pkg);
        assert!(
            rerun_paths.contains(expected.as_str()),
            "missing {expected}"
        );
    }

    #[cfg(any(
        feature = "ai",
        feature = "applied",
        feature = "biology",
        feature = "physics",
        feature = "pure_math"
    ))]
    for engine_pkg in ["engine_diffeq", "engine_pde"] {
        let expected = member_of(engine_pkg);
        assert!(
            rerun_paths.contains(expected.as_str()),
            "missing {expected}"
        );
    }

    assert!(!rerun_paths.contains("Cargo.toml"));
    for excluded_pkg in [
        "unified_verification",
        "markdown_tests",
        "oxidize_wasm",
        "verified_engine",
        "verified_engine_macros",
        "xtask",
    ] {
        let excluded = member_of(excluded_pkg);
        assert!(
            !rerun_paths.contains(excluded.as_str()),
            "unexpected {excluded}"
        );
    }
}

#[test]
fn test_domain_features_transitively_emit_tier2_engine_rerun_dirs() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ws_root = oxidize_traceability::workspace::find_workspace_root_from(manifest_dir)
        .expect("workspace root must be discoverable");
    for feat in ["ai", "applied", "biology", "physics"] {
        let enabled = std::collections::BTreeSet::from([feat.to_string()]);
        let dirs = oxidize_traceability::workspace::compute_gui_snapshot_code_dirs(
            &ws_root,
            "math_explorer_gui",
            &enabled,
        )
        .expect("compute_gui_snapshot_code_dirs must succeed");
        assert!(
            dirs.iter().any(|d| d.ends_with("engine_diffeq/src")),
            "GUI feature `{feat}` must emit rerun path for engine_diffeq/src: {dirs:?}"
        );
        assert!(
            dirs.iter().any(|d| d.ends_with("engine_pde/src")),
            "GUI feature `{feat}` must emit rerun path for engine_pde/src: {dirs:?}"
        );
    }
}
