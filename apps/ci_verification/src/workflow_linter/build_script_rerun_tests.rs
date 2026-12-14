#![cfg(not(target_arch = "wasm32"))]

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

fn locate_build_root(exe: &Path) -> PathBuf {
    if let Some(build_dir) = exe
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir())
    {
        return build_dir.to_path_buf();
    }
    let deps_dir = exe.parent().expect("test binary must have parent dir");
    let profile_dir = if deps_dir.file_name().and_then(|n| n.to_str()) == Some("deps") {
        deps_dir
            .parent()
            .expect("deps dir must have profile parent")
    } else {
        deps_dir
    };
    profile_dir.join("build")
}

fn find_latest_build_output(
    build_root: &Path,
    crate_name: &str,
    artifact: &str,
) -> Option<PathBuf> {
    let mut unit_dirs = Vec::new();
    let v2_crate_dir = build_root.join(crate_name);
    if let Ok(entries) = fs::read_dir(&v2_crate_dir) {
        unit_dirs.extend(entries.flatten().map(|e| e.path()));
    }
    let v1_prefix = format!("{crate_name}-");
    if let Ok(entries) = fs::read_dir(build_root) {
        unit_dirs.extend(entries.flatten().map(|e| e.path()).filter(|dir| {
            dir.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&v1_prefix))
        }));
    }

    unit_dirs
        .into_iter()
        .filter(|dir| dir.join("out").join(artifact).is_file())
        .filter_map(|dir| {
            [dir.join("output"), dir.join("run").join("stdout")]
                .into_iter()
                .find(|p| p.is_file())
        })
        .max_by_key(|out_file| fs::metadata(out_file).and_then(|m| m.modified()).ok())
}

fn parse_rerun_directives(output_path: &Path) -> HashSet<String> {
    let raw = fs::read_to_string(output_path).expect("build script output file should be readable");
    let paths: HashSet<String> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("cargo:rerun-if-changed="))
        .map(ToString::to_string)
        .collect();
    assert!(
        !paths.is_empty(),
        "Expected non-empty rerun directives in {}",
        output_path.display()
    );
    for p in &paths {
        assert!(
            !p.trim().is_empty() && !p.contains('\\'),
            "Invalid rerun path: {p}"
        );
    }
    paths
}

fn assert_gui_build_rerun_directives(ws_root: &Path, gui_rerun: &HashSet<String>) {
    let member_dir = |pkg: &str| {
        workspace_manifest::find_package_member_path_std(ws_root, pkg)
            .unwrap_or_else(|| pkg.to_string())
    };
    let depth = Path::new(&member_dir("math_explorer_gui"))
        .components()
        .count();
    let gp = std::iter::repeat_n("..", depth)
        .collect::<Vec<_>>()
        .join("/");
    for exp in [
        "build.rs".into(),
        "build_snapshot.rs".into(),
        "src/tabs/mod.rs".into(),
        format!("{gp}/traceability.toml"),
        format!("{gp}/papers"),
        format!("{gp}/verification_trust.json"),
        format!("{gp}/verification_whitelist.toml"),
    ] {
        assert!(gui_rerun.contains(&exp), "missing rerun {exp}");
    }
    for pkg in [
        "federated_registry",
        "oxidize_core",
        "math_commons",
        "scientific_metadata",
        "diagnostics",
    ] {
        let exp = format!("{gp}/{}/src", member_dir(pkg));
        assert!(gui_rerun.contains(&exp), "missing rerun {exp}");
    }
    for pkg in [
        "unified_verification",
        "ci_verification",
        "markdown_tests",
        "oxidize_wasm",
        "verified_engine",
        "verified_engine_macros",
        "xtask",
    ] {
        let excluded = format!("{gp}/{}/src", member_dir(pkg));
        assert!(
            !gui_rerun.contains(&excluded),
            "watched unrelated {excluded}"
        );
    }
    assert!(!gui_rerun.contains("Cargo.toml"));
}

#[test]
fn test_workspace_build_script_outputs_emit_rerun_directives() {
    let build_root = locate_build_root(&std::env::current_exe().expect("current_exe"));
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");

    if let Some(md_out) =
        find_latest_build_output(&build_root, "markdown_tests", "generated_tests.rs")
    {
        let md_rerun = parse_rerun_directives(&md_out);
        let md_dir = workspace_manifest::find_package_member_path_std(&ws_root, "markdown_tests")
            .unwrap_or_else(|| "markdown_tests".to_string());
        let md_prefix = vec![".."; Path::new(&md_dir).components().count()].join("/");
        for exp in ["build.rs".to_string(), format!("{md_prefix}/Cargo.toml")] {
            assert!(
                md_rerun.contains(&exp),
                "missing markdown_tests rerun {exp}"
            );
        }
    }
    if let Some(gui_out) = find_latest_build_output(
        &build_root,
        "math_explorer_gui",
        "traceability_manifest.json",
    ) {
        assert_gui_build_rerun_directives(&ws_root, &parse_rerun_directives(&gui_out));
    }
    if let Some(fw_out) =
        find_latest_build_output(&build_root, "gui_framework", "web_shell_contract.rs")
    {
        let fw_out_dir = fw_out.parent().map(|p| p.join("out")).unwrap_or_default();
        assert!(
            !fw_out_dir.join("traceability_manifest.json").exists(),
            "gui_framework must not emit traceability_manifest.json"
        );
        for path in parse_rerun_directives(&fw_out) {
            assert!(
                !path.contains("gui_workbench_")
                    && !path.contains("apps/math_explorer_gui")
                    && !path.contains("math_explorer_gui/src"),
                "gui_framework watched downstream GUI crate path: {path}"
            );
        }
    }
}
