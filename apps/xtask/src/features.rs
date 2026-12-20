use crate::gates::{resolve_workspace_root, run_cmd};
use std::path::Path;
use workspace_manifest::{
    FacadeRole, GuiCrateSpec, GuiRole, discover_gui_crates_std, discover_workspace_packages_std,
};

/// Discovers domain facade feature names from `[package.metadata.oxidize]` in workspace member order.
pub(crate) fn discover_domain_features(ws_root: &Path) -> Vec<String> {
    discover_workspace_packages_std(ws_root)
        .unwrap_or_default()
        .into_iter()
        .filter(|pkg| pkg.metadata.facade_role == FacadeRole::Domain)
        .filter_map(|pkg| pkg.metadata.facade_module)
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FeatureSelector {
    CoreOnly,
    AllFeatures,
    Features(Vec<String>),
}

impl FeatureSelector {
    fn banner(&self) -> String {
        match self {
            Self::CoreOnly => "=== Running core-only (no features) ===".to_string(),
            Self::AllFeatures => "=== Running all features ===".to_string(),
            Self::Features(list) => {
                format!("=== Running tests for feature(s): {} ===", list.join(","))
            }
        }
    }

    fn cargo_feature_flags(&self) -> Vec<String> {
        match self {
            Self::CoreOnly => vec!["--no-default-features".to_string()],
            Self::AllFeatures => vec!["--all-features".to_string()],
            Self::Features(list) => vec![
                "--no-default-features".to_string(),
                "--features".to_string(),
                list.join(","),
            ],
        }
    }

    fn oxidizemath_test_feature_flags(&self) -> Vec<String> {
        match self {
            Self::CoreOnly => vec![
                "--no-default-features".to_string(),
                "--features".to_string(),
                "runtime-metrics".to_string(),
            ],
            Self::AllFeatures => vec!["--all-features".to_string()],
            Self::Features(list) => {
                let mut features = list.clone();
                if !features
                    .iter()
                    .any(|existing| existing == "runtime-metrics")
                {
                    features.push("runtime-metrics".to_string());
                }
                vec![
                    "--no-default-features".to_string(),
                    "--features".to_string(),
                    features.join(","),
                ]
            }
        }
    }
}

pub(crate) fn parse_selectors(args: &[String]) -> Vec<FeatureSelector> {
    if args.is_empty() {
        let domain_features = discover_domain_features(&resolve_workspace_root());
        let mut selectors = Vec::with_capacity(domain_features.len() + 2);
        selectors.push(FeatureSelector::CoreOnly);
        for feature in domain_features {
            selectors.push(FeatureSelector::Features(vec![feature]));
        }
        selectors.push(FeatureSelector::AllFeatures);
        return selectors;
    }

    let mut parsed_features: Vec<String> = Vec::new();
    for raw in args {
        for piece in raw.split(|c: char| c == ',' || c.is_whitespace()) {
            let token = piece.trim();
            if token.is_empty() || token == "--features" {
                continue;
            }
            if token == "all-features" || token == "--all-features" {
                return vec![FeatureSelector::AllFeatures];
            }
            if token == "core-only" || token == "--no-default-features" {
                continue;
            }
            if !parsed_features.iter().any(|existing| existing == token) {
                parsed_features.push(token.to_string());
            }
        }
    }

    if parsed_features.is_empty() {
        vec![FeatureSelector::CoreOnly]
    } else {
        vec![FeatureSelector::Features(parsed_features)]
    }
}

fn gui_target_flags(spec: &GuiCrateSpec) -> Vec<String> {
    let mut flags = Vec::new();
    if spec.has_lib {
        flags.push("--lib".to_string());
    }
    if spec.has_bins {
        flags.push("--bins".to_string());
    }
    flags.push("--tests".to_string());
    flags
}

fn gui_feature_flags(selector: &FeatureSelector, spec: &GuiCrateSpec) -> Option<Vec<String>> {
    match selector {
        FeatureSelector::CoreOnly => Some(vec!["--no-default-features".to_string()]),
        FeatureSelector::AllFeatures => Some(vec!["--all-features".to_string()]),
        FeatureSelector::Features(requested) => {
            let matched = spec.matching_features(requested);
            if matched.is_empty() {
                (spec.role != GuiRole::Workbench).then(|| vec!["--no-default-features".to_string()])
            } else {
                Some(vec![
                    "--no-default-features".to_string(),
                    "--features".to_string(),
                    matched.join(","),
                ])
            }
        }
    }
}

pub(crate) fn cargo_invocations_for_selector(selector: &FeatureSelector) -> Vec<Vec<String>> {
    let gui_crates = discover_gui_crates_std(&resolve_workspace_root()).unwrap_or_default();
    cargo_invocations_for_selector_with_gui(selector, &gui_crates)
}

pub(crate) fn cargo_invocations_for_selector_with_gui(
    selector: &FeatureSelector,
    gui_crates: &[GuiCrateSpec],
) -> Vec<Vec<String>> {
    let flags = selector.cargo_feature_flags();

    let mut lib_test = vec![
        "test".to_string(),
        "-p".to_string(),
        "oxidizemath".to_string(),
    ];
    lib_test.extend(selector.oxidizemath_test_feature_flags());

    let mut oxidizemath_docs = vec![
        "test".to_string(),
        "--doc".to_string(),
        "-p".to_string(),
        "oxidizemath".to_string(),
    ];
    oxidizemath_docs.extend(flags.iter().cloned());

    let mut lib_docs = vec![
        "test".to_string(),
        "--doc".to_string(),
        "-p".to_string(),
        "math_explorer".to_string(),
    ];
    lib_docs.extend(flags.iter().cloned());

    let mut lib_benches = vec![
        "test".to_string(),
        "-p".to_string(),
        "math_explorer".to_string(),
        "--benches".to_string(),
    ];
    lib_benches.extend(flags);

    let mut invocations = vec![lib_test, oxidizemath_docs, lib_docs, lib_benches];
    for spec in gui_crates {
        let Some(feat_flags) = gui_feature_flags(selector, spec) else {
            continue;
        };
        let target_flags = gui_target_flags(spec);
        let mut gui_clippy = vec![
            "clippy".to_string(),
            "--no-deps".to_string(),
            "-p".to_string(),
            spec.package_name.clone(),
        ];
        gui_clippy.extend(target_flags);
        gui_clippy.extend(feat_flags);
        gui_clippy.extend(["--".to_string(), "-D".to_string(), "warnings".to_string()]);

        invocations.push(gui_clippy);
    }
    invocations
}

pub(crate) fn test_features(args: &[String]) {
    let selectors = parse_selectors(args);
    let is_full_matrix = args.is_empty();
    for selector in &selectors {
        println!("{}", selector.banner());
        for invocation in cargo_invocations_for_selector(selector) {
            let arg_refs: Vec<&str> = invocation.iter().map(String::as_str).collect();
            run_cmd("cargo", &arg_refs);
        }
    }
    if is_full_matrix {
        println!("All feature combinations passed successfully!");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn test_core_only_command_generation() {
        let gui_crates = discover_gui_crates_std(&resolve_workspace_root()).unwrap();
        assert_eq!(gui_crates.len(), 8);
        for raw in [
            strs(&["core-only"]),
            strs(&[""]),
            strs(&["--no-default-features"]),
        ] {
            let selectors = parse_selectors(&raw);
            assert_eq!(selectors, vec![FeatureSelector::CoreOnly]);
            let cmds = cargo_invocations_for_selector(&selectors[0]);
            assert_eq!(cmds.len(), 4 + gui_crates.len());
            assert_eq!(
                cmds[0],
                words("test -p oxidizemath --no-default-features --features runtime-metrics")
            );
            assert_eq!(
                cmds[1],
                words("test --doc -p oxidizemath --no-default-features")
            );
            assert_eq!(
                cmds[2],
                words("test --doc -p math_explorer --no-default-features")
            );
            assert_eq!(
                cmds[3],
                words("test -p math_explorer --benches --no-default-features")
            );
            assert!(
                !cmds
                    .iter()
                    .any(|cmd| cmd.first().map(String::as_str) == Some("check")),
                "CoreOnly must not emit cargo check invocations"
            );
            assert!(cmds.contains(&words(
                "clippy --no-deps -p math_explorer_gui --lib --bins --tests --no-default-features -- -D warnings"
            )));
            assert!(cmds.contains(&words(
                "clippy --no-deps -p gui_framework --lib --tests --no-default-features -- -D warnings"
            )));
            assert!(cmds.contains(&words(
                "clippy --no-deps -p gui_workbench_climate --lib --tests --no-default-features -- -D warnings"
            )));
        }
    }

    #[test]
    fn test_single_feature_command_generation() {
        let selectors = parse_selectors(&strs(&["physics"]));
        assert_eq!(
            selectors,
            vec![FeatureSelector::Features(strs(&["physics"]))]
        );
        let physics_cmds = cargo_invocations_for_selector(&selectors[0]);
        assert!(
            !physics_cmds
                .iter()
                .any(|cmd| cmd.first().map(String::as_str) == Some("check")),
            "single-feature selector must not emit cargo check invocations"
        );
        assert!(physics_cmds.contains(&words(
            "clippy --no-deps -p math_explorer_gui --lib --bins --tests --no-default-features --features physics -- -D warnings"
        )));
        assert!(physics_cmds.contains(&words(
            "clippy --no-deps -p gui_framework --lib --tests --no-default-features -- -D warnings"
        )));
        assert!(physics_cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_physics --lib --tests --no-default-features --features physics -- -D warnings"
        )));
        assert!(
            !physics_cmds
                .iter()
                .any(|cmd| cmd.iter().any(|arg| arg == "gui_workbench_climate")),
            "gui_workbench_climate does not declare `physics` and must be skipped"
        );

        let climate_cmds =
            cargo_invocations_for_selector(&FeatureSelector::Features(strs(&["climate"])));
        assert!(
            !climate_cmds
                .iter()
                .any(|cmd| cmd.first().map(String::as_str) == Some("check")),
            "climate selector must not emit cargo check invocations"
        );
        assert!(climate_cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_climate --lib --tests --no-default-features --features climate -- -D warnings"
        )));
        assert!(climate_cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_physics --lib --tests --no-default-features --features climate -- -D warnings"
        )));
        assert!(
            !climate_cmds
                .iter()
                .any(|cmd| cmd.iter().any(|arg| arg == "gui_workbench_ai")),
            "gui_workbench_ai does not declare `climate` and must be skipped"
        );
    }

    #[test]
    fn test_multi_feature_tokens_and_csv_command_generation() {
        let from_tokens = parse_selectors(&strs(&["biology", "climate", "biology"]));
        let from_csv = parse_selectors(&strs(&["--features", "biology,climate"]));
        let expected = vec![FeatureSelector::Features(strs(&["biology", "climate"]))];
        assert_eq!(from_tokens, expected);
        assert_eq!(from_csv, expected);

        let cmds = cargo_invocations_for_selector(&from_tokens[0]);
        assert!(
            !cmds
                .iter()
                .any(|cmd| cmd.first().map(String::as_str) == Some("check")),
            "multi-feature selector must not emit cargo check invocations"
        );
        assert_eq!(
            cmds[0],
            words(
                "test -p oxidizemath --no-default-features --features biology,climate,runtime-metrics"
            )
        );
        assert!(cmds.contains(&words(
            "clippy --no-deps -p math_explorer_gui --lib --bins --tests --no-default-features --features biology,climate -- -D warnings"
        )));
        assert!(cmds.contains(&words(
            "clippy --no-deps -p gui_framework --lib --tests --no-default-features -- -D warnings"
        )));
        assert!(cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_biology --lib --tests --no-default-features --features biology -- -D warnings"
        )));
        assert!(cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_climate --lib --tests --no-default-features --features climate -- -D warnings"
        )));
        assert!(cmds.contains(&words(
            "clippy --no-deps -p gui_workbench_physics --lib --tests --no-default-features --features biology,climate -- -D warnings"
        )));
    }

    #[test]
    fn test_all_features_and_default_sweep_generation() {
        let gui_crates = discover_gui_crates_std(&resolve_workspace_root()).unwrap();
        for raw in [strs(&["all-features"]), strs(&["--all-features"])] {
            let selectors = parse_selectors(&raw);
            assert_eq!(selectors, vec![FeatureSelector::AllFeatures]);
            let cmds = cargo_invocations_for_selector(&selectors[0]);
            assert_eq!(cmds.len(), 4 + gui_crates.len());
            assert_eq!(cmds[0], words("test -p oxidizemath --all-features"));
            assert_eq!(cmds[1], words("test --doc -p oxidizemath --all-features"));
            assert_eq!(cmds[2], words("test --doc -p math_explorer --all-features"));
            assert_eq!(
                cmds[3],
                words("test -p math_explorer --benches --all-features")
            );
            assert!(
                !cmds
                    .iter()
                    .any(|cmd| cmd.first().map(String::as_str) == Some("check")),
                "AllFeatures must not emit cargo check invocations"
            );
            assert!(cmds.contains(&words(
                "clippy --no-deps -p math_explorer_gui --lib --bins --tests --all-features -- -D warnings"
            )));
            assert!(cmds.contains(&words(
                "clippy --no-deps -p gui_framework --lib --tests --all-features -- -D warnings"
            )));
            for spec in &gui_crates {
                assert!(
                    cmds.iter()
                        .any(|c| c.first().map(String::as_str) == Some("clippy")
                            && c.contains(&"--no-deps".to_string())
                            && c.contains(&spec.package_name)),
                    "AllFeatures must run clippy --no-deps for {}",
                    spec.package_name
                );
            }
        }

        let discovered = discover_domain_features(&crate::gates::resolve_workspace_root());
        assert!(!discovered.is_empty(), "must discover domain features");
        let default_sweep = parse_selectors(&[]);
        assert_eq!(default_sweep.len(), discovered.len() + 2);
        assert_eq!(default_sweep.first(), Some(&FeatureSelector::CoreOnly));
        assert_eq!(default_sweep.last(), Some(&FeatureSelector::AllFeatures));
    }

    #[test]
    fn test_ci_feature_matrix_installs_clippy_component() {
        let ws_root = crate::gates::resolve_workspace_root();
        let toolchain_toml = fs::read_to_string(ws_root.join("rust-toolchain.toml"))
            .expect("failed to read rust-toolchain.toml");
        assert!(
            toolchain_toml.contains("\"clippy\""),
            "rust-toolchain.toml must include the clippy component for setup-rust-env"
        );
        let ci_path = ws_root.join(".github/workflows/ci.yml");
        let ci_yaml = fs::read_to_string(&ci_path)
            .expect("failed to read ci.yml")
            .replace("\r\n", "\n");
        let seed_start = ci_yaml
            .find("  feature-matrix-seed:\n")
            .expect("ci.yml missing feature-matrix-seed job");
        let fm_start = ci_yaml
            .find("  feature-matrix:\n")
            .expect("ci.yml missing feature-matrix job");
        let seed_yaml = &ci_yaml[seed_start..fm_start];
        let fm_section = &ci_yaml[fm_start..];
        let fm_end = fm_section
            .find("\n  package:\n")
            .unwrap_or(fm_section.len());
        let fm_yaml = &fm_section[..fm_end];

        for (job, yaml, expected_restore_only) in [
            (
                "feature-matrix-seed",
                seed_yaml,
                "cache-restore-only: \"false\"",
            ),
            ("feature-matrix", fm_yaml, "cache-restore-only: \"true\""),
        ] {
            assert!(
                yaml.contains("uses: ./.github/actions/setup-rust-env"),
                "{job} must configure Rust via ./.github/actions/setup-rust-env"
            );
            assert!(
                yaml.contains("cache-scope: features-shared"),
                "{job} must use cache-scope: features-shared"
            );
            assert!(
                yaml.contains(expected_restore_only),
                "{job} must set {expected_restore_only}"
            );
        }
    }
}
