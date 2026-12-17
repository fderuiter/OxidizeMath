use super::cargo_cli_checks::{check_markdown_cargo_commands, check_rustdoc_cargo_commands};
use super::catalog_and_guide_checks::{audit_examples_catalog, audit_paper_and_gate_instructions};
use super::facade_imports::audit_workspace_guides_and_manifests;
use super::manifest_model::WorkspaceManifestModel;
use super::toml_dep_checks::check_markdown_toml_dependencies;
use super::trait_contracts::{TraitContractRegistry, check_markdown_trait_and_gui_contracts};
use std::fs;
use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn real_workspace_passes_all_static_guide_and_manifest_gates() {
    let root = workspace_root();
    let violations = audit_workspace_guides_and_manifests(&root);
    assert!(
        violations.is_empty(),
        "Expected zero workspace guide/manifest violations, got:\n{}",
        violations.join("\n")
    );
}

#[test]
fn real_workspace_guide_gates_ignore_foreign_current_dir() {
    let root = workspace_root();
    let synthetic_ws = crate::utils::test_utils::TempTestDir::new("guide_gate_foreign_cwd");
    fs::write(
        synthetic_ws.join("Cargo.toml"),
        "[workspace]\nmembers = []\n",
    )
    .unwrap();

    let violations = audit_workspace_guides_and_manifests(&root);
    let _ = synthetic_ws;
    assert!(
        violations.is_empty(),
        "Expected zero violations under foreign current_dir, got:\n{}",
        violations.join("\n")
    );
}

#[test]
fn cargo_cli_check_flags_missing_example_features_and_virtual_manifest_test() {
    let root = workspace_root();
    let model = WorkspaceManifestModel::load(&root).expect("load manifests");
    let hello_req = model
        .cli_examples_pkg()
        .and_then(|pkg| pkg.examples.get("hello_world"))
        .expect("hello_world example declared in CLI manifest");
    assert!(
        !hello_req.is_empty(),
        "hello_world example must declare at least one required feature"
    );
    let md_path = root.join("README.md");
    let bad_md = "\
```bash
cargo run --package oxidize-cli --no-default-features --example hello_world
cargo run --package oxidize-cli --example <example_name>
cargo test --lib pure_math::statistics::markov
cargo doc --workspace --no-deps
```
";
    let violations = check_markdown_cargo_commands(&md_path, &root, bad_md, &model);
    assert_eq!(violations.len(), 4, "Violations: {violations:?}");
    let expected_req = format!("requires feature(s) {hello_req:?}");
    assert!(
        violations[0].contains(&expected_req),
        "Expected `{expected_req}` in `{}`",
        violations[0]
    );
    assert!(violations[1].contains("Template `--example <example_name>`"));
    assert!(violations[2].contains("omits `-p <package>`"));
    assert!(violations[3].contains("omits `--all-features`"));
}

#[test]
fn cargo_cli_check_accepts_valid_feature_gated_commands_and_rustdoc_headers() {
    let root = workspace_root();
    let model = WorkspaceManifestModel::load(&root).expect("load manifests");
    let hello_req = model
        .cli_examples_pkg()
        .and_then(|pkg| pkg.examples.get("hello_world"))
        .expect("hello_world example declared in CLI manifest");
    assert!(
        !hello_req.is_empty(),
        "hello_world example must declare at least one required feature"
    );
    let hello_features_arg = hello_req.join(",");
    let md_path = root.join("README.md");
    let good_md = format!(
        "\
```bash
cargo run --package oxidize-cli --example hello_world
cargo run --package oxidize-cli --features {hello_features_arg} --example hello_world
cargo run --package oxidize-cli --features applied,ai --example grpo_demo
cargo run --package oxidize-cli --features <domain_feature> --example <example_name>
cargo test -p pure_math --lib pure_math::statistics::markov
RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps --all-features
```
"
    );
    assert!(check_markdown_cargo_commands(&md_path, &root, &good_md, &model).is_empty());

    let bad_ex = "//! Run with:\n//!   cargo run --package oxidize-cli --no-default-features --example transformer_simple\n";
    let ex_violations =
        check_rustdoc_cargo_commands(Path::new("transformer_simple.rs"), bad_ex, &model);
    assert_eq!(ex_violations.len(), 1);
    assert!(ex_violations[0].contains("requires feature(s) [\"ai\"]"));

    let bad_backtick_ex = "//! To run:\n//! `cargo run --package oxidize-cli --no-default-features --example transformer_simple`\n";
    let bt_violations =
        check_rustdoc_cargo_commands(Path::new("transformer_simple.rs"), bad_backtick_ex, &model);
    assert_eq!(bt_violations.len(), 1);
    assert!(bt_violations[0].contains("requires feature(s) [\"ai\"]"));

    let bad_ws_ex = "```bash\ncargo run --workspace --example hello_world\n```\n";
    let ws_violations = check_markdown_cargo_commands(&md_path, &root, bad_ws_ex, &model);
    assert_eq!(ws_violations.len(), 1);
    assert!(ws_violations[0].contains("omits `--features` or `--all-features`"));
}

#[test]
fn oxidize_cli_full_feature_covers_all_workspace_domain_features() {
    let root = workspace_root();
    let model = WorkspaceManifestModel::load(&root).expect("load manifests");
    let cli_pkg = model
        .packages_by_name
        .get("oxidize-cli")
        .expect("oxidize-cli package present");
    let full_feats = cli_pkg
        .features
        .get("full")
        .expect("oxidize-cli must declare a `full` feature");
    let tier3: Vec<_> = model
        .tier3_domain_pkgs()
        .into_iter()
        .filter(|pkg| pkg.member_dir.starts_with("crates/03_domains/"))
        .collect();
    assert!(
        !tier3.is_empty(),
        "expected at least one Tier 3 domain crate"
    );
    for domain in tier3 {
        let Some(facade_feat) = domain.metadata.facade_module.as_deref() else {
            continue;
        };
        assert!(
            full_feats.iter().any(|f| f == facade_feat),
            "apps/oxidize-cli/Cargo.toml `[features].full` is missing domain feature `{facade_feat}` for `{}`",
            domain.name
        );
    }
}

#[test]
fn toml_dependency_check_flags_missing_or_mismatched_domain_features() {
    let root = workspace_root();
    let model = WorkspaceManifestModel::load(&root).expect("load manifests");

    let facade_dir = &model.packages_by_name["oxidizemath"].member_dir;
    let root_guide = root.join(facade_dir).join("README.md");
    let bare_dep = "```toml\n[dependencies]\noxidizemath = \"0.4\"\n```\n";
    let v1 = check_markdown_toml_dependencies(&root_guide, &root, bare_dep, &model);
    assert_eq!(v1.len(), 1);
    assert!(v1[0].contains("omits explicit `features = [...]`"));

    let ai_dir = &model.packages_by_name["domain_ai"].member_dir;
    let grpo_guide = root.join(ai_dir).join("src/ai/grpo/README.md");
    let wrong_dom = "```toml\n[dependencies]\noxidizemath = { version = \"0.4\", features = [\"physics\"] }\n```\n";
    let v2 = check_markdown_toml_dependencies(&grpo_guide, &root, wrong_dom, &model);
    assert_eq!(v2.len(), 1);
    assert!(v2[0].contains("must enable feature `\"ai\"`"));

    let right_dom =
        "```toml\n[dependencies]\noxidizemath = { version = \"0.4\", features = [\"ai\"] }\n```\n";
    assert!(check_markdown_toml_dependencies(&grpo_guide, &root, right_dom, &model).is_empty());
}

#[test]
fn catalog_check_flags_unregistered_file_missing_entry_and_wrong_domain_heading() {
    let dir = crate::utils::test_utils::create_temp_test_dir("catalog_parity_gate");
    let ex_dir = dir.join("math_explorer/examples");
    let src_dir = dir.join("math_explorer/src");
    fs::create_dir_all(&ex_dir).unwrap();
    fs::create_dir_all(&src_dir).unwrap();

    fs::write(
        dir.join("Cargo.toml"),
        "[workspace]\nmembers = [\"math_explorer\"]\n",
    )
    .unwrap();
    fs::write(src_dir.join("lib.rs"), "").unwrap();
    fs::write(
        dir.join("math_explorer/Cargo.toml"),
        "[package]\nname = \"math_explorer\"\nversion = \"0.4.0\"\n[features]\ndefault = []\nphysics = []\napplied = []\n[[example]]\nname = \"mmwave_setup\"\nrequired-features = [\"physics\"]\n[[example]]\nname = \"grpo_demo\"\nrequired-features = [\"applied\"]\n",
    )
    .unwrap();
    fs::write(ex_dir.join("mmwave_setup.rs"), "fn main() {}\n").unwrap();
    fs::write(ex_dir.join("grpo_demo.rs"), "fn main() {}\n").unwrap();
    fs::write(ex_dir.join("check_statrs.rs"), "fn main() {}\n").unwrap();
    fs::write(
        ex_dir.join("README.md"),
        "## Examples\n### Applied\n- `mmwave_setup`: Wrong section.\n",
    )
    .unwrap();

    let model = WorkspaceManifestModel::load(&dir).unwrap();
    let violations = audit_examples_catalog(&dir, &model);
    let _ = fs::remove_dir_all(&dir);

    assert!(violations.iter().any(|v| v.contains("check_statrs.rs")));
    assert!(violations.iter().any(|v| v.contains("requires `physics`")));
    assert!(violations.iter().any(|v| v.contains("grpo_demo")));
}

#[test]
fn paper_and_gate_check_rejects_tectonic_and_missing_all_features() {
    let dir = crate::utils::test_utils::create_temp_test_dir("paper_and_gate_check");
    fs::create_dir_all(dir.join("apps/xtask/src")).unwrap();
    fs::create_dir_all(dir.join(".github/workflows")).unwrap();

    fs::write(
        dir.join("apps/xtask/src/papers.rs"),
        "fn run() { let _ = \"pdflatex\"; }\n",
    )
    .unwrap();
    fs::write(
        dir.join("apps/xtask/src/main.rs"),
        "fn help() { println!(\"Requires Tectonic\"); }\n",
    )
    .unwrap();
    fs::write(
        dir.join("apps/xtask/src/gates.rs"),
        "const ARGS: &[&str] = &[\"doc\", \"--workspace\", \"--no-deps\"];\n",
    )
    .unwrap();
    fs::write(
        dir.join(".github/workflows/ci.yml"),
        "run: cargo doc --workspace --no-deps\n",
    )
    .unwrap();
    let readme = dir.join("README.md");
    fs::write(&readme, "Install Tectonic 0.15.0 to compile papers.\n").unwrap();

    let violations = audit_paper_and_gate_instructions(&dir, &[readme]);
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(violations.len(), 4, "Violations: {violations:?}");
}

#[test]
fn trait_and_gui_contract_check_flags_stale_theory_methods_and_manual_tab_wiring() {
    let root = workspace_root();
    let registry = TraitContractRegistry::load(&root);
    let gui_walkthrough = root.join("docs/architecture/interactive_tool_walkthrough.md");

    let stale_guide = "\
In `src/tabs/mod.rs`, add your module and update `src/app.rs`.

```rust,ignore
impl TheoryDescribable for DemoTool {
    fn theory_title(&self) -> &'static str { \"Demo\" }
    fn theory_description(&self, _level: AudienceLevel) -> &'static str { \"Text\" }
    fn theory_equations(&self) -> &'static [&'static str] { &[] }
}

impl InteractiveTool for DemoTool {
    // ...
    fn step_simulation(&mut self, dt: f64) {}
}
```

```rust,ignore
impl ExplorerTab for DemoTab {
    fn name(&self) -> &'static str { \"Demo\" }
    fn show(&mut self, _ctx: &egui::Context, _frame: &mut eframe::Frame) {}
}
```
Running at 60 FPS (`dt = 0.016`).
";
    let violations =
        check_markdown_trait_and_gui_contracts(&gui_walkthrough, stale_guide, &registry);
    assert!(violations.iter().any(|v| v.contains("theory_title")));
    assert!(violations.iter().any(|v| v.contains("theory_equations")));
    assert!(
        violations
            .iter()
            .any(|v| v.contains("theory_description` signature mismatch"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("`impl ExplorerTab` defines non-existent trait method `show`"))
    );
    assert!(
        violations
            .iter()
            .any(|v| v.contains("`impl ExplorerTab` omits required trait method `show_inside`"))
    );
    assert!(violations.iter().any(|v| v.contains("src/app.rs")));
    assert!(violations.iter().any(|v| v.contains("src/tabs/mod.rs")));
    assert!(violations.iter().any(|v| v.contains("step_simulation")));
}

fn create_gui_discovery_fixture() -> PathBuf {
    let dir = crate::utils::test_utils::create_temp_test_dir("staged_guides_gui_discovery");
    for rel in [
        "apps/math_explorer_gui/src",
        "apps/gui_framework/src/framework",
        "apps/gui_framework/src/tabs",
        "apps/gui_workbench_physics/src",
        "docs/architecture",
    ] {
        fs::create_dir_all(dir.join(rel)).unwrap();
    }
    let files = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"apps/math_explorer_gui\", \"apps/gui_framework\", \"apps/gui_workbench_physics\"]\n",
        ),
        (
            "apps/math_explorer_gui/Cargo.toml",
            "[package]\nname = \"math_explorer_gui\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ngui_role = \"shell\"\n",
        ),
        ("apps/math_explorer_gui/src/main.rs", "fn main() {}\n"),
        (
            "apps/gui_framework/Cargo.toml",
            "[package]\nname = \"gui_framework\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ngui_role = \"framework\"\n",
        ),
        (
            "apps/gui_framework/src/lib.rs",
            "pub fn bad() { let _ = math_explorer_gui::tabs::all(); }\n",
        ),
        (
            "apps/gui_framework/src/framework/mod.rs",
            "pub trait InteractiveTool { fn title(&self) -> &'static str; }\n",
        ),
        (
            "apps/gui_framework/src/tabs/mod.rs",
            "pub trait ExplorerTab { fn show_inside(&mut self); }\n",
        ),
        (
            "apps/gui_workbench_physics/Cargo.toml",
            "[package]\nname = \"gui_workbench_physics\"\nversion = \"0.1.0\"\n[package.metadata.oxidize]\ngui_role = \"workbench\"\n",
        ),
        (
            "apps/gui_workbench_physics/src/lib.rs",
            "pub fn bad_wb() { let _ = math_explorer_gui::tabs::all(); }\n",
        ),
        (
            "docs/architecture/guide.md",
            "```rust,ignore\nimpl InteractiveTool for Demo { fn wrong_method(&self) {} }\nimpl ExplorerTab for Demo { fn show(&mut self) {} }\n```\n",
        ),
    ];
    for (rel, content) in files {
        fs::write(dir.join(rel), content).unwrap();
    }
    dir
}

#[test]
fn staged_guides_scans_discovered_gui_crates_and_framework_trait_sources() {
    let dir = create_gui_discovery_fixture();
    for gui_rs in [
        "apps/gui_framework/src/lib.rs",
        "apps/gui_workbench_physics/src/lib.rs",
    ] {
        let staged = vec![gui_rs.to_string()];
        let violations =
            super::staged_guides::audit_staged_guides_and_manifests(&dir, &staged, &staged);
        assert!(
            violations.iter().any(
                |v| v.contains("Source file imports binary-only package `math_explorer_gui::`")
            ),
            "Expected binary GUI import violation for {gui_rs}, got: {violations:?}"
        );
    }

    for (trait_src, expected_msg) in [
        (
            "apps/gui_framework/src/framework/mod.rs",
            "`impl InteractiveTool` defines non-existent trait method `wrong_method`",
        ),
        (
            "apps/gui_framework/src/tabs/mod.rs",
            "`impl ExplorerTab` defines non-existent trait method `show`",
        ),
    ] {
        let staged = vec![trait_src.to_string()];
        let violations =
            super::staged_guides::audit_staged_guides_and_manifests(&dir, &staged, &staged);
        assert!(
            violations.iter().any(|v| v.contains(expected_msg)),
            "Expected full markdown trait audit when staging {trait_src}, got: {violations:?}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
