use super::run_prepare_release_in_dir;
use super::updaters::{update_readme_pins, validate_release_version};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempWorkspace {
    root: PathBuf,
}

impl TempWorkspace {
    fn new(name: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "oxidize_xtask_release_{name}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp workspace");
        Self { root }
    }

    fn write_file(&self, rel: &str, content: &str) {
        let path = self.root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(path, content).expect("write fixture file");
    }

    fn read_file(&self, rel: &str) -> String {
        fs::read_to_string(self.root.join(rel)).expect("read fixture file")
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn seed_fixture(ws: &TempWorkspace, version: &str) {
    ws.write_file(
        "Cargo.toml",
        &format!(
            "[workspace]\nmembers = [\n    \"crates/04_bindings/oxidizemath\",\n    \"apps/oxidize-cli\",\n]\n\n[workspace.package]\nversion = \"{version}\"\nlicense = \"AGPL-3.0-or-later\"\n"
        ),
    );
    ws.write_file(
        "crates/04_bindings/oxidizemath/Cargo.toml",
        "[package]\nname = \"oxidizemath\"\nversion.workspace = true\n\n[package.metadata.oxidize]\nrelease_role = \"release\"\n",
    );
    ws.write_file(
        "apps/oxidize-cli/Cargo.toml",
        &format!(
            "[package]\nname = \"oxidize-cli\"\nversion.workspace = true\n\n[package.metadata.oxidize]\nrelease_role = \"release\"\n\n[dependencies]\noxidizemath = {{ version = \"{version}\", path = \"../../crates/04_bindings/oxidizemath\" }}\n"
        ),
    );
    ws.write_file(
        "crates/04_bindings/oxidize_wasm/package.json",
        &format!("{{\n  \"name\": \"@oxidizemath/wasm\",\n  \"version\": \"{version}\"\n}}\n"),
    );
    ws.write_file(
        "crates/04_bindings/oxidize_py/pyproject.toml",
        &format!("[project]\nname = \"oxidize-py\"\nversion = \"{version}\"\n"),
    );
    ws.write_file(
        "bindings/julia/OxidizeMath.jl/Project.toml",
        &format!("name = \"OxidizeMath\"\nversion = \"{version}\"\n"),
    );
    ws.write_file(
        "bindings/r/oxidizemath/DESCRIPTION",
        &format!("Package: oxidizemath\nVersion: {version}\n"),
    );
    let badge = version.replace('-', "--");
    ws.write_file(
        "README.md",
        &format!(
            "<a href=\"Cargo.toml\"><img alt=\"Workspace version {version}\" src=\"https://img.shields.io/badge/version-{badge}-blue.svg\"></a>\noxidizemath = {{ git = \"https://github.com/fderuiter/OxidizeMath.git\", tag = \"v{version}\", features = [\"physics\"] }}\n"
        ),
    );
    ws.write_file(
        "crates/04_bindings/oxidizemath/README.md",
        &format!(
            "oxidizemath = {{ git = \"https://github.com/fderuiter/OxidizeMath.git\", tag = \"v{version}\", features = [\"physics\"] }}\n"
        ),
    );
}

#[test]
fn test_validate_release_version_bounds() {
    assert!(validate_release_version("0.5.2").is_ok());
    assert!(validate_release_version("0.5.2-rc.1").is_ok());
    assert!(validate_release_version("255.255.65535").is_ok());
    assert!(validate_release_version("v0.5.2").is_err());
    assert!(validate_release_version("0.5.2+build1").is_err());
    assert!(validate_release_version("256.0.0").is_err());
    assert!(validate_release_version("0.5.2-nightly.1").is_err());
    assert!(validate_release_version("01.2.3").is_err());
}

#[test]
fn test_prepare_release_updates_all_manifests_atomically() {
    let ws = TempWorkspace::new("atomic_update");
    seed_fixture(&ws, "0.5.0");

    assert!(run_prepare_release_in_dir(ws.path(), "0.5.0", true).is_ok());
    assert!(run_prepare_release_in_dir(ws.path(), "0.5.2", true).is_err());

    let changed = run_prepare_release_in_dir(ws.path(), "0.5.2", false).expect("update to 0.5.2");
    assert_eq!(changed.len(), 8);
    assert!(run_prepare_release_in_dir(ws.path(), "0.5.2", true).is_ok());

    assert!(ws.read_file("Cargo.toml").contains("version = \"0.5.2\""));
    assert!(ws.read_file("apps/oxidize-cli/Cargo.toml").contains(
        "oxidizemath = { version = \"0.5.2\", path = \"../../crates/04_bindings/oxidizemath\" }"
    ));
    assert!(
        ws.read_file("crates/04_bindings/oxidize_wasm/package.json")
            .contains("\"version\": \"0.5.2\"")
    );
    assert!(
        ws.read_file("crates/04_bindings/oxidize_py/pyproject.toml")
            .contains("version = \"0.5.2\"")
    );
    assert!(
        ws.read_file("bindings/julia/OxidizeMath.jl/Project.toml")
            .contains("version = \"0.5.2\"")
    );
    assert!(
        ws.read_file("bindings/r/oxidizemath/DESCRIPTION")
            .contains("Version: 0.5.2")
    );
    let root_readme = ws.read_file("README.md");
    assert!(root_readme.contains("version-0.5.2-blue.svg"));
    assert!(root_readme.contains("alt=\"Workspace version 0.5.2\""));
    assert!(root_readme.contains("tag = \"v0.5.2\""));
    assert!(
        ws.read_file("crates/04_bindings/oxidizemath/README.md")
            .contains("tag = \"v0.5.2\"")
    );
}

#[test]
fn test_prepare_release_escapes_prerelease_badge_and_stays_atomic_on_error() {
    let updated = update_readme_pins(
        "<img alt=\"Workspace version 0.5.0\" src=\"https://img.shields.io/badge/version-0.5.0-blue.svg\">\noxidizemath = { git = \"https://example.com/repo.git\", tag = \"v0.5.0\" }\n",
        "0.5.2-rc.1",
        true,
        "README.md",
    )
    .expect("prerelease readme update");
    assert!(updated.contains("version-0.5.2--rc.1-blue.svg"));
    assert!(updated.contains("tag = \"v0.5.2-rc.1\""));

    let ws = TempWorkspace::new("atomic_rollback");
    seed_fixture(&ws, "0.5.0");
    ws.write_file(
        "bindings/r/oxidizemath/DESCRIPTION",
        "Package: oxidizemath\n",
    );
    let err = run_prepare_release_in_dir(ws.path(), "0.5.2", false)
        .expect_err("missing Version: must fail before writing any file");
    assert!(err.contains("DESCRIPTION"));
    assert!(ws.read_file("Cargo.toml").contains("version = \"0.5.0\""));
}
