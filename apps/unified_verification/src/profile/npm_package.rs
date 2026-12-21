//! Verification gate enforcing npm `package.json` version parity and required release files
//! for `crates/04_bindings/oxidize_wasm/package.json`.

use std::fs;
use std::path::Path;

const WASM_NPM_PACKAGE_REL: &str = "crates/04_bindings/oxidize_wasm/package.json";
const REQUIRED_NPM_FILES: &[&str] = &[
    "oxidize_wasm_bg.wasm",
    "oxidize_wasm_bg.wasm.d.ts",
    "oxidize_wasm.js",
    "oxidize_wasm.d.ts",
    "README.md",
    "LICENSE",
];

/// Verifies that `crates/04_bindings/oxidize_wasm/package.json` matches `[workspace.package].version`
/// and lists all required distribution artifacts (including `LICENSE`) in `"files"`.
pub(super) fn check_wasm_npm_package_manifest(ws_root: &Path, ws_version: &str) -> bool {
    let path = ws_root.join(WASM_NPM_PACKAGE_REL);
    if !path.is_file() {
        return true;
    }
    let Ok(raw) = fs::read_to_string(&path) else {
        eprintln!("[!] Failed to read npm manifest {}", path.display());
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) else {
        eprintln!("[!] Invalid JSON in npm manifest {}", path.display());
        return false;
    };

    let mut passed = true;
    let found_version = parsed.get("version").and_then(serde_json::Value::as_str);
    if found_version != Some(ws_version) {
        eprintln!(
            "[!] npm package.json version mismatch in {}: expected \"{}\", found {:?}",
            path.display(),
            ws_version,
            found_version
        );
        passed = false;
    }

    if let Some(files_val) = parsed.get("files") {
        let Some(arr) = files_val.as_array() else {
            eprintln!(
                "[!] npm package.json in {} must declare \"files\" as a JSON array",
                path.display()
            );
            return false;
        };
        let entries: Vec<&str> = arr.iter().filter_map(serde_json::Value::as_str).collect();
        for required in REQUIRED_NPM_FILES {
            if !entries.contains(required) {
                eprintln!(
                    "[!] npm package.json in {} is missing required files entry \"{}\"",
                    path.display(),
                    required
                );
                passed = false;
            }
        }
    }

    passed
}

#[cfg(test)]
mod tests {
    use super::check_wasm_npm_package_manifest;
    use crate::utils::test_utils::TempTestDir;
    use std::fs;

    fn write_pkg(root: &TempTestDir, body: &str) {
        let dir = root.join("crates/04_bindings/oxidize_wasm");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("package.json"), body).unwrap();
    }

    #[test]
    fn wasm_npm_package_parity_passes_when_synced_and_license_included() {
        let dir = TempTestDir::new("unified_verification_npm_pkg_ok");
        write_pkg(
            &dir,
            r#"{
                "name": "@oxidizemath/wasm",
                "version": "0.5.0",
                "files": [
                    "oxidize_wasm_bg.wasm",
                    "oxidize_wasm_bg.wasm.d.ts",
                    "oxidize_wasm.js",
                    "oxidize_wasm.d.ts",
                    "README.md",
                    "LICENSE"
                ]
            }"#,
        );
        assert!(check_wasm_npm_package_manifest(&dir, "0.5.0"));
    }

    #[test]
    fn wasm_npm_package_parity_rejects_version_drift_and_missing_license() {
        let dir = TempTestDir::new("unified_verification_npm_pkg_fail");
        write_pkg(
            &dir,
            r#"{
                "name": "@oxidizemath/wasm",
                "version": "0.4.0",
                "files": [
                    "oxidize_wasm_bg.wasm",
                    "oxidize_wasm_bg.wasm.d.ts",
                    "oxidize_wasm.js",
                    "oxidize_wasm.d.ts",
                    "README.md",
                    "LICENSE"
                ]
            }"#,
        );
        assert!(!check_wasm_npm_package_manifest(&dir, "0.5.0"));

        write_pkg(
            &dir,
            r#"{
                "name": "@oxidizemath/wasm",
                "version": "0.5.0",
                "files": [
                    "oxidize_wasm_bg.wasm",
                    "oxidize_wasm_bg.wasm.d.ts",
                    "oxidize_wasm.js",
                    "oxidize_wasm.d.ts",
                    "README.md"
                ]
            }"#,
        );
        assert!(!check_wasm_npm_package_manifest(&dir, "0.5.0"));
    }
}
