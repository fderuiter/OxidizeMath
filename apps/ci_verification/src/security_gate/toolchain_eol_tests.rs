use super::toolchain_eol::check_toolchain_eol_on_date;
use crate::config::ToolchainEolConfig;
use crate::date::SimpleDate;
use crate::test_utils::TempTestDir;
use std::collections::BTreeMap;
use std::fs;

fn sample_policy() -> ToolchainEolConfig {
    let mut eol_dates = BTreeMap::new();
    eol_dates.insert("python:3.10".to_string(), "2026-10-31".to_string());
    eol_dates.insert("python:3.11".to_string(), "2027-10-31".to_string());
    eol_dates.insert("python:3.12".to_string(), "2028-10-31".to_string());
    eol_dates.insert("node:20".to_string(), "2026-04-30".to_string());
    eol_dates.insert("node:22".to_string(), "2027-04-30".to_string());
    ToolchainEolConfig {
        min_rust: Some("1.90.0".to_string()),
        min_lean: Some("4.14.0".to_string()),
        min_python: Some("3.11".to_string()),
        min_node: Some("22.0.0".to_string()),
        eol_dates,
    }
}

fn write_valid_fixture(root: &TempTestDir) {
    fs::create_dir_all(root.join("proofs")).unwrap();
    fs::create_dir_all(root.join("crates/04_bindings/oxidize_py")).unwrap();
    fs::create_dir_all(root.join("crates/04_bindings/oxidize_wasm")).unwrap();
    fs::create_dir_all(root.join(".github/workflows")).unwrap();

    fs::write(
        root.join("rust-toolchain.toml"),
        "[toolchain]\nchannel = \"1.99.1\"\n",
    )
    .unwrap();
    fs::write(
        root.join("proofs/lean-toolchain"),
        "leanprover/lean4:v4.14.0\n",
    )
    .unwrap();
    fs::write(
        root.join("crates/04_bindings/oxidize_py/pyproject.toml"),
        "[project]\nname = \"oxidize-py\"\nrequires-python = \">=3.11\"\nclassifiers = [\n  \"Programming Language :: Python :: 3.11\",\n  \"Programming Language :: Python :: 3.12\",\n]\n",
    )
    .unwrap();
    fs::write(
        root.join("crates/04_bindings/oxidize_wasm/package.json"),
        "{\n  \"name\": \"@oxidizemath/wasm\",\n  \"engines\": { \"node\": \">=22.0.0\" }\n}\n",
    )
    .unwrap();
    fs::write(
        root.join(".github/workflows/ci-wasm.yml"),
        "name: WASM\non: workflow_call\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0\n        with:\n          python-version: \"3.12\"\n      - uses: actions/setup-node@249970729cb0ef3589644e2896645e5dc5ba9c38\n        with:\n          node-version: \"22\"\n",
    )
    .unwrap();
}

#[test]
fn test_toolchain_eol_passes_valid_workspace_and_rejects_eol_versions() {
    let temp = TempTestDir::new("toolchain_eol_gate");
    write_valid_fixture(&temp);
    let policy = sample_policy();
    let today = SimpleDate {
        year: 2026,
        month: 12,
        day: 18,
    };

    let checked = check_toolchain_eol_on_date(&temp, &policy, today).expect("valid fixture");
    assert_eq!(checked, 6);

    // EOL Python 3.10 classifier must fail closed.
    fs::write(
        temp.join("crates/04_bindings/oxidize_py/pyproject.toml"),
        "[project]\nname = \"oxidize-py\"\nrequires-python = \">=3.10\"\nclassifiers = [\n  \"Programming Language :: Python :: 3.10\",\n]\n",
    )
    .unwrap();
    let errs = check_toolchain_eol_on_date(&temp, &policy, today).unwrap_err();
    assert!(
        errs.iter()
            .any(|e| e.contains("python") && e.contains("3.10")),
        "Expected Python 3.10 EOL error, got: {errs:?}"
    );

    // Restore pyproject.toml and test EOL Node 20 workflow pin.
    write_valid_fixture(&temp);
    fs::write(
        temp.join(".github/workflows/ci-wasm.yml"),
        "name: WASM\non: workflow_call\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/setup-node@249970729cb0ef3589644e2896645e5dc5ba9c38\n        with:\n          node-version: \"20\"\n",
    )
    .unwrap();
    let errs = check_toolchain_eol_on_date(&temp, &policy, today).unwrap_err();
    assert!(
        errs.iter().any(|e| e.contains("node") && e.contains("20")),
        "Expected Node 20 EOL error, got: {errs:?}"
    );
}
