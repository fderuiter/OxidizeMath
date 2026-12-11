//! Build-time generated artifact paths and contents exposed to downstream test suites.

/// Cargo `OUT_DIR` used when compiling `gui_framework`.
pub const OUT_DIR: &str = env!("OUT_DIR");

/// Precomputed `traceability_manifest.json` emitted by `gui_framework/build.rs`.
pub const TRACEABILITY_MANIFEST_JSON: &str =
    include_str!(concat!(env!("OUT_DIR"), "/traceability_manifest.json"));

/// Absolute path to `shell_contract_data.js` emitted by `gui_framework/build.rs`.
pub const SHELL_CONTRACT_DATA_JS_PATH: &str = concat!(env!("OUT_DIR"), "/shell_contract_data.js");

/// Absolute path to `shell_digest_files.txt` emitted by `gui_framework/build.rs`.
pub const SHELL_DIGEST_FILES_TXT_PATH: &str = concat!(env!("OUT_DIR"), "/shell_digest_files.txt");
