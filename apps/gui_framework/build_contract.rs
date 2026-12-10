//! Build-time validation and Rust/JS code generation from `web_shell_contract.json`.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::build_stage::write_if_changed;
use serde_json::Value;
use std::collections::HashSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

const CONTRACT_JSON_FILE: &str = "../math_explorer_gui/web_shell_contract.json";
const CONTRACT_RS_FILE: &str = "web_shell_contract.rs";
const CONTRACT_JS_FILE: &str = "shell_contract_data.js";
const DIGEST_FILES_TXT: &str = "shell_digest_files.txt";

const REQUIRED_CATEGORIES: &[&str] = &[
    "network",
    "compile",
    "runtime",
    "isolation",
    "timeout",
    "webgl",
];

fn req_obj<'a>(parent: &'a Value, key: &str) -> &'a serde_json::Map<String, Value> {
    parent
        .get(key)
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{CONTRACT_JSON_FILE}: missing object field '{key}'"))
}

fn req_str<'a>(parent: &'a Value, key: &str) -> &'a str {
    parent
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| panic!("{CONTRACT_JSON_FILE}: missing non-empty string '{key}'"))
}

fn req_str_array<'a>(parent: &'a Value, key: &str) -> Vec<&'a str> {
    let arr = parent
        .get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{CONTRACT_JSON_FILE}: missing array field '{key}'"));
    arr.iter()
        .map(|v| {
            v.as_str().filter(|s| !s.is_empty()).unwrap_or_else(|| {
                panic!("{CONTRACT_JSON_FILE}: empty or non-string entry in '{key}'")
            })
        })
        .collect()
}

fn validate_contract(root: &Value) {
    let default_cat = req_str(root, "default_category");
    assert_eq!(
        default_cat, "network",
        "{CONTRACT_JSON_FILE}: default_category must be 'network'"
    );
    let categories = req_obj(root, "error_categories");
    for &cat in REQUIRED_CATEGORIES {
        let entry = categories
            .get(cat)
            .unwrap_or_else(|| panic!("{CONTRACT_JSON_FILE}: missing error category '{cat}'"));
        let _ = req_str(entry, "title");
        let _ = req_str(entry, "message");
        let _ = req_str(entry, "heading");
        let _ = req_str(entry, "alert");
        assert!(
            entry.get("steps").and_then(Value::as_array).is_some(),
            "{CONTRACT_JSON_FILE}: category '{cat}' must define 'steps' array"
        );
    }
    let traps = req_str_array(root, "runtime_trap_tokens");
    assert_eq!(
        traps.len(),
        14,
        "{CONTRACT_JSON_FILE}: runtime_trap_tokens must define exactly 14 trap branches"
    );
    for token in traps {
        assert_eq!(
            token,
            token.to_ascii_lowercase(),
            "{CONTRACT_JSON_FILE}: runtime trap token '{token}' must be lowercase"
        );
    }
    let _ = req_obj(root, "dom_ids");
    let _ = req_obj(root, "storage_keys");
    let _ = req_obj(root, "themes");
    let _ = req_obj(root, "globals");
    validate_shell_paths(root);
}

fn verify_shell_source_exists(raw_path: &str, key: &str) {
    let rel = raw_path.strip_prefix("./").unwrap_or(raw_path);
    if matches!(
        rel,
        "" | "shell_contract_data.js" | "math_explorer_gui.js" | "math_explorer_gui_bg.wasm"
    ) {
        return;
    }
    let gui_dir = Path::new(CONTRACT_JSON_FILE)
        .parent()
        .unwrap_or_else(|| Path::new("../math_explorer_gui"));
    let exists = if rel == "favicon.ico" {
        gui_dir.join("icons/icon.ico").is_file()
    } else {
        gui_dir.join(rel).is_file() || gui_dir.join("icons").join(rel).is_file()
    };
    assert!(
        exists,
        "{CONTRACT_JSON_FILE}: shell_paths.{key} references missing source file '{raw_path}'"
    );
}

fn validate_shell_paths(root: &Value) {
    let shell_paths = root
        .get("shell_paths")
        .filter(|v| v.is_object())
        .unwrap_or_else(|| panic!("{CONTRACT_JSON_FILE}: missing object field 'shell_paths'"));
    let _ = req_str(shell_paths, "sw_cache_prefix");

    for (key, require_dot_slash) in [
        ("stylesheets", false),
        ("deferred_scripts", false),
        ("module_scripts", false),
        ("startup_assets", false),
        ("core_sw_paths", true),
        ("optional_sw_paths", true),
    ] {
        let entries = req_str_array(shell_paths, key);
        assert!(
            !entries.is_empty(),
            "{CONTRACT_JSON_FILE}: shell_paths.{key} must not be empty"
        );
        let mut seen = HashSet::new();
        for entry in entries {
            assert!(
                seen.insert(entry),
                "{CONTRACT_JSON_FILE}: duplicate entry '{entry}' in shell_paths.{key}"
            );
            if require_dot_slash {
                assert!(
                    entry.starts_with("./"),
                    "{CONTRACT_JSON_FILE}: shell_paths.{key} entry '{entry}' must start with './'"
                );
            }
            verify_shell_source_exists(entry, key);
        }
    }
}

fn push_str_const(out: &mut String, cfg_attr: Option<&str>, name: &str, value: &str) {
    if let Some(attr) = cfg_attr {
        let _ = writeln!(out, "{attr}");
    }
    let _ = writeln!(out, "/// Generated web shell contract constant `{name}`.");
    let _ = writeln!(out, "pub const {name}: &str = {value:?};");
}

fn push_str_slice_const(out: &mut String, cfg_attr: Option<&str>, name: &str, values: &[&str]) {
    if let Some(attr) = cfg_attr {
        let _ = writeln!(out, "{attr}");
    }
    let _ = writeln!(
        out,
        "/// Generated web shell contract constant slice `{name}`."
    );
    let _ = writeln!(out, "pub const {name}: &[&str] = &[");
    for v in values {
        let _ = writeln!(out, "    {v:?},");
    }
    let _ = writeln!(out, "];");
}

fn emit_theme_and_trap_consts(out: &mut String, root: &Value) {
    let traps = req_str_array(root, "runtime_trap_tokens");
    push_str_slice_const(
        out,
        Some("#[cfg(any(target_arch = \"wasm32\", test, feature = \"test-support\"))]"),
        "RUNTIME_TRAP_TOKENS",
        &traps,
    );

    let themes = root.get("themes").expect("themes");
    for (prefix, key) in [
        ("THEME_DARK", "dark"),
        ("THEME_LIGHT", "light"),
        ("THEME_HIGH_CONTRAST", "high_contrast"),
        ("THEME_HIGH_CONTRAST_LIGHT", "high_contrast_light"),
    ] {
        let t = themes.get(key).expect("theme entry");
        push_str_const(
            out,
            None,
            &format!("{prefix}_DATA_THEME"),
            req_str(t, "data_theme"),
        );
        push_str_const(
            out,
            None,
            &format!("{prefix}_COLOR_SCHEME"),
            req_str(t, "color_scheme"),
        );
        push_str_const(
            out,
            None,
            &format!("{prefix}_COLOR_HEX"),
            req_str(t, "theme_color"),
        );
    }
}

fn emit_dom_id_consts(out: &mut String, root: &Value) {
    const WASM_ONLY: Option<&str> = Some("#[cfg(target_arch = \"wasm32\")]");
    const WASM_OR_TEST: Option<&str> =
        Some("#[cfg(any(target_arch = \"wasm32\", test, feature = \"test-support\"))]");

    let dom = root.get("dom_ids").expect("dom_ids");
    for (const_name, field) in [
        ("DOM_ID_CANVAS", "canvas"),
        ("DOM_ID_LOADING_INDICATOR", "loading_indicator"),
        ("DOM_ID_ERROR_CONTAINER", "error_container"),
        ("DOM_ID_ERROR_TITLE", "error_title"),
        ("DOM_ID_ERROR_MESSAGE", "error_message"),
        ("DOM_ID_ERROR_RECOVERY_HEADING", "error_recovery_heading"),
        ("DOM_ID_ERROR_RECOVERY_LIST", "error_recovery_list"),
        ("DOM_ID_ERROR_DETAILS", "error_details"),
        ("DOM_ID_RELOAD_BUTTON", "reload_button"),
        (
            "DOM_ID_DOWNLOAD_WORKSPACE_BUTTON",
            "download_workspace_button",
        ),
        ("DOM_ID_WEBGL_RECOVERY_OVERLAY", "webgl_recovery_overlay"),
        (
            "DOM_ID_WEBGL_RECOVERY_RELOAD_BUTTON",
            "webgl_recovery_reload_button",
        ),
        (
            "DOM_ID_WEBGL_RECOVERY_DOWNLOAD_BUTTON",
            "webgl_recovery_download_button",
        ),
    ] {
        push_str_const(out, WASM_ONLY, const_name, req_str(dom, field));
    }
    for (const_name, field) in [
        ("DOM_ID_CANVAS_HOST", "canvas_host"),
        ("DOM_ID_ARIA_LIVE_POLITE", "aria_live_polite"),
        ("DOM_ID_ARIA_LIVE_POLITE_SLOT_0", "aria_live_polite_slot_0"),
        ("DOM_ID_ARIA_LIVE_POLITE_SLOT_1", "aria_live_polite_slot_1"),
        ("DOM_ID_ARIA_LIVE_ASSERTIVE", "aria_live_assertive"),
        (
            "DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_0",
            "aria_live_assertive_slot_0",
        ),
        (
            "DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_1",
            "aria_live_assertive_slot_1",
        ),
    ] {
        push_str_const(out, WASM_OR_TEST, const_name, req_str(dom, field));
    }
}

fn emit_storage_global_and_status_consts(out: &mut String, root: &Value) {
    const WASM_ONLY: Option<&str> = Some("#[cfg(target_arch = \"wasm32\")]");
    const WASM_OR_TEST: Option<&str> =
        Some("#[cfg(any(target_arch = \"wasm32\", test, feature = \"test-support\"))]");
    const TEST_ONLY: Option<&str> = Some("#[cfg(any(test, feature = \"test-support\"))]");

    let storage = root.get("storage_keys").expect("storage_keys");
    push_str_const(
        out,
        WASM_ONLY,
        "STORAGE_KEY_BOOT_SENTINEL",
        req_str(storage, "boot_sentinel"),
    );

    let globals = root.get("globals").expect("globals");
    for (const_name, field, cfg) in [
        ("GLOBAL_BOOT_API", "boot", WASM_OR_TEST),
        ("GLOBAL_WASM_BINDINGS", "wasm_bindings", WASM_OR_TEST),
        ("GLOBAL_CONTRACT", "contract", TEST_ONLY),
        ("GLOBAL_SHELL", "shell", TEST_ONLY),
        ("GLOBAL_ERRORS", "errors", TEST_ONLY),
        ("GLOBAL_RECOVERY_UI", "recovery_ui", TEST_ONLY),
        ("GLOBAL_BOOTSTRAP_FALLBACK", "bootstrap_fallback", TEST_ONLY),
        ("GLOBAL_BOOTSTRAP_STREAM", "bootstrap_stream", TEST_ONLY),
    ] {
        push_str_const(out, cfg, const_name, req_str(globals, field));
    }

    let webgl_msgs = root
        .get("webgl_status_messages")
        .expect("webgl_status_messages");
    push_str_const(
        out,
        WASM_ONLY,
        "WEBGL_LOSS_STATUS_MSG",
        req_str(webgl_msgs, "loss"),
    );
    push_str_const(
        out,
        WASM_ONLY,
        "WEBGL_RESTORED_STATUS_MSG",
        req_str(webgl_msgs, "restored"),
    );
}

fn emit_shell_path_consts(out: &mut String, root: &Value) {
    const TEST_ONLY: Option<&str> = Some("#[cfg(any(test, feature = \"test-support\"))]");
    let shell_paths = root.get("shell_paths").expect("shell_paths");
    for (const_name, key) in [
        ("SHELL_STYLESHEETS", "stylesheets"),
        ("SHELL_DEFERRED_SCRIPTS", "deferred_scripts"),
        ("SHELL_MODULE_SCRIPTS", "module_scripts"),
        ("SHELL_STARTUP_ASSETS", "startup_assets"),
        ("SHELL_CORE_SW_PATHS", "core_sw_paths"),
        ("SHELL_OPTIONAL_SW_PATHS", "optional_sw_paths"),
    ] {
        let entries = req_str_array(shell_paths, key);
        push_str_slice_const(out, TEST_ONLY, const_name, &entries);
    }
    push_str_const(
        out,
        TEST_ONLY,
        "SHELL_SW_CACHE_PREFIX",
        req_str(shell_paths, "sw_cache_prefix"),
    );
}

fn emit_category_copy_consts(out: &mut String, root: &Value) {
    const WASM_ONLY: Option<&str> = Some("#[cfg(target_arch = \"wasm32\")]");
    let categories = root.get("error_categories").expect("error_categories");
    for (prefix, key) in [("ERROR_WEBGL", "webgl"), ("ERROR_RUNTIME", "runtime")] {
        let entry = categories.get(key).expect("category");
        push_str_const(out, WASM_ONLY, &format!("{prefix}_CATEGORY"), key);
        push_str_const(
            out,
            WASM_ONLY,
            &format!("{prefix}_TITLE"),
            req_str(entry, "title"),
        );
        push_str_const(
            out,
            WASM_ONLY,
            &format!("{prefix}_MESSAGE"),
            req_str(entry, "message"),
        );
        push_str_const(
            out,
            WASM_ONLY,
            &format!("{prefix}_HEADING"),
            req_str(entry, "heading"),
        );
        push_str_const(
            out,
            WASM_ONLY,
            &format!("{prefix}_ALERT"),
            req_str(entry, "alert"),
        );
        let steps: Vec<&str> = entry
            .get("steps")
            .and_then(Value::as_array)
            .expect("steps")
            .iter()
            .map(|v| v.as_str().expect("step string"))
            .collect();
        push_str_slice_const(out, WASM_ONLY, &format!("{prefix}_STEPS"), &steps);
    }
}

fn generate_rust_module(root: &Value) -> String {
    let mut out = String::from(
        "// Auto-generated from apps/math_explorer_gui/web_shell_contract.json by build_contract.rs.\n",
    );
    emit_theme_and_trap_consts(&mut out, root);
    emit_dom_id_consts(&mut out, root);
    emit_storage_global_and_status_consts(&mut out, root);
    emit_shell_path_consts(&mut out, root);
    emit_category_copy_consts(&mut out, root);
    out
}

fn generate_js_contract_script(root: &Value) -> String {
    let compact_json =
        serde_json::to_string(root).expect("Failed to serialize validated web_shell_contract.json");
    format!(
        "// Auto-generated from apps/math_explorer_gui/web_shell_contract.json by build_contract.rs.\n\
         'use strict';\n\
         globalThis.__mathExplorerContract = Object.freeze({compact_json});\n"
    )
}

fn generate_shell_digest_files(root: &Value) -> String {
    let shell_paths = root.get("shell_paths").expect("shell_paths");
    let mut out = String::new();
    for entry in req_str_array(shell_paths, "core_sw_paths") {
        let rel = entry.strip_prefix("./").unwrap_or(entry);
        if !rel.is_empty() && rel != "sw.js" {
            let _ = writeln!(out, "{rel}");
        }
    }
    for entry in req_str_array(shell_paths, "optional_sw_paths") {
        let rel = entry.strip_prefix("./").unwrap_or(entry);
        if !rel.is_empty() {
            let _ = writeln!(out, "{rel}");
        }
    }
    out
}

fn mirror_artifact_to_target_dirs(
    out_dir: &Path,
    rel_ws_root: &Path,
    filename: &str,
    bytes: &[u8],
) {
    if let Some(profile_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
        .and_then(Path::parent)
    {
        write_if_changed(&profile_dir.join(filename), bytes);
        if let Some(parent_target) = profile_dir.parent() {
            write_if_changed(&parent_target.join(filename), bytes);
        }
    }
    let ws_target = rel_ws_root.join("target");
    if let Some(custom_target) = env::var_os("CARGO_TARGET_DIR") {
        let target_path = PathBuf::from(custom_target);
        if target_path.is_dir() {
            write_if_changed(&target_path.join(filename), bytes);
        }
    } else if ws_target.is_dir() {
        write_if_changed(&ws_target.join(filename), bytes);
    }
}

/// Validates `web_shell_contract.json`, emits `OUT_DIR/web_shell_contract.rs`,
/// and stages `shell_contract_data.js` and `shell_digest_files.txt` into
/// `OUT_DIR` and Cargo target directories.
pub fn stage_web_shell_contract(out_dir: &Path, rel_ws_root: &Path) {
    println!("cargo:rerun-if-changed=build_contract.rs");
    println!("cargo:rerun-if-changed={CONTRACT_JSON_FILE}");

    let raw = fs::read_to_string(CONTRACT_JSON_FILE)
        .unwrap_or_else(|e| panic!("Failed to read {CONTRACT_JSON_FILE}: {e}"));
    let root: Value = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("Failed to parse {CONTRACT_JSON_FILE}: {e}"));
    validate_contract(&root);

    let rust_src = generate_rust_module(&root);
    write_if_changed(&out_dir.join(CONTRACT_RS_FILE), rust_src.as_bytes());

    let js_src = generate_js_contract_script(&root);
    write_if_changed(&out_dir.join(CONTRACT_JS_FILE), js_src.as_bytes());
    mirror_artifact_to_target_dirs(out_dir, rel_ws_root, CONTRACT_JS_FILE, js_src.as_bytes());

    let digest_files = generate_shell_digest_files(&root);
    write_if_changed(&out_dir.join(DIGEST_FILES_TXT), digest_files.as_bytes());
    mirror_artifact_to_target_dirs(
        out_dir,
        rel_ws_root,
        DIGEST_FILES_TXT,
        digest_files.as_bytes(),
    );
}
