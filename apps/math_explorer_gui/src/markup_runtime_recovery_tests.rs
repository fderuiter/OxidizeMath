#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::web_shell_contract as contract;
use std::fs;
use std::path::Path;

const INDEX_HTML: &str = include_str!("../index.html");
const SHELL_RECOVERY_CSS: &str = include_str!("../shell_recovery.css");
const SHELL_STORAGE_JS: &str = include_str!("../shell_storage.js");
const RELOAD_JS: &str = include_str!("../reload.js");
const BOOTSTRAP_JS: &str = include_str!("../bootstrap.js");
const SW_JS: &str = include_str!("../sw.js");
const MAIN_RS: &str = concat!(
    include_str!("main.rs"),
    "\n",
    include_str!("wasm_startup.rs")
);
const WEBGL_RECOVERY_RS: &str = concat!(
    include_str!("webgl_recovery.rs"),
    "\n",
    include_str!("webgl_recovery/bridge.rs")
);

#[test]
fn test_all_web_shell_html_css_and_js_files_stay_within_500_lines() {
    let gui_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut checked = 0usize;
    for raw_path in contract::SHELL_CORE_SW_PATHS {
        let rel = raw_path.strip_prefix("./").unwrap_or(raw_path);
        if rel.is_empty() || rel == "shell_contract_data.js" {
            continue;
        }
        let content = fs::read_to_string(gui_dir.join(rel))
            .unwrap_or_else(|e| panic!("failed to read web shell source {rel}: {e}"));
        let lines = content.lines().count();
        assert!(
            lines <= 500,
            "{rel} must not exceed 500 lines, found {lines}"
        );
        checked += 1;
    }
    assert!(
        checked >= 14,
        "expected at least 14 web shell source files in SHELL_CORE_SW_PATHS, checked {checked}"
    );
}

#[test]
fn test_index_html_declares_all_modular_deferred_scripts_in_dependency_order() {
    let mut ordered_tags: Vec<String> = contract::SHELL_DEFERRED_SCRIPTS
        .iter()
        .map(|s| format!("<script src=\"{s}\" defer></script>"))
        .collect();
    for s in contract::SHELL_MODULE_SCRIPTS {
        ordered_tags.push(format!(
            "<script type=\"module\" src=\"{s}\" defer></script>"
        ));
    }

    let mut prev_pos = 0;
    for tag in &ordered_tags {
        let pos = INDEX_HTML
            .find(tag.as_str())
            .unwrap_or_else(|| panic!("index.html must declare {tag}"));
        assert!(
            pos > prev_pos,
            "Deferred startup script {tag} must appear in dependency order"
        );
        prev_pos = pos;
    }
}

#[test]
fn test_sw_js_and_trunk_copy_stage_all_shell_assets() {
    assert!(contract::SHELL_CORE_SW_PATHS.len() >= 16);
    assert!(contract::SHELL_OPTIONAL_SW_PATHS.len() >= 10);
    assert!(!contract::SHELL_STARTUP_ASSETS.is_empty());
    assert_eq!(contract::SHELL_SW_CACHE_PREFIX, "math-explorer-shell-");

    for raw_path in contract::SHELL_CORE_SW_PATHS {
        let rel = raw_path.strip_prefix("./").unwrap_or(raw_path);
        if matches!(rel, "" | "index.html" | "shell_contract_data.js") {
            continue;
        }
        let copy_link = format!("<link data-trunk rel=\"copy-file\" href=\"{rel}\"/>");
        assert!(
            INDEX_HTML.contains(&copy_link),
            "index.html must stage {rel} via {copy_link}"
        );
    }

    for raw_path in contract::SHELL_OPTIONAL_SW_PATHS {
        let rel = raw_path.strip_prefix("./").unwrap_or(raw_path);
        let href = match rel {
            "site.webmanifest" => "site.webmanifest".to_string(),
            "favicon.ico" => "icons/icon.ico".to_string(),
            other => format!("icons/{other}"),
        };
        let copy_link = format!("<link data-trunk rel=\"copy-file\" href=\"{href}\"/>");
        assert!(
            INDEX_HTML.contains(&copy_link),
            "index.html must stage optional shell asset {rel} via {copy_link}"
        );
    }

    for required_sw_line in [
        "importScripts('./shell_contract_data.js');",
        "self.__mathExplorerContract.shell_paths",
        "SHELL_PATHS.core_sw_paths",
        "SHELL_PATHS.optional_sw_paths",
        "SHELL_PATHS.sw_cache_prefix",
    ] {
        assert!(
            SW_JS.contains(required_sw_line),
            "sw.js must derive precache manifest from contract via {required_sw_line}"
        );
    }

    let host_attr = format!("id=\"{}\"", contract::DOM_ID_CANVAS_HOST);
    assert!(
        INDEX_HTML.contains(&host_attr),
        "index.html must define {host_attr}"
    );
    for global_name in [
        contract::GLOBAL_BOOT_API,
        contract::GLOBAL_WASM_BINDINGS,
        contract::GLOBAL_CONTRACT,
        contract::GLOBAL_SHELL,
        contract::GLOBAL_ERRORS,
        contract::GLOBAL_RECOVERY_UI,
        contract::GLOBAL_BOOTSTRAP_FALLBACK,
        contract::GLOBAL_BOOTSTRAP_STREAM,
    ] {
        assert!(!global_name.is_empty(), "contract global must be non-empty");
    }
}

#[test]
fn test_runtime_error_category_and_persistent_postboot_listeners() {
    assert!(
        SHELL_RECOVERY_CSS
            .contains("#error_container[data-error-category=\"runtime\"] #error_recovery_steps"),
        "shell_recovery.css must display #error_recovery_steps for data-error-category=\"runtime\""
    );
    assert!(
        INDEX_HTML.contains("id=\"reset_workspace_button\""),
        "index.html must provide #reset_workspace_button on #error_container"
    );

    for contract in [
        "recordFatalPanic",
        "inspectPanicSummary",
        "onRuntimeFailure",
        "markFirstFrameRendered",
        "window.addEventListener('error', handleCaptureWindowError, true)",
        "window.addEventListener('unhandledrejection'",
    ] {
        assert!(
            RELOAD_JS.contains(contract),
            "reload.js must bridge panics and keep post-boot listeners active via {contract}"
        );
    }
    assert!(
        !RELOAD_JS.contains("if (!isBootPending() && resolvedCategory !== 'webgl')"),
        "reload.js must not drop post-boot runtime errors after startup completes"
    );
}

#[test]
fn test_boot_sentinel_quarantine_and_safe_mode_banner_contracts() {
    let contract: serde_json::Value =
        serde_json::from_str(include_str!("../web_shell_contract.json"))
            .expect("web_shell_contract.json must be valid JSON");
    let dom_ids = contract["dom_ids"]
        .as_object()
        .expect("dom_ids must be a JSON object");

    for key in [
        "safe_mode_banner",
        "safe_mode_heading",
        "safe_mode_message",
        "safe_mode_download_button",
        "safe_mode_reset_button",
        "safe_mode_dismiss_button",
    ] {
        let id = dom_ids[key]
            .as_str()
            .unwrap_or_else(|| panic!("dom_ids.{key} must be a string"));
        let attr = format!("id=\"{id}\"");
        assert!(
            INDEX_HTML.contains(&attr),
            "index.html must include non-blocking Safe Mode banner element {attr}"
        );
    }

    assert!(
        BOOTSTRAP_JS.contains("armWasmBootSentinel(boot)"),
        "bootstrap.js must arm the boot sentinel right before WebAssembly instantiation"
    );
    assert!(
        MAIN_RS.contains("notify_first_interactive_frame_rendered")
            && WEBGL_RECOVERY_RS.contains("inspectPanicSummary")
            && WEBGL_RECOVERY_RS.contains("onRuntimeFailure"),
        "main.rs and webgl_recovery.rs must wire first-frame sentinel clear and WebRunner crash inspection"
    );
}

#[test]
fn test_safe_mode_banner_uses_dedicated_quarantine_reader_while_reload_preserves_resolve_order() {
    assert!(
        SHELL_STORAGE_JS.contains("function readQuarantinedWorkspace()"),
        "shell_storage.js must define a dedicated readQuarantinedWorkspace helper"
    );

    let bind_start = SHELL_STORAGE_JS
        .find("function bindSafeModeBannerControls(")
        .expect("bindSafeModeBannerControls must exist in shell_storage.js");
    let sync_start = SHELL_STORAGE_JS
        .find("function syncSafeModeBanner(")
        .expect("syncSafeModeBanner must exist in shell_storage.js");
    let sw_start = SHELL_STORAGE_JS
        .find("function registerAppShellServiceWorker(")
        .expect("registerAppShellServiceWorker must exist in shell_storage.js");

    let bind_body = &SHELL_STORAGE_JS[bind_start..sync_start];
    let sync_body = &SHELL_STORAGE_JS[sync_start..sw_start];

    assert!(
        bind_body.contains("readQuarantinedWorkspace()")
            && !bind_body.contains("resolveStoredWorkspace("),
        "bindSafeModeBannerControls must export directly from readQuarantinedWorkspace()"
    );
    assert!(
        sync_body.contains("readQuarantinedWorkspace()")
            && !sync_body.contains("resolveStoredWorkspace("),
        "syncSafeModeBanner must gate button visibility via readQuarantinedWorkspace()"
    );
    assert!(
        SHELL_STORAGE_JS.contains("function resolveStoredWorkspace(inMemoryEnvelope)")
            && RELOAD_JS.contains("shell.resolveStoredWorkspace(savedWorkspaceEnvelope)"),
        "reload.js crash error boundary must continue using resolveStoredWorkspace(savedWorkspaceEnvelope)"
    );
}
