#![cfg_attr(any(), verified(opt_out = "tests"))]

const INDEX_HTML: &str = include_str!("../index.html");
const SHELL_THEMES_CSS: &str = include_str!("../shell_themes.css");
const SHELL_BASE_CSS: &str = include_str!("../shell_base.css");
const SHELL_RECOVERY_CSS: &str = include_str!("../shell_recovery.css");
const SHELL_A11Y_CSS: &str = include_str!("../shell_a11y.css");
const SHELL_STORAGE_JS: &str = include_str!("../shell_storage.js");
const ERROR_CATALOG_JS: &str = include_str!("../error_catalog.js");
const WEBGL_RECOVERY_UI_JS: &str = include_str!("../webgl_recovery_ui.js");
const RELOAD_JS: &str = include_str!("../reload.js");
const BOOTSTRAP_FALLBACK_JS: &str = include_str!("../bootstrap_fallback.js");
const BOOTSTRAP_STREAM_JS: &str = include_str!("../bootstrap_stream.js");
const BOOTSTRAP_JS: &str = include_str!("../bootstrap.js");
const INITIALIZER_JS: &str = include_str!("../initializer.js");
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
    for (name, content) in [
        ("index.html", INDEX_HTML),
        ("shell_themes.css", SHELL_THEMES_CSS),
        ("shell_base.css", SHELL_BASE_CSS),
        ("shell_recovery.css", SHELL_RECOVERY_CSS),
        ("shell_a11y.css", SHELL_A11Y_CSS),
        ("shell_storage.js", SHELL_STORAGE_JS),
        ("error_catalog.js", ERROR_CATALOG_JS),
        ("webgl_recovery_ui.js", WEBGL_RECOVERY_UI_JS),
        ("reload.js", RELOAD_JS),
        ("bootstrap_fallback.js", BOOTSTRAP_FALLBACK_JS),
        ("bootstrap_stream.js", BOOTSTRAP_STREAM_JS),
        ("bootstrap.js", BOOTSTRAP_JS),
        ("initializer.js", INITIALIZER_JS),
        ("sw.js", SW_JS),
    ] {
        let lines = content.lines().count();
        assert!(
            lines <= 500,
            "{name} must not exceed 500 lines, found {lines}"
        );
    }
}

#[test]
fn test_index_html_declares_all_modular_deferred_scripts_in_dependency_order() {
    let ordered_scripts = [
        "<script src=\"shell_contract_data.js\" defer></script>",
        "<script src=\"shell_storage.js\" defer></script>",
        "<script src=\"error_catalog.js\" defer></script>",
        "<script src=\"webgl_recovery_ui.js\" defer></script>",
        "<script src=\"reload.js\" defer></script>",
        "<script src=\"bootstrap_fallback.js\" defer></script>",
        "<script src=\"bootstrap_stream.js\" defer></script>",
        "<script type=\"module\" src=\"bootstrap.js\" defer></script>",
    ];

    let mut prev_pos = 0;
    for tag in ordered_scripts {
        let pos = INDEX_HTML
            .find(tag)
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
    for copy_asset in [
        "shell_themes.css",
        "shell_base.css",
        "shell_recovery.css",
        "shell_a11y.css",
        "shell_storage.js",
        "error_catalog.js",
        "webgl_recovery_ui.js",
        "reload.js",
        "bootstrap_fallback.js",
        "bootstrap_stream.js",
        "bootstrap.js",
        "initializer.js",
        "sw.js",
    ] {
        let copy_link = format!("<link data-trunk rel=\"copy-file\" href=\"{copy_asset}\"/>");
        assert!(
            INDEX_HTML.contains(&copy_link),
            "index.html must stage {copy_asset} via {copy_link}"
        );
    }

    for sw_entry in [
        "'./shell_themes.css'",
        "'./shell_base.css'",
        "'./shell_recovery.css'",
        "'./shell_a11y.css'",
        "'./shell_contract_data.js'",
        "'./shell_storage.js'",
        "'./error_catalog.js'",
        "'./webgl_recovery_ui.js'",
        "'./reload.js'",
        "'./bootstrap_fallback.js'",
        "'./bootstrap_stream.js'",
        "'./bootstrap.js'",
    ] {
        assert!(
            SW_JS.contains(sw_entry),
            "sw.js CORE_SHELL_PATHS must cache {sw_entry}"
        );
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
