const INDEX_HTML: &str = include_str!("../index.html");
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
fn test_all_web_shell_js_files_stay_within_500_lines() {
    for (name, content) in [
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

    for copy_asset in [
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
        INDEX_HTML
            .contains("#error_container[data-error-category=\"runtime\"] #error_recovery_steps"),
        "index.html must display #error_recovery_steps for data-error-category=\"runtime\""
    );
    assert!(
        INDEX_HTML.contains("id=\"reset_workspace_button\""),
        "index.html must provide #reset_workspace_button on #error_container"
    );

    for contract in [
        "runtime:",
        "Application Runtime Error",
        "WebAssembly.RuntimeError",
        "RUNTIME_TRAP_PATTERN",
        "ctx.bootCompleted || ctx.sentinelArmed",
    ] {
        assert!(
            ERROR_CATALOG_JS.contains(contract),
            "error_catalog.js must classify runtime traps via {contract}"
        );
    }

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
    for id in [
        "id=\"safe_mode_banner\"",
        "id=\"safe_mode_heading\"",
        "id=\"safe_mode_message\"",
        "id=\"safe_mode_download_button\"",
        "id=\"safe_mode_reset_button\"",
        "id=\"safe_mode_dismiss_button\"",
    ] {
        assert!(
            INDEX_HTML.contains(id),
            "index.html must include non-blocking Safe Mode banner element {id}"
        );
    }

    for contract in [
        "BOOT_SENTINEL_KEY = 'math_explorer_boot_sentinel'",
        "QUARANTINE_APP_KEY = 'math_explorer_quarantined_app'",
        "SAFE_MODE_KEY = 'math_explorer_safe_mode'",
        "checkAndQuarantineAbortedBoot",
        "quarantineWorkspace",
        "resetWorkspaceAndReload",
        "data-safe-mode",
        "data-preserved-theme",
        "syncSafeModeBanner",
    ] {
        assert!(
            SHELL_STORAGE_JS.contains(contract),
            "shell_storage.js must implement boot sentinel & quarantine contract: {contract}"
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
