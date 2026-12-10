#![cfg_attr(any(), verified(opt_out = "tests"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const INDEX_HTML: &str = include_str!("../index.html");
const SHELL_BASE_CSS: &str = include_str!("../shell_base.css");
const SHELL_RECOVERY_CSS: &str = include_str!("../shell_recovery.css");
const SHELL_A11Y_CSS: &str = include_str!("../shell_a11y.css");
const RELOAD_JS: &str = concat!(
    include_str!("../shell_storage.js"),
    "\n",
    include_str!("../webgl_recovery_ui.js"),
    "\n",
    include_str!("../reload.js"),
);
const BOOTSTRAP_ENTRY_JS: &str = include_str!("../bootstrap.js");
const BOOTSTRAP_JS: &str = concat!(
    include_str!("../bootstrap_fallback.js"),
    "\n",
    include_str!("../bootstrap_stream.js"),
    "\n",
    include_str!("../bootstrap.js"),
);
const INITIALIZER_JS: &str = include_str!("../initializer.js");
const SW_JS: &str = include_str!("../sw.js");
const MAIN_RS: &str = concat!(
    include_str!("main.rs"),
    "\n",
    include_str!("wasm_startup.rs")
);
const WEBGL_RECOVERY_RS: &str = include_str!("webgl_recovery.rs");
const WEBGL_RECOVERY_BRIDGE_RS: &str = include_str!("webgl_recovery/bridge.rs");
const APP_MOD_RS: &str = include_str!("app/mod.rs");

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root must be two levels above CARGO_MANIFEST_DIR")
        .to_path_buf()
}

fn gui_framework_out_dir(required_file: &str) -> PathBuf {
    let own_out = Path::new(env!("OUT_DIR"));
    if own_out.join(required_file).exists() {
        return own_out.to_path_buf();
    }
    let build_root = own_out
        .parent()
        .and_then(Path::parent)
        .expect("OUT_DIR must reside under target/<profile>/build/<pkg>/out");
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(entries) = fs::read_dir(build_root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("gui_framework-") {
                continue;
            }
            let cand_out = entry.path().join("out");
            let marker = cand_out.join(required_file);
            if let Ok(meta) = fs::metadata(&marker) {
                let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                if best.as_ref().is_none_or(|(prev, _)| mtime >= *prev) {
                    best = Some((mtime, cand_out));
                }
            }
        }
    }
    best.map(|(_, p)| p)
        .unwrap_or_else(|| own_out.to_path_buf())
}

#[test]
fn test_web_shell_contract_node_runtime_suite() {
    let script = repo_root().join("scripts/test_web_shell_contract.mjs");
    let contract_js =
        gui_framework_out_dir("shell_contract_data.js").join("shell_contract_data.js");
    assert!(
        contract_js.exists(),
        "gui_framework build.rs must emit OUT_DIR/shell_contract_data.js"
    );

    let output = Command::new("node")
        .arg(&script)
        .arg(&contract_js)
        .output()
        .expect("node must be available to run scripts/test_web_shell_contract.mjs");
    assert!(
        output.status.success(),
        "Node.js contract suite failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_rust_runtime_trap_classifier_matches_all_14_contract_tokens() {
    use crate::wasm_startup::is_runtime_trap_message;
    use crate::web_shell_contract::RUNTIME_TRAP_TOKENS;

    assert_eq!(
        RUNTIME_TRAP_TOKENS.len(),
        14,
        "web_shell_contract.json must define exactly 14 runtime trap tokens"
    );
    for token in RUNTIME_TRAP_TOKENS {
        let sample = format!("WASM failure: {} at line 42", token.to_uppercase());
        assert!(
            is_runtime_trap_message(&sample),
            "Rust is_runtime_trap_message must match contract token '{token}'"
        );
    }
    for non_trap in [
        "",
        "WebGL2 context unavailable",
        "Failed to fetch ./math_explorer_gui_bg.wasm",
        "SharedArrayBuffer is not defined",
    ] {
        assert!(
            !is_runtime_trap_message(non_trap),
            "Rust is_runtime_trap_message must not misclassify '{non_trap}'"
        );
    }
}

#[test]
fn test_rust_theme_mode_tokens_match_web_shell_contract() {
    use crate::app::theme::ThemeMode;
    use crate::web_shell_contract as contract;

    let cases = [
        (
            ThemeMode::Dark,
            contract::THEME_DARK_DATA_THEME,
            contract::THEME_DARK_COLOR_SCHEME,
            contract::THEME_DARK_COLOR_HEX,
        ),
        (
            ThemeMode::Light,
            contract::THEME_LIGHT_DATA_THEME,
            contract::THEME_LIGHT_COLOR_SCHEME,
            contract::THEME_LIGHT_COLOR_HEX,
        ),
        (
            ThemeMode::HighContrast,
            contract::THEME_HIGH_CONTRAST_DATA_THEME,
            contract::THEME_HIGH_CONTRAST_COLOR_SCHEME,
            contract::THEME_HIGH_CONTRAST_COLOR_HEX,
        ),
    ];
    for (mode, data_theme, scheme, hex) in cases {
        assert_eq!(mode.data_theme(), data_theme);
        assert_eq!(mode.color_scheme(), scheme);
        assert_eq!(mode.theme_color_hex(), hex);
        assert_eq!(ThemeMode::from_token(data_theme), Some(mode));
    }
}

fn prepare_finalize_fixture(base: &Path) -> (PathBuf, PathBuf) {
    let gui_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src_dir = base.join("in");
    let out_dir = base.join("out");
    fs::create_dir_all(&src_dir).unwrap();
    for raw_path in crate::web_shell_contract::SHELL_CORE_SW_PATHS {
        let rel = raw_path.strip_prefix("./").unwrap_or(raw_path);
        if rel.is_empty() || rel == "shell_contract_data.js" {
            continue;
        }
        fs::copy(gui_dir.join(rel), src_dir.join(rel)).unwrap();
    }
    let cargo_out = gui_framework_out_dir("shell_contract_data.js");
    fs::copy(
        cargo_out.join("shell_contract_data.js"),
        src_dir.join("shell_contract_data.js"),
    )
    .unwrap();
    assert!(
        cargo_out.join("shell_digest_files.txt").exists(),
        "gui_framework build.rs must emit OUT_DIR/shell_digest_files.txt"
    );
    fs::write(
        src_dir.join("math_explorer_gui_bg.wasm"),
        b"\0asm\x01\0\0\0test_wasm_payload_bytes",
    )
    .unwrap();
    (src_dir, out_dir)
}

fn run_finalize_script(src_dir: &Path, out_dir: &Path, stub_bin: &Path) -> String {
    let _ = fs::remove_dir_all(out_dir);
    fs::create_dir_all(out_dir).unwrap();
    for entry in fs::read_dir(src_dir).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), out_dir.join(entry.file_name())).unwrap();
    }
    let script = repo_root().join("scripts/finalize_web_dist.sh");
    let orig_path = std::env::var("PATH").unwrap_or_default();
    let path_env = format!("{}:{orig_path}", stub_bin.display());
    let output = Command::new("bash")
        .arg(&script)
        .arg(out_dir)
        .env("PATH", path_env)
        .output()
        .expect("bash must run finalize_web_dist.sh");
    assert!(
        output.status.success(),
        "finalize_web_dist.sh failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    fs::read_to_string(out_dir.join("sw.js")).expect("staged sw.js must exist")
}

#[test]
fn test_finalize_web_dist_stamps_deterministic_shell_digest_and_invalidates_on_change() {
    let tmp = std::env::temp_dir().join(format!("finalize_digest_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let stub_bin = tmp.join("bin");
    fs::create_dir_all(&stub_bin).unwrap();
    let brotli_stub = stub_bin.join("brotli");
    fs::write(
        &brotli_stub,
        "#!/usr/bin/env bash\nfor a in \"$@\"; do [[ \"$a\" == -* ]] || f=\"$a\"; done\ncp \"$f\" \"$f.br\"\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&brotli_stub, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let (src_dir, out_dir) = prepare_finalize_fixture(&tmp);
    let sw_first = run_finalize_script(&src_dir, &out_dir, &stub_bin);
    let sw_second = run_finalize_script(&src_dir, &out_dir, &stub_bin);
    assert_eq!(sw_first, sw_second, "shell digest must be deterministic");
    assert!(
        !sw_first.contains("'math-explorer-shell-v1'"),
        "finalize_web_dist.sh must replace placeholder cache name with content hash"
    );
    assert!(
        sw_first.contains("const SHELL_CACHE_NAME = 'math-explorer-shell-"),
        "sw.js must contain stamped SHELL_CACHE_NAME"
    );

    let boot_js = fs::read_to_string(out_dir.join("bootstrap.js")).unwrap();
    assert!(!boot_js.contains("const WASM_SOURCE_SIZE = 0;"));
    assert!(!boot_js.contains("const WASM_BROTLI_SIZE = 0;"));
    assert!(!boot_js.contains("const WASM_GZIP_SIZE = 0;"));
    assert!(out_dir.join("shell_contract_data.js").exists());

    let css_path = src_dir.join("shell_base.css");
    let updated_css = format!(
        "{}\n/* cache bust probe */\n",
        fs::read_to_string(&css_path).unwrap()
    );
    fs::write(&css_path, updated_css).unwrap();
    let sw_changed = run_finalize_script(&src_dir, &out_dir, &stub_bin);
    assert_ne!(
        sw_first, sw_changed,
        "modifying a shell CSS file must produce a new SHA-256 SHELL_CACHE_NAME"
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_service_worker_caches_shell_only_and_returns_valid_offline_responses() {
    use crate::web_shell_contract as contract;

    assert!(
        INDEX_HTML.contains("<link data-trunk rel=\"copy-file\" href=\"sw.js\"/>"),
        "index.html must stage sw.js via Trunk copy-file"
    );
    assert!(
        SW_JS.contains("importScripts('./shell_contract_data.js');")
            && SW_JS.contains("SHELL_PATHS.core_sw_paths")
            && SW_JS.contains("SHELL_PATHS.optional_sw_paths")
            && SW_JS.contains("SHELL_PATHS.sw_cache_prefix"),
        "sw.js must import shell_contract_data.js and read shell_paths from the contract"
    );
    assert!(
        contract::SHELL_CORE_SW_PATHS.contains(&"./")
            && contract::SHELL_CORE_SW_PATHS.contains(&"./index.html")
            && contract::SHELL_CORE_SW_PATHS.contains(&"./shell_contract_data.js")
            && contract::SHELL_CORE_SW_PATHS.contains(&"./sw.js"),
        "web_shell_contract.json core_sw_paths must include root, index.html, shell_contract_data.js, and sw.js"
    );
    assert!(
        contract::SHELL_OPTIONAL_SW_PATHS.len() >= 10,
        "web_shell_contract.json optional_sw_paths must declare all 10 manifest/icon entries"
    );
    assert!(
        SW_JS.contains("status: 503") && SW_JS.contains("new Response("),
        "sw.js must resolve uncached offline requests with an HTTP 503 Response"
    );
    for forbidden_cache_override in ["cache: 'no-cache'", "cache: 'reload'"] {
        assert!(
            !SW_JS.contains(forbidden_cache_override),
            "sw.js must honor fresh HTTP cache entries without forcing {forbidden_cache_override}"
        );
    }
    assert!(
        RELOAD_JS.contains("serviceWorker.register('./sw.js')"),
        "reload.js must register ./sw.js asynchronously"
    );
}

#[test]
fn test_reload_button_form_and_delayed_css_fallback_in_shell_assets() {
    assert!(
        INDEX_HTML.contains("<form class=\"action-buttons\" method=\"get\" action=\"\">"),
        "index.html must wrap #webgl_reload_button in a same-origin GET <form>"
    );
    assert!(
        INDEX_HTML
            .contains("<button type=\"submit\" id=\"webgl_reload_button\" class=\"reload-btn\">"),
        "#webgl_reload_button must be type=\"submit\" inside the reload form"
    );
    assert!(
        SHELL_RECOVERY_CSS.contains("html:not([data-boot-initialized]) #error_container")
            && SHELL_RECOVERY_CSS.contains("html:not([data-boot-initialized]) #loading_indicator"),
        "shell_recovery.css must include delayed pure-CSS fallback rules"
    );
    assert!(
        SHELL_RECOVERY_CSS
            .contains("#error_container[data-error-category=\"isolation\"] #error_recovery_steps"),
        "shell_recovery.css must display #error_recovery_steps for data-error-category=\"isolation\""
    );
}

#[test]
fn test_bootstrap_dynamic_import_abort_signal_and_wasm_stream_guards() {
    for forbidden_serial in [
        "import createInitializer from",
        "await import(INITIALIZER_PATH)",
        "await import(MODULE_PATH)",
    ] {
        assert!(
            !BOOTSTRAP_JS.contains(forbidden_serial),
            "bootstrap.js must avoid static or serial module import '{forbidden_serial}'"
        );
    }
    for stamped_const in [
        "const WASM_SOURCE_SIZE = 0;",
        "const WASM_BROTLI_SIZE = 0;",
        "const WASM_GZIP_SIZE = 0;",
    ] {
        assert!(
            BOOTSTRAP_ENTRY_JS.contains(stamped_const),
            "bootstrap.js entrypoint must preserve top-level stamped constant: {stamped_const}"
        );
    }
    for contract in [
        "WASM_MAGIC_BYTES = [0x00, 0x61, 0x73, 0x6d]",
        "fetchWasmWithProgress(WASM_PATH, hooksProxy, signal, recordStreamError)",
        "await Promise.all([",
        "hooks?.cancelPendingAnnouncements?.()",
    ] {
        assert!(
            BOOTSTRAP_JS.contains(contract),
            "bootstrap.js must include startup and stream contract: {contract}"
        );
    }
    assert!(
        INITIALIZER_JS.contains("enterPhase('compile'")
            && INITIALIZER_JS.contains("POLITE_MILESTONES = [25, 50, 75]"),
        "initializer.js must enter compile phase and pace polite ARIA milestones"
    );
    assert!(
        MAIN_RS.contains("bind_fallback_reload_listener")
            && MAIN_RS.contains("runner.destroy()")
            && MAIN_RS.contains("is_error_boundary_active"),
        "src/main.rs must guard WebRunner::start and bind a fallback reload listener"
    );
}

#[test]
fn test_indeterminate_and_compile_progress_styles_in_external_css() {
    for selector in [
        "@keyframes loading-progress-sweep",
        ".loading-progress:indeterminate::-webkit-progress-bar",
        ".loading-progress:indeterminate::-moz-progress-bar",
        ".loading-progress[data-phase=\"compile\"]::-webkit-progress-bar",
        ".loading-progress[data-phase=\"compile\"]::-moz-progress-bar",
    ] {
        assert!(
            SHELL_BASE_CSS.contains(selector),
            "shell_base.css must define startup progress selector: {selector}"
        );
    }
    let forced_start = SHELL_A11Y_CSS
        .find("@media (forced-colors: active)")
        .expect("forced-colors block must exist in shell_a11y.css");
    let reduced_motion_start = SHELL_A11Y_CSS
        .find("@media (prefers-reduced-motion: reduce)")
        .expect("prefers-reduced-motion block must exist in shell_a11y.css");
    assert!(
        forced_start < reduced_motion_start,
        "@media (forced-colors: active) must precede reduced-motion in shell_a11y.css"
    );
    let reduced_motion_css = &SHELL_A11Y_CSS[reduced_motion_start..];
    assert!(
        reduced_motion_css.contains("background-position: 50% 0 !important;")
            && reduced_motion_css.contains("background-image: none !important;"),
        "prefers-reduced-motion must freeze :indeterminate band and render solid [data-phase=\"compile\"] fill"
    );
}

#[test]
fn test_recovery_download_and_webgl_in_place_recovery_contracts() {
    let error_start = INDEX_HTML
        .find("id=\"error_container\"")
        .expect("#error_container must exist");
    let overlay_start = INDEX_HTML
        .find("id=\"webgl_recovery_overlay\"")
        .expect("#webgl_recovery_overlay must exist");
    let error_section = &INDEX_HTML[error_start..overlay_start];
    assert!(
        error_section.contains(
            "<button type=\"button\" id=\"download_workspace_button\" class=\"secondary-btn\" hidden>"
        ),
        "#error_container must include hidden type=\"button\" #download_workspace_button"
    );
    for js_contract in [
        "beginWebglContextRecovery",
        "completeWebglContextRecovery",
        "failWebglContextRecovery",
        "registerWebglRecoveryHandlers",
    ] {
        assert!(
            RELOAD_JS.contains(js_contract),
            "reload.js must implement WebGL recovery contract: {js_contract}"
        );
    }
    for rust_contract in [
        "\"webglcontextlost\"",
        "\"webglcontextrestored\"",
        "capture_recovery_snapshot_with_ctx(",
        "restore_recovery_snapshot(",
        "crate::web_runner::WebRunner::new()",
    ] {
        assert!(
            WEBGL_RECOVERY_RS.contains(rust_contract)
                || WEBGL_RECOVERY_BRIDGE_RS.contains(rust_contract),
            "webgl_recovery module must implement WebRunner lifecycle contract: {rust_contract}"
        );
    }
    assert!(
        APP_MOD_RS.contains("fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any>"),
        "MathExplorerApp must implement eframe::App::as_any_mut on wasm32"
    );
    assert!(
        SHELL_BASE_CSS.contains("#the_canvas_id:focus-visible")
            && !SHELL_BASE_CSS.contains("outline: none")
            && SHELL_A11Y_CSS.contains("#the_canvas_id:focus-visible"),
        "Web shell CSS must preserve a visible #the_canvas_id:focus-visible outline across themes and forced-colors"
    );
}
