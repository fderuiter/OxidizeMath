#![cfg_attr(any(), verified(opt_out = "tests"))]

const INDEX_HTML: &str = include_str!("../index.html");
const SHELL_THEMES_CSS: &str = include_str!("../shell_themes.css");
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
const WEBGL_RECOVERY_BRIDGE_RS: &str = include_str!("webgl_recovery/bridge.rs");

#[test]
fn test_document_title_and_metadata_tags() {
    assert!(
        INDEX_HTML.contains("<title>Math Explorer</title>"),
        "index.html must set <title>Math Explorer</title>"
    );
    assert!(
        !INDEX_HTML.contains("<title>Math Explorer GUI</title>"),
        "index.html must not retain legacy <title>Math Explorer GUI</title>"
    );
    assert!(
        !INDEX_HTML.contains("property=\"og:image\" content=\"512x512.png\""),
        "index.html must not use relative 512x512.png for og:image"
    );
    for snippet in [
        "name=\"description\"",
        "name=\"application-name\" content=\"Math Explorer\"",
        "name=\"color-scheme\" content=\"dark light\"",
        "name=\"theme-color\" media=\"(prefers-color-scheme: dark)\"",
        "name=\"theme-color\" media=\"(prefers-color-scheme: light)\"",
        "property=\"og:title\" content=\"Math Explorer\"",
        "property=\"og:description\"",
        "property=\"og:type\" content=\"website\"",
        "property=\"og:url\" content=\"https://fderuiter.github.io/OxidizeMath/\"",
        "property=\"og:image\" content=\"https://fderuiter.github.io/OxidizeMath/og-image.png\"",
        "property=\"og:image:width\" content=\"1200\"",
        "property=\"og:image:height\" content=\"630\"",
        "property=\"og:image:alt\"",
        "name=\"twitter:card\" content=\"summary_large_image\"",
    ] {
        assert!(
            INDEX_HTML.contains(snippet),
            "index.html head must contain metadata snippet: {snippet}"
        );
    }
}

#[test]
fn test_favicon_manifest_and_trunk_staging_links() {
    assert!(
        !INDEX_HTML.contains("<link rel=\"apple-touch-icon\" href=\"256x256.png\">"),
        "apple-touch-icon must not point to transparent 256x256.png"
    );
    for link_snippet in [
        "<link rel=\"icon\" href=\"favicon.ico\" sizes=\"any\">",
        "<link rel=\"icon\" href=\"favicon.svg\" type=\"image/svg+xml\">",
        "<link rel=\"icon\" type=\"image/png\" sizes=\"32x32\" href=\"32x32.png\">",
        "<link rel=\"apple-touch-icon\" href=\"180x180.png\">",
        "<link rel=\"manifest\" href=\"site.webmanifest\">",
    ] {
        assert!(
            INDEX_HTML.contains(link_snippet),
            "index.html must declare browser link tag: {link_snippet}"
        );
    }

    for staged_asset in [
        "icons/favicon.svg",
        "icons/icon.ico",
        "icons/32x32.png",
        "icons/128x128.png",
        "icons/180x180.png",
        "icons/192x192.png",
        "icons/256x256.png",
        "icons/512x512.png",
        "icons/512x512-maskable.png",
        "icons/og-image.png",
        "site.webmanifest",
    ] {
        let directive = format!("data-trunk rel=\"copy-file\" href=\"{staged_asset}\"");
        assert!(
            INDEX_HTML.contains(&directive),
            "index.html must stage asset via Trunk copy-file: {directive}"
        );
    }
}

#[test]
fn test_loading_indicator_contains_decorative_inline_svg() {
    let loading_start = INDEX_HTML
        .find("id=\"loading_indicator\"")
        .expect("#loading_indicator must exist");
    let loading_end = INDEX_HTML[loading_start..]
        .find("</div>\n\n    <!-- WebGL error boundary")
        .map(|offset| loading_start + offset)
        .expect("#loading_indicator closing block must exist");
    let loading_block = &INDEX_HTML[loading_start..loading_end];

    let svg_start = loading_block
        .find("<svg")
        .expect("#loading_indicator must include an inline <svg> brand mark");
    let svg_open_end = loading_block[svg_start..]
        .find('>')
        .expect("<svg> opening tag must close")
        + svg_start;
    let svg_open_tag = &loading_block[svg_start..=svg_open_end];

    assert!(
        svg_open_tag.contains("aria-hidden=\"true\""),
        "Inline brand mark <svg> must set aria-hidden=\"true\", found: {svg_open_tag}"
    );
    assert!(
        loading_block.contains("</svg>"),
        "Inline brand mark <svg> must close inside #loading_indicator"
    );
}

#[test]
fn test_trunk_rust_link_configures_initializer() {
    let rust_link_start = INDEX_HTML
        .find("<link data-trunk rel=\"rust\"")
        .expect("Trunk rust <link> tag must exist in index.html");
    let rust_link_end = INDEX_HTML[rust_link_start..]
        .find('>')
        .expect("Trunk rust <link> tag must close")
        + rust_link_start;
    let rust_link_tag = &INDEX_HTML[rust_link_start..=rust_link_end];

    assert!(
        rust_link_tag.contains("data-initializer=\"initializer.js\""),
        "Trunk rust link must configure data-initializer=\"initializer.js\", found: {rust_link_tag}"
    );
}

#[test]
fn test_loading_indicator_progress_and_byte_counter() {
    let loading_start = INDEX_HTML
        .find("id=\"loading_indicator\"")
        .expect("#loading_indicator must exist in index.html");
    let error_start = INDEX_HTML
        .find("id=\"error_container\"")
        .expect("#error_container must exist after #loading_indicator");
    assert!(loading_start < error_start);

    let loading_section = &INDEX_HTML[loading_start..error_start];
    assert!(
        loading_section.contains("aria-busy=\"true\""),
        "#loading_indicator must initialize aria-busy=\"true\""
    );
    assert!(
        loading_section.contains("<progress")
            && loading_section.contains("id=\"loading_progress\"")
            && loading_section.contains("role=\"progressbar\""),
        "#loading_indicator must contain <progress id=\"loading_progress\" role=\"progressbar\">"
    );
    assert!(
        loading_section.contains("id=\"loading_bytes\""),
        "#loading_indicator must contain a byte counter element (#loading_bytes)"
    );
}

#[test]
fn test_external_css_uses_custom_properties_and_adaptive_theme_cascade() {
    let light_pos = SHELL_THEMES_CSS
        .find("@media (prefers-color-scheme: light)")
        .expect("light media query must exist in shell_themes.css");
    let contrast_pos = SHELL_THEMES_CSS
        .find("@media (prefers-contrast: more)")
        .expect("prefers-contrast media query must exist in shell_themes.css");
    let dark_theme_pos = SHELL_THEMES_CSS
        .find("html[data-theme=\"dark\"]")
        .expect("dark data-theme block must exist in shell_themes.css");
    let light_theme_pos = SHELL_THEMES_CSS
        .find("html[data-theme=\"light\"]")
        .expect("light data-theme block must exist in shell_themes.css");
    let hc_theme_pos = SHELL_THEMES_CSS
        .find("html[data-theme=\"high-contrast\"]")
        .expect("high-contrast data-theme block must exist in shell_themes.css");

    assert!(
        dark_theme_pos < light_pos
            && light_pos < contrast_pos
            && contrast_pos < light_theme_pos
            && light_theme_pos < hc_theme_pos,
        "shell_themes.css must order dark defaults, :not([data-theme]) media queries, then explicit light/high-contrast overrides"
    );
    assert!(
        SHELL_THEMES_CSS[light_pos..contrast_pos].contains("html:not([data-theme])")
            && SHELL_THEMES_CSS[contrast_pos..light_theme_pos].contains("html:not([data-theme])"),
        "shell_themes.css media queries must scope to html:not([data-theme])"
    );
    assert!(
        SHELL_THEMES_CSS.contains("--shell-bg:")
            && SHELL_BASE_CSS.contains("var(--shell-bg)")
            && SHELL_RECOVERY_CSS.contains("var(--shell-fg)"),
        "external shell CSS must share CSS custom properties from shell_themes.css"
    );
    assert!(
        SHELL_A11Y_CSS.contains("@media (forced-colors: active)")
            && SHELL_A11Y_CSS.contains("@media (prefers-reduced-motion: reduce)")
            && SHELL_A11Y_CSS
                .contains("@media (forced-colors: active) and (prefers-reduced-motion: reduce)"),
        "shell_a11y.css must define forced-colors and prefers-reduced-motion overrides"
    );
    assert!(
        SHELL_A11Y_CSS.contains(".spinner") && SHELL_A11Y_CSS.contains("animation: none"),
        "shell_a11y.css must halt .spinner animation under prefers-reduced-motion"
    );
}

#[test]
fn test_index_html_theme_color_meta_matches_web_shell_contract() {
    use crate::web_shell_contract as contract;

    for hex in [
        contract::THEME_DARK_COLOR_HEX,
        contract::THEME_LIGHT_COLOR_HEX,
        contract::THEME_HIGH_CONTRAST_COLOR_HEX,
    ] {
        let token = format!("content=\"{hex}\"");
        assert!(
            INDEX_HTML.contains(&token),
            "index.html head must declare contract theme-color token: {token}"
        );
    }
}

#[test]
fn test_prerendered_twin_slot_live_regions() {
    use crate::web_shell_contract as contract;

    for id in [
        contract::DOM_ID_ARIA_LIVE_POLITE,
        contract::DOM_ID_ARIA_LIVE_POLITE_SLOT_0,
        contract::DOM_ID_ARIA_LIVE_POLITE_SLOT_1,
        contract::DOM_ID_ARIA_LIVE_ASSERTIVE,
        contract::DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_0,
        contract::DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_1,
    ] {
        let attr = format!("id=\"{id}\"");
        assert!(
            INDEX_HTML.contains(&attr),
            "index.html must pre-render twin-slot live region node {attr}"
        );
    }
}

#[test]
fn test_error_container_supports_categories_and_webgl_instructions() {
    let err_start = INDEX_HTML
        .find("<div id=\"error_container\"")
        .expect("#error_container tag must exist");
    let err_end = INDEX_HTML[err_start..].find('>').unwrap() + err_start;
    let err_open_tag = &INDEX_HTML[err_start..=err_end];
    assert!(
        err_open_tag.contains("role=\"region\"")
            && err_open_tag.contains("aria-labelledby=\"error_title\"")
            && err_open_tag.contains("aria-describedby=\"error_message\"")
            && !err_open_tag.contains("role=\"alert\"")
            && !err_open_tag.contains("aria-live="),
        "#error_container must use role=\"region\" without duplicate alert/aria-live: {err_open_tag}"
    );
    assert!(
        INDEX_HTML.contains("data-error-category=\"webgl\""),
        "#error_container must default to data-error-category=\"webgl\""
    );
    for required in [
        "id=\"error_title\"",
        "id=\"error_message\"",
        "id=\"error_recovery_steps\"",
        "id=\"error_recovery_heading\"",
        "id=\"error_recovery_list\"",
        "id=\"webgl_instructions\"",
        "id=\"error_details\"",
    ] {
        assert!(
            INDEX_HTML.contains(required),
            "index.html must include {required} for multi-category error recovery"
        );
    }
    for cat in ["network", "compile", "timeout", "isolation", "runtime"] {
        let sel = format!("#error_container[data-error-category=\"{cat}\"] #error_recovery_steps");
        assert!(
            SHELL_RECOVERY_CSS.contains(&sel),
            "shell_recovery.css must display #error_recovery_steps for {cat}"
        );
    }
}

#[test]
fn test_webgl_recovery_overlay_and_canvas_inert_synchronization() {
    let overlay_start = INDEX_HTML
        .find("id=\"webgl_recovery_overlay\"")
        .expect("#webgl_recovery_overlay must exist in index.html");
    let canvas_start = INDEX_HTML
        .find("id=\"the_canvas_id\"")
        .expect("#the_canvas_id must exist after #webgl_recovery_overlay");
    assert!(
        overlay_start < canvas_start,
        "#webgl_recovery_overlay must precede #the_canvas_id"
    );

    let overlay_block = &INDEX_HTML[overlay_start..canvas_start];
    for attr in [
        "role=\"status\"",
        "aria-busy=\"false\"",
        "hidden",
        "id=\"webgl_recovery_title\"",
        "id=\"webgl_recovery_subtitle\"",
        "class=\"spinner\"",
        "id=\"webgl_recovery_reload_button\"",
        "id=\"webgl_recovery_download_button\"",
    ] {
        assert!(
            overlay_block.contains(attr),
            "#webgl_recovery_overlay must contain {attr}"
        );
    }
    assert!(
        RELOAD_JS.contains("setAttribute('inert', '')")
            && RELOAD_JS.contains("setAttribute('aria-hidden', 'true')")
            && RELOAD_JS.contains("removeAttribute('inert')")
            && RELOAD_JS.contains("removeAttribute('aria-hidden')")
            && WEBGL_RECOVERY_BRIDGE_RS.contains("set_attribute(\"inert\", \"\")")
            && WEBGL_RECOVERY_BRIDGE_RS.contains("remove_attribute(\"inert\")"),
        "reload.js and webgl_recovery/bridge.rs must toggle canvas inert and aria-hidden"
    );
    assert!(
        SHELL_RECOVERY_CSS.contains("#webgl_recovery_overlay")
            && SHELL_RECOVERY_CSS.contains(".secondary-btn"),
        "shell_recovery.css must style #webgl_recovery_overlay and .secondary-btn"
    );
}
