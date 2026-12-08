//! Shared web-shell DOM and theme constants synchronized with `apps/math_explorer_gui/web_shell_contract.json`.

/// Canvas element DOM ID mounted by eframe on WASM.
pub const DOM_ID_CANVAS: &str = "the_canvas_id";
/// Polite ARIA live region container DOM ID.
pub const DOM_ID_ARIA_LIVE_POLITE: &str = "aria-live-polite";
/// First alternating polite ARIA live region slot DOM ID.
pub const DOM_ID_ARIA_LIVE_POLITE_SLOT_0: &str = "aria-live-polite-slot-0";
/// Second alternating polite ARIA live region slot DOM ID.
pub const DOM_ID_ARIA_LIVE_POLITE_SLOT_1: &str = "aria-live-polite-slot-1";
/// Assertive ARIA live region container DOM ID.
pub const DOM_ID_ARIA_LIVE_ASSERTIVE: &str = "aria-live-assertive";
/// First alternating assertive ARIA live region slot DOM ID.
pub const DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_0: &str = "aria-live-assertive-slot-0";
/// Second alternating assertive ARIA live region slot DOM ID.
pub const DOM_ID_ARIA_LIVE_ASSERTIVE_SLOT_1: &str = "aria-live-assertive-slot-1";

/// `data-theme` attribute value for dark mode.
pub const THEME_DARK_DATA_THEME: &str = "dark";
/// `data-theme` attribute value for light mode.
pub const THEME_LIGHT_DATA_THEME: &str = "light";
/// `data-theme` attribute value for high-contrast mode.
pub const THEME_HIGH_CONTRAST_DATA_THEME: &str = "high-contrast";

/// CSS `color-scheme` metadata value for dark mode.
pub const THEME_DARK_COLOR_SCHEME: &str = "dark";
/// CSS `color-scheme` metadata value for light mode.
pub const THEME_LIGHT_COLOR_SCHEME: &str = "light";
/// CSS `color-scheme` metadata value for high-contrast mode.
pub const THEME_HIGH_CONTRAST_COLOR_SCHEME: &str = "dark";

/// Browser `theme-color` hex value for dark mode.
pub const THEME_DARK_COLOR_HEX: &str = "#121214";
/// Browser `theme-color` hex value for light mode.
pub const THEME_LIGHT_COLOR_HEX: &str = "#f8f8f8";
/// Browser `theme-color` hex value for high-contrast mode.
pub const THEME_HIGH_CONTRAST_COLOR_HEX: &str = "#000000";
