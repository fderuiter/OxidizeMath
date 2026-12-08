//! Embedded URL data-bus JSON validation hook.

use std::sync::OnceLock;

type UrlBusValidator = fn(&str) -> Result<(), String>;

static URL_BUS_VALIDATOR: OnceLock<UrlBusValidator> = OnceLock::new();

/// Registers the workspace data-bus URL validator from `math_explorer_gui`.
pub fn register_url_bus_validator(validator: UrlBusValidator) {
    let _ = URL_BUS_VALIDATOR.set(validator);
}

/// Validates any embedded `data_bus`, `seeded_graph`, or `frozen_graph` payloads inside a `#state=` JSON string.
pub fn validate_embedded_url_bus_json(json_str: &str) -> Result<(), String> {
    if let Some(validator) = URL_BUS_VALIDATOR.get() {
        validator(json_str)
    } else {
        Ok(())
    }
}
