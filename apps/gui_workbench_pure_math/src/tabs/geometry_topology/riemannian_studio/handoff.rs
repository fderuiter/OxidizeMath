//! Cross-tab deep-link handoff registration for `RiemannianPdeStudio`.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

pub use crate::handoffs::{
    request_open_riemannian_preset, take_open_riemannian_preset, RiemannianPresetTarget,
};

/// Returns the serialized `< 4 KiB` JSON preset payload for `target`.
#[must_use]
pub const fn preset_json_for_target(target: RiemannianPresetTarget) -> &'static str {
    super::presets::preset_json_for_target(target)
}

inventory::submit! {
    crate::handoffs::TabHandoffDispatcher {
        riemannian_preset_json: Some(super::presets::preset_json_for_target),
        apply_elliptic_handoff: None,
    }
}
