//! `inventory`-driven contract tests for 2D parameter atlas hooks and JSON state bounds.

#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use crate::async_sim::atlas::AtlasTeleportEvent;
use crate::framework::{InteractiveTool, ToolMetadata};

fn verify_atlas_pair_contract(
    meta_id: &str,
    tool: &mut dyn InteractiveTool,
    pair: (&'static str, &'static str),
) -> Option<String> {
    let cart = tool.build_atlas_cartographer(pair)?;
    let axes = cart.axes();
    let x1 = axes.x.constraint.min + 0.35 * (axes.x.constraint.max - axes.x.constraint.min);
    let y1 = axes.y.constraint.min + 0.35 * (axes.y.constraint.max - axes.y.constraint.min);
    let x2 = axes.x.constraint.min + 0.65 * (axes.x.constraint.max - axes.x.constraint.min);
    let y2 = axes.y.constraint.min + 0.65 * (axes.y.constraint.max - axes.y.constraint.min);

    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: pair.0,
        y_key: pair.1,
        x_val: x1,
        y_val: y1,
        regime_label: "Contract A",
    });
    let coords1 = tool.active_atlas_coords(pair);
    let sig1 = tool.atlas_context_signature(pair);

    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: pair.0,
        y_key: pair.1,
        x_val: x2,
        y_val: y2,
        regime_label: "Contract B",
    });
    let coords2 = tool.active_atlas_coords(pair);
    let sig2 = tool.atlas_context_signature(pair);

    if !coords1.0.is_finite()
        || !coords1.1.is_finite()
        || !coords2.0.is_finite()
        || !coords2.1.is_finite()
    {
        return Some(format!("{meta_id}: non-finite coords for {pair:?}"));
    }
    if (coords1.0 - coords2.0).abs() <= 1e-9 && (coords1.1 - coords2.1).abs() <= 1e-9 {
        return Some(format!(
            "{meta_id}: coords {pair:?} did not update ({coords1:?} -> {coords2:?})"
        ));
    }
    if sig1 != sig2 {
        return Some(format!(
            "{meta_id}: context_signature {pair:?} changed ({sig1} != {sig2})"
        ));
    }
    None
}

#[test]
fn test_all_atlas_tools_update_coords_and_preserve_context_signature_on_teleport() {
    let mut checked_pairs = 0usize;
    let mut failures = Vec::new();
    for meta in inventory::iter::<ToolMetadata> {
        let mut tool = (meta.build)();
        for &pair in tool.atlas_axis_pairs() {
            checked_pairs += 1;
            if tool.build_atlas_cartographer(pair).is_none() {
                failures.push(format!("{}: missing cartographer for {pair:?}", meta.id));
                continue;
            }
            if let Some(err) = verify_atlas_pair_contract(meta.id, tool.as_mut(), pair) {
                failures.push(err);
            }
        }
    }
    let _ = checked_pairs;
    #[cfg(feature = "finance")]
    assert!(
        checked_pairs >= 2,
        "Expected finance atlas tools to be covered, got {checked_pairs}"
    );
    assert!(
        failures.is_empty(),
        "Atlas contract violations: {failures:#?}"
    );
}

fn oversized_valid_state_json(saved: &str, max_bytes: usize) -> String {
    let mut oversized = String::with_capacity(max_bytes + 1 + saved.len());
    oversized.extend(std::iter::repeat_n(' ', max_bytes + 1));
    oversized.push_str(saved);
    oversized
}

#[test]
fn test_all_stateful_tools_enforce_json_bounds_on_load() {
    let mut checked = 0usize;
    let mut recovery_violations = Vec::new();
    let mut direct_violations = Vec::new();
    let direct_checked_ids = [
        "ActuarialWorkbenchTool",
        "DerivativesRoughVolTool",
        "YieldMicrostructureTool",
    ];
    for meta in inventory::iter::<ToolMetadata> {
        let mut tool = (meta.build)();
        let Some(saved) = tool.save_state() else {
            continue;
        };
        checked += 1;
        let oversized = oversized_valid_state_json(&saved, tool.state_bounds().max_bytes);
        if tool.try_load_recovery_state(&oversized).is_ok() {
            recovery_violations.push(meta.id);
        }
        if direct_checked_ids.contains(&meta.id) && tool.try_load_state(&oversized).is_ok() {
            direct_violations.push(meta.id);
        }
    }
    assert!(
        checked > 0 || !cfg!(feature = "actuarial"),
        "Expected registered stateful tools to be audited"
    );
    assert!(
        recovery_violations.is_empty(),
        "Tools accepted oversized JSON in try_load_recovery_state: {recovery_violations:?}"
    );
    assert!(
        direct_violations.is_empty(),
        "Workbench tools skipped state_bounds().validate_json in try_load_state: {direct_violations:?}"
    );
}
