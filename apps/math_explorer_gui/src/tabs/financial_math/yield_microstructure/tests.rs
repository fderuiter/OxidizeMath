//! Unit tests for [`super::YieldMicrostructureTool`] and its 2D parameter atlas.

#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use super::{YieldMicrostructureTool, YIELD_MICRO_ATLAS_AXIS_PAIRS};
use crate::async_sim::atlas::AtlasTeleportEvent;
use crate::framework::InteractiveTool;

#[test]
fn test_yield_microstructure_default_and_state_roundtrip() {
    let mut tool = YieldMicrostructureTool::default();
    assert!(tool.has_finite_parameters());
    assert!(!tool.vasicek_yield_pts.is_empty());
    assert!(!tool.cir_yield_pts.is_empty());
    assert!(!tool.hw_yield_pts.is_empty());
    assert!(!tool.bid_depth_pts.is_empty());
    assert!(!tool.ac_schedule_pts.is_empty());
    assert!(tool.optimal_spread_bps > 0.0);

    let saved = tool.save_state().expect("state serializes");
    tool.try_load_state(&saved).expect("state reloads");

    let datasets = tool.export_datasets();
    assert_eq!(datasets.len(), 4);
    assert!(!tool.export_plot_primitives().is_empty());
}

#[test]
fn test_yield_microstructure_atlas_and_teleport() {
    let mut tool = YieldMicrostructureTool::default();
    let pair = YIELD_MICRO_ATLAS_AXIS_PAIRS[0];
    let cart = tool
        .build_atlas_cartographer(pair)
        .expect("cartographer builds");
    let cell = cart.evaluate_cell(0.45, 0.15);
    assert!(cell.primary.is_finite());
    assert!(cell.regime <= 2);

    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: "hawkes_alpha",
        y_key: "risk_aversion",
        x_val: 0.70,
        y_val: 0.25,
        regime_label: "Profitable Quoting",
    });
    assert!((tool.hawkes_alpha - 0.70).abs() < 1e-12);
    assert!((tool.risk_aversion - 0.25).abs() < 1e-12);
    assert_eq!(tool.active_atlas_coords(pair), (0.70, 0.25));
}

#[test]
fn test_yield_microstructure_atlas_context_signature() {
    let mut tool = YieldMicrostructureTool::default();
    let pair = YIELD_MICRO_ATLAS_AXIS_PAIRS[0];
    let base_sig = tool.atlas_context_signature(pair);

    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: "hawkes_alpha",
        y_key: "risk_aversion",
        x_val: 0.90,
        y_val: 0.30,
        regime_label: "Profitable Quoting",
    });
    assert_eq!(tool.active_atlas_coords(pair), (0.90, 0.30));
    assert_eq!(tool.atlas_context_signature(pair), base_sig);

    let mut changed = YieldMicrostructureTool::default();
    changed.hawkes_mu += 0.25;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = YieldMicrostructureTool::default();
    changed.hawkes_beta += 0.25;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = YieldMicrostructureTool::default();
    changed.mid_vol += 0.05;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = YieldMicrostructureTool::default();
    changed.arrival_kappa += 0.5;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = YieldMicrostructureTool::default();
    changed.horizon = 5.0;
    let sig_5 = changed.atlas_context_signature(pair);
    changed.horizon = 8.0;
    assert_ne!(changed.atlas_context_signature(pair), sig_5);
    changed.horizon = 12.0;
    let sig_12 = changed.atlas_context_signature(pair);
    changed.horizon = 20.0;
    assert_eq!(changed.atlas_context_signature(pair), sig_12);
    changed = YieldMicrostructureTool::default();
    changed.seed = changed.seed.wrapping_add(1);
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
}

// [cite:quantitative_finance]
