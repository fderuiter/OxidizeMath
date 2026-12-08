//! Unit tests for [`super::YieldMicrostructureTool`] and its 2D parameter atlas.

#![cfg_attr(any(), verified(opt_out = "tests"))]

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
}

// [cite:quantitative_finance]
