//! Unit and atlas tests for [`super::DerivativesRoughVolTool`].

#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::InteractiveToolExt;
use super::DerivativesRoughVolTool;
use crate::framework::InteractiveTool;

#[test]
fn test_derivatives_rough_vol_tool_defaults_and_roundtrip() {
    let mut tool = DerivativesRoughVolTool::default();
    assert!(tool.bsm_call > 0.0 && tool.bsm_put > 0.0);
    assert!(tool.amer_put_crr >= tool.bsm_put - 1e-3);
    assert!((tool.recovered_iv - tool.base_vol).abs() < 1e-5);
    assert!(!tool.rbergomi_pts.is_empty());
    assert!(!tool.heston_pts.is_empty());
    assert!(!tool.sabr_pts.is_empty());

    let saved = tool.save_state().expect("serialize derivatives state");
    assert!(saved.len() < 2048);
    tool.hurst = 0.25;
    tool.try_load_state(&saved).expect("load derivatives state");
    assert!((tool.hurst - 0.10).abs() < 1e-12);
}

#[test]
fn test_derivatives_rough_vol_atlas_cartographer() {
    let tool = DerivativesRoughVolTool::default();
    let pairs = tool.atlas_axis_pairs();
    assert_eq!(pairs, &[("hurst", "vol_of_vol")]);
    let cart = tool
        .build_atlas_cartographer(("hurst", "vol_of_vol"))
        .expect("cartographer");
    let cell = cart.evaluate_cell(0.10, 0.65);
    assert!(cell.primary.is_finite() && cell.primary >= 0.0);
}

#[test]
fn test_derivatives_rough_vol_atlas_coords_and_context_signature() {
    use crate::async_sim::atlas::AtlasTeleportEvent;

    let mut tool = DerivativesRoughVolTool::default();
    let pair = ("hurst", "vol_of_vol");
    assert_eq!(
        tool.active_atlas_coords(pair),
        (tool.hurst, tool.vol_of_vol)
    );
    let base_sig = tool.atlas_context_signature(pair);

    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: "hurst",
        y_key: "vol_of_vol",
        x_val: 0.22,
        y_val: 0.85,
        regime_label: "Moderate Skew",
    });
    assert_eq!(tool.active_atlas_coords(pair), (0.22, 0.85));
    assert_eq!(tool.atlas_context_signature(pair), base_sig);

    let mut changed = DerivativesRoughVolTool::default();
    changed.spot += 10.0;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = DerivativesRoughVolTool::default();
    changed.rate += 0.01;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = DerivativesRoughVolTool::default();
    changed.expiry += 0.25;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = DerivativesRoughVolTool::default();
    changed.base_vol += 0.05;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = DerivativesRoughVolTool::default();
    changed.rho = -0.35;
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
    changed = DerivativesRoughVolTool::default();
    changed.seed = changed.seed.wrapping_add(1);
    assert_ne!(changed.atlas_context_signature(pair), base_sig);
}
