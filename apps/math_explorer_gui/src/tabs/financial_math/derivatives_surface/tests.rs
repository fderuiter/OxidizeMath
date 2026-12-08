//! Unit and atlas tests for [`super::DerivativesRoughVolTool`].

#![cfg_attr(any(), verified(opt_out = "tests"))]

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
