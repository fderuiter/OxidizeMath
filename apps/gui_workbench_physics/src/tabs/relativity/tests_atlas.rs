#![cfg_attr(any(), verified(opt_out = "tests"))]

//! Desktop unit tests for 2D lensing atlas zero-allocation convergence, click-to-teleport,
//! URL round-trip persistence, and guided story / playable challenge registrations.

use crate::framework::InteractiveToolExt;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};

use eframe::egui;

use super::tests::test_raw_input;
use super::*;
use crate::async_sim::atlas::{AtlasRenderRequest, AtlasRunner, AtlasTeleportEvent};
use crate::async_sim::SimulationRunner;
use crate::framework::state_guard::MAX_SNAPSHOT_BYTES;
use crate::framework::InteractiveTool;
use crate::starter_gallery::{get_goal_challenges_for_domain, get_stories_for_domain};
use crate::tabs::ExplorerTab;
use crate::url_state::{encode_share_fragment, parse_share_location, URL_JSON_BOUNDS};

#[test]
fn relativity_atlas_converges_zero_alloc_under_verified_allocator() {
    let mut tool = GeodesicPlaygroundTool::default();
    tool.import_preset_json(presets::PRESET_PHOTON_RING_LENSING)
        .unwrap();
    let latest_gen = Arc::new(AtomicU64::new(1));
    let shared = Arc::new(RwLock::new(AtlasRenderRequest {
        generation: 1,
        width: 32,
        height: 32,
        high_contrast: false,
        cartographer: Arc::new(tool.build_cartographer(("impact_or_momentum", "spin_chi"))),
    }));
    let mut runner = AtlasRunner::new(shared, latest_gen);
    {
        oxidizemath::verified_engine::engine::VerifiedEngine::run_verified(|| {
            for _ in 0..64 {
                runner.step();
                if runner.is_complete() {
                    break;
                }
            }
        });
    }
    assert!(runner.is_complete());
}

#[test]
fn relativity_atlas_teleports_and_roundtrips_url_state() {
    let mut tool = GeodesicPlaygroundTool::default();
    tool.import_preset_json(presets::PRESET_PHOTON_RING_LENSING)
        .unwrap();
    tool.atlas.set_visible(true);
    tool.state.atlas_visible = true;
    tool.atlas
        .set_axis_keys("impact_or_momentum", "spin_chi")
        .unwrap();
    tool.state.atlas_axes = ["impact_or_momentum".into(), "spin_chi".into()];
    let ctx = egui::Context::default();
    for _ in 0..600 {
        let _ = ctx.run(test_raw_input(Vec::new()), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| tool.show_inside(ui));
        });
        if tool.atlas.is_converged() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(tool.atlas.current_stride(), 1);

    let b_ring = playground::kerr_prograde_critical_b(2.0, 0.8) + 0.04;
    tool.apply_atlas_teleport(AtlasTeleportEvent {
        x_key: "impact_or_momentum",
        x_val: b_ring,
        y_key: "spin_chi",
        y_val: 0.8,
        regime_label: "Photon-Ring Winding / Rosette",
    });
    assert_eq!(tool.state.spacetime, SpacetimePreset::KerrEquatorial);
    assert!((tool.state.impact_or_momentum - b_ring).abs() < 1e-9);

    tool.sandbox
        .lapse_bar
        .set_expression("1 - Rs / r + q^2 / r^2");
    tool.sync_sandbox_to_state();
    let url_json = tool.save_url_state().unwrap();
    URL_JSON_BOUNDS
        .validate_json(&url_json)
        .expect("within URL_JSON_BOUNDS");
    let frag = encode_share_fragment(
        "relativity",
        Some("GeodesicPlaygroundTool"),
        Some(&url_json),
    )
    .unwrap();
    let parsed = parse_share_location(&frag, "").unwrap().unwrap();
    let mut restored = GeodesicPlaygroundTool::default();
    restored
        .try_load_state(parsed.state_json.as_deref().unwrap())
        .unwrap();
    assert_eq!(restored.state, tool.state);

    let mut tab = RelativityTab::default();
    assert!(tab.select_tool_by_name("GeodesicPlaygroundTool"));
    let fw = tab.framework_mut().unwrap();
    fw.cache_valid_snapshot();
    assert!(fw.last_valid_snapshot().as_ref().unwrap().memory_size() <= MAX_SNAPSHOT_BYTES);
}

#[test]
fn relativity_stories_register_and_step_cleanly() {
    let stories = get_stories_for_domain("relativity");
    assert!(
        !stories.is_empty(),
        "expected >= 1 relativity PresetStoryMetadata"
    );

    let mut tab = RelativityTab::default();
    let fw = tab.framework_mut().unwrap();
    fw.launch_story(stories[0], 0).unwrap();
    for step_idx in 1..stories[0].steps.len() {
        fw.step_story(step_idx).unwrap();
        let tool = fw
            .active_tool
            .as_ref()
            .unwrap()
            .as_any()
            .unwrap()
            .downcast_ref::<GeodesicPlaygroundTool>()
            .unwrap();
        assert!(!tool.samples.is_empty());
    }
}

#[test]
fn relativity_goal_challenges_register_and_solve_cleanly() {
    let challenges = get_goal_challenges_for_domain("relativity");
    assert!(
        challenges.len() >= 2,
        "expected >= 2 relativity GoalChallengeMetadata"
    );

    let mut tab = RelativityTab::default();
    let fw = tab.framework_mut().unwrap();

    fw.launch_challenge_by_id("relativity_photon_ring_bifurcation", None)
        .unwrap();
    assert_eq!(fw.evaluate_challenge_predicates(None), Some(false));
    {
        let tool = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<GeodesicPlaygroundTool>()
            .unwrap();
        tool.state.impact_or_momentum = 5.22;
        tool.clamp_parameters();
    }
    assert_eq!(fw.evaluate_challenge_predicates(None), Some(true));

    fw.launch_challenge_by_id("relativity_kerr_ergosphere_skim", None)
        .unwrap();
    assert_eq!(fw.evaluate_challenge_predicates(None), Some(false));
    {
        let tool = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<GeodesicPlaygroundTool>()
            .unwrap();
        tool.apply_atlas_teleport(AtlasTeleportEvent {
            x_key: "impact_or_momentum",
            x_val: 2.96,
            y_key: "spin_chi",
            y_val: 0.9,
            regime_label: "Photon-Ring Winding / Rosette",
        });
    }
    assert_eq!(fw.evaluate_challenge_predicates(None), Some(true));
}
