#![cfg(test)]
#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::app::{domain_bar::poll_cross_tab_tool_handoffs, MathExplorerApp, ViewportLayout};
use crate::command_palette::CommandPalette;
use crate::framework::InteractiveToolExt;
use crate::tabs::ExplorerTab;
use eframe::egui;

#[test]
fn test_chladni_url_hash_and_custom_clamps_roundtrip() {
    use crate::tabs::analysis::chladni_wave_tank::{
        refractive::DEFAULT_LUNEBURG_EXPR, ChladniWaveTankTool, RefractiveMode, TankPreset,
        GRID_SIZE,
    };

    crate::test_isolation::reset_thread_local_gui_mocks();
    let mut source_app = MathExplorerApp::default();
    let analysis_idx = source_app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "analysis")
        .expect("AnalysisTab must exist");
    source_app.selected_tab = analysis_idx;
    assert!(source_app.tabs[analysis_idx].select_tool_by_name("ChladniWaveTankTool"));

    let pins = vec![[0.25, 0.35], [0.72, 0.64], [0.48, 0.22]];
    if let Some(fw) = source_app.tabs[analysis_idx].framework_mut() {
        let tool = fw
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<ChladniWaveTankTool>()
            .unwrap();
        tool.apply_preset(TankPreset::DoubleSlitInterference);
        tool.state.slit_separation = 36.0;
        tool.state.custom_clamps = pins.clone();
        tool.set_refractive_formula(DEFAULT_LUNEBURG_EXPR);
        tool.refractive.input_bar.set_param("a", 1.25);
        tool.refractive.sync_to_state(&mut tool.state);
        tool.rebuild_masks();
        tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
    }

    let share_url = source_app.encode_current_share_url().unwrap();
    let hash = &share_url[share_url.find('#').unwrap()..];
    let mut restored_app = MathExplorerApp::default();
    assert!(restored_app
        .apply_share_location_strings(hash, "", None)
        .unwrap());
    assert_eq!(restored_app.selected_tab, analysis_idx);
    let restored = restored_app.tabs[analysis_idx]
        .framework()
        .unwrap()
        .active_tool
        .as_ref()
        .unwrap()
        .as_any()
        .unwrap()
        .downcast_ref::<ChladniWaveTankTool>()
        .unwrap();
    assert_eq!(restored.state.custom_clamps, pins);
    assert_eq!(restored.state.refractive_mode, RefractiveMode::Formula);
    assert_eq!(restored.state.refractive_expr, DEFAULT_LUNEBURG_EXPR);
    assert_eq!(restored.state.refractive_params.get("a"), Some(&1.25));
    let pin_cell_x = (0.25 * ((GRID_SIZE - 1) as f64)).round() as usize;
    let pin_cell_y = (0.35 * ((GRID_SIZE - 1) as f64)).round() as usize;
    assert!(restored.solver.wall_mask[pin_cell_y * GRID_SIZE + pin_cell_x] <= 0.5);
}

#[test]
fn test_ode_app_accesskit_exposes_phase_and_atlas_controls() {
    use eframe::App;

    crate::test_isolation::reset_thread_local_gui_mocks();
    let mut app = MathExplorerApp::default();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut frame = eframe::Frame::_new_kittest();
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0));
    let tab_idx = app
        .tabs
        .iter()
        .position(|t| t.name().contains("Analysis"))
        .expect("Analysis tab");
    app.selected_tab = tab_idx;
    assert!(app.tabs[tab_idx].select_tool_by_name("OdeSolverTool"));

    let out = gui_framework::headless::run(
        &ctx,
        egui::RawInput {
            screen_rect: Some(rect),
            ..Default::default()
        },
        |ctx| ctx.root_ui(|ui| app.ui(ui, &mut frame)),
    );
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    let has_phase = ak
        .nodes
        .iter()
        .filter_map(|(_, n)| n.label())
        .any(|l| l.contains("Phase Portrait"));
    let has_atlas = ak
        .nodes
        .iter()
        .filter_map(|(_, n)| n.label())
        .any(|l| l.contains("2D Parameter Atlas"));
    assert!(has_phase && has_atlas);
}

fn elliptic_torus_handoff_cases() -> [(
    crate::tabs::elliptic_curves::handoff::EllipticTorusHandoff,
    &'static str,
    &'static str,
); 3] {
    use crate::tabs::elliptic_curves::handoff::{EllipticHandoffTarget, EllipticTorusHandoff};
    use oxidizemath::pure_math::elliptic_curves::AffinePointFp;
    [
        (
            EllipticTorusHandoff {
                target: EllipticHandoffTarget::NumberTheoryTorus,
                p: 23,
                a: 1,
                b: 1,
                point_p: AffinePointFp::Finite { x: 0, y: 1 },
                point_q: AffinePointFp::Finite { x: 6, y: 4 },
                scalar_k: 7,
            },
            "Number Theory",
            "EllipticCurvePlayground",
        ),
        (
            EllipticTorusHandoff {
                target: EllipticHandoffTarget::ModularInvariants,
                p: 29,
                a: -2,
                b: 3,
                point_p: AffinePointFp::Infinity,
                point_q: AffinePointFp::Infinity,
                scalar_k: 4,
            },
            "Elliptic Curves",
            "ModularInvariantsTool",
        ),
        (
            EllipticTorusHandoff {
                target: EllipticHandoffTarget::WeierstrassPlayground,
                p: 23,
                a: 0,
                b: 1,
                point_p: AffinePointFp::Finite { x: 0, y: 1 },
                point_q: AffinePointFp::Finite { x: 2, y: 3 },
                scalar_k: 5,
            },
            "Elliptic Curves",
            "WeierstrassPlaygroundTool",
        ),
    ]
}

#[test]
fn test_cross_tab_torus_and_riemannian_handoffs() {
    use crate::tabs::elliptic_curves::handoff::request_elliptic_torus_handoff;
    use crate::tabs::elliptic_curves::EllipticCurvesTab;
    use crate::tabs::geometry_topology::riemannian_studio::handoff::{
        request_open_riemannian_preset, RiemannianPresetTarget,
    };

    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();

    for (payload, expected_tab, expected_tool) in elliptic_torus_handoff_cases() {
        request_elliptic_torus_handoff(&ctx, payload);
        poll_cross_tab_tool_handoffs(&mut app, &ctx);
        assert_eq!(app.tabs[app.selected_tab].name(), expected_tab);
        assert_eq!(
            app.tabs[app.selected_tab].active_tool_id(),
            Some(expected_tool)
        );
    }

    let ec_bookmark = app.tabs[app.selected_tab]
        .export_url_preset_json()
        .unwrap()
        .unwrap();
    let mut restored = EllipticCurvesTab::default();
    restored
        .import_url_preset_json(Some("WeierstrassPlaygroundTool"), Some(&ec_bookmark))
        .unwrap();
    assert_eq!(
        restored.export_url_preset_json().unwrap(),
        Some(ec_bookmark)
    );

    request_open_riemannian_preset(&ctx, RiemannianPresetTarget::MeanCurvatureFlow);
    poll_cross_tab_tool_handoffs(&mut app, &ctx);
    assert_eq!(app.tabs[app.selected_tab].name(), "Geometry & Topology");
    let saved = app.tabs[app.selected_tab]
        .save_state()
        .expect("tab state serialized");
    assert!(saved.contains("RiemannianPdeStudio") || saved.contains("Riemannian PDE Studio"));
    assert!(saved.contains("MeanCurvatureSmoothing"));
}

#[cfg(feature = "physics")]
#[test]
fn test_attractor_plotter_invariants_and_one_click_handoff_to_vietoris_rips() {
    use crate::handoffs::MAX_CHAOS_LANDMARKS;
    use crate::tabs::geometry_topology::vietoris_rips::{state::VrSourceMode, VietorisRipsTool};

    let mut plotter = crate::tabs::chaos::attractors::AttractorPlotter::default();
    let lyap = plotter
        .current_lyapunov_exponent()
        .expect("finite lorenz_lyapunov");
    assert!(lyap > 0.2);
    let (c_eps, d2) = plotter
        .current_correlation_invariants()
        .expect("finite correlation invariants");
    assert!(c_eps.is_finite() && c_eps > 0.0);
    assert!(d2.is_finite() && d2 > 0.5);

    plotter.system.rho = 14.0;
    assert!(plotter.current_lyapunov_exponent().unwrap() < 0.0);

    plotter.system.rho = 28.0;
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut vr = VietorisRipsTool::default();
    let payload = plotter
        .send_landmarks_to_vietoris_rips(Some(&ctx))
        .expect("handoff succeeds");
    assert_eq!(payload.points.len(), MAX_CHAOS_LANDMARKS);

    poll_cross_tab_tool_handoffs(&mut app, &ctx);
    assert_eq!(app.tabs[app.selected_tab].name(), "Geometry & Topology");

    let _ = gui_framework::headless::run_central(&ctx, egui::RawInput::default(), |ui| {
        crate::framework::InteractiveTool::show_inside(&mut vr, ui)
    });
    assert_eq!(vr.mode, VrSourceMode::Points3D);
    assert_eq!(vr.points_3d.len(), MAX_CHAOS_LANDMARKS);
    assert!(vr.chaos.lyapunov_exponent().is_some_and(|v| v.is_finite()));
    assert!(vr.chaos.correlation_sum().is_some_and(|v| v.is_finite()));
}

fn verify_stochastic_url_roundtrip_and_palette() {
    use crate::tabs::number_theory::NumberTheoryTab;

    let tabs: Vec<Box<dyn ExplorerTab>> = vec![Box::new(NumberTheoryTab::default())];
    let mut palette = CommandPalette::default();
    palette.open();
    palette.query = "Elliptic Curve Playground".to_string();
    let ctx = egui::Context::default();
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        assert!(palette.show(ctx, &tabs).is_none());
    });

    let mut stoch_app = MathExplorerApp::default();
    let tab_idx = stoch_app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "stochastic_processes")
        .expect("Stochastic Processes tab registered");
    stoch_app.selected_tab = tab_idx;
    for tool_id in [
        "DtmcTensorWorkbenchTool",
        "CtmcQueueWorkbenchTool",
        "HmmOuWorkbenchTool",
    ] {
        assert!(stoch_app.tabs[tab_idx].select_tool_by_name(tool_id));
        let share_url = stoch_app
            .encode_current_share_url()
            .expect("encode share url");
        let hash_idx = share_url.find('#').expect("hash fragment");
        let mut stoch_restored = MathExplorerApp::default();
        assert!(stoch_restored
            .apply_share_location_strings(&share_url[hash_idx..], "", None)
            .unwrap());
        assert_eq!(
            stoch_restored.tabs[stoch_restored.selected_tab].active_tool_id(),
            Some(tool_id)
        );
    }
}

#[test]
fn test_hyperbolic_multi_pane_and_stochastic_url_roundtrip_plus_palette() {
    use crate::tabs::hyperbolic_geometry::{
        billiards_tool::HyperbolicBilliardsTool, disk_tool::HyperbolicDiskTool,
    };
    use oxidizemath::math_scalars::Complex64;
    use oxidizemath::pure_math::differential_geometry::hyperbolic::HyperbolicModel;

    crate::test_isolation::reset_thread_local_gui_mocks();
    let mut app = MathExplorerApp::default();
    let hyp_idx = app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "hyperbolic_geometry")
        .expect("hyperbolic_geometry tab registered");
    app.set_layout(ViewportLayout::SplitHorizontal);
    app.set_pane_tab(0, hyp_idx);
    app.set_pane_tab(1, hyp_idx);

    assert!(app
        .pane_tab_mut(0)
        .unwrap()
        .select_tool_by_name("HyperbolicDiskTool"));
    let disk = app
        .pane_tab_mut(0)
        .and_then(|t| t.framework_mut())
        .and_then(|f| f.active_tool.as_mut())
        .and_then(|t| t.as_any_mut())
        .and_then(|a| a.downcast_mut::<HyperbolicDiskTool>())
        .unwrap();
    disk.model = HyperbolicModel::Klein;
    let _ = disk.apply_schlafli(5, 4, 3);
    disk.apply_mobius_pan(Complex64::new(0.18, -0.11));

    assert!(app
        .pane_tab_mut(1)
        .unwrap()
        .select_tool_by_name("HyperbolicBilliardsTool"));
    let billiards = app
        .pane_tab_mut(1)
        .and_then(|t| t.framework_mut())
        .and_then(|f| f.active_tool.as_mut())
        .and_then(|t| t.as_any_mut())
        .and_then(|a| a.downcast_mut::<HyperbolicBilliardsTool>())
        .unwrap();
    billiards.p = 8;
    billiards.q = 3;
    billiards.log10_epsilon = -5.0;
    billiards.rebuild_system(true).expect("rebuild {8,3}");

    let frag = app.encode_current_share_fragment().expect("encode #ws=");
    assert!(frag.starts_with("#ws="));
    let mut restored = MathExplorerApp::default();
    assert!(restored
        .apply_share_location_strings(&frag, "", None)
        .unwrap());
    assert_eq!(restored.viewport_layout, ViewportLayout::SplitHorizontal);
    assert_eq!(
        restored.pane_tab(0).and_then(|t| t.active_tool_id()),
        Some("HyperbolicDiskTool")
    );
    assert_eq!(
        restored.pane_tab(1).and_then(|t| t.active_tool_id()),
        Some("HyperbolicBilliardsTool")
    );

    verify_stochastic_url_roundtrip_and_palette();
}
