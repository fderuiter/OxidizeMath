#![cfg(test)]
#![cfg_attr(any(), verified(opt_out = "tests"))]

#[cfg(feature = "biology")]
mod biology_shell {
    use crate::app::{MathExplorerApp, ViewportLayout, WorkspaceSessionManager};
    use crate::framework::{
        ExportFormat, ExportStatusSeverity, InteractiveToolExt, SimulationFramework,
    };
    use eframe::egui;

    fn build_biochemical_split_workspace() -> MathExplorerApp {
        let mut app = MathExplorerApp::default();
        let idx = app
            .tabs
            .iter()
            .position(|t| t.url_slug() == "biochemical")
            .unwrap();
        app.selected_tab = idx;
        app.set_layout(ViewportLayout::SplitHorizontal);
        app.set_pane_tab(1, idx);
        app.focus_pane(1);
        assert!(app
            .pane_tab_mut(0)
            .unwrap()
            .select_tool_by_name("BiochemicalDynamicsTool"));
        assert!(app
            .pane_tab_mut(1)
            .unwrap()
            .select_tool_by_name("EvolutionaryBiologyTool"));
        app.pane_tab_mut(1)
            .unwrap()
            .framework_mut()
            .unwrap()
            .import_url_preset_json(
                Some("EvolutionaryBiologyTool"),
                Some(crate::tabs::biochemical::evolution::presets::PRESET_HAWK_DOVE_ESS),
            )
            .unwrap();
        app
    }

    #[test]
    fn test_biochemical_multi_pane_workspace_url_roundtrip() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let _ = crate::url_state::take_last_copied_share_url();
        let ctx = egui::Context::default();
        let mut app = build_biochemical_split_workspace();

        app.copy_current_share_link(&ctx);
        let copied = crate::url_state::take_last_copied_share_url().unwrap();
        let ws_hash = &copied[copied.find('#').unwrap()..];
        assert!(
            ws_hash.starts_with("#ws=")
                && ws_hash.len() <= crate::url_state::MAX_URL_FRAGMENT_BYTES
        );

        let mut restored = MathExplorerApp::default();
        assert!(restored
            .apply_share_location_strings(ws_hash, "", Some(&ctx))
            .unwrap());
        assert_eq!(restored.viewport_layout, ViewportLayout::SplitHorizontal);
        assert_eq!(restored.focused_pane, 1);
        assert_eq!(
            restored.pane_tab(0).unwrap().active_tool_id(),
            Some("BiochemicalDynamicsTool")
        );
        assert_eq!(
            restored.pane_tab(1).unwrap().active_tool_id(),
            Some("EvolutionaryBiologyTool")
        );
        let restored_json = restored
            .pane_tab(1)
            .unwrap()
            .export_url_preset_json()
            .unwrap()
            .unwrap();
        assert!(
            restored_json.contains("6.0"),
            "Expected injury_cost 6.0 in {restored_json}"
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn test_hawk_dove_payoffs_match_fermi_game_preset() {
        use crate::tabs::biochemical::evolution::EvolutionaryBiologyTool;
        use crate::tabs::solid_state::ising::FermiGamePreset;

        let tool = EvolutionaryBiologyTool::default();
        assert_eq!(
            FermiGamePreset::HawkDove.payoffs(),
            tool.population().cooperator_defector_payoffs()
        );
        assert_eq!(FermiGamePreset::HawkDove.payoffs(), [1.0, 0.0, 2.0, -1.0]);
    }

    #[cfg(feature = "epidemiology")]
    #[test]
    fn test_seeded_interventions_url_state_roundtrip() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let mut source_app = MathExplorerApp::default();
        let epi_idx = source_app
            .tabs
            .iter()
            .position(|t| t.url_slug() == "epidemiology")
            .unwrap();
        source_app.selected_tab = epi_idx;
        assert!(source_app.tabs[epi_idx].select_tool_by_name("NetworkPropagationTool"));

        let custom_state = r#"{"num_nodes":48,"beta":0.25,"gamma":0.06,"seed":20261121,"budget":4,"vaccinated_nodes":[1,3],"quarantined_edges":[0,2]}"#;
        {
            let fw = source_app.tabs[epi_idx].framework_mut().unwrap();
            fw.active_tool
                .as_mut()
                .unwrap()
                .try_load_state(custom_state)
                .expect("valid custom state");
        }

        let share_url = source_app.encode_current_share_url().unwrap();
        let hash_idx = share_url.find('#').unwrap();
        let hash = &share_url[hash_idx..];

        let mut dest_app = MathExplorerApp::default();
        assert!(dest_app
            .apply_share_location_strings(hash, "", None)
            .unwrap());
        let restored = dest_app.tabs[epi_idx]
            .framework()
            .unwrap()
            .active_tool
            .as_ref()
            .unwrap()
            .save_state()
            .unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&restored).unwrap(),
            serde_json::from_str::<serde_json::Value>(custom_state).unwrap()
        );
    }

    #[cfg(feature = "physics")]
    #[test]
    fn test_mri_1000_step_parity_and_spin_echo_180_refocusing_gain() {
        use crate::framework::BranchControlAction;
        use crate::tabs::mri::MriTool;

        let mut mri_parity = MriTool::default();
        mri_parity.step_simulation();
        assert!(mri_parity.apply_counterfactual_action(BranchControlAction::SetPerturbation(0.0)));
        assert!(mri_parity.apply_counterfactual_action(BranchControlAction::ForkHere));
        for _ in 0..1_000 {
            mri_parity.step_simulation();
        }
        let p_snap = mri_parity.counterfactual_snapshot().expect("MRI parity");
        assert_eq!(p_snap.l2_separation, 0.0);
        assert_eq!(p_snap.peak_separation, 0.0);

        let mut echo_tool = MriTool::default();
        echo_tool
            .import_preset_json(crate::starter_gallery::PRESET_MRI_SPIN_ECHO_REFOCUSING)
            .expect("spin-echo preset loads");
        let echo_snap = echo_tool
            .counterfactual_snapshot()
            .expect("spin-echo snapshot");
        let echo_gain = echo_snap.primary_delta.as_ref().unwrap().raw_value;
        assert!(echo_gain > 0.15);
        assert!(echo_tool.swap_branches());
        let swapped_gain = echo_tool
            .counterfactual_snapshot()
            .unwrap()
            .primary_delta
            .unwrap()
            .raw_value;
        assert!((swapped_gain + echo_gain).abs() < 1e-9);
        assert!(echo_tool.clear_fork());
        assert!(echo_tool.counterfactual_snapshot().is_none());
    }

    #[cfg(feature = "physics")]
    #[test]
    fn test_mri_t2_intervention_zero_alloc_and_twin_exports() {
        use crate::async_sim::SimulationRunner;
        use crate::tabs::mri::runner::MriRunner;
        use crate::tabs::mri::MriTool;

        let mut fw = SimulationFramework::new("mri");
        fw.apply_starter_card(
            "MRI Spin-Echo Refocusing",
            Some("MriTool"),
            Some(crate::starter_gallery::PRESET_MRI_SPIN_ECHO_REFOCUSING),
        )
        .expect("MRI preset applies");

        let run_export = |fw: &mut SimulationFramework, format: ExportFormat| {
            let ctx = egui::Context::default();
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                ..Default::default()
            };
            let _ = gui_framework::headless::run(&ctx, raw, |ctx| {
                fw.queue_export(format);
                fw.show(ctx, "mri");
            });
        };

        run_export(&mut fw, ExportFormat::Csv);
        assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
        let csv = fw.export.queue.last_exported_content.as_deref().unwrap();
        assert!(csv.contains("Branch B") && csv.contains("Branch A"));

        run_export(&mut fw, ExportFormat::Png);
        assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
        assert!(
            fw.export
                .queue
                .last_exported_bytes
                .as_deref()
                .unwrap()
                .len()
                > 1_000
        );

        let tool = MriTool::default();
        let mut runner = MriRunner::new(
            std::sync::Arc::clone(&tool.params),
            oxidizemath::engine_linalg::Vec3::new(1.0, 0.0, 0.0),
            1.0,
        );
        runner.step_once();
        runner.process_command(crate::async_sim::SimCommand::Custom("refocus_180".into()));
        assert!(runner.has_counterfactual_twin());
        runner.step();

        oxidizemath::verified_engine::engine::VerifiedEngine::run_verified(|| {
            runner.step_branch_a();
            runner.step_branch_b();
        });
    }

    #[test]
    fn test_lenia_url_share_and_challenge_clamp_roundtrip() {
        let mut framework = SimulationFramework::new("biology");
        assert!(framework.select_tool_by_name("LeniaTool"));
        framework
            .apply_starter_card(
                "Lenia Geminium Twin",
                Some("LeniaTool"),
                Some(crate::tabs::morphogenesis::lenia::presets::PRESET_LENIA_GEMINIUM),
            )
            .expect("Geminium starter");

        let preset_json = framework
            .export_url_preset_json()
            .expect("URL preset export")
            .expect("non-empty URL preset");
        assert!(preset_json.len() < crate::url_state::MAX_DECODED_URL_STATE_BYTES);
        let share_url = framework.encode_share_url().expect("encode share URL");
        let hash_idx = share_url.find('#').expect("fragment separator");
        let fragment = &share_url[hash_idx..];

        let mut app = MathExplorerApp::default();
        assert!(app
            .apply_share_location_strings(fragment, "", None)
            .unwrap());
        let bio_idx = app
            .tabs
            .iter()
            .position(|t| t.name() == "Morphogenesis")
            .unwrap();
        assert_eq!(app.selected_tab, bio_idx);
        assert_eq!(app.tabs[bio_idx].active_tool_id(), Some("LeniaTool"));
        assert_eq!(
            app.tabs[bio_idx].export_url_preset_json().unwrap(),
            Some(preset_json)
        );
    }

    #[test]
    fn test_morphogenesis_workspace_undo_and_mws_roundtrip() {
        let ctx = egui::Context::default();
        let mut app = MathExplorerApp::default();
        let mut mgr = WorkspaceSessionManager::default();
        let morpho_idx = app
            .tabs
            .iter()
            .position(|t| t.name() == "Morphogenesis")
            .expect("Morphogenesis tab registered");
        app.selected_tab = morpho_idx;
        mgr.track_frame_changes(&ctx, &app);
        assert!(!mgr.can_undo());

        let baseline_json = app.tabs[morpho_idx].save_state().unwrap();
        app.tabs[morpho_idx].load_state(r#"{"dt":0.025,"paused":true}"#);
        mgr.track_frame_changes(&ctx, &app);
        assert!(mgr.can_undo());

        let mws = mgr.create_envelope(app.get_app_state());
        let parsed = mgr.parse_envelope(&mws).unwrap();
        assert!(parsed.tab_states["Morphogenesis"].contains("0.025"));

        let prev = mgr.pop_undo().expect("undo snapshot");
        assert_eq!(prev.tab_states["Morphogenesis"], baseline_json);
    }

    #[cfg(feature = "physics")]
    #[test]
    fn test_lbm_unified_parameter_constraints_and_telemetry_fail_fast() {
        use crate::async_sim::unified::UnifiedSimTool;
        use crate::presets::{serialize_compact_preset_envelope, PresetDialogState};
        use crate::tabs::fluid_dynamics::lattice_boltzmann::LbmUnified;
        use federated_registry::Severity;
        use std::sync::mpsc::channel;

        let mut lbm = UnifiedSimTool::<LbmUnified>::new();
        assert!(lbm.active_challenge_id().is_none());
        let lbm_baseline = lbm.save_state().expect("lbm save_state");
        for bad_lbm in [
            r#"{"viscosity": -0.1}"#,
            r#"{"viscosity": 0.001}"#,
            r#"{"viscosity": 0.9}"#,
            r#"{"params": {"viscosity": 0.001}, "atlas_visible": false}"#,
        ] {
            assert!(lbm.try_load_state(bad_lbm).is_err());
            assert_eq!(lbm.save_state().as_deref(), Some(lbm_baseline.as_str()));
        }
        assert!(lbm.try_load_state(r#"{"viscosity": 0.02}"#).is_ok());

        let _ = crate::telemetry::poll_app_telemetry();
        let mut fluid_fw = SimulationFramework::new("fluid_dynamics");
        assert!(fluid_fw.select_tool_by_name("LatticeBoltzmannTool"));
        let baseline = fluid_fw.active_tool.as_ref().unwrap().save_state().unwrap();
        let bad_env = serialize_compact_preset_envelope(
            "Lattice Boltzmann Fluid",
            "fluid_dynamics",
            serde_json::json!({"viscosity": 0.95}),
        )
        .expect("envelope");

        let mut dialog = PresetDialogState::default();
        let (tx, rx) = channel();
        dialog.import_rx.attach(rx);
        tx.send(Ok(("bad_lbm.json".to_string(), bad_env.clone())))
            .unwrap();
        let loaded = dialog.poll_pending_import(|js| {
            fluid_fw
                .active_tool
                .as_mut()
                .unwrap()
                .import_preset_json(js)
        });
        assert!(!loaded);
        assert!(dialog.toast_error.is_some());
        let events = crate::telemetry::poll_app_telemetry();
        assert!(events
            .iter()
            .any(|e| e.source == "PresetSerialization" && e.severity == Severity::Warning));
        assert!(fluid_fw
            .import_url_preset_json(Some("LatticeBoltzmannTool"), Some(&bad_env))
            .is_err());
        assert_eq!(
            fluid_fw
                .active_tool
                .as_ref()
                .unwrap()
                .save_state()
                .as_deref(),
            Some(baseline.as_str())
        );
    }
}
