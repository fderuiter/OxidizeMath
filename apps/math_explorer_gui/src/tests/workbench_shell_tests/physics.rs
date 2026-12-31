#![cfg(test)]
#![cfg_attr(any(), verified(opt_out = "tests"))]

#[cfg(feature = "physics")]
mod physics_shell {
    use crate::app::{MathExplorerApp, ViewportLayout, WorkspaceSessionManager};
    use crate::framework::{
        BranchControlAction, ExportFormat, ExportStatusSeverity, InteractiveToolExt,
        SimulationFramework,
    };
    use crate::starter_gallery::StarterPresetMetadata;
    use crate::tabs::ExplorerTab;
    use eframe::egui;

    #[cfg(feature = "epidemiology")]
    #[test]
    fn test_sir_counterfactual_zero_alloc_parity_and_exports() {
        use crate::tabs::epidemiology::sir::{SirTool, SirTwinStepper};

        let base_sir =
            oxidizemath::epidemiology::compartmental::SIRModel::new(1000.0, 1.0, 0.5, 0.1)
                .expect("valid SIR baseline");
        let mut sir_stepper = SirTwinStepper::fork_at(&base_sir, 20, 0.1, 1000.0, 0.2, 0.1, 0.0);
        sir_stepper.step_lockstep();
        oxidizemath::verified_engine::engine::VerifiedEngine::run_verified(|| {
            sir_stepper.step_lockstep();
        });

        let mut sir_parity = SirTool::default();
        sir_parity.duration = 120.0;
        sir_parity.recalculate();
        assert!(sir_parity.fork_at_day(15.0));
        sir_parity.cf.playhead_step = Some(150);
        sir_parity.step_lockstep(1_000);
        let p_snap = sir_parity
            .counterfactual_snapshot()
            .expect("SIR parity snapshot");
        assert_eq!(p_snap.l2_separation, 0.0);
        assert_eq!(p_snap.peak_separation, 0.0);

        let mut fw = SimulationFramework::new("epidemiology");
        fw.apply_starter_card(
            "SIR Lockdown Timing",
            Some("SirTool"),
            Some(crate::starter_gallery::PRESET_SIR_LOCKDOWN_TIMING),
        )
        .expect("SIR lockdown preset applies");
        for fmt in [ExportFormat::Csv, ExportFormat::Png] {
            let ctx = egui::Context::default();
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                ..Default::default()
            };
            let _ = gui_framework::headless::run(&ctx, raw, |ctx| {
                fw.queue_export(fmt);
                fw.show(ctx, "epidemiology");
            });
            assert_eq!(fw.export.status_severity, ExportStatusSeverity::Success);
        }
        assert!(fw.dispatch_branch_action(BranchControlAction::SwapBranches));
        assert!(fw.dispatch_branch_action(BranchControlAction::ClearFork));
        assert!(fw
            .active_tool
            .as_ref()
            .and_then(|t| t.counterfactual_snapshot())
            .is_none());
    }

    #[cfg(feature = "engineering")]
    #[test]
    fn test_medical_dose_split_horizontal_mws_roundtrip() {
        let mut app = MathExplorerApp::default();
        let med_idx = app
            .tabs
            .iter()
            .position(|t| t.name() == "Medical Physics")
            .expect("Medical Physics tab");
        app.set_layout(ViewportLayout::SplitHorizontal);
        app.set_pane_tab(0, med_idx);
        app.set_pane_tab(1, med_idx);
        assert!(app
            .pane_tab_mut(0)
            .unwrap()
            .framework_mut()
            .unwrap()
            .select_tool_by_name("RadarGatingTool"));
        let fw1 = app.pane_tab_mut(1).unwrap().framework_mut().unwrap();
        assert!(fw1.select_tool_by_name("DoseCalculationTool"));
        let sculpted_dose_json = fw1
            .active_tool
            .as_ref()
            .unwrap()
            .save_state()
            .expect("DoseCalculationTool state");

        let mgr = WorkspaceSessionManager::default();
        let mws = mgr.create_envelope(app.get_app_state());
        let mut restored_app = MathExplorerApp::default();
        restored_app.load_state_from_json(&mws);
        assert_eq!(
            restored_app.viewport_layout,
            ViewportLayout::SplitHorizontal
        );
        let dose_json_after = restored_app
            .pane_tab_mut(1)
            .unwrap()
            .framework_mut()
            .unwrap()
            .active_tool
            .as_ref()
            .unwrap()
            .save_state()
            .expect("restored DoseCalculationTool state");
        assert_eq!(dose_json_after, sculpted_dose_json);
    }

    #[test]
    fn test_mri_workspace_undo_and_mws_envelope() {
        let ctx = egui::Context::default();
        let mut app = MathExplorerApp::default();
        let mut mgr = WorkspaceSessionManager::default();
        let mri_idx = app
            .tabs
            .iter()
            .position(|t| t.name() == "MRI Physics")
            .expect("MRI Physics tab registered");
        app.selected_tab = mri_idx;
        mgr.track_frame_changes(&ctx, &app);
        assert!(!mgr.can_undo());

        let baseline_json = app.tabs[mri_idx].save_state().unwrap();
        app.tabs[mri_idx].load_state(r#"{"paused":true,"time_scale":6.5}"#);
        mgr.track_frame_changes(&ctx, &app);
        assert!(mgr.can_undo());

        let mws = mgr.create_envelope(app.get_app_state());
        let parsed = mgr.parse_envelope(&mws).unwrap();
        assert!(parsed.tab_states["MRI Physics"].contains("6.5"));

        let prev = mgr.pop_undo().expect("undo snapshot");
        assert_eq!(prev.tab_states["MRI Physics"], baseline_json);
    }

    fn apply_optics_preset_and_save(
        tab: &mut dyn ExplorerTab,
        tool_id: &str,
        preset_title: &str,
    ) -> String {
        assert!(tab.select_tool_by_name(tool_id));
        let preset = inventory::iter::<StarterPresetMetadata>
            .into_iter()
            .find(|p| p.domain == "optics" && p.title == preset_title)
            .unwrap_or_else(|| panic!("Missing optics preset {preset_title}"));
        tab.framework_mut()
            .expect("optics framework")
            .apply_starter_card(
                preset.title,
                preset.tool_name,
                Some(preset.generate_preset()),
            )
            .expect("apply optics preset");
        tab.framework()
            .and_then(|fw| fw.active_tool.as_ref())
            .and_then(|t| t.save_state())
            .expect("optics tool state")
    }

    #[test]
    fn optics_url_hash_and_multi_pane_workspace_roundtrip() {
        crate::test_isolation::reset_thread_local_gui_mocks();
        let mut src = MathExplorerApp::default();
        let idx = src
            .tabs
            .iter()
            .position(|t| t.url_slug() == "optics")
            .expect("optics tab auto-discovered");
        src.selected_tab = idx;
        assert!(src.tabs[idx].select_tool_by_name("FraunhoferDiffractionTool"));
        let share_url = src.encode_current_share_url().expect("encode #tab=optics");
        assert!(share_url.contains("tab=optics"));

        let hash = share_url.split('#').nth(1).unwrap_or(&share_url);
        let mut dst = MathExplorerApp::default();
        assert!(dst.apply_share_location_strings(hash, "", None).unwrap());
        assert_eq!(dst.tabs[dst.selected_tab].url_slug(), "optics");
        assert_eq!(
            dst.tabs[dst.selected_tab].active_tool_id(),
            Some("FraunhoferDiffractionTool")
        );

        src.set_layout(ViewportLayout::SplitHorizontal);
        src.set_pane_tab(0, idx);
        src.set_pane_tab(1, idx);
        src.split_ratio = 0.58;
        src.focused_pane = 1;

        let expected_p0 = apply_optics_preset_and_save(
            src.tabs[idx].as_mut(),
            "CausticsRayBenchTool",
            "Dispersive Prism",
        );
        let expected_p1 = apply_optics_preset_and_save(
            src.pane_tab_mut(1).expect("pane 1 active").as_mut(),
            "FraunhoferDiffractionTool",
            "Fraunhofer Grating",
        );
        assert_ne!(expected_p0, expected_p1);

        let frag = src.encode_current_share_fragment().expect("encode #ws=");
        assert!(frag.starts_with("#ws=") && frag.len() <= crate::url_state::MAX_URL_FRAGMENT_BYTES);

        let mut restored = MathExplorerApp::default();
        assert!(restored
            .apply_share_location_strings(&frag, "", None)
            .unwrap());
        assert_eq!(restored.viewport_layout, ViewportLayout::SplitHorizontal);
        assert_eq!(restored.focused_pane, 1);
        assert_eq!(
            restored.tabs[restored.selected_tab].active_tool_id(),
            Some("CausticsRayBenchTool")
        );
        assert_eq!(
            restored.pane_tab(1).and_then(|t| t.active_tool_id()),
            Some("FraunhoferDiffractionTool")
        );
    }

    fn find_atlas_click_pos(out: &egui::FullOutput) -> egui::Pos2 {
        let b = out
            .platform_output
            .accesskit_update
            .as_ref()
            .and_then(|u| {
                u.nodes.iter().find_map(|(_, n)| {
                    (n.role() == egui::accesskit::Role::GraphicsDocument
                        && n.label() == Some("2D Parameter Regime Atlas"))
                    .then(|| n.bounds())
                    .flatten()
                })
            })
            .expect("2D Parameter Regime Atlas canvas bounds");
        egui::pos2(
            (b.x0 + 0.686 * (b.x1 - b.x0)) as f32,
            ((b.y0 + b.y1) * 0.5) as f32,
        )
    }

    fn pointer_click_events(pos: egui::Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    }

    #[test]
    fn relativity_url_hydration_and_atlas_click_sync() {
        use crate::tabs::relativity::playground::GeodesicPlaygroundTool;
        use crate::tabs::relativity::presets;
        use crate::url_state::{UrlSyncController, URL_SYNC_DEBOUNCE_MS};
        use eframe::App as _;

        crate::test_isolation::reset_thread_local_gui_mocks();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut frame = eframe::Frame::_new_kittest();
        let mut app = MathExplorerApp::default();
        assert!(app
            .apply_share_location_strings("#tab=relativity&tool=GeodesicPlaygroundTool", "", None)
            .unwrap());
        assert_eq!(app.tabs[app.selected_tab].url_slug(), "relativity");
        {
            let fw = app.tabs[app.selected_tab].framework_mut().unwrap();
            let tool = fw.active_tool.as_mut().unwrap().as_any_mut().unwrap();
            let tool = tool.downcast_mut::<GeodesicPlaygroundTool>().unwrap();
            tool.import_preset_json(presets::PRESET_PHOTON_RING_LENSING)
                .unwrap();
            tool.atlas.set_visible(true);
            tool.state.atlas_visible = true;
        }
        let mk_input = |events: Vec<egui::Event>| egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1280.0, 800.0),
            )),
            events,
            ..Default::default()
        };
        let out0 = gui_framework::headless::run(&ctx, mk_input(Vec::new()), |c| {
            c.root_ui(|ui| app.ui(ui, &mut frame))
        });
        let pos = find_atlas_click_pos(&out0);
        let mut sync = UrlSyncController::default();
        let base_sig = app.current_url_signature();
        sync.mark_synced(base_sig, Some(app.encode_current_share_fragment().unwrap()));
        let _ = gui_framework::headless::run(&ctx, mk_input(pointer_click_events(pos)), |c| {
            c.root_ui(|ui| app.ui(ui, &mut frame))
        });
        let next_sig = app.current_url_signature();
        assert_ne!(next_sig, base_sig, "clicking atlas must bump URL signature");
        let _ = sync.poll_at_millis(next_sig, false, 100, URL_SYNC_DEBOUNCE_MS, || {
            app.encode_current_share_fragment()
        });
        let _ = sync.poll_at_millis(
            next_sig,
            false,
            100 + URL_SYNC_DEBOUNCE_MS + 20,
            URL_SYNC_DEBOUNCE_MS,
            || app.encode_current_share_fragment(),
        );
        assert!(sync
            .last_synced_fragment()
            .unwrap()
            .starts_with("#tab=relativity&tool=GeodesicPlaygroundTool&state="));
    }
}
