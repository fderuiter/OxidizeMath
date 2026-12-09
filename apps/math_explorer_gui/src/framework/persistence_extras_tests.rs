use crate::framework::InteractiveToolExt;
use crate::app::session::history_labels::{describe_history_transition, describe_restored_modes};
#[cfg(feature = "biology")]
use crate::app::state_history::AppStateFingerprint;
use crate::app::{AppState, MathExplorerApp, SharedTabJson};
use crate::framework::story_hud::ChallengeHudMode;
use crate::framework::SimulationFramework;
use crate::starter_gallery::{ChallengeMetadata, PresetStoryMetadata};
use eframe::egui;

fn make_app_state(tab_name: &str, tab_json: String) -> AppState {
    let mut state = AppState {
        selected_tab_name: Some(tab_name.to_string()),
        ..AppState::default()
    };
    state
        .tab_states
        .insert(tab_name.to_string(), SharedTabJson::from(tab_json));
    state
}

#[test]
fn test_framework_persistence_round_trips_challenge_hud_and_atlas_host() {
    let story = inventory::iter::<PresetStoryMetadata>
        .into_iter()
        .find(|s| !s.steps.is_empty());
    let challenge = inventory::iter::<ChallengeMetadata>.into_iter().next();
    let domain = story
        .map(|s| s.domain)
        .or_else(|| challenge.map(|c| c.domain))
        .unwrap_or("ODE Solvers");

    let mut framework = SimulationFramework::new(domain);
    if let Some(ch) = challenge {
        framework.challenge.active_challenge = Some(ch);
        framework.challenge.challenge_was_passed = true;
    }
    if let Some(st) = story {
        framework.challenge.challenge_hud.mode = ChallengeHudMode::Story {
            story: st,
            step_index: st.steps.len().saturating_sub(1),
            step_state: None,
        };
    }
    framework.challenge.challenge_hud.sandbox.is_open = true;
    framework.challenge.challenge_hud.sandbox.formula = "x^2 + 2*x + 1".to_string();
    framework.session.atlas_host.set_visible(true);

    let saved = framework
        .save_state()
        .expect("SimulationFramework::save_state should serialize JSON");
    let parsed: serde_json::Value = serde_json::from_str(&saved).expect("valid framework JSON");
    if let Some(ch) = challenge {
        assert_eq!(parsed["active_challenge"], ch.id);
        assert_eq!(parsed["challenge_was_passed"], true);
    }
    assert!(parsed["challenge_hud"].is_object());
    assert!(parsed["atlas_host"].is_object());

    let mut restored = SimulationFramework::new(domain);
    restored.load_state(&saved);

    if let Some(st) = story {
        match &restored.challenge.challenge_hud.mode {
            ChallengeHudMode::Story {
                story: restored_story,
                step_index,
                ..
            } => {
                assert_eq!(restored_story.id, st.id);
                assert_eq!(*step_index, st.steps.len().saturating_sub(1));
            }
            other => panic!("expected restored Story HUD mode, got {other:?}"),
        }
    }
    assert!(restored.challenge.challenge_hud.sandbox.is_open);
    assert_eq!(
        restored.challenge.challenge_hud.sandbox.formula,
        "x^2 + 2*x + 1"
    );
    assert!(restored.session.atlas_host.is_visible());
}

#[test]
fn test_same_tool_challenge_launch_undo_clears_active_challenge_and_restores_exit() {
    let Some(ch) = inventory::iter::<ChallengeMetadata>.into_iter().next() else {
        return;
    };
    let mut fw = SimulationFramework::new(ch.domain);
    assert!(fw.select_tool_by_name(ch.tool_name));
    let rev_before = fw.history_revision();
    let before_json = fw.save_state().expect("baseline snapshot");

    assert!(crate::framework::challenge::launch_challenge_by_id(&mut fw, ch.id, None).is_ok());
    assert_eq!(fw.challenge.active_challenge.map(|c| c.id), Some(ch.id));
    assert_ne!(fw.history_revision(), rev_before);
    let during_json = fw.save_state().expect("challenge snapshot");

    // Undo back to pre-challenge snapshot on the SAME tool clears active_challenge.
    fw.load_state(&before_json);
    assert!(fw.challenge.active_challenge.is_none());
    assert!(!fw.challenge.challenge_was_passed);

    // Redo restores the challenge; exiting records a distinct revision; undo restores it.
    fw.load_state(&during_json);
    assert_eq!(fw.challenge.active_challenge.map(|c| c.id), Some(ch.id));
    let rev_during = fw.history_revision();
    crate::framework::challenge::exit_active_challenge(&mut fw, None);
    assert!(fw.challenge.active_challenge.is_none());
    assert_ne!(fw.history_revision(), rev_during);
    fw.load_state(&during_json);
    assert_eq!(fw.challenge.active_challenge.map(|c| c.id), Some(ch.id));
}

#[test]
fn test_exit_story_and_sandbox_edits_bump_history_revision_and_roundtrip() {
    let Some(story) = inventory::iter::<PresetStoryMetadata>
        .into_iter()
        .find(|s| !s.steps.is_empty())
    else {
        return;
    };
    let mut fw = SimulationFramework::new(story.domain);
    let rev0 = fw.history_revision();
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Story {
        story,
        step_index: 0,
        step_state: None,
    };
    fw.bump_framework_revision();
    let rev_story = fw.history_revision();
    assert_ne!(rev_story, rev0);

    let story_json = fw.save_state().expect("story snapshot");
    fw.open_ast_sandbox("sin(2*x)");
    let rev_sandbox = fw.history_revision();
    assert_ne!(rev_sandbox, rev_story);
    let sandbox_json = fw.save_state().expect("sandbox snapshot");

    fw.clear_challenge_hud();
    assert!(matches!(
        fw.challenge.challenge_hud.mode,
        ChallengeHudMode::Inactive
    ));
    assert!(!fw.challenge.challenge_hud.sandbox.is_open);

    // Undo restores sandbox + story state.
    fw.load_state(&sandbox_json);
    assert!(fw.challenge.challenge_hud.sandbox.is_open);
    assert_eq!(fw.challenge.challenge_hud.sandbox.formula, "sin(2*x)");
    assert!(matches!(
        fw.challenge.challenge_hud.mode,
        ChallengeHudMode::Story { .. }
    ));

    // Stepping back to story-only snapshot closes sandbox cleanly.
    fw.load_state(&story_json);
    assert!(!fw.challenge.challenge_hud.sandbox.is_open);
    assert!(matches!(
        fw.challenge.challenge_hud.mode,
        ChallengeHudMode::Story { .. }
    ));
}

#[test]
fn test_per_tool_atlas_host_isolation_and_snapshot_roundtrip() {
    let atlas_tools = [
        ("energy", "CapacityFadeTool"),
        ("medical", "PharmacokineticsTool"),
        ("financial_math", "DerivativesRoughVolTool"),
        ("financial_math", "ParrondoParadoxTool"),
        ("financial_math", "YieldMicrostructureTool"),
        ("fluid_dynamics", "TurbulenceTool"),
        ("morphogenesis", "LeniaTool"),
    ];
    let mut verified_count = 0usize;
    for (domain, tool_id) in atlas_tools {
        let mut fw = SimulationFramework::new(domain);
        if !fw.select_tool_by_name(tool_id) {
            continue;
        }
        verified_count += 1;
        fw.session.atlas_host.set_visible(true);
        let rev_open = fw.history_revision();
        let open_snap = fw.save_state().expect("atlas open snapshot");

        // Switch to another tool in the same domain if available and confirm no visibility leak.
        let other_idx = fw.available_tools.iter().position(|m| m.id != tool_id);
        if let Some(idx) = other_idx {
            fw.select_tool(idx);
            assert!(
                !fw.session.atlas_host.is_visible(),
                "atlas visibility leaked from {tool_id} to sibling tool"
            );
            assert!(fw.select_tool_by_name(tool_id));
            assert!(
                fw.session.atlas_host.is_visible(),
                "atlas visibility was not preserved for {tool_id} when switching back"
            );
        }

        // Round-trip via save_state / load_state.
        let mut restored = SimulationFramework::new(domain);
        restored.load_state(&open_snap);
        assert_eq!(restored.active_tool_id(), Some(tool_id));
        assert!(restored.session.atlas_host.is_visible());
        assert_ne!(rev_open, 0);
    }
    assert!(
        verified_count > 0,
        "expected at least one FrameworkAtlasHost-enabled tool in active feature set"
    );
}

#[test]
fn test_contextual_undo_redo_labels_and_restored_status_chip_render() {
    let mut fw = SimulationFramework::new("ODE Solvers");
    let baseline = fw.save_state().expect("baseline");
    fw.challenge.challenge_hud.sandbox.is_open = true;
    fw.challenge.challenge_hud.sandbox.formula = "cos(x)".to_string();
    fw.session.atlas_host.set_visible(true);
    let with_modes = fw.save_state().expect("with modes");

    let snap_a = make_app_state("ODE Solvers", baseline);
    let snap_b = make_app_state("ODE Solvers", with_modes);

    let label = describe_history_transition(&snap_b, &snap_a);
    assert!(
        label.contains("2D Atlas") || label.contains("AST Sandbox"),
        "expected contextual history label, got: {label}"
    );
    let restored = describe_restored_modes(&snap_b)
        .expect("restored snapshot with atlas + sandbox should produce a status string");
    assert!(restored.starts_with("Restored: "));
    assert!(restored.contains("AST Sandbox"));
    assert!(restored.contains("2D Atlas"));

    let app = MathExplorerApp::default();
    let ctx = egui::Context::default();
    app.sync_workspace_history_bridge(&ctx);

    let _ = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            crate::framework::history_ui::render_workspace_history_buttons(ui);
        });
    });

    #[cfg(not(target_arch = "wasm32"))]
    {
        let out = crate::test_isolation::unique_temp_artifact_path(
            "undo_redo_challenge_atlas_preview.png",
        );
        crate::test_rasterizer::render_ui_to_png(
            crate::app::ThemeMode::Dark,
            [960, 120],
            &out,
            |ui| {
                ui.ctx().data_mut(|d| {
                    d.insert_temp(
                        egui::Id::new("WORKSPACE_HISTORY_BRIDGE"),
                        crate::app::session::shortcuts::WorkspaceHistoryBridge {
                            active: true,
                            can_undo: true,
                            can_redo: true,
                            undo_label: Some("Atlas Axes".to_string()),
                            redo_label: Some("Exit Challenge".to_string()),
                            restored_status: Some("Restored: Challenge + 2D Atlas".to_string()),
                            pending: None,
                        },
                    );
                });
                ui.horizontal(|ui| {
                    crate::framework::history_ui::render_workspace_history_buttons(ui);
                });
            },
        );
        assert!(
            out.exists(),
            "expected verification screenshot to be written"
        );
    }
}

#[test]
fn test_overlay_chrome_preserved_across_framework_load_state_and_undo() {
    let mut app = MathExplorerApp::default();
    let tab_idx = app
        .tabs
        .iter()
        .position(|t| t.framework().is_some())
        .expect("expected at least one framework-backed tab");
    app.selected_tab = tab_idx;
    let snap = AppState::extract(&app);

    let fw = app.tabs[tab_idx]
        .framework_mut()
        .expect("selected tab has framework");
    fw.show_theory_portal = true;
    fw.show_starter_gallery = true;

    snap.apply_preserving_chrome(&mut app);
    let fw_after = app.tabs[tab_idx]
        .framework()
        .expect("selected tab has framework");
    assert!(fw_after.show_theory_portal);
    assert!(fw_after.show_starter_gallery);
}

#[cfg(feature = "biology")]
#[test]
fn test_morphogenesis_playback_produces_zero_history_fingerprint_drift() {
    let mut app = MathExplorerApp::default();
    let morph_idx = app
        .tabs
        .iter()
        .position(|t| t.name().to_ascii_lowercase().contains("morphogenesis"))
        .expect("Morphogenesis tab must be registered with biology feature");
    app.selected_tab = morph_idx;
    let ctx = egui::Context::default();
    let mut frame = eframe::Frame::_new_kittest();
    let _ = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            app.tabs[morph_idx].show_inside(ui, &mut frame);
        });
    });
    let fp_before = AppStateFingerprint::capture(&app);
    assert!(fp_before.all_revisions_tracked);

    // Advance local simulation steps and render another frame while playing.
    if let Some(fw) = app.tabs[morph_idx].framework_mut() {
        if let Some(tool) = fw.active_tool.as_mut() {
            tool.step_simulation();
            tool.step_simulation();
        }
    }
    let _ = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            app.tabs[morph_idx].show_inside(ui, &mut frame);
        });
    });
    let fp_after = AppStateFingerprint::capture(&app);
    assert!(fp_after.all_revisions_tracked);
    assert!(
        fp_before.same_history_as(&fp_after),
        "Morphogenesis playback/stepping must not create spurious history snapshots"
    );
}

#[cfg(feature = "biology")]
#[test]
fn test_surface_morphogenesis_steps_produce_zero_history_fingerprint_drift() {
    use crate::framework::InteractiveTool;
    use crate::tabs::geometry_topology::surface_morphogenesis::SurfaceMorphogenesisTool;

    let mut tool = SurfaceMorphogenesisTool::default();
    let rev0 = tool.state_revision();
    assert!(rev0 > 0);
    tool.step_simulation();
    tool.step_simulation();
    assert_eq!(
        tool.state_revision(),
        rev0,
        "SurfaceMorphogenesisTool::state_revision must exclude transient step_count"
    );
}
