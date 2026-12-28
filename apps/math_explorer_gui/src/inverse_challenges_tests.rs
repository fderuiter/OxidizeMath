//! Integration tests for `ChallengeMetadata`, `StarterGallery` Challenges tab, Challenge HUD,
//! WCAG 2.2 AA contrast, `CalloutManager` >= 5 tools adoption, and stateless challenge URLs.
#![cfg(feature = "epidemiology")]
#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::app::{MathExplorerApp, SemanticPalette, ThemeMode};
use crate::framework::InteractiveToolExt;
use crate::framework::{ChallengeMetadata, SimulationFramework};
use crate::starter_gallery::{
    find_challenge_metadata, get_challenge_cards_for_domain, show_starter_gallery_with_challenges,
};
use crate::url_state::{
    encode_base64url, parse_share_location, MAX_DECODED_URL_STATE_BYTES, MAX_URL_FRAGMENT_BYTES,
};
use eframe::egui::{self, Color32};

fn srgb_channel_to_linear(c: u8) -> f64 {
    let v = f64::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(c: Color32) -> f64 {
    0.2126 * srgb_channel_to_linear(c.r())
        + 0.7152 * srgb_channel_to_linear(c.g())
        + 0.0722 * srgb_channel_to_linear(c.b())
}

fn contrast_ratio(fg: Color32, bg: Color32) -> f64 {
    let l1 = relative_luminance(fg);
    let l2 = relative_luminance(bg);
    let (lighter, darker) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (lighter + 0.05) / (darker + 0.05)
}

const REQUIRED_CHALLENGES: &[(&str, &str)] = &[
    ("mri", "bloch_pi_inversion"),
    ("mri", "bloch_hahn_spin_echo"),
    ("mri", "mri_kspace_radial_cs"),
    ("clinical_trials", "pk_therapeutic_window"),
    ("fluid_dynamics", "lbm_low_drag_fairing"),
    ("medical", "imrt_oar_sparing"),
    ("medical", "radar_cough_zero_miss"),
    ("quantum", "quantum_barrier_50_split"),
    ("quantum", "quantum_fabry_perot_resonance"),
    ("quantum", "quantum_subbarrier_50_split"),
    ("quantum", "quantum_double_barrier_resonance"),
    #[cfg(feature = "pure_math")]
    ("analysis", "chladni_antinodal_resonance"),
    ("epidemiology", "epidemiology_hub_vaccination"),
    ("epidemiology", "epidemiology_bridge_quarantine"),
    ("astrophysics", "astrophysics_mystery_halo_fit"),
    #[cfg(feature = "pure_math")]
    ("elliptic_curves", "hasse_weil_boundary_p23"),
    #[cfg(feature = "biology")]
    ("morphogenesis", "lenia_orbium_tail_regeneration"),
    ("game_theory", "myerson_welfare_constrained_reserve"),
    ("game_theory", "first_price_shading_equilibrium"),
    ("solid_state", "ising_critical_droplet_nucleation"),
    ("solid_state", "fermi_prisoners_dilemma_nucleation"),
];

#[test]
fn test_federated_challenge_registry_and_gallery_tab_switch() {
    let cards: Vec<_> = inventory::iter::<ChallengeMetadata>
        .into_iter()
        .map(ChallengeMetadata::to_card)
        .collect();
    assert!(
        cards.len() >= REQUIRED_CHALLENGES.len(),
        "Expected at least {} registered ChallengeMetadata entries, got {}",
        REQUIRED_CHALLENGES.len(),
        cards.len()
    );
    for &(_, required_id) in REQUIRED_CHALLENGES {
        let meta = find_challenge_metadata(required_id)
            .unwrap_or_else(|| panic!("Missing ChallengeMetadata '{required_id}'"));
        let baseline = meta.generate_baseline_state();
        let clamped = meta
            .clamp_state_json(&baseline)
            .expect("baseline state must pass clamp_state_json");
        assert!(clamped.len() <= MAX_DECODED_URL_STATE_BYTES);
    }

    for (dom, expected) in [
        ("quantum", 4),
        ("mri", 3),
        ("clinical_trials", 1),
        ("fluid_dynamics", 1),
        ("medical", 2),
        ("epidemiology", 2),
        ("astrophysics", 1),
        #[cfg(feature = "pure_math")]
        ("elliptic_curves", 1),
        #[cfg(feature = "biology")]
        ("biology", 1),
        ("game_theory", 2),
        ("solid_state", 2),
    ] {
        assert_eq!(get_challenge_cards_for_domain(dom).len(), expected, "{dom}");
    }
    #[cfg(feature = "pure_math")]
    assert_eq!(get_challenge_cards_for_domain("analysis").len(), 1);

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut open = true;
    let mri_challenges = get_challenge_cards_for_domain("mri");
    let mut show = |c: &egui::Context| {
        let _ = show_starter_gallery_with_challenges(c, "mri", &[], &mri_challenges, &mut open);
    };
    // A new window is measured invisibly on its first frame
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), &mut show);
    let out = gui_framework::headless::run(&ctx, egui::RawInput::default(), &mut show);
    let ak = out
        .platform_output
        .accesskit_update
        .expect("AccessKit nodes expected");
    assert!(ak.nodes.iter().any(|(_, n)| n
        .label()
        .unwrap_or("")
        .contains("Bloch 180° Spin Inversion")));
}

fn assert_theme_hud_contrast(theme: ThemeMode, ctx: &egui::Context) {
    let visuals = ctx.global_style().visuals.clone();
    let palette = SemanticPalette::from_visuals(&visuals);
    let bg = visuals.window_fill;
    for token in [
        palette.info,
        palette.success,
        palette.warning,
        palette.error,
        palette.muted_text,
        visuals.text_color(),
    ] {
        let ratio = contrast_ratio(token, bg);
        assert!(
            ratio >= 4.5,
            "Theme {theme:?} HUD text token contrast {ratio:.2}:1 < 4.5:1"
        );
    }
    for stroke_token in [palette.graph_edge, palette.success, palette.info] {
        let ratio = contrast_ratio(stroke_token, bg);
        assert!(
            ratio >= 3.0,
            "Theme {theme:?} HUD stroke contrast {ratio:.2}:1 < 3.0:1"
        );
    }
}

#[test]
fn test_challenge_hud_wcag_contrast_reset_and_aria_across_themes() {
    for theme in [ThemeMode::Dark, ThemeMode::Light, ThemeMode::HighContrast] {
        let ctx = egui::Context::default();
        theme.apply_to_context(&ctx);
        assert_theme_hud_contrast(theme, &ctx);

        let mut fw = SimulationFramework::new("clinical_trials");
        fw.launch_challenge_by_id("pk_therapeutic_window", Some(&ctx))
            .expect("pk_therapeutic_window must launch");
        assert_eq!(fw.active_challenge_id(), Some("pk_therapeutic_window"));
        let base_eval = fw
            .active_tool
            .as_ref()
            .and_then(|t| t.evaluate_challenge())
            .unwrap();
        assert!(!base_eval.passed, "Unsolved baseline must not start passed");

        crate::accessibility::clear_test_announcements();
        let mut solved_cfg: serde_json::Value =
            serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
        solved_cfg["dose_mg"] = serde_json::json!(165.0);
        solved_cfg["use_loading_dose"] = serde_json::json!(true);
        solved_cfg["loading_dose_mg"] = serde_json::json!(240.0);
        solved_cfg["interval_hours"] = serde_json::json!(6.0);
        fw.active_tool
            .as_mut()
            .unwrap()
            .try_load_state(&solved_cfg.to_string())
            .unwrap();
        let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
            fw.show(ctx, "clinical_trials");
        });
        let announcements = crate::accessibility::all_announcements();
        assert!(announcements
            .iter()
            .any(|(msg, prio)| msg.contains("Challenge passed") && prio == "polite"));

        fw.reset_active_challenge_baseline(Some(&ctx)).unwrap();
        assert!(
            !fw.active_tool
                .as_ref()
                .unwrap()
                .evaluate_challenge()
                .unwrap()
                .passed
        );
        fw.exit_active_challenge(Some(&ctx));
        assert!(fw.active_challenge_id().is_none());
    }
}

#[test]
fn test_stateless_challenge_urls_within_size_budget() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    for &(slug, challenge_id) in REQUIRED_CHALLENGES {
        let bare_hash = format!("#tab={slug}&challenge={challenge_id}");
        let parsed = parse_share_location(&bare_hash, "").unwrap().unwrap();
        assert_eq!(parsed.challenge.as_deref(), Some(challenge_id));

        let mut app = MathExplorerApp::default();
        assert!(app
            .apply_share_location_strings(&bare_hash, "", None)
            .unwrap());
        let active_fw = app.tabs[app.selected_tab].framework().unwrap();
        assert_eq!(active_fw.active_challenge_id(), Some(challenge_id));

        let full_url = app.encode_current_share_url().unwrap();
        let fragment = &full_url[full_url.find('#').unwrap()..];
        assert!(fragment.len() <= MAX_URL_FRAGMENT_BYTES);
        let full_params = parse_share_location(fragment, "").unwrap().unwrap();
        assert_eq!(full_params.challenge.as_deref(), Some(challenge_id));
        assert!(full_params.state_json.unwrap().len() <= MAX_DECODED_URL_STATE_BYTES);
    }
}

#[test]
fn test_tampered_challenge_url_clamps_locked_parameters() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let mut app = MathExplorerApp::default();
    app.apply_share_location_strings(
        "#tab=clinical_trials&challenge=pk_therapeutic_window",
        "",
        None,
    )
    .unwrap();
    let url = app.encode_current_share_url().unwrap();
    let frag = &url[url.find('#').unwrap()..];
    let params = parse_share_location(frag, "").unwrap().unwrap();
    let mut envelope: serde_json::Value =
        serde_json::from_str(params.state_json.as_ref().unwrap()).unwrap();
    envelope["config"]["dose_mg"] = serde_json::json!(165.0);
    envelope["config"]["interval_hours"] = serde_json::json!(6.0);
    envelope["config"]["mtc"] = serde_json::json!(95.0);
    envelope["config"]["ke"] = serde_json::json!(0.45);
    let tampered_b64 = encode_base64url(envelope.to_string().as_bytes());
    let tampered_hash = format!(
        "#tab=clinical_trials&tool=PharmacokineticsTool&challenge=pk_therapeutic_window&state={tampered_b64}"
    );

    let mut hydrated_app = MathExplorerApp::default();
    assert!(hydrated_app
        .apply_share_location_strings(&tampered_hash, "", None)
        .unwrap());
    let fw = hydrated_app.tabs[hydrated_app.selected_tab]
        .framework()
        .unwrap();
    assert_eq!(fw.active_challenge_id(), Some("pk_therapeutic_window"));
    let restored_cfg: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert_eq!(restored_cfg["dose_mg"], serde_json::json!(165.0));
    assert_eq!(restored_cfg["interval_hours"], serde_json::json!(6.0));
    assert_eq!(restored_cfg["mtc"], serde_json::json!(12.0));
    assert_eq!(restored_cfg["ke"], serde_json::json!(0.12));
    let eval = fw
        .active_tool
        .as_ref()
        .unwrap()
        .evaluate_challenge()
        .unwrap();
    assert!(eval.passed && (eval.score - 100.0).abs() < 1e-9);
}

#[cfg(feature = "pure_math")]
#[test]
fn test_callout_manager_adopted_by_at_least_five_tools() {
    use crate::async_sim::unified::UnifiedSimTool;
    use crate::framework::CalloutManager;
    use crate::tabs::analysis::ode::OdeSolverTool;
    use crate::tabs::clinical_trials::pharmacokinetics::PharmacokineticsTool;
    use crate::tabs::fluid_dynamics::lattice_boltzmann::LbmUnified;
    use crate::tabs::medical::dose::DoseCalculationTool;
    use crate::tabs::mri::MriTool;

    fn has_auto(cm: &CalloutManager) -> usize {
        usize::from(cm.callouts().iter().any(|c| c.tag.is_some()))
    }

    let ctx = egui::Context::default();
    let mut ode = OdeSolverTool::default();
    let mut mri = MriTool::default();
    let mut pk = PharmacokineticsTool::default();
    let mut lbm = UnifiedSimTool::<LbmUnified>::new();
    let mut dose = DoseCalculationTool::default();
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ode.show(ctx);
        mri.show(ctx);
        pk.show(ctx);
        lbm.show(ctx);
        dose.show(ctx);
    });
    let adopted = has_auto(&ode.callout_manager)
        + has_auto(&mri.callout_manager)
        + has_auto(&pk.callout_manager)
        + has_auto(&lbm.callout_manager)
        + has_auto(&dose.callout_manager);
    assert!(adopted >= 5);
}

fn solve_new_studio_challenge(fw: &mut SimulationFramework, id: &str) {
    let tool = fw.active_tool.as_mut().expect("active tool");
    let mut cfg: serde_json::Value = serde_json::from_str(&tool.save_state().unwrap()).unwrap();
    match id {
        "quantum_barrier_50_split" => {
            cfg["v0"] = serde_json::json!(11.35);
            cfg["width"] = serde_json::json!(0.50);
            tool.try_load_state(&cfg.to_string()).unwrap();
            for _ in 0..12 {
                tool.step_simulation();
            }
        }
        "mri_kspace_radial_cs" => {
            cfg["mask_preset"] = serde_json::json!("radial");
            cfg["radial_spokes"] = serde_json::json!(16);
            tool.try_load_state(&cfg.to_string()).unwrap();
            for _ in 0..6 {
                tool.step_simulation();
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
        }
        "radar_cough_zero_miss" => {
            cfg["clutter_window"] = serde_json::json!(56);
            cfg["kalman_process_var"] = serde_json::json!(5.0e-3);
            cfg["kalman_meas_var"] = serde_json::json!(1.0e-7);
            cfg["gating_threshold_mm"] = serde_json::json!(-4.2);
            cfg["gating_hysteresis_mm"] = serde_json::json!(0.30);
            tool.try_load_state(&cfg.to_string()).unwrap();
        }
        "epidemiology_hub_vaccination" => solve_epi_challenge_on_tool(tool, true),
        "epidemiology_bridge_quarantine" => solve_epi_challenge_on_tool(tool, false),
        "astrophysics_mystery_halo_fit" => {
            cfg["halo_kind"] = serde_json::json!("BurkertCore");
            cfg["halo_log10_mass"] = serde_json::json!(10.15);
            cfg["halo_scale_kpc"] = serde_json::json!(2.40);
            cfg["halo_concentration"] = serde_json::json!(13.0);
            tool.try_load_state(&cfg.to_string()).unwrap();
        }
        other => panic!("Unexpected challenge id {other}"),
    }
}

fn solve_epi_challenge_on_tool(tool: &mut Box<dyn crate::framework::InteractiveTool>, vax: bool) {
    use crate::oxidize_core::rng::OxidizeRng;
    use oxidizemath::epidemiology::networks::{NetworkEpidemicModel, NodeState};
    let mut cfg: serde_json::Value = serde_json::from_str(&tool.save_state().unwrap()).unwrap();
    let (n, beta, gamma, seed) = (
        cfg["num_nodes"].as_u64().unwrap() as usize,
        cfg["beta"].as_f64().unwrap(),
        cfg["gamma"].as_f64().unwrap(),
        cfg["seed"].as_u64().unwrap(),
    );
    let mut rng = OxidizeRng::new(seed);
    let probe = NetworkEpidemicModel::new_with_rng(n, beta, gamma, &mut rng);
    let p0 = probe.patient_zero().unwrap();
    if vax {
        let mut nodes: Vec<usize> = (0..n)
            .filter(|&i| probe.states()[i] == NodeState::Susceptible)
            .collect();
        nodes.sort_by_key(|&i| {
            std::cmp::Reverse((
                usize::from(probe.adjacency()[p0].contains(&i)),
                probe.active_degree(i),
            ))
        });
        nodes.truncate(5);
        cfg["vaccinated_nodes"] = serde_json::json!(nodes);
    } else {
        let mut edges: Vec<usize> = (0..probe.edges().len()).collect();
        edges.sort_by_key(|&e| {
            let [u, v] = probe.edges()[e];
            std::cmp::Reverse((
                usize::from(u == p0 || v == p0),
                probe.active_degree(u) + probe.active_degree(v),
            ))
        });
        edges.truncate(5);
        cfg["quarantined_edges"] = serde_json::json!(edges);
    }
    tool.try_load_state(&cfg.to_string()).unwrap();
    for _ in 0..90 {
        tool.step_simulation();
    }
}

#[test]
fn test_six_new_studio_challenges_start_unsolved_and_announce_aria_on_solve() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    for (domain, id) in [
        ("quantum", "quantum_barrier_50_split"),
        ("mri", "mri_kspace_radial_cs"),
        ("medical", "radar_cough_zero_miss"),
        ("epidemiology", "epidemiology_hub_vaccination"),
        ("epidemiology", "epidemiology_bridge_quarantine"),
        ("astrophysics", "astrophysics_mystery_halo_fit"),
    ] {
        let ctx = egui::Context::default();
        let mut fw = SimulationFramework::new(domain);
        fw.launch_challenge_by_id(id, Some(&ctx)).unwrap();
        let base_eval = fw
            .active_tool
            .as_ref()
            .and_then(|t| t.evaluate_challenge())
            .unwrap();
        assert!(!base_eval.passed, "{id} started solved: {base_eval:?}");

        crate::accessibility::clear_test_announcements();
        solve_new_studio_challenge(&mut fw, id);
        let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
            fw.show(ctx, domain)
        });
        let solved_eval = fw
            .active_tool
            .as_ref()
            .and_then(|t| t.evaluate_challenge())
            .unwrap();
        assert!(solved_eval.passed, "{id} did not pass: {solved_eval:?}");
        assert!(crate::accessibility::all_announcements()
            .iter()
            .any(|(msg, prio)| msg.contains("Challenge passed") && prio == "polite"));
    }
}

fn assert_locked_field_clamped(
    slug: &str,
    id: &str,
    key: &str,
    bad_val: serde_json::Value,
    expected_val: serde_json::Value,
) {
    let mut app = MathExplorerApp::default();
    app.apply_share_location_strings(&format!("#tab={slug}&challenge={id}"), "", None)
        .unwrap();
    let url = app.encode_current_share_url().unwrap();
    let params = parse_share_location(&url[url.find('#').unwrap()..], "")
        .unwrap()
        .unwrap();
    let mut env: serde_json::Value =
        serde_json::from_str(params.state_json.as_ref().unwrap()).unwrap();
    env["config"][key] = bad_val;
    let b64 = encode_base64url(env.to_string().as_bytes());
    let mut restored = MathExplorerApp::default();
    assert!(restored
        .apply_share_location_strings(&format!("#tab={slug}&challenge={id}&state={b64}"), "", None)
        .unwrap());
    let fw = restored.tabs[restored.selected_tab].framework().unwrap();
    let cfg: serde_json::Value =
        serde_json::from_str(&fw.active_tool.as_ref().unwrap().save_state().unwrap()).unwrap();
    assert_eq!(
        cfg.get(key).cloned().unwrap_or(serde_json::Value::Null),
        expected_val,
        "{id}:{key}"
    );
}

#[test]
fn test_tampered_locked_fields_clamped_across_five_studios() {
    use serde_json::{json, Value};
    crate::test_isolation::reset_thread_local_gui_mocks();
    let c = assert_locked_field_clamped;
    let (epi, hub, brg) = (
        "epidemiology",
        "epidemiology_hub_vaccination",
        "epidemiology_bridge_quarantine",
    );
    let (med, rad) = ("medical", "radar_cough_zero_miss");
    let (ast, halo) = ("astrophysics", "astrophysics_mystery_halo_fit");
    c(
        "quantum",
        "quantum_barrier_50_split",
        "k0",
        json!(9.5),
        json!(5.0),
    );
    c(
        "mri",
        "mri_kspace_radial_cs",
        "phantom",
        json!("bad"),
        json!("shepp_logan"),
    );
    c(med, rad, "system_latency_ms", json!(0.0), json!(60.0));
    c(epi, hub, "seed", json!(999), json!(20261121));
    c(epi, brg, "budget", json!(25), Value::Null);
    c(ast, halo, "distance_mpc", json!(99.0), json!(14.5));
}
