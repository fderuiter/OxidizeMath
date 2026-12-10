#![cfg_attr(any(), verified(opt_out = "tests"))]

#[cfg(feature = "medicine")]
use crate::app::MathExplorerApp;
#[cfg(feature = "medicine")]
use crate::starter_gallery::StarterPresetMetadata;
#[cfg(feature = "medicine")]
use crate::url_state::MAX_URL_FRAGMENT_BYTES;
#[cfg(feature = "medicine")]
use wasm_bindgen_test::wasm_bindgen_test;

#[cfg(feature = "medicine")]
#[wasm_bindgen_test]
fn wasm_pharmacokinetics_starter_and_url_roundtrip() {
    let preset = inventory::iter::<StarterPresetMetadata>
        .into_iter()
        .find(|p| p.id == "pharmacokinetics_adme_starter")
        .expect("pharmacokinetics_adme_starter registered");

    let mut app = MathExplorerApp::default();
    let tab_idx = app
        .tabs
        .iter()
        .position(|t| t.url_slug() == "clinical_trials")
        .expect("clinical_trials tab exists");
    app.selected_tab = tab_idx;
    app.tabs[tab_idx]
        .framework_mut()
        .expect("framework present")
        .apply_starter_card(
            preset.title,
            preset.tool_name,
            Some(preset.generate_preset()),
        )
        .expect("starter card applies cleanly");

    let share_url = app.encode_current_share_url().unwrap();
    let hash_idx = share_url.find('#').expect("fragment delimiter present");
    let fragment = &share_url[hash_idx..];
    assert!(fragment.contains("tool=PharmacokineticsTool"));
    assert!(fragment.len() <= MAX_URL_FRAGMENT_BYTES);

    let mut restored = MathExplorerApp::default();
    assert!(restored
        .apply_share_location_strings(fragment, "", None)
        .unwrap());
    assert_eq!(
        restored.tabs[tab_idx].active_tool_id(),
        Some("PharmacokineticsTool")
    );
}

#[cfg(feature = "medicine")]
#[wasm_bindgen_test]
fn wasm_win_ratio_presets_url_roundtrip() {
    for preset_id in [
        "win_ratio_composite_starter",
        "win_ratio_weibull_prc_starter",
    ] {
        let preset = inventory::iter::<StarterPresetMetadata>
            .into_iter()
            .find(|p| p.id == preset_id)
            .expect("WinRatio starter preset registered");

        let mut app = MathExplorerApp::default();
        let tab_idx = app
            .tabs
            .iter()
            .position(|t| t.url_slug() == "clinical_trials")
            .expect("clinical_trials tab exists");
        app.selected_tab = tab_idx;
        app.tabs[tab_idx]
            .framework_mut()
            .expect("framework present")
            .apply_starter_card(
                preset.title,
                preset.tool_name,
                Some(preset.generate_preset()),
            )
            .expect("starter card applies cleanly");

        let share_url = app.encode_current_share_url().unwrap();
        let hash_idx = share_url.find('#').unwrap();
        let fragment = &share_url[hash_idx..];
        assert!(fragment.contains("tool=WinRatioTool"));
        assert!(fragment.len() <= MAX_URL_FRAGMENT_BYTES);

        let mut restored = MathExplorerApp::default();
        assert!(restored
            .apply_share_location_strings(fragment, "", None)
            .unwrap());
        assert_eq!(
            restored.tabs[tab_idx].active_tool_id(),
            Some("WinRatioTool")
        );
    }
}
