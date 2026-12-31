use super::*;
use crate::app::MathExplorerApp;
use eframe::{App, Storage};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct TestStorage {
    entries: HashMap<String, String>,
    pub(super) flushes: usize,
}

impl Storage for TestStorage {
    fn get_string(&self, key: &str) -> Option<String> {
        self.entries.get(key).cloned()
    }
    fn set_string(&mut self, key: &str, value: String) {
        self.entries.insert(key.to_string(), value);
    }
    fn remove_string(&mut self, key: &str) {
        self.entries.remove(key);
    }
    fn flush(&mut self) {
        self.flushes += 1;
    }
}

#[test]
fn test_theme_mode_roundtrips_through_visuals_and_dom_tokens() {
    let cases = [
        (ThemeMode::Dark, "dark", "dark", "#121214"),
        (ThemeMode::Light, "light", "light", "#f8f8f8"),
        (ThemeMode::HighContrast, "high-contrast", "dark", "#000000"),
        (
            ThemeMode::HighContrastLight,
            "high-contrast-light",
            "light",
            "#ffffff",
        ),
    ];
    for (mode, data_tok, scheme, hex) in cases {
        let visuals = mode.visuals();
        assert_eq!(ThemeMode::from_visuals(&visuals), mode);
        assert_eq!(SemanticPalette::from_visuals(&visuals), mode.palette());
        assert_eq!(mode.data_theme(), data_tok);
        assert_eq!(mode.color_scheme(), scheme);
        assert_eq!(mode.theme_color_hex(), hex);
        assert_eq!(ThemeMode::from_token(data_tok), Some(mode));
        assert_eq!(ThemeMode::from_token(&format!("{mode:?}")), Some(mode));
    }
    assert_eq!(ThemeMode::from_token("unknown"), None);
}

#[test]
fn test_startup_media_query_precedence() {
    use egui::Theme::{Dark, Light};
    use ThemeMode::{Dark as TD, HighContrast as THC, HighContrastLight as THCL, Light as TL};
    for fc in [false, true] {
        for mc in [false, true] {
            for pl in [false, true] {
                for sys in [None, Some(Dark), Some(Light)] {
                    let light_pref = pl || matches!(sys, Some(Light));
                    let expected = match (fc || mc, light_pref) {
                        (true, true) => THCL,
                        (true, false) => THC,
                        (false, true) => TL,
                        (false, false) => TD,
                    };
                    assert_eq!(
                        resolve_startup_theme(fc, mc, pl, sys),
                        expected,
                        "mismatch for fc={fc}, mc={mc}, pl={pl}, sys={sys:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_forced_colors_document_metadata_preserves_light_canvas() {
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::HighContrast, false, true),
        ("high-contrast", Some("dark"), "dark", "#000000")
    );
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::HighContrastLight, false, true),
        ("high-contrast-light", Some("light"), "light", "#ffffff")
    );
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::HighContrastLight, true, true),
        ("high-contrast-light", None, "dark light", "#ffffff")
    );
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::HighContrast, true, true),
        ("high-contrast", None, "dark light", "#ffffff")
    );
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::HighContrast, true, false),
        ("high-contrast", None, "dark light", "#000000")
    );
    assert_eq!(
        resolve_document_theme_metadata(ThemeMode::Light, false, true),
        ("light", Some("light"), "light", "#f8f8f8")
    );
}

#[test]
fn test_immediate_storage_writes_on_switch_undo_redo_and_session_open() {
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let mut app = MathExplorerApp::default();
    let mut frame = eframe::Frame::_new_kittest();
    let mut storage = TestStorage::default();
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        ctx.root_ui(|ui| app.ui(ui, &mut frame))
    });
    let saved_theme =
        |s: &TestStorage| extract_explicit_theme_from_json(&s.get_string(eframe::APP_KEY).unwrap());

    app.theme = ThemeMode::Light;
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        let mut mgr = std::mem::take(&mut app.session_manager);
        mgr.track_frame_changes(ctx, &app);
        app.session_manager = mgr;
        sync_theme_with_storage(&mut app, ctx, Some(&mut storage));
    });
    assert_eq!(
        (saved_theme(&storage), storage.flushes),
        (Some(ThemeMode::Light), 1)
    );

    app.split_ratio = 0.62;
    let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
        let mut mgr = std::mem::take(&mut app.session_manager);
        mgr.track_frame_changes(ctx, &app);
        app.session_manager = mgr;
    });
    app.undo();
    sync_theme_with_storage(&mut app, &ctx, Some(&mut storage));
    assert_eq!(saved_theme(&storage), Some(ThemeMode::Light));

    app.redo();
    sync_theme_with_storage(&mut app, &ctx, Some(&mut storage));
    assert_eq!(saved_theme(&storage), Some(ThemeMode::Light));

    let (tx, rx) = std::sync::mpsc::channel();
    app.session_manager.open_rx = Some(rx);
    app.session_manager.lifecycle_state = crate::app::SessionLifecycleState::AwaitingFileDialog;
    let mut hc_state = app.get_app_state();
    hc_state.theme = ThemeMode::HighContrast;
    tx.send(Ok((
        "hc.mws".into(),
        app.session_manager.create_envelope(hc_state),
    )))
    .unwrap();
    let mut mgr = std::mem::take(&mut app.session_manager);
    mgr.poll(&mut app, &ctx);
    app.session_manager = mgr;
    sync_theme_with_storage(&mut app, &ctx, Some(&mut storage));
    assert_eq!(saved_theme(&storage), Some(ThemeMode::HighContrast));
    assert_eq!(
        ctx.global_style().visuals,
        ThemeMode::HighContrast.visuals()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_high_contrast_light_renders_wcag_showcase_png() {
    let out = crate::test_isolation::unique_temp_artifact_path("high_contrast_light_preview.png");
    crate::test_rasterizer::render_ui_to_png(
        ThemeMode::HighContrastLight,
        [1120, 680],
        &out,
        |ui| {
            let p = SemanticPalette::from_visuals(ui.visuals());
            ui.heading("Modular Invariants — High Contrast Light (WCAG 2.2 AA)");
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Primary Text (#000000)").strong());
                ui.label(egui::RichText::new("Muted Label (#4A4E59)").weak());
                ui.label(egui::RichText::new("Warning").color(p.warning));
                ui.label(egui::RichText::new("Error").color(p.error));
                ui.label(egui::RichText::new("Success").color(p.success));
                let _ = ui.selectable_label(true, "Selected Tab");
            });
            ui.add_space(6.0);
            let fill = SemanticPalette::progress_bar_fill(ui.visuals(), 0.75);
            ui.add(
                egui::ProgressBar::new(0.75)
                    .fill(fill)
                    .text("Computation Progress: 75%"),
            );
            ui.add_space(8.0);
            egui_plot::Plot::new("hc_light_hasse_weil_preview")
                .legend(egui_plot::Legend::default())
                .height(520.0)
                .show(ui, |plot_ui| {
                    let upper: Vec<[f64; 2]> = (2..=97)
                        .map(|x| [x as f64, 2.0 * (x as f64).sqrt()])
                        .collect();
                    let lower: Vec<[f64; 2]> = (2..=97)
                        .map(|x| [x as f64, -2.0 * (x as f64).sqrt()])
                        .collect();
                    let trace: Vec<[f64; 2]> = (2..=97)
                        .map(|x| [x as f64, ((x as f64) * 0.7).sin() * 1.6 * (x as f64).sqrt()])
                        .collect();
                    let mean: Vec<[f64; 2]> = (2..=97)
                        .map(|x| {
                            [
                                x as f64,
                                ((x as f64) * 0.25).cos() * 0.6 * (x as f64).sqrt(),
                            ]
                        })
                        .collect();
                    plot_ui
                        .line(egui_plot::Line::new("Hasse Upper +2*sqrt(p)", upper).width(2.2_f32));
                    plot_ui
                        .line(egui_plot::Line::new("Hasse Lower -2*sqrt(p)", lower).width(2.2_f32));
                    plot_ui.line(egui_plot::Line::new("Frobenius Trace a_p", trace).width(2.0_f32));
                    plot_ui.line(egui_plot::Line::new("Normalized Mean", mean).width(2.0_f32));
                });
        },
    );
    assert!(out.exists(), "Expected PNG screenshot at {}", out.display());
}
