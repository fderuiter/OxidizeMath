use super::*;
#[allow(unused_imports)]
use crate::framework::InteractiveToolExt;

const ALL_THEMES: [ThemeMode; 4] = [
    ThemeMode::Dark,
    ThemeMode::Light,
    ThemeMode::HighContrast,
    ThemeMode::HighContrastLight,
];

#[test]
fn test_semantic_palette_text_tokens_meet_wcag_aa() {
    for mode in ALL_THEMES {
        let visuals = mode.visuals();
        let p = mode.palette();
        let bgs = [
            ("panel_fill", visuals.panel_fill),
            ("window_fill", visuals.window_fill),
            ("extreme_bg_color", visuals.extreme_bg_color),
        ];
        let text_tokens = [
            ("info", p.info),
            ("success", p.success),
            ("warning", p.warning),
            ("error", p.error),
            ("fatal", p.fatal),
            ("muted_text", p.muted_text),
        ];

        for (token_name, fg) in text_tokens {
            for (bg_name, bg) in bgs {
                let ratio = contrast_ratio(fg, bg);
                assert!(
                    ratio >= 4.5,
                    "{mode:?} text token '{token_name}' against {bg_name} achieved {ratio:.2}:1 (< 4.5:1)"
                );
            }
        }

        for (token_name, fg) in [
            ("error", p.error),
            ("warning", p.warning),
            ("muted_text", p.muted_text),
        ] {
            let ratio = contrast_ratio(fg, p.error_banner_bg);
            assert!(
                ratio >= 4.5,
                "{mode:?} banner text '{token_name}' against error_banner_bg achieved {ratio:.2}:1 (< 4.5:1)"
            );
        }
    }
}

#[test]
fn test_semantic_palette_series_axes_and_strokes_meet_wcag_contrast() {
    for mode in ALL_THEMES {
        let visuals = mode.visuals();
        let p = mode.palette();
        let bgs = [
            ("panel_fill", visuals.panel_fill),
            ("extreme_bg_color", visuals.extreme_bg_color),
        ];
        let graphical_tokens = [
            ("axis_x", p.axis_x),
            ("axis_y", p.axis_y),
            ("axis_z", p.axis_z),
            ("accent", p.accent),
            ("graph_edge", p.graph_edge),
            ("node_stroke", p.node_stroke),
            ("error_banner_stroke", p.error_banner_stroke),
            ("series[0]", p.series_color(0)),
            ("series[1]", p.series_color(1)),
            ("series[2]", p.series_color(2)),
            ("series[3]", p.series_color(3)),
            ("series[4]", p.series_color(4)),
            ("series[5]", p.series_color(5)),
        ];

        for (token_name, fg) in graphical_tokens {
            for (bg_name, bg) in bgs {
                let ratio = contrast_ratio(fg, bg);
                assert!(
                    ratio >= 3.0,
                    "{mode:?} graphical token '{token_name}' against {bg_name} achieved {ratio:.2}:1 (< 3.0:1)"
                );
            }
        }
    }
}

#[test]
fn test_contrasting_text_color_guarantees_wcag_aa_across_luminance_spectrum() {
    for step in 0..=255_u8 {
        for sample in [
            egui::Color32::from_gray(step),
            egui::Color32::from_rgb(step, 0, 255 - step),
            egui::Color32::from_rgb(0, step, step / 2),
        ] {
            let fg = contrasting_text_color(sample);
            let ratio = contrast_ratio(sample, fg);
            assert!(
                ratio >= 4.5,
                "contrasting_text_color({sample:?}) -> {fg:?} yielded {ratio:.2}:1 (< 4.5:1)"
            );
        }
    }
}

fn assert_visuals_contrast(mode: ThemeMode) {
    let (v, p) = (mode.visuals(), mode.palette());
    assert_eq!(ThemeMode::from_visuals(&v), mode);
    let text_bgs = [
        ("panel", v.panel_fill),
        ("window", v.window_fill),
        ("extreme", v.extreme_bg_color),
        ("surface", p.surface_fill),
        ("code", v.code.bg_color),
    ];
    for (name, fg) in [
        ("weak_text", v.weak_text_color()),
        (
            "noninteractive.fg",
            v.widgets.noninteractive.fg_stroke.color,
        ),
        ("inactive.fg", v.widgets.inactive.fg_stroke.color),
        ("hyperlink", v.hyperlink_color),
        ("warn_fg", v.warn_fg_color),
        ("error_fg", v.error_fg_color),
    ] {
        for (bg_name, bg) in text_bgs {
            let ratio = contrast_ratio(fg, bg);
            assert!(ratio >= 4.5, "{mode:?} {name} on {bg_name}: {ratio:.2}:1");
        }
    }
    for (name, stroke) in [
        ("noninteractive.bg", v.widgets.noninteractive.bg_stroke),
        ("inactive.bg", v.widgets.inactive.bg_stroke),
    ] {
        assert!(stroke.width >= 1.0, "{mode:?} {name} must be visible");
        for bg in [v.panel_fill, v.extreme_bg_color] {
            let ratio = contrast_ratio(stroke.color, bg);
            assert!(ratio >= 3.0, "{mode:?} {name} stroke: {ratio:.2}:1");
        }
    }
    for fg in [
        v.widgets.active.fg_stroke.color,
        v.widgets.noninteractive.fg_stroke.color,
        v.widgets.inactive.fg_stroke.color,
    ] {
        let ratio = contrast_ratio(v.selection.bg_fill, fg);
        assert!(ratio >= 4.5, "{mode:?} selection fill: {ratio:.2}:1");
    }
}

#[test]
fn test_high_contrast_selection_contrast_ratio() {
    for mode in ALL_THEMES {
        assert_visuals_contrast(mode);
    }
    let hc = ThemeMode::HighContrast.visuals();
    assert_eq!(hc.selection.bg_fill, egui::Color32::from_rgb(0, 90, 158));
    assert_eq!(hc.extreme_bg_color, egui::Color32::BLACK);
    assert_eq!(
        hc.selection.stroke,
        egui::Stroke::new(2.0_f32, egui::Color32::WHITE)
    );
    assert!(contrast_ratio(hc.selection.bg_fill, hc.selection.stroke.color) >= 7.0);
    assert!(contrast_ratio(hc.panel_fill, hc.selection.stroke.color) >= 21.0);
}

#[test]
fn test_legacy_yellow_selection_fails_contrast_ratio() {
    let yellow = egui::Color32::YELLOW;
    let white = egui::Color32::WHITE;
    let ratio = contrast_ratio(yellow, white);
    // Demonstrates why legacy yellow fill violated WCAG contrast
    assert!(
        ratio < 4.5,
        "Legacy yellow on white ({ratio:.2}:1) should fail WCAG 4.5:1 requirement"
    );
}

#[cfg(feature = "ai")]
#[test]
fn test_q_table_and_tokenization_cell_labels_meet_wcag_aa() {
    for mode in ALL_THEMES {
        let visuals = mode.visuals();
        let palette = mode.palette();
        for step in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
            let bg = crate::tabs::ai::q_table_inspector::q_value_cell_color(step, &palette);
            let fg = contrasting_text_color(bg);
            let ratio = contrast_ratio(bg, fg);
            assert!(
                ratio >= 4.5,
                "{mode:?} Q-table cell t={step} achieved {ratio:.2}:1 (< 4.5:1)"
            );
        }
        for val in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            let bg = crate::tabs::ai::tokenization::embedding_cell_color(val, &palette);
            let fg = contrasting_text_color(bg);
            let ratio = contrast_ratio(bg, fg);
            assert!(
                ratio >= 4.5,
                "{mode:?} Tokenization cell val={val} achieved {ratio:.2}:1 (< 4.5:1)"
            );
        }

        let ctx = egui::Context::default();
        ctx.set_visuals(visuals);
        let mut q_tool = crate::tabs::ai::q_table_inspector::QTableInspectorTool::default();
        let mut tok_tool = crate::tabs::ai::tokenization::TokenizationTool::default();
        let _ = gui_framework::headless::run(&ctx, egui::RawInput::default(), |ctx| {
            q_tool.show(ctx);
            tok_tool.show(ctx);
        });
    }
}

fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn find_literal_color_ctor_lines(prod_part: &str, needle: &str) -> Vec<usize> {
    let stripped: String = prod_part
        .lines()
        .map(|l| l.split("//").next().unwrap_or(l))
        .collect::<Vec<_>>()
        .join("\n");
    let mut lines = Vec::new();
    let mut offset = 0;
    while let Some(pos) = stripped[offset..].find(needle) {
        let abs_pos = offset + pos;
        let after = &stripped[abs_pos + needle.len()..];
        if after
            .chars()
            .find(|c| !c.is_whitespace())
            .is_some_and(|c| c.is_ascii_digit())
        {
            let line_no = stripped[..abs_pos].bytes().filter(|&b| b == b'\n').count() + 1;
            lines.push(line_no);
        }
        offset = abs_pos + needle.len();
    }
    lines
}

fn collect_gui_and_plot_sources() -> (std::path::PathBuf, Vec<std::path::PathBuf>) {
    let manifest_dir_raw =
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");
    let manifest_dir = std::path::Path::new(&manifest_dir_raw);
    let workspace_root = oxidize_traceability::workspace::find_workspace_root_from(manifest_dir)
        .expect("workspace root");
    let mut files = Vec::new();
    collect_rs_files(&manifest_dir.join("src"), &mut files);
    collect_rs_files(
        &workspace_root.join("crates/04_bindings/egui_plot/src"),
        &mut files,
    );
    (workspace_root, files)
}

fn scan_file_for_hardcoded_colors(rel_str: &str, content: &str, out: &mut Vec<String>) {
    const BANNED: &[&str] = &[
        "Color32::YELLOW",
        "Color32::LIGHT_BLUE",
        "Color32::LIGHT_GREEN",
        "Color32::LIGHT_RED",
        "Color32::LIGHT_GRAY",
        "Color32::GOLD",
        "Color32::GREEN",
        "Color32::RED",
        "Color32::BLUE",
        "Color32::DARK_BLUE",
        "Color32::GRAY",
        "Color32::DARK_GRAY",
        "Color32::DARK_RED",
        "Color32::KHAKI",
        "Color32::BROWN",
    ];
    let prod = content.split("#[cfg(test)]").next().unwrap_or(content);
    for (idx, line) in prod.lines().enumerate() {
        let code = line.split("//").next().unwrap_or(line);
        for banned in BANNED {
            if code.contains(banned) {
                out.push(format!("{rel_str}:{}: {banned}", idx + 1));
            }
        }
    }
    for ln in find_literal_color_ctor_lines(prod, "Color32::from_gray(") {
        out.push(format!("{rel_str}:{ln}: Color32::from_gray(literal)"));
    }
    if rel_str.contains("math_explorer_gui/") {
        for ln in find_literal_color_ctor_lines(prod, "Color32::from_rgb(") {
            out.push(format!("{rel_str}:{ln}: Color32::from_rgb(literal)"));
        }
    }
}

#[test]
fn test_no_unguarded_hardcoded_color32_regressions() {
    assert_eq!(
        find_literal_color_ctor_lines(
            "let a = egui::Color32::from_rgb(\n 200, 50, 50);\nlet b = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);",
            "Color32::from_rgb(",
        ),
        vec![1]
    );
    assert_eq!(
        find_literal_color_ctor_lines("let g = Color32::from_gray(50);", "Color32::from_gray("),
        vec![1]
    );
    let (workspace_root, files) = collect_gui_and_plot_sources();
    let mut violations = Vec::new();
    for file in files {
        let rel = file.strip_prefix(&workspace_root).unwrap_or(&file);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if rel_str.contains("test")
            || rel_str.ends_with("app/palette.rs")
            || rel_str.ends_with("app/theme.rs")
        {
            continue;
        }
        let content = std::fs::read_to_string(&file).expect("read source file");
        scan_file_for_hardcoded_colors(&rel_str, &content, &mut violations);
    }
    assert!(
        violations.is_empty(),
        "Found unguarded hardcoded Color32 constants (use SemanticPalette instead):\n{}",
        violations.join("\n")
    );
}

#[cfg(all(feature = "pure_math", feature = "physics", feature = "biology"))]
fn assert_visible_on_black(pixels: &[egui::Color32]) {
    assert!(pixels
        .iter()
        .all(|&c| contrast_ratio(c, egui::Color32::BLACK) >= 3.0));
}

#[cfg(all(feature = "pure_math", feature = "physics", feature = "biology"))]
#[test]
fn test_high_contrast_rasters_and_progress_bars_meet_wcag() {
    for mode in ALL_THEMES {
        let v = mode.visuals();
        let text_fg = v.selection.stroke.color;
        assert!(contrast_ratio(v.extreme_bg_color, text_fg) >= 4.5);
        assert!(contrast_ratio(v.selection.bg_fill, text_fg) >= 4.5);
        for elasticity in [0.0, 0.5, 1.5, 2.5] {
            let fill = SemanticPalette::progress_bar_fill(&v, elasticity);
            assert!(
                contrast_ratio(fill, text_fg) >= 4.5,
                "{mode:?} progress_bar_fill({elasticity}) vs text < 4.5:1"
            );
            assert!(
                contrast_ratio(fill, v.panel_fill) >= 3.0,
                "{mode:?} progress_bar_fill({elasticity}) vs panel_fill < 3.0:1"
            );
            assert!(
                contrast_ratio(fill, v.extreme_bg_color) >= 3.0,
                "{mode:?} progress_bar_fill({elasticity}) vs extreme_bg < 3.0:1"
            );
        }
    }
    for (idx, &c) in plot_workbench::export::EXPORT_PALETTE.iter().enumerate() {
        assert!(
            contrast_ratio(c, egui::Color32::WHITE) >= 3.0,
            "EXPORT_PALETTE[{idx}] contrast on WHITE < 3.0:1"
        );
    }

    let black = egui::Color32::BLACK;
    let hc_palette = ThemeMode::HighContrast.palette();
    for spin in [-1_i8, 1_i8] {
        let c = crate::tabs::solid_state::ising::ising_spin_color(spin, &hc_palette);
        assert!(contrast_ratio(c, black) >= 3.0);
    }

    let (mut lookup, mut ulam_px) = (Vec::new(), Vec::new());
    crate::tabs::number_theory::prime_spiral::PrimeSpiralWidget::populate_ulam_pixels(
        21,
        ThemeMode::HighContrast,
        &mut lookup,
        &mut ulam_px,
    );
    for px in ulam_px.into_iter().filter(|&c| c != black) {
        assert!(contrast_ratio(px, black) >= 3.0);
    }

    let dose = crate::tabs::medical::dose::DoseCalculationTool::default()
        .compute_dose_image_for_contrast(true);
    assert_visible_on_black(dose.pixels());

    let morpho = crate::tabs::morphogenesis::MorphogenesisTool::plot_concentration_with_contrast(
        &[0.0, 0.25, 0.5, 0.75, 1.0],
        5,
        1,
        true,
    );
    assert_visible_on_black(morpho.pixels());

    for iter in 0..50_u32 {
        let c = crate::tabs::chaos::fractals::map_iter_to_color32(iter, 50, true);
        assert!(contrast_ratio(c, black) >= 3.0);
    }
}

#[test]
fn test_extract_explicit_theme_supports_raw_and_versioned_envelope() {
    use crate::app::{MathExplorerApp, WorkspaceSessionManager};
    let mut app = MathExplorerApp {
        theme: ThemeMode::Light,
        ..Default::default()
    };
    let raw = app.save_state_to_json();
    assert_eq!(
        extract_explicit_theme_from_json(&raw),
        Some(ThemeMode::Light)
    );
    assert_eq!(
        extract_explicit_theme_from_json(&format!("\u{FEFF}{raw}")),
        Some(ThemeMode::Light)
    );

    app.theme = ThemeMode::HighContrast;
    let env = WorkspaceSessionManager::default().create_envelope(app.get_app_state());
    assert_eq!(
        extract_explicit_theme_from_json(&env),
        Some(ThemeMode::HighContrast)
    );

    for invalid in [
        r#"{"schema_version":"2.0","app_state":{"theme":"Light"}}"#,
        "{ invalid",
        r#"{"selected_tab":0}"#,
    ] {
        assert_eq!(extract_explicit_theme_from_json(invalid), None);
    }
}

#[test]
fn test_creation_context_startup_theme_and_saved_override() {
    use crate::app::MathExplorerApp;
    use eframe::{App, Storage};
    crate::test_isolation::reset_thread_local_gui_mocks();
    let ctx = egui::Context::default();
    let raw_in = egui::RawInput {
        system_theme: Some(egui::Theme::Light),
        ..Default::default()
    };
    let _ = gui_framework::headless::run(&ctx, raw_in, |_| {});

    let cold_app = MathExplorerApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()));
    assert_eq!(cold_app.theme, ThemeMode::Light);
    assert_eq!(ctx.global_style().visuals, ThemeMode::Light.visuals());

    let mut storage = super::tests::TestStorage::default();
    let mut saved = MathExplorerApp {
        theme: ThemeMode::HighContrast,
        ..Default::default()
    };
    saved.save(&mut storage);
    let mut cc_warm = eframe::CreationContext::_new_kittest(ctx.clone());
    cc_warm.storage = Some(&storage);
    assert_eq!(
        MathExplorerApp::new(&cc_warm).theme,
        ThemeMode::HighContrast
    );
    assert_eq!(
        ctx.global_style().visuals,
        ThemeMode::HighContrast.visuals()
    );

    storage.set_string(eframe::APP_KEY, "{ broken json".to_string());
    let mut cc_corrupt = eframe::CreationContext::_new_kittest(ctx.clone());
    cc_corrupt.storage = Some(&storage);
    assert_eq!(MathExplorerApp::new(&cc_corrupt).theme, ThemeMode::Light);
}
