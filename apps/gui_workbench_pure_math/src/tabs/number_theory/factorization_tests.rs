use super::*;
use crate::framework::InteractiveToolExt;

fn click_analyze_button(ctx: &egui::Context, tool: &mut FactorizationTool) {
    let rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(800.0, 600.0),
    ));
    let out = gui_framework::headless::run(
        ctx,
        egui::RawInput {
            screen_rect: rect,
            ..Default::default()
        },
        |ctx| tool.show(ctx),
    );
    let btn_bounds = out
        .platform_output
        .accesskit_update
        .as_ref()
        .and_then(|ak| {
            ak.nodes.iter().find_map(|(_, n)| {
                (n.role() == egui::accesskit::Role::Button && n.label() == Some("▶ Analyze"))
                    .then(|| n.bounds())
                    .flatten()
            })
        })
        .expect("Analyze button must exist");
    let pos = egui::pos2(
        ((btn_bounds.x0 + btn_bounds.x1) * 0.5) as f32,
        ((btn_bounds.y0 + btn_bounds.y1) * 0.5) as f32,
    );
    let events = vec![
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
    ];
    let _ = gui_framework::headless::run(
        ctx,
        egui::RawInput {
            screen_rect: rect,
            events,
            ..Default::default()
        },
        |ctx| tool.show(ctx),
    );
}

#[test]
fn test_factorization_synchronous_cap_and_ui_analyze() {
    assert!(factorize_bounded(0).is_err());
    assert!(factorize_bounded(1).is_err());
    assert_eq!(
        factorize_bounded(42).unwrap(),
        (42, false, vec![(2, 1), (3, 1), (7, 1)])
    );

    let max_prime = 18_446_744_073_709_551_557_u64;
    assert_eq!(
        factorize_bounded(max_prime).unwrap(),
        (max_prime, true, vec![(max_prime, 1)])
    );
    assert_eq!(
        factorize_bounded(u64::MAX).unwrap(),
        (
            u64::MAX,
            false,
            vec![
                (3, 1),
                (5, 1),
                (17, 1),
                (257, 1),
                (641, 1),
                (65_537, 1),
                (6_700_417, 1),
            ]
        )
    );

    let mut tool = FactorizationTool {
        input_text: max_prime.to_string(),
        results: None,
        selected_factor_idx: 0,
    };
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    click_analyze_button(&ctx, &mut tool);
    assert_eq!(
        tool.results,
        Some(Ok((max_prime, true, vec![(max_prime, 1)])))
    );
    assert_eq!(
        tool.export_tables()[0].rows[0][0],
        ExportCell::text(max_prime.to_string())
    );

    tool.set_test_input("18446744073709551616");
    click_analyze_button(&ctx, &mut tool);
    assert!(matches!(tool.results, Some(Err(_))));

    tool.set_test_input("60");
    assert_eq!(tool.export_tables()[0].rows.len(), 3);
    tool.set_test_input("invalid");
    assert!(tool.export_tables().is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_factorization_64bit_ui_rasterizes_prime_and_u64_max() {
    let out_dir = std::env::temp_dir();
    let prime_png = out_dir.join("factorization_64bit_max_prime.png");
    let u64_max_png = out_dir.join("factorization_64bit_u64_max.png");

    let mut tool = FactorizationTool::default();
    tool.try_load_state(r#"{"input_text":"18446744073709551557"}"#)
        .expect("largest 64-bit prime loads");
    crate::test_rasterizer::render_ui_to_png(
        crate::app::ThemeMode::Dark,
        [1100, 620],
        &prime_png,
        |ui| tool.show_inside(ui),
    );
    assert!(prime_png.is_file());

    tool.try_load_state(&format!(r#"{{"input_text":"{}"}}"#, u64::MAX))
        .expect("u64::MAX composite loads");
    crate::test_rasterizer::render_ui_to_png(
        crate::app::ThemeMode::Dark,
        [1100, 620],
        &u64_max_png,
        |ui| tool.show_inside(ui),
    );
    assert!(u64_max_png.is_file());
}
