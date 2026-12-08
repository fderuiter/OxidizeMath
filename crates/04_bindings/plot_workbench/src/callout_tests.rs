use super::*;
use egui::vec2;

#[test]
fn test_callout_builder() {
    let point = PlotPoint::new(1.0, 2.0);
    let callout = Callout::new(point, "Root Point")
        .offset(vec2(10.0, -15.0))
        .leader_stroke(Stroke::new(2.0_f32, Color32::RED))
        .frame(Color32::BLACK, Stroke::new(1.0_f32, Color32::WHITE))
        .corner_radius(CornerRadius::same(4))
        .anchor(Align2::LEFT_TOP)
        .name("root_callout");

    assert_eq!(callout.target_point, point);
    assert_eq!(callout.label_offset, vec2(10.0, -15.0));
    assert_eq!(callout.leader_stroke, Stroke::new(2.0_f32, Color32::RED));
    assert_eq!(callout.frame_fill, Color32::BLACK);
    assert_eq!(callout.frame_stroke, Stroke::new(1.0_f32, Color32::WHITE));
    assert_eq!(callout.corner_radius, CornerRadius::same(4));
    assert_eq!(callout.anchor, Align2::LEFT_TOP);
    assert_eq!(PlotItem::name(&callout), "root_callout");
}

#[test]
fn test_callout_bounds() {
    let point = PlotPoint::new(-3.5, 7.2);
    let callout = Callout::new(point, "Extreme");
    let bounds = callout.bounds();
    assert_eq!(bounds.min(), [-3.5, 7.2]);
    assert_eq!(bounds.max(), [-3.5, 7.2]);
}

#[test]
fn test_callout_zero_offset() {
    let ctx = egui::Context::default();
    let _ = ctx.run(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let transform = PlotTransform::new(
                egui::Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(100.0, 100.0)),
                PlotBounds::from_min_max([0.0, 0.0], [10.0, 10.0]),
                false,
            );

            let callout = Callout::new([5.0, 5.0], "Center Point")
                .offset(Vec2::ZERO)
                .leader_stroke(Stroke::new(1.0_f32, Color32::BLUE));

            let mut shapes = Vec::new();
            callout.shapes(ui, &transform, &mut shapes);

            // With offset == 0, connection_pos == target_pos, so no leader line segment is drawn.
            // Only text (and optional frame) shape is produced.
            assert!(
                !shapes
                    .iter()
                    .any(|s| matches!(s, Shape::LineSegment { .. }))
            );
            assert!(shapes.iter().any(|s| matches!(s, Shape::Text(_))));
        });
    });
}

#[test]
fn test_callout_shapes_generation() {
    let ctx = egui::Context::default();
    let _ = ctx.run(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let transform = PlotTransform::new(
                egui::Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(100.0, 100.0)),
                PlotBounds::from_min_max([0.0, 0.0], [10.0, 10.0]),
                false,
            );

            let callout = Callout::new([2.0, 2.0], "Annotated Root")
                .offset(vec2(20.0, -20.0))
                .leader_stroke(Stroke::new(1.5_f32, Color32::RED))
                .frame(Color32::DARK_GRAY, Stroke::new(1.0_f32, Color32::WHITE));

            let mut shapes = Vec::new();
            callout.shapes(ui, &transform, &mut shapes);

            // Should generate leader line, frame rectangle, and text shape
            assert!(
                shapes
                    .iter()
                    .any(|s| matches!(s, Shape::LineSegment { .. }))
            );
            assert!(shapes.iter().any(|s| matches!(s, Shape::Rect(_))));
            assert!(shapes.iter().any(|s| matches!(s, Shape::Text(_))));
        });
    });
}

#[test]
fn test_saved_callout_creation_and_truncation() {
    let long_label = "A".repeat(200);
    let saved = SavedCallout::new([1.5, -2.5], long_label, [15.0, -25.0]);
    assert_eq!(saved.point, [1.5, -2.5]);
    assert_eq!(saved.label.len(), 128);
    assert_eq!(saved.offset, [15.0, -25.0]);

    // Empty label defaults to coordinate string
    let empty_saved = SavedCallout::new([3.0, 4.0], "", [10.0, 10.0]);
    assert_eq!(empty_saved.label, "(3.00, 4.00)");
}

#[test]
fn test_saved_callout_to_callout() {
    let saved = SavedCallout::new([10.0, 20.0], "Equilibrium", [30.0, -30.0]);
    let callout = saved_to_callout(&saved);
    assert_eq!(callout.target_point, PlotPoint::new(10.0, 20.0));
    assert_eq!(callout.label_offset, vec2(30.0, -30.0));
    assert_ne!(callout.frame_fill, Color32::TRANSPARENT);
}

fn srgb_to_linear(channel: u8) -> f64 {
    let c = f64::from(channel) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn wcag_contrast_ratio(c1: Color32, c2: Color32) -> f64 {
    let lum = |c: Color32| {
        0.2126 * srgb_to_linear(c.r())
            + 0.7152 * srgb_to_linear(c.g())
            + 0.0722 * srgb_to_linear(c.b())
    };
    let l1 = lum(c1);
    let l2 = lum(c2);
    (l1.max(l2) + 0.05) / (l1.min(l2) + 0.05)
}

fn blend_over(fg: Color32, bg: Color32) -> Color32 {
    let [fr, fg_c, fb, fa] = fg.to_srgba_unmultiplied();
    let a = f32::from(fa) / 255.0;
    let inv = 1.0 - a;
    let blend = |f: u8, b: u8| (f32::from(f) * a + f32::from(b) * inv).round() as u8;
    Color32::from_rgb(blend(fr, bg.r()), blend(fg_c, bg.g()), blend(fb, bg.b()))
}

fn high_contrast_visuals() -> egui::Visuals {
    let mut visuals = egui::Visuals::dark();
    visuals.extreme_bg_color = Color32::BLACK;
    visuals.panel_fill = Color32::BLACK;
    visuals.window_fill = Color32::BLACK;
    visuals.widgets.noninteractive.bg_fill = Color32::BLACK;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals
}

#[test]
fn test_saved_callout_wcag_contrast_across_themes_in_plot_show() {
    for (name, visuals) in [
        ("dark", egui::Visuals::dark()),
        ("light", egui::Visuals::light()),
        ("high_contrast", high_contrast_visuals()),
    ] {
        let ctx = egui::Context::default();
        ctx.set_visuals(visuals.clone());
        let mut captured_shapes = Vec::new();
        let output = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let saved = SavedCallout::new([1.0, 2.0], "Bifurcation", [25.0, -25.0]);
                egui_plot::Plot::new(format!("callout_contrast_{name}")).show(ui, |plot_ui| {
                    plot_ui.callout(saved_to_callout(&saved));
                });

                let transform = PlotTransform::new(
                    egui::Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(200.0, 200.0)),
                    PlotBounds::from_min_max([0.0, 0.0], [10.0, 10.0]),
                    false,
                );
                saved_to_callout(&saved).shapes(ui, &transform, &mut captured_shapes);
            });
        });
        assert!(!output.shapes.is_empty());

        let rect_fill = captured_shapes
            .iter()
            .find_map(|s| match s {
                Shape::Rect(r) => Some(r.fill),
                _ => None,
            })
            .expect("SavedCallout should emit a background frame RectShape");
        let text_color = captured_shapes
            .iter()
            .find_map(|s| match s {
                Shape::Text(t) => Some(t.override_text_color.unwrap_or(visuals.text_color())),
                _ => None,
            })
            .expect("SavedCallout should emit a label TextShape");

        let composite_bg = blend_over(rect_fill, visuals.extreme_bg_color);
        let ratio = wcag_contrast_ratio(text_color, composite_bg);
        assert!(
            ratio >= 4.5,
            "SavedCallout in {name} mode achieved {ratio:.2}:1 contrast (< 4.5:1)"
        );
    }
}

#[test]
fn test_unset_callout_frame_fill_resolves_from_window_fill() {
    let ctx = egui::Context::default();
    ctx.set_visuals(egui::Visuals::light());
    let _ = ctx.run(Default::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let transform = PlotTransform::new(
                egui::Rect::from_min_size(egui::pos2(0.0, 0.0), vec2(100.0, 100.0)),
                PlotBounds::from_min_max([0.0, 0.0], [10.0, 10.0]),
                false,
            );
            let callout = Callout::new([3.0, 3.0], "Light Note")
                .offset(vec2(15.0, -15.0))
                .frame_stroke(Stroke::new(1.0_f32, Color32::from_gray(90)));
            let mut shapes = Vec::new();
            callout.shapes(ui, &transform, &mut shapes);
            let rect_fill = shapes
                .iter()
                .find_map(|s| match s {
                    Shape::Rect(r) => Some(r.fill),
                    _ => None,
                })
                .expect("Framed callout should resolve unset fill from window_fill");
            let wf = ui.visuals().window_fill();
            assert_eq!(
                rect_fill.to_srgba_unmultiplied(),
                [wf.r(), wf.g(), wf.b(), 230]
            );
        });
    });
}
