use egui::{Color32, Context, Event, Id, Key, Modifiers, Pos2, RawInput, Rect, accesskit, vec2};

use super::show_data_table_modal_3d;
use crate::{
    ModalLifecycle, Plot, Plot3DSeries, PlotPoints, a11y, contrast_ratio,
    data_table::DataTableState,
};

fn screen_raw() -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1024.0, 720.0))),
        ..Default::default()
    }
}

fn sample_series_3d() -> Vec<Plot3DSeries> {
    vec![
        Plot3DSeries {
            name: "Lorenz Trajectory".to_owned(),
            projected: vec![[-7.9, -8.4], [-8.0, -8.6], [-8.2, -8.8]],
            world: vec![
                [-7.9214, -8.4410, 25.9102],
                [-8.0842, -8.6615, 26.1844],
                [-8.2491, -8.8830, 26.4589],
            ],
            color: Color32::from_rgb(76, 215, 246),
        },
        Plot3DSeries {
            name: "Perturbed Twin".to_owned(),
            projected: vec![[-7.9, -8.4], [-8.0, -8.6]],
            world: vec![[-7.9100, -8.4300, 25.9000], [-8.0700, -8.6500, 26.1700]],
            color: Color32::from_rgb(255, 185, 95),
        },
    ]
}

#[test]
fn data_table_3d_exposes_semantic_table_roles_tablist_and_contrast_ring() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let plot_id = Id::new("test_3d_attractor_plot");
    let mut open = true;
    let mut state = DataTableState::default();
    let series = sample_series_3d();

    let _ = ctx.run(screen_raw(), |ctx| {
        show_data_table_modal_3d(
            ctx,
            plot_id,
            "Attractor Data Table (X, Y, Z)",
            &mut open,
            &mut state,
            &series,
        );
    });
    let out = ctx.run(screen_raw(), |ctx| {
        show_data_table_modal_3d(
            ctx,
            plot_id,
            "Attractor Data Table (X, Y, Z)",
            &mut open,
            &mut state,
            &series,
        );
    });
    let update = out
        .platform_output
        .accesskit_update
        .expect("3D data table modal must emit AccessKit update");

    let has_role = |role: accesskit::Role| update.nodes.iter().any(|(_, n)| n.role() == role);
    assert!(has_role(accesskit::Role::Table), "expected Role::Table");
    assert!(
        has_role(accesskit::Role::ColumnHeader),
        "expected Role::ColumnHeader"
    );
    assert!(
        has_role(accesskit::Role::RowHeader),
        "expected Role::RowHeader"
    );
    assert!(has_role(accesskit::Role::Row), "expected Role::Row");
    assert!(has_role(accesskit::Role::Cell), "expected Role::Cell");
    assert!(has_role(accesskit::Role::TabList), "expected Role::TabList");
    assert!(has_role(accesskit::Role::Tab), "expected Role::Tab");

    let visuals = ctx.style().visuals.clone();
    let ring = a11y::focus_ring_stroke(&visuals, visuals.selection.bg_fill);
    let resolved_bg = a11y::composite_over(visuals.selection.bg_fill, visuals.window_fill);
    assert!(
        contrast_ratio(ring.color, resolved_bg) >= 3.0,
        "3D table focus ring must meet 3.0:1 contrast"
    );
}

#[test]
fn data_table_3d_tablist_roves_with_arrow_keys() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let plot_id = Id::new("test_3d_tablist_rove");
    let mut open = true;
    let mut state = DataTableState::default();
    let series = sample_series_3d();

    let _ = ctx.run(screen_raw(), |ctx| {
        show_data_table_modal_3d(ctx, plot_id, "3D Table", &mut open, &mut state, &series);
    });
    let mut tab_focused = false;
    for _ in 0..12 {
        let mut raw = screen_raw();
        raw.events.push(Event::Key {
            key: Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        });
        let out = ctx.run(raw, |ctx| {
            show_data_table_modal_3d(ctx, plot_id, "3D Table", &mut open, &mut state, &series);
        });
        if let Some(upd) = out.platform_output.accesskit_update
            && upd
                .nodes
                .iter()
                .any(|(id, n)| *id == upd.focus && n.role() == accesskit::Role::Tab)
        {
            tab_focused = true;
            break;
        }
    }
    assert!(tab_focused, "first 3D series tab must be reachable via Tab");

    let mut right = screen_raw();
    right.events.push(Event::Key {
        key: Key::ArrowRight,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let _ = ctx.run(right, |ctx| {
        show_data_table_modal_3d(ctx, plot_id, "3D Table", &mut open, &mut state, &series);
    });
    assert_eq!(state.selected_series, 1);
}

#[test]
fn modal_lifecycle_hides_background_nodes_and_removes_focus_action() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let modal_id = Id::new("test_isolation_modal");
    let mut open = true;

    let run_frame = |ctx: &Context, open: &mut bool| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let _ = ui.button("Background Action Button");
        });
        ModalLifecycle::new(modal_id)
            .title("Foreground Modal")
            .show(ctx, open, |ui, _| {
                let _ = ui.button("Modal Inside Button");
            });
    };

    let _ = ctx.run(screen_raw(), |ctx| run_frame(ctx, &mut open));
    let out = ctx.run(screen_raw(), |ctx| run_frame(ctx, &mut open));
    let update = out.platform_output.accesskit_update.unwrap();

    let bg_btn = update
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("Background Action Button"))
        .map(|(_, n)| n)
        .expect("background button should exist in update");
    assert!(bg_btn.is_hidden(), "background node must be marked hidden");
    assert!(
        !bg_btn.supports_action(accesskit::Action::Focus),
        "background node must not support Action::Focus while modal is open"
    );

    let fg_btn = update
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("Modal Inside Button"))
        .map(|(_, n)| n)
        .expect("modal button should exist in update");
    assert!(!fg_btn.is_hidden(), "modal node must stay visible");
    assert!(
        fg_btn.supports_action(accesskit::Action::Focus),
        "modal button must stay focusable"
    );
}

#[test]
fn plot_axes_use_hover_when_fixed_and_labeled_slider_when_draggable() {
    let ctx = Context::default();
    ctx.enable_accesskit();

    let fixed_out = ctx.run(screen_raw(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            Plot::new("fixed_axes_plot")
                .allow_axis_zoom_drag(false)
                .show(ui, |plot_ui| {
                    plot_ui.line(crate::Line::new(
                        "s",
                        PlotPoints::from(vec![[0.0, 0.0], [1.0, 1.0]]),
                    ));
                });
        });
    });
    let fixed_update = fixed_out.platform_output.accesskit_update.unwrap();
    let unknown_focusable = fixed_update
        .nodes
        .iter()
        .filter(|(_, n)| {
            n.role() == accesskit::Role::Unknown && n.supports_action(accesskit::Action::Focus)
        })
        .count();
    assert_eq!(
        unknown_focusable, 0,
        "fixed plot axes must not emit focusable Role::Unknown nodes"
    );

    let drag_out = ctx.run(screen_raw(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            Plot::new("drag_axes_plot")
                .allow_axis_zoom_drag(true)
                .x_axis_label("Time")
                .y_axis_label("Amplitude")
                .show(ui, |plot_ui| {
                    plot_ui.line(crate::Line::new(
                        "s",
                        PlotPoints::from(vec![[0.0, 0.0], [1.0, 1.0]]),
                    ));
                });
        });
    });
    let drag_update = drag_out.platform_output.accesskit_update.unwrap();
    let sliders: Vec<&str> = drag_update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == accesskit::Role::Slider)
        .filter_map(|(_, n)| n.label())
        .collect();
    assert!(
        sliders.iter().any(|l| l.contains("Time")),
        "draggable X axis must expose labeled Role::Slider, got: {sliders:?}"
    );
    assert!(
        sliders.iter().any(|l| l.contains("Amplitude")),
        "draggable Y axis must expose labeled Role::Slider, got: {sliders:?}"
    );
}

#[test]
fn export_modal_hides_background_nodes_and_labels_all_controls() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let mut state = crate::ExportModalState {
        open: true,
        ..Default::default()
    };
    let config = crate::ExportModalConfig {
        window_title: "Export Plot",
        id: Id::new("test_export_modal_a11y"),
        png_filename: "plot.png",
        svg_filename: "plot.svg",
        gif_filename: "plot.gif",
    };
    let mut source = crate::CallbackExportSource {
        datasets_fn: Vec::new,
        sample_frames_fn: |_| Vec::new(),
    };

    let run = |ctx: &Context,
               state: &mut crate::ExportModalState,
               source: &mut crate::CallbackExportSource<_, _>| {
        ctx.run(screen_raw(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = ui.button("Background Behind Export");
            });
            crate::show_export_modal(ctx, state.bindings(), &config, source);
        })
    };

    let _ = run(&ctx, &mut state, &mut source);
    let out = run(&ctx, &mut state, &mut source);
    let upd = out.platform_output.accesskit_update.unwrap();

    let bg = upd
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("Background Behind Export"))
        .map(|(_, n)| n)
        .expect("background button must exist");
    assert!(bg.is_hidden(), "ExportModal must hide background nodes");
    assert!(
        !bg.supports_action(accesskit::Action::Focus),
        "ExportModal must remove Action::Focus from background nodes"
    );

    let unnamed_focusables: Vec<_> = upd
        .nodes
        .iter()
        .filter(|(_, n)| {
            !n.is_hidden()
                && n.supports_action(accesskit::Action::Focus)
                && n.label().is_none_or(|l| l.trim().is_empty())
                && n.labelled_by().is_empty()
                && n.role() != accesskit::Role::Window
        })
        .map(|(id, n)| (*id, n.role()))
        .collect();
    assert!(
        unnamed_focusables.is_empty(),
        "ExportModal must have zero unnamed focusable controls, got: {unnamed_focusables:?}"
    );
}
