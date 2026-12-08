use super::*;

#[test]
fn test_disabled_table_view_button_stays_focusable_and_escape_safe() {
    use egui::{Tooltip, accesskit::Role};
    let (ctx, plot_id) = (Context::default(), Id::new("disabled_table_btn_a11y"));
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let show = |c: &Context| render_dose_image_plot(c, plot_id);
    let out = ctx.run(screen_input(), show);
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    let (_, tbl_node) = ak
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Button && n.label() == Some("Table View"))
        .expect("Disabled Table View button node");
    assert!(tbl_node.is_disabled());
    let (tbl_btn_id, _) =
        tab_to_ak_node(&ctx, Role::Button, "Table View", |raw| ctx.run(raw, show));
    assert!(Tooltip::was_tooltip_open_last_frame(&ctx, tbl_btn_id));
    let _ = ctx.run(key_input(Key::Escape), show);
    assert!(!Tooltip::was_tooltip_open_last_frame(&ctx, tbl_btn_id));
}

#[test]
fn test_empty_modal_copy_buttons_stay_focusable_and_escape_safe() {
    use egui::{Tooltip, accesskit::Role};
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let (modal_id, mut open, mut st) =
        (Id::new("empty_copy_a11y"), true, DataTableState::default());
    let _ = run_modal_with_pois(&ctx, screen_input(), modal_id, &mut open, &mut st, &[], &[]);
    let out_empty =
        run_modal_with_pois(&ctx, screen_input(), modal_id, &mut open, &mut st, &[], &[]);
    let copy_pos = find_text_center(&out_empty, "Copy TSV").unwrap();
    let clicked = click_at(&ctx, copy_pos, PointerButton::Primary, |c| {
        crate::data_table::show_data_table_modal_with_pois(
            c,
            modal_id,
            "Data Table",
            &mut open,
            &mut st,
            &[],
            &[],
        );
    });
    assert!(
        !clicked
            .platform_output
            .commands
            .iter()
            .any(|cmd| matches!(cmd, OutputCommand::CopyText(_)))
    );
    let (copy_id, _) = tab_to_ak_node(&ctx, Role::Button, "Copy TSV", |raw| {
        run_modal_with_pois(&ctx, raw, modal_id, &mut open, &mut st, &[], &[])
    });
    assert!(Tooltip::was_tooltip_open_last_frame(&ctx, copy_id));
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::Escape),
        modal_id,
        &mut open,
        &mut st,
        &[],
        &[],
    );
    assert!(!Tooltip::was_tooltip_open_last_frame(&ctx, copy_id));
    assert!(open, "First Escape must dismiss disabled-copy tooltip only");
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::Escape),
        modal_id,
        &mut open,
        &mut st,
        &[],
        &[],
    );
    assert!(!open, "Second Escape must close Data Table modal");
}

#[test]
fn test_header_and_poi_series_cell_tooltips_dismiss_on_escape_without_closing_modal() {
    use egui::{Tooltip, accesskit::Role};
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let (id, ds, pois) = (
        Id::new("cell_tooltip_escape_test"),
        sample_sir_datasets(),
        sample_pois(),
    );
    let (mut open, mut st) = (true, DataTableState::default());
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let (hdr_id, _) = tab_to_ak_node(&ctx, Role::ColumnHeader, "Susceptible", |raw| {
        run_modal_with_pois(&ctx, raw, id, &mut open, &mut st, &ds, &pois)
    });
    assert!(Tooltip::was_tooltip_open_last_frame(&ctx, hdr_id));
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::Escape),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert!(!Tooltip::was_tooltip_open_last_frame(&ctx, hdr_id));
    assert!(open, "Escape must dismiss ColumnHeader tooltip first");

    st.view_mode = crate::data_table::DataTableViewMode::CriticalPoints;
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let (series_cell, _) = tab_to_ak_node(&ctx, Role::Cell, "Susceptible Trajectory", |raw| {
        run_modal_with_pois(&ctx, raw, id, &mut open, &mut st, &ds, &pois)
    });
    assert!(Tooltip::was_tooltip_open_last_frame(&ctx, series_cell));
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::Escape),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert!(!Tooltip::was_tooltip_open_last_frame(&ctx, series_cell));
    assert!(open, "Escape must dismiss POI Series cell tooltip first");
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::Escape),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert!(!open, "Next Escape with no open tooltip closes modal");
}

#[test]
fn test_plot_scene_3d_mode_clears_log_axes_hides_2d_settings_and_keeps_exports() {
    let (ctx, id) = (Context::default(), Id::new("scene_3d_mode_plot"));
    crate::install_plot_workbench(&ctx);
    let show = |c: &Context| {
        egui::CentralPanel::default().show(c, |ui| {
            Plot::new("scene_3d")
                .id(id)
                .scene_3d_mode(true)
                .default_x_bounds(-5.0, 5.0)
                .default_y_bounds(-5.0, 5.0)
                .show(ui, |p| {
                    p.line(Line::new(
                        "wire",
                        PlotPoints::new(vec![[-4.0, -3.0], [0.0, 0.0], [4.0, 3.0]]),
                    ));
                });
        });
    };

    let _ = ctx.run(screen_input(), show);
    let mut mem = PlotMemory::load(&ctx, id).expect("PlotMemory initialized");
    mem.log_x = true;
    mem.log_y = true;
    mem.show_grid = egui::Vec2b::TRUE;
    mem.show_settings_modal = true;
    mem.transform_mut().set_log_axis(egui::Vec2b::TRUE);
    mem.store(&ctx, id);

    let out = ctx.run(screen_input(), show);
    let cleaned = PlotMemory::load(&ctx, id).expect("PlotMemory sanitized");
    assert!(!cleaned.log_x && !cleaned.log_y && !cleaned.show_settings_modal);
    assert_eq!(cleaned.show_grid, egui::Vec2b::FALSE);
    assert_eq!(cleaned.transform().log_axis(), egui::Vec2b::FALSE);
    assert!(
        cleaned
            .transform()
            .is_point_valid_for_scale(&PlotPoint::new(-4.0, -3.0))
    );

    assert!(find_text_center(&out, "Save PNG").is_some());
    assert!(find_text_center(&out, "Export CSV").is_some());
    assert!(find_text_center(&out, "Export JSON").is_some());
    assert!(find_text_center(&out, "Table View").is_some());
    assert!(find_text_center(&out, "🔧 Settings").is_none());
    assert!(find_text_center(&out, "Fit Curve").is_none());
    assert!(find_text_center(&out, "Logarithmic X-Axis").is_none());

    let menu = click_at(&ctx, pos2(640.0, 400.0), PointerButton::Secondary, show);
    assert!(find_text_center(&menu, "🔧 Plot Settings").is_none());
    assert!(find_text_center(&menu, "Fit Curve").is_none());
}

#[test]
fn test_copy_to_clipboard_emits_platform_copy_command_and_polite_status() {
    let (ctx, id) = (Context::default(), Id::new("headless_copy_test"));
    crate::install_plot_workbench(&ctx);
    let mut st = DataTableState::default();
    let payload = "X,Y\n0,1\n".to_owned();
    let out = ctx.run(screen_input(), |c| {
        crate::data_table::copy_to_clipboard(c, id, &mut st, "CSV dataset", payload.clone());
    });
    assert!(
        out.platform_output
            .commands
            .iter()
            .any(|cmd| matches!(cmd, egui::OutputCommand::CopyText(t) if t == &payload)),
        "Expected PlatformOutput CopyText command"
    );
    assert_eq!(
        st.status_message,
        Some(("Copied CSV dataset to clipboard.".to_owned(), false))
    );
    assert_eq!(
        polite_live(&ctx).as_deref(),
        Some("Copied CSV dataset to clipboard.")
    );
    assert_eq!(assertive_live(&ctx), None);
}

#[test]
fn test_unshared_series_inline_tabs_up_to_12_and_combobox_above_12_up_to_2500() {
    let (ctx, c) = (Context::default(), Color32::from_rgb(80, 160, 240));
    crate::install_plot_workbench(&ctx);
    let twelve: Vec<(String, Vec<[f64; 2]>, Color32)> = (0..crate::MAX_INLINE_SERIES_TABS)
        .map(|i| (format!("S{i}"), vec![[i as f64, (i * 2) as f64]], c))
        .collect();
    let (mut open12, mut st12) = (true, DataTableState::default());
    let id12 = Id::new("twelve_inline_tabs");
    let _ = run_modal(&ctx, screen_input(), id12, &mut open12, &mut st12, &twelve);
    let out12 = run_modal(&ctx, screen_input(), id12, &mut open12, &mut st12, &twelve);
    assert!(find_text_center(&out12, "S11 (1)").is_some());
    assert!(find_text_center(&out12, "Series (12):").is_none());

    let many: Vec<(String, Vec<[f64; 2]>, Color32)> = (0..2500)
        .map(|i| {
            (
                format!("LossCell {i}"),
                vec![[i as f64, (i as f64) * 0.5]],
                c,
            )
        })
        .collect();
    let (mut open_many, mut st_many) = (true, DataTableState::default());
    let id_many = Id::new("many_combo_selector");
    let _ = run_modal(
        &ctx,
        screen_input(),
        id_many,
        &mut open_many,
        &mut st_many,
        &many,
    );
    let out_many = run_modal(
        &ctx,
        screen_input(),
        id_many,
        &mut open_many,
        &mut st_many,
        &many,
    );
    assert!(find_text_center(&out_many, "Series (2500):").is_some());
    assert!(find_text_center(&out_many, "1/2500 · LossCell 0 (1)").is_some());
    assert!(find_text_center(&out_many, "LossCell 2499 (1)").is_none());

    let next_pos = find_text_center(&out_many, "▶").expect("Next series button");
    let _ = click_at(&ctx, next_pos, PointerButton::Primary, |sub_ctx| {
        show_data_table_modal_with_pois(
            sub_ctx,
            id_many,
            "Data Table - Many",
            &mut open_many,
            &mut st_many,
            &many,
            &[],
        );
    });
    assert_eq!(st_many.selected_series, 1);
}

#[test]
fn test_combobox_series_selector_supports_keyboard_arrow_stepping() {
    let (ctx, c) = (Context::default(), Color32::from_rgb(80, 160, 240));
    crate::install_plot_workbench(&ctx);
    let series: Vec<(String, Vec<[f64; 2]>, Color32)> = (0..20)
        .map(|i| (format!("Unshared {i}"), vec![[i as f64, 1.0]], c))
        .collect();
    let (mut open, mut st) = (true, DataTableState::default());
    let id = Id::new("combo_kbd_nav");
    let _ = run_modal(&ctx, screen_input(), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, screen_input(), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    let _ = run_modal(
        &ctx,
        key_input(Key::ArrowRight),
        id,
        &mut open,
        &mut st,
        &series,
    );
    assert_eq!(st.selected_series, 1);
    let _ = run_modal(
        &ctx,
        key_input(Key::ArrowLeft),
        id,
        &mut open,
        &mut st,
        &series,
    );
    assert_eq!(st.selected_series, 0);
}

#[test]
fn test_series_selector_bar_controls_lock_horizontal_arrows_across_tabs() {
    let (ctx, c) = (Context::default(), Color32::from_rgb(80, 160, 240));
    crate::install_plot_workbench(&ctx);
    let series: Vec<(String, Vec<[f64; 2]>, Color32)> = (0..20)
        .map(|i| (format!("Unshared {i}"), vec![[i as f64, 1.0]], c))
        .collect();
    let (mut open, mut st) = (true, DataTableState::default());
    let id = Id::new("combo_kbd_all_controls");
    let _ = run_modal(&ctx, screen_input(), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, screen_input(), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    for expected in [1, 2, 3] {
        let _ = run_modal(
            &ctx,
            key_input(Key::ArrowRight),
            id,
            &mut open,
            &mut st,
            &series,
        );
        assert_eq!(st.selected_series, expected);
    }
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    let _ = run_modal(
        &ctx,
        key_input(Key::ArrowRight),
        id,
        &mut open,
        &mut st,
        &series,
    );
    assert_eq!(st.selected_series, 4);
    let _ = run_modal(&ctx, key_input(Key::Tab), id, &mut open, &mut st, &series);
    let _ = run_modal(
        &ctx,
        key_input(Key::ArrowLeft),
        id,
        &mut open,
        &mut st,
        &series,
    );
    assert_eq!(st.selected_series, 3);
}
