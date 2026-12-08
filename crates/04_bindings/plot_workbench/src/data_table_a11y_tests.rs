use super::*;

#[test]
fn test_series_and_poi_tables_expose_accesskit_roles_and_parent_hierarchy() {
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let (id, ds, pois) = (
        Id::new("ak_hierarchy_test"),
        sample_sir_datasets(),
        sample_pois(),
    );
    let (mut open, mut st) = (true, DataTableState::default());
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let out = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let ak = out
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit tree");
    assert_table_hierarchy(
        ak,
        "Series data table",
        4,
        5,
        "Row 1 of 3: X = 0.000000, Susceptible = 9990.000000, Infected = 10.000000, Recovered = 0.000000",
    );

    st.view_mode = crate::data_table::DataTableViewMode::CriticalPoints;
    let out_poi = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let ak_poi = out_poi.platform_output.accesskit_update.as_ref().unwrap();
    assert_table_hierarchy(
        ak_poi,
        "Critical points table",
        3,
        5,
        "Critical point 1 of 2: Local Max (Infected)",
    );
}

#[test]
fn test_high_contrast_poi_dots_and_row_focus_rings_meet_3_to_1_contrast() {
    use crate::a11y::contrast_ratio;
    let visuals = high_contrast_visuals();
    let sel_bg = visuals.selection.bg_fill;
    assert!(contrast_ratio(Color32::from_rgb(128, 134, 145), sel_bg) < 2.0);

    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    ctx.set_visuals(visuals.clone());
    let (id, ds, pois) = (
        Id::new("hc_contrast_test"),
        sample_sir_datasets(),
        sample_pois(),
    );
    let mut st = DataTableState {
        view_mode: crate::data_table::DataTableViewMode::CriticalPoints,
        ..Default::default()
    };
    let mut open = true;
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let (_, out_focused) = tab_to_ak_node(
        &ctx,
        egui::accesskit::Role::Row,
        "Critical point 1 of 2",
        |raw| run_modal_with_pois(&ctx, raw, id, &mut open, &mut st, &ds, &pois),
    );
    let (mut circles, strokes) = collect_circles_and_strokes(&out_focused);
    circles.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
    assert!(circles.len() >= 2);
    assert!(
        contrast_ratio(circles[0].1, sel_bg) >= 3.0,
        "Selected HighContrast POI dot {:?} failed 3:1 on {:?}",
        circles[0].1,
        sel_bg
    );
    assert!(contrast_ratio(circles[1].1, visuals.faint_bg_color) >= 3.0);
    assert!(
        strokes
            .iter()
            .any(|s| contrast_ratio(s.color, sel_bg) >= 3.0),
        "Focused POI row must paint >= 3:1 focus ring"
    );
}

#[test]
fn test_shared_x_live_announcements_on_keys_clicks_and_clipboard() {
    use egui::accesskit::{Live, Role};
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let (id, ds, pois) = (
        Id::new("live_announce_test"),
        sample_sir_datasets(),
        sample_pois(),
    );
    let (mut open, mut st) = (true, DataTableState::default());
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let out = run_modal_with_pois(
        &ctx,
        key_input(Key::ArrowDown),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert_eq!(
        polite_live(&ctx).as_deref(),
        Some(
            "Row 2 of 3: X = 0.100000, Susceptible = 9985.500000, Infected = 13.250000, Recovered = 1.250000"
        )
    );
    let row3_pos = find_text_center(&out, "4.200000e-5").unwrap();
    let _ = click_at(&ctx, row3_pos, PointerButton::Primary, |c| {
        crate::data_table::show_data_table_modal_with_pois(
            c,
            id,
            "Data Table",
            &mut open,
            &mut st,
            &ds,
            &pois,
        );
    });
    assert_eq!(st.selected_row, 2);
    assert!(
        polite_live(&ctx)
            .as_deref()
            .is_some_and(|m| m.contains("Row 3 of 3")
                && m.contains("Infected = 16.500000")
                && m.contains("Recovered = 2.750000"))
    );

    let csv_pos = find_text_center(&out, "Copy CSV").unwrap();
    let out_copy = click_at(&ctx, csv_pos, PointerButton::Primary, |c| {
        crate::data_table::show_data_table_modal_with_pois(
            c,
            id,
            "Data Table",
            &mut open,
            &mut st,
            &ds,
            &pois,
        );
    });
    assert!(
        polite_live(&ctx)
            .as_deref()
            .is_some_and(|m| m.contains("CSV dataset"))
    );
    let ak_copy = out_copy.platform_output.accesskit_update.as_ref().unwrap();
    assert!(
        ak_copy
            .nodes
            .iter()
            .any(|(_, n)| n.role() == Role::Status && n.live() == Some(Live::Polite))
    );
}

#[test]
fn test_poi_and_clipboard_error_live_announcements() {
    use egui::accesskit::{Live, Role};
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let (id, ds, pois) = (
        Id::new("live_announce_poi_test"),
        sample_sir_datasets(),
        sample_pois(),
    );
    let (mut open, mut st) = (true, DataTableState::default());
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    ctx.data_mut(|d| {
        d.insert_temp(
            data_table_clipboard_status_id(id),
            ("Clipboard copy failed: denied".to_owned(), true),
        );
    });
    let out_err = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    assert_eq!(
        assertive_live(&ctx).as_deref(),
        Some("Clipboard copy failed: denied")
    );
    let ak_err = out_err.platform_output.accesskit_update.as_ref().unwrap();
    assert!(
        ak_err
            .nodes
            .iter()
            .any(|(_, n)| n.role() == Role::Status && n.live() == Some(Live::Assertive))
    );

    st.view_mode = crate::data_table::DataTableViewMode::CriticalPoints;
    let out_poi = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let poi2_pos = find_text_center(&out_poi, "Intersection").unwrap();
    let _ = click_at(&ctx, poi2_pos, PointerButton::Primary, |c| {
        crate::data_table::show_data_table_modal_with_pois(
            c,
            id,
            "Data Table",
            &mut open,
            &mut st,
            &ds,
            &pois,
        );
    });
    assert_eq!(st.selected_poi_row, 1);
    assert!(
        polite_live(&ctx)
            .as_deref()
            .is_some_and(|m| m.contains("Critical point 2 of 2: Intersection"))
    );
}

#[test]
fn test_mode_and_series_tablists_arrow_keys_and_live_announcements() {
    use egui::accesskit::Role;
    let ctx = Context::default();
    crate::install_plot_workbench(&ctx);
    ctx.enable_accesskit();
    let c = Color32::from_rgb(90, 160, 250);
    let ds = vec![
        ("Live".to_owned(), vec![[0.0, 1.0], [0.5, 2.0]], c),
        (
            "Snap".to_owned(),
            vec![[0.0, 1.0], [0.25, 1.5], [0.5, 2.1], [0.75, 2.8]],
            c,
        ),
    ];
    let pois = sample_pois();
    let (id, mut open, mut st) = (
        Id::new("tablist_a11y_test"),
        true,
        DataTableState::default(),
    );
    let _ = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let out = run_modal_with_pois(&ctx, screen_input(), id, &mut open, &mut st, &ds, &pois);
    let ak = out.platform_output.accesskit_update.as_ref().unwrap();
    let map: std::collections::HashMap<_, _> = ak.nodes.iter().map(|(id, n)| (*id, n)).collect();
    let tablists: Vec<_> = ak
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::TabList)
        .collect();
    assert_eq!(tablists.len(), 2, "Expected mode and series TabLists");
    for (_, tl) in &tablists {
        assert_eq!(tl.children().len(), 2);
        assert!(
            tl.children()
                .iter()
                .all(|cid| map.get(cid).is_some_and(|n| n.role() == Role::Tab))
        );
    }

    let _ = tab_to_ak_node(&ctx, Role::Tab, "Live (2)", |raw| {
        run_modal_with_pois(&ctx, raw, id, &mut open, &mut st, &ds, &pois)
    });
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::ArrowRight),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert_eq!(st.selected_series, 1);
    assert_eq!(
        polite_live(&ctx).as_deref(),
        Some("Selected series tab: Snap (4)")
    );

    let _ = tab_to_ak_node(&ctx, Role::Tab, "Series Data (2)", |raw| {
        run_modal_with_pois(&ctx, raw, id, &mut open, &mut st, &ds, &pois)
    });
    let _ = run_modal_with_pois(
        &ctx,
        key_input(Key::ArrowRight),
        id,
        &mut open,
        &mut st,
        &ds,
        &pois,
    );
    assert_eq!(
        st.view_mode,
        crate::data_table::DataTableViewMode::CriticalPoints
    );
    assert_eq!(
        polite_live(&ctx).as_deref(),
        Some("Selected Critical Points (2) tab")
    );
}
