use super::*;

#[test]
fn streaming_monotone_intersections_match_merged_knots_baseline() {
    // Disjoint step sizes, shared knots, near-duplicate (5e-13) knots, and endpoint touch at x = 6.0.
    let mut a: Vec<[f64; 2]> = (0..=80)
        .map(|i| {
            let x = i as f64 * 0.075;
            [x, (1.3 * x).sin()]
        })
        .collect();
    let mut b: Vec<[f64; 2]> = (0..=60)
        .map(|i| {
            let mut x = i as f64 * 0.1;
            if i == 30 {
                x += 5e-13; // within 1e-12 dedup tolerance of x = 3.0 in series a (40 * 0.075 = 3.0)
            }
            [x, (1.3 * x).cos() * 0.6]
        })
        .collect();
    // Force exact endpoint touch at x = 6.0
    let end_y = 0.25;
    *a.last_mut().unwrap() = [6.0, end_y];
    *b.last_mut().unwrap() = [6.0, end_y];

    for (min_b, max_b) in [
        ([0.0, -2.0], [6.0, 2.0]),
        ([0.8, -2.0], [4.7, 2.0]),
        ([2.9, -0.5], [6.0, 0.5]),
    ] {
        let transform = make_transform(min_b, max_b);
        let bounds = *transform.bounds();
        let expected = reference_merged_knots_intersections(&a, &b, bounds);
        let items: Vec<Box<dyn PlotItem>> = vec![
            Box::new(Line::new("Series A", a.clone())),
            Box::new(Line::new("Series B", b.clone())),
        ];
        let pois = detect_critical_points(&items, &transform);
        let actual: Vec<[f64; 2]> = pois
            .iter()
            .filter(|p| p.kind == CriticalPointKind::Intersection)
            .map(|p| p.point)
            .collect();
        assert_eq!(actual.len(), expected.len(), "bounds={bounds:?}");
        for (got, want) in actual.iter().zip(expected.iter()) {
            assert!(
                (got[0] - want[0]).abs() <= 1e-12,
                "x mismatch: {got:?} vs {want:?}"
            );
            assert!(
                (got[1] - want[1]).abs() <= 1e-12,
                "y mismatch: {got:?} vs {want:?}"
            );
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn assert_plateau_200k_latency(elapsed: std::time::Duration, label: &str) {
    let budget = if cfg!(debug_assertions) {
        std::time::Duration::from_millis(150)
    } else {
        std::time::Duration::from_millis(5)
    };
    assert!(
        elapsed < budget,
        "200k {label} detect_critical_points took {elapsed:?} (>= {budget:?})"
    );
}

#[test]
fn plateau_200k_series_detects_extrema_in_linear_time_under_5ms() {
    let mut pts = Vec::with_capacity(200_000);
    pts.push([0.0, 0.0]);
    for i in 1..100_000 {
        pts.push([i as f64, 5.0]);
    }
    pts.push([100_000.0, 2.0]);
    for i in 100_001..199_999 {
        pts.push([i as f64, -3.0]);
    }
    pts.push([199_999.0, 1.0]);

    let items: Vec<Box<dyn PlotItem>> = vec![Box::new(Line::new("Plateau200k", pts))];
    let tf = make_transform([-10.0, -10.0], [200_010.0, 10.0]);

    // Warm up instruction cache once before timing
    let _ = detect_critical_points(&items, &tf);
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_methods)]
    let start = std::time::Instant::now();
    let pois = detect_critical_points(&items, &tf);
    #[cfg(not(target_arch = "wasm32"))]
    let elapsed = start.elapsed();

    let max_poi = pois
        .iter()
        .find(|p| p.kind == CriticalPointKind::LocalMax)
        .expect("expected plateau midpoint LocalMax");
    let min_poi = pois
        .iter()
        .find(|p| p.kind == CriticalPointKind::LocalMin)
        .expect("expected plateau midpoint LocalMin");
    assert!((max_poi.point[0] - 50_000.0).abs() <= 1.0);
    assert!((max_poi.point[1] - 5.0).abs() < 1e-9);
    assert!((min_poi.point[0] - 149_999.5).abs() <= 1.0);
    assert!((min_poi.point[1] + 3.0).abs() < 1e-9);
    #[cfg(not(target_arch = "wasm32"))]
    assert_plateau_200k_latency(elapsed, "plateau");
}

#[test]
fn pairwise_intersections_skip_disjoint_y_bounds_and_series_above_cap() {
    let tf = make_transform([0.0, -20.0], [20.0, 20.0]);
    let upper = Line::new("Upper", vec![[0.0, 10.0], [10.0, 12.0]]);
    let lower = Line::new("Lower", vec![[0.0, -12.0], [10.0, -10.0]]);
    let disjoint_items: Vec<Box<dyn PlotItem>> = vec![Box::new(upper), Box::new(lower)];
    let disjoint_pois = detect_critical_points(&disjoint_items, &tf);
    assert!(
        disjoint_pois
            .iter()
            .all(|p| p.kind != CriticalPointKind::Intersection)
    );

    // 17 crossing lines (> MAX_PAIRWISE_INTERSECTION_SERIES = 16) skip O(S^2) pairwise scan
    let mut many_items: Vec<Box<dyn PlotItem>> = Vec::new();
    for idx in 0..=crate::poi::MAX_PAIRWISE_INTERSECTION_SERIES {
        let slope = (idx as f64) * 0.2 - 1.6;
        many_items.push(Box::new(Line::new(
            format!("S{idx}"),
            vec![[0.0, -slope * 5.0], [10.0, slope * 5.0]],
        )));
    }
    let capped_pois = detect_critical_points(&many_items, &tf);
    assert!(
        capped_pois
            .iter()
            .all(|p| p.kind != CriticalPointKind::Intersection)
    );
}

#[test]
fn static_frames_reuse_cached_pois_and_defer_export_primitive_materialization() {
    let ctx = egui::Context::default();
    crate::install_plot_workbench(&ctx);
    let plot_id = egui::Id::new("cached_poi_and_deferred_export_test");
    let pts = std::sync::Arc::new(vec![
        PlotPoint::new(-2.0, -1.0),
        PlotPoint::new(0.0, 2.0),
        PlotPoint::new(2.0, -1.0),
    ]);

    crate::poi::reset_detect_critical_points_call_count();
    crate::export_primitives::reset_materialized_export_primitives_call_count(&ctx);
    for _ in 0..4 {
        PlotFrameCapture::clear(&ctx);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = Plot::new("cached_poi")
                    .id(plot_id)
                    .default_x_bounds(-3.0, 3.0)
                    .default_y_bounds(-3.0, 3.0)
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new(
                            "ArcWave",
                            PlotPoints::from_shared(std::sync::Arc::clone(&pts)),
                        ));
                    });
            });
        });
    }

    assert!(
        crate::poi::detect_critical_points_call_count() <= 2,
        "expected cached POIs across static frames, got {} calls",
        crate::poi::detect_critical_points_call_count()
    );
    assert_eq!(
        crate::export_primitives::materialized_export_primitives_call_count(&ctx),
        0
    );
    let prims = crate::get_last_plot_primitives(&ctx);
    assert_eq!(prims.len(), 1);
    assert_eq!(
        crate::export_primitives::materialized_export_primitives_call_count(&ctx),
        1
    );
}

#[test]
fn chunked_plateau_preserves_y_intercept_and_nan_break_semantics() {
    // Negative-to-positive plateau crossing x = 0 must preserve YIntercept and LocalMax
    let mut cross_pts = vec![[-30.0, 1.0]];
    for x in -29..=29 {
        if x != 0 {
            cross_pts.push([x as f64, 4.0]);
        }
    }
    cross_pts.push([30.0, 1.0]);
    let tf = make_transform([-35.0, -5.0], [35.0, 10.0]);
    let pois = detect_critical_points(&[Box::new(Line::new("CrossPlateau", cross_pts))], &tf);
    assert!(
        pois.iter()
            .any(|p| p.kind == CriticalPointKind::YIntercept && (p.point[1] - 4.0).abs() < 1e-9)
    );
    assert!(
        pois.iter()
            .any(|p| p.kind == CriticalPointKind::LocalMax && p.point[0].abs() < 1e-9)
    );

    // Plateau broken by NaN must not emit a spurious extremum; terminal x = 0 emits YIntercept
    let mut nan_plateau: Vec<[f64; 2]> = (-25..=-1).map(|x| [x as f64, 3.0]).collect();
    nan_plateau.insert(0, [-26.0, 0.0]);
    nan_plateau[12] = [-14.0, f64::NAN];
    nan_plateau.push([0.0, 3.0]);
    let nan_pois = detect_critical_points(&[Box::new(Line::new("NaNPlateau", nan_plateau))], &tf);
    assert!(
        nan_pois
            .iter()
            .all(|p| p.kind != CriticalPointKind::LocalMax)
    );
    assert!(
        nan_pois
            .iter()
            .any(|p| p.kind == CriticalPointKind::YIntercept && (p.point[1] - 3.0).abs() < 1e-9)
    );
}

#[test]
fn shared_plateau_200k_series_detects_extrema_under_5ms() {
    let mut pts = Vec::with_capacity(200_000);
    pts.push([0.0, 0.0]);
    for i in 1..100_000 {
        pts.push([i as f64, 5.0]);
    }
    pts.push([100_000.0, 2.0]);
    for i in 100_001..199_999 {
        pts.push([i as f64, -3.0]);
    }
    pts.push([199_999.0, 1.0]);

    let shared = crate::SharedPoints::from(pts);
    let items: Vec<Box<dyn PlotItem>> = vec![Box::new(Line::new(
        "SharedPlateau200k",
        PlotPoints::from(shared),
    ))];
    let tf = make_transform([-10.0, -10.0], [200_010.0, 10.0]);

    let _ = detect_critical_points(&items, &tf);
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::disallowed_methods)]
    let start = std::time::Instant::now();
    let pois = detect_critical_points(&items, &tf);
    #[cfg(not(target_arch = "wasm32"))]
    let elapsed = start.elapsed();

    assert!(pois.iter().any(|p| p.kind == CriticalPointKind::LocalMax));
    assert!(pois.iter().any(|p| p.kind == CriticalPointKind::LocalMin));
    #[cfg(not(target_arch = "wasm32"))]
    assert_plateau_200k_latency(elapsed, "shared plateau");
}
