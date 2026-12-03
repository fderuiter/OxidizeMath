// [cite:math_commons]
use super::*;

#[test]
#[verified_engine::verified]
fn test_hermite_threshold_crossing_sub_segment_accuracy() {
    let xs: Vec<f64> = (0..=20).map(|i| i as f64 * 0.25).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
    let paired = (xs.as_slice(), ys.as_slice());

    let mut crossings = [0.0_f64; 8];
    let n = threshold_crossings_into(&paired, 0.5, &mut crossings);
    assert!(n >= 2);
    let exact_first = std::f64::consts::FRAC_PI_6;
    assert!((crossings[0] - exact_first).abs() < 5e-4);

    let closest = closest_threshold_crossing(&paired, 0.0, 3.0).expect("pi crossing");
    assert!((closest - std::f64::consts::PI).abs() < 5e-4);
}

#[test]
#[verified_engine::verified]
fn test_parabolic_vertex_and_peak_extremum_accuracy() {
    let pts: Vec<(f64, f64)> = (0..=15)
        .map(|i| {
            let x = i as f64 * 0.23;
            (x, -(x - 1.37).powi(2) + 4.25)
        })
        .collect();

    let extrema = detect_local_extrema(&pts);
    assert_eq!(extrema.len(), 1);
    assert!(extrema[0].is_max);
    assert!((extrema[0].point[0] - 1.37).abs() < 1e-9);
    assert!((extrema[0].point[1] - 4.25).abs() < 1e-9);

    let peak = peak_extremum(&pts).expect("peak");
    assert!((peak[0] - 1.37).abs() < 1e-9);
    assert!((peak[1] - 4.25).abs() < 1e-9);
}

#[test]
#[verified_engine::verified]
fn test_monotone_and_parametric_polyline_intersections() {
    let line_a: Vec<[f64; 2]> = (0..=20)
        .map(|i| {
            let x = i as f64 * 0.2;
            [x, 0.5 * x + 0.5]
        })
        .collect();
    let line_b: Vec<[f64; 2]> = (0..=20)
        .map(|i| {
            let x = i as f64 * 0.2;
            [x, 2.5 - 0.5 * x]
        })
        .collect();
    let hits = intersect_polylines(&line_a, &line_b, [0.0, 4.0]);
    assert_eq!(hits.len(), 1);
    assert!((hits[0][0] - 2.0).abs() < 1e-9);
    assert!((hits[0][1] - 1.5).abs() < 1e-9);

    let circle: Vec<[f64; 2]> = (0..=64)
        .map(|i| {
            let theta = (i as f64 / 64.0) * std::f64::consts::TAU;
            [theta.cos(), theta.sin()]
        })
        .collect();
    let diag = [[-1.5, -1.5], [1.5, 1.5]];
    let circle_hits = intersect_polylines(&circle, &diag, [-2.0, 2.0]);
    assert_eq!(circle_hits.len(), 2);
}

#[test]
#[verified_engine::verified]
fn test_vertical_line_crossings_with_tuple_series() {
    let pts = [(0.0, 1.0), (2.0, 5.0), (4.0, 1.0)];
    let ys = interpolate_y_at_x(&pts, 1.0);
    assert_eq!(ys.len(), 1);
    assert!((ys[0] - 3.0).abs() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_plateau_extrema_and_fused_line_scan() {
    let pts = [
        [-1.0, -1.0],
        [1.0, 4.0],
        [2.0, 4.0],
        [3.0, 4.0],
        [4.0, 1.0],
        [5.0, -2.0],
        [6.0, -2.0],
        [7.0, 1.0],
    ];
    let scan = scan_line_pois(&pts, true, true);
    assert_eq!(scan.roots.len(), 3);
    assert_eq!(scan.y_intercepts.len(), 1);
    assert_eq!(scan.extrema.len(), 2);
    assert!(scan.extrema[0].is_max);
    assert!((scan.extrema[0].point[0] - 2.0).abs() < 1e-12);
    assert!((scan.extrema[0].point[1] - 4.0).abs() < 1e-12);
    assert!(!scan.extrema[1].is_max);
    assert!((scan.extrema[1].point[0] - 5.5).abs() < 1e-12);
    assert!((scan.extrema[1].point[1] + 2.0).abs() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_plateau_crossing_y_intercept_and_nan_break() {
    let mut cross_pts = vec![[-30.0, 1.0]];
    for x in -29..=29 {
        if x != 0 {
            cross_pts.push([x as f64, 4.0]);
        }
    }
    cross_pts.push([30.0, 1.0]);
    let scan = scan_line_pois(&cross_pts, true, true);
    assert_eq!(scan.y_intercepts.len(), 1);
    assert!((scan.y_intercepts[0] - 4.0).abs() < 1e-9);
    assert_eq!(scan.extrema.len(), 1);
    assert!(scan.extrema[0].is_max);
    assert!(scan.extrema[0].point[0].abs() < 1e-9);

    let mut nan_plateau: Vec<[f64; 2]> = (-25..=-1).map(|x| [x as f64, 3.0]).collect();
    nan_plateau.insert(0, [-26.0, 0.0]);
    nan_plateau[12] = [-14.0, f64::NAN];
    nan_plateau.push([0.0, 3.0]);
    let nan_scan = scan_line_pois(&nan_plateau, true, true);
    assert!(nan_scan.extrema.is_empty());
    assert_eq!(nan_scan.y_intercepts.len(), 1);
    assert!((nan_scan.y_intercepts[0] - 3.0).abs() < 1e-9);
}

#[test]
#[verified_engine::verified]
fn test_poi_parabolic_vertex_across_1e8_1e16_and_1e_16() {
    let x8 = 1.0e8_f64;
    let v8 = parabolic_vertex(
        [x8 - 1.0, -(1.25_f64).powi(2) + 3.0],
        [x8, -(0.25_f64).powi(2) + 3.0],
        [x8 + 1.0, -(0.75_f64).powi(2) + 3.0],
    );
    assert!((v8[0] - (x8 + 0.25)).abs() < 1e-7);
    assert!((v8[1] - 3.0).abs() < 1e-12);

    let y16 = 1.0e16_f64;
    let v16 = parabolic_vertex([0.0, y16 - 4.0], [1.0, y16], [2.0, y16 - 4.0]);
    assert!((v16[0] - 1.0).abs() < 1e-12);
    assert_eq!(v16[1], y16);

    let sm = 1.0e-16_f64;
    let vm = parabolic_vertex([0.0, 0.0], [sm, 2.0 * sm], [2.0 * sm, 0.0]);
    assert!((vm[0] - sm).abs() <= 1e-14 * sm);
    assert!((vm[1] - 2.0 * sm).abs() <= 1e-14 * sm);
}

#[test]
#[verified_engine::verified]
fn test_poi_crossings_and_intersections_at_1e_16_and_1e16() {
    let sm = 1.0e-16_f64;
    let unit_pts = [[0.0, -1.0], [1.0, 1.0], [2.0, -1.0]];
    let micro_pts = [[0.0, -sm], [sm, sm], [2.0 * sm, -sm]];
    let (mut unit_hits, mut micro_hits) = ([0.0_f64; 4], [0.0_f64; 4]);
    assert_eq!(threshold_crossings_into(&unit_pts, 0.0, &mut unit_hits), 2);
    assert_eq!(
        threshold_crossings_into(&micro_pts, 0.0, &mut micro_hits),
        2
    );
    assert!((micro_hits[0] - unit_hits[0] * sm).abs() <= 1e-13 * sm);
    assert!((micro_hits[1] - unit_hits[1] * sm).abs() <= 1e-13 * sm);

    let (micro_a, micro_b) = (
        [[0.0, 0.0], [2.0 * sm, 2.0 * sm]],
        [[0.0, 2.0 * sm], [2.0 * sm, 0.0]],
    );
    let seg_micro =
        segment_intersection_2d(micro_a[0], micro_a[1], micro_b[0], micro_b[1]).expect("1e-16 seg");
    assert!((seg_micro[0] - sm).abs() <= 1e-14 * sm);
    let mut poly_micro = [[0.0_f64; 2]; 4];
    assert_eq!(
        intersect_polylines_into(&micro_a, &micro_b, [0.0, 2.0 * sm], &mut poly_micro),
        1
    );
    assert!((poly_micro[0][0] - sm).abs() <= 1e-14 * sm);

    let hi = 1.0e16_f64;
    let (hi_pts, hi_b) = (
        [[hi, hi - 8.0], [hi + 8.0, hi + 8.0]],
        [[hi, hi + 8.0], [hi + 8.0, hi - 8.0]],
    );
    let mut hi_hits = [0.0_f64; 4];
    assert_eq!(threshold_crossings_into(&hi_pts, hi, &mut hi_hits), 1);
    assert!((hi_hits[0] - (hi + 4.0)).abs() <= 4.0);
    let seg_hi = segment_intersection_2d(hi_pts[0], hi_pts[1], hi_b[0], hi_b[1]).expect("1e16 seg");
    assert!((seg_hi[0] - (hi + 4.0)).abs() <= 4.0);
}
