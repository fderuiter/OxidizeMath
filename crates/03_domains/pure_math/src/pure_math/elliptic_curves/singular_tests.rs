#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_real_singular_classification_cusp_crunode_acnode() {
    assert!(RealSingularCubic::classify(-1.0, 1.0).is_none());
    assert!(RealSingularCubic::classify(f64::NAN, 0.0).is_none());

    let cusp = RealSingularCubic::classify(0.0, 0.0).expect("origin cusp");
    assert_eq!(cusp.kind, SingularityKind::Cusp);
    assert_eq!(cusp.singular_x, 0.0);
    assert_eq!(cusp.branch_min_x, 0.0);
    assert!(cusp.is_singular_vertex(CurvePoint::Affine { x: 0.0, y: 0.0 }));

    let crunode = RealSingularCubic::classify(-3.0, 2.0).expect("(-3, 2) crunode");
    assert_eq!(crunode.kind, SingularityKind::Crunode);
    assert!((crunode.singular_x - 1.0).abs() < 1e-12);
    assert!((crunode.branch_min_x - (-2.0)).abs() < 1e-12);
    assert!((crunode.tangent_slope_abs - 3.0_f64.sqrt()).abs() < 1e-12);
    assert!(
        crunode
            .secant_or_tangent_slope(
                CurvePoint::Affine { x: 1.0, y: 0.0 },
                CurvePoint::Affine { x: 2.0, y: 2.0 },
            )
            .is_none()
    );
    let smooth_p = CurvePoint::Affine { x: 2.0, y: 2.0 };
    let doubled = crunode
        .add_smooth(smooth_p, smooth_p)
        .expect("smooth tangent");
    let CurvePoint::Affine { x: dx, y: dy } = doubled else {
        panic!("expected affine double on smooth locus");
    };
    assert!((dy * dy - crunode.rhs(dx)).abs() < 1e-9);

    let acnode = RealSingularCubic::classify(-3.0, -2.0).expect("(-3, -2) acnode");
    assert_eq!(acnode.kind, SingularityKind::Acnode);
    assert!((acnode.singular_x - (-1.0)).abs() < 1e-12);
    assert!((acnode.branch_min_x - 2.0).abs() < 1e-12);
    assert!(acnode.rhs(-1.0).abs() < 1e-12);
    assert!(acnode.rhs(0.0) < 0.0);
    assert!(acnode.rhs(2.0).abs() < 1e-12);
    assert!(acnode.rhs(3.0) > 0.0);
}

#[test]
fn test_fp_singular_slider_pairs_p5_and_exact_affine_counts() {
    let mut singular_slider_pairs = 0_usize;
    let mut total_slider_pairs = 0_usize;
    let mut scratch = [CurvePoint::Infinity; 16];

    for a in -15..=15 {
        for b in -15..=15 {
            total_slider_pairs += 1;
            if let Some(sing) = FpSingularCubic::classify(a, b, 5).unwrap() {
                singular_slider_pairs += 1;
                let written = sing.write_affine_points(&mut scratch).unwrap();
                assert_eq!(written, sing.affine_point_count());
                assert!(
                    scratch[..written]
                        .iter()
                        .any(|&pt| sing.is_singular_vertex(pt))
                );
            }
        }
    }
    assert_eq!(total_slider_pairs, 961);
    assert_eq!(singular_slider_pairs, 193);
    let pct = (singular_slider_pairs as f64 / total_slider_pairs as f64) * 100.0;
    assert!((pct - 20.0832466).abs() < 1e-3);
}

#[test]
fn test_fp_singular_zero_heap_allocations_under_verified_engine() {
    let mut affine_buf = [CurvePoint::Infinity; 64];
    let mut proj_buf = [AffinePointFp::Infinity; 64];

    let ((), metrics) = VerifiedEngine::run_verified(|| {
        let cr = RealSingularCubic::classify(-3.0, 2.0).unwrap();
        let _ = cr.add_smooth(
            CurvePoint::Affine { x: 2.0, y: 2.0 },
            CurvePoint::Affine { x: 2.0, y: 2.0 },
        );

        let fp_sing = FpSingularCubic::classify(-3, 2, 23).unwrap().unwrap();
        assert_eq!(fp_sing.kind(), SingularityKind::Crunode);
        assert_eq!(fp_sing.singular_x(), 1);
        let n_aff = fp_sing.write_affine_points(&mut affine_buf).unwrap();
        assert_eq!(n_aff, 22);
        let n_proj = fp_sing.enumerate_projective_points(&mut proj_buf).unwrap();
        assert_eq!(n_proj, 23);

        // Singular vertex suppresses slope division
        let s_pt = AffinePointFp::Finite { x: 1, y: 0 };
        let other = proj_buf[1];
        assert!(fp_sing.chord_step_fp(s_pt, other).is_none());
    });
    assert!(metrics.function_calls > 0);
}

#[test]
fn test_real_singular_partition_and_compensated_discriminant() {
    use crate::pure_math::elliptic_curves::WeierstrassCurve;

    assert!(RealSingularCubic::classify(-1e-5, 0.0).is_none());
    assert!(WeierstrassCurve::new(-1e-5, 0.0).is_ok());

    for t in [5_629.0_f64, 100_000.0] {
        let a = -3.0 * t * t;
        let b_pos = 2.0 * t * t * t;
        let cr = RealSingularCubic::classify(a, b_pos).expect("large integer crunode");
        assert_eq!(cr.kind, SingularityKind::Crunode);
        assert!((cr.singular_x - t).abs() <= 1e-6 * t);
        assert!(WeierstrassCurve::new(a, b_pos).is_err());

        let ac = RealSingularCubic::classify(a, -b_pos).expect("large integer acnode");
        assert_eq!(ac.kind, SingularityKind::Acnode);
        assert!((ac.singular_x + t).abs() <= 1e-6 * t);
        assert!(WeierstrassCurve::new(a, -b_pos).is_err());
    }

    for shift in [160_i32, -160] {
        let a = super::scale_pow2(-3.0, 2 * shift);
        let b = super::scale_pow2(2.0, 3 * shift);
        let cr = RealSingularCubic::classify(a, b).expect("dyadically scaled crunode");
        assert_eq!(cr.kind, SingularityKind::Crunode);
        assert!(WeierstrassCurve::new(a, b).is_err());
    }

    for &(a, b) in &[
        (0.0, 0.0),
        (-3.0, 2.0),
        (-3.0, -2.0),
        (-1e-8, 0.0),
        (1e-12, 1e-18),
        (-1.0, 1.0),
    ] {
        assert_ne!(
            WeierstrassCurve::new(a, b).is_ok(),
            RealSingularCubic::classify(a, b).is_some()
        );
    }
}

#[test]
fn test_real_singular_vertex_tolerance_and_smooth_overflow() {
    let cusp = RealSingularCubic::classify(0.0, 0.0).unwrap();
    assert!(cusp.is_singular_vertex(CurvePoint::Affine { x: 0.0, y: 0.0 }));
    assert!(!cusp.is_singular_vertex(CurvePoint::Affine { x: 1e-10, y: 0.0 }));
    assert!(!cusp.is_singular_vertex(CurvePoint::Affine { x: 0.0, y: 1e-15 }));

    let crunode = RealSingularCubic::classify(-3.0, 2.0).unwrap();
    let p = CurvePoint::Affine { x: 2.0, y: 1e-12 };
    let neg_p = CurvePoint::Affine { x: 2.0, y: -1e-12 };
    assert_eq!(crunode.add_smooth(p, neg_p), Some(CurvePoint::Infinity));

    let tiny_y = CurvePoint::Affine { x: 2.0, y: 1e-200 };
    assert_eq!(
        crunode.add_smooth(tiny_y, tiny_y),
        Some(CurvePoint::Infinity)
    );
}

#[test]
fn test_fp_singular_serde_validation_and_i64_extremes() {
    let valid = FpSingularCubic::classify(-3, 2, 17).unwrap().unwrap();
    assert_eq!(valid.a(), 14);
    assert_eq!(valid.b(), 2);
    assert_eq!(valid.p(), 17);
    let json = serde_json::to_string(&valid).unwrap();
    let decoded: FpSingularCubic = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, valid);

    for bad_json in [
        r#"{"a":0,"b":0,"p":0,"kind":"Cusp","singular_x":0}"#,
        r#"{"a":1,"b":1,"p":17,"kind":"Crunode","singular_x":0}"#,
        r#"{"a":14,"b":2,"p":17,"kind":"Cusp","singular_x":1}"#,
        r#"{"a":14,"b":2,"p":17,"kind":"Crunode","singular_x":5}"#,
    ] {
        assert!(serde_json::from_str::<FpSingularCubic>(bad_json).is_err());
    }

    let extreme_p1 = CurvePoint::Affine {
        x: i64::MIN,
        y: i64::MAX,
    };
    let extreme_p2 = CurvePoint::Affine {
        x: i64::MAX - 1,
        y: i64::MIN + 1,
    };
    let _ = valid.add_smooth(extreme_p1, extreme_p2);
}
