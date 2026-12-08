use super::*;
use engine_linalg::nalgebra::{Point3, UnitQuaternion};

#[test]
#[verified_engine::verified]
fn test_jacobian_and_guards() {
    let t = Vector3::new(1.0, 2.0, 5.0);
    let j = compute_jacobian(&t, 100.0, 100.0);
    assert_eq!(j[(0, 0)], 20.0);
    assert_eq!(j[(0, 2)], -4.0);

    assert_eq!(
        compute_jacobian(&Vector3::new(1.0, 2.0, 0.0), 100.0, 100.0),
        SMatrix::<f64, 2, 3>::zeros()
    );
    assert_eq!(
        compute_jacobian(&Vector3::new(1.0, 2.0, -3.0), 100.0, 100.0),
        SMatrix::<f64, 2, 3>::zeros()
    );
    assert_eq!(
        compute_jacobian(&Vector3::new(f64::NAN, 2.0, 5.0), 100.0, 100.0),
        SMatrix::<f64, 2, 3>::zeros()
    );
    assert_eq!(
        compute_jacobian(&t, 0.0, 100.0),
        SMatrix::<f64, 2, 3>::zeros()
    );
    assert_eq!(
        compute_jacobian(&t, 100.0, -5.0),
        SMatrix::<f64, 2, 3>::zeros()
    );
}

#[test]
#[verified_engine::verified]
fn test_invert_covariance_2d_guards() {
    let singular = Matrix2::new(1.0, 1.0, 1.0, 1.0);
    assert!(invert_covariance_2d(&singular).is_none());

    let nan_cov = Matrix2::new(f64::NAN, 0.0, 0.0, 1.0);
    assert!(invert_covariance_2d(&nan_cov).is_none());

    let neg_trace = Matrix2::new(-1.0, 0.0, 0.0, -1.0);
    assert!(invert_covariance_2d(&neg_trace).is_none());

    let spd = Matrix2::new(2.0, 0.5, 0.5, 3.0);
    let inv = invert_covariance_2d(&spd).expect("valid SPD covariance");
    let prod = spd * inv;
    assert!((prod[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((prod[(1, 1)] - 1.0).abs() < 1e-12);
    assert!(prod[(0, 1)].abs() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_lensed_projection_dual_images_and_zero_alloc() {
    let scene = Scene {
        gaussians: vec![Gaussian3D {
            mean: Point3::new(0.2, -0.1, 3.0),
            scale: Vector3::new(0.15, 0.08, 0.12),
            rotation: UnitQuaternion::identity(),
            opacity: 0.75,
            color: Vector3::new(0.8, 0.5, 0.2),
        }],
    };
    let cam = SplatCameraProjection {
        view_matrix: Matrix4::identity(),
        focal: (2.0, 2.0),
        scale_multiplier: 1.0,
    };
    let mut out_splats = Vec::with_capacity(2 * scene.gaussians.len());
    let shear = Matrix2::new(1.8, 0.25, 0.25, 0.65);

    let ((), metrics) = {
        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        verified_engine::engine::VerifiedEngine::run_verified(|| {
            project_scene_lensed_into(
                &scene,
                &cam,
                |_idx, _g, _cam_vec, beta| LensedProjectionOutcome {
                    primary: Some(LensedSplatImageSpec {
                        mean: Point2::new(beta.x * 1.4, beta.y * 1.4),
                        lens_jacobian: shear,
                        radiance_weight: 1.5,
                        opacity_weight: 1.0,
                    }),
                    secondary: Some(LensedSplatImageSpec {
                        mean: Point2::new(-beta.x * 0.6, -beta.y * 0.6),
                        lens_jacobian: Matrix2::new(-0.5, 0.0, 0.0, 1.4),
                        radiance_weight: 0.7,
                        opacity_weight: 0.8,
                    }),
                },
                &mut out_splats,
            );
        })
    };
    assert!(metrics.function_calls > 0);
    assert_eq!(out_splats.len(), 2);
    assert!(out_splats[0].color.x > out_splats[1].color.x);
    assert!(out_splats[0].conic[(0, 0)] < 0.0);
    assert!(out_splats[1].conic[(0, 0)] < 0.0);
}
