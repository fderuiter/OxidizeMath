use super::*;

#[test]
fn test_vec_arithmetic_and_norms() {
    let a = Vec3::new(3.0_f64, 4.0, 0.0);
    let b = Vec3::new(0.0_f64, 0.0, 1.0);
    assert!((a.norm() - 5.0).abs() < 1e-12);
    assert!((a.dot(&b)).abs() < 1e-12);
    let c = a.cross(&b);
    assert_eq!(c, Vec3::new(4.0, -3.0, 0.0));
    let u = a.normalize();
    assert!((u.norm() - 1.0).abs() < 1e-12);
    assert_eq!(2.0 * Vec2::new(1.0_f64, 2.0), Vec2::new(2.0, 4.0));
    assert_eq!(Vec4::new(1.0_f64, 2.0, 3.0, 4.0).norm_squared(), 30.0);
}

#[test]
fn test_points_and_distances() {
    let p1 = Point3::new(1.0_f64, 2.0, 3.0);
    let p2 = Point3::new(4.0_f64, 6.0, 3.0);
    assert!((p1.distance(&p2) - 5.0).abs() < 1e-12);
    let diff: Vec3<f64> = p2 - p1;
    assert_eq!(diff, Vec3::new(3.0, 4.0, 0.0));
    assert_eq!(p1 + diff, p2);
    assert_eq!(p1.x, 1.0);
    let q = Point2::origin() + Vec2::new(3.0_f64, 4.0);
    assert!((q.distance(&Point2::origin()) - 5.0).abs() < 1e-12);
}

#[test]
fn test_mat2_mat3_mat4_inverse_and_mul() {
    let m2 = Mat2::new(4.0_f64, 7.0, 2.0, 6.0);
    let inv2 = m2.try_inverse().expect("m2 invertible");
    let id2 = m2 * inv2;
    assert!((id2[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((id2[(0, 1)]).abs() < 1e-12);
    assert!((id2[(1, 1)] - 1.0).abs() < 1e-12);

    let m3 = Mat3::new(1.0_f64, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0);
    let inv3 = m3.try_inverse().expect("m3 invertible");
    let id3 = m3 * inv3;
    for r in 0..3 {
        for c in 0..3 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((id3[(r, c)] - expected).abs() < 1e-11);
        }
    }

    let m4 = Mat4::from_translation(Vec3::new(2.0_f64, -3.0, 5.0));
    let inv4 = m4.try_inverse().expect("m4 invertible");
    let p = Point3::new(1.0_f64, 1.0, 1.0);
    let pt = inv4.transform_point(m4.transform_point(p));
    assert!((pt.x - p.x).abs() < 1e-12);
    assert!((pt.y - p.y).abs() < 1e-12);
    assert!((pt.z - p.z).abs() < 1e-12);
}

#[test]
fn test_quat_rotation_and_slerp() {
    let q = Quat::from_axis_angle(Vec3::z(), core::f64::consts::FRAC_PI_2);
    let v = q.rotate_vector(Vec3::x());
    assert!(v.x.abs() < 1e-12);
    assert!((v.y - 1.0).abs() < 1e-12);
    assert!(v.z.abs() < 1e-12);

    let r = q.to_rotation_matrix();
    let v2 = r * Vec3::x();
    assert!((v2 - v).norm() < 1e-12);

    let mid = Quat::identity().slerp(&q, 0.5_f64);
    let vm = mid.rotate_vector(Vec3::x());
    let s = core::f64::consts::FRAC_1_SQRT_2;
    assert!((vm.x - s).abs() < 1e-12);
    assert!((vm.y - s).abs() < 1e-12);
}

#[test]
fn test_bytemuck_pod_casts() {
    let v = Vec3::new(1.0_f64, 2.0, 3.0);
    let bytes: &[u8] = bytemuck::bytes_of(&v);
    assert_eq!(bytes.len(), 24);
    let back: &Vec3<f64> = bytemuck::from_bytes(bytes);
    assert_eq!(*back, v);
}

#[cfg(feature = "serde")]
#[test]
fn test_geometry_serde_roundtrip() {
    let v = Vec3::new(1.5_f64, -2.5, 3.25);
    let p = Point3::new(4.0_f64, 5.0, 6.0);
    let m = Mat3::from_axis_angle(Vec3::y(), 0.7_f64);
    let q = Quat::from_euler_angles(0.1_f64, 0.2, 0.3);

    let v2: Vec3<f64> = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
    let p2: Point3<f64> = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
    let m2: Mat3<f64> = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    let q2: Quat<f64> = serde_json::from_str(&serde_json::to_string(&q).unwrap()).unwrap();
    assert_eq!(v, v2);
    assert_eq!(p, p2);
    assert_eq!(m, m2);
    assert_eq!(q, q2);
}

#[test]
fn test_vec3_scaled_norm_and_try_normalize() {
    let tiny = Vec3::new(3.0e-200_f64, 4.0e-200, 0.0);
    assert!((tiny.norm() - 5.0e-200).abs() <= 1e-212);
    let tiny_u = tiny.try_normalize(0.0).expect("tiny normalizes");
    assert!((tiny_u.x - 0.6).abs() < 1e-12);
    assert!((tiny_u.y - 0.8).abs() < 1e-12);

    let huge = Vec3::new(3.0e200_f64, 4.0e200, 0.0);
    assert!((huge.norm() - 5.0e200).abs() / 5.0e200 < 1e-12);
    let huge_u = huge.try_normalize(0.0).expect("huge normalizes");
    assert!((huge_u.x - 0.6).abs() < 1e-12);
    assert!((huge_u.y - 0.8).abs() < 1e-12);

    assert!(Vec3::new(f64::NAN, 1.0, 0.0).norm().is_nan());
    assert!(Vec3::new(f64::INFINITY, 1.0, 0.0).norm().is_infinite());
    assert!(Vec3::new(f64::NEG_INFINITY, 0.0, 0.0).norm().is_infinite());

    assert!(Vec3::zeros().try_normalize(0.0_f64).is_none());
    assert!(Vec3::new(f64::NAN, 1.0, 0.0).try_normalize(0.0).is_none());
    assert!(
        Vec3::new(f64::INFINITY, 1.0, 0.0)
            .try_normalize(0.0)
            .is_none()
    );
}

#[test]
fn test_from_axis_angle_degenerate_and_tiny_axes() {
    let angle = core::f64::consts::FRAC_PI_2;
    let degenerates = [
        Vec3::zeros(),
        Vec3::new(f64::NAN, 0.0, 1.0),
        Vec3::new(f64::INFINITY, 0.0, 0.0),
    ];
    for axis in degenerates {
        assert_eq!(Mat3::from_axis_angle(axis, angle), Mat3::identity());
        assert_eq!(Quat::from_axis_angle(axis, angle), Quat::identity());
    }

    let tiny_z = Vec3::new(0.0_f64, 0.0, 1.0e-200);
    let r = Mat3::from_axis_angle(tiny_z, angle);
    let v_mat = r * Vec3::x();
    assert!(v_mat.x.abs() < 1e-12);
    assert!((v_mat.y - 1.0).abs() < 1e-12);
    assert!(v_mat.z.abs() < 1e-12);

    let q = Quat::from_axis_angle(tiny_z, angle);
    assert!((q.norm() - 1.0).abs() < 1e-12);
    let v_quat = q.rotate_vector(Vec3::x());
    assert!(v_quat.x.abs() < 1e-12);
    assert!((v_quat.y - 1.0).abs() < 1e-12);
}

#[test]
fn test_try_inverse_extreme_scales_and_non_finite() {
    for scale in [1.0e-100_f64, 1.0e100_f64] {
        let inv_scale = 1.0 / scale;

        let inv2 = Mat2::from_diagonal_element(scale)
            .try_inverse()
            .expect("scaled Mat2 invertible");
        assert!((inv2[(0, 0)] - inv_scale).abs() / inv_scale < 1e-12);
        assert!((inv2[(1, 1)] - inv_scale).abs() / inv_scale < 1e-12);

        let inv3 = Mat3::from_diagonal_element(scale)
            .try_inverse()
            .expect("scaled Mat3 invertible");
        assert!((inv3[(0, 0)] - inv_scale).abs() / inv_scale < 1e-12);
        assert!((inv3[(2, 2)] - inv_scale).abs() / inv_scale < 1e-12);

        let inv4 = Mat4::from_diagonal_element(scale)
            .try_inverse()
            .expect("scaled Mat4 invertible");
        assert!((inv4[(0, 0)] - inv_scale).abs() / inv_scale < 1e-12);
        assert!((inv4[(3, 3)] - inv_scale).abs() / inv_scale < 1e-12);
    }

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0] {
        assert!(Mat2::from_diagonal_element(bad).try_inverse().is_none());
        assert!(Mat3::from_diagonal_element(bad).try_inverse().is_none());
        assert!(Mat4::from_diagonal_element(bad).try_inverse().is_none());
    }
}

#[test]
fn test_static_mat_try_inverse_scales_and_rejections() {
    for scale in [1.0e-200_f64, 1.0e-16, 1.0e100, 1.0e200] {
        let m = StaticMat::<_, 2>::new(4.0 * scale, 7.0 * scale, 2.0 * scale, 6.0 * scale);
        let inv = m.try_inverse().expect("scaled f64 StaticMat invertible");
        let id = m * inv;
        assert!((id[(0, 0)] - 1.0).abs() < 1e-12);
        assert!(id[(0, 1)].abs() < 1e-12);
        assert!(id[(1, 0)].abs() < 1e-12);
        assert!((id[(1, 1)] - 1.0).abs() < 1e-12);
    }

    for scale in [1.0e-30_f32, 1.0e-16, 1.0e20, 1.0e30] {
        let m = StaticMat::<_, 2>::new(scale, 0.0_f32, 0.0_f32, 2.0 * scale);
        let inv = m.try_inverse().expect("scaled f32 StaticMat invertible");
        assert!((inv[(0, 0)] * scale - 1.0).abs() < 1e-5);
        assert!((inv[(1, 1)] * (2.0 * scale) - 1.0).abs() < 1e-5);
    }

    assert!(StaticMat::<f64, 0>::zeros().try_inverse().is_none());
    assert!(StaticMat::<f64, 2>::zeros().try_inverse().is_none());
    assert!(
        StaticMat::<_, 2>::new(1.0_f64, 2.0, 2.0, 4.0)
            .try_inverse()
            .is_none()
    );
    assert!(
        StaticMat::<_, 2>::new(1.0_f32, 1.0 / 3.0, 3.0, 1.0)
            .try_inverse()
            .is_none()
    );

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            StaticMat::<_, 2>::new(bad, 0.0, 0.0, 1.0)
                .try_inverse()
                .is_none()
        );
    }

    // Overflowing inverse on subnormal entries must return None.
    assert!(
        StaticMat::<_, 2>::new(1.0e-310_f64, 0.0, 0.0, 1.0e-310)
            .try_inverse()
            .is_none()
    );
    assert!(
        StaticMat::<_, 2>::new(1.0e-40_f32, 0.0, 0.0, 1.0e-40)
            .try_inverse()
            .is_none()
    );
}
