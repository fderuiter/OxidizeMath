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
