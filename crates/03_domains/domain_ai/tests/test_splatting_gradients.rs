//! Finite-difference gradient verification and Scene density-control mutator tests.
use domain_ai::ai::gaussian_splatting::{
    DensityControlConfig, Gaussian2D, Gaussian2DGradient, Gaussian3D, Scene, SphericalHarmonics,
    SplatCameraProjection, blend_gaussians_backward, blend_gaussians_rgba,
    optimization::{DensityAction, determine_density_action},
    project_scene_into, project_splat_backward,
};
use engine_linalg::{
    Mat2 as Matrix2, Point2, Point3, Quat as Quaternion, Quat as UnitQuaternion, Vec3 as Vector3,
};

fn assert_fd_close(analytical: f64, numerical: f64, label: &str) {
    let denom = analytical.abs().max(numerical.abs()).max(1.0);
    let err = (analytical - numerical).abs() / denom;
    assert!(
        err < 1e-6,
        "{label}: analytical={analytical:.12e}, numerical={numerical:.12e}, rel_err={err:.3e}"
    );
}

fn check_2d_splat_fd(
    splats: &mut [Gaussian2D],
    idx: usize,
    grad: &Gaussian2DGradient,
    loss_fn: &impl Fn(&[Gaussian2D]) -> f64,
) {
    let eps = 1e-6;
    let orig_m = splats[idx].mean;
    splats[idx].mean.x = orig_m.x + eps;
    let lp = loss_fn(splats);
    splats[idx].mean.x = orig_m.x - eps;
    let lm = loss_fn(splats);
    splats[idx].mean = orig_m;
    assert_fd_close(grad.d_mean.x, (lp - lm) / (2.0 * eps), "d_mean.x");

    splats[idx].mean.y = orig_m.y + eps;
    let lp = loss_fn(splats);
    splats[idx].mean.y = orig_m.y - eps;
    let lm = loss_fn(splats);
    splats[idx].mean = orig_m;
    assert_fd_close(grad.d_mean.y, (lp - lm) / (2.0 * eps), "d_mean.y");

    let orig_o = splats[idx].opacity;
    splats[idx].opacity = orig_o + eps;
    let lp = loss_fn(splats);
    splats[idx].opacity = orig_o - eps;
    let lm = loss_fn(splats);
    splats[idx].opacity = orig_o;
    assert_fd_close(grad.d_opacity, (lp - lm) / (2.0 * eps), "d_opacity");

    let orig_c = splats[idx].conic;
    splats[idx].conic[(0, 0)] = orig_c[(0, 0)] + eps;
    let lp = loss_fn(splats);
    splats[idx].conic[(0, 0)] = orig_c[(0, 0)] - eps;
    let lm = loss_fn(splats);
    splats[idx].conic = orig_c;
    assert_fd_close(grad.d_conic[(0, 0)], (lp - lm) / (2.0 * eps), "d_conic_00");

    splats[idx].conic[(0, 1)] = orig_c[(0, 1)] + eps;
    splats[idx].conic[(1, 0)] = orig_c[(1, 0)] + eps;
    let lp = loss_fn(splats);
    splats[idx].conic[(0, 1)] = orig_c[(0, 1)] - eps;
    splats[idx].conic[(1, 0)] = orig_c[(1, 0)] - eps;
    let lm = loss_fn(splats);
    splats[idx].conic = orig_c;
    assert_fd_close(
        grad.d_conic[(0, 1)] + grad.d_conic[(1, 0)],
        (lp - lm) / (2.0 * eps),
        "d_conic_sym_01",
    );
}

#[test]
fn test_blend_gaussians_backward_matches_finite_differences() {
    let mut splats = vec![
        Gaussian2D {
            mean: Point2::new(0.25, -0.15),
            conic: Matrix2::new(-0.7, -0.12, -0.12, -0.9),
            opacity: 0.72,
            color: Vector3::new(0.85, 0.25, 0.15),
            depth: 1.0,
        },
        Gaussian2D {
            mean: Point2::new(-0.2, 0.3),
            conic: Matrix2::new(-0.55, 0.08, 0.08, -0.65),
            opacity: 0.64,
            color: Vector3::new(0.15, 0.75, 0.45),
            depth: 2.0,
        },
        Gaussian2D {
            mean: Point2::new(0.05, 0.05),
            conic: Matrix2::new(-0.4, -0.05, -0.05, -0.5),
            opacity: 0.55,
            color: Vector3::new(0.3, 0.4, 0.9),
            depth: 3.0,
        },
    ];
    let pixel = Point2::new(0.1, 0.05);
    let w_color = Vector3::new(0.6, -0.4, 0.8);
    let w_alpha = 0.35;
    let loss_fn = |gs: &[Gaussian2D]| -> f64 {
        let (rgb, a) = blend_gaussians_rgba(gs, &pixel);
        w_color.dot(&rgb) + w_alpha * a
    };

    let grads = blend_gaussians_backward(&splats, &pixel, &w_color, w_alpha);
    let eps = 1e-6;
    for (i, grad) in grads.iter().enumerate() {
        check_2d_splat_fd(&mut splats, i, grad, &loss_fn);
        let orig_col = splats[i].color;
        for ch in 0..3 {
            splats[i].color[ch] = orig_col[ch] + eps;
            let lp = loss_fn(&splats);
            splats[i].color[ch] = orig_col[ch] - eps;
            let lm = loss_fn(&splats);
            splats[i].color = orig_col;
            assert_fd_close(grad.d_color[ch], (lp - lm) / (2.0 * eps), "d_color");
        }
    }
}

#[test]
fn test_saturated_alpha_zeroes_local_opacity_gradient() {
    let splats = vec![Gaussian2D {
        mean: Point2::new(0.0, 0.0),
        conic: Matrix2::from_diagonal_element(-0.5),
        opacity: 1.2,
        color: Vector3::new(0.8, 0.4, 0.2),
        depth: 1.0,
    }];
    let grads = blend_gaussians_backward(
        &splats,
        &Point2::new(0.0, 0.0),
        &Vector3::new(1.0, 1.0, 1.0),
        0.5,
    );
    assert_eq!(grads[0].d_opacity, 0.0);
    assert_eq!(grads[0].d_mean.norm(), 0.0);
    assert!(grads[0].d_color.iter().all(|v| v.is_finite() && *v > 0.0));
}

fn check_quat_fd(
    base: &Gaussian3D,
    d_quat: &Quaternion<f64>,
    eval_loss: &impl Fn(&Gaussian3D) -> f64,
) {
    let eps = 1e-6;
    let q = base.rotation;
    let basis_q = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let norm_q = |w: f64, x: f64, y: f64, z: f64| {
        let n = (w * w + x * x + y * y + z * z).sqrt();
        UnitQuaternion::new(w / n, x / n, y / n, z / n)
    };
    let analytical_q = [d_quat.w, d_quat.x, d_quat.y, d_quat.z];
    for k in 0..4 {
        let (mut qp, mut qm) = (base.clone(), base.clone());
        let b = basis_q[k];
        qp.rotation = norm_q(
            q.w + b[0] * eps,
            q.x + b[1] * eps,
            q.y + b[2] * eps,
            q.z + b[3] * eps,
        );
        qm.rotation = norm_q(
            q.w - b[0] * eps,
            q.x - b[1] * eps,
            q.y - b[2] * eps,
            q.z - b[3] * eps,
        );
        assert_fd_close(
            analytical_q[k],
            (eval_loss(&qp) - eval_loss(&qm)) / (2.0 * eps),
            "d_quat",
        );
    }
}

fn sample_3d_splat_and_camera() -> (Gaussian3D, SplatCameraProjection) {
    let base = Gaussian3D {
        mean: Point3::new(0.45, -0.3, 4.2),
        scale: Vector3::new(0.35, 0.22, 0.48),
        rotation: UnitQuaternion::from_euler_angles(0.35, -0.5, 0.25),
        opacity: 0.78,
        color: Vector3::new(0.8, 0.45, 0.2),
    };
    let mut view = UnitQuaternion::from_euler_angles(0.2, -0.3, 0.15).to_homogeneous();
    view[(0, 3)] = 0.25;
    view[(1, 3)] = -0.15;
    view[(2, 3)] = 1.2;
    let cam = SplatCameraProjection {
        view_matrix: view,
        focal: (42.0, 38.0),
        scale_multiplier: 1.15,
    };
    (base, cam)
}

#[test]
fn test_project_splat_backward_matches_finite_differences() {
    let (base, cam) = sample_3d_splat_and_camera();
    let pixel = Point2::new(5.2, -3.1);
    let w_color = Vector3::new(0.7, -0.3, 0.5);
    let w_alpha = 0.4;
    let eval_loss = |g: &Gaussian3D| -> f64 {
        let mut out = Vec::with_capacity(2);
        project_scene_into(
            &Scene {
                gaussians: vec![g.clone()],
            },
            &cam,
            &mut out,
        );
        let (rgb, a) = blend_gaussians_rgba(&out, &pixel);
        w_color.dot(&rgb) + w_alpha * a
    };

    let mut proj = Vec::with_capacity(2);
    project_scene_into(
        &Scene {
            gaussians: vec![base.clone()],
        },
        &cam,
        &mut proj,
    );
    let g2d = blend_gaussians_backward(&proj, &pixel, &w_color, w_alpha);
    let g3d = project_splat_backward(&base, &cam, &g2d[0].d_mean, &g2d[0].d_conic);
    let eps = 1e-6;
    for axis in 0..3 {
        let (mut gp, mut gm) = (base.clone(), base.clone());
        gp.mean.coords[axis] += eps;
        gm.mean.coords[axis] -= eps;
        assert_fd_close(
            g3d.d_mean[axis],
            (eval_loss(&gp) - eval_loss(&gm)) / (2.0 * eps),
            "d_mean3d",
        );
        let (mut sp, mut sm) = (base.clone(), base.clone());
        sp.scale[axis] += eps;
        sm.scale[axis] -= eps;
        assert_fd_close(
            g3d.d_scale[axis],
            (eval_loss(&sp) - eval_loss(&sm)) / (2.0 * eps),
            "d_scale",
        );
    }
    check_quat_fd(&base, &g3d.d_quat, &eval_loss);
}

#[test]
fn test_spherical_harmonics_backward_matches_finite_differences() {
    let mut sh = SphericalHarmonics::from_rgb(Vector3::new(0.6, 0.5, 0.4));
    for k in 1..16 {
        let kf = k as f64;
        sh.coeffs[k] = [
            0.05 * (kf * 0.7).sin(),
            -0.04 * (kf * 1.1).cos(),
            0.03 * (kf * 0.5).sin(),
        ];
    }
    let dir = Vector3::new(0.7, -0.4, 1.1);
    let w = Vector3::new(0.5, -0.8, 0.3);
    let (d_sh, d_dir) = sh.evaluate_backward(&dir, 3, &w);
    let eps = 1e-6;

    for k in 0..16 {
        for ch in 0..3 {
            let (mut shp, mut shm) = (sh, sh);
            shp.coeffs[k][ch] += eps;
            shm.coeffs[k][ch] -= eps;
            let fd = (w.dot(&shp.evaluate(&dir, 3)) - w.dot(&shm.evaluate(&dir, 3))) / (2.0 * eps);
            assert_fd_close(d_sh.coeffs[k][ch], fd, "d_sh");
        }
    }
    for axis in 0..3 {
        let (mut dp, mut dm) = (dir, dir);
        dp[axis] += eps;
        dm[axis] -= eps;
        let fd = (w.dot(&sh.evaluate(&dp, 3)) - w.dot(&sh.evaluate(&dm, 3))) / (2.0 * eps);
        assert_fd_close(d_dir[axis], fd, "d_view_dir");
    }
}

#[test]
fn test_density_action_guards_and_scene_apply_density_control() {
    assert_eq!(
        determine_density_action(f64::NAN, 0.5, 0.5, 0.1, 1.0, 0.01),
        DensityAction::Prune
    );
    assert_eq!(
        determine_density_action(0.2, 0.0, 0.5, 0.1, 1.0, 0.01),
        DensityAction::Prune
    );
    assert_eq!(
        determine_density_action(0.2, -0.1, 0.5, 0.1, 1.0, 0.01),
        DensityAction::Prune
    );
    assert_eq!(
        determine_density_action(0.2, 0.5, f64::NAN, 0.1, 1.0, 0.01),
        DensityAction::Prune
    );
    assert_eq!(
        determine_density_action(0.2, 0.5, 0.0, 0.1, 1.0, 0.0),
        DensityAction::Prune
    );

    let make = |x: f64, s: [f64; 3], opacity: f64| Gaussian3D {
        mean: Point3::new(x, 0.0, 1.0),
        scale: Vector3::new(s[0], s[1], s[2]),
        rotation: UnitQuaternion::identity(),
        opacity,
        color: Vector3::new(0.5, 0.5, 0.5),
    };
    let mut scene = Scene {
        gaussians: vec![
            make(0.0, [0.2, 0.2, 0.2], 0.001), // Prune
            make(1.0, [0.2, 0.2, 0.2], 0.8),   // Clone
            make(2.0, [1.6, 0.8, 0.4], 0.8),   // Split (1.6x)
            make(3.0, [0.5, 0.5, 0.5], 0.7),   // Keep
        ],
    };
    let config = DensityControlConfig {
        grad_threshold: 0.1,
        scale_threshold: 0.6,
        opacity_threshold: 0.05,
        split_scale_factor: 1.6,
        max_gaussians: 64,
    };
    assert!(scene.apply_density_control(&[0.0], None, &config).is_err());

    let summary = scene
        .apply_density_control(&[0.5, 0.5, 0.5, 0.02], None, &config)
        .expect("valid density control");
    assert_eq!(
        (summary.pruned, summary.cloned, summary.split, summary.kept),
        (1, 1, 1, 1)
    );
    assert_eq!(scene.gaussians.len(), 5);
    assert!((scene.gaussians[2].scale.x - 1.0).abs() < 1e-12);
    assert!((scene.gaussians[3].scale.x - 1.0).abs() < 1e-12);
}
