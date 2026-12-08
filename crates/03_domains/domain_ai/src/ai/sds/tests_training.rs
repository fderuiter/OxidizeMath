use crate::ai::sds::training::{AdamOptimizer, Optimizer, SgdOptimizer};
use approx::assert_relative_eq;
use engine_linalg::nalgebra::DMatrix;
use math_commons::primitives::{PositiveFloat, UnitInterval};

#[test]
#[verified_engine::verified]
fn test_adam_step() {
    let rows = 2;
    let cols = 2;
    let mut optimizer = AdamOptimizer::new(PositiveFloat::new(0.1).unwrap());

    let params = DMatrix::from_element(rows, cols, 0.5);
    let grads = DMatrix::from_element(rows, cols, 0.1);

    // First step
    // m = 0.1 * (1-0.9) = 0.01
    // v = 0.01 * (1-0.999) = 0.00001
    // m_hat = 0.01 / (1-0.9) = 0.1
    // v_hat = 0.00001 / (1-0.999) = 0.01
    // update = 0.1 * 0.1 / (sqrt(0.01) + eps) = 0.01 / 0.1 = 0.1
    // new_params = 0.5 - 0.1 = 0.4

    let new_params_result = optimizer.step(&params, &grads);
    assert!(new_params_result.is_ok());
    let new_params = new_params_result.unwrap();

    // Exact values might differ slightly due to float precision and epsilon
    assert!(new_params[(0, 0)] < 0.5);
    assert_relative_eq!(new_params[(0, 0)], 0.4, epsilon = 1e-4);
}

#[test]
#[verified_engine::verified]
fn test_sgd_step() {
    let rows = 2;
    let cols = 2;
    // SGD with momentum 0.9, lr 0.1
    let mut optimizer = SgdOptimizer::new(
        PositiveFloat::new(0.1).unwrap(),
        UnitInterval::new(0.9).unwrap(),
    );

    let params = DMatrix::from_element(rows, cols, 0.5);
    let grads = DMatrix::from_element(rows, cols, 0.1);

    // First step
    // v = 0.9 * 0 + 0.1 = 0.1
    // theta = 0.5 - 0.1 * 0.1 = 0.49

    let new_params_result = optimizer.step(&params, &grads);
    assert!(new_params_result.is_ok());
    let new_params = new_params_result.unwrap();

    assert_relative_eq!(
        new_params[(0, 0)],
        0.49,
        epsilon = math_commons::registry::TOLERANCE_FAST
    );

    // Second step
    // grads = 0.1
    // v = 0.9 * 0.1 + 0.1 = 0.19
    // theta = 0.49 - 0.1 * 0.19 = 0.49 - 0.019 = 0.471

    let new_params_result_2 = optimizer.step(&new_params, &grads);
    assert!(new_params_result_2.is_ok());
    let new_params_2 = new_params_result_2.unwrap();

    assert_relative_eq!(
        new_params_2[(0, 0)],
        0.471,
        epsilon = math_commons::registry::TOLERANCE_FAST
    );
}

#[test]
#[verified_engine::verified]
fn test_sds_adam_matches_pure_math_adam_and_shares_shape_checks() {
    use pure_math::pure_math::analysis::optimization::{Adam, Optimizer as CoreOptimizer};

    let mut sds_adam = AdamOptimizer::new(PositiveFloat::new(0.05).unwrap());
    let mut core_adam = Adam::<f64, ()>::new(0.05).unwrap();

    let mut sds_params = DMatrix::from_row_slice(2, 2, &[0.8, -0.3, 1.2, 0.05]);
    let mut core_params = sds_params.clone();
    let grads = DMatrix::from_row_slice(2, 2, &[0.25, -0.4, 0.1, -0.15]);

    for step_idx in 1..=5 {
        sds_params = sds_adam.step(&sds_params, &grads).unwrap();
        let shape = core_params.shape();
        core_adam
            .update_slice((), shape, core_params.as_mut_slice(), grads.as_slice())
            .unwrap();
        assert_eq!(sds_adam.t, step_idx);
        assert_eq!(sds_params, core_params);
    }

    let bad_grads = DMatrix::zeros(2, 3);
    assert!(sds_adam.step(&sds_params, &bad_grads).is_err());

    let mut sds_sgd = SgdOptimizer::new(
        PositiveFloat::new(0.05).unwrap(),
        UnitInterval::new(0.9).unwrap(),
    );
    assert!(sds_sgd.step(&sds_params, &bad_grads).is_err());
}

fn eval_nerf_midpoint_loss(
    nerf: &crate::ai::sds::training::VolumetricRadianceNeRF,
    bundle: &crate::ai::sds::rendering::RayBundle,
    image_grad: &[f64],
) -> f64 {
    use crate::ai::sds::rendering::NeRFModel;
    let s = nerf.n_samples;
    let dt = (nerf.t_far - nerf.t_near) / (s as f64);
    let mut loss = 0.0;
    for (ri, ray) in bundle.rays.iter().enumerate() {
        let mut trans = 1.0_f64;
        let mut acc = engine_linalg::nalgebra::Vector3::zeros();
        for i in 0..s {
            let t = nerf.t_near + ((i as f64) + 0.5) * dt;
            let pos = ray.origin + ray.direction * t;
            let (sigma, color) = nerf.query(&pos, &ray.direction);
            let alpha = 1.0 - (-sigma * dt).exp();
            acc += color * (trans * alpha);
            trans *= 1.0 - alpha;
        }
        loss += image_grad[ri * 3] * acc.x
            + image_grad[ri * 3 + 1] * acc.y
            + image_grad[ri * 3 + 2] * acc.z;
    }
    loss
}

#[test]
#[verified_engine::verified]
fn differentiable_nerf_reverse_tape_gradient_parity_and_zero_alloc() {
    use crate::ai::sds::rendering::{Ray, RayBundle};
    use crate::ai::sds::training::{DifferentiableNeRF, VolumetricRadianceNeRF};
    use engine_linalg::nalgebra::Vector3;
    use engine_symbolic::tape_workspace_bytes;
    use math_memory::OwnedByteArena;
    use verified_engine::engine::VerifiedEngine;

    let mut nerf = VolumetricRadianceNeRF::new(4, 0.5, 2.5, 6, 17);
    let bundle = RayBundle {
        rays: vec![
            Ray {
                origin: Vector3::new(0.0, 0.0, -1.0),
                direction: Vector3::new(0.1, -0.05, 1.0).normalize(),
            },
            Ray {
                origin: Vector3::new(0.2, -0.1, -1.0),
                direction: Vector3::new(-0.08, 0.12, 1.0).normalize(),
            },
        ],
        width: 2,
        height: 1,
    };
    let image_grad_vec = vec![0.45, -0.3, 0.75, -0.2, 0.6, 0.35];
    let image_grad_mat = DMatrix::from_column_slice(6, 1, &image_grad_vec);

    let trait_grads = nerf.backward(&bundle, &image_grad_mat);
    let cap = nerf.tape_capacity(bundle.rays.len());
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let mut ws_grads = vec![0.0_f64; nerf.params.len()];

    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (res, metrics) = VerifiedEngine::run_verified(|| {
        nerf.backward_into(&bundle, &image_grad_vec, &mut arena, &mut ws_grads)
    });
    res.expect("NeRF backward_into succeeds");
    assert_eq!(
        metrics.heap_allocations, 0,
        "VolumetricRadianceNeRF::backward_into must perform zero heap allocations"
    );

    let eps = 1e-6_f64;
    for idx in 0..nerf.params.len() {
        assert_relative_eq!(trait_grads[idx], ws_grads[idx], epsilon = 1e-12);
        let orig = nerf.params[idx];
        nerf.params[idx] = orig + eps;
        let lp = eval_nerf_midpoint_loss(&nerf, &bundle, &image_grad_vec);
        nerf.params[idx] = orig - eps;
        let lm = eval_nerf_midpoint_loss(&nerf, &bundle, &image_grad_vec);
        nerf.params[idx] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let denom = fd.abs().max(ws_grads[idx].abs()).max(1e-8);
        let rel_err = (ws_grads[idx] - fd).abs() / denom;
        assert!(
            rel_err < 1e-6,
            "NeRF param[{idx}] mismatch: tape={} fd={fd} rel_err={rel_err}",
            ws_grads[idx]
        );
    }
}

#[test]
#[verified_engine::verified]
fn nerf_wide_hidden_query_not_truncated_at_64() {
    use crate::ai::sds::rendering::NeRFModel;
    use crate::ai::sds::training::VolumetricRadianceNeRF;
    use engine_linalg::nalgebra::Vector3;

    let wide = VolumetricRadianceNeRF::new(72, 0.5, 2.0, 2, 31);
    let pos = Vector3::new(0.1, -0.2, 0.3);
    let dir = Vector3::new(0.0, 0.0, 1.0);
    let (sig_w, col_w) = wide.query(&pos, &dir);
    let mut wide_zero_tail = wide.clone();
    let ws_off = 72 * 6 + 72;
    for r in 64..72 {
        wide_zero_tail.params[ws_off + r] = 0.0;
    }
    let (sig_trunc, _) = wide_zero_tail.query(&pos, &dir);
    assert!(
        (sig_w - sig_trunc).abs() > 1e-6 && col_w.iter().all(|c| c.is_finite()),
        "query must include hidden units beyond 64"
    );
}

#[test]
#[verified_engine::verified]
fn nerf_chunked_backward_over_256_rays_and_try_backward() {
    use crate::ai::sds::rendering::{Ray, RayBundle};
    use crate::ai::sds::training::VolumetricRadianceNeRF;
    use engine_linalg::nalgebra::Vector3;
    use engine_symbolic::{SymbolicError, tape_workspace_bytes};
    use math_memory::OwnedByteArena;
    use verified_engine::engine::VerifiedEngine;

    let nerf = VolumetricRadianceNeRF::new(4, 0.5, 2.0, 2, 19);
    let rays: Vec<Ray> = (0..300)
        .map(|i| Ray {
            origin: Vector3::new(0.0, 0.0, -1.0),
            direction: Vector3::new((i as f64) * 1e-3, -0.05, 1.0).normalize(),
        })
        .collect();
    let bundle = RayBundle {
        rays,
        width: 20,
        height: 15,
    };
    let img_grad_vec: Vec<f64> = (0..900).map(|i| ((i % 7) as f64 - 3.0) * 0.1).collect();
    let img_grad_mat = DMatrix::from_column_slice(900, 1, &img_grad_vec);

    let try_grads = nerf
        .try_backward(&bundle, &img_grad_mat)
        .expect("chunked try_backward succeeds");
    let cap = nerf.tape_capacity(bundle.rays.len());
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let mut ws_grads = vec![0.0_f64; nerf.params.len()];

    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (res, metrics) = VerifiedEngine::run_verified(|| {
        nerf.backward_into(&bundle, &img_grad_vec, &mut arena, &mut ws_grads)
    });
    res.expect("chunked backward_into succeeds");
    assert_eq!(metrics.heap_allocations, 0);
    for (a, b) in try_grads.as_slice().iter().zip(ws_grads.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-12);
    }

    let bad_grad = DMatrix::zeros(3, 1);
    assert!(matches!(
        nerf.try_backward(&bundle, &bad_grad),
        Err(SymbolicError::DimensionMismatch { .. })
    ));
}

#[test]
#[verified_engine::verified]
fn nerf_chunked_backward_512_rays_trait_try_backward_and_fd_parity() {
    use crate::ai::sds::rendering::{Ray, RayBundle};
    use crate::ai::sds::training::{DifferentiableNeRF, VolumetricRadianceNeRF};
    use engine_linalg::nalgebra::Vector3;

    let mut nerf = VolumetricRadianceNeRF::new(4, 0.5, 2.0, 2, 29);
    let rays: Vec<Ray> = (0..512)
        .map(|i| Ray {
            origin: Vector3::new(0.0, 0.0, -1.0),
            direction: Vector3::new((i as f64) * 5e-4 - 0.128, -0.04, 1.0).normalize(),
        })
        .collect();
    let bundle = RayBundle {
        rays,
        width: 32,
        height: 16,
    };
    let img_grad_vec: Vec<f64> = (0..512 * 3)
        .map(|i| ((i % 11) as f64 - 5.0) * 0.05)
        .collect();
    let img_grad_mat = DMatrix::from_column_slice(512 * 3, 1, &img_grad_vec);

    let grads = DifferentiableNeRF::try_backward(&nerf, &bundle, &img_grad_mat)
        .expect("512-ray trait try_backward succeeds");
    assert!(grads.norm() > 0.0);
    assert!(grads.iter().all(|v| v.is_finite()));

    let eps = 1e-6_f64;
    for idx in [0, 7, nerf.params.len() - 1] {
        let orig = nerf.params[idx];
        nerf.params[idx] = orig + eps;
        let lp = eval_nerf_midpoint_loss(&nerf, &bundle, &img_grad_vec);
        nerf.params[idx] = orig - eps;
        let lm = eval_nerf_midpoint_loss(&nerf, &bundle, &img_grad_vec);
        nerf.params[idx] = orig;
        let fd = (lp - lm) / (2.0 * eps);
        let denom = fd.abs().max(grads[idx].abs()).max(1e-8);
        let rel = (grads[idx] - fd).abs() / denom;
        assert!(rel < 1e-5, "512-ray param[{idx}] rel_err = {rel:e}");
    }

    let bad_grad = DMatrix::zeros(3, 1);
    assert!(DifferentiableNeRF::try_backward(&nerf, &bundle, &bad_grad).is_err());
}
