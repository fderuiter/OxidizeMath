use super::*;
use crate::ai::optimization::{Adam, SGD};
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_train_step_rejects_nan_and_dimension_mismatch() {
    let mut trainer = TrainingLoop::new(2, 4, 2, Box::new(SGD::new(0.01)));
    let valid_x = Vector::from_vec(vec![0.5, -0.25]);
    let valid_y = Vector::from_vec(vec![1.0, 0.0]);
    let loss = trainer.train_step(&valid_x, &valid_y).expect("valid step");
    assert!(loss.is_finite() && loss >= 0.0);

    let nan_x = Vector::from_vec(vec![f64::NAN, 0.2]);
    assert!(trainer.train_step(&nan_x, &valid_y).is_err());

    let wrong_dim_x = Vector::from_vec(vec![0.5, -0.25, 1.0]);
    assert!(matches!(
        trainer.train_step(&wrong_dim_x, &valid_y),
        Err(OptimizationError::DimensionMismatch {
            expected: 2,
            actual: 3
        })
    ));

    let nan_y = Vector::from_vec(vec![1.0, f64::NAN]);
    assert!(trainer.train_step(&valid_x, &nan_y).is_err());

    let wrong_dim_y = Vector::from_vec(vec![1.0, 0.0, 0.0]);
    assert!(trainer.train_step(&valid_x, &wrong_dim_y).is_err());
}

#[test]
#[verified_engine::verified]
fn test_binary_1d_mlp_trains_under_sgd_adam_and_zero_alloc_workspace() {
    let x = Vector::from_vec(vec![1.0, -0.5]);
    let y = Vector::from_vec(vec![1.0]);

    let mut sgd_loop =
        TrainingLoop::new_with_model(TwoLayerMLP::new(2, 4, 1), Box::new(SGD::new(0.1)));
    let initial_sgd = sgd_loop.train_step(&x, &y).expect("initial sgd");
    let mut final_sgd = initial_sgd;
    for _ in 0..40 {
        final_sgd = sgd_loop.train_step(&x, &y).expect("sgd step");
    }
    assert!(final_sgd < initial_sgd);

    let mut adam_loop = TrainingLoop::new_with_model(
        TwoLayerMLP::new(2, 4, 1),
        Box::new(Adam::new(0.05).expect("adam")),
    );
    let initial_adam = adam_loop.train_step(&x, &y).expect("initial adam");
    let mut final_adam = initial_adam;
    for _ in 0..40 {
        final_adam = adam_loop.train_step(&x, &y).expect("adam step");
    }
    assert!(final_adam < initial_adam);

    let mut model = TwoLayerMLP::new(2, 4, 1);
    let mut ws = MlpWorkspace::try_new(2, 4, 1).expect("mlp workspace");
    let mut out_prob = [0.0_f64; 1];
    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ((loss0, loss1), metrics) = VerifiedEngine::run_verified(|| {
        let l0 = ws
            .train_step_into(&mut model, &[1.0, -0.5], &[1.0], 0.1)
            .expect("ws step 0");
        let mut l1 = l0;
        for _ in 0..20 {
            l1 = ws
                .train_step_into(&mut model, &[1.0, -0.5], &[1.0], 0.1)
                .expect("ws step");
        }
        ws.predict_into(&model, &[1.0, -0.5], &mut out_prob)
            .expect("ws predict");
        (l0, l1)
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(loss1 < loss0);
    assert!(out_prob[0] > 0.5 && out_prob[0] < 1.0);
}
