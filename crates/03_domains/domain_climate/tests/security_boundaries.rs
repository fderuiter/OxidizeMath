//! Tier 5 numerical security suite for `domain_climate`: `checked_mul` overflow, zero/unit dimensions,
//! `NaN`/`±Inf` handling, and IEEE-754 subnormal stability with zero heap allocations.

use domain_climate::climate::cera::Cera;
use domain_climate::climate::config::CeraConfig;
use domain_climate::climate::loss::{
    EmdWorkspace, try_earth_movers_distance_with_workspace, try_mse_loss,
};
use domain_climate::climate::training::CeraTrainer;
use domain_climate::climate::workspace::{CeraTrainerWorkspace, CeraWorkspace};
use domain_climate::error::ClimateError;
use engine_linalg::DenseMatrix as DMatrix;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn sample_config() -> CeraConfig {
    CeraConfig {
        learning_rate: 0.005,
        lambda_pred: 0.2,
        lambda_emd: 0.1,
        epochs: 1,
        batch_size: 2,
        in_channels: 2,
        latent_channels: 3,
        aligned_channels: 2,
        num_levels: 4,
        output_size: 3,
    }
}

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_and_short_rows_rejected() {
    let mut overflow_cfg = sample_config();
    overflow_cfg.num_levels = usize::MAX;
    overflow_cfg.aligned_channels = 2;
    overflow_cfg.latent_channels = 3;
    assert!(matches!(
        Cera::new(overflow_cfg),
        Err(ClimateError::DimensionOverflow { .. })
    ));

    let model = Cera::new(sample_config()).expect("valid CERA model");
    let mut ws = CeraWorkspace::try_for_model(&model, usize::MAX);
    assert!(matches!(ws, Err(ClimateError::DimensionOverflow { .. })));

    let short_latent = DMatrix::zeros(3, 3);
    let mut pred_in = DMatrix::zeros(2, 8);
    assert!(
        model
            .try_reshape_for_predictor_into(&short_latent, 2, &mut pred_in)
            .is_err()
    );
    ws = CeraWorkspace::try_for_model(&model, 2);
    let mut valid_ws = ws.expect("valid workspace");
    let mut pred_out = DMatrix::zeros(2, 3);
    let short_inputs = DMatrix::zeros(5, 2);
    assert!(
        model
            .predict_into(&short_inputs, &mut valid_ws, &mut pred_out)
            .is_err()
    );
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimension_guards() {
    let mut zero_in = sample_config();
    zero_in.in_channels = 0;
    assert!(Cera::new(zero_in).is_err());

    let mut zero_levels = sample_config();
    zero_levels.num_levels = 0;
    assert!(matches!(
        Cera::new(zero_levels),
        Err(ClimateError::ZeroLevels)
    ));

    let mut zero_align = sample_config();
    zero_align.aligned_channels = 0;
    assert!(matches!(
        Cera::new(zero_align),
        Err(ClimateError::ZeroAlignedChannels)
    ));

    let mut unit_cfg = sample_config();
    unit_cfg.batch_size = 1;
    unit_cfg.num_levels = 1;
    unit_cfg.in_channels = 1;
    unit_cfg.latent_channels = 1;
    unit_cfg.aligned_channels = 1;
    unit_cfg.output_size = 1;
    let unit_model = Cera::new(unit_cfg).expect("1x1x1 CERA model");
    let mut unit_ws = CeraWorkspace::try_for_model(&unit_model, 1).expect("unit workspace");
    let unit_in = DMatrix::from_element(1, 1, 0.25_f32);
    let mut unit_out = DMatrix::zeros(1, 1);
    unit_model
        .predict_into(&unit_in, &mut unit_ws, &mut unit_out)
        .expect("unit prediction");
    assert!(unit_out[(0, 0)].is_finite());
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_guards_prevent_weight_corruption() {
    let mut model = Cera::new(sample_config()).expect("valid model");
    let weights_before = model.autoencoder.encoder.layers[0].kernel.clone();
    let mut ws = CeraTrainerWorkspace::try_for_model(&model).expect("trainer workspace");
    let nan_ctrl = DMatrix::from_element(8, 2, f32::NAN);
    let inf_warm = DMatrix::from_element(8, 2, f32::INFINITY);
    let targets = DMatrix::from_element(2, 3, 0.5_f32);

    let mut trainer = CeraTrainer::new(&mut model);
    let _ = trainer.train_step_with_workspace(&nan_ctrl, &targets, &inf_warm, &mut ws);
    assert_eq!(
        trainer.model.autoencoder.encoder.layers[0].kernel,
        weights_before
    );

    let a = DMatrix::from_element(2, 2, 1.0_f32);
    let b = DMatrix::from_element(3, 2, 1.0_f32);
    assert!(try_mse_loss(&a, &b).is_err());
    let mut small_emd = EmdWorkspace::new(1);
    assert!(try_earth_movers_distance_with_workspace(&a, &a, &mut small_emd).is_err());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f32::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut model = Cera::new(sample_config()).expect("valid model");
    let mut trainer_ws = CeraTrainerWorkspace::try_for_model(&model).expect("trainer workspace");
    let ctrl_in = DMatrix::from_element(8, 2, sub);
    let warm_in = DMatrix::from_element(8, 2, sub * 4.0);
    let targets = DMatrix::from_element(2, 3, sub * 2.0);
    let mut pred_out = DMatrix::zeros(2, 3);
    let mut trainer = CeraTrainer::new(&mut model);
    // Warm up lazy optimizer moment buffers once outside the locked hot loop.
    trainer
        .train_step_with_workspace(&ctrl_in, &targets, &warm_in, &mut trainer_ws)
        .expect("warmup trainer step");

    let ((step_loss, emd_val), metrics) = VerifiedEngine::run_verified(|| {
        let loss = trainer
            .train_step_with_workspace(&ctrl_in, &targets, &warm_in, &mut trainer_ws)
            .expect("zero-alloc trainer step");
        trainer
            .model
            .predict_into(&ctrl_in, &mut trainer_ws.cera, &mut pred_out)
            .expect("zero-alloc predict_into");
        let emd = try_earth_movers_distance_with_workspace(&ctrl_in, &warm_in, &mut trainer_ws.emd)
            .expect("zero-alloc EMD");
        (loss, emd)
    });

    assert!(step_loss.is_finite());
    assert!(emd_val.is_finite() && emd_val >= 0.0);
    assert!(pred_out.iter().all(|v| v.is_finite()));
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
