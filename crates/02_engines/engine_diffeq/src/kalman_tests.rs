// [cite:engine_diffeq]
use super::*;
use alloc::vec;
use math_scalars::ComplexField;

#[derive(Debug)]
struct MockCvModel {
    process_noise: f64,
    measurement_noise: f64,
}

impl KalmanModel<f64> for MockCvModel {
    #[verified_engine::verified]
    fn transition_matrix(&self, dt: f64) -> DenseMatrix<f64> {
        DenseMatrix::from_row_slice(2, 2, &[1.0, dt, 0.0, 1.0])
    }

    #[verified_engine::verified]
    fn measurement_matrix(&self) -> DenseMatrix<f64> {
        DenseMatrix::from_row_slice(1, 2, &[1.0, 0.0])
    }

    #[verified_engine::verified]
    fn process_noise(&self, _dt: f64) -> DenseMatrix<f64> {
        DenseMatrix::identity(2, 2) * self.process_noise
    }

    #[verified_engine::verified]
    fn measurement_noise(&self) -> DenseMatrix<f64> {
        DenseMatrix::from_element(1, 1, self.measurement_noise)
    }
}

#[test]
#[verified_engine::verified]
fn test_kalman_predict_logic() -> Result<(), KalmanError> {
    let dt = 1.0;
    let model = MockCvModel {
        process_noise: 0.0,
        measurement_noise: 1.0,
    };
    let x_init = DenseVector::from_vec(vec![0.0, 10.0]);
    let p_init = DenseMatrix::identity(2, 2);
    let mut kf = KalmanFilter::builder(model, dt)
        .initial_state(x_init)
        .initial_covariance(p_init)
        .build()?;
    kf.predict();
    assert!(ComplexField::abs(kf.state[0] - 10.0) < math_commons::registry::TOLERANCE_FAST);
    assert!(ComplexField::abs(kf.state[1] - 10.0) < math_commons::registry::TOLERANCE_FAST);
    Ok(())
}

#[test]
#[verified_engine::verified]
fn test_extended_kalman_filter() -> Result<(), KalmanError> {
    struct NonLinearModel;
    impl KalmanSystem<f64> for NonLinearModel {
        #[verified_engine::verified]
        fn predict_state(
            &self,
            state: &DenseVector<f64>,
            _dt: f64,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            let x = state[0];
            let x_pred = ComplexField::sqrt(x);
            let f_jacobian = 0.5 / x_pred;
            (
                DenseVector::from_element(1, x_pred),
                DenseMatrix::from_element(1, 1, f_jacobian),
            )
        }

        #[verified_engine::verified]
        fn predict_measurement(
            &self,
            state: &DenseVector<f64>,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            let x = state[0];
            let z_pred = x * x;
            let h_jacobian = 2.0 * x;
            (
                DenseVector::from_element(1, z_pred),
                DenseMatrix::from_element(1, 1, h_jacobian),
            )
        }

        #[verified_engine::verified]
        fn process_noise(&self, _dt: f64) -> DenseMatrix<f64> {
            DenseMatrix::from_element(1, 1, 0.1)
        }

        #[verified_engine::verified]
        fn measurement_noise(&self) -> DenseMatrix<f64> {
            DenseMatrix::from_element(1, 1, 0.1)
        }
    }

    let mut kf = KalmanFilter::builder(NonLinearModel, 1.0)
        .initial_state(DenseVector::from_element(1, 100.0))
        .initial_covariance(DenseMatrix::from_element(1, 1, 1.0))
        .build()?;
    kf.predict();
    assert!(
        ComplexField::abs(kf.state[0] - 10.0) < math_commons::registry::TOLERANCE_FAST,
        "Prediction step failed"
    );
    let measurement = DenseVector::from_element(1, 100.0);
    kf.update(&measurement)?;
    assert!(
        ComplexField::abs(kf.state[0] - 10.0) < 0.5,
        "Update step diverged: {}",
        kf.state[0]
    );
    Ok(())
}

#[test]
#[verified_engine::verified]
fn test_singular_covariance_error() -> Result<(), KalmanError> {
    struct SingularModel;
    impl KalmanSystem<f64> for SingularModel {
        #[verified_engine::verified]
        fn predict_state(
            &self,
            state: &DenseVector<f64>,
            _dt: f64,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            (state.clone(), DenseMatrix::identity(1, 1))
        }

        #[verified_engine::verified]
        fn predict_measurement(
            &self,
            _state: &DenseVector<f64>,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            (DenseVector::from_element(1, 0.0), DenseMatrix::zeros(1, 1))
        }

        #[verified_engine::verified]
        fn process_noise(&self, _dt: f64) -> DenseMatrix<f64> {
            DenseMatrix::zeros(1, 1)
        }

        #[verified_engine::verified]
        fn measurement_noise(&self) -> DenseMatrix<f64> {
            DenseMatrix::zeros(1, 1)
        }
    }

    let mut kf = KalmanFilter::builder(SingularModel, 1.0)
        .initial_state(DenseVector::from_element(1, 0.0))
        .initial_covariance(DenseMatrix::identity(1, 1))
        .build()?;
    let measurement = DenseVector::from_element(1, 1.0);
    let result = kf.update(&measurement);
    assert_eq!(result, Err(KalmanError::MatrixInversionError));
    Ok(())
}

#[test]
#[verified_engine::verified]
fn test_dimension_mismatch() {
    let model = MockCvModel {
        process_noise: 0.0,
        measurement_noise: 1.0,
    };
    let state = DenseVector::from_element(2, 0.0);
    let cov = DenseMatrix::from_element(3, 3, 1.0);
    let result = KalmanFilter::builder(model, 1.0)
        .initial_state(state)
        .initial_covariance(cov)
        .build();
    match result {
        Err(KalmanError::Math(math_commons::error::MathError::DimensionMismatch {
            expected,
            actual,
        })) => {
            assert_eq!(expected.0, 2);
            assert_eq!(actual.0, 9);
        }
        _ => panic!("Expected Math::DimensionMismatch error, got {result:?}"),
    }
}

#[test]
#[verified_engine::verified]
fn test_builder_missing_fields() {
    let model = MockCvModel {
        process_noise: 0.0,
        measurement_noise: 1.0,
    };
    let result = KalmanFilter::builder(model, 1.0).build();
    match result {
        Err(KalmanError::InitializationError(field)) => {
            assert_eq!(field, "initial_state");
        }
        _ => panic!("Expected InitializationError, got {result:?}"),
    }
}

struct GenericCvModel<T> {
    q: T,
    r: T,
}

impl<T: RealField + Copy> KalmanModel<T> for GenericCvModel<T> {
    #[verified_engine::verified]
    fn transition_matrix(&self, dt: T) -> DenseMatrix<T> {
        DenseMatrix::from_row_slice(2, 2, &[T::one(), dt, T::zero(), T::one()])
    }

    #[verified_engine::verified]
    fn measurement_matrix(&self) -> DenseMatrix<T> {
        DenseMatrix::from_row_slice(1, 2, &[T::one(), T::zero()])
    }

    #[verified_engine::verified]
    fn process_noise(&self, dt: T) -> DenseMatrix<T> {
        DenseMatrix::identity(2, 2) * (self.q * dt)
    }

    #[verified_engine::verified]
    fn measurement_noise(&self) -> DenseMatrix<T> {
        DenseMatrix::from_element(1, 1, self.r)
    }
}

#[verified_engine::verified]
fn assert_diffuse_prior_spd<T: RealField + Copy>(prior_scale: T, dt: T, q: T, r: T, z1: T, z2: T) {
    let model = GenericCvModel { q, r };
    let mut kf = KalmanFilter::builder(model, dt)
        .initial_state(DenseVector::from_element(2, T::zero()))
        .initial_covariance(DenseMatrix::identity(2, 2) * prior_scale)
        .build()
        .expect("valid filter");
    kf.predict();
    assert_eq!(kf.covariance[(0, 1)], kf.covariance[(1, 0)]);

    kf.update(&DenseVector::from_element(1, z1))
        .expect("first diffuse update succeeds");
    let p00 = kf.covariance[(0, 0)];
    let p01 = kf.covariance[(0, 1)];
    let p10 = kf.covariance[(1, 0)];
    let p11 = kf.covariance[(1, 1)];
    assert_eq!(p01, p10);
    assert!(p00 > T::zero() && p11 > T::zero());
    assert!(p00 * p11 - p01 * p10 > T::zero());

    let prev_pos = kf.state[0];
    kf.update(&DenseVector::from_element(1, z2))
        .expect("second update succeeds");
    assert!(kf.state[0] > prev_pos);
    assert_eq!(kf.covariance[(0, 1)], kf.covariance[(1, 0)]);
    let det2 = kf.covariance[(0, 0)] * kf.covariance[(1, 1)]
        - kf.covariance[(0, 1)] * kf.covariance[(1, 0)];
    assert!(det2 > T::zero());
}

#[test]
#[verified_engine::verified]
fn test_diffuse_prior_bucy_joseph_spd_f32_and_f64() {
    assert_diffuse_prior_spd::<f32>(1.0e7_f32, 0.5_f32, 1.0e-3_f32, 1.0_f32, 10.0_f32, 14.0_f32);
    assert_diffuse_prior_spd::<f64>(1.0e15_f64, 0.5_f64, 1.0e-3_f64, 1.0_f64, 10.0_f64, 14.0_f64);
}

#[test]
#[verified_engine::verified]
fn test_update_mismatched_measurement_and_bad_model_shapes() -> Result<(), KalmanError> {
    let model = MockCvModel {
        process_noise: 0.1,
        measurement_noise: 1.0,
    };
    let mut kf = KalmanFilter::builder(model, 0.1)
        .initial_state(DenseVector::from_vec(vec![2.0, -1.0]))
        .initial_covariance(DenseMatrix::identity(2, 2))
        .build()?;
    let saved_state = kf.state.clone();
    let saved_cov = kf.covariance.clone();

    let bad_meas = DenseVector::from_vec(vec![1.0, 2.0]);
    let err = kf
        .update(&bad_meas)
        .expect_err("mismatched measurement must error");
    assert_eq!(
        err,
        KalmanError::Math(math_commons::error::MathError::DimensionMismatch {
            expected: math_commons::math_kernel::types::Dimension(1),
            actual: math_commons::math_kernel::types::Dimension(2),
        })
    );
    assert_eq!(kf.state, saved_state);
    assert_eq!(kf.covariance, saved_cov);

    let nan_meas = DenseVector::from_element(1, f64::NAN);
    assert!(kf.update(&nan_meas).is_err());
    assert_eq!(kf.state, saved_state);
    assert_eq!(kf.covariance, saved_cov);

    kf.dt = 0.0;
    kf.predict();
    assert_eq!(kf.state, saved_state);
    assert_eq!(kf.covariance, saved_cov);
    kf.dt = -0.5;
    kf.predict();
    assert_eq!(kf.state, saved_state);
    Ok(())
}

#[test]
#[verified_engine::verified]
fn test_update_mismatched_h_and_r_dimensions() -> Result<(), KalmanError> {
    struct BadShapesModel {
        bad_r: bool,
    }
    impl KalmanSystem<f64> for BadShapesModel {
        fn predict_state(
            &self,
            state: &DenseVector<f64>,
            _dt: f64,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            (state.clone(), DenseMatrix::identity(2, 2))
        }
        fn predict_measurement(
            &self,
            _state: &DenseVector<f64>,
        ) -> (DenseVector<f64>, DenseMatrix<f64>) {
            let h = if self.bad_r {
                DenseMatrix::from_row_slice(1, 2, &[1.0, 0.0])
            } else {
                DenseMatrix::identity(2, 2)
            };
            (DenseVector::from_element(1, 0.0), h)
        }
        fn process_noise(&self, _dt: f64) -> DenseMatrix<f64> {
            DenseMatrix::identity(2, 2)
        }
        fn measurement_noise(&self) -> DenseMatrix<f64> {
            if self.bad_r {
                DenseMatrix::identity(2, 2)
            } else {
                DenseMatrix::identity(1, 1)
            }
        }
    }

    for bad_r in [false, true] {
        let mut kf = KalmanFilter::builder(BadShapesModel { bad_r }, 0.1)
            .initial_state(DenseVector::from_element(2, 1.0))
            .initial_covariance(DenseMatrix::identity(2, 2))
            .build()?;
        let res = kf.update(&DenseVector::from_element(1, 3.0));
        assert!(matches!(
            res,
            Err(KalmanError::Math(
                math_commons::error::MathError::DimensionMismatch { .. }
            ))
        ));
    }
    Ok(())
}
