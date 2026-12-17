//! This module implements the loss functions for the CERA framework.

use crate::error::ClimateError;
use engine_linalg::DenseMatrix as DMatrix;

/// Pre-allocated sorting scratch buffers for zero-allocation 1D Earth Mover's Distance (`W_1`).
#[derive(Debug, Clone)]
pub struct EmdWorkspace {
    col1: Vec<f32>,
    col2: Vec<f32>,
    capacity_rows: usize,
}

impl EmdWorkspace {
    /// Allocates an [`EmdWorkspace`] supporting column distributions of up to `max_rows` samples.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn new(max_rows: usize) -> Self {
        Self {
            col1: Vec::with_capacity(max_rows),
            col2: Vec::with_capacity(max_rows),
            capacity_rows: max_rows,
        }
    }

    /// Maximum sample rows supported without heap reallocation.
    #[verified_engine::verified]
    pub fn capacity_rows(&self) -> usize {
        self.capacity_rows
    }
}

/// Fallible Mean Squared Error (MSE) between two matrices of identical shape.
///
/// Returns [`ClimateError::ShapeMismatch`] if `y_true` and `y_pred` differ in dimensions.
#[verified_engine::verified]
pub fn try_mse_loss(y_true: &DMatrix<f32>, y_pred: &DMatrix<f32>) -> Result<f32, ClimateError> {
    if y_true.shape() != y_pred.shape() {
        return Err(ClimateError::ShapeMismatch {
            context: "Matrices must have the same shape for MSE.",
            expected: y_true.shape(),
            actual: y_pred.shape(),
        });
    }
    let count =
        y_true
            .nrows()
            .checked_mul(y_true.ncols())
            .ok_or(ClimateError::DimensionOverflow {
                context: "try_mse_loss element count",
            })?;
    if count == 0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f32;
    for c in 0..y_true.ncols() {
        for r in 0..y_true.nrows() {
            let diff = y_true[(r, c)] - y_pred[(r, c)];
            sum_sq += diff * diff;
        }
    }
    Ok(sum_sq / count as f32)
}

/// Computes the Mean Squared Error (MSE) between two matrices.
///
/// # Arguments
///
/// * `y_true` - The ground truth values.
/// * `y_pred` - The predicted values.
///
/// # Returns
///
/// The mean squared error.
#[verified_engine::verified]
pub fn mse_loss(y_true: &DMatrix<f32>, y_pred: &DMatrix<f32>) -> f32 {
    try_mse_loss(y_true, y_pred).unwrap_or_else(|e| panic!("{e}"))
}

/// Zero-allocation Earth Mover's Distance (`W_1`) across the first `ncols` paired 1D column distributions.
#[verified_engine::verified]
pub(crate) fn try_earth_movers_distance_cols_with_workspace(
    z1: &DMatrix<f32>,
    z2: &DMatrix<f32>,
    ncols: usize,
    workspace: &mut EmdWorkspace,
) -> Result<f32, ClimateError> {
    if z1.nrows() != z2.nrows() || z1.ncols() < ncols || z2.ncols() < ncols {
        return Err(ClimateError::ShapeMismatch {
            context: "Matrices must have compatible shape for EMD.",
            expected: (z1.nrows(), ncols),
            actual: z2.shape(),
        });
    }
    let nrows = z1.nrows();
    if ncols == 0 || nrows == 0 {
        return Ok(0.0);
    }
    let avail = workspace
        .capacity_rows
        .min(workspace.col1.capacity())
        .min(workspace.col2.capacity());
    if nrows > avail {
        return Err(ClimateError::Math(
            math_commons::error::MathError::WorkspaceTooSmall {
                required: nrows,
                available: avail,
            },
        ));
    }

    let mut total_emd = 0.0_f32;
    for i in 0..ncols {
        workspace.col1.clear();
        for r in 0..nrows {
            workspace.col1.push(z1[(r, i)]);
        }
        workspace.col2.clear();
        for r in 0..nrows {
            workspace.col2.push(z2[(r, i)]);
        }

        let emd_i =
            engine_prob::ot::wasserstein_1d_f32_inplace(&mut workspace.col1, &mut workspace.col2)
                .unwrap_or(0.0);
        total_emd += emd_i;
    }

    Ok(total_emd / ncols as f32)
}

/// Zero-allocation Earth Mover's Distance (`W_1`) across paired 1D column distributions using `workspace`.
#[verified_engine::verified]
pub fn try_earth_movers_distance_with_workspace(
    z1: &DMatrix<f32>,
    z2: &DMatrix<f32>,
    workspace: &mut EmdWorkspace,
) -> Result<f32, ClimateError> {
    if z1.shape() != z2.shape() {
        return Err(ClimateError::ShapeMismatch {
            context: "Matrices must have the same shape for EMD.",
            expected: z1.shape(),
            actual: z2.shape(),
        });
    }
    try_earth_movers_distance_cols_with_workspace(z1, z2, z1.ncols(), workspace)
}

/// Fallible Earth Mover's Distance (EMD) across paired 1D column distributions.
///
/// Returns [`ClimateError::ShapeMismatch`] if `z1` and `z2` differ in dimensions.
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn try_earth_movers_distance(
    z1: &DMatrix<f32>,
    z2: &DMatrix<f32>,
) -> Result<f32, ClimateError> {
    let mut workspace = EmdWorkspace::new(z1.nrows());
    try_earth_movers_distance_with_workspace(z1, z2, &mut workspace)
}

/// Computes the Earth Mover's Distance (EMD) for multiple 1D distributions.
///
/// This function takes two matrices where each column represents a 1D distribution.
/// It computes the EMD for each pair of columns and returns the average.
///
/// # Arguments
///
/// * `z1` - The first set of distributions, with shape (n_samples, n_distributions).
/// * `z2` - The second set of distributions, with shape (n_samples, n_distributions).
///
/// # Returns
///
/// The average Earth Mover's Distance.
///
/// # Examples
///
/// ```rust
/// # use domain_climate::__doctest_facade as math_explorer;
/// use math_explorer::climate::loss::{cera_loss, earth_movers_distance};
/// use math_explorer::engine_linalg::DenseMatrix as DMatrix;
///
/// let control = DMatrix::from_row_slice(4, 1, &[1.0_f32, 2.0, 3.0, 4.0]);
/// let warm = DMatrix::from_row_slice(4, 1, &[3.0_f32, 4.0, 5.0, 6.0]);
/// let emd = earth_movers_distance(&control, &warm);
/// assert!((emd - 2.0).abs() < 1e-6);
///
/// let total = cera_loss(0.5, 0.25, emd, 0.2, 0.1);
/// assert!((total - (0.7 * 0.5 + 0.2 * 0.25 + 0.1 * 2.0)).abs() < 1e-6);
/// ```
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn earth_movers_distance(z1: &DMatrix<f32>, z2: &DMatrix<f32>) -> f32 {
    try_earth_movers_distance(z1, z2).unwrap_or_else(|e| panic!("{e}"))
}

/// Computes the combined loss for the CERA framework.
/// The total loss is a weighted sum of the reconstruction loss, the prediction
/// loss, and the EMD loss.
///
/// # Arguments
///
/// * `reconstruction_loss` - The MSE of the autoencoder reconstruction.
/// * `prediction_loss` - The MSE of the predictor output.
/// * `emd_loss` - The Earth Mover's Distance between latent representations.
/// * `lambda_pred` - The weight for the prediction loss.
/// * `lambda_emd` - The weight for the EMD loss.
///
/// # Returns
///
/// The total weighted loss.
#[verified_engine::verified]
pub fn cera_loss(
    reconstruction_loss: f32,
    prediction_loss: f32,
    emd_loss: f32,
    lambda_pred: f32,
    lambda_emd: f32,
) -> f32 {
    (1.0 - lambda_pred - lambda_emd).max(0.0) * reconstruction_loss
        + lambda_pred * prediction_loss
        + lambda_emd * emd_loss
}

/// Computes the mean empirical Continuous Ranked Probability Score (`CRPS`) across ensemble
/// forecast columns `(n_members, n_targets)` against scalar `observations`.
#[verified_engine::verified(alloc_ok = "workspace_init")]
pub fn ensemble_crps_loss(
    ensemble_forecasts: &DMatrix<f32>,
    observations: &[f32],
) -> math_commons::error::MathResult<f64> {
    use math_commons::error::MathError;
    use math_commons::math_kernel::types::Dimension;
    use pure_math::pure_math::statistics::calibration::ensemble_crps_sorted;

    if ensemble_forecasts.ncols() != observations.len() {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(observations.len()),
            actual: Dimension(ensemble_forecasts.ncols()),
        });
    }
    if observations.is_empty() || ensemble_forecasts.nrows() == 0 {
        return Err(MathError::NumericalError {
            reason: "ensemble_crps_loss requires non-empty ensemble members and observations",
        });
    }

    let mut sorted_col = Vec::with_capacity(ensemble_forecasts.nrows());
    let mut total_crps = 0.0;
    for (col_idx, &obs) in observations.iter().enumerate() {
        sorted_col.clear();
        for &val in ensemble_forecasts.column(col_idx).iter() {
            if !val.is_finite() {
                return Err(MathError::NumericalError {
                    reason: "Ensemble forecast contains non-finite value",
                });
            }
            sorted_col.push(f64::from(val));
        }
        sorted_col.sort_unstable_by(|a, b| a.total_cmp(b));
        total_crps += ensemble_crps_sorted(&sorted_col, f64::from(obs))?;
    }
    Ok(total_crps / (observations.len() as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_linalg::DenseMatrix as DMatrix;

    #[test]
    #[verified_engine::verified]
    fn test_mse_loss() {
        let y_true = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let y_pred = DMatrix::from_row_slice(2, 2, &[1.0, 3.0, 2.0, 4.0]);
        // Differences are 0, -1, 1, 0. Squared differences are 0, 1, 1, 0.
        // Sum of squared differences is 2.
        // MSE = 2 / 4 = 0.5.
        let loss = mse_loss(&y_true, &y_pred);
        assert!((loss - 0.5).abs() < math_commons::registry::TOLERANCE_FAST_F32);
    }

    #[test]
    #[verified_engine::verified]
    fn test_earth_movers_distance() {
        // Two distributions for the first channel, two for the second
        let z1 = DMatrix::from_row_slice(4, 2, &[1.0, 8.0, 2.0, 7.0, 3.0, 6.0, 4.0, 5.0]);
        let z2 = DMatrix::from_row_slice(4, 2, &[5.0, 4.0, 6.0, 3.0, 7.0, 2.0, 8.0, 1.0]);

        // Channel 1: z1_sorted = [1,2,3,4], z2_sorted = [5,6,7,8]
        // Diff = [4,4,4,4]. Sum of abs diff = 16. EMD_1 = 16 / 4 = 4.

        // Channel 2: z1_sorted = [5,6,7,8], z2_sorted = [1,2,3,4]
        // Diff = [4,4,4,4]. Sum of abs diff = 16. EMD_2 = 16 / 4 = 4.

        // Average EMD = (4 + 4) / 2 = 4.
        let emd = earth_movers_distance(&z1, &z2);
        assert!((emd - 4.0).abs() < math_commons::registry::TOLERANCE_FAST_F32);
    }

    #[test]
    #[verified_engine::verified]
    fn test_ensemble_crps_loss() {
        // Two forecast columns, each with ensemble [0.0, 2.0] against observations [1.0, 1.0] -> CRPS = 0.5.
        let ens = DMatrix::from_row_slice(2, 2, &[2.0_f32, 2.0, 0.0, 0.0]);
        let obs = [1.0_f32, 1.0];
        let crps = ensemble_crps_loss(&ens, &obs).expect("ensemble crps");
        assert!((crps - 0.5).abs() < math_commons::registry::TOLERANCE_STANDARD);
    }
}

pure_math::mms_convergence_verification!(
    module = "climate",
    test = {
        let z1 = engine_linalg::DenseMatrix::from_column_slice(2, 1, &[0.0_f32, 1.0]);
        let z2 = engine_linalg::DenseMatrix::from_column_slice(2, 1, &[1.0_f32, 2.0]);
        let emd_same = earth_movers_distance(&z1, &z1);
        let emd_shift = earth_movers_distance(&z1, &z2);
        assert!(emd_same.abs() < 1e-6);
        assert!(emd_shift > 0.0);
    }
);
