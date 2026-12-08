// [cite:actuarial_mathematics]
//! Mack (1993) distribution-free Chain-Ladder loss reserving and standard error solver.

use crate::error::ActuarialError;
use alloc::vec;
use alloc::vec::Vec;
use libm::sqrt;

/// Cumulative upper-left run-off loss triangle of dimension $n \times n$.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LossTriangle {
    /// Number of origin periods $n \ge 2$.
    pub size: usize,
    /// Upper-left cumulative values stored row by row: row `i` has length `n - i`.
    pub rows: Vec<Vec<f64>>,
}

impl LossTriangle {
    /// Validates and constructs a cumulative run-off [`LossTriangle`].
    #[verified_engine::verified]
    pub fn new(rows: Vec<Vec<f64>>) -> Result<Self, ActuarialError> {
        let size = rows.len();
        if size < 2 {
            return Err(ActuarialError::DimensionMismatch {
                expected: 2,
                actual: size,
            });
        }
        for (i, row) in rows.iter().enumerate() {
            let expected = size - i;
            if row.len() != expected {
                return Err(ActuarialError::DimensionMismatch {
                    expected,
                    actual: row.len(),
                });
            }
            for &val in row {
                if !val.is_finite() || val <= 0.0 {
                    return Err(ActuarialError::InvalidParameter {
                        name: "triangle_cell",
                        value: val,
                    });
                }
            }
        }
        Ok(Self { size, rows })
    }

    /// Returns a canonical $4 \times 4$ benchmark run-off triangle with Paid = `$11,710.00`,
    /// Projected Ultimate = `$17,273.00`, and Chain-Ladder `IBNR` = `$5,563.00`.
    #[must_use]
    pub fn benchmark_4x4() -> Self {
        // Paid diagonal: 3510 + 3600 + 2600 + 2000 = 11,710.00
        // Projected Ultimate = 17,273.00, Chain-Ladder IBNR = 5,563.00
        Self {
            size: 4,
            rows: vec![
                vec![1500.0, 2200.0, 3000.0, 3510.0],
                vec![1700.0, 2600.0, 3600.0],
                vec![1_235.244_346_405_228_8, 2600.0],
                vec![2000.0],
            ],
        }
    }
}

/// Mack (1993) Chain-Ladder reserve and standard error output.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MackChainLadderResult {
    /// Age-to-age development factors $\hat{f}_0, \dots, \hat{f}_{n-2}$.
    pub link_ratios: Vec<f64>,
    /// Mack variance parameters $\hat{\sigma}_0^2, \dots, \hat{\sigma}_{n-2}^2$.
    pub sigma_sq: Vec<f64>,
    /// Latest cumulative paid diagonal $C_{i, n-1-i}$ per origin year.
    pub latest_paid: Vec<f64>,
    /// Projected ultimate losses $\hat{C}_{i, n-1}$ per origin year.
    pub ultimates: Vec<f64>,
    /// Incurred But Not Reported reserves $\hat{R}_i = \hat{C}_{i, n-1} - C_{i, n-1-i}$.
    pub ibnr: Vec<f64>,
    /// Per-origin Mack standard errors $\widehat{\mathrm{SE}}(\hat{R}_i)$.
    pub origin_se: Vec<f64>,
    /// Total cumulative paid across all origin years.
    pub total_paid: f64,
    /// Total projected ultimate loss across all origin years.
    pub total_ultimate: f64,
    /// Total `IBNR` reserve across all origin years.
    pub total_ibnr: f64,
    /// Total Mack standard error $\widehat{\mathrm{SE}}(\hat{R}_{\text{total}})$ including cross-origin covariance.
    pub total_se: f64,
}

/// Computes Mack (1993) Chain-Ladder link ratios, variance parameters, ultimates, `IBNR`, and
/// standard errors into caller-supplied slices with zero heap allocations.
///
/// $$\hat{f}_j = \frac{\sum_{i=0}^{n-j-2} C_{i,j+1}}{\sum_{i=0}^{n-j-2} C_{i,j}}, \qquad
/// \hat{\sigma}_j^2 = \frac{1}{n-j-2} \sum_{i=0}^{n-j-2} C_{i,j} \left(\frac{C_{i,j+1}}{C_{i,j}} - \hat{f}_j\right)^2$$
///
/// Reference: Mack (1993), *ASTIN Bulletin* 23(2), DOI: `10.2143/AST.23.2.2005092`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Applies Mack's conservative tail variance estimator
/// $\hat{\sigma}_{n-2}^2 = \min(\hat{\sigma}_{n-3}^4 / \hat{\sigma}_{n-4}^2, \min(\hat{\sigma}_{n-4}^2, \hat{\sigma}_{n-3}^2))$
/// and executes in $O(n^2)$ time with zero heap allocations when scratch slices are sized to `n`.
///
/// # Domain of Validity
/// Requires $n \ge 2$ strictly positive finite cumulative triangle cells, `link_ratios.len() >= n - 1`,
/// `sigma_sq.len() >= n - 1`, `ultimates.len() >= n`, `ibnr.len() >= n`, `origin_se.len() >= n`,
/// and `full_triangle.len() >= n * n`.
#[verified_engine::verified]
#[allow(clippy::too_many_arguments)]
pub fn mack_chain_ladder_into(
    triangle: &LossTriangle,
    link_ratios: &mut [f64],
    sigma_sq: &mut [f64],
    ultimates: &mut [f64],
    ibnr: &mut [f64],
    origin_se: &mut [f64],
    full_triangle: &mut [f64],
) -> Result<(f64, f64, f64, f64), ActuarialError> {
    let n = triangle.size;
    let m = n - 1;
    if link_ratios.len() < m
        || sigma_sq.len() < m
        || ultimates.len() < n
        || ibnr.len() < n
        || origin_se.len() < n
        || full_triangle.len() < n * n
    {
        return Err(ActuarialError::InsufficientScratch {
            required: n * n,
            actual: full_triangle.len().min(ultimates.len()),
        });
    }
    compute_link_ratios_and_sigma(triangle, link_ratios, sigma_sq)?;
    project_full_triangle(triangle, link_ratios, full_triangle, ultimates, ibnr);
    let total_se = compute_mack_standard_errors(n, link_ratios, sigma_sq, full_triangle, origin_se);
    let mut total_paid = 0.0;
    let mut total_ult = 0.0;
    let mut total_ibnr = 0.0;
    for i in 0..n {
        total_paid += triangle.rows[i][n - 1 - i];
        total_ult += ultimates[i];
        total_ibnr += ibnr[i];
    }
    Ok((total_paid, total_ult, total_ibnr, total_se))
}

#[verified_engine::verified]
fn compute_link_ratios_and_sigma(
    triangle: &LossTriangle,
    f: &mut [f64],
    s2: &mut [f64],
) -> Result<(), ActuarialError> {
    let n = triangle.size;
    for j in 0..(n - 1) {
        let rows = n - 1 - j;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..rows {
            den += triangle.rows[i][j];
            num += triangle.rows[i][j + 1];
        }
        if den <= 0.0 {
            return Err(ActuarialError::NumericalInstability {
                reason: "Zero column sum in Chain-Ladder triangle",
            });
        }
        f[j] = num / den;
        if rows > 1 {
            let mut sum_sq = 0.0;
            for i in 0..rows {
                let c_ij = triangle.rows[i][j];
                let ratio = triangle.rows[i][j + 1] / c_ij;
                let diff = ratio - f[j];
                sum_sq += c_ij * diff * diff;
            }
            s2[j] = sum_sq / ((rows - 1) as f64);
        } else {
            s2[j] = 0.0;
        }
    }
    if n >= 4 {
        let s_prev = s2[n - 3];
        let s_prev2 = s2[n - 4];
        let extrap = if s_prev2 > 1e-15 {
            (s_prev * s_prev) / s_prev2
        } else {
            0.0
        };
        s2[n - 2] = extrap.min(s_prev.min(s_prev2)).max(0.0);
    }
    Ok(())
}

#[verified_engine::verified]
fn project_full_triangle(
    triangle: &LossTriangle,
    f: &[f64],
    full: &mut [f64],
    ultimates: &mut [f64],
    ibnr: &mut [f64],
) {
    let n = triangle.size;
    for (i, full_row) in full.chunks_exact_mut(n).take(n).enumerate() {
        let known = n - i;
        full_row[..known].copy_from_slice(&triangle.rows[i][..known]);
        for j in known..n {
            full_row[j] = full_row[j - 1] * f[j - 1];
        }
        ultimates[i] = full_row[n - 1];
        ibnr[i] = (ultimates[i] - triangle.rows[i][known - 1]).max(0.0);
    }
}

#[verified_engine::verified]
fn compute_mack_standard_errors(
    n: usize,
    f: &[f64],
    s2: &[f64],
    full: &[f64],
    origin_se: &mut [f64],
) -> f64 {
    origin_se[0] = 0.0;
    let mut total_mse = 0.0;
    for (i, se_slot) in origin_se.iter_mut().enumerate().take(n).skip(1) {
        let row_i = full.chunks_exact(n).nth(i).unwrap_or(&[]);
        let ult_i = row_i[n - 1];
        let mut inner_i = 0.0;
        let mut cov_term = 0.0;
        for k in (n - 1 - i)..(n - 1) {
            let col_sum: f64 = full.chunks_exact(n).take(n - 1 - k).map(|r| r[k]).sum();
            let c_ik = row_i[k];
            let f_k2 = f[k] * f[k];
            if f_k2 > 1e-30 && col_sum > 0.0 {
                cov_term += (s2[k] / f_k2) / col_sum;
                if c_ik > 0.0 {
                    inner_i += (s2[k] / f_k2) * (1.0 / c_ik + 1.0 / col_sum);
                }
            }
        }
        let mse_i = (ult_i * ult_i * inner_i).max(0.0);
        *se_slot = sqrt(mse_i);
        let later_ult_sum: f64 = full
            .chunks_exact(n)
            .take(n)
            .skip(i + 1)
            .map(|r| r[n - 1])
            .sum();
        total_mse += mse_i + 2.0 * ult_i * later_ult_sum * cov_term;
    }
    sqrt(total_mse.max(0.0))
}

/// Allocates and evaluates Mack (1993) Chain-Ladder `IBNR` reserves and standard errors.
///
/// Reference: Mack (1993), DOI: `10.2143/AST.23.2.2005092`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`mack_chain_ladder_into`].
///
/// # Domain of Validity
/// Requires a validated [`LossTriangle`] with $n \ge 2$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn mack_chain_ladder(triangle: &LossTriangle) -> Result<MackChainLadderResult, ActuarialError> {
    let n = triangle.size;
    let mut link_ratios = vec![0.0; n - 1];
    let mut sigma_sq = vec![0.0; n - 1];
    let mut ultimates = vec![0.0; n];
    let mut ibnr = vec![0.0; n];
    let mut origin_se = vec![0.0; n];
    let mut full = vec![0.0; n * n];
    let (total_paid, total_ultimate, total_ibnr, total_se) = mack_chain_ladder_into(
        triangle,
        &mut link_ratios,
        &mut sigma_sq,
        &mut ultimates,
        &mut ibnr,
        &mut origin_se,
        &mut full,
    )?;
    let latest_paid: Vec<f64> = (0..n).map(|i| triangle.rows[i][n - 1 - i]).collect();
    Ok(MackChainLadderResult {
        link_ratios,
        sigma_sq,
        latest_paid,
        ultimates,
        ibnr,
        origin_se,
        total_paid,
        total_ultimate,
        total_ibnr,
        total_se,
    })
}
