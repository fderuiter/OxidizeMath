// [cite:actuarial_mathematics]
//! Bornhuetter-Ferguson (1972) loss reserving estimator.

use crate::actuarial::reserving::chain_ladder::{LossTriangle, mack_chain_ladder};
use crate::error::ActuarialError;
use alloc::vec::Vec;

/// Bornhuetter-Ferguson reserving summary per origin year.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BornhuetterFergusonResult {
    /// Cumulative development factors $\mathrm{CDF}_i$ to ultimate for each origin year.
    pub cdf_to_ultimate: Vec<f64>,
    /// Expected percent unpaid $1 - 1/\mathrm{CDF}_i$ for each origin year.
    pub pct_unpaid: Vec<f64>,
    /// Bornhuetter-Ferguson `IBNR` reserve $\mathrm{IBNR}_i^{\mathrm{BF}} = E_i (1 - \mathrm{CDF}_i^{-1})$.
    pub ibnr: Vec<f64>,
    /// Bornhuetter-Ferguson ultimate $\hat{U}_i^{\mathrm{BF}} = C_{i, n-1-i} + \mathrm{IBNR}_i^{\mathrm{BF}}$.
    pub ultimates: Vec<f64>,
    /// Total Bornhuetter-Ferguson `IBNR`.
    pub total_ibnr: f64,
    /// Total Bornhuetter-Ferguson projected ultimate.
    pub total_ultimate: f64,
}

/// Computes Bornhuetter-Ferguson `IBNR` reserves and ultimates from a cumulative [`LossTriangle`]
/// and a-priori expected ultimate losses `apriori_ultimates`.
///
/// $$\mathrm{IBNR}_i^{\mathrm{BF}} = E_i \left(1 - \frac{1}{\mathrm{CDF}_i}\right), \qquad
/// \hat{U}_i^{\mathrm{BF}} = C_{i, n-1-i} + \mathrm{IBNR}_i^{\mathrm{BF}}$$
///
/// Reference: Bornhuetter & Ferguson (1972), *PCAS* 59, 181–195; Mack (1993), DOI: `10.2143/AST.23.2.2005092`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Stabilizes immature origin years by weighting unpaid development against a-priori exposure
/// expectations rather than amplifying noisy early claims.
///
/// # Domain of Validity
/// Requires `apriori_ultimates.len() == triangle.size` with finite non-negative entries.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn bornhuetter_ferguson(
    triangle: &LossTriangle,
    apriori_ultimates: &[f64],
) -> Result<BornhuetterFergusonResult, ActuarialError> {
    let n = triangle.size;
    if apriori_ultimates.len() != n {
        return Err(ActuarialError::DimensionMismatch {
            expected: n,
            actual: apriori_ultimates.len(),
        });
    }
    for &e in apriori_ultimates {
        if !e.is_finite() || e < 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "apriori_ultimate",
                value: e,
            });
        }
    }
    let cl = mack_chain_ladder(triangle)?;
    let mut cdf_to_ultimate = Vec::with_capacity(n);
    let mut pct_unpaid = Vec::with_capacity(n);
    let mut ibnr = Vec::with_capacity(n);
    let mut ultimates = Vec::with_capacity(n);
    let mut total_ibnr = 0.0;
    let mut total_ultimate = 0.0;

    for (i, &apriori) in apriori_ultimates.iter().enumerate() {
        let mut cdf = 1.0;
        for &fk in &cl.link_ratios[(n - 1 - i)..] {
            cdf *= fk;
        }
        let unpaid = (1.0 - 1.0 / cdf).clamp(0.0, 1.0);
        let r_i = apriori * unpaid;
        let u_i = cl.latest_paid[i] + r_i;
        cdf_to_ultimate.push(cdf);
        pct_unpaid.push(unpaid);
        ibnr.push(r_i);
        ultimates.push(u_i);
        total_ibnr += r_i;
        total_ultimate += u_i;
    }
    Ok(BornhuetterFergusonResult {
        cdf_to_ultimate,
        pct_unpaid,
        ibnr,
        ultimates,
        total_ibnr,
        total_ultimate,
    })
}
