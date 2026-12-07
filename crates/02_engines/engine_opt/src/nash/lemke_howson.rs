// [cite:engine_opt]
//! Lexicographic Lemke-Howson complementary pivoting for two-player bimatrix Nash equilibria.

use crate::error::OptError;
use engine_linalg::mat_idx;
use math_scalars::workspace::ScalarWorkspace;

const PIVOT_COL_TOL: f64 = 1.0e-11;
const LEX_TIE_TOL: f64 = 1.0e-12;

/// Equilibrium telemetry returned by [`solve_bimatrix_lemke_howson`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BimatrixNashStats {
    /// Number of complementary Gauss-Jordan pivots executed.
    pub pivots: usize,
    /// Equilibrium expected payoff $x^{\star T} A y^\star$ for row player 1.
    pub payoff_a: f64,
    /// Equilibrium expected payoff $x^{\star T} B y^\star$ for column player 2.
    pub payoff_b: f64,
    /// Worst-case unilateral deviation regret $\max(\varepsilon_1, \varepsilon_2)$.
    pub max_regret: f64,
}

/// Returns the exact `SolverWorkspace<f64>` capacity required by [`solve_bimatrix_lemke_howson`].
#[inline]
#[must_use]
pub const fn nash_bimatrix_workspace_len(m: usize, n: usize) -> usize {
    let total_labels = m.saturating_add(n);
    let cols = total_labels.saturating_add(1);
    let tab1 = m.saturating_mul(cols);
    let tab2 = n.saturating_mul(cols);
    tab1.saturating_add(tab2).saturating_add(total_labels)
}

/// Computes an exact mixed-strategy Nash equilibrium $(x^\star, y^\star)$ of a two-player bimatrix game $(A, B)$.
///
/// $$
/// x^{\star T} A y^\star \ge e_i^T A y^\star \;\; \forall i, \qquad
/// x^{\star T} B y^\star \ge x^{\star T} B e_j \;\; \forall j
/// $$
///
/// Reference: Lemke & Howson (1964), DOI: 10.1137/0112033; von Stengel (2002), Handbook of Game Theory.
///
/// # Stability
/// Normalizes $A$ and $B$ independently onto `[1.0, 2.0]` without altering best-response correspondences and breaks
/// minimum-ratio ties lexicographically across the embedded identity columns $(I_m, I_n)$, preventing cycling on degenerate games.
///
/// # Domain of Validity
/// Requires `m >= 1`, `n >= 1`, row-major finite `payoff_a` (`m * n`) and `payoff_b` (`m * n`),
/// `strat_a` (`m`), `strat_b` (`n`), and `ws.len() >= nash_bimatrix_workspace_len(m, n)`.
#[verified_engine::verified]
pub fn solve_bimatrix_lemke_howson(
    payoff_a: &[f64],
    payoff_b: &[f64],
    m: usize,
    n: usize,
    strat_a: &mut [f64],
    strat_b: &mut [f64],
    ws: &mut ScalarWorkspace<'_, f64>,
) -> Result<BimatrixNashStats, OptError> {
    validate_bimatrix_inputs(payoff_a, payoff_b, m, n, strat_a.len(), strat_b.len())?;
    let req = nash_bimatrix_workspace_len(m, n);
    if ws.len() < req {
        return Err(OptError::WorkspaceTooSmall {
            required: req,
            available: ws.len(),
        });
    }
    let cols = 1 + m + n;
    let (tab1, mut r1) = ws.try_split(m * cols)?;
    let (tab2, mut r2) = r1.try_split(n * cols)?;
    let (basis_f64, _) = r2.try_split(m + n)?;
    let (basis1, basis2) = basis_f64.split_at_mut(m);

    init_shifted_tableaux(payoff_a, payoff_b, m, n, tab1, tab2, basis1, basis2);

    let max_pivots = (m + n).saturating_mul(m + n).saturating_add(64).max(128);
    let dropped = 0usize;
    let mut leaving = pivot_tableau(tab2, basis2, n, cols, 1 + m, dropped)?;
    let mut pivots = 1usize;
    let mut enter_in_t1 = true;

    while leaving != dropped {
        if pivots >= max_pivots {
            return Err(OptError::ConvergenceFailed { iterations: pivots });
        }
        leaving = if enter_in_t1 {
            pivot_tableau(tab1, basis1, m, cols, 1, leaving)?
        } else {
            pivot_tableau(tab2, basis2, n, cols, 1 + m, leaving)?
        };
        enter_in_t1 = !enter_in_t1;
        pivots += 1;
    }

    extract_normalized_strategies(tab1, basis1, tab2, basis2, m, n, cols, strat_a, strat_b)?;
    Ok(compute_bimatrix_stats(
        payoff_a, payoff_b, m, n, strat_a, strat_b, pivots,
    ))
}

#[verified_engine::verified]
fn validate_bimatrix_inputs(
    payoff_a: &[f64],
    payoff_b: &[f64],
    m: usize,
    n: usize,
    sa_len: usize,
    sb_len: usize,
) -> Result<(), OptError> {
    let mn = m.checked_mul(n).ok_or(OptError::InvalidDimension)?;
    if m == 0
        || n == 0
        || payoff_a.len() != mn
        || payoff_b.len() != mn
        || sa_len != m
        || sb_len != n
    {
        return Err(OptError::InvalidDimension);
    }
    if payoff_a.iter().any(|v| !v.is_finite()) || payoff_b.iter().any(|v| !v.is_finite()) {
        return Err(OptError::NonFiniteInput);
    }
    Ok(())
}

#[verified_engine::verified]
fn matrix_min_max(payoff: &[f64]) -> (f64, f64) {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    for &v in payoff {
        min_u = min_u.min(v);
        max_u = max_u.max(v);
    }
    (min_u, max_u)
}

#[inline]
#[verified_engine::verified]
fn rescale_payoff_entry(u: f64, min_u: f64, max_u: f64, half_spread: f64) -> f64 {
    if max_u <= min_u {
        1.0
    } else if half_spread > 0.0 {
        ((0.5 * u - 0.5 * min_u) / half_spread).clamp(0.0, 1.0) + 1.0
    } else {
        ((u - min_u) / (max_u - min_u)).clamp(0.0, 1.0) + 1.0
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn init_shifted_tableaux(
    payoff_a: &[f64],
    payoff_b: &[f64],
    m: usize,
    n: usize,
    tab1: &mut [f64],
    tab2: &mut [f64],
    basis1: &mut [f64],
    basis2: &mut [f64],
) {
    let (min_a, max_a) = matrix_min_max(payoff_a);
    let half_spread_a = 0.5 * max_a - 0.5 * min_a;
    let (min_b, max_b) = matrix_min_max(payoff_b);
    let half_spread_b = 0.5 * max_b - 0.5 * min_b;
    let cols = 1 + m + n;

    tab1.fill(0.0);
    for i in 0..m {
        tab1[mat_idx(i, 0, cols)] = 1.0;
        tab1[mat_idx(i, 1 + i, cols)] = 1.0;
        for j in 0..n {
            let u_a = payoff_a[mat_idx(i, j, n)];
            tab1[mat_idx(i, 1 + m + j, cols)] =
                rescale_payoff_entry(u_a, min_a, max_a, half_spread_a);
        }
        basis1[i] = i as f64;
    }

    tab2.fill(0.0);
    for j in 0..n {
        tab2[mat_idx(j, 0, cols)] = 1.0;
        for i in 0..m {
            let u_b = payoff_b[mat_idx(i, j, n)];
            tab2[mat_idx(j, 1 + i, cols)] = rescale_payoff_entry(u_b, min_b, max_b, half_spread_b);
        }
        tab2[mat_idx(j, 1 + m + j, cols)] = 1.0;
        basis2[j] = (m + j) as f64;
    }
}

#[verified_engine::verified]
fn pivot_tableau(
    tab: &mut [f64],
    basis: &mut [f64],
    rows: usize,
    cols: usize,
    lex_start: usize,
    enter_label: usize,
) -> Result<usize, OptError> {
    let enter_col = 1 + enter_label;
    let mut best_row: Option<usize> = None;
    for r in 0..rows {
        let a_r = tab[mat_idx(r, enter_col, cols)];
        if a_r <= PIVOT_COL_TOL {
            continue;
        }
        if let Some(b) = best_row {
            if is_lex_smaller(tab, cols, rows, lex_start, enter_col, r, b) {
                best_row = Some(r);
            }
        } else {
            best_row = Some(r);
        }
    }
    let piv_r = best_row.ok_or(OptError::NumericalInstability)?;
    let piv_val = tab[mat_idx(piv_r, enter_col, cols)];
    let inv_piv = 1.0 / piv_val;
    for c in 0..cols {
        tab[mat_idx(piv_r, c, cols)] *= inv_piv;
    }
    tab[mat_idx(piv_r, enter_col, cols)] = 1.0;

    for r in 0..rows {
        if r == piv_r {
            continue;
        }
        let factor = tab[mat_idx(r, enter_col, cols)];
        if factor.abs() > 0.0 {
            for c in 0..cols {
                tab[mat_idx(r, c, cols)] -= factor * tab[mat_idx(piv_r, c, cols)];
            }
            tab[mat_idx(r, enter_col, cols)] = 0.0;
        }
    }

    let leaving = basis[piv_r] as usize;
    basis[piv_r] = enter_label as f64;
    Ok(leaving)
}

#[verified_engine::verified]
fn is_lex_smaller(
    tab: &[f64],
    cols: usize,
    rows: usize,
    lex_start: usize,
    enter_col: usize,
    cand: usize,
    best: usize,
) -> bool {
    let a_c = tab[mat_idx(cand, enter_col, cols)];
    let a_b = tab[mat_idx(best, enter_col, cols)];
    let lhs0 = tab[mat_idx(cand, 0, cols)] * a_b;
    let rhs0 = tab[mat_idx(best, 0, cols)] * a_c;
    let scale0 = 1.0_f64.max(lhs0.abs()).max(rhs0.abs());
    if (lhs0 - rhs0).abs() > LEX_TIE_TOL * scale0 {
        return lhs0 < rhs0;
    }
    for q in 0..rows {
        let col = lex_start + q;
        let lhs = tab[mat_idx(cand, col, cols)] * a_b;
        let rhs = tab[mat_idx(best, col, cols)] * a_c;
        let scale = 1.0_f64.max(lhs.abs()).max(rhs.abs());
        if (lhs - rhs).abs() > LEX_TIE_TOL * scale {
            return lhs < rhs;
        }
    }
    cand < best
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn extract_normalized_strategies(
    tab1: &[f64],
    basis1: &[f64],
    tab2: &[f64],
    basis2: &[f64],
    m: usize,
    n: usize,
    cols: usize,
    strat_a: &mut [f64],
    strat_b: &mut [f64],
) -> Result<(), OptError> {
    strat_a.fill(0.0);
    strat_b.fill(0.0);
    for r in 0..n {
        let lbl = basis2[r] as usize;
        if lbl < m {
            strat_a[lbl] = tab2[r * cols].max(0.0);
        }
    }
    for r in 0..m {
        let lbl = basis1[r] as usize;
        if lbl >= m && lbl < m + n {
            strat_b[lbl - m] = tab1[r * cols].max(0.0);
        }
    }
    normalize_simplex(strat_a)?;
    normalize_simplex(strat_b)
}

#[verified_engine::verified]
fn normalize_simplex(p: &mut [f64]) -> Result<(), OptError> {
    let sum: f64 = p.iter().copied().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(OptError::NumericalInstability);
    }
    for slot in p.iter_mut() {
        *slot /= sum;
        if !slot.is_finite() {
            return Err(OptError::NumericalInstability);
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn compute_bimatrix_stats(
    payoff_a: &[f64],
    payoff_b: &[f64],
    m: usize,
    n: usize,
    strat_a: &[f64],
    strat_b: &[f64],
    pivots: usize,
) -> BimatrixNashStats {
    let mut exp_a = 0.0;
    let mut best_a = f64::NEG_INFINITY;
    for i in 0..m {
        let mut row_u = 0.0;
        for j in 0..n {
            row_u += payoff_a[mat_idx(i, j, n)] * strat_b[j];
        }
        best_a = best_a.max(row_u);
        exp_a += strat_a[i] * row_u;
    }

    let mut exp_b = 0.0;
    let mut best_b = f64::NEG_INFINITY;
    for j in 0..n {
        let mut col_u = 0.0;
        for i in 0..m {
            col_u += strat_a[i] * payoff_b[mat_idx(i, j, n)];
        }
        best_b = best_b.max(col_u);
        exp_b += strat_b[j] * col_u;
    }
    let reg = (best_a - exp_a).max(best_b - exp_b).max(0.0);
    BimatrixNashStats {
        pivots,
        payoff_a: exp_a,
        payoff_b: exp_b,
        max_regret: reg,
    }
}
