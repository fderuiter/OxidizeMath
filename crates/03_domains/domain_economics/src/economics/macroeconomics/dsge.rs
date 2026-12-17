//! Linear rational-expectations `DSGE` solver implementing Blanchard & Kahn (1980) and
//! Klein (2000) via Tier 2 `engine_linalg::qz` generalized real Schur decomposition without
//! inverting singular lead matrices.
//!
//! References:
//! - Blanchard, O. J. & Kahn, C. M. (1980), *Econometrica* 48(5), 1305–1311, DOI: `10.2307/1910572`.
//! - Klein, P. (2000), *Journal of Economic Dynamics and Control* 24(10), 1405–1423.
// [cite:economics]

use crate::error::MacroeconomicsError;
use engine_linalg::{DenseMatrix, GeneralizedEigenvalue, qz_reorder_stable, qz_schur};
use math_memory::OwnedByteArena;

/// Blanchard-Kahn (1980) determinacy classification of a linear rational-expectations model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlanchardKahnStatus {
    /// Number of unstable generalized eigenvalues equals the number of non-predetermined (jump) variables.
    UniqueSaddlePath,
    /// Fewer unstable generalized eigenvalues than jump variables (sunspot indeterminacy).
    Indeterminate,
    /// More unstable generalized eigenvalues than jump variables (no non-explosive equilibrium).
    Explosive,
}

/// Solution of a linear rational-expectations `DSGE` model $A\,\mathbb{E}_t[x_{t+1}] = B x_t + C \varepsilon_t$
/// partitioned into $n_1$ predetermined states $k_t$ and $n_2$ jump variables $y_t$.
#[derive(Debug, Clone)]
pub struct DsgeSolution {
    /// Blanchard-Kahn determinacy classification.
    pub status: BlanchardKahnStatus,
    /// Generalized eigenvalues of pencil $(B, A)$ reordered with stable roots first.
    pub eigenvalues: Vec<GeneralizedEigenvalue<f64>>,
    /// Count of stable generalized eigenvalues ($|\lambda| \le 1 + \mathrm{tol}$).
    pub n_stable: usize,
    /// Count of unstable generalized eigenvalues ($|\lambda| > 1 + \mathrm{tol}$, including $\infty$).
    pub n_unstable: usize,
    /// State transition matrix $P$ (`n1 x n1`) in $k_{t+1} = P k_t + R_k \varepsilon_t$ (if determinate).
    pub state_transition: Option<DenseMatrix<f64>>,
    /// Jump policy matrix $G_y$ (`n2 x n1`) in $y_t = G_y k_t + R_y \varepsilon_t$ (if determinate).
    pub jump_policy: Option<DenseMatrix<f64>>,
    /// Contemporaneous jump shock impact matrix $R_y$ (`n2 x n_shocks`) (if determinate).
    pub jump_shock_impact: Option<DenseMatrix<f64>>,
}

/// Solves $A\,\mathbb{E}_t[x_{t+1}] = B x_t + C \varepsilon_t$ via generalized real Schur (`QZ`)
/// decomposition of $(B, A)$, where the first `n_predetermined` entries of $x_t$ are
/// predetermined states and the remaining `n - n_predetermined` entries are jump variables.
///
/// Follows Blanchard & Kahn (1980, DOI `10.2307/1912186`) and Klein (2000,
/// DOI `10.1016/S0165-1889(99)00045-7`) as specified in `docs/math_specs/domain_economics.md`.
///
/// # Stability
/// Orthogonal `QZ` equivalence transformations preserve backward numerical stability
/// even when the lead matrix $A$ is singular (infinite generalized eigenvalues).
///
/// # Domain of Validity
/// Requires finite square $A, B \in \mathbb{R}^{n \times n}$, $C \in \mathbb{R}^{n \times m}$,
/// and $0 \le n_{\text{predetermined}} \le n$.
pub fn solve_dsge_bk(
    a_lead: &DenseMatrix<f64>,
    b_curr: &DenseMatrix<f64>,
    c_shock: &DenseMatrix<f64>,
    n_predetermined: usize,
    stability_tol: f64,
) -> Result<DsgeSolution, MacroeconomicsError> {
    let n = a_lead.nrows();
    if n == 0 || a_lead.ncols() != n || b_curr.shape() != (n, n) || c_shock.nrows() != n {
        return Err(MacroeconomicsError::DimensionMismatch {
            expected: n,
            actual: b_curr.nrows(),
        });
    }
    if n_predetermined > n {
        return Err(MacroeconomicsError::InvalidParameter {
            name: "n_predetermined",
            value: n_predetermined as f64,
        });
    }
    let tol = if stability_tol.is_finite() && stability_tol > 0.0 {
        stability_tol
    } else {
        1e-9
    };

    // Generalized Schur of (B, A): Q^T B Z = S, Q^T A Z = T, so eigenvalues are lambda = S_ii / T_ii.
    let qz = run_qz_dense(b_curr, a_lead, tol)?;
    let n_stable = qz.n_stable;
    let n_unstable = n - n_stable;
    let n_jump = n - n_predetermined;

    let status = if n_unstable == n_jump {
        BlanchardKahnStatus::UniqueSaddlePath
    } else if n_unstable < n_jump {
        BlanchardKahnStatus::Indeterminate
    } else {
        BlanchardKahnStatus::Explosive
    };

    if status != BlanchardKahnStatus::UniqueSaddlePath {
        return Ok(DsgeSolution {
            status,
            eigenvalues: qz.eigenvalues,
            n_stable,
            n_unstable,
            state_transition: None,
            jump_policy: None,
            jump_shock_impact: None,
        });
    }

    let (state_transition, jump_policy, jump_shock_impact) =
        recover_dsge_policy_matrices(&qz, c_shock, n_predetermined, n_jump)?;

    Ok(DsgeSolution {
        status,
        eigenvalues: qz.eigenvalues,
        n_stable,
        n_unstable,
        state_transition: Some(state_transition),
        jump_policy: Some(jump_policy),
        jump_shock_impact: Some(jump_shock_impact),
    })
}

type DsgePolicyTriple = (DenseMatrix<f64>, DenseMatrix<f64>, DenseMatrix<f64>);

struct QzDenseResult {
    s: DenseMatrix<f64>,
    t: DenseMatrix<f64>,
    q: DenseMatrix<f64>,
    z: DenseMatrix<f64>,
    eigenvalues: Vec<GeneralizedEigenvalue<f64>>,
    n_stable: usize,
}

fn run_qz_dense(
    a: &DenseMatrix<f64>,
    b: &DenseMatrix<f64>,
    tol: f64,
) -> Result<QzDenseResult, MacroeconomicsError> {
    let n = a.nrows();
    let mut s = DenseMatrix::zeros(n, n);
    let mut t = DenseMatrix::zeros(n, n);
    let mut q = DenseMatrix::zeros(n, n);
    let mut z = DenseMatrix::zeros(n, n);
    let mut eigenvalues = vec![
        GeneralizedEigenvalue {
            alpha_re: 0.0,
            alpha_im: 0.0,
            beta: 1.0,
        };
        n
    ];
    let ws_bytes = (16 * n * n + 32 * n + 128) * core::mem::size_of::<f64>();
    let mut ws = OwnedByteArena::with_capacity(ws_bytes);
    qz_schur(
        a.as_slice(),
        b.as_slice(),
        n,
        s.as_mut_slice(),
        t.as_mut_slice(),
        Some(q.as_mut_slice()),
        Some(z.as_mut_slice()),
        &mut eigenvalues,
        &mut ws,
    )
    .map_err(|_| MacroeconomicsError::Linalg(engine_linalg::LinalgError::NonConvergence))?;
    let n_stable = qz_reorder_stable(
        s.as_mut_slice(),
        t.as_mut_slice(),
        Some(q.as_mut_slice()),
        Some(z.as_mut_slice()),
        n,
        tol,
        &mut eigenvalues,
        &mut ws,
    )
    .map_err(|_| MacroeconomicsError::Linalg(engine_linalg::LinalgError::NonConvergence))?;
    Ok(QzDenseResult {
        s,
        t,
        q,
        z,
        eigenvalues,
        n_stable,
    })
}

fn submatrix(m: &DenseMatrix<f64>, r0: usize, c0: usize, nr: usize, nc: usize) -> DenseMatrix<f64> {
    DenseMatrix::from_fn(nr, nc, |r, c| m[(r0 + r, c0 + c)])
}

fn recover_dsge_policy_matrices(
    qz: &QzDenseResult,
    c_shock: &DenseMatrix<f64>,
    n1: usize,
    n2: usize,
) -> Result<DsgePolicyTriple, MacroeconomicsError> {
    let n = n1 + n2;
    let n_shocks = c_shock.ncols();

    let (state_transition, jump_policy, z11_inv_opt) = if n1 > 0 {
        let z11 = submatrix(&qz.z, 0, 0, n1, n1);
        let z21 = submatrix(&qz.z, n1, 0, n2, n1);
        let s11 = submatrix(&qz.s, 0, 0, n1, n1);
        let t11 = submatrix(&qz.t, 0, 0, n1, n1);
        let z11_inv = z11.try_inverse().ok_or(MacroeconomicsError::Linalg(
            engine_linalg::LinalgError::SingularMatrix,
        ))?;
        let t11_inv = t11.try_inverse().ok_or(MacroeconomicsError::Linalg(
            engine_linalg::LinalgError::SingularMatrix,
        ))?;
        let p_mat = &(&(&z11 * &t11_inv) * &s11) * &z11_inv;
        let g_y = &z21 * &z11_inv;
        (p_mat, g_y, Some(z11_inv))
    } else {
        (DenseMatrix::zeros(0, 0), DenseMatrix::zeros(n2, 0), None)
    };

    let jump_shock_impact = if n2 > 0 && n_shocks > 0 {
        let s22 = submatrix(&qz.s, n1, n1, n2, n2);
        let q2 = submatrix(&qz.q, 0, n1, n, n2);
        let z22 = submatrix(&qz.z, n1, n1, n2, n2);
        let s22_inv = s22.try_inverse().ok_or(MacroeconomicsError::Linalg(
            engine_linalg::LinalgError::SingularMatrix,
        ))?;
        let u_impact = -(&s22_inv * &(&q2.transpose() * c_shock));
        let eff_z = if let Some(ref z11_inv) = z11_inv_opt {
            let z21 = submatrix(&qz.z, n1, 0, n2, n1);
            let z12 = submatrix(&qz.z, 0, n1, n1, n2);
            &z22 - &(&(&z21 * z11_inv) * &z12)
        } else {
            z22
        };
        &eff_z * &u_impact
    } else {
        DenseMatrix::zeros(n2, n_shocks)
    };

    Ok((state_transition, jump_policy, jump_shock_impact))
}
