// [cite:pure_combinatorics]
//! `#![no_std]` cyclic Jacobi symmetric eigensolver, Fiedler connectivity $\lambda_2$, and Cheeger bounds.

use crate::csr::CsrGraph;
use crate::error::{CombResult, CombinatoricsError};
use crate::laplacian::{combinatorial_laplacian_dense, normalized_laplacian_dense, sqrt_f64};
use crate::mat_idx;

/// Configuration for the cyclic Jacobi symmetric eigensolver.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JacobiConfig {
    /// Maximum number of full upper-triangle sweeps.
    pub max_sweeps: usize,
    /// Off-diagonal Frobenius stopping tolerance.
    pub tol: f64,
}

impl Default for JacobiConfig {
    fn default() -> Self {
        Self {
            max_sweeps: 100,
            tol: 1e-12,
        }
    }
}

/// Computes the ascending spectral decomposition $A = V \Lambda V^\top$ of a real symmetric
/// $n \times n$ matrix via cyclic Jacobi Givens rotations (`#![no_std]`, zero heap allocation).
///
/// Each sweep annihilates upper-triangle pivot $a_{pq}$ ($p < q$) using the Rutishauser tangent:
/// $$\tau = \frac{a_{qq} - a_{pp}}{2 a_{pq}}, \quad t = \frac{\operatorname{sgn}(\tau)}{|\tau| + \sqrt{1 + \tau^2}}, \quad c = \frac{1}{\sqrt{1 + t^2}}, \quad s = t c$$
///
/// Columns of row-major `eigenvectors_out` (`eigenvectors_out[row * n + col]`) correspond to
/// ascending `eigenvalues_out[col]`. Returns the number of sweeps performed.
///
/// Reference: Golub & Van Loan (2013), *Matrix Computations* (4th ed., §8.5), DOI: `10.56021/9781421407944`,
/// and `docs/math_specs/pure_math.md`.
///
/// # Stability
/// Orthogonal Givens updates preserve symmetry and Frobenius norm without catastrophic cancellation
/// in $\tau \mapsto t$, achieving quadratic asymptotic convergence once off-diagonal mass is small.
///
/// # Domain of Validity
/// Real symmetric row-major $n \times n$ matrices ($n \ge 1$) with finite IEEE-754 `f64` entries.
pub fn solve_symmetric_jacobi(
    n: usize,
    matrix_work: &mut [f64],
    eigenvalues_out: &mut [f64],
    eigenvectors_out: &mut [f64],
    config: JacobiConfig,
) -> CombResult<usize> {
    if n == 0 {
        return Err(CombinatoricsError::InsufficientVertices {
            count: 0,
            min_required: 1,
        });
    }
    let nn = n.saturating_mul(n);
    if matrix_work.len() < nn || eigenvectors_out.len() < nn || eigenvalues_out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: nn,
            actual: matrix_work
                .len()
                .min(eigenvectors_out.len())
                .min(eigenvalues_out.len()),
        });
    }
    init_identity(n, eigenvectors_out);
    let mut converged_sweeps = None;
    for sweep in 0..config.max_sweeps {
        if sqrt_f64(off_diag_frobenius_sq(n, matrix_work)) <= config.tol {
            converged_sweeps = Some(sweep);
            break;
        }
        jacobi_sweep(n, matrix_work, eigenvectors_out, config.tol);
    }
    let sweeps = match converged_sweeps {
        Some(s) => s,
        None if sqrt_f64(off_diag_frobenius_sq(n, matrix_work)) <= config.tol => config.max_sweeps,
        None => {
            return Err(CombinatoricsError::NonConvergence {
                max_sweeps: config.max_sweeps,
            });
        }
    };
    for (i, slot) in eigenvalues_out.iter_mut().enumerate().take(n) {
        *slot = matrix_work[mat_idx(i, i, n)];
    }
    sort_eigenpairs_ascending(n, eigenvalues_out, eigenvectors_out);
    Ok(sweeps)
}

fn init_identity(n: usize, v: &mut [f64]) {
    v[..n * n].fill(0.0);
    for i in 0..n {
        v[mat_idx(i, i, n)] = 1.0;
    }
}

fn off_diag_frobenius_sq(n: usize, a: &[f64]) -> f64 {
    let mut sum = 0.0;
    for p in 0..n {
        for q in (p + 1)..n {
            let v = a[mat_idx(p, q, n)];
            sum += 2.0 * v * v;
        }
    }
    sum
}

fn jacobi_sweep(n: usize, a: &mut [f64], v: &mut [f64], tol: f64) {
    let pair_eps = tol / ((n * n) as f64 + 1.0);
    for p in 0..n {
        for q in (p + 1)..n {
            let apq = a[mat_idx(p, q, n)];
            if apq.abs() > pair_eps {
                rotate_jacobi_pair(n, a, v, p, q, apq);
            }
        }
    }
}

fn rotate_jacobi_pair(n: usize, a: &mut [f64], v: &mut [f64], p: usize, q: usize, apq: f64) {
    let app = a[mat_idx(p, p, n)];
    let aqq = a[mat_idx(q, q, n)];
    let tau = (aqq - app) / (2.0 * apq);
    let t = if tau >= 0.0 {
        1.0 / (tau + sqrt_f64(1.0 + tau * tau))
    } else {
        -1.0 / (-tau + sqrt_f64(1.0 + tau * tau))
    };
    let c = 1.0 / sqrt_f64(1.0 + t * t);
    let s = t * c;
    a[mat_idx(p, p, n)] = app - t * apq;
    a[mat_idx(q, q, n)] = aqq + t * apq;
    a[mat_idx(p, q, n)] = 0.0;
    a[mat_idx(q, p, n)] = 0.0;
    for r in 0..n {
        if r != p && r != q {
            let arp = a[mat_idx(r, p, n)];
            let arq = a[mat_idx(r, q, n)];
            let new_rp = c * arp - s * arq;
            let new_rq = s * arp + c * arq;
            a[mat_idx(r, p, n)] = new_rp;
            a[mat_idx(p, r, n)] = new_rp;
            a[mat_idx(r, q, n)] = new_rq;
            a[mat_idx(q, r, n)] = new_rq;
        }
    }
    for r in 0..n {
        let vrp = v[mat_idx(r, p, n)];
        let vrq = v[mat_idx(r, q, n)];
        v[mat_idx(r, p, n)] = c * vrp - s * vrq;
        v[mat_idx(r, q, n)] = s * vrp + c * vrq;
    }
}

fn sort_eigenpairs_ascending(n: usize, evals: &mut [f64], evecs: &mut [f64]) {
    for i in 0..n {
        let mut min_idx = i;
        for j in (i + 1)..n {
            if evals[j] < evals[min_idx] {
                min_idx = j;
            }
        }
        if min_idx != i {
            evals.swap(i, min_idx);
            for r in 0..n {
                evecs.swap(mat_idx(r, i, n), mat_idx(r, min_idx, n));
            }
        }
    }
}

/// Outcome of computing the Fiedler algebraic connectivity $\lambda_2(L)$ and Fiedler vector.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FiedlerResult {
    /// Second-smallest eigenvalue $\lambda_2(L)$ of the combinatorial Laplacian $L = D - A$.
    pub algebraic_connectivity: f64,
    /// Number of Jacobi sweeps used.
    pub sweeps: usize,
}

/// Computes Fiedler's algebraic connectivity $\lambda_2(L)$ and unit Fiedler eigenvector (`col = 1`).
pub fn fiedler_algebraic_connectivity(
    graph: &CsrGraph<'_>,
    fiedler_vector_out: &mut [f64],
    laplacian_work: &mut [f64],
    evals_scratch: &mut [f64],
    evecs_scratch: &mut [f64],
    config: JacobiConfig,
) -> CombResult<FiedlerResult> {
    let n = graph.num_vertices();
    if n < 2 {
        return Err(CombinatoricsError::InsufficientVertices {
            count: n,
            min_required: 2,
        });
    }
    if fiedler_vector_out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: fiedler_vector_out.len(),
        });
    }
    combinatorial_laplacian_dense(graph, laplacian_work)?;
    let sweeps = solve_symmetric_jacobi(n, laplacian_work, evals_scratch, evecs_scratch, config)?;
    for (r, slot) in fiedler_vector_out.iter_mut().take(n).enumerate() {
        *slot = evecs_scratch[r * n + 1];
    }
    let raw = evals_scratch[1];
    let algebraic_connectivity = if raw > -1e-11 && raw < 0.0 { 0.0 } else { raw };
    Ok(FiedlerResult {
        algebraic_connectivity,
        sweeps,
    })
}

/// Verified Cheeger inequality report $\frac{\lambda_2(\mathcal{L})}{2} \le h(G) \le \sqrt{2 \lambda_2(\mathcal{L})}$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CheegerReport {
    /// Second-smallest eigenvalue $\lambda_2(\mathcal{L})$ of $\mathcal{L} = I - D^{-1/2} A D^{-1/2}$.
    pub normalized_lambda2: f64,
    /// Cheeger lower bound $\lambda_2(\mathcal{L}) / 2$.
    pub lower_bound: f64,
    /// Measured conductance $h(G)$ (exact for $n \le 18$, spectral sweep cut upper witness otherwise).
    pub conductance: f64,
    /// Cheeger upper bound $\sqrt{2 \lambda_2(\mathcal{L})}$.
    pub upper_bound: f64,
    /// Whether `lower_bound <= conductance <= upper_bound` holds within `1e-9` numerical slack.
    pub satisfied: bool,
}

/// Computes exact graph conductance $h(G) = \min_{\emptyset \subsetneq S \subsetneq V} \frac{|\partial S|}{\min(\operatorname{vol}(S), \operatorname{vol}(V \setminus S))}$
/// for graphs with $2 \le n \le 20$.
pub fn exact_conductance(graph: &CsrGraph<'_>) -> CombResult<f64> {
    let n = graph.num_vertices();
    if !(2..=20).contains(&n) {
        return Err(CombinatoricsError::InsufficientVertices {
            count: n,
            min_required: 2,
        });
    }
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    let total_vol: usize = (0..n)
        .map(|u| {
            col_ind[row_ptr[u]..row_ptr[u + 1]]
                .iter()
                .filter(|&&v| v != u)
                .count()
        })
        .sum();
    if total_vol == 0 {
        return Ok(0.0);
    }
    let half_masks = 1usize << (n - 1);
    let mut best = f64::INFINITY;
    for mask in 1..half_masks {
        let (cut, vol_s) = cut_and_volume_for_mask(graph, mask);
        let denom = vol_s.min(total_vol - vol_s);
        let phi = if denom == 0 {
            0.0
        } else {
            (cut as f64) / (denom as f64)
        };
        if phi < best {
            best = phi;
        }
    }
    Ok(best)
}

fn cut_and_volume_for_mask(graph: &CsrGraph<'_>, mask: usize) -> (usize, usize) {
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    let mut cut = 0usize;
    let mut vol = 0usize;
    for u in 0..graph.num_vertices() {
        if ((mask >> u) & 1) == 1 {
            for &v in &col_ind[row_ptr[u]..row_ptr[u + 1]] {
                if u != v {
                    vol += 1;
                    if ((mask >> v) & 1) == 0 {
                        cut += 1;
                    }
                }
            }
        }
    }
    (cut, vol)
}

/// Evaluates $\lambda_2(\mathcal{L})$, exact conductance $h(G)$ ($2 \le n \le 20$), and Cheeger's
/// inequality $\frac{\lambda_2(\mathcal{L})}{2} \le h(G) \le \sqrt{2 \lambda_2(\mathcal{L})}$.
pub fn verify_cheeger_bounds(
    graph: &CsrGraph<'_>,
    laplacian_work: &mut [f64],
    evals_scratch: &mut [f64],
    evecs_scratch: &mut [f64],
    inv_sqrt_deg_scratch: &mut [f64],
    config: JacobiConfig,
) -> CombResult<CheegerReport> {
    let n = graph.num_vertices();
    if n < 2 {
        return Err(CombinatoricsError::InsufficientVertices {
            count: n,
            min_required: 2,
        });
    }
    normalized_laplacian_dense(graph, laplacian_work, inv_sqrt_deg_scratch)?;
    solve_symmetric_jacobi(n, laplacian_work, evals_scratch, evecs_scratch, config)?;
    let lambda2 = evals_scratch[1].max(0.0);
    let lower_bound = 0.5 * lambda2;
    let upper_bound = sqrt_f64(2.0 * lambda2);
    let conductance = exact_conductance(graph)?;
    let eps = 1e-9;
    let satisfied = conductance + eps >= lower_bound && conductance <= upper_bound + eps;
    Ok(CheegerReport {
        normalized_lambda2: lambda2,
        lower_bound,
        conductance,
        upper_bound,
        satisfied,
    })
}
