// [cite:engine_graph]
//! Zero-allocation power-iteration PageRank with exact dangling-node mass redistribution over
//! [`CsrStructureView`].

use crate::csr::{validate_output_len, validate_square_structure};
use crate::error::GraphError;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;

/// Convergence summary returned by [`pagerank_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PageRankReport {
    /// Number of power iterations executed.
    pub iterations: usize,
    /// Final $L_1$ residual $\|r^{(k)} - r^{(k-1)}\|_1$.
    pub l1_residual: f64,
    /// `true` iff `l1_residual <= tol` within `max_iters`.
    pub converged: bool,
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`pagerank_into`] on
/// `num_nodes` vertices.
#[inline]
#[must_use]
pub fn pagerank_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    if layout.reserve::<f64>(num_nodes).is_ok() {
        layout.total_bytes()
    } else {
        usize::MAX
    }
}

/// Computes PageRank stationary distribution via power iteration with dangling-node redistribution:
/// $$r^{(k+1)}_v = \frac{1 - d}{|V|} + d \left(\frac{1}{|V|}\sum_{u \in \mathcal{D}} r^{(k)}_u + \sum_{u \to v} \frac{r^{(k)}_u}{\deg^+(u)}\right)$$
/// with zero heap allocations.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Preserves probability mass $\sum_v r_v = 1$ at every iteration; converges geometrically at rate
/// $O(d^k)$ for $d \in (0, 1)$.
///
/// # Domain of Validity
/// `graph` must be square, `out.len() >= nrows`, `damping` finite in `(0.0, 1.0)`, `tol >= 0.0`
/// finite, and `max_iters >= 1`.
#[verified_engine::verified]
pub fn pagerank_into(
    graph: CsrStructureView<'_>,
    damping: f64,
    tol: f64,
    max_iters: usize,
    out: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<PageRankReport, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(out.len(), n)?;
    if !damping.is_finite() || damping <= 0.0 || damping >= 1.0 {
        return Err(GraphError::InvalidParameter {
            name: "damping",
            value: damping,
        });
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(GraphError::InvalidParameter {
            name: "tol",
            value: tol,
        });
    }
    if max_iters == 0 {
        return Err(GraphError::InvalidParameter {
            name: "max_iters",
            value: 0.0,
        });
    }
    if n == 0 {
        return Ok(PageRankReport {
            iterations: 0,
            l1_residual: 0.0,
            converged: true,
        });
    }

    let inv_n = 1.0 / (n as f64);
    out[..n].fill(inv_n);
    let mut sub = ws.reborrow();
    let next = sub.alloc_slice::<f64>(n)?;
    let base_teleport = (1.0 - damping) * inv_n;

    let mut iterations = 0usize;
    let mut l1_residual = f64::INFINITY;
    for iter in 1..=max_iters {
        iterations = iter;
        next.fill(0.0);
        let mut dangling_sum = 0.0_f64;
        for (u, &ru) in out[..n].iter().enumerate() {
            let cols = graph.row_cols(u);
            if cols.is_empty() {
                dangling_sum += ru;
            } else {
                let share = damping * ru / (cols.len() as f64);
                for &v in cols {
                    next[v] += share;
                }
            }
        }
        let uniform_add = base_teleport + damping * dangling_sum * inv_n;
        l1_residual = 0.0;
        for i in 0..n {
            let val = next[i] + uniform_add;
            l1_residual += (val - out[i]).abs();
            out[i] = val;
        }
        if l1_residual <= tol {
            return Ok(PageRankReport {
                iterations,
                l1_residual,
                converged: true,
            });
        }
    }
    Ok(PageRankReport {
        iterations,
        l1_residual,
        converged: false,
    })
}
