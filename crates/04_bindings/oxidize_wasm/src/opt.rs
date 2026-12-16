//! `#[wasm_bindgen]` optimization workspace wrapping promoted `engine_opt` kernels.
// [cite:engine_opt]

use crate::error::WasmSdkError;
use engine_opt::{
    L1RegularizedLeastSquares, LinearProgram, LpConstraintSense, ProximalConfig, QpConfig,
    QuadraticProgram, SimplexSolver, project_box_in_place,
};
use math_scalars::{DenseMatrix, DenseVector};
use wasm_bindgen::prelude::*;

/// Maximum decision-variable dimension supported by [`WasmOptWorkspace`].
pub const MAX_OPT_DIM: usize = 512;

/// Reusable WebAssembly optimization workspace for LP, active-set QP, FISTA LASSO, and box projection.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct WasmOptWorkspace {
    max_vars: usize,
}

#[wasm_bindgen]
impl WasmOptWorkspace {
    /// Creates a new optimization workspace supporting up to `max_vars` decision variables.
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(max_vars: usize) -> Result<Self, WasmSdkError> {
        if max_vars == 0 || max_vars > MAX_OPT_DIM {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_MAX_VARS",
                format!("max_vars={max_vars} must be within 1..={MAX_OPT_DIM}"),
                MAX_OPT_DIM,
                max_vars,
            ));
        }
        Ok(Self { max_vars })
    }

    /// Maximum supported number of decision variables.
    #[wasm_bindgen(getter, js_name = maxVars)]
    #[must_use]
    pub fn max_vars(&self) -> usize {
        self.max_vars
    }

    /// Projects `x` in-place onto the box `[lower, upper]`.
    #[wasm_bindgen(js_name = projectBox)]
    pub fn project_box(
        &self,
        x: &mut [f64],
        lower: &[f64],
        upper: &[f64],
    ) -> Result<(), WasmSdkError> {
        if x.len() > self.max_vars {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_DIM_EXCEEDED",
                format!("x length {} exceeds max_vars={}", x.len(), self.max_vars),
                self.max_vars,
                x.len(),
            ));
        }
        project_box_in_place(x, lower, upper)?;
        Ok(())
    }

    /// Solves the linear program `min c^T x` subject to `A_ub x <= b_ub, x >= 0`.
    ///
    /// Writes the optimal primal vector into `out_x` and returns the optimal objective value.
    #[wasm_bindgen(js_name = solveLpSimplex)]
    pub fn solve_lp_simplex(
        &self,
        c: &[f64],
        a_ub: &[f64],
        b_ub: &[f64],
        n_constraints: usize,
        out_x: &mut [f64],
    ) -> Result<f64, WasmSdkError> {
        let n = c.len();
        self.check_dim(n, out_x.len())?;
        let a = build_dense_matrix(n_constraints, n, a_ub, "a_ub")?;
        if b_ub.len() != n_constraints {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_DIM_MISMATCH",
                format!(
                    "b_ub length {} != n_constraints {n_constraints}",
                    b_ub.len()
                ),
                n_constraints,
                b_ub.len(),
            ));
        }
        let lp = LinearProgram::new(
            DenseVector::from_vec(c.to_vec()),
            a,
            DenseVector::from_vec(b_ub.to_vec()),
            vec![LpConstraintSense::LessEqual; n_constraints],
        )?;
        let sol = SimplexSolver::default().solve(&lp)?;
        out_x.copy_from_slice(sol.x.as_slice());
        Ok(sol.objective)
    }

    /// Solves the convex quadratic program `min 0.5 x^T H x + g^T x` subject to `A_ub x <= b_ub`.
    ///
    /// Writes the optimal primal vector into `out_x` and returns the optimal objective value.
    #[wasm_bindgen(js_name = solveQpActiveSet)]
    pub fn solve_qp_active_set(
        &self,
        h: &[f64],
        g: &[f64],
        a_ub: &[f64],
        b_ub: &[f64],
        n_constraints: usize,
        out_x: &mut [f64],
    ) -> Result<f64, WasmSdkError> {
        let n = g.len();
        self.check_dim(n, out_x.len())?;
        let q_mat = build_dense_matrix(n, n, h, "h")?;
        let a_mat = build_dense_matrix(n_constraints, n, a_ub, "a_ub")?;
        if b_ub.len() != n_constraints {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_DIM_MISMATCH",
                format!(
                    "b_ub length {} != n_constraints {n_constraints}",
                    b_ub.len()
                ),
                n_constraints,
                b_ub.len(),
            ));
        }
        let qp = QuadraticProgram::inequality_constrained(
            q_mat,
            DenseVector::from_vec(g.to_vec()),
            a_mat,
            DenseVector::from_vec(b_ub.to_vec()),
        )?;
        let sol = qp.solve(&QpConfig::default())?;
        out_x.copy_from_slice(sol.x.as_slice());
        Ok(sol.objective)
    }

    /// Solves L1-regularized least squares `min 0.5 ||A x - b||_2^2 + lambda ||x||_1` via FISTA.
    ///
    /// Writes the solution into `out_x` and returns the optimal objective value.
    #[wasm_bindgen(js_name = solveLassoFista)]
    pub fn solve_lasso_fista(
        &self,
        a: &[f64],
        b: &[f64],
        lambda: f64,
        max_iters: usize,
        tol: f64,
        out_x: &mut [f64],
    ) -> Result<f64, WasmSdkError> {
        let n = out_x.len();
        self.check_dim(n, n)?;
        let a_mat = build_dense_matrix(b.len(), n, a, "a")?;
        let b_vec = DenseVector::from_vec(b.to_vec());
        let x0 = DenseVector::zeros(n);
        let cfg = ProximalConfig {
            max_iterations: max_iters,
            tolerance: tol,
            ..ProximalConfig::default()
        };
        let sol = L1RegularizedLeastSquares::new(lambda).solve_fista(&a_mat, &b_vec, &x0, &cfg)?;
        out_x.copy_from_slice(sol.x.as_slice());
        Ok(sol.objective)
    }

    fn check_dim(&self, n: usize, out_len: usize) -> Result<(), WasmSdkError> {
        if n == 0 || n > self.max_vars {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_DIM_EXCEEDED",
                format!("variable count {n} must be in 1..={}", self.max_vars),
                self.max_vars,
                n,
            ));
        }
        if out_len != n {
            return Err(WasmSdkError::invalid_argument(
                "E_OPT_OUT_LEN",
                format!("out_x length {out_len} != variable count {n}"),
                n,
                out_len,
            ));
        }
        Ok(())
    }
}

fn build_dense_matrix(
    rows: usize,
    cols: usize,
    data: &[f64],
    name: &str,
) -> Result<DenseMatrix<f64>, WasmSdkError> {
    let expected = rows.saturating_mul(cols);
    if data.len() != expected {
        return Err(WasmSdkError::invalid_argument(
            "E_OPT_MATRIX_LEN",
            format!("{name} length {} != {rows}x{cols} ({expected})", data.len()),
            expected,
            data.len(),
        ));
    }
    DenseMatrix::try_from_row_vec(rows, cols, data.to_vec()).map_err(|err| {
        WasmSdkError::invalid_argument("E_OPT_MATRIX", err.to_string(), expected, data.len())
    })
}

#[cfg(test)]
mod tests {
    use super::WasmOptWorkspace;

    #[test]
    fn wasm_opt_lp_qp_fista_and_box_projection() {
        let ws = WasmOptWorkspace::try_new(8).expect("workspace");

        let mut v = [-2.0, 0.5, 4.0];
        ws.project_box(&mut v, &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0])
            .expect("box");
        assert_eq!(v, [0.0, 0.5, 1.0]);

        // min -3x - 2y s.t. x + y <= 4, x <= 2, y <= 3, x,y >= 0 => (2, 2), obj = -10
        let mut lp_x = [0.0; 2];
        let lp_obj = ws
            .solve_lp_simplex(
                &[-3.0, -2.0],
                &[1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
                &[4.0, 2.0, 3.0],
                3,
                &mut lp_x,
            )
            .expect("LP");
        assert!((lp_obj + 10.0).abs() < 1e-8);
        assert!((lp_x[0] - 2.0).abs() < 1e-8 && (lp_x[1] - 2.0).abs() < 1e-8);

        // min 0.5 (x^2 + y^2) - 2x - 2y s.t. x + y <= 1 => (0.5, 0.5), obj = -1.75
        let mut qp_x = [0.0; 2];
        let qp_obj = ws
            .solve_qp_active_set(
                &[1.0, 0.0, 0.0, 1.0],
                &[-2.0, -2.0],
                &[1.0, 1.0],
                &[1.0],
                1,
                &mut qp_x,
            )
            .expect("QP");
        assert!((qp_obj + 1.75).abs() < 1e-8);
        assert!((qp_x[0] - 0.5).abs() < 1e-8 && (qp_x[1] - 0.5).abs() < 1e-8);

        // min 0.5 ||I x - [2, 0.1]||^2 + 0.5 ||x||_1 => x = [1.5, 0.0]
        let mut lasso_x = [0.0; 2];
        let _ = ws
            .solve_lasso_fista(
                &[1.0, 0.0, 0.0, 1.0],
                &[2.0, 0.1],
                0.5,
                500,
                1e-10,
                &mut lasso_x,
            )
            .expect("FISTA");
        assert!((lasso_x[0] - 1.5).abs() < 1e-6 && lasso_x[1].abs() < 1e-6);
    }
}
