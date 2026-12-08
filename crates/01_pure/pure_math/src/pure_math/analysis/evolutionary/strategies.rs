// [cite:pure_math]
use super::traits::{FitnessStrategy, GameTheoryError};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Maximum square matrix dimension using the direct row-major slice kernel before falling back to
/// `DenseMatrix::mul_to`.
const SMALL_MATRIX_THRESHOLD: usize = 64;

/// Linear bimatrix/symmetric game fitness landscape $\mathbf{f}(\mathbf{x}) = \mathbf{A}\mathbf{x}$.
///
/// Evaluates expected strategy payoffs against population frequencies $\mathbf{x} \in \Delta^{n-1}$:
///
/// $$f_i(\mathbf{x}) = (\mathbf{A}\mathbf{x})_i = \sum_{j=1}^{n} A_{ij} x_j$$
///
/// Reference: Taylor & Jonker (1978), *Math. Biosci.* 40(1–2), 145–156, DOI: 10.1016/0025-5564(78)90077-9; see
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Uses a direct contiguous row-major slice dot-product kernel for $n \le 64$ and falls back to
/// `DenseMatrix::mul_to` for larger matrices, with zero dynamic heap allocation on every evaluation.
///
/// # Domain of Validity
/// Square payoff matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ with conformable state/output vectors of length $n$.
#[derive(Debug, Clone)]
pub struct MatrixPayoff {
    payoff_matrix: DMatrix<f64>,
}

impl MatrixPayoff {
    /// Creates a validated square [`MatrixPayoff`] landscape.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::NonSquarePayoffMatrix`] if `payoff_matrix` is not square.
    #[verified_engine::verified]
    pub fn new(payoff_matrix: DMatrix<f64>) -> Result<Self, GameTheoryError> {
        if payoff_matrix.nrows() != payoff_matrix.ncols() {
            return Err(GameTheoryError::NonSquarePayoffMatrix {
                rows: payoff_matrix.nrows(),
                cols: payoff_matrix.ncols(),
            });
        }
        Ok(Self { payoff_matrix })
    }

    /// Returns a reference to the underlying $(n \times n)$ payoff matrix $\mathbf{A}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn payoff_matrix(&self) -> &DMatrix<f64> {
        &self.payoff_matrix
    }

    /// Fallibly computes the fitness vector $\mathbf{f}(\mathbf{x}) = \mathbf{A}\mathbf{x}$ into `out`.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::InvalidParameter`] if `x.len()` or `out.len()` does not match
    /// the payoff matrix dimension $n$.
    #[verified_engine::verified]
    pub fn try_fitness(
        &self,
        x: &DVector<f64>,
        out: &mut DVector<f64>,
    ) -> Result<(), GameTheoryError> {
        let n = self.payoff_matrix.nrows();
        if x.len() != n {
            return Err(GameTheoryError::InvalidParameter {
                name: "x_len".to_string(),
                value: x.len() as f64,
            });
        }
        if out.len() != n {
            return Err(GameTheoryError::InvalidParameter {
                name: "out_len".to_string(),
                value: out.len() as f64,
            });
        }
        self.eval_fitness_checked(n, x, out);
        Ok(())
    }

    #[verified_engine::verified]
    fn eval_fitness_checked(&self, n: usize, x: &DVector<f64>, out: &mut DVector<f64>) {
        if n == 0 {
            return;
        }
        if n <= SMALL_MATRIX_THRESHOLD {
            let x_slice = x.as_slice();
            let out_slice = out.as_mut_slice();
            let rows = self.payoff_matrix.as_slice();
            for (out_i, row) in out_slice.iter_mut().zip(rows.chunks_exact(n)) {
                let mut acc = 0.0;
                for (&a_ij, &x_j) in row.iter().zip(x_slice.iter()) {
                    acc += a_ij * x_j;
                }
                *out_i = acc;
            }
        } else {
            self.payoff_matrix.mul_to(x, out);
        }
    }
}

impl FitnessStrategy for MatrixPayoff {
    #[verified_engine::verified]
    fn fitness(&self, x: &DVector<f64>, out: &mut DVector<f64>) {
        let n = self.payoff_matrix.nrows();
        assert_eq!(
            x.len(),
            n,
            "MatrixPayoff::fitness expected state length {n}, got {}",
            x.len()
        );
        assert_eq!(
            out.len(),
            n,
            "MatrixPayoff::fitness expected output length {n}, got {}",
            out.len()
        );
        self.eval_fitness_checked(n, x, out);
    }
}
