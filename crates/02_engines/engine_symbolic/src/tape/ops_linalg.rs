// [cite:engine_symbolic]
//! Vector, dense affine/matrix multiplication, elementwise activation, and `LayerNorm` pullbacks on [`ReverseTape`].

use super::wengert::{
    OP_ADD_ROW_BIAS_COL, OP_ADD_SLICES, OP_LAYER_NORM, OP_LEAKY_RELU_SLICE, OP_LINEAR_COL,
    OP_LINEAR_ROW, OP_MATMUL_COL, OP_MATMUL_ROW, OP_RELU_SLICE, ReverseTape, TapeSlice,
};
use crate::error::SymbolicError;
use math_scalars::RealField;

impl<'a, T: RealField> ReverseTape<'a, T> {
    pub(crate) fn check_slice(&self, s: TapeSlice) -> Result<(), SymbolicError> {
        let end = (s.start as usize).saturating_add(s.len());
        if end > self.num_vars {
            Err(SymbolicError::InvalidIndex {
                index: end,
                len: self.num_vars,
            })
        } else {
            Ok(())
        }
    }

    /// Elementwise slice addition $z_i = a_i + b_i$ (e.g. Transformer residual connections).
    pub fn add_slices(&mut self, a: TapeSlice, b: TapeSlice) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(a)?;
        self.check_slice(b)?;
        if a.len() != b.len() {
            return Err(SymbolicError::DimensionMismatch {
                expected: a.len(),
                actual: b.len(),
            });
        }
        let n = a.len();
        let out = self.alloc_vars(n)?;
        let (sa, sb, so) = (a.start as usize, b.start as usize, out.start as usize);
        for i in 0..n {
            self.values[so + i] = self.values[sa + i] + self.values[sb + i];
        }
        self.push_op(OP_ADD_SLICES, out.start, a.start, b.start, n as u32)?;
        Ok(out)
    }

    /// Elementwise ReLU $y_i = \max(0, x_i)$ over a contiguous [`TapeSlice`].
    pub fn relu_slice(&mut self, x: TapeSlice) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(x)?;
        let n = x.len();
        let out = self.alloc_vars(n)?;
        let (sx, so) = (x.start as usize, out.start as usize);
        for i in 0..n {
            let v = self.values[sx + i];
            self.values[so + i] = if v > T::ZERO { v } else { T::ZERO };
        }
        self.push_op(OP_RELU_SLICE, out.start, x.start, n as u32, 0)?;
        Ok(out)
    }

    /// Elementwise Leaky-ReLU ($y_i = x_i$ if $x_i \ge 0$ else $\alpha x_i$) over `x`.
    pub fn leaky_relu_slice(&mut self, x: TapeSlice, alpha: T) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(x)?;
        let n = x.len();
        let aux = self.alloc_meta_t(&[alpha])?;
        let out = self.alloc_vars(n)?;
        let (sx, so) = (x.start as usize, out.start as usize);
        for i in 0..n {
            let v = self.values[sx + i];
            self.values[so + i] = if v >= T::ZERO { v } else { alpha * v };
        }
        self.push_op(OP_LEAKY_RELU_SLICE, out.start, x.start, n as u32, aux)?;
        Ok(out)
    }

    /// Affine transformation $y = W x + b$ where $W \in \mathbb{R}^{m \times n}$ is stored in
    /// **column-major** order (matching `nalgebra::DMatrix::as_slice()`).
    pub fn linear_col_major(
        &mut self,
        w: TapeSlice,
        x: TapeSlice,
        b: Option<TapeSlice>,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(w)?;
        self.check_slice(x)?;
        if w.len() != out_rows * in_cols || x.len() != in_cols {
            return Err(SymbolicError::DimensionMismatch {
                expected: out_rows * in_cols,
                actual: w.len(),
            });
        }
        let b_start = if let Some(bs) = b {
            self.check_slice(bs)?;
            if bs.len() != out_rows {
                return Err(SymbolicError::DimensionMismatch {
                    expected: out_rows,
                    actual: bs.len(),
                });
            }
            bs.start
        } else {
            u32::MAX
        };

        let out = self.alloc_vars(out_rows)?;
        let (sw, sx, so) = (w.start as usize, x.start as usize, out.start as usize);
        for r in 0..out_rows {
            self.values[so + r] = if b_start != u32::MAX {
                self.values[b_start as usize + r]
            } else {
                T::ZERO
            };
        }
        for c in 0..in_cols {
            let xc = self.values[sx + c];
            let col_off = sw + c * out_rows;
            for r in 0..out_rows {
                self.values[so + r] += self.values[col_off + r] * xc;
            }
        }
        let aux = self.alloc_meta_u32(&[out_rows as u32, in_cols as u32, b_start])?;
        self.push_op(OP_LINEAR_COL, out.start, w.start, x.start, aux)?;
        Ok(out)
    }

    /// Affine transformation $y = W x + b$ where $W \in \mathbb{R}^{m \times n}$ is **row-major**.
    pub fn linear_row_major(
        &mut self,
        w: TapeSlice,
        x: TapeSlice,
        b: Option<TapeSlice>,
        out_rows: usize,
        in_cols: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(w)?;
        self.check_slice(x)?;
        if w.len() != out_rows * in_cols || x.len() != in_cols {
            return Err(SymbolicError::DimensionMismatch {
                expected: out_rows * in_cols,
                actual: w.len(),
            });
        }
        let b_start = if let Some(bs) = b {
            self.check_slice(bs)?;
            if bs.len() != out_rows {
                return Err(SymbolicError::DimensionMismatch {
                    expected: out_rows,
                    actual: bs.len(),
                });
            }
            bs.start
        } else {
            u32::MAX
        };

        let out = self.alloc_vars(out_rows)?;
        let (sw, sx, so) = (w.start as usize, x.start as usize, out.start as usize);
        for r in 0..out_rows {
            let mut sum = if b_start != u32::MAX {
                self.values[b_start as usize + r]
            } else {
                T::ZERO
            };
            let row_off = sw + r * in_cols;
            for c in 0..in_cols {
                sum += self.values[row_off + c] * self.values[sx + c];
            }
            self.values[so + r] = sum;
        }
        let aux = self.alloc_meta_u32(&[out_rows as u32, in_cols as u32, b_start])?;
        self.push_op(OP_LINEAR_ROW, out.start, w.start, x.start, aux)?;
        Ok(out)
    }

    /// Matrix multiplication $C = A B$ ($A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times n}$)
    /// in **column-major** storage (`nalgebra::DMatrix` layout).
    pub fn matmul_col_major(
        &mut self,
        a: TapeSlice,
        b: TapeSlice,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(a)?;
        self.check_slice(b)?;
        if a.len() != m * k || b.len() != k * n {
            return Err(SymbolicError::DimensionMismatch {
                expected: m * k + k * n,
                actual: a.len() + b.len(),
            });
        }
        let out = self.alloc_vars(m * n)?;
        let (sa, sb, so) = (a.start as usize, b.start as usize, out.start as usize);
        self.values[so..so + m * n].fill(T::ZERO);
        for col in 0..n {
            for p in 0..k {
                let b_pn = self.values[sb + col * k + p];
                let a_col = sa + p * m;
                let c_col = so + col * m;
                for row in 0..m {
                    self.values[c_col + row] += self.values[a_col + row] * b_pn;
                }
            }
        }
        let aux = self.alloc_meta_u32(&[m as u32, k as u32, n as u32])?;
        self.push_op(OP_MATMUL_COL, out.start, a.start, b.start, aux)?;
        Ok(out)
    }

    /// Matrix multiplication $C = A B$ ($A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times n}$)
    /// in **row-major** storage.
    pub fn matmul_row_major(
        &mut self,
        a: TapeSlice,
        b: TapeSlice,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(a)?;
        self.check_slice(b)?;
        if a.len() != m * k || b.len() != k * n {
            return Err(SymbolicError::DimensionMismatch {
                expected: m * k + k * n,
                actual: a.len() + b.len(),
            });
        }
        let out = self.alloc_vars(m * n)?;
        let (sa, sb, so) = (a.start as usize, b.start as usize, out.start as usize);
        self.values[so..so + m * n].fill(T::ZERO);
        for row in 0..m {
            for p in 0..k {
                let a_rp = self.values[sa + row * k + p];
                for col in 0..n {
                    self.values[so + row * n + col] += a_rp * self.values[sb + p * n + col];
                }
            }
        }
        let aux = self.alloc_meta_u32(&[m as u32, k as u32, n as u32])?;
        self.push_op(OP_MATMUL_ROW, out.start, a.start, b.start, aux)?;
        Ok(out)
    }

    /// Broadcasts row bias $b \in \mathbb{R}^n$ across all $m$ rows of a column-major $m \times n$ matrix $X$.
    pub fn add_row_bias_col_major(
        &mut self,
        x: TapeSlice,
        b: TapeSlice,
        rows: usize,
        cols: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(x)?;
        self.check_slice(b)?;
        if x.len() != rows * cols || b.len() != cols {
            return Err(SymbolicError::DimensionMismatch {
                expected: rows * cols,
                actual: x.len(),
            });
        }
        let out = self.alloc_vars(rows * cols)?;
        let (sx, sb, so) = (x.start as usize, b.start as usize, out.start as usize);
        for c in 0..cols {
            let bc = self.values[sb + c];
            let off = c * rows;
            for r in 0..rows {
                self.values[so + off + r] = self.values[sx + off + r] + bc;
            }
        }
        let aux = self.alloc_meta_u32(&[rows as u32, cols as u32])?;
        self.push_op(OP_ADD_ROW_BIAS_COL, out.start, x.start, b.start, aux)?;
        Ok(out)
    }

    /// Applies Layer Normalization $y_j = \gamma_j \frac{x_j - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta_j$
    /// to a contiguous feature vector `x`. Set `bessel_correction = true` for `1/(d-1)` variance
    /// (`nalgebra::RowDVector::variance()` compatibility) or `false` for standard `1/d` population variance.
    pub fn layer_norm(
        &mut self,
        x: TapeSlice,
        gamma: TapeSlice,
        beta: TapeSlice,
        eps: T,
        bessel_correction: bool,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(x)?;
        self.check_slice(gamma)?;
        self.check_slice(beta)?;
        let d = x.len();
        if d == 0 || gamma.len() != d || beta.len() != d {
            return Err(SymbolicError::DimensionMismatch {
                expected: d.max(1),
                actual: gamma.len().min(beta.len()),
            });
        }
        let sx = x.start as usize;
        let sg = gamma.start as usize;
        let sb = beta.start as usize;
        let mut sum = T::ZERO;
        for i in 0..d {
            sum += self.values[sx + i];
        }
        let mean = sum / T::from_usize(d);
        let var_denom = if bessel_correction && d > 1 { d - 1 } else { d };
        let inv_std =
            self.compute_layer_norm_inv_std(sx, d, mean, eps, var_denom, bessel_correction);

        let t_off = self.reserve_meta_t(1 + d)?;
        self.meta_t[t_off] = inv_std;
        let out = self.alloc_vars(d)?;
        let so = out.start as usize;
        for i in 0..d {
            let x_hat = (self.values[sx + i] - mean) * inv_std;
            self.meta_t[t_off + 1 + i] = x_hat;
            self.values[so + i] = x_hat * self.values[sg + i] + self.values[sb + i];
        }
        let aux = self.alloc_meta_u32(&[
            d as u32,
            gamma.start,
            beta.start,
            var_denom as u32,
            t_off as u32,
        ])?;
        self.push_op(OP_LAYER_NORM, out.start, x.start, 0, aux)?;
        Ok(out)
    }

    fn compute_layer_norm_inv_std(
        &self,
        sx: usize,
        d: usize,
        mean: T,
        eps: T,
        var_denom: usize,
        bessel_correction: bool,
    ) -> T {
        if bessel_correction && d == 1 {
            return T::ONE / eps.sqrt();
        }
        let mut max_abs = T::ZERO;
        for i in 0..d {
            max_abs = max_abs.max((self.values[sx + i] - mean).abs());
        }
        let eps_root = eps.sqrt();
        let scale = max_abs.max(eps_root);
        if scale == T::ZERO {
            return T::ONE / eps_root;
        }
        let mut scaled_sq_sum = T::ZERO;
        for i in 0..d {
            let scaled = (self.values[sx + i] - mean) / scale;
            scaled_sq_sum += scaled * scaled;
        }
        let scaled_var = scaled_sq_sum / T::from_usize(var_denom);
        let eps_ratio = eps_root / scale;
        let std_scaled = (scaled_var + eps_ratio * eps_ratio).sqrt();
        (T::ONE / scale) / std_scaled
    }
}
