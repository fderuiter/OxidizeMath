// [cite:engine_symbolic]
//! Adjoint reverse-mode pullbacks for linear-algebra, activation, and `LayerNorm` block operations.

use super::wengert::{
    OP_ADD_ROW_BIAS_COL, OP_ADD_SLICES, OP_LEAKY_RELU_SLICE, OP_LINEAR_COL, OP_LINEAR_ROW,
    OP_MATMUL_COL, OP_MATMUL_ROW, OP_RELU_SLICE, ReverseTape,
};
use math_scalars::RealField;

impl<'a, T: RealField> ReverseTape<'a, T> {
    pub(crate) fn pullback_linalg_op(
        &mut self,
        code: u8,
        out: usize,
        in0: usize,
        in1: usize,
        aux: usize,
    ) {
        match code {
            OP_ADD_SLICES => {
                for i in 0..aux {
                    let g = self.adjoints[out + i];
                    self.adjoints[in0 + i] += g;
                    self.adjoints[in1 + i] += g;
                }
            }
            OP_RELU_SLICE => {
                for i in 0..in1 {
                    if self.values[in0 + i] > T::ZERO {
                        self.adjoints[in0 + i] += self.adjoints[out + i];
                    }
                }
            }
            OP_LEAKY_RELU_SLICE => {
                let alpha = self.meta_t[aux];
                for i in 0..in1 {
                    let g = self.adjoints[out + i];
                    let slope = if self.values[in0 + i] >= T::ZERO {
                        T::ONE
                    } else {
                        alpha
                    };
                    self.adjoints[in0 + i] += g * slope;
                }
            }
            OP_LINEAR_COL => self.pullback_linear_col(out, in0, in1, aux),
            OP_LINEAR_ROW => self.pullback_linear_row(out, in0, in1, aux),
            OP_MATMUL_COL => self.pullback_matmul_col(out, in0, in1, aux),
            OP_MATMUL_ROW => self.pullback_matmul_row(out, in0, in1, aux),
            OP_ADD_ROW_BIAS_COL => {
                let rows = self.meta_u32[aux] as usize;
                let cols = self.meta_u32[aux + 1] as usize;
                for c in 0..cols {
                    let off = c * rows;
                    let mut col_sum = T::ZERO;
                    for r in 0..rows {
                        let g = self.adjoints[out + off + r];
                        self.adjoints[in0 + off + r] += g;
                        col_sum += g;
                    }
                    self.adjoints[in1 + c] += col_sum;
                }
            }
            _ => self.pullback_layer_norm(out, in0, aux),
        }
    }

    fn pullback_linear_col(&mut self, out: usize, sw: usize, sx: usize, aux: usize) {
        let rows = self.meta_u32[aux] as usize;
        let cols = self.meta_u32[aux + 1] as usize;
        let b_start = self.meta_u32[aux + 2];
        if b_start != u32::MAX {
            let sb = b_start as usize;
            for r in 0..rows {
                self.adjoints[sb + r] += self.adjoints[out + r];
            }
        }
        for c in 0..cols {
            let xc = self.values[sx + c];
            let col_off = sw + c * rows;
            let mut gx = T::ZERO;
            for r in 0..rows {
                let gy = self.adjoints[out + r];
                self.adjoints[col_off + r] += gy * xc;
                gx += self.values[col_off + r] * gy;
            }
            self.adjoints[sx + c] += gx;
        }
    }

    fn pullback_linear_row(&mut self, out: usize, sw: usize, sx: usize, aux: usize) {
        let rows = self.meta_u32[aux] as usize;
        let cols = self.meta_u32[aux + 1] as usize;
        let b_start = self.meta_u32[aux + 2];
        for r in 0..rows {
            let gy = self.adjoints[out + r];
            if b_start != u32::MAX {
                self.adjoints[b_start as usize + r] += gy;
            }
            let row_off = sw + r * cols;
            for c in 0..cols {
                self.adjoints[row_off + c] += gy * self.values[sx + c];
                self.adjoints[sx + c] += self.values[row_off + c] * gy;
            }
        }
    }

    fn pullback_matmul_col(&mut self, out: usize, sa: usize, sb: usize, aux: usize) {
        let m = self.meta_u32[aux] as usize;
        let k = self.meta_u32[aux + 1] as usize;
        let n = self.meta_u32[aux + 2] as usize;
        for col in 0..n {
            for p in 0..k {
                let b_pn = self.values[sb + col * k + p];
                let mut gb = T::ZERO;
                for row in 0..m {
                    let gc = self.adjoints[out + col * m + row];
                    self.adjoints[sa + p * m + row] += gc * b_pn;
                    gb += self.values[sa + p * m + row] * gc;
                }
                self.adjoints[sb + col * k + p] += gb;
            }
        }
    }

    fn pullback_matmul_row(&mut self, out: usize, sa: usize, sb: usize, aux: usize) {
        let m = self.meta_u32[aux] as usize;
        let k = self.meta_u32[aux + 1] as usize;
        let n = self.meta_u32[aux + 2] as usize;
        for row in 0..m {
            for p in 0..k {
                let a_rp = self.values[sa + row * k + p];
                let mut ga = T::ZERO;
                for col in 0..n {
                    let gc = self.adjoints[out + row * n + col];
                    ga += gc * self.values[sb + p * n + col];
                    self.adjoints[sb + p * n + col] += a_rp * gc;
                }
                self.adjoints[sa + row * k + p] += ga;
            }
        }
    }

    fn pullback_layer_norm(&mut self, out: usize, sx: usize, aux: usize) {
        let d = self.meta_u32[aux] as usize;
        let sg = self.meta_u32[aux + 1] as usize;
        let sb = self.meta_u32[aux + 2] as usize;
        let var_denom = self.meta_u32[aux + 3] as usize;
        let t_off = self.meta_u32[aux + 4] as usize;
        let inv_std = self.meta_t[t_off];

        let mut sum_dxhat = T::ZERO;
        let mut sum_dxhat_xhat = T::ZERO;
        for i in 0..d {
            let gy = self.adjoints[out + i];
            let x_hat = self.meta_t[t_off + 1 + i];
            self.adjoints[sb + i] += gy;
            self.adjoints[sg + i] += gy * x_hat;
            let dx_hat = gy * self.values[sg + i];
            sum_dxhat += dx_hat;
            sum_dxhat_xhat += dx_hat * x_hat;
        }
        let inv_d = T::ONE / T::from_usize(d);
        let inv_var_n = if var_denom == 0 {
            T::ZERO
        } else {
            T::ONE / T::from_usize(var_denom)
        };
        for i in 0..d {
            let gy = self.adjoints[out + i];
            let dx_hat = gy * self.values[sg + i];
            let x_hat = self.meta_t[t_off + 1 + i];
            let term = dx_hat - sum_dxhat * inv_d - x_hat * sum_dxhat_xhat * inv_var_n;
            self.adjoints[sx + i] += inv_std * term;
        }
    }
}
