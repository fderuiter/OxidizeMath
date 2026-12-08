// [cite:engine_symbolic]
//! Stabilized `Softmax` and scaled dot-product attention operations on [`ReverseTape`].

use super::wengert::{OP_SOFTMAX, ReverseTape, TapeSlice};
use crate::error::SymbolicError;
use math_scalars::RealField;

impl<'a, T: RealField> ReverseTape<'a, T> {
    /// Applies max-shifted `Softmax` $p_i = \frac{\exp(z_i - m)}{\sum_j \exp(z_j - m)}$ to `logits`.
    pub fn softmax_slice(&mut self, logits: TapeSlice) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(logits)?;
        let n = logits.len();
        if n == 0 {
            return Err(SymbolicError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let sz = logits.start as usize;
        let mut max_val = self.values[sz];
        for i in 1..n {
            max_val = max_val.max(self.values[sz + i]);
        }
        let out = self.alloc_vars(n)?;
        let so = out.start as usize;
        if max_val == T::NEG_INFINITY {
            self.values[so..so + n].fill(T::ZERO);
        } else {
            let mut sum = T::ZERO;
            for i in 0..n {
                let ev = (self.values[sz + i] - max_val).exp();
                self.values[so + i] = ev;
                sum += ev;
            }
            let inv_sum = T::ONE / sum;
            for i in 0..n {
                self.values[so + i] *= inv_sum;
            }
        }
        self.push_op(OP_SOFTMAX, out.start, logits.start, n as u32, 0)?;
        Ok(out)
    }

    pub(crate) fn pullback_softmax(&mut self, out: usize, sz: usize, n: usize) {
        let mut dot = T::ZERO;
        for i in 0..n {
            dot += self.adjoints[out + i] * self.values[out + i];
        }
        for i in 0..n {
            let p = self.values[out + i];
            self.adjoints[sz + i] += p * (self.adjoints[out + i] - dot);
        }
    }

    /// Transposes an $m \times n$ **column-major** matrix slice into an $n \times m$ column-major slice on the tape.
    pub fn transpose_col_major(
        &mut self,
        mat: TapeSlice,
        rows: usize,
        cols: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(mat)?;
        if mat.len() != rows * cols {
            return Err(SymbolicError::DimensionMismatch {
                expected: rows * cols,
                actual: mat.len(),
            });
        }
        let out = self.alloc_vars(rows * cols)?;
        let aux = self.alloc_meta_t(&[T::ONE])?;
        for r in 0..rows {
            for c in 0..cols {
                let src = mat.var(c * rows + r);
                let dst = out.var(r * cols + c);
                self.values[dst.index()] = self.values[src.index()];
                self.push_op(super::wengert::OP_SCALAR_UNARY, dst.0, src.0, 0, aux)?;
            }
        }
        Ok(out)
    }

    /// Scaled Dot-Product Attention $\operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$
    /// for **row-major** matrices $Q \in \mathbb{R}^{L_q \times d_k}$, $K \in \mathbb{R}^{L_k \times d_k}$,
    /// $V \in \mathbb{R}^{L_k \times d_v}$.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_product_attention_row_major(
        &mut self,
        q: TapeSlice,
        k: TapeSlice,
        v: TapeSlice,
        mask: Option<&[T]>,
        seq_q: usize,
        seq_k: usize,
        d_k: usize,
        d_v: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(q)?;
        self.check_slice(k)?;
        self.check_slice(v)?;
        if q.len() != seq_q * d_k || k.len() != seq_k * d_k || v.len() != seq_k * d_v {
            return Err(SymbolicError::DimensionMismatch {
                expected: seq_q * d_k + seq_k * d_k + seq_k * d_v,
                actual: q.len() + k.len() + v.len(),
            });
        }
        if let Some(m_slice) = mask
            && m_slice.len() != seq_q * seq_k
        {
            return Err(SymbolicError::DimensionMismatch {
                expected: seq_q * seq_k,
                actual: m_slice.len(),
            });
        }
        let k_t = self.transpose_row_major(k, seq_k, d_k)?;
        let raw_scores = self.matmul_row_major(q, k_t, seq_q, d_k, seq_k)?;
        let scale = if d_k > 0 {
            T::ONE / T::from_usize(d_k).sqrt()
        } else {
            T::ONE
        };

        let probs = self.alloc_vars(0)?;
        let _ = probs;
        // Compute row-wise scaled (+ masked) softmax into a contiguous [seq_q * seq_k] TapeSlice:
        let scaled_logits = self.scale_and_mask_slice(raw_scores, scale, mask)?;
        let first_row = self.softmax_slice(TapeSlice {
            start: scaled_logits.start,
            len: seq_k as u32,
        })?;
        for r in 1..seq_q {
            let row_logits = TapeSlice {
                start: scaled_logits.start + (r * seq_k) as u32,
                len: seq_k as u32,
            };
            let _ = self.softmax_slice(row_logits)?;
        }
        let attn_weights = TapeSlice {
            start: first_row.start,
            len: (seq_q * seq_k) as u32,
        };
        self.matmul_row_major(attn_weights, v, seq_q, seq_k, d_v)
    }

    fn transpose_row_major(
        &mut self,
        mat: TapeSlice,
        rows: usize,
        cols: usize,
    ) -> Result<TapeSlice, SymbolicError> {
        let out = self.alloc_vars(rows * cols)?;
        let aux = self.alloc_meta_t(&[T::ONE])?;
        for r in 0..rows {
            for c in 0..cols {
                let src = mat.var(r * cols + c);
                let dst = out.var(c * rows + r);
                self.values[dst.index()] = self.values[src.index()];
                self.push_op(super::wengert::OP_SCALAR_UNARY, dst.0, src.0, 0, aux)?;
            }
        }
        Ok(out)
    }

    fn scale_and_mask_slice(
        &mut self,
        src: TapeSlice,
        scale: T,
        mask: Option<&[T]>,
    ) -> Result<TapeSlice, SymbolicError> {
        let n = src.len();
        let out = self.alloc_vars(n)?;
        let aux = self.alloc_meta_t(&[scale])?;
        for i in 0..n {
            let s_var = src.var(i);
            let d_var = out.var(i);
            let m_val = mask.map_or(T::ZERO, |m| m[i]);
            self.values[d_var.index()] = self.values[s_var.index()] * scale + m_val;
            self.push_op(super::wengert::OP_SCALAR_UNARY, d_var.0, s_var.0, 0, aux)?;
        }
        Ok(out)
    }
}
