// [cite:engine_symbolic]
//! Elementary scalar operations and loss reductions on [`ReverseTape`].

use super::wengert::{OP_SCALAR_BINARY, OP_SCALAR_UNARY, ReverseTape, TapeSlice, TapeVar};
use crate::error::SymbolicError;
use math_scalars::RealField;

impl<'a, T: RealField> ReverseTape<'a, T> {
    #[inline]
    fn check_var(&self, v: TapeVar) -> Result<T, SymbolicError> {
        if v.index() >= self.num_vars {
            Err(SymbolicError::InvalidIndex {
                index: v.index(),
                len: self.num_vars,
            })
        } else {
            Ok(self.values[v.index()])
        }
    }

    fn record_unary(&mut self, x: TapeVar, val: T, dx: T) -> Result<TapeVar, SymbolicError> {
        let aux = self.alloc_meta_t(&[dx])?;
        let out = self.alloc_vars(1)?;
        self.values[out.start as usize] = val;
        self.push_op(OP_SCALAR_UNARY, out.start, x.0, 0, aux)?;
        Ok(TapeVar(out.start))
    }

    fn record_binary(
        &mut self,
        a: TapeVar,
        b: TapeVar,
        val: T,
        da: T,
        db: T,
    ) -> Result<TapeVar, SymbolicError> {
        let aux = self.alloc_meta_t(&[da, db])?;
        let out = self.alloc_vars(1)?;
        self.values[out.start as usize] = val;
        self.push_op(OP_SCALAR_BINARY, out.start, a.0, b.0, aux)?;
        Ok(TapeVar(out.start))
    }

    /// Records scalar addition $a + b$.
    pub fn add(&mut self, a: TapeVar, b: TapeVar) -> Result<TapeVar, SymbolicError> {
        let va = self.check_var(a)?;
        let vb = self.check_var(b)?;
        self.record_binary(a, b, va + vb, T::ONE, T::ONE)
    }

    /// Records scalar subtraction $a - b$.
    pub fn sub(&mut self, a: TapeVar, b: TapeVar) -> Result<TapeVar, SymbolicError> {
        let va = self.check_var(a)?;
        let vb = self.check_var(b)?;
        self.record_binary(a, b, va - vb, T::ONE, -T::ONE)
    }

    /// Records scalar multiplication $a \cdot b$.
    pub fn mul(&mut self, a: TapeVar, b: TapeVar) -> Result<TapeVar, SymbolicError> {
        let va = self.check_var(a)?;
        let vb = self.check_var(b)?;
        self.record_binary(a, b, va * vb, vb, va)
    }

    /// Records scalar division $a / b$.
    pub fn div(&mut self, a: TapeVar, b: TapeVar) -> Result<TapeVar, SymbolicError> {
        let va = self.check_var(a)?;
        let vb = self.check_var(b)?;
        let inv_b = T::ONE / vb;
        let val = va * inv_b;
        self.record_binary(a, b, val, inv_b, -val * inv_b)
    }

    /// Records unary negation $-x$.
    pub fn neg(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        self.record_unary(x, -vx, -T::ONE)
    }

    /// Records multiplication by a constant scalar $c \cdot x$.
    pub fn scale(&mut self, x: TapeVar, factor: T) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        self.record_unary(x, vx * factor, factor)
    }

    /// Records addition of a constant scalar $x + c$.
    pub fn add_const(&mut self, x: TapeVar, offset: T) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        self.record_unary(x, vx + offset, T::ONE)
    }

    /// Records natural exponential $e^x$.
    pub fn exp(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let ev = vx.exp();
        self.record_unary(x, ev, ev)
    }

    /// Records natural logarithm $\ln(x)$.
    pub fn ln(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        self.record_unary(x, vx.ln(), T::ONE / vx)
    }

    /// Records sine $\sin(x)$.
    pub fn sin(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let (s, c) = vx.sin_cos();
        self.record_unary(x, s, c)
    }

    /// Records cosine $\cos(x)$.
    pub fn cos(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let (s, c) = vx.sin_cos();
        self.record_unary(x, c, -s)
    }

    /// Records hyperbolic tangent $\tanh(x)$.
    pub fn tanh(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let tv = vx.tanh();
        self.record_unary(x, tv, T::ONE - tv * tv)
    }

    /// Records logistic sigmoid $\sigma(x) = 1 / (1 + e^{-x})$.
    pub fn sigmoid(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let s = if vx >= T::ZERO {
            T::ONE / (T::ONE + (-vx).exp())
        } else {
            let ev = vx.exp();
            ev / (T::ONE + ev)
        };
        self.record_unary(x, s, s * (T::ONE - s))
    }

    /// Records softplus $\ln(1 + e^x)$ stabilized against positive overflow and negative underflow.
    pub fn softplus(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let val = vx.max(T::ZERO) + (-vx.abs()).exp().ln_1p();
        let sig = if vx >= T::ZERO {
            T::ONE / (T::ONE + (-vx).exp())
        } else {
            let ev = vx.exp();
            ev / (T::ONE + ev)
        };
        self.record_unary(x, val, sig)
    }

    /// Records square root $\sqrt{x}$.
    pub fn sqrt(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let sv = vx.sqrt();
        self.record_unary(x, sv, T::HALF / sv)
    }

    /// Records real power $x^p$ for constant exponent $p$.
    pub fn powf(&mut self, x: TapeVar, exp: T) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let (val, dx) = if exp == T::ZERO {
            (T::ONE, T::ZERO)
        } else {
            (vx.powf(exp), exp * vx.powf(exp - T::ONE))
        };
        self.record_unary(x, val, dx)
    }

    /// Records ReLU $\max(0, x)$.
    pub fn relu(&mut self, x: TapeVar) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let (val, dx) = if vx > T::ZERO {
            (vx, T::ONE)
        } else {
            (T::ZERO, T::ZERO)
        };
        self.record_unary(x, val, dx)
    }

    /// Records Leaky-ReLU $x$ if $x \ge 0$ else $\alpha x$.
    pub fn leaky_relu(&mut self, x: TapeVar, alpha: T) -> Result<TapeVar, SymbolicError> {
        let vx = self.check_var(x)?;
        let (val, dx) = if vx >= T::ZERO {
            (vx, T::ONE)
        } else {
            (alpha * vx, alpha)
        };
        self.record_unary(x, val, dx)
    }

    /// Records Mean Squared Error $\frac{1}{N} \sum_{i=0}^{N-1} (\hat{y}_i - y_i)^2$ over `pred` and `target`.
    pub fn mse_loss(&mut self, pred: TapeSlice, target: &[T]) -> Result<TapeVar, SymbolicError> {
        if pred.len() != target.len() || pred.is_empty() {
            return Err(SymbolicError::DimensionMismatch {
                expected: pred.len(),
                actual: target.len(),
            });
        }
        let inv_n = T::ONE / T::from_usize(target.len());
        let mut sum_var: Option<TapeVar> = None;
        for (i, &tgt) in target.iter().enumerate() {
            let p_var = pred.var(i);
            let diff = self.add_const(p_var, -tgt)?;
            let sq = self.mul(diff, diff)?;
            sum_var = Some(match sum_var {
                None => sq,
                Some(acc) => self.add(acc, sq)?,
            });
        }
        self.scale(sum_var.unwrap_or(TapeVar(0)), inv_n)
    }
}
