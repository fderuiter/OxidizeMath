// [cite:math_scalars]
//! Utility mutators and direct dense linear solvers (`try_inverse`, `solve_linear`)
//! for [`DenseMatrix`] and [`DenseVector`].

use super::{DenseMatrix, DenseVector};
use crate::linalg_error::{LinalgError, mat_idx};
use crate::traits::{ComplexField, RealField, Ring};
use alloc::vec::Vec;

impl<T: ComplexField + Copy> DenseMatrix<T> {
    /// Conjugate transpose (Hermitian adjoint) $A^H$.
    #[inline]
    #[must_use]
    pub fn adjoint(&self) -> Self {
        Self::from_fn(self.ncols(), self.nrows(), |r, c| self[(c, r)].conj())
    }

    /// Fallible matrix exponential $\exp(A)$ for a square matrix via scaling-and-squaring
    /// Taylor series ($\|A / 2^s\|_F \le 0.25$, degree 18).
    ///
    /// Returns [`LinalgError::DimensionMismatch`] if `self` is not square,
    /// [`LinalgError::InvalidInput`] if any entry is non-finite, or
    /// [`LinalgError::NonConvergence`] if squaring overflows to non-finite entries.
    pub fn try_exp(&self) -> Result<Self, LinalgError> {
        if self.nrows() != self.ncols() {
            return Err(LinalgError::DimensionMismatch);
        }
        let n = self.nrows();
        if n == 0 {
            return Ok(Self::zeros(0, 0));
        }
        if self.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::InvalidInput);
        }
        let mut scaled = self.clone();
        let half_real = T::Real::HALF;
        let half = T::from_real(half_real);
        let threshold = <T::Real as ComplexField>::from_f64(0.25);
        let mut s: u32 = 0;
        let mut scaled_norm = scaled.norm();
        while !scaled_norm.is_finite() || scaled_norm > threshold {
            scaled = &scaled * half;
            s += 1;
            let next_norm = if scaled_norm.is_finite() {
                scaled_norm * half_real
            } else {
                scaled.norm()
            };
            if next_norm == T::Real::ZERO || (scaled_norm.is_finite() && next_norm >= scaled_norm) {
                break;
            }
            scaled_norm = next_norm;
        }
        let mut sum = Self::identity(n, n);
        let mut term = Self::identity(n, n);
        for k in 1..=18_u32 {
            let inv_k = T::from_f64(1.0 / f64::from(k));
            term = (&term * &scaled) * inv_k;
            sum = &sum + &term;
        }
        if sum.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonConvergence);
        }
        for _ in 0..s {
            sum = &sum * &sum;
            if sum.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(LinalgError::NonConvergence);
            }
        }
        Ok(sum)
    }

    /// Matrix exponential $\exp(A)$ for a square matrix via scaling-and-squaring
    /// Taylor series ($\|A / 2^s\|_F \le 0.25$, degree 18).
    ///
    /// # Panics
    /// Panics if `self` is not square.
    #[must_use]
    pub fn exp(&self) -> Self {
        self.try_exp()
            .expect("DenseMatrix::exp requires a square matrix")
    }
}

impl<T: Clone> DenseMatrix<T> {
    /// Fallibly extracts column `c` as a [`DenseVector`], returning
    /// [`LinalgError::DimensionMismatch`] when `c >= self.ncols()`.
    #[inline]
    pub fn try_column_vec(&self, c: usize) -> Result<DenseVector<T>, LinalgError> {
        if c >= self.ncols() {
            return Err(LinalgError::DimensionMismatch);
        }
        let slice = self.as_slice();
        let mut out = Vec::with_capacity(self.nrows());
        for r in 0..self.nrows() {
            out.push(slice[mat_idx(r, c, self.ncols())].clone());
        }
        Ok(DenseVector::from_vec(out))
    }

    /// Fallibly extracts row `r` as a [`DenseVector`], returning
    /// [`LinalgError::DimensionMismatch`] when `r >= self.nrows()`.
    #[inline]
    pub fn try_row_vec(&self, r: usize) -> Result<DenseVector<T>, LinalgError> {
        if r >= self.nrows() {
            return Err(LinalgError::DimensionMismatch);
        }
        let start = mat_idx(r, 0, self.ncols());
        Ok(DenseVector::from_slice(
            &self.as_slice()[start..start + self.ncols()],
        ))
    }
}

impl<T: Copy> DenseMatrix<T> {
    /// Overwrites every entry of the matrix with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.as_mut_slice().fill(val);
    }

    /// Fallibly copies all elements from `other` into `self`, returning
    /// [`LinalgError::DimensionMismatch`] when shapes differ.
    #[inline]
    pub fn try_copy_from(&mut self, other: &Self) -> Result<(), LinalgError> {
        if self.nrows() != other.nrows() || self.ncols() != other.ncols() {
            return Err(LinalgError::DimensionMismatch);
        }
        self.as_mut_slice().copy_from_slice(other.as_slice());
        Ok(())
    }

    /// Copies all elements from `other` into `self` (must have identical shape).
    #[inline]
    pub fn copy_from(&mut self, other: &Self) {
        assert_eq!(
            self.nrows(),
            other.nrows(),
            "DenseMatrix::copy_from nrows mismatch"
        );
        assert_eq!(
            self.ncols(),
            other.ncols(),
            "DenseMatrix::copy_from ncols mismatch"
        );
        self.as_mut_slice().copy_from_slice(other.as_slice());
    }
}

impl<T: Copy> DenseVector<T> {
    /// Overwrites every entry of the vector with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.as_mut_slice().fill(val);
    }

    /// Fallibly copies all elements from `other` into `self`, returning
    /// [`LinalgError::DimensionMismatch`] when lengths differ.
    #[inline]
    pub fn try_copy_from(&mut self, other: &Self) -> Result<(), LinalgError> {
        if self.len() != other.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        self.as_mut_slice().copy_from_slice(other.as_slice());
        Ok(())
    }

    /// Copies all elements from `other` into `self` (must have identical length).
    #[inline]
    pub fn copy_from(&mut self, other: &Self) {
        assert_eq!(
            self.len(),
            other.len(),
            "DenseVector::copy_from length mismatch"
        );
        self.as_mut_slice().copy_from_slice(other.as_slice());
    }

    /// Returns a contiguous sub-vector slice `self[start..start + len]` as an owned [`DenseVector`].
    #[inline]
    #[must_use]
    pub fn rows(&self, start: usize, len: usize) -> Self {
        Self::from_slice(&self.as_slice()[start..start + len])
    }
}

impl<T: Ring + Copy> DenseMatrix<T> {
    /// Fallibly computes the component-wise (Hadamard) product, returning
    /// [`LinalgError::DimensionMismatch`] when shapes differ.
    #[inline]
    pub fn try_component_mul(&self, rhs: &Self) -> Result<Self, LinalgError> {
        if self.shape() != rhs.shape() {
            return Err(LinalgError::DimensionMismatch);
        }
        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice())
            .map(|(&a, &b)| a * b)
            .collect();
        Self::try_from_row_vec(self.nrows(), self.ncols(), data)
    }

    /// Fallibly writes $y = A x$ into `out` in-place, returning
    /// [`LinalgError::DimensionMismatch`] when operand dimensions do not match.
    #[inline]
    pub fn try_mul_to(
        &self,
        x: &DenseVector<T>,
        out: &mut DenseVector<T>,
    ) -> Result<(), LinalgError> {
        if self.ncols() != x.len() || self.nrows() != out.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        let a = self.as_slice();
        let xs = x.as_slice();
        let ys = out.as_mut_slice();
        for (i, slot) in ys.iter_mut().enumerate() {
            let mut sum = T::zero();
            for (j, &xj) in xs.iter().enumerate() {
                sum += a[mat_idx(i, j, self.ncols())] * xj;
            }
            *slot = sum;
        }
        Ok(())
    }

    /// Fallibly computes the dot product of row `row` with `rhs`.
    #[inline]
    pub fn try_row_dot(&self, row: usize, rhs: &DenseVector<T>) -> Result<T, LinalgError> {
        if row >= self.nrows() || self.ncols() != rhs.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        let mut acc = T::zero();
        for c in 0..self.ncols() {
            acc += self[(row, c)] * rhs[c];
        }
        Ok(acc)
    }

    /// Computes the dot product of row `row` with `rhs`.
    #[inline]
    #[must_use]
    pub fn row_dot(&self, row: usize, rhs: &DenseVector<T>) -> T {
        assert_eq!(
            self.ncols(),
            rhs.len(),
            "DenseMatrix::row_dot dimension mismatch"
        );
        let mut acc = T::zero();
        for c in 0..self.ncols() {
            acc += self[(row, c)] * rhs[c];
        }
        acc
    }

    /// Fallibly computes $A^T v$ without allocating a transposed matrix.
    pub fn try_tr_mul(&self, rhs: &DenseVector<T>) -> Result<DenseVector<T>, LinalgError> {
        if self.nrows() != rhs.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        let mut out = DenseVector::zeros(self.ncols());
        for r in 0..self.nrows() {
            let rv = rhs[r];
            for c in 0..self.ncols() {
                out[c] += self[(r, c)] * rv;
            }
        }
        Ok(out)
    }

    /// Computes $A^T v$ without allocating a transposed matrix.
    #[must_use]
    pub fn tr_mul(&self, rhs: &DenseVector<T>) -> DenseVector<T> {
        assert_eq!(
            self.nrows(),
            rhs.len(),
            "DenseMatrix::tr_mul dimension mismatch"
        );
        let mut out = DenseVector::zeros(self.ncols());
        for r in 0..self.nrows() {
            let rv = rhs[r];
            for c in 0..self.ncols() {
                out[c] += self[(r, c)] * rv;
            }
        }
        out
    }
}

fn find_pivot_row<T: RealField + Copy>(a: &DenseMatrix<T>, col: usize) -> (usize, T) {
    let n = a.nrows();
    let mut pivot_row = col;
    let mut max_val = a[(col, col)].abs();
    for r in (col + 1)..n {
        let v = a[(r, col)].abs();
        if v > max_val {
            max_val = v;
            pivot_row = r;
        }
    }
    (pivot_row, max_val)
}

fn swap_matrix_rows<T: Copy>(m: &mut DenseMatrix<T>, r1: usize, r2: usize) {
    if r1 == r2 {
        return;
    }
    let ncols = m.ncols();
    for c in 0..ncols {
        let tmp = m[(r1, c)];
        m[(r1, c)] = m[(r2, c)];
        m[(r2, c)] = tmp;
    }
}

fn max_finite_abs<T: RealField + Copy>(slice: &[T]) -> Option<T> {
    let mut scale = T::ZERO;
    for &v in slice {
        if !v.is_finite() {
            return None;
        }
        scale = scale.max(v.abs());
    }
    Some(scale)
}

fn scaled_matrix<T: RealField + Copy>(m: &DenseMatrix<T>) -> Option<(T, DenseMatrix<T>)> {
    let scale = max_finite_abs(m.as_slice())?;
    if scale == T::ZERO {
        return None;
    }
    let mut a = m.clone();
    for v in a.as_mut_slice() {
        *v /= scale;
    }
    Some((scale, a))
}

impl<T: RealField + Copy> DenseMatrix<T> {
    /// Solves the square linear system $A x = b$ via Gaussian elimination with partial pivoting.
    ///
    /// Returns `None` if $A$ is non-square, empty, dimension-mismatched, non-finite,
    /// numerically singular, or overflows during rescaling.
    #[must_use]
    pub fn solve_linear(&self, rhs: &DenseVector<T>) -> Option<DenseVector<T>> {
        let n = self.nrows();
        if n == 0 || n != self.ncols() || rhs.len() != n {
            return None;
        }
        let (scale, mut a) = scaled_matrix(self)?;
        let raw_b_scale = max_finite_abs(rhs.as_slice())?;
        let b_scale = if raw_b_scale == T::ZERO {
            T::ONE
        } else {
            raw_b_scale
        };
        let mut b = rhs.clone();
        for v in b.as_mut_slice() {
            *v /= b_scale;
        }
        let tol = T::from_usize(n).rel_tol();

        for col in 0..n {
            let (pivot_row, max_val) = find_pivot_row(&a, col);
            if !max_val.is_finite() || max_val <= tol {
                return None;
            }
            if pivot_row != col {
                swap_matrix_rows(&mut a, col, pivot_row);
                let tmp = b[col];
                b[col] = b[pivot_row];
                b[pivot_row] = tmp;
            }
            let pivot = a[(col, col)];
            for r in (col + 1)..n {
                let factor = a[(r, col)] / pivot;
                a[(r, col)] = T::ZERO;
                for c in (col + 1)..n {
                    let av = a[(col, c)];
                    a[(r, c)] -= factor * av;
                }
                let bv = b[col];
                b[r] -= factor * bv;
            }
        }

        let mut x = DenseVector::zeros(n);
        let ratio = b_scale / scale;
        for i in (0..n).rev() {
            let mut sum = b[i];
            for j in (i + 1)..n {
                sum -= a[(i, j)] * x[j];
            }
            x[i] = sum / a[(i, i)];
        }
        for slot in x.as_mut_slice() {
            *slot = if ratio.is_finite() && ratio != T::ZERO {
                *slot * ratio
            } else {
                (*slot / scale) * b_scale
            };
            if !slot.is_finite() {
                return None;
            }
        }
        Some(x)
    }

    /// Computes the inverse of a square matrix via Gauss-Jordan elimination with partial pivoting.
    ///
    /// Returns `None` if `self` is non-square, empty, non-finite, numerically singular,
    /// or overflows during rescaling.
    #[must_use]
    pub fn try_inverse(&self) -> Option<Self> {
        let n = self.nrows();
        if n == 0 || n != self.ncols() {
            return None;
        }
        let (scale, mut a) = scaled_matrix(self)?;
        let mut inv = Self::identity(n, n);
        let tol = T::from_usize(n).rel_tol();

        for col in 0..n {
            let (pivot_row, max_val) = find_pivot_row(&a, col);
            if !max_val.is_finite() || max_val <= tol {
                return None;
            }
            swap_matrix_rows(&mut a, col, pivot_row);
            swap_matrix_rows(&mut inv, col, pivot_row);
            let pivot = a[(col, col)];
            for c in 0..n {
                a[(col, c)] /= pivot;
                inv[(col, c)] /= pivot;
            }
            for r in 0..n {
                if r == col {
                    continue;
                }
                let factor = a[(r, col)];
                for c in 0..n {
                    let av = a[(col, c)];
                    let iv = inv[(col, c)];
                    a[(r, c)] -= factor * av;
                    inv[(r, c)] -= factor * iv;
                }
            }
        }
        for v in inv.as_mut_slice() {
            *v /= scale;
            if !v.is_finite() {
                return None;
            }
        }
        Some(inv)
    }
}
