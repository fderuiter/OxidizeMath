// [cite:math_scalars]
//! Arithmetic operators and fallible multiplication helpers for [`DenseMatrix`] and [`DenseVector`].

use crate::dense::matrix::DenseMatrix;
use crate::dense::vector::DenseVector;
use crate::linalg_error::{LinalgError, mat_idx};
use crate::traits::Ring;
use alloc::vec;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

impl<T: Ring + Copy> DenseMatrix<T> {
    /// Fallible matrix-matrix multiplication $C = A B$.
    #[inline]
    pub fn try_mul(&self, rhs: &Self) -> Result<Self, LinalgError> {
        if self.ncols() != rhs.nrows() {
            return Err(LinalgError::DimensionMismatch);
        }
        let m = self.nrows();
        let k = self.ncols();
        let n = rhs.ncols();
        let mut out = vec![T::zero(); m.saturating_mul(n)];
        let a = self.as_slice();
        let b = rhs.as_slice();
        for i in 0..m {
            for p in 0..k {
                let a_ip = a[mat_idx(i, p, k)];
                for j in 0..n {
                    out[mat_idx(i, j, n)] += a_ip * b[mat_idx(p, j, n)];
                }
            }
        }
        Self::try_from_row_vec(m, n, out)
    }

    /// Fallible matrix-vector multiplication $y = A x$.
    #[inline]
    pub fn try_mat_vec(&self, x: &DenseVector<T>) -> Result<DenseVector<T>, LinalgError> {
        if self.ncols() != x.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        let m = self.nrows();
        let n = self.ncols();
        let a = self.as_slice();
        let xs = x.as_slice();
        let mut out = vec![T::zero(); m];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut sum = T::zero();
            for (j, &xj) in xs.iter().enumerate() {
                sum += a[mat_idx(i, j, n)] * xj;
            }
            *slot = sum;
        }
        Ok(DenseVector::from_vec(out))
    }

    /// Writes $y = A x$ into `out` in-place (panics if dimensions mismatch).
    #[inline]
    pub fn mul_to(&self, x: &DenseVector<T>, out: &mut DenseVector<T>) {
        assert_eq!(self.ncols(), x.len(), "DenseMatrix::mul_to column mismatch");
        assert_eq!(self.nrows(), out.len(), "DenseMatrix::mul_to row mismatch");
        let m = self.nrows().min(out.len());
        let n = self.ncols().min(x.len());
        let a = self.as_slice();
        let xs = x.as_slice();
        let ys = out.as_mut_slice();
        for (i, slot) in ys.iter_mut().enumerate().take(m) {
            let mut sum = T::zero();
            for (j, &xj) in xs.iter().enumerate().take(n) {
                sum += a[mat_idx(i, j, self.ncols())] * xj;
            }
            *slot = sum;
        }
    }

    /// Fallible matrix addition $A + B$.
    #[inline]
    pub fn try_add(&self, rhs: &Self) -> Result<Self, LinalgError> {
        if self.shape() != rhs.shape() {
            return Err(LinalgError::DimensionMismatch);
        }
        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice())
            .map(|(&a, &b)| a + b)
            .collect();
        Self::try_from_row_vec(self.nrows(), self.ncols(), data)
    }

    /// Fallible matrix subtraction $A - B$.
    #[inline]
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, LinalgError> {
        if self.shape() != rhs.shape() {
            return Err(LinalgError::DimensionMismatch);
        }
        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice())
            .map(|(&a, &b)| a - b)
            .collect();
        Self::try_from_row_vec(self.nrows(), self.ncols(), data)
    }
}

impl<T: Ring + Copy> Add<&DenseMatrix<T>> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn add(self, rhs: &DenseMatrix<T>) -> DenseMatrix<T> {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "DenseMatrix addition shape mismatch"
        );
        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice())
            .map(|(&a, &b)| a + b)
            .collect();
        DenseMatrix::try_from_row_vec(self.nrows(), self.ncols(), data)
            .expect("DenseMatrix addition shape verified")
    }
}

impl<T: Ring + Copy> Add<DenseMatrix<T>> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn add(self, rhs: DenseMatrix<T>) -> DenseMatrix<T> {
        &self + &rhs
    }
}

impl<T: AddAssign + Copy> AddAssign<&DenseMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn add_assign(&mut self, rhs: &DenseMatrix<T>) {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "DenseMatrix add_assign shape mismatch"
        );
        for (a, &b) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *a += b;
        }
    }
}

impl<T: Ring + Copy> Sub<&DenseMatrix<T>> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn sub(self, rhs: &DenseMatrix<T>) -> DenseMatrix<T> {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "DenseMatrix subtraction shape mismatch"
        );
        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice())
            .map(|(&a, &b)| a - b)
            .collect();
        DenseMatrix::try_from_row_vec(self.nrows(), self.ncols(), data)
            .expect("DenseMatrix subtraction shape verified")
    }
}

impl<T: Ring + Copy> Sub<DenseMatrix<T>> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn sub(self, rhs: DenseMatrix<T>) -> DenseMatrix<T> {
        &self - &rhs
    }
}

impl<T: SubAssign + Copy> SubAssign<&DenseMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: &DenseMatrix<T>) {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "DenseMatrix sub_assign shape mismatch"
        );
        for (a, &b) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *a -= b;
        }
    }
}

impl<T: Ring + Copy> Neg for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn neg(self) -> DenseMatrix<T> {
        self.map(|&v| -v)
    }
}

impl<T: Ring + Copy> Neg for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn neg(self) -> DenseMatrix<T> {
        -&self
    }
}

impl<T: Ring + Copy> Mul<T> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: T) -> DenseMatrix<T> {
        self.scale(rhs)
    }
}

impl<T: Ring + Copy> Mul<T> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: T) -> DenseMatrix<T> {
        self.scale(rhs)
    }
}

impl<T: MulAssign + Copy> MulAssign<T> for DenseMatrix<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        for v in self.as_mut_slice() {
            *v *= rhs;
        }
    }
}

impl<T: Div<Output = T> + Copy> Div<T> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn div(self, rhs: T) -> DenseMatrix<T> {
        self.map(|&v| v / rhs)
    }
}

impl<T: Div<Output = T> + Copy> Div<T> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn div(self, rhs: T) -> DenseMatrix<T> {
        &self / rhs
    }
}

impl<T: Ring + Copy> Mul<&DenseMatrix<T>> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: &DenseMatrix<T>) -> DenseMatrix<T> {
        assert_eq!(
            self.ncols(),
            rhs.nrows(),
            "DenseMatrix multiplication dimension mismatch"
        );
        self.try_mul(rhs)
            .expect("DenseMatrix multiplication dimensions verified")
    }
}

impl<T: Ring + Copy> Mul<DenseMatrix<T>> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: DenseMatrix<T>) -> DenseMatrix<T> {
        &self * &rhs
    }
}

impl<T: Ring + Copy> Mul<&DenseMatrix<T>> for DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: &DenseMatrix<T>) -> DenseMatrix<T> {
        &self * rhs
    }
}

impl<T: Ring + Copy> Mul<DenseMatrix<T>> for &DenseMatrix<T> {
    type Output = DenseMatrix<T>;
    #[inline]
    fn mul(self, rhs: DenseMatrix<T>) -> DenseMatrix<T> {
        self * &rhs
    }
}

impl<T: Ring + Copy> Mul<&DenseVector<T>> for &DenseMatrix<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: &DenseVector<T>) -> DenseVector<T> {
        assert_eq!(
            self.ncols(),
            rhs.len(),
            "DenseMatrix * DenseVector dimension mismatch"
        );
        self.try_mat_vec(rhs)
            .expect("DenseMatrix * DenseVector dimensions verified")
    }
}

impl<T: Ring + Copy> Mul<DenseVector<T>> for DenseMatrix<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: DenseVector<T>) -> DenseVector<T> {
        &self * &rhs
    }
}

impl<T: Ring + Copy> Mul<&DenseVector<T>> for DenseMatrix<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: &DenseVector<T>) -> DenseVector<T> {
        &self * rhs
    }
}

impl<T: Ring + Copy> Mul<DenseVector<T>> for &DenseMatrix<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: DenseVector<T>) -> DenseVector<T> {
        self * &rhs
    }
}

impl<T: AddAssign + Copy> AddAssign<DenseMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn add_assign(&mut self, rhs: DenseMatrix<T>) {
        *self += &rhs;
    }
}

impl<T: SubAssign + Copy> SubAssign<DenseMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: DenseMatrix<T>) {
        *self -= &rhs;
    }
}

impl<T: Add<Output = T> + Copy> Add<&DenseVector<T>> for &DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn add(self, rhs: &DenseVector<T>) -> DenseVector<T> {
        assert_eq!(
            self.len(),
            rhs.len(),
            "DenseVector addition length mismatch"
        );
        DenseVector::from_vec(
            self.as_slice()
                .iter()
                .zip(rhs.as_slice())
                .map(|(&a, &b)| a + b)
                .collect(),
        )
    }
}

impl<T: Add<Output = T> + Copy> Add<DenseVector<T>> for DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn add(self, rhs: DenseVector<T>) -> DenseVector<T> {
        &self + &rhs
    }
}

impl<T: AddAssign + Copy> AddAssign<&DenseVector<T>> for DenseVector<T> {
    #[inline]
    fn add_assign(&mut self, rhs: &DenseVector<T>) {
        assert_eq!(
            self.len(),
            rhs.len(),
            "DenseVector add_assign length mismatch"
        );
        for (a, &b) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *a += b;
        }
    }
}

impl<T: AddAssign + Copy> AddAssign<DenseVector<T>> for DenseVector<T> {
    #[inline]
    fn add_assign(&mut self, rhs: DenseVector<T>) {
        *self += &rhs;
    }
}

impl<T: Sub<Output = T> + Copy> Sub<&DenseVector<T>> for &DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn sub(self, rhs: &DenseVector<T>) -> DenseVector<T> {
        assert_eq!(
            self.len(),
            rhs.len(),
            "DenseVector subtraction length mismatch"
        );
        DenseVector::from_vec(
            self.as_slice()
                .iter()
                .zip(rhs.as_slice())
                .map(|(&a, &b)| a - b)
                .collect(),
        )
    }
}

impl<T: Sub<Output = T> + Copy> Sub<DenseVector<T>> for DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn sub(self, rhs: DenseVector<T>) -> DenseVector<T> {
        &self - &rhs
    }
}

impl<T: SubAssign + Copy> SubAssign<&DenseVector<T>> for DenseVector<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: &DenseVector<T>) {
        assert_eq!(
            self.len(),
            rhs.len(),
            "DenseVector sub_assign length mismatch"
        );
        for (a, &b) in self.as_mut_slice().iter_mut().zip(rhs.as_slice()) {
            *a -= b;
        }
    }
}

impl<T: SubAssign + Copy> SubAssign<DenseVector<T>> for DenseVector<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: DenseVector<T>) {
        *self -= &rhs;
    }
}

impl<T: Neg<Output = T> + Copy> Neg for &DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn neg(self) -> DenseVector<T> {
        DenseVector::from_vec(self.as_slice().iter().map(|&v| -v).collect())
    }
}

impl<T: Neg<Output = T> + Copy> Neg for DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn neg(self) -> DenseVector<T> {
        -&self
    }
}

impl<T: Mul<Output = T> + Copy> Mul<T> for &DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: T) -> DenseVector<T> {
        DenseVector::from_vec(self.as_slice().iter().map(|&v| v * rhs).collect())
    }
}

impl<T: Mul<Output = T> + Copy> Mul<T> for DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn mul(self, rhs: T) -> DenseVector<T> {
        &self * rhs
    }
}

impl<T: MulAssign + Copy> MulAssign<T> for DenseVector<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        for v in self.as_mut_slice() {
            *v *= rhs;
        }
    }
}

impl<T: Div<Output = T> + Copy> Div<T> for &DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn div(self, rhs: T) -> DenseVector<T> {
        DenseVector::from_vec(self.as_slice().iter().map(|&v| v / rhs).collect())
    }
}

impl<T: Div<Output = T> + Copy> Div<T> for DenseVector<T> {
    type Output = DenseVector<T>;
    #[inline]
    fn div(self, rhs: T) -> DenseVector<T> {
        &self / rhs
    }
}

impl<T: DivAssign + Copy> DivAssign<T> for DenseVector<T> {
    #[inline]
    fn div_assign(&mut self, rhs: T) {
        for v in self.as_mut_slice() {
            *v /= rhs;
        }
    }
}
