//! Exact fraction-free Bareiss determinant elimination over integral domains.
//!
//! Provides a shared `#![no_std]`, zero-allocation Bareiss Gaussian elimination kernel
//! generic over any exact ring implementing [`BareissRing`](crate::bareiss::BareissRing), eliminating duplicate
//! implementations across integer Kirchhoff Laplacians and arbitrary-precision Laurent
//! polynomial Burau matrices.
// [cite:math_commons]

/// Exact integral-domain operations required by fraction-free Bareiss elimination.
pub trait BareissRing<E>: Sized + Clone {
    /// Returns the additive identity $0$.
    fn zero() -> Self;

    /// Returns the multiplicative identity $1$.
    fn one() -> Self;

    /// Returns `true` when `self` equals $0$.
    fn is_zero(&self) -> bool;

    /// Computes `self * rhs`, returning `Err` on overflow or domain failure.
    fn try_mul(&self, rhs: &Self) -> Result<Self, E>;

    /// Computes `self - rhs`, returning `Err` on overflow or domain failure.
    fn try_sub(&self, rhs: &Self) -> Result<Self, E>;

    /// Computes exact quotient `self / rhs`, returning `Err` on zero divisor or non-exact division.
    fn try_exact_div(&self, rhs: &Self) -> Result<Self, E>;

    /// Computes `-self`, returning `Err` on overflow.
    fn try_neg(&self) -> Result<Self, E>;
}

/// Computes the exact determinant $\det(A)$ of an `n x n` matrix in place via fraction-free
/// Bareiss elimination (Bareiss, 1968).
///
/// Each pivot update computes
/// $$a_{ij}^{(k)} = \frac{a_{kk}^{(k-1)} a_{ij}^{(k-1)} - a_{ik}^{(k-1)} a_{kj}^{(k-1)}}{a_{k-1,k-1}^{(k-2)}}$$
/// which is guaranteed exact in any integral domain, preserving exactness without fractions.
///
/// Reference: Bareiss (1968), *Math. Comp.* 22(103), 565–578, DOI: 10.1090/S0025-5718-1968-0226829-0;
/// [`docs/math_specs/math_commons.md`](../../../../docs/math_specs/math_commons.md).
///
/// # Stability
/// Fraction-free integer/polynomial elimination avoids rounding error completely; row swaps
/// select the first non-zero pivot in column `k` and toggle the determinant sign.
///
/// # Domain of Validity
/// Requires `mat.len() >= n` and every row `mat[i].as_ref().len() >= n` over an integral domain
/// implementing [`BareissRing`]. Returns `R::one()` when `n == 0`.
///
/// # Errors
/// Propagates any arithmetic overflow or non-exact division error `E` from [`BareissRing`].
#[verified_engine::verified]
pub fn bareiss_determinant_in_place<R, Row, E>(mat: &mut [Row], n: usize) -> Result<R, E>
where
    R: BareissRing<E>,
    Row: AsRef<[R]> + AsMut<[R]>,
{
    if n == 0 {
        return Ok(R::one());
    }
    assert!(mat.len() >= n, "matrix row count must be at least n");
    let mut prev_pivot = R::one();
    let mut neg_sign = false;

    for k in 0..n {
        let Some(piv_row) = (k..n).find(|&r| !mat[r].as_ref()[k].is_zero()) else {
            return Ok(R::zero());
        };
        if piv_row != k {
            mat.swap(k, piv_row);
            neg_sign = !neg_sign;
        }
        let piv = mat[k].as_ref()[k].clone();
        let (top_rows, tail_rows) = mat[..n].split_at_mut(k + 1);
        let row_k = top_rows[k].as_ref();
        for row_i in tail_rows.iter_mut() {
            let row_slice = row_i.as_mut();
            let mik = row_slice[k].clone();
            for (cell_ij, cell_kj) in row_slice[(k + 1)..n].iter_mut().zip(&row_k[(k + 1)..n]) {
                let lhs = piv.try_mul(cell_ij)?;
                let rhs = mik.try_mul(cell_kj)?;
                let num = lhs.try_sub(&rhs)?;
                *cell_ij = num.try_exact_div(&prev_pivot)?;
            }
            row_slice[k] = R::zero();
        }
        prev_pivot = piv;
    }

    let last = mat[n - 1].as_ref()[n - 1].clone();
    if neg_sign { last.try_neg() } else { Ok(last) }
}

/// Checked `i128` wrapper error for [`BareissRing`] integer determinants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IntBareissError {
    /// Arithmetic overflow during multiplication, subtraction, or negation.
    #[error("Integer Bareiss elimination overflowed i128")]
    Overflow,
    /// Division by zero or non-exact division.
    #[error("Integer Bareiss elimination encountered zero or non-exact division")]
    InvalidDivision,
}

impl math_diagnostics::Diagnostic for IntBareissError {
    fn severity(&self) -> math_diagnostics::Severity {
        math_diagnostics::Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn math_diagnostics::DiagnosticVisitor) {
        visitor.record_str("error_type", "IntBareissError");
        visitor.record_display("description", self);
    }
}

impl BareissRing<IntBareissError> for i128 {
    #[inline]
    fn zero() -> Self {
        0
    }

    #[inline]
    fn one() -> Self {
        1
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn try_mul(&self, rhs: &Self) -> Result<Self, IntBareissError> {
        self.checked_mul(*rhs).ok_or(IntBareissError::Overflow)
    }

    #[inline]
    fn try_sub(&self, rhs: &Self) -> Result<Self, IntBareissError> {
        self.checked_sub(*rhs).ok_or(IntBareissError::Overflow)
    }

    #[inline]
    fn try_exact_div(&self, rhs: &Self) -> Result<Self, IntBareissError> {
        if *rhs == 0 {
            return Err(IntBareissError::InvalidDivision);
        }
        let rem = self.checked_rem(*rhs).ok_or(IntBareissError::Overflow)?;
        if rem != 0 {
            return Err(IntBareissError::InvalidDivision);
        }
        self.checked_div(*rhs).ok_or(IntBareissError::Overflow)
    }

    #[inline]
    fn try_neg(&self) -> Result<Self, IntBareissError> {
        self.checked_neg().ok_or(IntBareissError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bareiss_i128_known_determinants() {
        let mut mat = [
            [4_i128, -1, -1, 0],
            [-1, 4, 0, -1],
            [-1, 0, 4, -1],
            [0, -1, -1, 4],
        ];
        let det = bareiss_determinant_in_place(&mut mat, 4).expect("2x2 Kirchhoff");
        assert_eq!(det, 192);

        let mut singular = [[1_i128, 2], [2, 4]];
        assert_eq!(
            bareiss_determinant_in_place(&mut singular, 2).expect("singular"),
            0
        );

        let mut swapped = [[0_i128, 3], [5, 1]];
        assert_eq!(
            bareiss_determinant_in_place(&mut swapped, 2).expect("row swap"),
            -15
        );
    }

    #[test]
    fn test_i128_try_exact_div_rejects_non_exact_zero_and_overflow() {
        assert_eq!(
            7_i128.try_exact_div(&2),
            Err(IntBareissError::InvalidDivision)
        );
        assert_eq!(
            (-7_i128).try_exact_div(&2),
            Err(IntBareissError::InvalidDivision)
        );
        assert_eq!(
            7_i128.try_exact_div(&0),
            Err(IntBareissError::InvalidDivision)
        );
        assert_eq!(i128::MIN.try_exact_div(&-1), Err(IntBareissError::Overflow));
        assert_eq!(12_i128.try_exact_div(&-3), Ok(-4));
        assert_eq!(0_i128.try_exact_div(&5), Ok(0));
    }
}
