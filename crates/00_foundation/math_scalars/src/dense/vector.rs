// [cite:math_scalars]
//! Contiguous `alloc`-backed owned dynamic vector [`DenseVector`].

use crate::linalg_error::LinalgError;
use crate::traits::{ComplexField, RealField, Ring};
use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut, Index, IndexMut};

/// Owned dynamically-sized dense column vector backed by contiguous `Vec<T>`.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DenseVector<T> {
    data: Vec<T>,
}

impl<T> DenseVector<T> {
    /// Wraps an existing `Vec<T>` as a [`DenseVector`].
    #[inline]
    #[must_use]
    pub const fn from_vec(data: Vec<T>) -> Self {
        Self { data }
    }

    /// Consumes the vector and returns the underlying `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Returns the number of elements.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of rows (equal to [`Self::len`]).
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.data.len()
    }

    /// Returns the number of columns (`1`).
    #[inline]
    #[must_use]
    pub const fn ncols(&self) -> usize {
        1
    }

    /// Returns `true` if the vector contains zero elements.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns a shared slice of the underlying data.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns a mutable slice of the underlying data.
    #[inline]
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Returns a reference to element `idx` if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&T> {
        self.data.get(idx)
    }

    /// Returns a mutable reference to element `idx` if in bounds.
    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.data.get_mut(idx)
    }

    /// Returns an iterator over element references.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// Returns a mutable iterator over element references.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// Constructs a vector of length `len` by evaluating `f(i)` for each index `0..len`.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize) -> T>(len: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            data.push(f(i));
        }
        Self { data }
    }

    /// Constructs a vector by collecting up to `len` items from an iterator.
    #[inline]
    #[must_use]
    pub fn from_iterator<I: IntoIterator<Item = T>>(len: usize, iter: I) -> Self {
        let data: Vec<T> = iter.into_iter().take(len).collect();
        Self { data }
    }

    /// Maps every entry through `f`.
    #[inline]
    #[must_use]
    pub fn map<U, F: FnMut(&T) -> U>(&self, f: F) -> DenseVector<U> {
        DenseVector {
            data: self.data.iter().map(f).collect(),
        }
    }
}

impl<T: Clone> DenseVector<T> {
    /// Constructs a vector of length `len` filled with `val`.
    #[inline]
    #[must_use]
    pub fn from_element(len: usize, val: T) -> Self {
        Self {
            data: vec![val; len],
        }
    }

    /// Copies elements from a slice.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[T]) -> Self {
        Self {
            data: slice.to_vec(),
        }
    }

    /// Alias for [`Self::from_slice`].
    #[inline]
    #[must_use]
    pub fn from_column_slice(slice: &[T]) -> Self {
        Self::from_slice(slice)
    }

    /// Alias for [`Self::from_slice`].
    #[inline]
    #[must_use]
    pub fn from_row_slice(slice: &[T]) -> Self {
        Self::from_slice(slice)
    }
}

impl<T: bytemuck::Pod> DenseVector<T> {
    /// Views the contiguous element buffer as raw bytes via `bytemuck`.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.data)
    }

    /// Views the contiguous element buffer as mutable raw bytes via `bytemuck`.
    #[inline]
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        bytemuck::cast_slice_mut(&mut self.data)
    }
}

impl<T: Ring + Copy> DenseVector<T> {
    /// Constructs a zero vector of length `len`.
    #[inline]
    #[must_use]
    pub fn zeros(len: usize) -> Self {
        Self {
            data: vec![T::zero(); len],
        }
    }

    /// Fallible Euclidean dot product $u \cdot v$.
    #[inline]
    pub fn try_dot(&self, rhs: &Self) -> Result<T, LinalgError> {
        if self.len() != rhs.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        let mut acc = T::zero();
        for (&a, &b) in self.data.iter().zip(&rhs.data) {
            acc += a * b;
        }
        Ok(acc)
    }

    /// Euclidean dot product $u \cdot v$ (panics on length mismatch).
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        assert_eq!(self.len(), rhs.len(), "DenseVector::dot dimension mismatch");
        let mut acc = T::zero();
        for (&a, &b) in self.data.iter().zip(&rhs.data) {
            acc += a * b;
        }
        acc
    }

    /// Sum of all entries.
    #[inline]
    #[must_use]
    pub fn sum(&self) -> T {
        let mut acc = T::zero();
        for &v in &self.data {
            acc += v;
        }
        acc
    }

    /// Scales every entry by `s`.
    #[inline]
    #[must_use]
    pub fn scale(&self, s: T) -> Self {
        Self {
            data: self.data.iter().map(|&v| v * s).collect(),
        }
    }

    /// Fallibly computes the component-wise (Hadamard) product, returning
    /// [`LinalgError::DimensionMismatch`] when vector lengths differ.
    #[inline]
    pub fn try_component_mul(&self, rhs: &Self) -> Result<Self, LinalgError> {
        if self.len() != rhs.len() {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self {
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(&a, &b)| a * b)
                .collect(),
        })
    }

    /// Component-wise (Hadamard) product.
    #[inline]
    #[must_use]
    pub fn component_mul(&self, rhs: &Self) -> Self {
        assert_eq!(
            self.len(),
            rhs.len(),
            "DenseVector::component_mul dimension mismatch"
        );
        Self {
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(&a, &b)| a * b)
                .collect(),
        }
    }
}

impl<T: ComplexField + Copy> DenseVector<T> {
    /// Squared Euclidean norm $\|v\|_2^2 = \sum_i |v_i|^2$.
    #[inline]
    #[must_use]
    pub fn norm_squared(&self) -> T::Real {
        let mut sum = T::Real::zero();
        for &v in &self.data {
            sum += v.norm_sqr();
        }
        sum
    }

    /// Euclidean norm $\|v\|_2$.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> T::Real {
        self.norm_squared().sqrt()
    }

    /// Fallible Hermitian inner product $\langle \text{self}, \text{rhs} \rangle = \sum_i \overline{a_i} b_i$.
    ///
    /// Returns [`crate::linalg_error::LinalgError::DimensionMismatch`] when lengths differ.
    #[inline]
    pub fn try_dotc(&self, rhs: &Self) -> Result<T, crate::linalg_error::LinalgError> {
        if self.len() != rhs.len() {
            return Err(crate::linalg_error::LinalgError::DimensionMismatch);
        }
        let mut acc = T::zero();
        for (&a, &b) in self.data.iter().zip(&rhs.data) {
            acc += a.conj() * b;
        }
        Ok(acc)
    }

    /// Hermitian inner product $\langle \text{self}, \text{rhs} \rangle = \sum_i \overline{a_i} b_i$.
    ///
    /// # Panics
    /// Panics if `self.len() != rhs.len()`.
    #[inline]
    #[must_use]
    pub fn dotc(&self, rhs: &Self) -> T {
        self.try_dotc(rhs)
            .expect("DenseVector::dotc dimension mismatch")
    }
}

impl<T: RealField + Copy> DenseVector<T> {
    /// Returns a unit vector, or `None` if `norm <= eps`.
    #[inline]
    #[must_use]
    pub fn try_normalize(&self, eps: T) -> Option<Self> {
        let n = self.norm();
        if n > eps {
            Some(Self {
                data: self.data.iter().map(|&v| v / n).collect(),
            })
        } else {
            None
        }
    }

    /// Returns a unit vector, or a zero vector if norm is zero.
    #[inline]
    #[must_use]
    pub fn normalize(&self) -> Self {
        self.try_normalize(T::zero())
            .unwrap_or_else(|| Self::zeros(self.len()))
    }

    /// Arithmetic mean of all entries, or `0` if empty.
    #[inline]
    #[must_use]
    pub fn mean(&self) -> T {
        if self.is_empty() {
            T::zero()
        } else {
            self.sum() / <T as ComplexField>::from_f64(self.len() as f64)
        }
    }

    /// Maximum absolute entry $\max_i |v_i|$, or `0` if empty.
    #[inline]
    #[must_use]
    pub fn amax(&self) -> T {
        let mut best = T::zero();
        for &v in &self.data {
            let a = ComplexField::abs(v);
            if a > best {
                best = a;
            }
        }
        best
    }
}

impl<T> Deref for DenseVector<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<T> DerefMut for DenseVector<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<T> From<Vec<T>> for DenseVector<T> {
    #[inline]
    fn from(data: Vec<T>) -> Self {
        Self { data }
    }
}

impl<T> From<DenseVector<T>> for Vec<T> {
    #[inline]
    fn from(v: DenseVector<T>) -> Self {
        v.data
    }
}

impl<T> FromIterator<T> for DenseVector<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self {
            data: iter.into_iter().collect(),
        }
    }
}

impl<T> Index<usize> for DenseVector<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.data[idx]
    }
}

impl<T> IndexMut<usize> for DenseVector<T> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.data[idx]
    }
}
