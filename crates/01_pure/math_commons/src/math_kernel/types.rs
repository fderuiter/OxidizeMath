// [cite:math_commons]
use core::fmt::Debug;
use core::marker::PhantomData;
use core::ops::{
    Add, AddAssign, Deref, DerefMut, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{ArenaCheckpoint, ArenaError, ByteArena, ByteCursor, SolverWorkspace};
pub use math_scalars::{Grid2DView, Grid2DViewMut, GridXY, MatrixView, MatrixViewMut, RowCol};

#[path = "sampling.rs"]
mod sampling;
#[path = "scalars_bridge.rs"]
mod scalars_bridge;
pub use sampling::{
    fill_standard_normal, sample_categorical_index, sample_open_unit, sample_standard_normal,
    sample_standard_normal_pair, ssa_sample_event,
};

/// A physical step size, typically used for grid spacing.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StepSize(pub f64);

impl Deref for StepSize {
    type Target = f64;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for StepSize {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// A grid index, representing a coordinate or an offset in a flattened array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GridIndex(pub usize);

impl Deref for GridIndex {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GridIndex {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// A dimension representing width or height.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dimension(pub usize);

impl Deref for Dimension {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Dimension {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Converts a 2D coordinate into a 1D flat index.
///
/// # Example
/// ```
/// use math_commons::math_kernel::types::flatten_2d_index;
///
/// let index = flatten_2d_index(4, 2, 10);
/// assert_eq!(index, 24);
/// ```
#[inline(always)]
pub fn flatten_2d_index(x: usize, y: usize, width: usize) -> usize {
    math_scalars::flatten_2d_index(x, y, width)
}

/// Converts a 3D coordinate `(x, y, z)` into a 1D flat index in `(z * height + y) * width + x` order.
///
/// # Example
/// ```
/// use math_commons::math_kernel::types::flatten_3d_index;
///
/// let index = flatten_3d_index(3, 2, 1, 8, 6);
/// assert_eq!(index, (6 + 2) * 8 + 3);
/// ```
#[inline(always)]
pub fn flatten_3d_index(x: usize, y: usize, z: usize, width: usize, height: usize) -> usize {
    math_scalars::flatten_3d_index(x, y, z, width, height)
}

/// `#![no_std]` Tier 0 real floating-point scalar contract for deterministic ODE, SDE, PDE, and SPDE solvers.
///
/// Implemented for `f64` and `f32` via `libm` so transcendental evaluations are available in bare `#![no_std]`
/// builds and deterministic across native and `wasm32-unknown-unknown` targets.
pub trait Scalar:
    Copy
    + Clone
    + bytemuck::Pod
    + bytemuck::Zeroable
    + PartialEq
    + PartialOrd
    + Debug
    + Default
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Additive identity `0`.
    const ZERO: Self;
    /// Multiplicative identity `1`.
    const ONE: Self;
    /// Constant `2`.
    const TWO: Self;
    /// Constant `0.5`.
    const HALF: Self;
    /// Archimedes' constant $\pi$.
    const PI: Self;
    /// Full-turn constant $\tau = 2\pi$.
    const TAU: Self;
    /// Machine epsilon for this floating-point type.
    const EPSILON: Self;

    /// Converts an `f64` literal or parameter into `Self`.
    fn from_f64(value: f64) -> Self;
    /// Converts `Self` into an `f64` value.
    fn to_f64(self) -> f64;
    /// Converts a `usize` count or grid dimension into `Self`.
    fn from_usize(value: usize) -> Self;
    /// Returns `true` if `self` is neither infinite nor `NaN`.
    fn is_finite(self) -> bool;
    /// Returns the absolute value $|x|$.
    fn abs(self) -> Self;
    /// Returns the principal square root $\sqrt{x}$.
    fn sqrt(self) -> Self;
    /// Returns the natural logarithm $\ln(x)$.
    fn ln(self) -> Self;
    /// Returns the natural exponential $e^x$.
    fn exp(self) -> Self;
    /// Returns the sine $\sin(x)$.
    fn sin(self) -> Self;
    /// Returns the cosine $\cos(x)$.
    fn cos(self) -> Self;
    /// Returns the minimum of `self` and `other` following IEEE-754 `fmin` semantics.
    fn min(self, other: Self) -> Self;
    /// Returns the maximum of `self` and `other` following IEEE-754 `fmax` semantics.
    fn max(self, other: Self) -> Self;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const PI: Self = core::f64::consts::PI;
    const TAU: Self = core::f64::consts::TAU;
    const EPSILON: Self = f64::EPSILON;

    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_usize(value: usize) -> Self {
        value as f64
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        libm::fabs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        libm::log(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        libm::exp(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        libm::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        libm::cos(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        libm::fmin(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        libm::fmax(self, other)
    }
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const TWO: Self = 2.0;
    const HALF: Self = 0.5;
    const PI: Self = core::f32::consts::PI;
    const TAU: Self = core::f32::consts::TAU;
    const EPSILON: Self = f32::EPSILON;

    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn from_usize(value: usize) -> Self {
        value as f32
    }
    #[inline(always)]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        libm::fabsf(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        libm::logf(self)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        libm::expf(self)
    }
    #[inline(always)]
    fn sin(self) -> Self {
        libm::sinf(self)
    }
    #[inline(always)]
    fn cos(self) -> Self {
        libm::cosf(self)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        libm::fminf(self, other)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        libm::fmaxf(self, other)
    }
}

/// Zero-allocation borrowed scalar workspace backed by a `bytemuck` byte slice and implementing [`SolverWorkspace`].
///
/// # Example
/// ```
/// use math_commons::math_kernel::types::ScalarWorkspace;
///
/// let mut raw = [0.0_f64; 8];
/// let mut ws = ScalarWorkspace::new(&mut raw);
/// let mut step_ws = ws.reborrow_scalars();
/// let stage_a = step_ws.take_slice(4);
/// let stage_b = step_ws.take_slice(4);
/// stage_a[0] = 1.0;
/// stage_b[0] = 2.0;
/// assert_eq!(stage_a[0] + stage_b[0], 3.0);
/// ```
#[derive(Debug)]
pub struct ScalarWorkspace<'a, T: Scalar> {
    bytes: &'a mut [u8],
    byte_offset: usize,
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T: Scalar> ScalarWorkspace<'a, T> {
    /// Wraps a caller-provided mutable scalar slice as a zero-allocation [`ScalarWorkspace`].
    #[inline]
    #[must_use]
    pub fn new(buf: &'a mut [T]) -> Self {
        Self {
            bytes: bytemuck::cast_slice_mut(buf),
            byte_offset: 0,
            _marker: PhantomData,
        }
    }

    /// Returns the remaining number of aligned scalar `T` elements in this workspace.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        bytemuck::pod_align_to::<u8, T>(&self.bytes[self.byte_offset..])
            .1
            .len()
    }

    /// Returns `true` if no aligned scalar `T` elements remain in this workspace.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows the remaining aligned scalar buffer as an immutable slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        bytemuck::pod_align_to::<u8, T>(&self.bytes[self.byte_offset..]).1
    }

    /// Borrows the remaining aligned scalar buffer as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        bytemuck::pod_align_to_mut::<u8, T>(&mut self.bytes[self.byte_offset..]).1
    }

    /// Creates a scoped typed sub-workspace over the remaining bytes that rewinds on drop.
    #[inline]
    #[must_use]
    pub fn reborrow_scalars(&mut self) -> ScalarWorkspace<'_, T> {
        ScalarWorkspace {
            bytes: &mut self.bytes[self.byte_offset..],
            byte_offset: 0,
            _marker: PhantomData,
        }
    }

    /// Fills the remaining workspace buffer with [`Scalar::ZERO`].
    #[verified_engine::verified]
    pub fn zero_fill(&mut self) {
        self.bytes[self.byte_offset..].fill(0);
        debug_assert!(self.as_slice().first().is_none_or(|v| *v == T::ZERO));
    }

    /// Carves off a disjoint mutable slice of length `len` from the front of the workspace,
    /// returning [`MathError::WorkspaceTooSmall`](crate::error::MathError::WorkspaceTooSmall)
    /// without heap allocation when `len > self.len()`.
    #[verified_engine::verified]
    pub fn try_take_slice(&mut self, len: usize) -> Result<&'a mut [T], crate::error::MathError> {
        let available = self.len();
        if len > available {
            return Err(crate::error::MathError::WorkspaceTooSmall {
                required: len,
                available,
            });
        }
        debug_assert!(len <= available);
        let skip = self.byte_offset;
        let full = core::mem::take(&mut self.bytes);
        let (_, rem) = full.split_at_mut(skip);
        let mut cur = ByteCursor::new(rem);
        let head = cur.alloc_slice::<T>(len)?;
        self.bytes = cur.into_bytes();
        self.byte_offset = 0;
        Ok(head)
    }

    /// Carves off a disjoint mutable slice of length `len` from the front of the workspace,
    /// advancing `self` to the remaining suffix without heap allocation.
    ///
    /// # Panics
    /// Panics if `len > self.len()`.
    #[verified_engine::verified]
    pub fn take_slice(&mut self, len: usize) -> &'a mut [T] {
        let avail = self.len();
        assert!(
            len <= avail,
            "ScalarWorkspace::take_slice requested {len} elements from buffer of length {avail}",
        );
        self.try_take_slice(len)
            .expect("ScalarWorkspace::take_slice pre-checked capacity")
    }
}

impl<T: Scalar> SolverWorkspace for ScalarWorkspace<'_, T> {
    #[inline]
    fn byte_capacity(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    fn remaining_bytes(&self) -> usize {
        self.bytes.len().saturating_sub(self.byte_offset)
    }

    #[inline]
    fn reset(&mut self) {
        self.byte_offset = 0;
    }

    #[inline]
    fn reborrow(&mut self) -> ByteArena<'_> {
        ByteArena::new(&mut self.bytes[self.byte_offset..])
    }

    #[inline]
    fn cursor(&mut self) -> ByteCursor<'_> {
        ByteCursor::new(&mut self.bytes[self.byte_offset..])
    }

    fn alloc_slice<U: bytemuck::Pod + bytemuck::Zeroable>(
        &mut self,
        len: usize,
    ) -> Result<&mut [U], ArenaError> {
        let tail = &mut self.bytes[self.byte_offset..];
        let before = tail.len();
        let mut cur = ByteCursor::new(tail);
        let slice = cur.alloc_slice::<U>(len)?;
        self.byte_offset += before - cur.remaining_bytes();
        Ok(slice)
    }
}

#[cfg(test)]
#[path = "types_tests.rs"]
mod tests;
