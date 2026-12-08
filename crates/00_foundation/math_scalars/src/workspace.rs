// [cite:math_scalars]
//! Caller-owned [`ScalarWorkspace`], [`SolverWorkspace`], [`StepSize`], [`GridIndex`], [`Dimension`], and flat indexers.

use crate::error::ScalarError;
use crate::traits::RealField;
use core::fmt;
use core::ops::{Deref, DerefMut};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::{
    AlignedBytes, ArenaCheckpoint, ArenaError, ArenaLayout, ByteArena, ByteCursor, SolverWorkspace,
};

/// A physical or numerical grid step size, generic over [`RealField`] (defaulting to `f64`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StepSize<T = f64>(pub T);

impl<T: RealField> StepSize<T> {
    /// Fallibly constructs a validated [`StepSize`] requiring `value > 0` and `value.is_finite()`.
    #[inline]
    pub fn try_new(value: T) -> Result<Self, ScalarError> {
        if value.is_finite() && value > T::ZERO {
            Ok(Self(value))
        } else {
            Err(ScalarError::InvalidStepSize {
                value: value.to_f64(),
            })
        }
    }

    /// Constructs a validated [`StepSize`], returning `None` if `value` is non-finite or `<= 0`.
    #[inline]
    #[must_use]
    pub fn try_new_checked(value: T) -> Option<Self> {
        (value.is_finite() && value > T::ZERO).then_some(Self(value))
    }

    /// Returns the inner scalar step value.
    #[inline]
    #[must_use]
    pub const fn value(&self) -> T {
        self.0
    }
}

impl<T> Deref for StepSize<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for StepSize<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T: fmt::Display> fmt::Display for StepSize<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A grid index representing a coordinate or an offset in a flattened array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GridIndex(pub usize);

impl Deref for GridIndex {
    type Target = usize;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GridIndex {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl fmt::Display for GridIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// A grid or vector dimension representing width, height, depth, or state count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dimension(pub usize);

impl Deref for Dimension {
    type Target = usize;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Dimension {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

/// Converts a 2D `(x, y)` coordinate into a row-major 1D flat index `y * width + x`.
#[inline(always)]
#[must_use]
pub const fn flatten_2d_index(x: usize, y: usize, width: usize) -> usize {
    y * width + x
}

/// Converts a 3D `(x, y, z)` coordinate into a 1D flat index `(z * height + y) * width + x`.
#[inline(always)]
#[must_use]
pub const fn flatten_3d_index(x: usize, y: usize, z: usize, width: usize, height: usize) -> usize {
    (z * height + y) * width + x
}

/// Zero-allocation caller-owned mutable scalar scratch slice shared across linear algebra, ODE/SDE,
/// PDE/SPDE, and optimization solvers.
#[derive(Debug)]
pub struct ScalarWorkspace<'a, T> {
    buf: &'a mut [T],
    byte_offset: usize,
}

impl<'a, T> ScalarWorkspace<'a, T> {
    /// Wraps a caller-owned mutable slice as a reusable scalar solver workspace.
    #[inline]
    #[must_use]
    pub fn new(buf: &'a mut [T]) -> Self {
        Self {
            buf,
            byte_offset: 0,
        }
    }

    /// Creates an empty zero-capacity workspace for routines that operate strictly in-place.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self {
            buf: &mut [],
            byte_offset: 0,
        }
    }

    #[inline]
    const fn consumed_elems(&self) -> usize {
        let elem_bytes = core::mem::size_of::<T>();
        if elem_bytes == 0 {
            0
        } else {
            self.byte_offset.div_ceil(elem_bytes)
        }
    }

    /// Returns the remaining number of scalar elements available in this workspace.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buf.len().saturating_sub(self.consumed_elems())
    }

    /// Returns `true` if the workspace holds zero remaining scalar elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows the remaining workspace slice immutably.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        let skip = self.consumed_elems().min(self.buf.len());
        &self.buf[skip..]
    }

    /// Borrows the remaining workspace slice mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        let skip = self.consumed_elems().min(self.buf.len());
        &mut self.buf[skip..]
    }

    /// Consumes the workspace and returns the remaining mutable scalar slice without copying.
    #[inline]
    #[must_use]
    pub fn into_mut_slice(self) -> &'a mut [T] {
        let skip = self.consumed_elems().min(self.buf.len());
        &mut self.buf[skip..]
    }

    /// Reborrows the remaining scratch slice for a nested solver call without consuming `self`.
    #[inline]
    pub fn reborrow_scalars(&mut self) -> ScalarWorkspace<'_, T> {
        ScalarWorkspace {
            buf: self.as_mut_slice(),
            byte_offset: 0,
        }
    }

    /// Fallibly carves off `count` leading elements from the workspace, advancing `self` to the tail.
    #[inline]
    pub fn try_take_slice(&mut self, count: usize) -> Result<&'a mut [T], ScalarError> {
        let available = self.len();
        if count > available {
            return Err(ScalarError::WorkspaceTooSmall {
                required: count,
                available,
            });
        }
        let skip = self.consumed_elems().min(self.buf.len());
        let full = core::mem::take(&mut self.buf);
        let (_, rem) = full.split_at_mut(skip);
        let (head, tail) = rem.split_at_mut(count);
        self.buf = tail;
        self.byte_offset = 0;
        Ok(head)
    }

    /// Carves off `count` leading elements from the workspace, advancing `self` to the tail.
    ///
    /// # Panics
    /// Panics if `count > self.len()`; prefer [`Self::try_take_slice`].
    #[inline]
    pub fn take_slice(&mut self, count: usize) -> &'a mut [T] {
        self.try_take_slice(count)
            .expect("ScalarWorkspace::take_slice capacity exceeded")
    }
}

impl<'a, T: RealField> ScalarWorkspace<'a, T> {
    /// Fills all remaining workspace elements with [`RealField::ZERO`].
    #[inline]
    pub fn zero_fill(&mut self) {
        self.as_mut_slice().fill(T::ZERO);
    }

    /// Splits off `count` zero-initialized scalar elements and borrows the remaining sub-workspace.
    #[inline]
    pub fn try_split(
        &mut self,
        count: usize,
    ) -> Result<(&mut [T], ScalarWorkspace<'_, T>), ScalarError> {
        let available = self.len();
        if available < count {
            return Err(ScalarError::WorkspaceTooSmall {
                required: count,
                available,
            });
        }
        let (head, tail) = self.as_mut_slice().split_at_mut(count);
        head.fill(T::ZERO);
        Ok((
            head,
            ScalarWorkspace {
                buf: tail,
                byte_offset: 0,
            },
        ))
    }
}

impl<T: RealField> SolverWorkspace for ScalarWorkspace<'_, T> {
    #[inline]
    fn byte_capacity(&self) -> usize {
        core::mem::size_of_val(self.buf)
    }

    #[inline]
    fn remaining_bytes(&self) -> usize {
        core::mem::size_of_val(self.buf).saturating_sub(self.byte_offset)
    }

    #[inline]
    fn reset(&mut self) {
        self.byte_offset = 0;
    }

    #[inline]
    fn reborrow(&mut self) -> ByteArena<'_> {
        let raw: &mut [u8] = bytemuck::cast_slice_mut(self.buf);
        ByteArena::new(&mut raw[self.byte_offset..])
    }

    #[inline]
    fn cursor(&mut self) -> ByteCursor<'_> {
        let raw: &mut [u8] = bytemuck::cast_slice_mut(self.buf);
        ByteCursor::new(&mut raw[self.byte_offset..])
    }

    fn alloc_slice<U: bytemuck::Pod + bytemuck::Zeroable>(
        &mut self,
        len: usize,
    ) -> Result<&mut [U], ArenaError> {
        let align = core::mem::align_of::<U>();
        if !align.is_power_of_two() {
            return Err(ArenaError::InvalidAlignment { align });
        }
        let req_bytes = len
            .checked_mul(core::mem::size_of::<U>())
            .ok_or(ArenaError::ArithmeticOverflow)?;
        if len == 0 {
            return Ok(&mut []);
        }
        if req_bytes == 0 {
            return ByteCursor::new(&mut []).alloc_slice::<U>(len);
        }
        let raw: &mut [u8] = bytemuck::cast_slice_mut(self.buf);
        let tail = &mut raw[self.byte_offset..];
        let rem = (tail.as_ptr() as usize) & (align - 1);
        let pad = if rem == 0 { 0 } else { align - rem };
        let total = pad
            .checked_add(req_bytes)
            .ok_or(ArenaError::ArithmeticOverflow)?;
        if total > tail.len() {
            return Err(ArenaError::InsufficientBytes {
                required: total,
                available: tail.len(),
                align,
            });
        }
        let start = self.byte_offset + pad;
        let end = start + req_bytes;
        self.byte_offset += total;
        let carved = &mut raw[start..end];
        carved.fill(0);
        let carved_rem = (carved.as_ptr() as usize) & (align - 1);
        bytemuck::try_cast_slice_mut(carved).map_err(|_| ArenaError::UnalignedBuffer {
            align,
            misalignment: carved_rem,
        })
    }
}
