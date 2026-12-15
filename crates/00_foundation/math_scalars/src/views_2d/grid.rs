// [cite:math_scalars]
//! `#![no_std]` Cartesian `(x, y)` 2D grid coordinates and zero-copy slice views.

use crate::linalg_error::LinalgError;
use crate::workspace::flatten_2d_index;
use core::ops::{Index, IndexMut};

/// Typed `(x, y)` Cartesian grid coordinate for row-major 2D buffers (`y * width + x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GridXY {
    /// Zero-based horizontal (`x` / column) coordinate.
    pub x: usize,
    /// Zero-based vertical (`y` / row) coordinate.
    pub y: usize,
}

impl GridXY {
    /// Constructs a [`GridXY`] coordinate from `(x, y)`.
    #[inline(always)]
    #[must_use]
    pub const fn new(x: usize, y: usize) -> Self {
        Self { x, y }
    }

    /// Returns the transposed coordinate `(y, x)`.
    #[inline(always)]
    #[must_use]
    pub const fn transpose(self) -> Self {
        Self {
            x: self.y,
            y: self.x,
        }
    }

    /// Computes the row-major flat offset `self.y * width + self.x`.
    #[inline(always)]
    #[must_use]
    pub const fn flat_index(self, width: usize) -> usize {
        flatten_2d_index(self.x, self.y, width)
    }
}

/// Zero-copy `#![no_std]` immutable Cartesian `(x, y)` 2D grid view indexed by [`GridXY`].
#[derive(Debug, PartialEq, Eq)]
pub struct Grid2DView<'a, T> {
    data: &'a [T],
    width: usize,
    height: usize,
}

impl<T> Copy for Grid2DView<'_, T> {}

impl<T> Clone for Grid2DView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> Grid2DView<'a, T> {
    /// Fallibly wraps `data` as a `width x height` Cartesian 2D grid view.
    #[inline]
    pub fn try_new(data: &'a [T], width: usize, height: usize) -> Result<Self, LinalgError> {
        if width.checked_mul(height) != Some(data.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self {
            data,
            width,
            height,
        })
    }

    /// Wraps `data` as a `width x height` Cartesian 2D grid view.
    ///
    /// # Panics
    /// Panics if `width.checked_mul(height) != Some(data.len())`.
    #[inline]
    #[must_use]
    pub fn new(data: &'a [T], width: usize, height: usize) -> Self {
        assert_eq!(
            width.checked_mul(height),
            Some(data.len()),
            "Grid2DView::new dimension mismatch"
        );
        Self {
            data,
            width,
            height,
        }
    }

    /// Horizontal width (`x` extent).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Vertical height (`y` extent).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Returns the underlying flat row-major slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &'a [T] {
        self.data
    }

    /// Bounds-checked element lookup at `xy`.
    #[inline]
    #[must_use]
    pub fn get(&self, xy: GridXY) -> Option<&'a T> {
        if xy.x < self.width && xy.y < self.height {
            self.data.get(xy.flat_index(self.width))
        } else {
            None
        }
    }

    /// Returns horizontal scanline `y` if `y < self.height()`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: usize) -> Option<&'a [T]> {
        if y < self.height {
            let start = y * self.width;
            self.data.get(start..start + self.width)
        } else {
            None
        }
    }
}

impl<T> Index<GridXY> for Grid2DView<'_, T> {
    type Output = T;

    #[inline(always)]
    fn index(&self, xy: GridXY) -> &Self::Output {
        assert!(
            xy.x < self.width && xy.y < self.height,
            "Grid2DView index ({}, {}) out of bounds for {}x{}",
            xy.x,
            xy.y,
            self.width,
            self.height
        );
        &self.data[xy.flat_index(self.width)]
    }
}

/// Zero-copy `#![no_std]` mutable Cartesian `(x, y)` 2D grid view indexed by [`GridXY`].
#[derive(Debug, PartialEq, Eq)]
pub struct Grid2DViewMut<'a, T> {
    data: &'a mut [T],
    width: usize,
    height: usize,
}

impl<'a, T> Grid2DViewMut<'a, T> {
    /// Fallibly wraps `data` as a `width x height` mutable Cartesian 2D grid view.
    #[inline]
    pub fn try_new(data: &'a mut [T], width: usize, height: usize) -> Result<Self, LinalgError> {
        if width.checked_mul(height) != Some(data.len()) {
            return Err(LinalgError::DimensionMismatch);
        }
        Ok(Self {
            data,
            width,
            height,
        })
    }

    /// Wraps `data` as a `width x height` mutable Cartesian 2D grid view.
    ///
    /// # Panics
    /// Panics if `width.checked_mul(height) != Some(data.len())`.
    #[inline]
    #[must_use]
    pub fn new(data: &'a mut [T], width: usize, height: usize) -> Self {
        assert_eq!(
            width.checked_mul(height),
            Some(data.len()),
            "Grid2DViewMut::new dimension mismatch"
        );
        Self {
            data,
            width,
            height,
        }
    }

    /// Horizontal width (`x` extent).
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Vertical height (`y` extent).
    #[inline]
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Reborrows as an immutable [`Grid2DView`].
    #[inline]
    #[must_use]
    pub const fn as_view(&self) -> Grid2DView<'_, T> {
        Grid2DView {
            data: self.data,
            width: self.width,
            height: self.height,
        }
    }

    /// Returns the underlying immutable flat row-major slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        self.data
    }

    /// Returns the underlying mutable flat row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    /// Bounds-checked immutable element lookup at `xy`.
    #[inline]
    #[must_use]
    pub fn get(&self, xy: GridXY) -> Option<&T> {
        if xy.x < self.width && xy.y < self.height {
            self.data.get(xy.flat_index(self.width))
        } else {
            None
        }
    }

    /// Bounds-checked mutable element lookup at `xy`.
    #[inline]
    pub fn get_mut(&mut self, xy: GridXY) -> Option<&mut T> {
        if xy.x < self.width && xy.y < self.height {
            let flat = xy.flat_index(self.width);
            self.data.get_mut(flat)
        } else {
            None
        }
    }

    /// Returns immutable horizontal scanline `y` if `y < self.height()`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: usize) -> Option<&[T]> {
        if y < self.height {
            let start = y * self.width;
            self.data.get(start..start + self.width)
        } else {
            None
        }
    }

    /// Returns mutable horizontal scanline `y` if `y < self.height()`.
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> Option<&mut [T]> {
        if y < self.height {
            let start = y * self.width;
            self.data.get_mut(start..start + self.width)
        } else {
            None
        }
    }

    /// Fallibly swaps the entries at `a` and `b`, returning `Err(LinalgError::DimensionMismatch)`
    /// if either coordinate is out of bounds.
    #[inline]
    pub fn try_swap(&mut self, a: GridXY, b: GridXY) -> Result<(), LinalgError> {
        if a.x < self.width && a.y < self.height && b.x < self.width && b.y < self.height {
            self.data
                .swap(a.flat_index(self.width), b.flat_index(self.width));
            Ok(())
        } else {
            Err(LinalgError::DimensionMismatch)
        }
    }

    /// Swaps the entries at `a` and `b`.
    #[inline]
    pub fn swap(&mut self, a: GridXY, b: GridXY) {
        assert!(
            a.x < self.width && a.y < self.height && b.x < self.width && b.y < self.height,
            "Grid2DViewMut::swap index out of bounds"
        );
        self.data
            .swap(a.flat_index(self.width), b.flat_index(self.width));
    }
}

impl<T> Index<GridXY> for Grid2DViewMut<'_, T> {
    type Output = T;

    #[inline(always)]
    fn index(&self, xy: GridXY) -> &Self::Output {
        assert!(
            xy.x < self.width && xy.y < self.height,
            "Grid2DViewMut index ({}, {}) out of bounds for {}x{}",
            xy.x,
            xy.y,
            self.width,
            self.height
        );
        &self.data[xy.flat_index(self.width)]
    }
}

impl<T> IndexMut<GridXY> for Grid2DViewMut<'_, T> {
    #[inline(always)]
    fn index_mut(&mut self, xy: GridXY) -> &mut Self::Output {
        assert!(
            xy.x < self.width && xy.y < self.height,
            "Grid2DViewMut index ({}, {}) out of bounds for {}x{}",
            xy.x,
            xy.y,
            self.width,
            self.height
        );
        &mut self.data[xy.flat_index(self.width)]
    }
}
