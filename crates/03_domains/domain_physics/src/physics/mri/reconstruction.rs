//! Image Reconstruction algorithms and pre-planned zero-allocation 2D FFT workspaces.

use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};
use nalgebra::DMatrix;
use num_complex::Complex;
use rustfft::{Fft, FftDirection, FftPlanner};
use std::sync::Arc;

/// Zero-allocation masked 2D k-space Fourier reconstruction workspace and radial PSNR metrics.
#[path = "reconstruction_kspace.rs"]
pub mod kspace;
pub use kspace::*;

/// Pre-planned 2D Fast Fourier Transform workspace for zero-allocation MRI simulation and reconstruction.
///
/// Caches forward and inverse 1D `rustfft` row and column plans alongside a reusable
/// inplace scratch slice and an intermediate transposed matrix buffer (`cols x rows`).
/// Once constructed for `(rows, cols)`, [`Self::simulate_signal_2d_into`],
/// [`Self::inverse_dft_2d_into`], and [`Self::reconstruct_normalized_2d_into`] execute
/// with zero dynamic heap allocations inside `VerifiedEngine::run_verified`.
///
/// # Example
///
/// ```rust
/// # use domain_physics::__doctest_facade as math_explorer;
/// use math_explorer::nalgebra::DMatrix;
/// use math_explorer::num_complex::Complex;
/// use math_explorer::physics::mri::reconstruction::Fft2dWorkspace;
///
/// let mut ws = Fft2dWorkspace::new(16, 16);
/// let density = DMatrix::from_element(16, 16, Complex::new(1.0, 0.0));
/// let mut k_space = DMatrix::zeros(16, 16);
/// let mut image = DMatrix::zeros(16, 16);
///
/// ws.simulate_signal_2d_into(&density, &mut k_space);
/// ws.reconstruct_normalized_2d_into(&k_space, &mut image);
/// assert!((image[(8, 8)].re - 1.0).abs() < 1e-12);
/// ```
pub struct Fft2dWorkspace {
    rows: usize,
    cols: usize,
    fwd_row_fft: Option<Arc<dyn Fft<f64>>>,
    fwd_col_fft: Option<Arc<dyn Fft<f64>>>,
    inv_row_fft: Option<Arc<dyn Fft<f64>>>,
    inv_col_fft: Option<Arc<dyn Fft<f64>>>,
    arena: OwnedByteArena,
    scratch: ArenaRegion<Complex<f64>>,
    transposed: ArenaRegion<Complex<f64>>,
}

impl Fft2dWorkspace {
    /// Fallibly creates a pre-planned 2D FFT workspace for `rows x cols` complex matrices.
    pub fn try_new(rows: usize, cols: usize) -> Result<Self, math_memory::ArenaError> {
        if rows == 0 || cols == 0 {
            return Ok(Self {
                rows,
                cols,
                fwd_row_fft: None,
                fwd_col_fft: None,
                inv_row_fft: None,
                inv_col_fft: None,
                arena: OwnedByteArena::new(),
                scratch: ArenaRegion::empty(),
                transposed: ArenaRegion::empty(),
            });
        }
        let rc = rows
            .checked_mul(cols)
            .ok_or(math_memory::ArenaError::ArithmeticOverflow)?;
        let mut planner = FftPlanner::new();
        let fwd_row = planner.plan_fft(cols, FftDirection::Forward);
        let fwd_col = planner.plan_fft(rows, FftDirection::Forward);
        let inv_row = planner.plan_fft(cols, FftDirection::Inverse);
        let inv_col = planner.plan_fft(rows, FftDirection::Inverse);
        let scratch_len = fwd_row
            .get_inplace_scratch_len()
            .max(fwd_col.get_inplace_scratch_len())
            .max(inv_row.get_inplace_scratch_len())
            .max(inv_col.get_inplace_scratch_len());
        let mut layout = ArenaLayout::new();
        let scratch = layout.reserve::<Complex<f64>>(scratch_len)?;
        let transposed = layout.reserve::<Complex<f64>>(rc)?;
        Ok(Self {
            rows,
            cols,
            fwd_row_fft: Some(fwd_row),
            fwd_col_fft: Some(fwd_col),
            inv_row_fft: Some(inv_row),
            inv_col_fft: Some(inv_col),
            arena: OwnedByteArena::try_from_layout(&layout)?,
            scratch,
            transposed,
        })
    }

    /// Creates a pre-planned 2D FFT workspace for `rows x cols` complex matrices.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self::try_new(rows, cols).expect("Fft2dWorkspace::new failed")
    }

    /// Returns the configured row count `R` of this workspace.
    #[must_use]
    #[verified_engine::verified]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the configured column count `C` of this workspace.
    #[must_use]
    #[verified_engine::verified]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Rebuilds cached FFT plans and scratch buffers when `(rows, cols)` changes.
    pub fn resize(&mut self, rows: usize, cols: usize) {
        if self.rows != rows || self.cols != cols {
            *self = Self::new(rows, cols);
        }
    }

    #[verified_engine::verified]
    fn execute_in_place(
        &mut self,
        input: &DMatrix<Complex<f64>>,
        output: &mut DMatrix<Complex<f64>>,
        inverse: bool,
    ) {
        assert_eq!(
            input.shape(),
            (self.rows, self.cols),
            "Fft2dWorkspace input shape mismatch"
        );
        assert_eq!(
            output.shape(),
            (self.rows, self.cols),
            "Fft2dWorkspace output shape mismatch"
        );
        if self.rows == 0 || self.cols == 0 {
            return;
        }

        let (row_plan, col_plan) = if inverse {
            (self.inv_row_fft.as_ref(), self.inv_col_fft.as_ref())
        } else {
            (self.fwd_row_fft.as_ref(), self.fwd_col_fft.as_ref())
        };

        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(self.scratch);
        let transposed = cur.region_mut(self.transposed);
        transpose_blocked(input.as_slice(), transposed, self.rows, self.cols);
        if let Some(fft_r) = row_plan {
            fft_r.process_with_scratch(transposed, scratch);
        }
        transpose_blocked(transposed, output.as_mut_slice(), self.cols, self.rows);
        if let Some(fft_c) = col_plan {
            fft_c.process_with_scratch(output.as_mut_slice(), scratch);
        }
    }

    /// Computes the unnormalized 2D forward DFT $S(k_x, k_y)$ into `out_k_space` without heap allocation.
    #[verified_engine::verified]
    pub fn simulate_signal_2d_into(
        &mut self,
        density: &DMatrix<Complex<f64>>,
        out_k_space: &mut DMatrix<Complex<f64>>,
    ) {
        self.execute_in_place(density, out_k_space, false);
    }

    /// Computes the unnormalized 2D inverse DFT into `out_image` without heap allocation.
    #[verified_engine::verified]
    pub fn inverse_dft_2d_into(
        &mut self,
        k_space: &DMatrix<Complex<f64>>,
        out_image: &mut DMatrix<Complex<f64>>,
    ) {
        self.execute_in_place(k_space, out_image, true);
    }

    /// Computes the $1 / (R \cdot C)$-normalized 2D inverse DFT into `out_image` without heap allocation.
    #[verified_engine::verified]
    pub fn reconstruct_normalized_2d_into(
        &mut self,
        k_space: &DMatrix<Complex<f64>>,
        out_image: &mut DMatrix<Complex<f64>>,
    ) {
        self.execute_in_place(k_space, out_image, true);
        let total = self.rows * self.cols;
        if total > 0 {
            scale_complex_slice(out_image.as_mut_slice(), 1.0 / (total as f64));
        }
    }

    /// Fallibly executes a fused zero-allocation 2D forward DFT, frequency-domain mask/spike modulation,
    /// and $1/(R \cdot C)$-scaled inverse 2D DFT.
    #[verified_engine::verified]
    #[allow(clippy::too_many_arguments)]
    pub fn try_filter_kspace_2d_into(
        &mut self,
        density: &DMatrix<Complex<f64>>,
        dft_mask: &[f64],
        dft_spikes: &[Complex<f64>],
        identity_pass: bool,
        out_kspace: &mut [Complex<f64>],
        out_image: &mut DMatrix<Complex<f64>>,
    ) -> Result<(), math_commons::error::MathError> {
        let total = self.rows * self.cols;
        check_mat_shape(density, self.rows, self.cols)?;
        check_mat_shape(out_image, self.rows, self.cols)?;
        check_len(total, dft_mask.len())?;
        check_len(total, dft_spikes.len())?;
        check_len(total, out_kspace.len())?;
        if total == 0 {
            return Ok(());
        }
        if identity_pass {
            self.forward_transposed_into(density, out_kspace);
            out_image.copy_from(density);
            return Ok(());
        }
        out_image.copy_from(density);
        let fwd_col = self.fwd_col_fft.as_ref();
        let fwd_row = self.fwd_row_fft.as_ref();
        let inv_row = self.inv_row_fft.as_ref();
        let inv_col = self.inv_col_fft.as_ref();
        let s_reg = self.scratch;
        let t_reg = self.transposed;
        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(s_reg);
        let transposed = cur.region_mut(t_reg);
        if let Some(fwd_c) = fwd_col {
            fwd_c.process_with_scratch(out_image.as_mut_slice(), scratch);
        }
        transpose_blocked(out_image.as_slice(), transposed, rows, cols);
        if let Some(fwd_r) = fwd_row {
            fwd_r.process_with_scratch(transposed, scratch);
        }
        apply_kspace_modulation(transposed, dft_mask, dft_spikes, out_kspace);
        if let Some(inv_r) = inv_row {
            inv_r.process_with_scratch(transposed, scratch);
        }
        transpose_blocked(transposed, out_image.as_mut_slice(), cols, rows);
        if let Some(inv_c) = inv_col {
            inv_c.process_with_scratch(out_image.as_mut_slice(), scratch);
        }
        scale_complex_slice(out_image.as_mut_slice(), 1.0 / (total as f64));
        debug_assert_eq!(out_kspace.len(), total);
        Ok(())
    }

    /// Executes a fused zero-allocation 2D forward DFT, mask/spike modulation, and inverse 2D DFT; prefer [`Self::try_filter_kspace_2d_into`].
    #[verified_engine::verified]
    #[allow(clippy::too_many_arguments)]
    pub fn filter_kspace_2d_into(
        &mut self,
        density: &DMatrix<Complex<f64>>,
        dft_mask: &[f64],
        dft_spikes: &[Complex<f64>],
        identity_pass: bool,
        out_kspace: &mut [Complex<f64>],
        out_image: &mut DMatrix<Complex<f64>>,
    ) {
        self.try_filter_kspace_2d_into(
            density,
            dft_mask,
            dft_spikes,
            identity_pass,
            out_kspace,
            out_image,
        )
        .expect("filter_kspace_2d_into shape mismatch");
    }

    /// Fallibly transforms `density` in-place along columns, transposes into `out_kspace`, and transforms rows in-place.
    #[verified_engine::verified]
    pub fn try_forward_transposed_in_place(
        &mut self,
        density: &mut DMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) -> Result<(), math_commons::error::MathError> {
        let total = self.rows * self.cols;
        check_mat_shape(density, self.rows, self.cols)?;
        check_len(total, out_kspace.len())?;
        if total == 0 {
            return Ok(());
        }
        let fwd_col = self.fwd_col_fft.as_ref();
        let fwd_row = self.fwd_row_fft.as_ref();
        let (rows, cols) = (self.rows, self.cols);
        let scratch = self.arena.region_slice_mut(self.scratch);
        if let Some(fwd_c) = fwd_col {
            fwd_c.process_with_scratch(density.as_mut_slice(), scratch);
        }
        transpose_blocked(density.as_slice(), out_kspace, rows, cols);
        if let Some(fwd_r) = fwd_row {
            fwd_r.process_with_scratch(out_kspace, scratch);
        }
        debug_assert_eq!(out_kspace.len(), total);
        Ok(())
    }

    /// Transforms `density` in-place along columns, transposes into `out_kspace`, and transforms rows in-place; prefer [`Self::try_forward_transposed_in_place`].
    #[verified_engine::verified]
    pub fn forward_transposed_in_place(
        &mut self,
        density: &mut DMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) {
        self.try_forward_transposed_in_place(density, out_kspace)
            .expect("forward_transposed_in_place shape mismatch");
    }

    fn forward_transposed_into(
        &mut self,
        density: &DMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) {
        let fwd_col = self.fwd_col_fft.as_ref();
        let fwd_row = self.fwd_row_fft.as_ref();
        let s_reg = self.scratch;
        let t_reg = self.transposed;
        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(s_reg);
        let transposed = cur.region_mut(t_reg);
        transposed.copy_from_slice(density.as_slice());
        if let Some(fwd_c) = fwd_col {
            fwd_c.process_with_scratch(transposed, scratch);
        }
        transpose_blocked(transposed, out_kspace, rows, cols);
        if let Some(fwd_r) = fwd_row {
            fwd_r.process_with_scratch(out_kspace, scratch);
        }
    }
}

fn apply_kspace_modulation(
    buf: &mut [Complex<f64>],
    mask: &[f64],
    spikes: &[Complex<f64>],
    out_kspace: &mut [Complex<f64>],
) {
    for (((b, &m), &sp), out) in buf.iter_mut().zip(mask).zip(spikes).zip(out_kspace) {
        let v = *b * m + sp;
        *b = v;
        *out = v;
    }
}

fn scale_complex_slice(slice: &mut [Complex<f64>], scale: f64) {
    for elem in slice {
        *elem *= scale;
    }
}

/// Cache-blocked `8x8` transpose of a column-major `rows x cols` slice into a column-major `cols x rows` slice.
fn transpose_blocked(src: &[Complex<f64>], dst: &mut [Complex<f64>], rows: usize, cols: usize) {
    if rows == 0 || cols == 0 {
        return;
    }
    const TILE: usize = 8;
    let mut r0 = 0;
    for dst_band in dst.chunks_mut(cols * TILE) {
        let r_len = dst_band.len() / cols;
        for (c, src_col) in src.chunks_exact(rows).enumerate() {
            for (&val, dst_row) in src_col[r0..r0 + r_len]
                .iter()
                .zip(dst_band.chunks_exact_mut(cols))
            {
                dst_row[c] = val;
            }
        }
        r0 += r_len;
    }
}

fn shift_2d_columns(
    src: &DMatrix<Complex<f64>>,
    dst: &mut DMatrix<Complex<f64>>,
    shift_r: usize,
    shift_c: usize,
) {
    let rows = src.nrows();
    let cols = src.ncols();
    let split_r = rows - shift_r;
    let src_slice = src.as_slice();
    let dst_slice = dst.as_mut_slice();
    for c in 0..cols {
        let dc = (c + shift_c) % cols;
        let src_col = &src_slice[c * rows..(c + 1) * rows];
        let dst_col = &mut dst_slice[dc * rows..(dc + 1) * rows];
        dst_col[shift_r..].copy_from_slice(&src_col[..split_r]);
        dst_col[..shift_r].copy_from_slice(&src_col[split_r..]);
    }
}

#[inline]
fn check_len(expected: usize, actual: usize) -> Result<(), math_commons::error::MathError> {
    use math_commons::math_kernel::types::Dimension;
    if actual != expected {
        return Err(math_commons::error::MathError::DimensionMismatch {
            expected: Dimension(expected),
            actual: Dimension(actual),
        });
    }
    Ok(())
}

#[inline]
fn check_mat_shape(
    mat: &DMatrix<Complex<f64>>,
    rows: usize,
    cols: usize,
) -> Result<(), math_commons::error::MathError> {
    check_len(rows, mat.nrows())?;
    check_len(cols, mat.ncols())
}

/// Fallibly shifts zero-frequency (DC) k-space component `(0, 0)` to grid center `(R/2, C/2)` without allocation.
#[verified_engine::verified]
pub fn try_fftshift_2d_into(
    src: &DMatrix<Complex<f64>>,
    dst: &mut DMatrix<Complex<f64>>,
) -> Result<(), math_commons::error::MathError> {
    let (rows, cols) = src.shape();
    check_mat_shape(dst, rows, cols)?;
    if rows > 0 && cols > 0 {
        shift_2d_columns(src, dst, rows / 2, cols / 2);
    }
    Ok(())
}

/// Shifts zero-frequency (DC) k-space component `(0, 0)` to grid center `(R/2, C/2)`; prefer [`try_fftshift_2d_into`].
#[verified_engine::verified]
pub fn fftshift_2d_into(src: &DMatrix<Complex<f64>>, dst: &mut DMatrix<Complex<f64>>) {
    try_fftshift_2d_into(src, dst).expect("fftshift_2d_into shape mismatch");
}

/// Fallibly inverse-shifts centered k-space `(R/2, C/2)` back to standard DFT layout `(0, 0)` without allocation.
#[verified_engine::verified]
pub fn try_ifftshift_2d_into(
    src: &DMatrix<Complex<f64>>,
    dst: &mut DMatrix<Complex<f64>>,
) -> Result<(), math_commons::error::MathError> {
    let (rows, cols) = src.shape();
    check_mat_shape(dst, rows, cols)?;
    if rows > 0 && cols > 0 {
        shift_2d_columns(src, dst, rows - (rows / 2), cols - (cols / 2));
    }
    Ok(())
}

/// Inverse-shifts centered k-space `(R/2, C/2)` back to standard DFT layout `(0, 0)`; prefer [`try_ifftshift_2d_into`].
#[verified_engine::verified]
pub fn ifftshift_2d_into(src: &DMatrix<Complex<f64>>, dst: &mut DMatrix<Complex<f64>>) {
    try_ifftshift_2d_into(src, dst).expect("ifftshift_2d_into shape mismatch");
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn separable_transform(matrix: &DMatrix<Complex<f64>>, inverse: bool) -> DMatrix<Complex<f64>> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();
    let mut out = DMatrix::zeros(rows, cols);
    if rows == 0 || cols == 0 {
        return out;
    }
    let mut workspace = Fft2dWorkspace::new(rows, cols);
    workspace.execute_in_place(matrix, &mut out, inverse);
    out
}

/// Simulates the raw signal $S(k)$ measured from a 2D slice of spin density via transposed
/// unit-stride 1D FFT passes ($O(R \cdot C \log(R \cdot C))$):
/// $S(k_x, k_y) = \sum_{x,y} \rho(x,y) e^{-i 2\pi (k_x x / R + k_y y / C)}$.
#[verified_engine::verified]
pub fn simulate_signal_2d(density: &DMatrix<Complex<f64>>) -> DMatrix<Complex<f64>> {
    separable_transform(density, false)
}

/// Performs an unnormalized 2D Inverse Discrete Fourier Transform (IDFT) via transposed
/// unit-stride 1D IFFT passes ($O(R \cdot C \log(R \cdot C))$):
/// $\rho(x,y) = \sum_{k_x, k_y} S(k_x, k_y) e^{+i 2\pi (k_x x / R + k_y y / C)}$.
#[verified_engine::verified]
pub fn inverse_dft_2d(k_space: &DMatrix<Complex<f64>>) -> DMatrix<Complex<f64>> {
    separable_transform(k_space, true)
}
