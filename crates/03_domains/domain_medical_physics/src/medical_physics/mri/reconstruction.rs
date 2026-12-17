//! Image Reconstruction algorithms and pre-planned zero-allocation 2D FFT workspaces.

use engine_linalg::DenseMatrix;
use engine_spectral::{fft_1d_workspace_bytes, try_fft_1d_raw_inplace};
use math_memory::{ArenaLayout, ArenaRegion, ByteArena, OwnedByteArena};
use math_scalars::Complex;

/// Zero-allocation masked 2D k-space Fourier reconstruction workspace and radial PSNR metrics.
#[path = "reconstruction_kspace.rs"]
pub mod kspace;
pub use kspace::*;

/// Pre-planned 2D Fast Fourier Transform workspace for zero-allocation MRI simulation and reconstruction.
///
/// Pre-allocates reusable [`OwnedByteArena`] scratch storage alongside an intermediate transposed
/// matrix buffer (`cols x rows`) for `engine_spectral` radix-2 and Bluestein 1D FFT passes.
/// Once constructed for `(rows, cols)`, [`Self::simulate_signal_2d_into`],
/// [`Self::inverse_dft_2d_into`], and [`Self::reconstruct_normalized_2d_into`] execute
/// with zero dynamic heap allocations inside `VerifiedEngine::run_verified`.
///
/// # Example
///
/// ```rust
/// # use domain_medical_physics::__doctest_facade as math_explorer;
/// use math_explorer::prelude::DenseMatrix;
/// use math_explorer::num_complex::Complex;
/// use math_explorer::physics::mri::reconstruction::Fft2dWorkspace;
///
/// let mut ws = Fft2dWorkspace::new(16, 16);
/// let density = DenseMatrix::from_element(16, 16, Complex::new(1.0, 0.0));
/// let mut k_space = DenseMatrix::zeros(16, 16);
/// let mut image = DenseMatrix::zeros(16, 16);
///
/// ws.simulate_signal_2d_into(&density, &mut k_space);
/// ws.reconstruct_normalized_2d_into(&k_space, &mut image);
/// assert!((image[(8, 8)].re - 1.0).abs() < 1e-12);
/// ```
pub struct Fft2dWorkspace {
    rows: usize,
    cols: usize,
    arena: OwnedByteArena,
    scratch: ArenaRegion<u8>,
    transposed: ArenaRegion<Complex<f64>>,
}

impl Fft2dWorkspace {
    /// Fallibly creates a pre-allocated 2D FFT workspace for `rows x cols` complex matrices.
    pub fn try_new(rows: usize, cols: usize) -> Result<Self, math_memory::ArenaError> {
        if rows == 0 || cols == 0 {
            return Ok(Self {
                rows,
                cols,
                arena: OwnedByteArena::new(),
                scratch: ArenaRegion::empty(),
                transposed: ArenaRegion::empty(),
            });
        }
        let rc = rows
            .checked_mul(cols)
            .ok_or(math_memory::ArenaError::ArithmeticOverflow)?;
        let row_ws = if cols > 1 {
            fft_1d_workspace_bytes::<f64>(cols)
        } else {
            0
        };
        let col_ws = if rows > 1 {
            fft_1d_workspace_bytes::<f64>(rows)
        } else {
            0
        };
        if row_ws == usize::MAX || col_ws == usize::MAX {
            return Err(math_memory::ArenaError::ArithmeticOverflow);
        }
        let scratch_bytes = row_ws.max(col_ws).saturating_add(128);
        let mut layout = ArenaLayout::new();
        let scratch = layout.reserve::<u8>(scratch_bytes)?;
        let transposed = layout.reserve::<Complex<f64>>(rc)?;
        Ok(Self {
            rows,
            cols,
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
        input: &DenseMatrix<Complex<f64>>,
        output: &mut DenseMatrix<Complex<f64>>,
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

        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(self.scratch);
        let transposed = cur.region_mut(self.transposed);
        transpose_blocked(input.as_slice(), transposed, cols, rows);
        process_batch_1d(transposed, rows, inverse, scratch);
        transpose_blocked(transposed, output.as_mut_slice(), rows, cols);
        process_batch_1d(output.as_mut_slice(), cols, inverse, scratch);
    }

    /// Computes the unnormalized 2D forward DFT $S(k_x, k_y)$ into `out_k_space` without heap allocation.
    #[verified_engine::verified]
    pub fn simulate_signal_2d_into(
        &mut self,
        density: &DenseMatrix<Complex<f64>>,
        out_k_space: &mut DenseMatrix<Complex<f64>>,
    ) {
        self.execute_in_place(density, out_k_space, false);
    }

    /// Computes the unnormalized 2D inverse DFT into `out_image` without heap allocation.
    #[verified_engine::verified]
    pub fn inverse_dft_2d_into(
        &mut self,
        k_space: &DenseMatrix<Complex<f64>>,
        out_image: &mut DenseMatrix<Complex<f64>>,
    ) {
        self.execute_in_place(k_space, out_image, true);
    }

    /// Computes the $1 / (R \cdot C)$-normalized 2D inverse DFT into `out_image` without heap allocation.
    #[verified_engine::verified]
    pub fn reconstruct_normalized_2d_into(
        &mut self,
        k_space: &DenseMatrix<Complex<f64>>,
        out_image: &mut DenseMatrix<Complex<f64>>,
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
        density: &DenseMatrix<Complex<f64>>,
        dft_mask: &[f64],
        dft_spikes: &[Complex<f64>],
        identity_pass: bool,
        out_kspace: &mut [Complex<f64>],
        out_image: &mut DenseMatrix<Complex<f64>>,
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
        let s_reg = self.scratch;
        let t_reg = self.transposed;
        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(s_reg);
        let transposed = cur.region_mut(t_reg);
        transpose_blocked(density.as_slice(), transposed, cols, rows);
        process_batch_1d(transposed, rows, false, scratch);
        transpose_blocked(transposed, out_image.as_mut_slice(), rows, cols);
        process_batch_1d(out_image.as_mut_slice(), cols, false, scratch);
        apply_kspace_modulation(out_image.as_mut_slice(), dft_mask, dft_spikes, out_kspace);
        process_batch_1d(out_image.as_mut_slice(), cols, true, scratch);
        transpose_blocked(out_image.as_slice(), transposed, cols, rows);
        process_batch_1d(transposed, rows, true, scratch);
        transpose_blocked(transposed, out_image.as_mut_slice(), rows, cols);
        scale_complex_slice(out_image.as_mut_slice(), 1.0 / (total as f64));
        debug_assert_eq!(out_kspace.len(), total);
        Ok(())
    }

    /// Executes a fused zero-allocation 2D forward DFT, mask/spike modulation, and inverse 2D DFT; prefer [`Self::try_filter_kspace_2d_into`].
    #[verified_engine::verified]
    #[allow(clippy::too_many_arguments)]
    pub fn filter_kspace_2d_into(
        &mut self,
        density: &DenseMatrix<Complex<f64>>,
        dft_mask: &[f64],
        dft_spikes: &[Complex<f64>],
        identity_pass: bool,
        out_kspace: &mut [Complex<f64>],
        out_image: &mut DenseMatrix<Complex<f64>>,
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
        density: &mut DenseMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) -> Result<(), math_commons::error::MathError> {
        let total = self.rows * self.cols;
        check_mat_shape(density, self.rows, self.cols)?;
        check_len(total, out_kspace.len())?;
        if total == 0 {
            return Ok(());
        }
        let s_reg = self.scratch;
        let t_reg = self.transposed;
        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(s_reg);
        let transposed = cur.region_mut(t_reg);
        transpose_blocked(density.as_slice(), transposed, cols, rows);
        process_batch_1d(transposed, rows, false, scratch);
        transpose_blocked(transposed, out_kspace, rows, cols);
        process_batch_1d(out_kspace, cols, false, scratch);
        debug_assert_eq!(out_kspace.len(), total);
        Ok(())
    }

    /// Transforms `density` in-place along columns, transposes into `out_kspace`, and transforms rows in-place; prefer [`Self::try_forward_transposed_in_place`].
    #[verified_engine::verified]
    pub fn forward_transposed_in_place(
        &mut self,
        density: &mut DenseMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) {
        self.try_forward_transposed_in_place(density, out_kspace)
            .expect("forward_transposed_in_place shape mismatch");
    }

    fn forward_transposed_into(
        &mut self,
        density: &DenseMatrix<Complex<f64>>,
        out_kspace: &mut [Complex<f64>],
    ) {
        let s_reg = self.scratch;
        let t_reg = self.transposed;
        let (rows, cols) = (self.rows, self.cols);
        let mut cur = self.arena.raw_cursor();
        let scratch = cur.region_mut(s_reg);
        let transposed = cur.region_mut(t_reg);
        transpose_blocked(density.as_slice(), transposed, cols, rows);
        process_batch_1d(transposed, rows, false, scratch);
        transpose_blocked(transposed, out_kspace, rows, cols);
        process_batch_1d(out_kspace, cols, false, scratch);
    }
}

#[verified_engine::verified]
fn process_batch_1d(
    buf: &mut [Complex<f64>],
    line_len: usize,
    inverse_unnormalized: bool,
    scratch: &mut [u8],
) {
    if line_len <= 1 {
        return;
    }
    let mut ws = ByteArena::new(scratch);
    for line in buf.chunks_exact_mut(line_len) {
        ws.reset();
        let _ = try_fft_1d_raw_inplace(line, inverse_unnormalized, false, &mut ws);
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
    src: &DenseMatrix<Complex<f64>>,
    dst: &mut DenseMatrix<Complex<f64>>,
    shift_r: usize,
    shift_c: usize,
) {
    let rows = src.nrows();
    let cols = src.ncols();
    let split_c = cols - shift_c;
    let src_slice = src.as_slice();
    let dst_slice = dst.as_mut_slice();
    for r in 0..rows {
        let dr = (r + shift_r) % rows;
        let src_row = &src_slice[r * cols..(r + 1) * cols];
        let dst_row = &mut dst_slice[dr * cols..(dr + 1) * cols];
        dst_row[shift_c..].copy_from_slice(&src_row[..split_c]);
        dst_row[..shift_c].copy_from_slice(&src_row[split_c..]);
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
    mat: &DenseMatrix<Complex<f64>>,
    rows: usize,
    cols: usize,
) -> Result<(), math_commons::error::MathError> {
    check_len(rows, mat.nrows())?;
    check_len(cols, mat.ncols())
}

/// Fallibly shifts zero-frequency (DC) k-space component `(0, 0)` to grid center `(R/2, C/2)` without allocation.
#[verified_engine::verified]
pub fn try_fftshift_2d_into(
    src: &DenseMatrix<Complex<f64>>,
    dst: &mut DenseMatrix<Complex<f64>>,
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
pub fn fftshift_2d_into(src: &DenseMatrix<Complex<f64>>, dst: &mut DenseMatrix<Complex<f64>>) {
    try_fftshift_2d_into(src, dst).expect("fftshift_2d_into shape mismatch");
}

/// Fallibly inverse-shifts centered k-space `(R/2, C/2)` back to standard DFT layout `(0, 0)` without allocation.
#[verified_engine::verified]
pub fn try_ifftshift_2d_into(
    src: &DenseMatrix<Complex<f64>>,
    dst: &mut DenseMatrix<Complex<f64>>,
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
pub fn ifftshift_2d_into(src: &DenseMatrix<Complex<f64>>, dst: &mut DenseMatrix<Complex<f64>>) {
    try_ifftshift_2d_into(src, dst).expect("ifftshift_2d_into shape mismatch");
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn separable_transform(
    matrix: &DenseMatrix<Complex<f64>>,
    inverse: bool,
) -> DenseMatrix<Complex<f64>> {
    let rows = matrix.nrows();
    let cols = matrix.ncols();
    let mut out = DenseMatrix::zeros(rows, cols);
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
pub fn simulate_signal_2d(density: &DenseMatrix<Complex<f64>>) -> DenseMatrix<Complex<f64>> {
    separable_transform(density, false)
}

/// Performs an unnormalized 2D Inverse Discrete Fourier Transform (IDFT) via transposed
/// unit-stride 1D IFFT passes ($O(R \cdot C \log(R \cdot C))$):
/// $\rho(x,y) = \sum_{k_x, k_y} S(k_x, k_y) e^{+i 2\pi (k_x x / R + k_y y / C)}$.
#[verified_engine::verified]
pub fn inverse_dft_2d(k_space: &DenseMatrix<Complex<f64>>) -> DenseMatrix<Complex<f64>> {
    separable_transform(k_space, true)
}
