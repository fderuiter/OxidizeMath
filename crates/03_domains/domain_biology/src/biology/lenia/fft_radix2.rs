//! Stack-buffered `32x32` and `64x64` radix-2 butterfly and Hermitian 2-row real 2D
//! convolution helpers for [`super::fft_probe`].

use super::fft_probe::{PROBE_CELLS, PROBE_CELLS_64, PROBE_SIDE, PROBE_SIDE_64};
use engine_spectral::try_fft_radix2_raw_inplace;
use math_commons::math_kernel::types::flatten_2d_index;
use math_scalars::Complex;

pub(super) const HERMITIAN_COLS: usize = PROBE_SIDE / 2 + 1;
pub(super) const HERMITIAN_CELLS: usize = HERMITIAN_COLS * PROBE_SIDE;
pub(super) const HERMITIAN_COLS_64: usize = PROBE_SIDE_64 / 2 + 1;
pub(super) const HERMITIAN_CELLS_64: usize = HERMITIAN_COLS_64 * PROBE_SIDE_64;

#[inline]
pub(super) fn fft_1d_in_place(row: &mut [Complex<f64>], inverse: bool) {
    let _ = try_fft_radix2_raw_inplace(row, inverse, false);
}

#[inline]
fn transpose_square<const SIDE: usize, const CELLS: usize>(grid: &mut [Complex<f64>; CELLS]) {
    let mut view = math_scalars::Grid2DViewMut::new(grid, SIDE, SIDE);
    let mut y = 0usize;
    while y < SIDE {
        let mut x = y + 1;
        while x < SIDE {
            view.swap(
                math_scalars::GridXY::new(x, y),
                math_scalars::GridXY::new(y, x),
            );
            x += 1;
        }
        y += 1;
    }
}

#[inline]
pub(super) fn fft_2d_in_place<const SIDE: usize, const CELLS: usize>(
    grid: &mut [Complex<f64>; CELLS],
    inverse: bool,
) {
    let mut r = 0usize;
    while r < SIDE {
        let start = r * SIDE;
        fft_1d_in_place(&mut grid[start..start + SIDE], inverse);
        r += 1;
    }
    transpose_square::<SIDE, CELLS>(grid);
    let mut c = 0usize;
    while c < SIDE {
        let start = c * SIDE;
        fft_1d_in_place(&mut grid[start..start + SIDE], inverse);
        c += 1;
    }
    transpose_square::<SIDE, CELLS>(grid);
}

#[inline]
pub(super) fn fft_2d_32_in_place(grid: &mut [Complex<f64>; PROBE_CELLS], inverse: bool) {
    fft_2d_in_place::<PROBE_SIDE, PROBE_CELLS>(grid, inverse);
}

#[inline]
pub(super) fn fft_2d_64_in_place(grid: &mut [Complex<f64>; PROBE_CELLS_64], inverse: bool) {
    fft_2d_in_place::<PROBE_SIDE_64, PROBE_CELLS_64>(grid, inverse);
}

#[verified_engine::verified]
pub(super) fn convolve_real_hermitian<
    const SIDE: usize,
    const CELLS: usize,
    const H_COLS: usize,
    const H_CELLS: usize,
>(
    state: &[f64; CELLS],
    kernel_hat: &[Complex<f64>; CELLS],
    tilde_cols: &mut [Complex<f64>; H_CELLS],
    u_out: &mut [f64; CELLS],
) {
    let mask = SIDE - 1;
    let mut row = [Complex { re: 0.0, im: 0.0 }; SIDE];
    let mut pair = 0usize;
    while pair < SIDE / 2 {
        let r0 = 2 * pair;
        let r1 = r0 + 1;
        let s0 = &state[r0 * SIDE..(r0 + 1) * SIDE];
        let s1 = &state[r1 * SIDE..(r1 + 1) * SIDE];
        let mut x = 0usize;
        while x < SIDE {
            row[x] = Complex {
                re: s0[x],
                im: s1[x],
            };
            x += 1;
        }
        fft_1d_in_place(&mut row, false);
        let mut kx = 0usize;
        while kx < H_COLS {
            let z = row[kx];
            let zc = row[(SIDE - kx) & mask];
            let col_slice = &mut tilde_cols[kx * SIDE..(kx + 1) * SIDE];
            col_slice[r0] = Complex {
                re: 0.5 * (z.re + zc.re),
                im: 0.5 * (z.im - zc.im),
            };
            col_slice[r1] = Complex {
                re: 0.5 * (z.im + zc.im),
                im: -0.5 * (z.re - zc.re),
            };
            kx += 1;
        }
        pair += 1;
    }
    convolve_hermitian_cols_and_unpack::<SIDE, CELLS, H_COLS, H_CELLS>(
        kernel_hat, tilde_cols, &mut row, u_out,
    );
}

#[inline]
fn convolve_hermitian_cols_and_unpack<
    const SIDE: usize,
    const CELLS: usize,
    const H_COLS: usize,
    const H_CELLS: usize,
>(
    kernel_hat: &[Complex<f64>; CELLS],
    tilde_cols: &mut [Complex<f64>; H_CELLS],
    row: &mut [Complex<f64>; SIDE],
    u_out: &mut [f64; CELLS],
) {
    let mut kx = 0usize;
    while kx < H_COLS {
        let col = &mut tilde_cols[kx * SIDE..(kx + 1) * SIDE];
        fft_1d_in_place(col, false);
        let mut ky = 0usize;
        while ky < SIDE {
            let f = col[ky];
            let h = kernel_hat[flatten_2d_index(kx, ky, SIDE)];
            col[ky] = Complex {
                re: f.re * h.re - f.im * h.im,
                im: f.re * h.im + f.im * h.re,
            };
            ky += 1;
        }
        fft_1d_in_place(col, true);
        kx += 1;
    }

    let mut pair = 0usize;
    while pair < SIDE / 2 {
        let r0 = 2 * pair;
        let r1 = r0 + 1;
        let mut k = 0usize;
        while k < H_COLS {
            let col_slice = &tilde_cols[k * SIDE..(k + 1) * SIDE];
            let u0 = col_slice[r0];
            let u1 = col_slice[r1];
            row[k] = Complex {
                re: u0.re - u1.im,
                im: u0.im + u1.re,
            };
            if k > 0 && k < SIDE / 2 {
                row[SIDE - k] = Complex {
                    re: u0.re + u1.im,
                    im: u1.re - u0.im,
                };
            }
            k += 1;
        }
        fft_1d_in_place(row, true);
        let (head, tail) = u_out.split_at_mut(r1 * SIDE);
        let dst0 = &mut head[r0 * SIDE..(r0 + 1) * SIDE];
        let dst1 = &mut tail[..SIDE];
        let mut x = 0usize;
        while x < SIDE {
            dst0[x] = row[x].re;
            dst1[x] = row[x].im;
            x += 1;
        }
        pair += 1;
    }
}
