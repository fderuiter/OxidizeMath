//! Static 64D 53-bit base-2 Niederreiter `GF(2)` generator tables (`3.2 KiB` `.rodata`).
//!
//! Implements Bratley, Fox & Niederreiter (1992), ACM TOMS 18(2), 195–213 using the first 64
//! monic irreducible polynomials over $\mathbb{F}_2\[x\]$ (degrees $1 \le e_j \le 8$).
// [cite:clinical_trials_statistics]
#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]

/// Maximum dimension supported by [`super::NiederreiterView`] (`64`).
pub const MAX_NIEDERREITER_DIM: usize = 64;
/// Number of IEEE-754 `f64` significand bits generated per Niederreiter coordinate (`53`).
pub const NIEDERREITER_BITS: usize = 53;
const FAST_COLS: usize = 6;
const MAX_V_LEN: usize = NIEDERREITER_BITS + 10;
const MASK_53: u64 = (1_u64 << NIEDERREITER_BITS) - 1;

/// First 64 monic irreducible polynomials over $\mathbb{F}_2\[x\]$ ordered by non-decreasing degree (`128` bytes).
static NIEDERREITER_IRRED_GF2: [u16; MAX_NIEDERREITER_DIM] = [
    2, 3, 7, 11, 13, 19, 25, 31, 37, 41, 47, 55, 59, 61, 67, 73, 87, 91, 97, 103, 109, 115, 117,
    131, 137, 143, 145, 157, 167, 171, 185, 191, 193, 203, 211, 213, 229, 239, 241, 247, 253, 283,
    285, 299, 301, 313, 319, 333, 351, 355, 357, 361, 369, 375, 379, 391, 395, 397, 415, 419, 425,
    433, 445, 451,
];

const fn poly_degree(poly: u16) -> usize {
    (15 - poly.leading_zeros()) as usize
}

const fn gf2_poly_mul_u64(mut a: u64, mut b: u64) -> u64 {
    let mut prod = 0_u64;
    while b != 0 {
        if (b & 1) != 0 {
            prod ^= a;
        }
        a <<= 1;
        b >>= 1;
    }
    prod
}

const fn compute_niederreiter_gray_53(dim: usize, gray: u64) -> u64 {
    assert!(dim < MAX_NIEDERREITER_DIM);
    let gray_53 = gray & MASK_53;
    if gray_53 == 0 {
        return 0;
    }
    if dim == 0 {
        return (gray_53 << (64 - NIEDERREITER_BITS)).reverse_bits();
    }
    let max_col = (63 - gray_53.leading_zeros()) as usize;
    let irred = NIEDERREITER_IRRED_GF2[dim] as u64;
    let e = poly_degree(NIEDERREITER_IRRED_GF2[dim]);
    let mut px_q = 1_u64;
    let mut row = 0_usize;
    let mut out_word = 0_u64;

    while row < NIEDERREITER_BITS {
        px_q = gf2_poly_mul_u64(px_q, irred);
        let m = row + e;
        let poly_mask = px_q & ((1_u64 << m) - 1);
        let mut v_bits = 1_u64 << (m - 1);
        let max_needed = if max_col + e < MAX_V_LEN {
            max_col + e
        } else {
            MAX_V_LEN
        };
        let mut r = m;
        while r < max_needed {
            let parity = (((v_bits >> (r - m)) & poly_mask).count_ones() & 1) as u64;
            v_bits |= parity << r;
            r += 1;
        }
        let mut u = 0_usize;
        while u < e && (row + u) < NIEDERREITER_BITS {
            if (((v_bits >> u) & gray_53).count_ones() & 1) != 0 {
                out_word |= 1_u64 << (NIEDERREITER_BITS - 1 - (row + u));
            }
            u += 1;
        }
        row += e;
    }
    out_word
}

const fn compute_niederreiter_col_slow(dim: usize, col: usize) -> u64 {
    if col >= NIEDERREITER_BITS {
        0
    } else {
        compute_niederreiter_gray_53(dim, 1_u64 << col)
    }
}

const fn build_fast_gens() -> [[u64; FAST_COLS]; MAX_NIEDERREITER_DIM] {
    let mut table = [[0_u64; FAST_COLS]; MAX_NIEDERREITER_DIM];
    let mut d = 0;
    while d < MAX_NIEDERREITER_DIM {
        let mut c = 0;
        while c < FAST_COLS {
            table[d][c] = compute_niederreiter_col_slow(d, c);
            c += 1;
        }
        d += 1;
    }
    table
}

/// Static precomputed 53-bit generator columns for the 6 hottest Gray-code bits (`3,072` bytes).
static NIEDERREITER_FAST_GENS_53: [[u64; FAST_COLS]; MAX_NIEDERREITER_DIM] = build_fast_gens();

/// Evaluates the 53-bit matrix-vector product $C^{(\text{dim})} \cdot \text{gray} \pmod 2$
/// using `FAST_COLS` table lookups for small Gray words and fused `u64` row dot products otherwise.
#[inline]
#[must_use]
pub(crate) fn niederreiter_mul_gray_53(dim: usize, gray: u64) -> u64 {
    debug_assert!(dim < MAX_NIEDERREITER_DIM);
    let gray_53 = gray & MASK_53;
    if gray_53 < (1_u64 << FAST_COLS) {
        let mut raw = 0_u64;
        let mut bits = gray_53;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            raw ^= NIEDERREITER_FAST_GENS_53[dim][bit];
            bits &= bits - 1;
        }
        raw
    } else {
        compute_niederreiter_gray_53(dim, gray_53)
    }
}

/// Returns the 53-bit base-2 Niederreiter generator column $C^{(\text{dim})}_{\cdot, \text{bit}}$.
#[inline]
#[must_use]
pub fn niederreiter_generator_53(dim: usize, bit: usize) -> u64 {
    debug_assert!(dim < MAX_NIEDERREITER_DIM);
    if bit < FAST_COLS {
        NIEDERREITER_FAST_GENS_53[dim][bit]
    } else if bit < NIEDERREITER_BITS {
        compute_niederreiter_col_slow(dim, bit)
    } else {
        0
    }
}

/// Returns total static `.rodata` bytes occupied by the 64D Niederreiter tables.
#[inline]
#[must_use]
pub fn niederreiter_static_bytes() -> usize {
    core::mem::size_of_val(&NIEDERREITER_IRRED_GF2)
        + core::mem::size_of_val(&NIEDERREITER_FAST_GENS_53)
}
