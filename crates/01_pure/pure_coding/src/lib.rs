#![no_std]
#![doc = include_str!("../README.md")]
// [cite:pure_coding]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

/// Cyclic codes over $\mathbb{F}_q\[x\]/(x^N - 1)$ and the perfect Binary Golay $\[23, 12, 7\]_2$ code.
pub mod cyclic;
/// Stack-allocated `#![no_std]` error types for `pure_coding`.
pub mod error;
/// Extension fields $\mathbb{F}_{p^m} \cong \mathbb{F}_p\[x\]/(f(x))$ and binary extension scalars `Gf2m`.
pub mod gf_ext;
/// Slice-backed univariate polynomial arithmetic over any [`FiniteField`].
pub mod gf_poly;
/// Finite field trait [`FiniteField`] and prime field $\mathbb{F}_p$ (`GfPrime<P>`) arithmetic.
pub mod gf_prime;
/// Linear $[n, k, d]_q$ block codes, syndrome decoding, and Hamming $[7, 4, 3]_2$.
pub mod linear_code;
/// Narrow-sense Reed-Solomon encoding and Berlekamp-Massey + Chien + Forney decoding.
pub mod reed_solomon;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod tests_coding;

#[inline]
pub(crate) const fn mat_idx(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}

pub use cyclic::{CyclicCode, Golay23Code};
pub use error::{CodingError, CodingResult};
pub use gf_ext::{Gf2m, Gf4, Gf8, Gf16, Gf256Prim, GfExtElem, GfExtField};
pub use gf_poly::{
    poly_add, poly_degree, poly_div_rem, poly_eval, poly_formal_deriv, poly_gcd, poly_mul,
    poly_sub, poly_trim_len,
};
pub use gf_prime::{F2, F3, F5, F7, FiniteField, GfPrime};
pub use linear_code::{
    Hamming74Code, LinearCode, hamming_distance, hamming_weight, solve_syndrome_decode,
};
pub use reed_solomon::{
    Rs1511Gf16, build_rs_generator, rs_decode_in_place, rs_encode_systematic,
    solve_berlekamp_massey,
};
