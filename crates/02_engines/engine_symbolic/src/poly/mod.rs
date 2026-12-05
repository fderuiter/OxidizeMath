// [cite:engine_symbolic]
//! Zero-allocation `#![no_std]` univariate polynomial algebra over [`math_memory::SolverWorkspace`].

pub mod gcd;
pub mod resultant;
pub mod sturm;
pub mod univariate;
pub mod yun;

pub use gcd::{poly_extended_gcd_into, poly_gcd_into, poly_gcd_workspace_bytes};
pub use resultant::{poly_discriminant, poly_resultant, resultant_workspace_bytes};
pub use sturm::{RootInterval, isolate_real_roots_into, sturm_root_count, sturm_workspace_bytes};
pub use univariate::{
    poly_degree, poly_derivative_into, poly_div_rem_into, poly_effective_len, poly_eval_horner,
    poly_make_monic, poly_max_norm,
};
pub use yun::{SquareFreeFactor, yun_square_free_into, yun_workspace_bytes};
