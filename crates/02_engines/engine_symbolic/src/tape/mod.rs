// [cite:engine_symbolic]
//! Flat Wengert reverse-mode automatic differentiation tape over [`math_memory::SolverWorkspace`].

pub mod ops_attention;
pub mod ops_linalg;
mod ops_linalg_pullback;
pub mod ops_render;
pub mod ops_scalar;
pub mod wengert;

pub use wengert::{ReverseTape, TapeCapacity, TapeSlice, TapeVar, tape_workspace_bytes};
