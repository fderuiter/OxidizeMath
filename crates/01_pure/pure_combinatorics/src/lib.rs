#![no_std]
#![doc = include_str!("../README.md")]
// [cite:pure_combinatorics]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

/// Slice-backed CSR graph and hypergraph incidence structures and canonical graph families.
pub mod csr;
/// Exact checked binomial, Catalan, Stirling, Bell, and derangement integer sequences.
pub mod enumerative;
/// Stack-allocated `#![no_std]` error types for `pure_combinatorics`.
pub mod error;
/// Truncated ordinary (`ogf_*`) and exponential (`egf_*`) power-series arithmetic.
pub mod generating_functions;
/// Combinatorial ($L = D - A$) and symmetric normalized ($\mathcal{L} = I - D^{-1/2} A D^{-1/2}$) Laplacians.
pub mod laplacian;
/// Finite matroids, Rado-Edmonds greedy optimization, and unweighted two-matroid intersection.
pub mod matroid;
/// Zero-allocation BFS distances, degree/closeness centrality, diameter, and clustering coefficients.
pub mod metrics;
/// Step-bounded 2-coloring Ramsey witness search and Steiner / BIBD combinatorial block designs.
pub mod ramsey_designs;
/// `#![no_std]` cyclic Jacobi symmetric eigensolver, Fiedler connectivity $\lambda_2$, and Cheeger bounds.
pub mod spectral;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod tests_discrete;
#[cfg(test)]
mod tests_spectral;

#[inline]
pub(crate) const fn mat_idx(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}

pub use csr::{
    CsrGraph, CsrHypergraph, build_complete_graph, build_cycle_graph, build_path_graph,
    build_petersen_graph,
};
pub use enumerative::{
    bell_number, binomial, catalan, derangement, stirling_first_signed, stirling_first_unsigned,
    stirling_first_unsigned_row, stirling_second, stirling_second_row,
};
pub use error::{CombResult, CombinatoricsError};
pub use generating_functions::{
    egf_exp_zero_const, egf_mul, ogf_add, ogf_formal_deriv, ogf_formal_integ, ogf_inv, ogf_mul,
    ogf_sub,
};
pub use laplacian::{
    combinatorial_laplacian_csr, combinatorial_laplacian_dense, normalized_laplacian_dense,
};
pub use matroid::{
    BinaryLinearMatroid, GraphicMatroid, LinearMatroid, Matroid, UniformMatroid,
    solve_matroid_greedy, solve_matroid_intersection,
};
pub use metrics::{
    average_clustering_csr, bfs_distances_into, closeness_centrality_into,
    clustering_coefficients_into, degree_centrality_into, diameter_csr,
};
pub use ramsey_designs::{
    AFFINE_PLANE_AG23_BLOCKS, BibdParams, BlockDesign, FANO_PLANE_BLOCKS, RamseyWitnessOutcome,
    affine_plane_sts9, fano_plane_bibd, find_ramsey_coloring, is_ramsey_coloring_valid,
};
pub use spectral::{
    CheegerReport, FiedlerResult, JacobiConfig, exact_conductance, fiedler_algebraic_connectivity,
    solve_symmetric_jacobi, verify_cheeger_bounds,
};
