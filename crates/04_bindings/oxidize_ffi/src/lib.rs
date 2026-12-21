#![doc = include_str!("../README.md")]
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_pde]

/// Zero-allocation stack [`math_diagnostics::DiagnosticVisitor`] filling C diagnostic buffers.
pub mod diagnostics;
/// C99/C++ ABI entrypoints for promoted empirical calibrators and headless export utilities.
pub mod export_calibrators;
mod ffi_safety;
/// C99/C++ ABI CSR graph solver entrypoints (`oxidize_graph_*`).
pub mod graph_solvers;
/// C99/C++ ABI solver entrypoints (`oxidize_linalg_*`, `oxidize_opt_*`, `oxidize_diffeq_*`, `oxidize_pde_*`).
///
/// # Example
///
/// ```rust
/// use oxidize_ffi::{
///     OxidizeDiagnosticBuffer, OxidizeMutSliceF64, OxidizeSliceF64, OxidizeStatus,
///     oxidize_linalg_cholesky_solve_f64,
/// };
///
/// let a = [4.0_f64, 1.0, 1.0, 3.0];
/// let b = [1.0_f64, 2.0];
/// let mut x = [0.0_f64; 2];
/// let mut diag = OxidizeDiagnosticBuffer::default();
/// let status = unsafe {
///     oxidize_linalg_cholesky_solve_f64(
///         OxidizeSliceF64 { ptr: a.as_ptr(), len: a.len() },
///         OxidizeSliceF64 { ptr: b.as_ptr(), len: b.len() },
///         OxidizeMutSliceF64 { ptr: x.as_mut_ptr(), len: x.len() },
///         2,
///         &mut diag,
///     )
/// };
/// assert_eq!(status, OxidizeStatus::Ok);
/// assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-12);
/// ```
pub mod solvers;
/// C ABI `#[repr(C)]` slice views, `#[repr(i32)]` status codes, and diagnostic buffer definitions.
///
/// # Example
///
/// ```rust
/// use oxidize_ffi::{OxidizeDiagnosticBuffer, OxidizeStatus};
///
/// let diag = OxidizeDiagnosticBuffer::default();
/// assert_eq!(diag.status, OxidizeStatus::Ok);
/// assert_eq!(diag.field_count, 0);
/// ```
pub mod types;

pub use diagnostics::{map_error_to_status, populate_boundary_error, populate_diagnostic};
pub use export_calibrators::{
    oxidize_actuarial_mack_chain_ladder_csv, oxidize_audio_synthesize_sine_wav,
    oxidize_battery_calibrate_csv, oxidize_export_escape_csv_field,
};
pub use graph_solvers::{
    oxidize_graph_bipartite_matching, oxidize_graph_brandes_betweenness_f64,
    oxidize_graph_dijkstra_f64, oxidize_graph_dinic_max_flow_f64, oxidize_graph_tarjan_scc,
};
pub use solvers::{
    oxidize_diagnostic_clear, oxidize_diffeq_rk4_linear_f64, oxidize_ffi_version,
    oxidize_linalg_cholesky_solve_f64, oxidize_linalg_lu_solve_f32, oxidize_linalg_lu_solve_f64,
    oxidize_linalg_qr_least_squares_f64, oxidize_opt_fit_model_f64,
    oxidize_pde_crank_nicolson_1d_f64, oxidize_pde_fft_1d_inplace_f64,
};
pub use types::{
    OxidizeBatteryFitResult, OxidizeBoundaryCondition, OxidizeDiagnosticBuffer, OxidizeFitModel,
    OxidizeFitResult, OxidizeLossTriangleResult, OxidizeMutSliceF32, OxidizeMutSliceF64,
    OxidizeMutSliceUsize, OxidizeSliceF32, OxidizeSliceF64, OxidizeSliceUsize, OxidizeStatus,
};

#[cfg(test)]
mod tests;
