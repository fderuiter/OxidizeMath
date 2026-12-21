// [cite:math_scalars]
//! `#![no_std]` Compressed Sparse Row (CSR) slice validation, degree reductions, and optional `alloc` builders.

#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

pub use crate::csr_views::{CsrStructureView, CsrView};
use crate::traits::RealField;

/// Stack-allocated `#![no_std]` error returned by CSR slice validation helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CsrError {
    /// `row_ptr.len() != nrows + 1` or `col_ind.len() != values.len()`.
    DimensionMismatch,
    /// `row_ptr[0] != 0`, `row_ptr[nrows] != nnz`, or `row_ptr` is not monotonically non-decreasing.
    InvalidRowPtr,
    /// A column index in `col_ind` was `>= ncols`.
    ColumnOutOfBounds {
        /// The offending column index.
        col: usize,
        /// The declared column count.
        ncols: usize,
    },
    /// A non-zero entry value was `NaN` or infinite.
    NonFiniteValue,
}

impl CsrError {
    /// Returns the static type identifier `"CsrError"`.
    #[inline]
    #[must_use]
    pub const fn error_type(&self) -> &'static str {
        "CsrError"
    }

    /// Returns the stable diagnostic error code (`CSR-001`..`CSR-004`).
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::DimensionMismatch => "CSR-001",
            Self::InvalidRowPtr => "CSR-002",
            Self::ColumnOutOfBounds { .. } => "CSR-003",
            Self::NonFiniteValue => "CSR-004",
        }
    }
}

impl fmt::Display for CsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch => {
                write!(f, "CSR row_ptr/col_ind/values slice lengths do not match")
            }
            Self::InvalidRowPtr => {
                write!(
                    f,
                    "CSR row_ptr must start at 0, end at nnz, and be monotonically non-decreasing"
                )
            }
            Self::ColumnOutOfBounds { col, ncols } => {
                write!(
                    f,
                    "CSR column index {col} out of bounds for ncols = {ncols}"
                )
            }
            Self::NonFiniteValue => write!(f, "CSR values contain a non-finite entry"),
        }
    }
}

impl core::error::Error for CsrError {}

impl Diagnostic for CsrError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", self.error_type());
        visitor.record_str("code", self.code());
        visitor.record_display("description", self);
        if let Self::ColumnOutOfBounds { col, ncols } = self {
            visitor.record_usize("col", *col);
            visitor.record_usize("ncols", *ncols);
        }
    }
}

/// Validates unweighted CSR `(row_ptr, col_ind)` slices for a matrix or graph of shape `nrows x ncols`.
#[inline]
pub fn validate_csr_structure(
    nrows: usize,
    ncols: usize,
    row_ptr: &[usize],
    col_ind: &[usize],
) -> Result<(), CsrError> {
    let Some(expected_len) = nrows.checked_add(1) else {
        return Err(CsrError::DimensionMismatch);
    };
    if row_ptr.len() != expected_len {
        return Err(CsrError::DimensionMismatch);
    }
    if row_ptr[0] != 0 || row_ptr[nrows] != col_ind.len() {
        return Err(CsrError::InvalidRowPtr);
    }
    for r in 0..nrows {
        if row_ptr[r] > row_ptr[r + 1] {
            return Err(CsrError::InvalidRowPtr);
        }
    }
    for &col in col_ind {
        if col >= ncols {
            return Err(CsrError::ColumnOutOfBounds { col, ncols });
        }
    }
    Ok(())
}

/// Validates weighted CSR `(row_ptr, col_ind, values)` slices for a matrix or graph of shape `nrows x ncols`.
#[inline]
pub fn validate_csr_slices<T: RealField>(
    nrows: usize,
    ncols: usize,
    row_ptr: &[usize],
    col_ind: &[usize],
    values: &[T],
) -> Result<(), CsrError> {
    if col_ind.len() != values.len() {
        return Err(CsrError::DimensionMismatch);
    }
    validate_csr_structure(nrows, ncols, row_ptr, col_ind)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CsrError::NonFiniteValue);
    }
    Ok(())
}

/// Computes the mean degree across active nodes (nodes with degree `> 0`) from a CSR `row_ptr` slice.
///
/// Returns `0.0` when `nrows == 0`, `row_ptr.len() < nrows + 1`, or every node is isolated.
#[inline]
#[must_use]
pub fn csr_mean_active_degree(nrows: usize, row_ptr: &[usize]) -> f64 {
    let Some(min_len) = nrows.checked_add(1) else {
        return 0.0;
    };
    if nrows == 0 || row_ptr.len() < min_len {
        return 0.0;
    }
    let mut active_nodes = 0usize;
    let mut degree_sum = 0usize;
    for i in 0..nrows {
        let deg = row_ptr[i + 1].saturating_sub(row_ptr[i]);
        if deg > 0 {
            active_nodes += 1;
            degree_sum += deg;
        }
    }
    if active_nodes == 0 {
        0.0
    } else {
        (degree_sum as f64) / (active_nodes as f64)
    }
}

/// Counts undirected edges in a validated CSR adjacency graph (`row_ptr`, `col_ind`),
/// counting symmetric `(u, v)` / `(v, u)` pairs once and unmatched directed arcs once.
#[inline]
#[must_use]
pub fn csr_count_undirected_edges(n_nodes: usize, row_ptr: &[usize], col_ind: &[usize]) -> usize {
    let mut upper = 0usize;
    let mut asymmetric = 0usize;
    for u in 0..n_nodes {
        for &v in &col_ind[row_ptr[u]..row_ptr[u + 1]] {
            if v > u {
                upper += 1;
            } else if v < u && !col_ind[row_ptr[v]..row_ptr[v + 1]].contains(&u) {
                asymmetric += 1;
            }
        }
    }
    upper + asymmetric
}

/// Computes an in-place CSR prefix sum over `row_ptr` (length `n + 1`) and initializes
/// `write_cursor` (length `n`) to each row's starting offset.
#[inline]
pub fn csr_prefix_sum_and_cursors(row_ptr: &mut [usize], write_cursor: &mut [usize]) {
    let n = write_cursor.len().min(row_ptr.len().saturating_sub(1));
    for i in 0..n {
        row_ptr[i + 1] += row_ptr[i];
    }
    write_cursor[..n].copy_from_slice(&row_ptr[..n]);
}

/// Owned Compressed Sparse Row (CSR) weighted graph or matrix (`alloc` feature).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct CsrGraph<T = f64> {
    /// Number of rows / vertices.
    pub nrows: usize,
    /// Number of columns / vertices.
    pub ncols: usize,
    /// Row pointer array of length `nrows + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices of length `nnz`.
    pub col_ind: Vec<usize>,
    /// Edge or matrix weights of length `nnz`.
    pub values: Vec<T>,
    /// Number of unique undirected edges (when constructed from undirected edge lists) or unique entries.
    pub unique_edges: usize,
}

#[cfg(feature = "alloc")]
impl<T> CsrGraph<T> {
    /// Returns a zero-copy weighted [`CsrView`] borrowing this graph's CSR buffers.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> CsrView<'_, T> {
        CsrView::from_validated(
            self.nrows,
            self.ncols,
            &self.row_ptr,
            &self.col_ind,
            &self.values,
        )
    }

    /// Returns a zero-copy unweighted [`CsrStructureView`] borrowing this graph's topology.
    #[inline]
    #[must_use]
    pub fn as_structure_view(&self) -> CsrStructureView<'_> {
        CsrStructureView::from_validated(self.nrows, self.ncols, &self.row_ptr, &self.col_ind)
    }

    /// Returns the number of stored structural non-zeros.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Returns `(col_indices, values)` slices for `row` (`row < self.nrows`).
    #[inline]
    #[must_use]
    pub fn row_entries(&self, row: usize) -> (&[usize], &[T]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_ind[start..end], &self.values[start..end])
    }
}

/// Builds a symmetric undirected CSR graph from weighted edges `(u, v, w)` using last-edge-wins deduplication.
///
/// Out-of-bounds endpoints, self-loops (`u == v`), and non-finite weights are skipped.
#[cfg(feature = "alloc")]
#[must_use]
pub fn build_undirected_csr_last_wins<T: RealField>(
    num_nodes: usize,
    edges: &[(usize, usize, T)],
) -> CsrGraph<T> {
    let mut clean: Vec<(usize, usize, T)> = Vec::with_capacity(edges.len());
    for &(u, v, w) in edges {
        if u >= num_nodes || v >= num_nodes || u == v || !w.is_finite() {
            continue;
        }
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        if let Some(existing) = clean.iter_mut().find(|(ea, eb, _)| *ea == a && *eb == b) {
            existing.2 = w;
        } else {
            clean.push((a, b, w));
        }
    }

    let mut row_ptr = vec![0usize; num_nodes + 1];
    for &(u, v, _) in &clean {
        row_ptr[u + 1] += 1;
        row_ptr[v + 1] += 1;
    }
    let mut cursors = vec![0usize; num_nodes];
    csr_prefix_sum_and_cursors(&mut row_ptr, &mut cursors);

    let total_directed = row_ptr[num_nodes];
    let mut col_ind = vec![0usize; total_directed];
    let mut values = vec![T::ZERO; total_directed];

    for &(u, v, w) in &clean {
        let cu = cursors[u];
        col_ind[cu] = v;
        values[cu] = w;
        cursors[u] = cu + 1;

        let cv = cursors[v];
        col_ind[cv] = u;
        values[cv] = w;
        cursors[v] = cv + 1;
    }

    CsrGraph {
        nrows: num_nodes,
        ncols: num_nodes,
        row_ptr,
        col_ind,
        values,
        unique_edges: clean.len(),
    }
}

/// Sorts and coalesces directed `(row, col, weight)` entries into a CSR graph by summing duplicate weights.
///
/// Out-of-bounds indices and self-loops (`row == col`) are skipped. Non-finite summed weights are
/// replaced with `T::ZERO`, and when `clamp_non_negative` is `true`, negative sums are clamped to `T::ZERO`.
#[cfg(feature = "alloc")]
#[must_use]
pub fn coalesce_directed_csr_sum<T: RealField>(
    num_rows: usize,
    num_cols: usize,
    mut entries: Vec<(usize, usize, T)>,
    clamp_non_negative: bool,
) -> CsrGraph<T> {
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut row_ptr = vec![0usize; num_rows + 1];
    let mut col_ind = Vec::with_capacity(entries.len() / 2);
    let mut values = Vec::with_capacity(entries.len() / 2);

    let mut row_start = 0usize;
    let mut prev_row = usize::MAX;
    for (r, c, w) in entries {
        if r == c || r >= num_rows || c >= num_cols {
            continue;
        }
        if r != prev_row {
            row_start = values.len();
            prev_row = r;
        }
        if values.len() > row_start
            && let Some(&last_c) = col_ind.last()
            && last_c == c
        {
            if let Some(last_w) = values.last_mut() {
                *last_w += w;
            }
        } else {
            col_ind.push(c);
            values.push(w);
            row_ptr[r + 1] += 1;
        }
    }
    for w in &mut values {
        if !w.is_finite() || (clamp_non_negative && *w < T::ZERO) {
            *w = T::ZERO;
        }
    }
    for r in 0..num_rows {
        row_ptr[r + 1] += row_ptr[r];
    }
    let unique_edges = col_ind.len();
    CsrGraph {
        nrows: num_rows,
        ncols: num_cols,
        row_ptr,
        col_ind,
        values,
        unique_edges,
    }
}
