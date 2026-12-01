// [cite:pure_combinatorics]
//! Slice-backed Compressed Sparse Row (`CsrGraph`) and hypergraph (`CsrHypergraph`) structures.

use crate::error::{CombResult, CombinatoricsError};

/// Validated zero-allocation Compressed Sparse Row graph over $\{0, \dots, n-1\}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrGraph<'a> {
    num_vertices: usize,
    row_ptr: &'a [usize],
    col_ind: &'a [usize],
}

impl<'a> CsrGraph<'a> {
    /// Validates CSR offset monotonicity and column bounds (`col < num_vertices`).
    pub fn new(
        num_vertices: usize,
        row_ptr: &'a [usize],
        col_ind: &'a [usize],
    ) -> CombResult<Self> {
        if row_ptr.len() != num_vertices + 1 || row_ptr[0] != 0 {
            return Err(CombinatoricsError::InvalidCsrStructure);
        }
        let nnz = row_ptr[num_vertices];
        if nnz > col_ind.len() {
            return Err(CombinatoricsError::InvalidCsrStructure);
        }
        for pair in row_ptr.windows(2) {
            if pair[0] > pair[1] {
                return Err(CombinatoricsError::InvalidCsrStructure);
            }
        }
        for &c in &col_ind[..nnz] {
            if c >= num_vertices {
                return Err(CombinatoricsError::IndexOutOfBounds {
                    index: c,
                    len: num_vertices,
                });
            }
        }
        Ok(Self {
            num_vertices,
            row_ptr,
            col_ind: &col_ind[..nnz],
        })
    }

    /// Number of vertices $n = |V|$.
    #[must_use]
    pub const fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Number of directed CSR entries (`2 |E|` for simple undirected graphs).
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.col_ind.len()
    }

    /// Underlying CSR row pointer slice of length `num_vertices + 1`.
    #[must_use]
    pub const fn row_ptr(&self) -> &'a [usize] {
        self.row_ptr
    }

    /// Underlying CSR column index slice of length `nnz`.
    #[must_use]
    pub const fn col_ind(&self) -> &'a [usize] {
        self.col_ind
    }

    /// Returns the outgoing neighbor slice of vertex `v`.
    pub fn neighbors(&self, v: usize) -> CombResult<&'a [usize]> {
        if v >= self.num_vertices {
            return Err(CombinatoricsError::IndexOutOfBounds {
                index: v,
                len: self.num_vertices,
            });
        }
        Ok(&self.col_ind[self.row_ptr[v]..self.row_ptr[v + 1]])
    }

    /// Returns the degree (out-degree) of vertex `v`.
    pub fn degree(&self, v: usize) -> CombResult<usize> {
        Ok(self.neighbors(v)?.len())
    }

    /// Returns `true` iff directed adjacency `(u, v)` is present.
    pub fn has_edge(&self, u: usize, v: usize) -> CombResult<bool> {
        if v >= self.num_vertices {
            return Err(CombinatoricsError::IndexOutOfBounds {
                index: v,
                len: self.num_vertices,
            });
        }
        Ok(self.neighbors(u)?.contains(&v))
    }

    /// Builds a simple undirected CSR graph (sorted, loop-free, deduplicated) in caller slices.
    pub fn from_undirected_edges(
        num_vertices: usize,
        edges: &[(usize, usize)],
        row_ptr_out: &'a mut [usize],
        col_ind_out: &'a mut [usize],
        cursor_scratch: &mut [usize],
    ) -> CombResult<Self> {
        if row_ptr_out.len() < num_vertices + 1 || cursor_scratch.len() < num_vertices {
            return Err(CombinatoricsError::ScratchCapacityExceeded {
                required: num_vertices + 1,
                available: row_ptr_out.len().min(cursor_scratch.len()),
            });
        }
        cursor_scratch[..num_vertices].fill(0);
        for &(u, v) in edges {
            if u >= num_vertices || v >= num_vertices {
                return Err(CombinatoricsError::IndexOutOfBounds {
                    index: u.max(v),
                    len: num_vertices,
                });
            }
            if u != v {
                cursor_scratch[u] += 1;
                cursor_scratch[v] += 1;
            }
        }
        row_ptr_out[0] = 0;
        for u in 0..num_vertices {
            row_ptr_out[u + 1] = row_ptr_out[u] + cursor_scratch[u];
        }
        let total = row_ptr_out[num_vertices];
        if col_ind_out.len() < total {
            return Err(CombinatoricsError::ScratchCapacityExceeded {
                required: total,
                available: col_ind_out.len(),
            });
        }
        cursor_scratch[..num_vertices].copy_from_slice(&row_ptr_out[..num_vertices]);
        for &(u, v) in edges {
            if u != v {
                col_ind_out[cursor_scratch[u]] = v;
                cursor_scratch[u] += 1;
                col_ind_out[cursor_scratch[v]] = u;
                cursor_scratch[v] += 1;
            }
        }
        let compact = sort_and_dedup_csr_rows(num_vertices, row_ptr_out, col_ind_out);
        Self::new(
            num_vertices,
            &row_ptr_out[..=num_vertices],
            &col_ind_out[..compact],
        )
    }
}

fn sort_and_dedup_csr_rows(
    num_vertices: usize,
    row_ptr: &mut [usize],
    col_ind: &mut [usize],
) -> usize {
    let mut write_pos = 0usize;
    let mut old_start = row_ptr[0];
    for u in 0..num_vertices {
        let old_end = row_ptr[u + 1];
        row_ptr[u] = write_pos;
        let slice = &mut col_ind[old_start..old_end];
        for i in 1..slice.len() {
            let key = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1] > key {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
        }
        let mut prev: Option<usize> = None;
        for idx in old_start..old_end {
            let val = col_ind[idx];
            if prev != Some(val) {
                col_ind[write_pos] = val;
                write_pos += 1;
                prev = Some(val);
            }
        }
        old_start = old_end;
    }
    row_ptr[num_vertices] = write_pos;
    write_pos
}

/// Constructs the undirected path graph $P_n$ on `n` vertices (`2*(n-1)` directed CSR entries).
pub fn build_path_graph<'a>(
    n: usize,
    row_ptr: &'a mut [usize],
    col_ind: &'a mut [usize],
    cursor: &mut [usize],
) -> CombResult<CsrGraph<'a>> {
    if row_ptr.len() < n + 1 || cursor.len() < n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n + 1,
            available: row_ptr.len().min(cursor.len()),
        });
    }
    if n <= 1 {
        row_ptr[..=n].fill(0);
        return CsrGraph::new(n, &row_ptr[..=n], &col_ind[..0]);
    }
    let req = 2 * (n - 1);
    if col_ind.len() < req {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: req,
            available: col_ind.len(),
        });
    }
    let mut pos = 0usize;
    for (u, slot) in row_ptr.iter_mut().enumerate().take(n) {
        *slot = pos;
        if u > 0 {
            col_ind[pos] = u - 1;
            pos += 1;
        }
        if u + 1 < n {
            col_ind[pos] = u + 1;
            pos += 1;
        }
    }
    row_ptr[n] = pos;
    CsrGraph::new(n, &row_ptr[..=n], &col_ind[..pos])
}

/// Constructs the undirected cycle graph $C_n$ ($n \ge 3$) on `n` vertices (`2*n` CSR entries).
pub fn build_cycle_graph<'a>(
    n: usize,
    row_ptr: &'a mut [usize],
    col_ind: &'a mut [usize],
    _cursor: &mut [usize],
) -> CombResult<CsrGraph<'a>> {
    if n < 3 {
        return Err(CombinatoricsError::InsufficientVertices {
            count: n,
            min_required: 3,
        });
    }
    if row_ptr.len() < n + 1 || col_ind.len() < 2 * n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: (n + 1).max(2 * n),
            available: row_ptr.len().min(col_ind.len()),
        });
    }
    for u in 0..n {
        row_ptr[u] = 2 * u;
        let a = (u + n - 1) % n;
        let b = (u + 1) % n;
        col_ind[2 * u] = a.min(b);
        col_ind[2 * u + 1] = a.max(b);
    }
    row_ptr[n] = 2 * n;
    CsrGraph::new(n, &row_ptr[..=n], &col_ind[..2 * n])
}

/// Constructs the complete graph $K_n$ on `n` vertices (`n * (n - 1)` CSR entries).
pub fn build_complete_graph<'a>(
    n: usize,
    row_ptr: &'a mut [usize],
    col_ind: &'a mut [usize],
    _cursor: &mut [usize],
) -> CombResult<CsrGraph<'a>> {
    let nnz = n.saturating_mul(n.saturating_sub(1));
    if row_ptr.len() < n + 1 || col_ind.len() < nnz {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: (n + 1).max(nnz),
            available: row_ptr.len().min(col_ind.len()),
        });
    }
    let mut pos = 0usize;
    for (u, ptr) in row_ptr.iter_mut().take(n).enumerate() {
        *ptr = pos;
        for v in 0..n {
            if u != v {
                col_ind[pos] = v;
                pos += 1;
            }
        }
    }
    row_ptr[n] = pos;
    CsrGraph::new(n, &row_ptr[..=n], &col_ind[..pos])
}

/// Constructs the 3-regular Petersen graph on `10` vertices and `15` undirected edges (`30` CSR entries).
pub fn build_petersen_graph<'a>(
    row_ptr: &'a mut [usize],
    col_ind: &'a mut [usize],
    cursor: &mut [usize],
) -> CombResult<CsrGraph<'a>> {
    const EDGES: [(usize, usize); 15] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (0, 5),
        (1, 6),
        (2, 7),
        (3, 8),
        (4, 9),
        (5, 7),
        (7, 9),
        (9, 6),
        (6, 8),
        (8, 5),
    ];
    CsrGraph::from_undirected_edges(10, &EDGES, row_ptr, col_ind, cursor)
}

/// Slice-backed Compressed Sparse Row hypergraph $\mathcal{H} = (V, \mathcal{E})$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrHypergraph<'a> {
    num_vertices: usize,
    edge_ptr: &'a [usize],
    edge_verts: &'a [usize],
}

impl<'a> CsrHypergraph<'a> {
    /// Validates hyperedge CSR offsets and vertex bounds (`v < num_vertices`).
    pub fn new(
        num_vertices: usize,
        edge_ptr: &'a [usize],
        edge_verts: &'a [usize],
    ) -> CombResult<Self> {
        if edge_ptr.is_empty() || edge_ptr[0] != 0 {
            return Err(CombinatoricsError::InvalidCsrStructure);
        }
        let pins = edge_ptr[edge_ptr.len() - 1];
        if pins > edge_verts.len() {
            return Err(CombinatoricsError::InvalidCsrStructure);
        }
        for pair in edge_ptr.windows(2) {
            if pair[0] > pair[1] {
                return Err(CombinatoricsError::InvalidCsrStructure);
            }
        }
        for &v in &edge_verts[..pins] {
            if v >= num_vertices {
                return Err(CombinatoricsError::IndexOutOfBounds {
                    index: v,
                    len: num_vertices,
                });
            }
        }
        Ok(Self {
            num_vertices,
            edge_ptr,
            edge_verts: &edge_verts[..pins],
        })
    }

    /// Number of vertices $|V|$.
    #[must_use]
    pub const fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Number of hyperedges $|\mathcal{E}|$.
    #[must_use]
    pub const fn num_hyperedges(&self) -> usize {
        self.edge_ptr.len() - 1
    }

    /// Total vertex-hyperedge incidences (pins).
    #[must_use]
    pub const fn num_pins(&self) -> usize {
        self.edge_verts.len()
    }

    /// Returns the vertex slice belonging to hyperedge `e`.
    pub fn hyperedge(&self, e: usize) -> CombResult<&'a [usize]> {
        if e >= self.num_hyperedges() {
            return Err(CombinatoricsError::IndexOutOfBounds {
                index: e,
                len: self.num_hyperedges(),
            });
        }
        Ok(&self.edge_verts[self.edge_ptr[e]..self.edge_ptr[e + 1]])
    }

    /// Computes vertex degrees (number of incident hyperedges per vertex) into `degrees_out`.
    pub fn vertex_degrees_into(&self, degrees_out: &mut [usize]) -> CombResult<()> {
        if degrees_out.len() < self.num_vertices {
            return Err(CombinatoricsError::DimensionMismatch {
                expected: self.num_vertices,
                actual: degrees_out.len(),
            });
        }
        degrees_out[..self.num_vertices].fill(0);
        for &v in self.edge_verts {
            degrees_out[v] += 1;
        }
        Ok(())
    }

    /// Builds the dual (transpose) hypergraph where vertices and hyperedges swap roles.
    pub fn transpose_into<'b>(
        &self,
        vert_ptr_out: &'b mut [usize],
        vert_edges_out: &'b mut [usize],
        cursor_scratch: &mut [usize],
    ) -> CombResult<CsrHypergraph<'b>> {
        let nv = self.num_vertices;
        let pins = self.num_pins();
        if vert_ptr_out.len() < nv + 1 || cursor_scratch.len() < nv || vert_edges_out.len() < pins {
            return Err(CombinatoricsError::ScratchCapacityExceeded {
                required: (nv + 1).max(pins),
                available: vert_ptr_out.len().min(vert_edges_out.len()),
            });
        }
        self.vertex_degrees_into(&mut cursor_scratch[..nv])?;
        vert_ptr_out[0] = 0;
        for v in 0..nv {
            vert_ptr_out[v + 1] = vert_ptr_out[v] + cursor_scratch[v];
        }
        cursor_scratch[..nv].copy_from_slice(&vert_ptr_out[..nv]);
        for e in 0..self.num_hyperedges() {
            for &v in &self.edge_verts[self.edge_ptr[e]..self.edge_ptr[e + 1]] {
                vert_edges_out[cursor_scratch[v]] = e;
                cursor_scratch[v] += 1;
            }
        }
        CsrHypergraph::new(
            self.num_hyperedges(),
            &vert_ptr_out[..=nv],
            &vert_edges_out[..pins],
        )
    }
}
