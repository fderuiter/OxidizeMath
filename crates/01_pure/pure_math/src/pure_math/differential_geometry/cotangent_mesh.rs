//! Discrete Cotangent Laplace-Beltrami Operator in Compressed Sparse Row (CSR) format.
//!
//! Discretizes the intrinsic Riemannian Laplace-Beltrami operator $\Delta_S$ over
//! closed, polar-welded, periodic, and extruded 3D triangle meshes using Meyer et al. (2003)
//! mixed Voronoi vertex areas and cotangent edge weights with `1e-12` denominator guards.
// [cite:freesurfer]

mod delaunay;

use delaunay::assemble_intrinsic_delaunay;
use oxidize_core::mesh::Mesh;

const MAX_STACK_SUBSTEP_VERTS: usize = 4096;
const CFL_SAFETY_LIMIT: f64 = 0.8;

/// Compressed Sparse Row (CSR) discrete cotangent Laplace-Beltrami operator over a 3D triangle mesh.
///
/// Evaluates $(\Delta_S u)_i = \frac{1}{A_i} \sum_{j \in \mathcal{N}(i)} w_{ij} (u_j - u_i)$
/// with zero heap allocations on hot stepping paths.
///
/// Reference: Meyer, Desbrun, Schröder & Barr (2003), DOI: 10.1007/978-3-662-05105-4_2; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Intrinsic Delaunay edge flips (Bobenko & Springborn 2007), mixed Voronoi vertex areas $A_i \ge 10^{-12}$, non-negative CSR weights, and automatic CFL substepping preserve discrete maximum-principle positivity and mass conservation.
///
/// # Domain of Validity
/// Valid on orientable 2-manifold triangle meshes in $\mathbb{R}^3$ with non-degenerate face areas and finite vertex coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct CotangentLaplacian {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    weights: Vec<f64>,
    areas: Vec<f64>,
    inv_areas: Vec<f64>,
    ext_row_ptr: Vec<usize>,
    ext_col_idx: Vec<usize>,
    ext_weights: Vec<f64>,
    ext_inv_areas: Vec<f64>,
    mean_edge_length: f64,
    is_boundary: Vec<bool>,
    has_boundary: bool,
    has_interior: bool,
    max_cfl_rate: f64,
}

impl CotangentLaplacian {
    /// Builds a CSR cotangent Laplace-Beltrami operator from indexed 3D vertex positions and triangles.
    ///
    /// Performs intrinsic Delaunay edge flips on negative-cotangent interior edges, skips degenerate
    /// triangles (`2 * area < 1e-12`), and clamps mixed Voronoi areas to at least `1e-12`.
    #[must_use]
    pub fn from_indexed(positions: &[[f64; 3]], triangles: &[[usize; 3]]) -> Self {
        let assembled = assemble_intrinsic_delaunay(positions, triangles);
        Self {
            row_ptr: assembled.row_ptr,
            col_idx: assembled.col_idx,
            weights: assembled.weights,
            areas: assembled.areas,
            inv_areas: assembled.inv_areas,
            ext_row_ptr: assembled.ext_row_ptr,
            ext_col_idx: assembled.ext_col_idx,
            ext_weights: assembled.ext_weights,
            ext_inv_areas: assembled.ext_inv_areas,
            mean_edge_length: assembled.mean_edge_length,
            is_boundary: assembled.is_boundary,
            has_boundary: assembled.has_boundary,
            has_interior: assembled.has_interior,
            max_cfl_rate: assembled.max_cfl_rate,
        }
    }

    /// Builds a CSR cotangent Laplace-Beltrami operator directly from an indexed [`Mesh`].
    #[must_use]
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let positions: Vec<[f64; 3]> = mesh
            .vertices
            .iter()
            .map(|v| [f64::from(v.x), f64::from(v.y), f64::from(v.z)])
            .collect();
        let triangles: Vec<[usize; 3]> = mesh.indices.as_chunks::<3>().0.to_vec();
        Self::from_indexed(&positions, &triangles)
    }

    /// Number of vertices in the discrete manifold.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn num_vertices(&self) -> usize {
        self.areas.len()
    }

    /// Number of non-zero directed off-diagonal CSR entries.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn nnz(&self) -> usize {
        debug_assert_eq!(self.weights.len(), self.col_idx.len());
        self.weights.len()
    }

    /// Characteristic mean edge length of the mesh (`>= 1e-6`).
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn mean_edge_length(&self) -> f64 {
        debug_assert!(self.mean_edge_length > 0.0);
        self.mean_edge_length
    }

    /// Clamped mixed Voronoi area $A_i \ge 10^{-12}$ associated with vertex `v`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn vertex_area(&self, v: usize) -> f64 {
        debug_assert!(v < self.areas.len());
        self.areas[v]
    }

    /// Slice of clamped mixed Voronoi vertex areas across all vertices.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn vertex_areas(&self) -> &[f64] {
        debug_assert_eq!(self.areas.len(), self.inv_areas.len());
        &self.areas
    }

    /// Inverse mixed Voronoi area $A_i^{-1}$ for vertex `v`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn inv_vertex_area(&self, v: usize) -> f64 {
        debug_assert!(v < self.inv_areas.len());
        self.inv_areas[v]
    }

    /// CSR neighbor vertex indices $\mathcal{N}(v)$ adjacent to `v`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn neighbors(&self, v: usize) -> &[usize] {
        let start = self.row_ptr[v];
        let end = self.row_ptr[v + 1];
        debug_assert!(start <= end && end <= self.col_idx.len());
        &self.col_idx[start..end]
    }

    /// CSR cotangent edge weights $w_{vj}$ aligned with [`Self::neighbors`].
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn row_weights(&self, v: usize) -> &[f64] {
        let start = self.row_ptr[v];
        let end = self.row_ptr[v + 1];
        debug_assert!(start <= end && end <= self.weights.len());
        &self.weights[start..end]
    }

    /// Evaluates $(\Delta_S u)_v$ at a single vertex `v` without heap allocation.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn apply_at(&self, field: &[f64], v: usize) -> f64 {
        debug_assert!(v < field.len());
        let u_v = field[v];
        let start = self.row_ptr[v];
        let end = self.row_ptr[v + 1];
        let mut sum = 0.0;
        for idx in start..end {
            let j = self.col_idx[idx];
            sum += self.weights[idx] * (field[j] - u_v);
        }
        sum * self.inv_areas[v]
    }

    /// Fallible companion to [`apply`](Self::apply).
    #[verified_engine::verified]
    pub fn try_apply(
        &self,
        field: &[f64],
        out: &mut [f64],
    ) -> core::result::Result<(), math_commons::error::MathError> {
        let n = self.num_vertices();
        __ensure_eq_math(&(field.len()), &(n), "apply: equality invariant violated")?;
        __ensure_eq_math(&(out.len()), &(n), "apply: equality invariant violated")?;
        for (v, dst) in out.iter_mut().enumerate().take(n) {
            *dst = self.apply_at(field, v);
        }
        debug_assert_eq!(out.len(), n);
        Ok(())
    }

    /// Evaluates $\Delta_S u$ across all vertices into `out` with zero heap allocations.
    #[verified_engine::verified]
    pub fn apply(&self, field: &[f64], out: &mut [f64]) {
        self.try_apply(field, out)
            .expect("apply preconditions must hold");
    }

    #[verified_engine::verified]
    fn euler_substep(&self, src: &[f64], dst: &mut [f64], scale: f64) {
        for (v, slot) in dst.iter_mut().enumerate().take(self.num_vertices()) {
            *slot = src[v] + scale * self.apply_at(src, v);
        }
    }

    /// Fallible companion to [`step_heat_euler`](Self::step_heat_euler).
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_step_heat_euler(
        &self,
        field: &[f64],
        next: &mut [f64],
        diffusivity: f64,
        dt: f64,
    ) -> core::result::Result<(), math_commons::error::MathError> {
        let n = self.num_vertices();
        __ensure_eq_math(
            &(field.len()),
            &(n),
            "step_heat_euler: equality invariant violated",
        )?;
        __ensure_eq_math(
            &(next.len()),
            &(n),
            "step_heat_euler: equality invariant violated",
        )?;
        let scale = dt * diffusivity;
        if !scale.is_finite() || scale == 0.0 || n == 0 {
            next.copy_from_slice(field);
            return Ok(());
        }
        let cfl = scale.abs() * self.max_cfl_rate;
        if scale < 0.0 || cfl <= CFL_SAFETY_LIMIT {
            self.euler_substep(field, next, scale);
            return Ok(());
        }
        let substeps = ((cfl / CFL_SAFETY_LIMIT).ceil() as usize).clamp(2, 4096);
        let sub_scale = scale / (substeps as f64);
        if n <= MAX_STACK_SUBSTEP_VERTS {
            let mut scratch = [0.0_f64; MAX_STACK_SUBSTEP_VERTS];
            let buf = &mut scratch[..n];
            if substeps.is_multiple_of(2) {
                self.euler_substep(field, buf, sub_scale);
                for _ in 0..((substeps - 2) / 2) {
                    self.euler_substep(buf, next, sub_scale);
                    self.euler_substep(next, buf, sub_scale);
                }
                self.euler_substep(buf, next, sub_scale);
            } else {
                self.euler_substep(field, next, sub_scale);
                for _ in 0..((substeps - 1) / 2) {
                    self.euler_substep(next, buf, sub_scale);
                    self.euler_substep(buf, next, sub_scale);
                }
            }
        } else {
            let mut buf = vec![0.0_f64; n];
            self.euler_substep(field, next, sub_scale);
            for _ in 1..substeps {
                self.euler_substep(next, &mut buf, sub_scale);
                next.copy_from_slice(&buf);
            }
        }
        Ok(())
    }

    /// Advances explicit heat diffusion $u^{k+1} = u^k + \Delta t \, \alpha \, \Delta_S u^k$ into `next`.
    #[verified_engine::verified]
    pub fn step_heat_euler(&self, field: &[f64], next: &mut [f64], diffusivity: f64, dt: f64) {
        self.try_step_heat_euler(field, next, diffusivity, dt)
            .expect("step_heat_euler preconditions must hold");
    }

    #[inline]
    #[verified_engine::verified]
    fn ext_neighbors(&self, v: usize) -> &[usize] {
        let start = self.ext_row_ptr[v];
        let end = self.ext_row_ptr[v + 1];
        debug_assert!(start <= end && end <= self.ext_col_idx.len());
        &self.ext_col_idx[start..end]
    }

    #[verified_engine::verified]
    fn mask_boundary_mean_curvature(&self, out: &mut [f64]) {
        let n = self.num_vertices();
        for v in 0..n {
            if !self.is_boundary[v] {
                continue;
            }
            let (mut sum, mut count) = (0.0, 0_usize);
            for &j in self.ext_neighbors(v) {
                if !self.is_boundary[j] {
                    sum += out[j];
                    count += 1;
                }
            }
            out[v] = if count > 0 { sum / count as f64 } else { -1.0 };
        }
        for v in 0..n {
            if out[v] >= 0.0 {
                continue;
            }
            let (mut sum, mut count) = (0.0, 0_usize);
            for &j in self.ext_neighbors(v) {
                if out[j] >= 0.0 {
                    sum += out[j];
                    count += 1;
                }
            }
            out[v] = if count > 0 { sum / count as f64 } else { 0.0 };
        }
    }

    /// Fallible companion to [`compute_mean_curvature`](Self::compute_mean_curvature).
    #[verified_engine::verified]
    pub fn try_compute_mean_curvature(
        &self,
        positions: &[[f64; 3]],
        out: &mut [f64],
    ) -> core::result::Result<(), math_commons::error::MathError> {
        let n = self.num_vertices();
        __ensure_eq_math(
            &(positions.len()),
            &(n),
            "compute_mean_curvature: equality invariant violated",
        )?;
        __ensure_eq_math(
            &(out.len()),
            &(n),
            "compute_mean_curvature: equality invariant violated",
        )?;
        if self.has_boundary && !self.has_interior {
            out.fill(0.0);
            return Ok(());
        }
        for v in 0..n {
            if self.has_boundary && self.is_boundary[v] {
                out[v] = -1.0;
                continue;
            }
            let p_v = positions[v];
            let start = self.ext_row_ptr[v];
            let end = self.ext_row_ptr[v + 1];
            let (mut lx, mut ly, mut lz) = (0.0, 0.0, 0.0);
            for idx in start..end {
                let p_j = positions[self.ext_col_idx[idx]];
                let w = self.ext_weights[idx];
                lx += w * (p_j[0] - p_v[0]);
                ly += w * (p_j[1] - p_v[1]);
                lz += w * (p_j[2] - p_v[2]);
            }
            let inv_a = self.ext_inv_areas[v];
            let norm = ((lx * inv_a).powi(2) + (ly * inv_a).powi(2) + (lz * inv_a).powi(2)).sqrt();
            out[v] = 0.5 * norm;
        }
        if self.has_boundary {
            self.mask_boundary_mean_curvature(out);
        }
        debug_assert_eq!(out.len(), n);
        Ok(())
    }

    /// Computes unsigned discrete mean curvature $|H|_i = \frac{1}{2} \| (\Delta_S \mathbf{x})_i \|$ into `out`.
    #[verified_engine::verified]
    pub fn compute_mean_curvature(&self, positions: &[[f64; 3]], out: &mut [f64]) {
        self.try_compute_mean_curvature(positions, out)
            .expect("compute_mean_curvature preconditions must hold");
    }
}

#[inline]
fn __ensure_eq_math<A: PartialEq<B> + ?Sized, B: ?Sized>(
    left: &A,
    right: &B,
    reason: &'static str,
) -> core::result::Result<(), math_commons::error::MathError> {
    if left == right {
        Ok(())
    } else {
        Err(math_commons::error::MathError::NumericalError { reason })
    }
}

#[cfg(test)]
mod tests;
