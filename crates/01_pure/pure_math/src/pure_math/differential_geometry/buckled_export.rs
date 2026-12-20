//! Watertight buckled 3D `.stl`, `.ply`, and `.obj` mesh builders with vertex-colored overlays.
// [cite:modular_polynomials_review]

use crate::pure_math::differential_geometry::buckled_flow::SurfaceTopology;
use crate::pure_math::differential_geometry::mesh_export::{
    MeshExportError, clamp_grid_res, extrude_open_patch_wall_shell, extrude_surface_wall_shell,
    periodic_surface_to_manifold_mesh, polar_surface_to_manifold_mesh,
    surface_to_mesh_with_domain_and_thickness,
};
use crate::pure_math::differential_geometry::surface::{ParametricSurface, SurfaceAnalysis};
use engine_linalg::{Point3, Vec3 as Vector3};
use math_commons::math_kernel::colormap::mapped_gradient;
use math_commons::math_kernel::types::{MatrixView, RowCol};
use math_commons::registry::MAX_GRID_SIZE;
use oxidize_core::mesh::{ColoredMesh, Mesh, VertexColor};
use std::f64::consts::{PI, TAU};

/// Parametric surface displaced along its unit normal field by a discrete morphogenesis grid.
pub struct BuckledParametricSurface<'a> {
    base: &'a dyn ParametricSurface,
    topology: SurfaceTopology,
    range_u: (f64, f64),
    range_v: (f64, f64),
    nu: usize,
    nv: usize,
    seam_fwd: &'a [usize],
    displacements: &'a [f64],
    overlay: &'a [f64],
    outward_sign: f64,
    klein_normal_flips: bool,
    north_normal: Vector3<f64>,
    south_normal: Vector3<f64>,
}

/// Grid and field inputs required to construct a [`BuckledParametricSurface`].
pub struct BuckledSurfaceSpec<'a> {
    /// Underlying smooth parametric base surface.
    pub base: &'a dyn ParametricSurface,
    /// Discrete seam topology for interpolation and extrusion.
    pub topology: SurfaceTopology,
    /// Parameter domain along `u`.
    pub range_u: (f64, f64),
    /// Parameter domain along `v`.
    pub range_v: (f64, f64),
    /// Grid samples along `u`.
    pub nu: usize,
    /// Grid samples along `v`.
    pub nv: usize,
    /// Forward seam index map for Klein-bottle topologies.
    pub seam_fwd: &'a [usize],
    /// Precomputed buckling unit normals (`nu * nv`).
    pub buckling_normals: &'a [Vector3<f64>],
    /// Scalar normal displacement field (`nu * nv`).
    pub displacements: &'a [f64],
    /// Scalar overlay field (`nu * nv`) mapped to vertex colors.
    pub overlay: &'a [f64],
}

impl<'a> BuckledParametricSurface<'a> {
    /// Constructs a buckled parametric surface wrapper from precomputed morphogenesis grids.
    #[must_use]
    pub fn new(spec: BuckledSurfaceSpec<'a>) -> Self {
        let (nu, nv) = (spec.nu, spec.nv);
        let probe_i = (nu / 3).max(1).min(nu - 1);
        let probe_j = (nv / 3).max(1).min(nv - 2);
        let (pu, pv) = spec
            .topology
            .uv_at(spec.range_u, spec.range_v, nu, nv, probe_i, probe_j);
        let raw_n = spec.base.unit_normal(pu, pv);
        let normals = MatrixView::new(spec.buckling_normals, nu, nv);
        let stored_n = normals[RowCol::new(probe_i, probe_j)];
        let outward_sign = if raw_n.dot(&stored_n) < 0.0 {
            -1.0
        } else {
            1.0
        };

        let klein_normal_flips = if spec.topology == SurfaceTopology::TwistedKlein {
            let dv = (spec.range_v.1 - spec.range_v.0) / nv.max(1) as f64;
            let pj = (nv / 5).max(1).min(nv - 1);
            let vs = spec.range_v.0 + pj as f64 * dv;
            let ve = spec.range_v.0 + spec.seam_fwd[pj] as f64 * dv;
            spec.base
                .unit_normal(spec.range_u.0, vs)
                .dot(&spec.base.unit_normal(spec.range_u.1, ve))
                < 0.0
        } else {
            false
        };

        let north_normal = normals[RowCol::new(0, 0)];
        let south_normal = normals[RowCol::new(0, nv - 1)];

        Self {
            base: spec.base,
            topology: spec.topology,
            range_u: spec.range_u,
            range_v: spec.range_v,
            nu,
            nv,
            seam_fwd: spec.seam_fwd,
            displacements: spec.displacements,
            overlay: spec.overlay,
            outward_sign,
            klein_normal_flips,
            north_normal,
            south_normal,
        }
    }

    fn sample_grid_field(&self, field: &[f64], i_ext: usize, j_ext: usize) -> f64 {
        let (nu, nv) = (self.nu, self.nv);
        let view = MatrixView::new(field, nu, nv);
        match self.topology {
            SurfaceTopology::PeriodicTorus => view[RowCol::new(i_ext % nu, j_ext % nv)],
            SurfaceTopology::TwistedKlein => {
                let wj = j_ext % nv;
                if i_ext >= nu {
                    view[RowCol::new(i_ext % nu, self.seam_fwd[wj])]
                } else {
                    view[RowCol::new(i_ext, wj)]
                }
            }
            SurfaceTopology::PolarSphere => {
                let cj = j_ext.min(nv - 1);
                if cj == 0 || cj + 1 == nv {
                    view[RowCol::new(0, cj)]
                } else {
                    view[RowCol::new(i_ext % nu, cj)]
                }
            }
            SurfaceTopology::OpenNeumann => view[RowCol::new(i_ext.min(nu - 1), j_ext.min(nv - 1))],
        }
    }

    /// Bilinearly interpolates a discrete grid scalar field at `(u, v)`.
    #[must_use]
    pub fn interp_scalar(&self, field: &[f64], u: f64, v: f64) -> f64 {
        let u_span = (self.range_u.1 - self.range_u.0).max(1e-9);
        let v_span = (self.range_v.1 - self.range_v.0).max(1e-9);
        let (fu, i0, i1) = match self.topology {
            SurfaceTopology::PeriodicTorus | SurfaceTopology::PolarSphere => {
                let s = ((u - self.range_u.0).rem_euclid(u_span) / u_span) * self.nu as f64;
                let base = (s.floor() as usize) % self.nu;
                (s.fract(), base, base + 1)
            }
            SurfaceTopology::TwistedKlein => {
                let t = ((u - self.range_u.0) / u_span).clamp(0.0, 1.0) * self.nu as f64;
                let base = (t.floor() as usize).min(self.nu - 1);
                let frac = if t >= self.nu as f64 {
                    1.0
                } else {
                    t - base as f64
                };
                (frac, base, base + 1)
            }
            SurfaceTopology::OpenNeumann => {
                let max_i = self.nu.saturating_sub(1).max(1);
                let t = ((u - self.range_u.0) / u_span).clamp(0.0, 1.0) * max_i as f64;
                let base = (t.floor() as usize).min(max_i - 1);
                (t - base as f64, base, base + 1)
            }
        };

        let (fv, j0, j1) = match self.topology {
            SurfaceTopology::PeriodicTorus | SurfaceTopology::TwistedKlein => {
                let s = ((v - self.range_v.0).rem_euclid(v_span) / v_span) * self.nv as f64;
                let base = (s.floor() as usize) % self.nv;
                (s.fract(), base, base + 1)
            }
            SurfaceTopology::PolarSphere | SurfaceTopology::OpenNeumann => {
                let max_j = self.nv.saturating_sub(1).max(1);
                let t = ((v - self.range_v.0) / v_span).clamp(0.0, 1.0) * max_j as f64;
                let base = (t.floor() as usize).min(max_j - 1);
                (t - base as f64, base, base + 1)
            }
        };

        let v00 = self.sample_grid_field(field, i0, j0);
        let v10 = self.sample_grid_field(field, i1, j0);
        let v01 = self.sample_grid_field(field, i0, j1);
        let v11 = self.sample_grid_field(field, i1, j1);
        let a = v00 + fu * (v10 - v00);
        let b = v01 + fu * (v11 - v01);
        a + fv * (b - a)
    }

    fn buckle_normal_at(&self, u: f64, v: f64) -> Vector3<f64> {
        if self.topology == SurfaceTopology::PolarSphere {
            if (v - self.range_v.0).abs() <= 1e-6 {
                return self.north_normal;
            }
            if (v - self.range_v.1).abs() <= 1e-6 {
                return self.south_normal;
            }
        }
        let raw = self.base.unit_normal(u, v);
        let clean = if raw.x.is_finite() && raw.y.is_finite() && raw.z.is_finite() {
            raw * self.outward_sign
        } else {
            Vector3::z()
        };
        if self.klein_normal_flips {
            let u_span = (self.range_u.1 - self.range_u.0).max(1e-9);
            let phase = PI * ((u - self.range_u.0) / u_span).clamp(0.0, 1.0);
            clean * phase.cos()
        } else {
            clean
        }
    }
}

impl ParametricSurface for BuckledParametricSurface<'_> {
    fn position(&self, u: f64, v: f64) -> Point3<f64> {
        let base_pt = self.base.position(u, v);
        let disp = self.interp_scalar(self.displacements, u, v);
        if disp.abs() <= 1e-14 {
            return base_pt;
        }
        base_pt + self.buckle_normal_at(u, v) * disp
    }
}

/// Maps a slice of scalar overlay samples onto sRGB [`VertexColor`] values via `mapped_gradient`.
#[must_use]
pub fn map_scalars_to_vertex_colors(values: &[f64]) -> Vec<VertexColor> {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        min_v = 0.0;
        max_v = 1.0;
    }
    let span = max_v - min_v;
    values
        .iter()
        .map(|&v| {
            let rgb = if !v.is_finite() || span.abs() < 1e-10 {
                mapped_gradient(0.5, 0.0, 1.0)
            } else {
                mapped_gradient(v, min_v, max_v)
            };
            VertexColor::new(rgb[0], rgb[1], rgb[2])
        })
        .collect()
}

/// Builds a watertight uncolored [`Mesh`] for a [`BuckledParametricSurface`].
pub fn build_buckled_mesh(
    surf: &BuckledParametricSurface<'_>,
    u_resolution: usize,
    v_resolution: usize,
    wall_thickness: f64,
) -> Result<Mesh, MeshExportError> {
    let (u_dom, v_dom) = match surf.topology {
        SurfaceTopology::PolarSphere
        | SurfaceTopology::PeriodicTorus
        | SurfaceTopology::TwistedKlein => ((0.0, TAU), (0.0, TAU)),
        SurfaceTopology::OpenNeumann => (surf.range_u, surf.range_v),
    };
    surface_to_mesh_with_domain_and_thickness(
        surf,
        u_dom,
        v_dom,
        clamp_grid_res(u_resolution),
        clamp_grid_res(v_resolution),
        wall_thickness,
    )
}

/// Builds a watertight vertex-colored [`ColoredMesh`] for a [`BuckledParametricSurface`].
pub fn build_buckled_colored_mesh(
    surf: &BuckledParametricSurface<'_>,
    u_resolution: usize,
    v_resolution: usize,
    wall_thickness: f64,
) -> Result<ColoredMesh, MeshExportError> {
    let nu = clamp_grid_res(u_resolution);
    let nv = clamp_grid_res(v_resolution);
    match surf.topology {
        SurfaceTopology::PolarSphere => build_polar_colored(surf, nu, nv),
        SurfaceTopology::PeriodicTorus => build_periodic_colored(surf, nu, nv),
        SurfaceTopology::TwistedKlein => build_klein_colored(surf, nu, nv, wall_thickness),
        SurfaceTopology::OpenNeumann => {
            build_open_colored(surf, surf.range_u, surf.range_v, nu, nv, wall_thickness)
        }
    }
}

fn build_polar_colored(
    surf: &BuckledParametricSurface<'_>,
    nu: usize,
    nv: usize,
) -> Result<ColoredMesh, MeshExportError> {
    let mesh = polar_surface_to_manifold_mesh(surf, nu, nv)?;
    let mut vals = Vec::with_capacity(mesh.vertices.len());
    vals.push(surf.interp_scalar(surf.overlay, 0.0, 0.0));
    vals.push(surf.interp_scalar(surf.overlay, 0.0, PI));
    for j in 1..nv {
        let v = PI * (j as f64 / nv as f64);
        for i in 0..nu {
            let u = TAU * (i as f64 / nu as f64);
            vals.push(surf.interp_scalar(surf.overlay, u, v));
        }
    }
    Ok(ColoredMesh::new(mesh, map_scalars_to_vertex_colors(&vals)))
}

fn build_periodic_colored(
    surf: &BuckledParametricSurface<'_>,
    nu: usize,
    nv: usize,
) -> Result<ColoredMesh, MeshExportError> {
    let mesh = periodic_surface_to_manifold_mesh(surf, nu, nv)?;
    let mut vals = Vec::with_capacity(nu * nv);
    for i in 0..nu {
        let u = TAU * (i as f64 / nu as f64);
        for j in 0..nv {
            let v = TAU * (j as f64 / nv as f64);
            vals.push(surf.interp_scalar(surf.overlay, u, v));
        }
    }
    Ok(ColoredMesh::new(mesh, map_scalars_to_vertex_colors(&vals)))
}

fn build_klein_colored(
    surf: &BuckledParametricSurface<'_>,
    nu: usize,
    nv: usize,
    thickness: f64,
) -> Result<ColoredMesh, MeshExportError> {
    let even_nv = if nv.is_multiple_of(2) {
        nv
    } else {
        (nv + 1).min(MAX_GRID_SIZE)
    };
    let mesh = extrude_surface_wall_shell(surf, nu, even_nv, thickness)?;
    let mut sheet = Vec::with_capacity(nu * even_nv);
    for i in 0..nu {
        let u = TAU * (i as f64 / nu as f64);
        for j in 0..even_nv {
            let v = TAU * (j as f64 / even_nv as f64);
            sheet.push(surf.interp_scalar(surf.overlay, u, v));
        }
    }
    let mut all = Vec::with_capacity(2 * sheet.len());
    all.extend_from_slice(&sheet);
    all.extend_from_slice(&sheet);
    Ok(ColoredMesh::new(mesh, map_scalars_to_vertex_colors(&all)))
}

fn build_open_colored(
    surf: &BuckledParametricSurface<'_>,
    u_range: (f64, f64),
    v_range: (f64, f64),
    nu: usize,
    nv: usize,
    thickness: f64,
) -> Result<ColoredMesh, MeshExportError> {
    let mesh = extrude_open_patch_wall_shell(surf, u_range, v_range, nu, nv, thickness)?;
    let mut sheet = Vec::with_capacity((nu + 1) * (nv + 1));
    for i in 0..=nu {
        let u = u_range.0 + (u_range.1 - u_range.0) * (i as f64 / nu as f64);
        for j in 0..=nv {
            let v = v_range.0 + (v_range.1 - v_range.0) * (j as f64 / nv as f64);
            sheet.push(surf.interp_scalar(surf.overlay, u, v));
        }
    }
    let mut all = Vec::with_capacity(2 * sheet.len());
    all.extend_from_slice(&sheet);
    all.extend_from_slice(&sheet);
    Ok(ColoredMesh::new(mesh, map_scalars_to_vertex_colors(&all)))
}
