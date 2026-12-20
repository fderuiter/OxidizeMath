// [cite:modular_polynomials_review]
//! Thin GUI shim delegating watertight buckled 3D mesh builders to
//! `oxidizemath::pure_math::differential_geometry::buckled_export`.

use super::solver::MorphogenesisSurfaceEngine;
use super::{SurfaceMorphogenesisTool, SurfaceOverlayMode};
use crate::oxidize_core::mesh::{ColoredMesh, Mesh};
use oxidizemath::pure_math::differential_geometry::buckled_export::{
    build_buckled_colored_mesh, build_buckled_mesh, BuckledParametricSurface, BuckledSurfaceSpec,
};
use oxidizemath::pure_math::differential_geometry::surface::ParametricSurface;

#[cfg(test)]
pub(super) use oxidizemath::pure_math::differential_geometry::buckled_export::map_scalars_to_vertex_colors;

#[oxidizemath::verified_engine::verified]
fn make_buckled_surface<'a>(
    base: &'a dyn ParametricSurface,
    eng: &'a MorphogenesisSurfaceEngine,
    mode: SurfaceOverlayMode,
) -> BuckledParametricSurface<'a> {
    BuckledParametricSurface::new(BuckledSurfaceSpec {
        base,
        topology: eng.topology,
        range_u: eng.range_u,
        range_v: eng.range_v,
        nu: eng.nu,
        nv: eng.nv,
        seam_fwd: eng.flow.seam_forward_map(),
        buckling_normals: eng.flow.buckling_normals(),
        displacements: eng.flow.displacements(),
        overlay: eng.overlay_field(mode),
    })
}

impl SurfaceMorphogenesisTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub(super) fn build_buckled_mesh_3d(&self) -> Result<Mesh, String> {
        let base = self.create_base_surface();
        let fallback_eng;
        let eng = if let Some(existing) = self.engine.as_ref() {
            existing
        } else {
            fallback_eng = MorphogenesisSurfaceEngine::build(self);
            &fallback_eng
        };
        let buckled = make_buckled_surface(base.as_ref(), eng, self.overlay_mode);
        build_buckled_mesh(
            &buckled,
            self.u_resolution,
            self.v_resolution,
            self.wall_thickness,
        )
        .map_err(|e| e.to_string())
    }

    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    pub(super) fn build_buckled_colored_mesh_3d(&self) -> Result<ColoredMesh, String> {
        let base = self.create_base_surface();
        let fallback_eng;
        let eng = if let Some(existing) = self.engine.as_ref() {
            existing
        } else {
            fallback_eng = MorphogenesisSurfaceEngine::build(self);
            &fallback_eng
        };
        let buckled = make_buckled_surface(base.as_ref(), eng, self.overlay_mode);
        build_buckled_colored_mesh(
            &buckled,
            self.u_resolution,
            self.v_resolution,
            self.wall_thickness,
        )
        .map_err(|e| e.to_string())
    }
}
