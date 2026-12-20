//! Thin GUI dispatcher delegating 3D manifold mesh discretization to
//! `oxidizemath::pure_math::differential_geometry::manifold_mesh`.

use super::super::custom_surface::CustomSurfaceSandbox;
use super::state::{ManifoldKind, RiemannianStudioConfig, MAX_MANIFOLD_VERTICES};
use oxidizemath::pure_math::differential_geometry::manifold_mesh::{
    build_open_or_klein_manifold, build_periodic_manifold, build_polar_manifold,
};
use oxidizemath::pure_math::differential_geometry::surface::{KleinBottle, Torus};
use std::f64::consts::TAU;

pub use oxidizemath::pure_math::differential_geometry::manifold_mesh::{
    cortical_shell_point_and_thickness, recompute_vertex_normals, ManifoldGeometry,
};

/// Builds the complete [`ManifoldGeometry`] for `cfg` and `sandbox`, respecting `MAX_MANIFOLD_VERTICES`.
#[must_use]
#[oxidizemath::verified_engine::verified]
pub fn build_manifold_geometry(
    cfg: &RiemannianStudioConfig,
    sandbox: &CustomSurfaceSandbox,
) -> ManifoldGeometry {
    let mut nu = cfg.u_res.clamp(8, 62);
    let mut nv = cfg.v_res.clamp(8, 62);
    while (nu + 1) * (nv + 1) > MAX_MANIFOLD_VERTICES && nv > 8 {
        nv -= 1;
        if (nu + 1) * (nv + 1) > MAX_MANIFOLD_VERTICES && nu > 8 {
            nu -= 1;
        }
    }
    match cfg.manifold {
        ManifoldKind::Sphere => build_polar_manifold(nu, nv, false, cfg.sulcal_depth),
        ManifoldKind::FoldedCorticalShell => build_polar_manifold(nu, nv, true, cfg.sulcal_depth),
        ManifoldKind::Torus => {
            let torus = Torus {
                major_radius: 1.65,
                minor_radius: 0.62,
            };
            build_periodic_manifold(&torus, nu, nv)
        }
        ManifoldKind::KleinBottle => {
            let klein = KleinBottle { radius: 1.35 };
            build_open_or_klein_manifold(&klein, ((0.0, TAU), (0.0, TAU)), nu, nv, true)
        }
        ManifoldKind::CustomHeightfield => {
            let surf = sandbox.build_heightfield();
            let domain =
                sandbox.uv_domain_for(super::super::custom_surface::SurfaceType::CustomHeightfield);
            build_open_or_klein_manifold(&surf, domain, nu, nv, false)
        }
        ManifoldKind::CustomParametric => {
            let surf = sandbox.build_parametric();
            let domain =
                sandbox.uv_domain_for(super::super::custom_surface::SurfaceType::CustomParametric);
            build_open_or_klein_manifold(&surf, domain, nu, nv, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math_commons::ast::{parse, CompiledExpr};
    use oxidizemath::pure_math::differential_geometry::surface::CompiledHeightfieldSurface;

    #[test]
    fn test_flat_open_heightfield_patch_has_zero_rim_and_interior_curvature() {
        let expr = parse("0.25 * x - 0.15 * y").expect("parse planar heightfield");
        let compiled = CompiledExpr::compile_with_vars(&expr, &["x", "y"]).expect("compile");
        let flat_plane = CompiledHeightfieldSurface::new(compiled, &[]);
        let geom =
            build_open_or_klein_manifold(&flat_plane, ((-2.0, 2.0), (-2.0, 2.0)), 12, 12, false);
        assert!(geom.two_sided);
        for (v, (&h, &k)) in geom
            .mean_curvature
            .iter()
            .zip(geom.gaussian_curvature.iter())
            .enumerate()
        {
            assert!(
                h.is_finite() && h.abs() < 1e-11,
                "rim/interior H spike at {v}: {h}"
            );
            assert!(
                k.is_finite() && k.abs() < 1e-8,
                "planar K drift at {v}: {k}"
            );
        }
    }
}

// [cite:graph_parameters_rust]
