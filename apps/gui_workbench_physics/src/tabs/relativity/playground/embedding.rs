#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! 3D Flamm/wormhole surface wireframes, projected reference rings, and radial effective
//! potential plot curves for [`GeodesicPlaygroundTool`].

use std::f64::consts::TAU;

use crate::app::SemanticPalette;
use egui_plot::{Line, LineStyle, PlotPoints};
use oxidizemath::physics::high_energy::{
    effective_potential, flamm_paraboloid_z, kerr_veff, MorrisThorneWormhole,
};

use super::sim::to_geodesic_kind;
use super::{GeodesicPlaygroundTool, SpacetimePreset, TrajectorySample};

pub(super) fn reference_ring_projected(
    tool: &GeodesicPlaygroundTool,
    radius: f64,
    z_height: f64,
    segments: usize,
) -> Vec<[f64; 2]> {
    let n = segments.max(12);
    (0..=n)
        .map(|i| {
            let (s, c) = (TAU * (i as f64) / (n as f64)).sin_cos();
            tool.state
                .camera
                .project(&[radius * c, radius * s, z_height])
        })
        .collect()
}

pub(super) fn build_3d_reference_rings(
    tool: &GeodesicPlaygroundTool,
    palette: &SemanticPalette,
) -> Vec<Line<'static>> {
    let (r_plus, r_ergo, _, isco, r_ph) =
        tool.relativistic_radii_and_omega(tool.state.initial_radius);
    let throat_r = if r_plus > 0.0 {
        r_plus
    } else {
        tool.state.scale_radius
    };
    let mut rings = vec![Line::new(
        "Outer Horizon / Throat r+",
        PlotPoints::new(reference_ring_projected(tool, throat_r, 0.0, 56)),
    )
    .color(palette.error)];
    if tool.state.spacetime == SpacetimePreset::KerrEquatorial && (r_ergo - throat_r).abs() > 1e-4 {
        let z_e = flamm_paraboloid_z(throat_r, r_ergo).unwrap_or(0.0);
        rings.push(
            Line::new(
                "Static Limit Ergosphere r_ergo",
                PlotPoints::new(reference_ring_projected(tool, r_ergo, z_e, 56)),
            )
            .color(palette.error)
            .style(LineStyle::Dashed { length: 6.0 }),
        );
    }
    if !tool.state.spacetime.is_wormhole() && r_ph > throat_r {
        let z_ph = surface_z_at(tool, throat_r, r_ph);
        rings.push(
            Line::new(
                "Photon Sphere",
                PlotPoints::new(reference_ring_projected(tool, r_ph, z_ph, 56)),
            )
            .color(palette.warning),
        );
    }
    if !tool.state.spacetime.is_wormhole() && isco > throat_r {
        let z_i = surface_z_at(tool, throat_r, isco);
        rings.push(
            Line::new(
                "ISCO",
                PlotPoints::new(reference_ring_projected(tool, isco, z_i, 56)),
            )
            .color(palette.info)
            .style(LineStyle::Dotted { spacing: 5.0 }),
        );
    }
    rings
}

pub(super) fn surface_z_at(tool: &GeodesicPlaygroundTool, throat_r: f64, r: f64) -> f64 {
    if tool.state.spacetime == SpacetimePreset::CustomRadialLapse {
        let f = tool.sandbox.eval_lapse(r, tool.state.scale_radius).max(0.0);
        let r_eff = (r * (1.0 - f)).clamp(0.0, r);
        2.0 * (r_eff * (r - r_eff).max(0.0)).sqrt()
    } else {
        flamm_paraboloid_z(throat_r, r).unwrap_or(0.0)
    }
}

pub(super) fn projected_worldline(
    tool: &GeodesicPlaygroundTool,
    buf: &[TrajectorySample],
    active: Option<TrajectorySample>,
) -> (Vec<[f64; 2]>, Option<[f64; 2]>) {
    let limit = tool.state.scrub_index.saturating_add(1).min(buf.len());
    let traj = buf[..limit]
        .iter()
        .map(|s| tool.state.camera.project(&s.embed_xyz))
        .collect();
    (
        traj,
        active.map(|s| tool.state.camera.project(&s.embed_xyz)),
    )
}

pub(super) fn build_embedding_wireframe(tool: &GeodesicPlaygroundTool) -> Vec<Vec<[f64; 2]>> {
    let mut lines = Vec::with_capacity(14);
    let rs = tool.state.scale_radius;
    if !tool.state.spacetime.is_wormhole() {
        let (r_plus, _, _, _, _) = tool.relativistic_radii_and_omega(tool.state.initial_radius);
        let r_base = r_plus.max(0.3);
        for ring_idx in 1..=5 {
            let r = r_base * (1.0 + 1.35 * f64::from(ring_idx));
            lines.push(reference_ring_projected(
                tool,
                r,
                surface_z_at(tool, r_base, r),
                40,
            ));
        }
        for spoke in 0..8 {
            let (s, c) = (TAU * f64::from(spoke) / 8.0).sin_cos();
            let meridian = (0..18)
                .map(|k| {
                    let r = r_base + 7.0 * rs * (k as f64) / 17.0;
                    tool.state
                        .camera
                        .project(&[r * c, r * s, surface_z_at(tool, r_base, r)])
                })
                .collect();
            lines.push(meridian);
        }
    } else {
        build_wormhole_wireframe(tool, &mut lines, rs);
    }
    lines
}

fn build_wormhole_wireframe(
    tool: &GeodesicPlaygroundTool,
    lines: &mut Vec<Vec<[f64; 2]>>,
    b0: f64,
) {
    let is_custom = tool.state.spacetime == SpacetimePreset::CustomWormholeProfile;
    let wh = MorrisThorneWormhole::new(b0).ok();
    let eval_r = |l: f64| {
        if is_custom {
            tool.sandbox.eval_wormhole_b(l, b0).max(0.1)
        } else {
            wh.as_ref()
                .and_then(|w| w.areal_radius(l).ok())
                .unwrap_or(b0)
        }
    };
    for level in [-6.0, -3.0, 3.0, 6.0] {
        let z = b0.max(0.1) * (level / b0.max(0.1)).asinh();
        lines.push(reference_ring_projected(tool, eval_r(level), z, 40));
    }
    for spoke in 0..8 {
        let (s, c) = (TAU * f64::from(spoke) / 8.0).sin_cos();
        let meridian = (0..=20)
            .map(|k| {
                let l = -8.0 + 16.0 * (k as f64) / 20.0;
                let r = eval_r(l);
                let z = b0.max(0.1) * (l / b0.max(0.1)).asinh();
                tool.state.camera.project(&[r * c, r * s, z])
            })
            .collect();
        lines.push(meridian);
    }
}

pub(super) fn effective_potential_curve(
    tool: &GeodesicPlaygroundTool,
    points: usize,
) -> Vec<[f64; 2]> {
    let n = points.max(16);
    let ell = tool.state.impact_or_momentum;
    let rs = tool.state.scale_radius;
    if tool.state.spacetime.is_wormhole() {
        return wormhole_potential_curve(tool, n, rs, ell);
    }
    let mut curve = Vec::with_capacity(n);
    let kind = to_geodesic_kind(tool.state.mode);
    match tool.state.spacetime {
        SpacetimePreset::Schwarzschild => {
            for i in 0..n {
                let r = 1.04 * rs + 16.0 * (i as f64) / ((n - 1) as f64);
                if let Ok(v) = effective_potential(rs, r, ell, kind) {
                    curve.push([r, v]);
                }
            }
        }
        SpacetimePreset::KerrEquatorial => {
            let a = 0.5 * rs * tool.state.spin_chi.clamp(-0.95, 0.95);
            let (r_plus, _, _, _, _) = tool.relativistic_radii_and_omega(tool.state.initial_radius);
            let e = tool.launch_energy;
            let kappa = kind.kappa();
            for i in 0..n {
                let r = 1.04 * r_plus + 16.0 * (i as f64) / ((n - 1) as f64);
                let v = kerr_veff(rs, a, r, e, ell, kappa);
                if v.is_finite() {
                    curve.push([r, v]);
                }
            }
        }
        SpacetimePreset::CustomRadialLapse => {
            let r_h = tool.sandbox.estimate_lapse_horizon(rs).max(0.25);
            let kappa = kind.kappa();
            for i in 0..n {
                let r = 1.05 * r_h + 16.0 * (i as f64) / ((n - 1) as f64);
                let f = tool.sandbox.eval_lapse(r, rs);
                if f.is_finite() {
                    curve.push([r, 0.5 * f * (kappa + (ell * ell) / (r * r))]);
                }
            }
        }
        SpacetimePreset::MorrisThorneWormhole | SpacetimePreset::CustomWormholeProfile => {}
    }
    curve
}

fn wormhole_potential_curve(
    tool: &GeodesicPlaygroundTool,
    n: usize,
    rs: f64,
    ell: f64,
) -> Vec<[f64; 2]> {
    let mut curve = Vec::with_capacity(n);
    if tool.state.spacetime == SpacetimePreset::MorrisThorneWormhole {
        if let Ok(wh) = MorrisThorneWormhole::new(rs) {
            for i in 0..n {
                let l = -10.0 + 20.0 * (i as f64) / ((n - 1) as f64);
                if let Ok(v) = wh.effective_potential(l, ell) {
                    curve.push([l, v]);
                }
            }
        }
    } else {
        for i in 0..n {
            let l = -10.0 + 20.0 * (i as f64) / ((n - 1) as f64);
            let b_val = tool.sandbox.eval_wormhole_b(l, rs);
            if b_val.is_finite() && b_val > 0.1 {
                curve.push([l, (ell * ell) / (2.0 * b_val * b_val)]);
            }
        }
    }
    curve
}
