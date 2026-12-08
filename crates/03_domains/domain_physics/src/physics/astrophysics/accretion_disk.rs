//! Relativistic Shakura-Sunyaev accretion disk & bipolar corona splat specification builder
//! and Keplerian relativistic Doppler/synchrotron beaming weight evaluator.
//!
//! Emits plain geometric descriptors (`AccretionSplatSpec`) without depending on any peer Tier 3 crate.
// [cite:general_relativity_geodesics]

use super::evaluate_relativistic_beaming;
use crate::physics::high_energy::general_relativity::SchwarzschildBlackHole;
use engine_linalg::nalgebra::{UnitQuaternion, Vector3};
use math_commons::constants::C;

/// Normalized Schwarzschild radius $R_s$ in world units (`[-1.8, 1.8]^3`) for the accretion preset.
pub const ACCRETION_WORLD_RS: f64 = 0.14;

/// Plain geometric and radiometric descriptor for one accretion disk or coronal jet splat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccretionSplatSpec {
    /// World-space 3D center `[x, y, z]`.
    pub mean: [f64; 3],
    /// Local anisotropic Gaussian semi-axes `[sx, sy, sz]`.
    pub scale: [f64; 3],
    /// Orientation quaternion stored as `[i, j, k, w]`.
    pub rotation_xyzw: [f64; 4],
    /// Splat opacity in `[0, 1]`.
    pub opacity: f64,
    /// Linear RGB radiance color `[r, g, b]`.
    pub color: [f64; 3],
    /// Synthetic positional gradient magnitude for adaptive density control diagnostics.
    pub grad_magnitude: f64,
}

/// Builds a 320-splat tilted relativistic Shakura-Sunyaev accretion disk and bipolar corona outside $3 R_s$.
///
/// # Mathematical Formulation
/// Places 8 concentric rings (`36` azimuthal splats per ring) outside $r_{\text{ISCO}} = 3 R_s$
/// with radial temperature profile $T(r) \propto (r_{\text{ISCO}}/r)^{3/4}(1 - \sqrt{r_{\text{ISCO}}/r})^{1/4}$,
/// logarithmic spiral twist, and 32 bipolar coronal jet splats tilted by `0.24 rad` about `+X`.
///
/// # Arguments
/// None.
///
/// # Returns
/// Vector of 320 [`AccretionSplatSpec`] descriptors.
///
/// # Edge Cases & Diagnostics
/// Deterministic and finite; clamps temperatures, opacities, and RGB channels to physical bounds.
#[must_use]
#[verified_engine::verified(alloc_ok = "returns newly built 320-splat preset scene vector")]
pub fn build_relativistic_accretion_disk_specs() -> Vec<AccretionSplatSpec> {
    let r_isco = SchwarzschildBlackHole::from_schwarzschild_radius(ACCRETION_WORLD_RS)
        .ok()
        .and_then(|bh| bh.isco().ok())
        .unwrap_or(3.0 * ACCRETION_WORLD_RS);
    let ring_count = 8usize;
    let per_ring = 36usize;
    let corona_count = 32usize;
    let mut specs = Vec::with_capacity(ring_count * per_ring + corona_count);
    let disk_tilt = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.24);

    for ring_idx in 0..ring_count {
        let u = (ring_idx as f64) / ((ring_count - 1) as f64);
        let r = r_isco * 1.04 + u * (1.70 - r_isco * 1.04);
        let temp = ((r_isco / r).powf(0.75) * (1.0 - (r_isco / r).sqrt().min(0.96)).powf(0.25))
            .clamp(0.12, 1.0);
        let thickness = 0.022 + 0.038 * u;
        let tang_scale = (core::f64::consts::TAU * r / (per_ring as f64)) * 0.72;
        let rad_scale = 0.068 + 0.045 * u;

        for seg_idx in 0..per_ring {
            let spiral_twist = 0.35 * (r / r_isco).ln();
            let phi = (seg_idx as f64) * core::f64::consts::TAU / (per_ring as f64) + spiral_twist;
            let (sin_p, cos_p) = phi.sin_cos();
            let spiral_arm = 0.5 + 0.5 * (2.0 * (phi - spiral_twist)).cos();
            let y_warp = 0.018 * (phi * 2.0).sin() * u;
            let world_pos = disk_tilt * Vector3::new(r * cos_p, y_warp, r * sin_p);
            let rot = disk_tilt * UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -phi);
            let q = rot.quaternion();
            specs.push(AccretionSplatSpec {
                mean: [world_pos.x, world_pos.y, world_pos.z],
                scale: [rad_scale, thickness, tang_scale],
                rotation_xyzw: [q.i, q.j, q.k, q.w],
                opacity: (0.34 + 0.48 * temp + 0.10 * spiral_arm).clamp(0.18, 0.92),
                color: [
                    (0.98 - 0.14 * (1.0 - temp)).clamp(0.25, 1.0),
                    (0.36 + 0.54 * temp + 0.08 * spiral_arm).clamp(0.18, 1.0),
                    (0.14 + 0.76 * temp * temp).clamp(0.08, 1.0),
                ],
                grad_magnitude: (0.06 + 0.28 * temp).clamp(0.02, 0.5),
            });
        }
    }

    append_coronal_jet_specs(&disk_tilt, r_isco, corona_count, &mut specs);
    specs
}

fn append_coronal_jet_specs(
    disk_tilt: &UnitQuaternion<f64>,
    r_isco: f64,
    corona_count: usize,
    specs: &mut Vec<AccretionSplatSpec>,
) {
    let half = corona_count / 2;
    let q = disk_tilt.quaternion();
    for idx in 0..corona_count {
        let sign = if idx < half { 1.0 } else { -1.0 };
        let k = idx % half.max(1);
        let frac = (k as f64 + 0.5) / (half.max(1) as f64);
        let z_jet = sign * (0.28 + 1.05 * frac);
        let r_funnel = r_isco * (0.65 + 0.95 * frac);
        let phi = (k as f64) * 1.15;
        let (sin_p, cos_p) = phi.sin_cos();
        let world_pos = disk_tilt * Vector3::new(r_funnel * cos_p, z_jet, r_funnel * sin_p);
        specs.push(AccretionSplatSpec {
            mean: [world_pos.x, world_pos.y, world_pos.z],
            scale: [0.075, 0.14, 0.075],
            rotation_xyzw: [q.i, q.j, q.k, q.w],
            opacity: (0.42 * (1.0 - 0.55 * frac)).clamp(0.12, 0.55),
            color: [0.38, 0.72, 0.98],
            grad_magnitude: 0.19,
        });
    }
}

/// Evaluates the relativistic Doppler and synchrotron radiance boost weight for an orbiting splat.
///
/// # Mathematical Formulation
/// Computes the Keplerian tangential direction $\hat{t} = (-z, 0, x)^\top / r_{\text{cyl}}$,
/// line-of-sight cosine $\mu = -\hat{t}\cdot\hat{d}_{\text{cam}}$, orbital speed
/// $v = c\,\beta_{\text{peak}}\sqrt{\operatorname{clamp}(3 R_s / r, 0.05, 1)}$, and queries
/// [`evaluate_relativistic_beaming`].
///
/// # Arguments
/// * `bh` - Central Schwarzschild black hole model.
/// * `world_pos` - Splat 3D world position `[x, y, z]`.
/// * `cam_forward` - Camera forward unit vector `[fx, fy, fz]`.
/// * `peak_orbital_beta` - Peak inner orbital speed $v_{\text{ISCO}} / c$.
/// * `magnetic_u_b` - Coronal magnetic energy density $U_B$ ($\text{J}\,\text{m}^{-3}$).
///
/// # Returns
/// Positive radiance multiplier (`1.0` when `peak_orbital_beta <= 1e-4` or on error).
///
/// # Edge Cases & Diagnostics
/// Floors cylindrical and 3D radii safely above $1.001 R_s$; zero heap allocations.
#[must_use]
#[verified_engine::verified]
pub fn compute_splat_beaming_weight(
    bh: &SchwarzschildBlackHole,
    world_pos: [f64; 3],
    cam_forward: [f64; 3],
    peak_orbital_beta: f64,
    magnetic_u_b: f64,
) -> f64 {
    if peak_orbital_beta <= 1.0e-4 {
        return 1.0;
    }
    let pos = Vector3::new(world_pos[0], world_pos[1], world_pos[2]);
    let fwd = Vector3::new(cam_forward[0], cam_forward[1], cam_forward[2]);
    let r_cyl = (pos.x * pos.x + pos.z * pos.z).sqrt().max(1.0e-4);
    let r_3d = pos.norm().max(1.001 * ACCRETION_WORLD_RS);
    let r_over_rs = (r_3d / ACCRETION_WORLD_RS).max(1.001);
    let tang_dir = Vector3::new(-pos.z / r_cyl, 0.0, pos.x / r_cyl);
    let los_cos = (-tang_dir.dot(&fwd)).clamp(-1.0, 1.0);
    let kep_falloff = (3.0 / r_over_rs).clamp(0.05, 1.0).sqrt();
    let speed_m_s = (peak_orbital_beta.clamp(0.0, 0.998) * kep_falloff) * C;
    match evaluate_relativistic_beaming(bh, r_over_rs, speed_m_s, los_cos, magnetic_u_b) {
        Ok(sample) => sample.radiance_weight,
        Err(_) => 1.0,
    }
}
