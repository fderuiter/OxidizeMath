// [cite:pure_math]
use super::{BilliardTable, GeodesicRay, MAX_BILLIARD_SEGMENTS};
use crate::pure_math::hyperbolic::{DiskPoint, GeodesicDisk, Psu11, hyperbolic_distance_disk};
use num_complex::Complex64;
use oxidize_core::rng::OxidizeRng;

/// Exact exit collision data for a ray leaving `ray.position` inside `table`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExitHit {
    pub(super) tau: f64,
    pub(super) arc_len: f64,
    pub(super) hit_edge: u8,
    pub(super) tied_edge: Option<u8>,
}

/// Solves the ray parameter $\tau \in (0, 1)$ where $\tau u$ meets geodesic segment $[v_0, v_1]$.
#[verified_engine::verified]
fn ray_segment_tau(u: Complex64, v0: Complex64, v1: Complex64) -> Option<f64> {
    let Ok(disk) = GeodesicDisk::through_points(v0, v1) else {
        return None;
    };
    match disk {
        GeodesicDisk::OrthogonalArc { center, .. } => {
            let c0 = v0.re * u.im - v0.im * u.re;
            let c1 = u.re * v1.im - u.im * v1.re;
            if c0 < -1.0e-11 || c1 < -1.0e-11 {
                return None;
            }
            let b = center.re * u.re + center.im * u.im;
            if b <= 1.0 + 1.0e-11 {
                return None;
            }
            let tau = 1.0 / (b + (b * b - 1.0).max(0.0).sqrt());
            if !(1.0e-12..1.0 - 1.0e-9).contains(&tau) {
                return None;
            }
            let hit = u * tau;
            let dv0 = hit - v0;
            let dv1 = hit - v1;
            if dv0.re * dv1.re + dv0.im * dv1.im <= 1.0e-9 {
                Some(tau)
            } else {
                None
            }
        }
        GeodesicDisk::Diameter { .. } => ray_diameter_tau(u, v0, v1),
    }
}

/// Solves $\tau \in (0, 1)$ for a ray $\tau u$ intersecting a diameter chord $[v_0, v_1]$.
#[verified_engine::verified]
fn ray_diameter_tau(u: Complex64, v0: Complex64, v1: Complex64) -> Option<f64> {
    let d = v1 - v0;
    if d.norm_sqr() <= 1.0e-24 {
        return None;
    }
    let det = d.re * u.im - d.im * u.re;
    if det.abs() > 1.0e-13 {
        let tau = (d.re * v0.im - d.im * v0.re) / det;
        let s = (u.re * v0.im - u.im * v0.re) / det;
        if !(-1.0e-9..=1.0 + 1.0e-9).contains(&s) {
            return None;
        }
        if (1.0e-12..1.0 - 1.0e-9).contains(&tau) {
            return Some(tau);
        }
        if (-1.0e-10..=1.0e-12).contains(&tau) && det < -1.0e-13 {
            return Some(1.0e-11);
        }
        return None;
    }
    let t0 = v0.re * u.re + v0.im * u.im;
    let t1 = v1.re * u.re + v1.im * u.im;
    if t0 > 1.0e-12 && t1 > 1.0e-12 {
        let tau = t0.min(t1);
        if tau < 1.0 - 1.0e-9 {
            return Some(tau);
        }
    }
    None
}

/// Computes the exact next collision parameter $\tau \in (0, 1)$ of `ray` with `table`, or `None` on cusp escape.
#[verified_engine::verified]
pub(super) fn find_next_table_hit(table: &BilliardTable, ray: GeodesicRay) -> Option<ExitHit> {
    let to_orig = Psu11::translation_to_origin(ray.position);
    let n = table.vertex_count;
    let mut best_tau = 1.0 - 1.0e-9;
    let mut best_edge = 0u8;
    let mut tied_edge = None;
    let mut found = false;
    for k in 0..n {
        if ray.last_edge == Some(k as u8) {
            continue;
        }
        let v0 = to_orig.apply_complex(table.vertices[k]);
        let v1 = to_orig.apply_complex(table.vertices[(k + 1) % n]);
        if let Some(tau) = ray_segment_tau(ray.direction, v0, v1) {
            if !found || tau < best_tau - 1.0e-9 {
                best_tau = tau;
                best_edge = k as u8;
                tied_edge = None;
                found = true;
            } else if (tau - best_tau).abs() <= 1.0e-9 {
                tied_edge = Some(k as u8);
                if tau < best_tau {
                    best_tau = tau;
                }
            }
        }
    }
    if !found {
        return None;
    }
    let clamped_tau = best_tau.clamp(1.0e-11, 1.0 - 1.0e-9);
    let arc_len = 2.0 * clamped_tau.atanh();
    assert!(arc_len > 0.0 && arc_len.is_finite());
    Some(ExitHit {
        tau: clamped_tau,
        arc_len,
        hit_edge: best_edge,
        tied_edge,
    })
}

/// Advances `(z0, u0)` along a unit-speed geodesic by parameter $\tau \in [0, 1)$.
#[verified_engine::verified]
pub(super) fn propagate_by_tau(z0: DiskPoint, u0: Complex64, tau: f64) -> (DiskPoint, Complex64) {
    assert!((0.0..1.0).contains(&tau));
    let z = z0.as_complex();
    let zeta = Complex64::new(1.0, 0.0) + z.conj() * (u0 * tau);
    let zeta_norm = zeta.re.hypot(zeta.im).max(1.0e-15);
    let phase = Complex64::new(zeta.re / zeta_norm, -zeta.im / zeta_norm);
    let u_new_raw = u0 * phase * phase;
    let u_norm = u_new_raw.re.hypot(u_new_raw.im).max(1.0e-15);
    let u_new = Complex64::new(u_new_raw.re / u_norm, u_new_raw.im / u_norm);
    let pos_new = DiskPoint::from_complex_clamped((u0 * tau + z) / zeta);
    debug_assert!((u_new.norm_sqr() - 1.0).abs() < 1.0e-9);
    (pos_new, u_new)
}

/// Returns the unit Euclidean inward normal to `edge_idx` of `table` at `pos`.
#[verified_engine::verified]
fn edge_inward_normal(table: &BilliardTable, edge_idx: usize, pos: Complex64) -> Complex64 {
    let n = table.vertex_count;
    let idx = edge_idx % n;
    match table.edges[idx] {
        GeodesicDisk::OrthogonalArc { center, .. } => {
            let radial = pos - center;
            let r_norm = radial.re.hypot(radial.im).max(1.0e-15);
            Complex64::new(radial.re / r_norm, radial.im / r_norm)
        }
        GeodesicDisk::Diameter { .. } => {
            let d = table.vertices[(idx + 1) % n] - table.vertices[idx];
            let d_norm = d.re.hypot(d.im).max(1.0e-15);
            Complex64::new(-d.im / d_norm, d.re / d_norm)
        }
    }
}

/// Applies exact conformal wall or dihedral corner reflection at `hit_pos`.
#[verified_engine::verified]
pub(super) fn reflect_on_hit(
    table: &BilliardTable,
    hit_pos: DiskPoint,
    u_in: Complex64,
    exit: ExitHit,
) -> (DiskPoint, Complex64) {
    let n = table.vertex_count;
    let idx = usize::from(exit.hit_edge) % n;
    let z = hit_pos.as_complex();
    let n1 = edge_inward_normal(table, idx, z);
    if let Some(other_edge) = exit.tied_edge {
        let idx2 = usize::from(other_edge) % n;
        let n2 = edge_inward_normal(table, idx2, z);
        let mut u = u_in;
        for _ in 0..8 {
            let d1 = n1.re * u.re + n1.im * u.im;
            if d1 < -1.0e-12 {
                u -= n1 * (2.0 * d1);
                continue;
            }
            let d2 = n2.re * u.re + n2.im * u.im;
            if d2 < -1.0e-12 {
                u -= n2 * (2.0 * d2);
                continue;
            }
            break;
        }
        let u_norm = u.re.hypot(u.im).max(1.0e-15);
        let unit_out = Complex64::new(u.re / u_norm, u.im / u_norm);
        let v_a = table.vertices[idx];
        let v_b = table.vertices[(idx + 1) % n];
        let corner = if (z - v_a).norm_sqr() <= (z - v_b).norm_sqr() {
            v_a
        } else {
            v_b
        };
        let bis = n1 + n2;
        let bis_norm = bis.re.hypot(bis.im).max(1.0e-15);
        let bis_unit = Complex64::new(bis.re / bis_norm, bis.im / bis_norm);
        let snapped = DiskPoint::from_complex_clamped(corner + bis_unit * 1.0e-11);
        return (snapped, unit_out);
    }
    let dot = n1.re * u_in.re + n1.im * u_in.im;
    let reflected = u_in - n1 * (2.0 * dot);
    let ref_norm = reflected.re.hypot(reflected.im).max(1.0e-15);
    let unit_out = Complex64::new(reflected.re / ref_norm, reflected.im / ref_norm);
    let snapped = match table.edges[idx] {
        GeodesicDisk::OrthogonalArc { center, radius } => {
            DiskPoint::from_complex_clamped(center + n1 * (radius + 1.0e-12))
        }
        GeodesicDisk::Diameter { .. } => DiskPoint::from_complex_clamped(z + n1 * 1.0e-12),
    };
    assert!((unit_out.norm_sqr() - 1.0).abs() < 1.0e-9);
    (snapped, unit_out)
}

/// Evaluates the `PSU(1,1)`-invariant tangent-bundle distance $\delta = \sqrt{d_{\mathbb{D}}^2 + \Delta\theta^2}$.
#[verified_engine::verified]
pub(super) fn tangent_bundle_separation(r1: GeodesicRay, r2: GeodesicRay) -> f64 {
    let d_pos = hyperbolic_distance_disk(r1.position, r2.position);
    let z1 = r1.position.as_complex();
    let z2 = r2.position.as_complex();
    let denom = Complex64::new(1.0, 0.0) - z1.conj() * z2;
    let den_norm = denom.re.hypot(denom.im).max(1.0e-15);
    let phase = Complex64::new(denom.re / den_norm, -denom.im / den_norm);
    let u2_transported = r2.direction * phase * phase;
    let cross = r1.direction.re * u2_transported.im - r1.direction.im * u2_transported.re;
    let dot = r1.direction.re * u2_transported.re + r1.direction.im * u2_transported.im;
    let d_theta = cross.atan2(dot);
    let delta = d_pos.hypot(d_theta);
    assert!(delta.is_finite() && delta >= 0.0);
    delta
}

/// Samples a deterministic uniform `f64` in `[0.0, 1.0)` from `OxidizeRng`.
#[verified_engine::verified]
pub(super) fn uniform_unit_f64(rng: &mut OxidizeRng) -> f64 {
    let val: f64 = math_rng::sample_closed_open(rng);
    assert!((0.0..1.0).contains(&val));
    val
}

/// Pre-allocated fixed-capacity ring buffer (`MAX_BILLIARD_SEGMENTS`) for zero-allocation storage.
#[derive(Clone, Debug)]
pub(super) struct FixedRing<T: Copy> {
    buf: Vec<T>,
    head: usize,
    len: usize,
}

impl<T: Copy> FixedRing<T> {
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub(super) fn with_default(fill: T) -> Self {
        let buf = vec![fill; MAX_BILLIARD_SEGMENTS];
        assert_eq!(buf.len(), MAX_BILLIARD_SEGMENTS);
        Self {
            buf,
            head: 0,
            len: 0,
        }
    }

    #[verified_engine::verified]
    pub(super) fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        debug_assert_eq!(self.len, 0);
    }

    #[verified_engine::verified]
    pub(super) fn push(&mut self, item: T) {
        assert_eq!(self.buf.len(), MAX_BILLIARD_SEGMENTS);
        if self.len < MAX_BILLIARD_SEGMENTS {
            let write_idx = (self.head + self.len) % MAX_BILLIARD_SEGMENTS;
            self.buf[write_idx] = item;
            self.len += 1;
        } else {
            self.buf[self.head] = item;
            self.head = (self.head + 1) % MAX_BILLIARD_SEGMENTS;
        }
    }

    #[verified_engine::verified]
    pub(super) fn copy_chronological_into(&self, out: &mut [T]) -> usize {
        assert_eq!(self.buf.len(), MAX_BILLIARD_SEGMENTS);
        let count = self.len.min(out.len());
        let skip = self.len - count;
        for (i, slot) in out.iter_mut().take(count).enumerate() {
            let idx = (self.head + skip + i) % MAX_BILLIARD_SEGMENTS;
            *slot = self.buf[idx];
        }
        count
    }
}
