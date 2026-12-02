//! Analytical geodesic ray-wall intersection and circle-inversion reflection helpers.

use super::billiards::{BilliardParticle, BilliardWall, circle_inversion};
use super::{GeodesicArc, Su11Matrix, clamp_to_disk};
use num_complex::Complex64;

const MAX_BOUNCES_PER_STEP: usize = 8;

#[verified_engine::verified]
pub(super) fn propagate_particle(
    walls: &[BilliardWall],
    mut particle: BilliardParticle,
    mut last_wall: Option<usize>,
    ds: f64,
) -> (BilliardParticle, Option<usize>, u64) {
    let mut remaining = ds;
    let mut bounces = 0_u64;
    let mut iter = 0;
    while remaining > 1e-12 && iter < MAX_BOUNCES_PER_STEP {
        if let Some((wall_idx, tied_idx, hit_sigma)) = nearest_wall_hit(walls, particle, last_wall)
            && hit_sigma <= remaining + 1e-12
        {
            let travel = hit_sigma.clamp(0.0, remaining);
            particle = advance_geodesic(particle, travel);
            particle = match tied_idx {
                Some(other) => reflect_on_corner(&walls[wall_idx], &walls[other], particle),
                None => reflect_on_wall(&walls[wall_idx], particle),
            };
            remaining = (remaining - travel).max(0.0);
            last_wall = Some(wall_idx);
            bounces += 1;
            iter += 1;
            continue;
        }
        particle = advance_geodesic(particle, remaining);
        particle = enforce_interior(walls, particle);
        break;
    }
    (particle, last_wall, bounces)
}

#[verified_engine::verified]
fn advance_geodesic(particle: BilliardParticle, sigma: f64) -> BilliardParticle {
    if sigma <= 1e-15 {
        return particle;
    }
    let dir_norm = particle.dir.norm().max(1e-15);
    let u = particle.dir / dir_norm;
    let w = u * (0.5 * sigma).tanh();
    let boost = Su11Matrix::translation_from_origin(particle.pos);
    BilliardParticle {
        pos: boost.apply(w),
        dir: boost.apply_direction(w, u),
    }
}

#[verified_engine::verified]
fn nearest_wall_hit(
    walls: &[BilliardWall],
    particle: BilliardParticle,
    last_wall: Option<usize>,
) -> Option<(usize, Option<usize>, f64)> {
    let to_origin = Su11Matrix::translation_to_origin(particle.pos);
    let u = to_origin.apply_direction(particle.pos, particle.dir);
    let mut best: Option<(usize, Option<usize>, f64)> = None;
    for (idx, wall) in walls.iter().enumerate() {
        if last_wall == Some(idx) {
            continue;
        }
        let Some(sigma) = ray_wall_sigma(&to_origin, u, wall) else {
            continue;
        };
        match best {
            None => best = Some((idx, None, sigma)),
            Some((_, _, b_sig)) if sigma < b_sig - 1e-9 => best = Some((idx, None, sigma)),
            Some((b_idx, _, b_sig)) if (sigma - b_sig).abs() <= 1e-9 => {
                best = Some((b_idx, Some(idx), b_sig.min(sigma)));
            }
            _ => {}
        }
    }
    best
}

#[verified_engine::verified]
fn ray_wall_sigma(to_origin: &Su11Matrix, u: Complex64, wall: &BilliardWall) -> Option<f64> {
    let w0 = to_origin.apply(wall.v0);
    let w1 = to_origin.apply(wall.v1);
    let arc = GeodesicArc::through_points(w0, w1);
    if arc.is_diameter {
        return ray_diameter_sigma(u, w0, w1);
    }
    let c0 = w0.re * u.im - w0.im * u.re;
    let c1 = u.re * w1.im - u.im * w1.re;
    if c0 < -1e-11 || c1 < -1e-11 {
        return None;
    }
    let b = u.re * arc.circle_center.re + u.im * arc.circle_center.im;
    if b <= 1.0 + 1e-12 {
        return None;
    }
    let raw_t = 1.0 / (b + (b * b - 1.0).max(0.0).sqrt());
    if !(1e-12..1.0 - 1e-11).contains(&raw_t) {
        return None;
    }
    let hit = u * raw_t;
    let dw0 = hit - w0;
    let dw1 = hit - w1;
    if dw0.re * dw1.re + dw0.im * dw1.im > 1e-9 {
        return None;
    }
    let t = raw_t.clamp(0.0, 1.0 - 1e-12);
    Some(2.0 * t.atanh())
}

#[verified_engine::verified]
fn ray_diameter_sigma(u: Complex64, w0: Complex64, w1: Complex64) -> Option<f64> {
    let d = w1 - w0;
    if d.norm_sqr() <= 1e-24 {
        return None;
    }
    let det = d.re * u.im - d.im * u.re;
    if det.abs() > 1e-13 {
        let tau = (d.re * w0.im - d.im * w0.re) / det;
        let s = (u.re * w0.im - u.im * w0.re) / det;
        if !(-1e-9..=1.0 + 1e-9).contains(&s) {
            return None;
        }
        if (1e-12..1.0 - 1e-11).contains(&tau) {
            return Some(2.0 * tau.clamp(0.0, 1.0 - 1e-12).atanh());
        }
        if (-1e-10..=1e-12).contains(&tau) && det < -1e-13 {
            return Some(2.0 * 1e-11_f64.atanh());
        }
        return None;
    }
    let t0 = w0.re * u.re + w0.im * u.im;
    let t1 = w1.re * u.re + w1.im * u.im;
    if t0 > 1e-12 && t1 > 1e-12 {
        let t = t0.min(t1).clamp(0.0, 1.0 - 1e-12);
        return Some(2.0 * t.atanh());
    }
    None
}

#[verified_engine::verified]
fn wall_inward_normal(wall: &BilliardWall, pos: Complex64) -> Option<Complex64> {
    if wall.arc.is_diameter {
        let d = wall.v1 - wall.v0;
        let dn = d.norm();
        if dn <= 1e-15 {
            return None;
        }
        Some(Complex64::new(-d.im / dn, d.re / dn))
    } else {
        let radial = pos - wall.arc.circle_center;
        let rn = radial.norm();
        if rn <= 1e-15 || wall.arc.circle_radius <= 1e-15 {
            return None;
        }
        Some(radial / rn)
    }
}

#[verified_engine::verified]
fn reflect_on_corner(
    wall_a: &BilliardWall,
    wall_b: &BilliardWall,
    particle: BilliardParticle,
) -> BilliardParticle {
    let (Some(n1), Some(n2)) = (
        wall_inward_normal(wall_a, particle.pos),
        wall_inward_normal(wall_b, particle.pos),
    ) else {
        return reflect_on_wall(wall_a, particle);
    };
    let mut u = particle.dir;
    for _ in 0..8 {
        let d1 = u.re * n1.re + u.im * n1.im;
        if d1 < -1e-12 {
            u -= n1 * (2.0 * d1);
            continue;
        }
        let d2 = u.re * n2.re + u.im * n2.im;
        if d2 < -1e-12 {
            u -= n2 * (2.0 * d2);
            continue;
        }
        break;
    }
    let corner = if (particle.pos - wall_a.v0).norm_sqr() <= (particle.pos - wall_a.v1).norm_sqr() {
        wall_a.v0
    } else {
        wall_a.v1
    };
    let bis = n1 + n2;
    let bis_norm = bis.norm().max(1e-15);
    let snapped = clamp_to_disk(corner + (bis / bis_norm) * 1e-11);
    BilliardParticle {
        pos: snapped,
        dir: u / u.norm().max(1e-15),
    }
}

#[verified_engine::verified]
fn reflect_on_wall(wall: &BilliardWall, particle: BilliardParticle) -> BilliardParticle {
    let Some(inward_normal) = wall_inward_normal(wall, particle.pos) else {
        return BilliardParticle {
            pos: particle.pos,
            dir: -particle.dir,
        };
    };
    let snapped = if wall.arc.is_diameter {
        clamp_to_disk(particle.pos + inward_normal * 1e-11)
    } else {
        clamp_to_disk(wall.arc.circle_center + inward_normal * (wall.arc.circle_radius + 1e-11))
    };
    let dot = particle.dir.re * inward_normal.re + particle.dir.im * inward_normal.im;
    let mut reflected = particle.dir - inward_normal * (2.0 * dot);
    let refl_dot = reflected.re * inward_normal.re + reflected.im * inward_normal.im;
    if refl_dot < 0.0 {
        reflected -= inward_normal * (2.0 * refl_dot);
    }
    let norm = reflected.norm().max(1e-15);
    BilliardParticle {
        pos: snapped,
        dir: reflected / norm,
    }
}

#[verified_engine::verified]
fn enforce_interior(walls: &[BilliardWall], mut particle: BilliardParticle) -> BilliardParticle {
    for wall in walls {
        if wall.arc.is_diameter {
            let d = wall.v1 - wall.v0;
            let dn = d.norm();
            if dn > 1e-15 {
                let n = Complex64::new(-d.im / dn, d.re / dn);
                let rel = particle.pos - wall.v0;
                let signed = rel.re * n.re + rel.im * n.im;
                if signed < 0.0 {
                    particle.pos = clamp_to_disk(particle.pos - n * (2.0 * signed));
                    particle = reflect_on_wall(wall, particle);
                }
            }
        } else {
            let diff = particle.pos - wall.arc.circle_center;
            if diff.norm_sqr() < wall.arc.circle_radius * wall.arc.circle_radius {
                particle.pos =
                    circle_inversion(particle.pos, wall.arc.circle_center, wall.arc.circle_radius);
                particle = reflect_on_wall(wall, particle);
            }
        }
    }
    particle
}

// [cite:modular_polynomials_review]
