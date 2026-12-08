pub use super::buckled_flow::{BuckledSurfaceFlow, SurfaceTopology};
use math_scalars::{Point3, Vec3 as Vector3};

/// A discrete surface represented by a grid of points.
/// Used for evolutions where the surface geometry itself changes.
#[derive(Clone)]
pub struct DiscreteSurface {
    /// 2D parameter grid of 3D surface positions $\mathbf{r}(u_i, v_j)$.
    pub points: Vec<Vec<Point3<f64>>>,
    /// Whether the $u$-parameter boundary wraps periodically.
    pub closed_u: bool,
    /// Whether the $v$-parameter boundary wraps periodically.
    pub closed_v: bool,
}

impl DiscreteSurface {
    /// Constructs a structured parametric surface grid with optional periodic `u`/`v` wrapping.
    #[verified_engine::verified]
    pub fn new(points: Vec<Vec<Point3<f64>>>, closed_u: bool, closed_v: bool) -> Self {
        Self {
            points,
            closed_u,
            closed_v,
        }
    }

    #[verified_engine::verified]
    fn get(&self, i: i32, j: i32) -> Point3<f64> {
        let nu = self.points.len() as i32;
        let nv = self.points[0].len() as i32;

        let i_idx = if self.closed_u {
            i.rem_euclid(nu)
        } else {
            i.clamp(0, nu - 1)
        } as usize;
        let j_idx = if self.closed_v {
            j.rem_euclid(nv)
        } else {
            j.clamp(0, nv - 1)
        } as usize;

        self.points[i_idx][j_idx]
    }

    #[verified_engine::verified]
    fn is_coincident_polar_row(&self, j: usize) -> bool {
        let nu = self.points.len();
        if !self.closed_u || self.closed_v || nu < 3 {
            return false;
        }
        let nv = self.points[0].len();
        if nv < 3 || (j != 0 && j + 1 != nv) {
            return false;
        }
        let p0 = self.points[0][j];
        if !p0.coords.iter().all(|c| c.is_finite()) {
            return false;
        }
        let tol = 1e-9 * p0.coords.norm().max(1.0);
        let tol_sq = tol * tol;
        self.points
            .iter()
            .skip(1)
            .all(|row| (row[j] - p0).norm_squared() <= tol_sq)
    }

    #[verified_engine::verified]
    fn polar_fan_mean_curvature(&self, pole_j: usize) -> Vector3<f64> {
        let nu = self.points.len();
        let nv = self.points[0].len();
        let ring_j = if pole_j == 0 { 1 } else { nv - 2 };
        let mut pole_sum = Vector3::zeros();
        for row in &self.points {
            pole_sum += row[pole_j].coords;
        }
        let p_pole = Point3::from(pole_sum / (nu as f64));
        if !p_pole.coords.iter().all(|c| c.is_finite()) {
            return Vector3::zeros();
        }

        let mut lap_sum = Vector3::zeros();
        let mut area_sum = 0.0_f64;
        for k in 0..nu {
            let k_next = (k + 1) % nu;
            let e0 = self.points[k][ring_j] - p_pole;
            let e1 = self.points[k_next][ring_j] - p_pole;
            let (l0_sq, l1_sq) = (e0.norm_squared(), e1.norm_squared());
            if !l0_sq.is_finite() || !l1_sq.is_finite() || l0_sq < 1e-24 || l1_sq < 1e-24 {
                return Vector3::zeros();
            }
            let double_area = e0.cross(&e1).norm();
            if !double_area.is_finite() || double_area < 1e-12 {
                return Vector3::zeros();
            }
            let base = e1 - e0;
            let cot_gamma = e0.dot(&e1) / double_area;
            let cot_alpha = (-e0).dot(&base) / double_area;
            let cot_beta = e1.dot(&base) / double_area;
            lap_sum += (e0 * cot_beta + e1 * cot_alpha) * 0.5;
            let tri_area = 0.5 * double_area;
            area_sum += if cot_gamma < 0.0 {
                0.5 * tri_area
            } else if cot_alpha < 0.0 || cot_beta < 0.0 {
                0.25 * tri_area
            } else {
                0.125 * (l1_sq * cot_alpha + l0_sq * cot_beta)
            };
        }
        if !area_sum.is_finite() || area_sum < 1e-12 {
            return Vector3::zeros();
        }
        let h_vec = lap_sum / (2.0 * area_sum);
        if h_vec.iter().all(|c| c.is_finite()) {
            h_vec
        } else {
            Vector3::zeros()
        }
    }

    /// Computes Mean Curvature Vector $\vec{H} = H \mathbf{n}$ at $(i, j)$.
    /// Uses the Laplace-Beltrami of the position vector: $\Delta_S \mathbf{r} = 2 \vec{H}$.
    /// Reference: "Discrete Differential-Geometry Operators for Triangulated 2-Manifolds", Meyer et al.
    /// Or simpler finite difference on the parameterization if regular grid.
    /// Since we have a structured grid (u, v), we can use the same operator logic as heat equation,
    /// but applied to x, y, z coordinates.
    #[verified_engine::verified]
    pub fn mean_curvature_vector(&self, i: usize, j: usize) -> Vector3<f64> {
        if self.points.is_empty() || self.points[0].is_empty() {
            return Vector3::zeros();
        }
        if self.is_coincident_polar_row(j) {
            return self.polar_fan_mean_curvature(j);
        }

        // Compute local derivatives via central difference on non-polar cells
        let idx_i = i as i32;
        let idx_j = j as i32;
        let p = self.get(idx_i, idx_j);

        let p_ip = self.get(idx_i + 1, idx_j);
        let p_im = self.get(idx_i - 1, idx_j);
        let p_jp = self.get(idx_i, idx_j + 1);
        let p_jm = self.get(idx_i, idx_j - 1);

        let r_u = (p_ip - p_im) / 2.0;
        let r_v = (p_jp - p_jm) / 2.0;

        let r_uu = p_ip - p.coords * 2.0 + p_im.coords;
        let r_vv = p_jp - p.coords * 2.0 + p_jm.coords;

        let p_pp = self.get(idx_i + 1, idx_j + 1);
        let p_mm = self.get(idx_i - 1, idx_j - 1);
        let p_pm = self.get(idx_i + 1, idx_j - 1);
        let p_mp = self.get(idx_i - 1, idx_j + 1);
        let r_uv = (p_pp.coords - p_mp.coords - p_pm.coords + p_mm.coords) / 4.0;

        let e = r_u.dot(&r_u);
        let f = r_u.dot(&r_v);
        let g = r_v.dot(&r_v);

        let det_g = e * g - f * f;
        if !det_g.is_finite() || det_g.abs() < 1e-12 {
            return Vector3::zeros();
        }

        let n_unnorm = r_u.cross(&r_v);
        let n_norm = n_unnorm.norm();
        if !n_norm.is_finite() || n_norm < 1e-12 {
            return Vector3::zeros();
        }
        let n = n_unnorm / n_norm;

        let l = r_uu.coords.dot(&n);
        let m = r_uv.dot(&n);
        let n_coeff = r_vv.coords.dot(&n);

        let h_val = (e * n_coeff - 2.0 * f * m + g * l) / (2.0 * det_g);
        if h_val.is_finite() {
            n * h_val
        } else {
            Vector3::zeros()
        }
    }
}

/// Explicit parametric mean-curvature flow solver evolving $\frac{\partial \mathbf{r}}{\partial t} = H \mathbf{n} = \frac{1}{2} \Delta_S \mathbf{r}$ on a double-buffered surface grid.
///
/// Reference: Meyer, Desbrun, Schröder & Barr (2003), DOI: 10.1007/978-3-662-05105-4_2; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Explicit parabolic geometric evolution requires $\Delta t \lesssim \frac{1}{4} h_{\min}^2$, where $h_{\min}$ is the shortest Euclidean grid spacing; welded polar caps evolve via a mixed-Voronoi cotangent triangle fan while degenerate cells with $|\det g| < 10^{-12}$, $\|\mathbf{r}_u \times \mathbf{r}_v\| < 10^{-12}$, or polar chords below $10^{-12}$ safely clamp to zero velocity.
///
/// # Domain of Validity
/// Valid on non-empty structured 2D surface grids prior to neckpinch or finite-time curvature singularities, with zero heap allocations during `step`.
pub struct MeanCurvatureFlow {
    /// Active evolving discrete surface grid.
    pub surface: DiscreteSurface,
    /// Bolt Optimization: Buffer to avoid allocations in step
    pub next_points: Vec<Vec<Point3<f64>>>,
}

impl MeanCurvatureFlow {
    /// Initializes a double-buffered mean-curvature flow stepper over `surface`.
    #[verified_engine::verified]
    pub fn new(surface: DiscreteSurface) -> Self {
        let next_points = surface.points.clone();
        Self {
            surface,
            next_points,
        }
    }

    /// Advances every grid vertex by one explicit Euler step `dt` along its mean-curvature vector.
    #[verified_engine::verified]
    pub fn step(&mut self, dt: f64) {
        let nu = self.surface.points.len();
        if nu == 0 {
            return;
        }
        let nv = self.surface.points[0].len();
        if nv == 0 {
            return;
        }
        let north_pole = self.surface.is_coincident_polar_row(0);
        let south_pole = nv > 1 && self.surface.is_coincident_polar_row(nv - 1);
        let north_vel = if north_pole {
            self.surface.polar_fan_mean_curvature(0)
        } else {
            Vector3::zeros()
        };
        let south_vel = if south_pole {
            self.surface.polar_fan_mean_curvature(nv - 1)
        } else {
            Vector3::zeros()
        };

        for i in 0..nu {
            for j in 0..nv {
                let h_vec = if j == 0 && north_pole {
                    north_vel
                } else if j + 1 == nv && south_pole {
                    south_vel
                } else {
                    self.surface.mean_curvature_vector(i, j)
                };
                self.next_points[i][j] = self.surface.points[i][j] + h_vec * dt;
            }
        }

        std::mem::swap(&mut self.surface.points, &mut self.next_points);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn test_mean_curvature_flow_100_steps_zero_alloc_and_pole_safe() {
        let nu = 12;
        let nv = 12;
        let mut pts = vec![vec![Point3::origin(); nv]; nu];
        for (i, row) in pts.iter_mut().enumerate() {
            let u = 2.0 * PI * (i as f64) / (nu as f64);
            for (j, slot) in row.iter_mut().enumerate() {
                let v = PI * (j as f64) / ((nv - 1) as f64);
                *slot = Point3::new(v.sin() * u.cos(), v.sin() * u.sin(), v.cos());
            }
        }
        let mut flow = MeanCurvatureFlow::new(DiscreteSurface::new(pts, true, false));
        let r_before = flow.surface.points[3][5].coords.norm();
        let ((), _metrics) = VerifiedEngine::run_verified(|| {
            for _ in 0..100 {
                flow.step(1e-4);
            }
        });
        let r_after = flow.surface.points[3][5].coords.norm();
        assert!(r_after < r_before, "Forward MCF must shrink sphere radius");
        for row in &flow.surface.points {
            for p in row {
                assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
            }
        }
    }

    #[test]
    fn test_welded_sphere_poles_shrink_homothetically_and_guard_zero_chords() {
        let (nu, nv, r0) = (24_usize, 17_usize, 1.5_f64);
        let mut pts = vec![vec![Point3::origin(); nv]; nu];
        for (i, row) in pts.iter_mut().enumerate() {
            let u = 2.0 * PI * (i as f64) / (nu as f64);
            for (j, slot) in row.iter_mut().enumerate() {
                let v = PI * (j as f64) / ((nv - 1) as f64);
                *slot = Point3::new(r0 * v.sin() * u.cos(), r0 * v.sin() * u.sin(), r0 * v.cos());
            }
        }
        let mut flow = MeanCurvatureFlow::new(DiscreteSurface::new(pts, true, false));
        let h_north = flow.surface.mean_curvature_vector(0, 0);
        let h_south = flow.surface.mean_curvature_vector(0, nv - 1);
        assert!((h_north.z + 1.0 / r0).abs() < 5e-3 && h_north.x.hypot(h_north.y) < 1e-12);
        assert!((h_south.z - 1.0 / r0).abs() < 5e-3 && h_south.x.hypot(h_south.y) < 1e-12);

        let (steps, dt) = (80_usize, 5e-4_f64);
        let ((), _) = VerifiedEngine::run_verified(|| {
            for _ in 0..steps {
                flow.step(dt);
            }
        });
        let r_exact = (r0 * r0 - 2.0 * (steps as f64) * dt).sqrt();
        let north_0 = flow.surface.points[0][0];
        let south_0 = flow.surface.points[0][nv - 1];
        let r_eq = flow.surface.points[0][nv / 2].coords.norm();
        assert!((north_0.coords.norm() - r_exact).abs() < 2e-3);
        assert!((south_0.coords.norm() - r_exact).abs() < 2e-3);
        assert!((north_0.coords.norm() - r_eq).abs() < 2e-3);
        for row in &flow.surface.points {
            assert!((row[0] - north_0).norm() < 1e-13);
            assert!((row[nv - 1] - south_0).norm() < 1e-13);
        }

        let collapsed = DiscreteSurface::new(vec![vec![Point3::origin(); 4]; 6], true, false);
        assert_eq!(collapsed.mean_curvature_vector(0, 0), Vector3::zeros());
    }
}
