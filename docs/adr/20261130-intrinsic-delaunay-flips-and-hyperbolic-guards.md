# ADR 20261130: Intrinsic Delaunay Flips and Exact Hyperbolic Guards

## Status

Accepted

## Context

Four numerical stability and geometric degeneracy hazards surfaced under extreme inputs across the hyperbolic geometry, discrete Riemannian differential geometry, and curvilinear vector calculus modules:

1. **Release-mode determinant aborts and near-rim precision loss in `Psu11` / `Psl2R`:** Under `[profile.release] panic = "abort"`, tight `1e-9` determinant `assert!` / `ensure_math!` guards in `Psu11` and `Psl2R` aborted when valid hyperbolic boosts near $|z| \to 1^-$ ($1 - |z| \in [10^{-15}, 10^{-9}]$) or large dilations ($\lambda \ge 30$) experienced 53-bit entry quantization drift in $|a|^2 - |b|^2$ or $\alpha\delta - \beta\gamma$. Chained extreme compositions could also overflow `det` to `Inf`, while `intrinsic_gaussian_curvature` clipped valid interior points at $1 - 10^{-9}$ and used a finite-difference stencil that degraded near the disk boundary. In addition, `geodesic_interior_angle` collapsed reflex polygon angles via `acos`, and `gauss_bonnet_triangle` depended on counterclockwise vertex winding.
2. **Geodesic billiard leaks at corners, diameters, exterior launches, and ideal cusps:** Near polygon vertices, translating the ray origin mapped adjacent walls within `1e-11` of $0$, producing `GeodesicDisk::Diameter` / `is_diameter` walls that ray-wall intersection routines skipped. Exact corner hits tied two walls without dihedral mirror reflection, `TwinBilliardSystem::set_launch_state` accepted exterior points, and ideal-polygon cusp escapes synthesized fake bounces or stalled behind the `ds.min(4.0)` frame step cap in `advance_reflections`.
3. **Obtuse cotangent negative weights and open-rim mean curvature spikes:** Standard extrinsic cotangent weights $\frac{1}{2}(\cot\alpha + \cot\beta)$ become negative across non-Delaunay interior diagonals (e.g. $168.58^\circ$ obtuse diamonds), violating the discrete maximum principle during explicit heat diffusion, while boundary vertices of flat open patches reported $O(1/h)$ mean curvature due to one-sided rim stencils.
4. **Coordinate chart singularities in `SurfaceAnalysis` and `vector_calculus::operators`:** Polar seams ($v \in \{0, \pi\}$ on `Sphere`) vanished $r_u \times r_v$ and $EG - F^2$, emitting `NaN`/`Inf` in `unit_normal`, `gaussian_curvature`, `mean_curvature`, and `metric_tensor_inverse`, while cylindrical ($\rho = 0$) and spherical ($r = 0$, $\theta \in \{0, \pi\}$) zero scale factors divided by zero in `gradient`, `curl`, and `laplacian`.

## Decision

1. **Compensated hyperbolic determinants, factored boosts, and fallible validation:**
   - Evaluate `Psu11::determinant`, `Su11Matrix::determinant`, and `Psl2R::determinant` with fused `mul_add` error compensation, factor $1 - r^2 = (1 - r)(1 + r)$ in boosts, clamp `DiskPoint::modulus` below `1.0_f64.next_down()`, return `Err(HyperbolicError::DegenerateIsometry)` on non-positive determinants, relax post-normalization invariants to `det > 0.5` across all 11 isometry call sites, and reset overflowed compositions cleanly to `identity()`.
   - Evaluate `intrinsic_gaussian_curvature` analytically from Liouville's identity ($K = -1$) on unclipped interior points, return full $[0, 2\pi)$ counterclockwise angles from `geodesic_interior_angle` via factored Möbius tangents $\frac{p - v}{(1 - |v|^2) - \bar{v}(p - v)}$, and normalize triangle orientation in `gauss_bonnet_triangle`.
2. **Complete geodesic billiard wall, corner, launch, and cusp handling:**
   - Store full `GeodesicDisk` walls on `BilliardTable`, validate interior launch positions in `TwinBilliardSystem::set_launch_state`, intersect both `OrthogonalArc` and `Diameter` segments with endpoint bounds and dihedral corner reflections in `hyperbolic::billiards` and `differential_geometry::hyperbolic::billiards_kernel`, return `Option<ExitHit>` so ideal-cusp escapes terminate without fake bounces, and step `advance_reflections` by full segment arc length.
3. **Intrinsic Delaunay edge flips, zero-allocation CFL substepping, and open-rim masking:**
   - Extract `cotangent_mesh/delaunay.rs` implementing Bobenko & Springborn (2007) isometric planar quad unfolding and intrinsic Delaunay edge flips for strictly convex interior quads with $\cot\alpha + \cot\beta < -10^{-5}$ (avoiding spurious `f32` quantization flips on co-circular structured grids), clamping any residual negative non-convex or boundary weights to `0.0`.
   - Substep `CotangentLaplacian::try_step_heat_euler` within explicit CFL bounds ($\Delta t_{\text{sub}} \alpha \max_i A_i^{-1}\sum_j w_{ij} \le 0.8$) using a stack buffer (`<= 4,096` vertices) for zero heap allocations under `VerifiedAllocator`.
   - Mask open-patch boundary vertices in `CotangentLaplacian::try_compute_mean_curvature` (returning `0.0` on boundary-only single triangles and propagating interior curvature on open patches) and smooth open-rim values in `riemannian_studio::mesh_gen::finalize_geometry`.
4. **Coordinate singularity guards in `SurfaceAnalysis` and `vector_calculus::operators`:**
   - Guard `det_g.abs() <= 1e-20` and zero normal cross products in `SurfaceAnalysis`, probing interior azimuth-paired offsets at polar seams and returning `(det, Matrix2::zeros())` in `metric_tensor_inverse`.
   - Guard scale factors `|h_i| <= 1e-12` across `gradient`, `divergence`, `curl`, and `laplacian` (including inner radial finite-difference evaluations).

## Consequences

- **Positive:** Eliminates all release-abort traps on valid near-rim hyperbolic boosts and overflowed compositions, restores exact corner retroreflection and cusp escape in geodesic billiards, guarantees discrete maximum-principle positivity and zero-allocation CFL stability on obtuse triangulations, eliminates artificial open-rim curvature spikes on flat patches, and removes `NaN`/`Inf` propagation at spherical and cylindrical singularities with zero public API signature drift (`api_baseline.json` unchanged).
- **Trade-offs:** `CotangentLaplacian` stores per-vertex boundary flags (`Vec<bool>`) at construction time so runtime `compute_mean_curvature` and `step_heat_euler` remain strictly zero-allocation.
