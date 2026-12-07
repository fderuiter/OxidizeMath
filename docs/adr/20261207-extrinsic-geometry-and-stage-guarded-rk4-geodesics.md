# ADR 20261207: Extrinsic Cotangent Curvature, Figure-8 Klein Immersion, Welded Polar MCF, and Stage-Guarded RK4 Geodesics

## Status

Accepted

## Context

Four numerical geometry and geodesic solver defects degraded manifold curvature, non-orientable surface topology, spherical mean-curvature flow, and near-singularity Runge-Kutta geodesic integration inside `crates/01_pure/pure_math`:

1. **Extrinsic chord / intrinsic Delaunay stencil mismatch in `CotangentLaplacian`:** Following [ADR 20261130](20261130-intrinsic-delaunay-flips-and-hyperbolic-guards.md), `cotangent_mesh/delaunay.rs` unfolds obtuse interior quads into $\mathbb{R}^2$, flips diagonals across 3D dihedral hinges, and clamps CSR weights to non-negative values to enforce the discrete maximum principle for scalar PDEs. However, `CotangentLaplacian::try_compute_mean_curvature` multiplied those intrinsically flipped and clamped weights by ambient 3D chords $\mathbf{x}_j - \mathbf{x}_i$. Across a 3D dihedral fold adjacent to a flat coplanar 1-ring (or an unflipped non-convex obtuse coplanar 1-ring), the flipped chord or clamped negative cotangent broke planar vector cancellation $\sum_j w_{ij}(\mathbf{x}_j - \mathbf{x}_i) = \mathbf{0}$, synthesizing spurious mean curvature on flat patches.
2. **Orientable torus parameterization in `KleinBottle::position`:** `KleinBottle::position` in `surface.rs` omitted the $\sin(2v)$ figure-8 harmonic and evaluated an orientable Dehn-twisted torus without self-intersection, causing surface normals across $u = 0 \leftrightarrow 2\pi$ to preserve orientation ($\mathbf{n}_0 \cdot \mathbf{n}_{2\pi} = +1$) and routing `TwistedKlein` seam maps via a half-period shift instead of orientation reversal $(N_v - j) \bmod N_v$.
3. **Pinned polar caps in `MeanCurvatureFlow`:** On closed spherical grids (`closed_u && !closed_v`) spanning $v \in [0, \pi]$, coinciding azimuthal vertices at $j = 0$ and $j = N_v - 1$ yield $\mathbf{r}_u = \mathbf{0}$ and $\det g = 0$. Returning `Vector3::zeros()` whenever $|\det g| < 10^{-12}$ froze both poles during `MeanCurvatureFlow::step`, pinching evolving spheres into spindle singularities instead of shrinking homothetically.
4. **Silent zeroing of singular intermediate RK4 geodesic stages:** `GeodesicSystem::step_rk4` checked `is_halted` only before and after `RungeKutta4::step`, while `evaluate_geodesic_rhs` zeroed out derivatives (`out.zero_all()`) whenever an intermediate RK4 stage entered `!metric.is_regular_at(&pos)` (such as [ADR 0044](0044-geodesic-engine-and-relativity-tab.md)'s $r \le 1.02 R_s$ pre-horizon guard or $\sin\theta \le 10^{-4}$ polar guard). When Stage 4 crossed a guard while the $5/6$-weighted truncated endpoint remained inside the regular domain, `step_rk4` returned `GeodesicStepStatus::Advanced` with a corrupted state and quadratic metric norm.

## Decision

1. **Dual intrinsic / extrinsic CSR stencils on `CotangentLaplacian`:**
   - Assemble an unflipped, unclamped signed cotangent CSR stencil and mixed Voronoi inverse vertex areas from the initial manifold faces in `crates/01_pure/pure_math/src/pure_math/differential_geometry/cotangent_mesh/delaunay.rs` before running `flip_to_intrinsic_delaunay`.
   - Store the private unflipped extrinsic CSR fields (`ext_row_ptr`, `ext_col_idx`, `ext_weights`, `ext_inv_areas`) on `CotangentLaplacian` alongside the non-negative intrinsic Delaunay CSR stencil (`row_ptr`, `col_idx`, `weights`, `areas`, `inv_areas`).
   - Evaluate `try_compute_mean_curvature` and `mask_boundary_mean_curvature` exclusively on the unflipped signed extrinsic stencil with zero heap allocations, while keeping `apply`, `apply_at`, and `try_step_heat_euler` on the non-negative intrinsic Delaunay stencil.
2. **Non-orientable figure-8 immersion for `KleinBottle`:**
   - Implement the figure-8 immersion in `KleinBottle::position` with lobe scale $a = \frac{1}{2} R$, radial profile $R + a\bigl(\cos(u/2)\sin v - \sin(u/2)\sin(2v)\bigr)$, and vertical coordinate $z = a\bigl(\sin(u/2)\sin v + \cos(u/2)\sin(2v)\bigr)$.
   - Resolve global `(reverse_v, shift)` seam bijections in `detect_twisted_seam_map` so self-intersection points ($v \in \{0, \pi\}$) preserve an exact orientation-reversing bijection $(N_v - j) \bmod N_v$, and update seam tests in `pure_math` and `domain_biology`.
3. **Cotangent triangle-fan evolution for welded polar caps in `MeanCurvatureFlow`:**
   - Detect coincident polar rows ($j = 0$ and $j = N_v - 1$ when `closed_u && !closed_v` and intra-row spread $\le 10^{-9} \max(\|\mathbf{r}\|, 1)$), preserving existing central-difference behavior on non-coincident open latitude bands.
   - Evaluate the polar mean-curvature vector from the adjacent latitude ring ($j = 1$ or $N_v - 2$) via a Meyer mixed-Voronoi cotangent triangle fan (clamping to `Vector3::zeros()` if polar chords $< 10^{-12}$ or triangle areas $< 10^{-12}$) and apply identical velocity across all azimuthal slots on each polar row with zero heap allocations.
4. **Fail-closed stage-guarded RK4 geodesic stepping:**
   - Add a `pub(crate)` fallible stage helper `RungeKutta4::try_step_with` backed by `try_rk4_kernel` in `crates/01_pure/pure_math/src/pure_math/analysis/ode/solvers.rs` that aborts immediately and restores the initial state if any stage callback returns `false`.
   - Validate coordinate/velocity finiteness, `metric.is_regular_at(&pos)`, `metric.christoffel_at(&pos)`, and finite accelerations on every RK4 stage in `try_evaluate_geodesic_rhs`, rolling `state` back to `previous` and returning `GeodesicStepStatus::HaltedSingularity` in `GeodesicSystem::step_rk4` whenever any stage fails.
5. **Supply-chain security bump for `serde_json` (`1.0.157`):**
   - Raise workspace `serde_json` to `>= 1.0.157` (`Cargo.lock` `1.0.154 -> 1.0.157`) to remediate `RUSTSEC-2026-0649` (`RawValue` map validation bypass) and `RUSTSEC-2026-0650` (`RawValue` stack-overflow denial of service) without advisory suppressions.

## Consequences

- **Positive:** Restores machine-precision zero mean curvature ($|H| < 10^{-13}$) on flat coplanar 1-rings adjacent to 3D dihedral folds and obtuse non-convex quads without sacrificing scalar heat-diffusion positivity, restores true non-orientable normal reversal ($\mathbf{n}_0 \cdot \mathbf{n}_{2\pi} = -1$) on `KleinBottle`, evolves welded spheres homothetically across both poles without allocations, and eliminates near-horizon / near-pole RK4 state and norm corruption while keeping downstream micro-stepping (`refine_halt_4d`) and `api_baseline` public signatures 100% intact.
- **Trade-offs:** `CotangentLaplacian` stores a second private CSR stencil for extrinsic curvature evaluation at construction time so runtime `compute_mean_curvature` and `step_heat_euler` remain strictly zero-allocation under `VerifiedAllocator`.
