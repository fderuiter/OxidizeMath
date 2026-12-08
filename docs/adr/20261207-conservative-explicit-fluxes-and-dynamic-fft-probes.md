# ADR 20261207: Conservative Explicit Fluxes, Trapezoidal Manifold Stencils, and Dynamic 64x64 Lenia FFT Probes

## Status

Accepted

## Context

Five numerical and structural defects affected spatial solvers in `domain_biology` and the Lenia regime cartographer in `math_explorer_gui`:

1. `MaskedFiniteDifference2D::step_fused` and `MaskedFiniteDifference2D::try_step_advected_fused` divided `Free` cell updates by species- and cell-dependent `1.0 + alpha` Patankar denominators, violating stoichiometric `u + v` conservation and sealed wind-tunnel tracer conservation, while omitting reflective boundaries for unpinned species at `EmitterU` and `EmitterV` faces.
2. `LaplaceBeltramiDiffusion2D` divided `OpenNeumann` boundary fluxes by full cell widths instead of half-cell edge and quarter-cell corner control volumes, clamped tangential differences on edges without one-sided scaling, weighted `surface_integral` uniformly, read only azimuth `i = 0` at `PolarSphere` poles, and silently clamped `eff_dt` in `step_fused` while `TuringSystem::time` advanced by the full unclamped `dt`.
3. `SpatialSchnakenbergKinetics::add_reaction_batch` split `rates.grid` at `state.grid_size()` without checking `rates.num_species() >= 2`.
4. `evaluate_lenia_probe_32` clamped downsampled seed radii at `10.5` while scaling kernel radii up to `15.0` on a `32x32` torus, breaking scale invariance for `Orbium` at radii `R > 16.0`.
5. `LeniaCartographer` seeded `initial_state` once at `base_radius` and reused it across `radius` sweeps without reseeding or scaling blob thresholds quadratically.

## Decision

1. **Conservative Face-Centered Fluxes & CFL Substepping (`fd2d/mask.rs`, `fd2d/advection.rs`, `diffusion/mod.rs`, `morphogenesis/mod.rs`, `morphogenesis/advection.rs`)**:
   - Replace `1.0 + alpha` denominators with conservative explicit face-centered diffusive and upwind advective fluxes using a shared time step across coupled species.
   - Reflect both diffusive and advective fluxes across `ZeroFluxWall` faces and across `EmitterU`/`EmitterV` faces for unpinned species.
   - Add defaulted CFL substepping hooks (`SpatialDiffusion::explicit_substep_plan` and `AdvectedSpatialDiffusion::explicit_advected_substep_plan`) so `TuringSystem::step` and `TuringSystem::try_step_advected` reuse pre-allocated double buffers with zero heap allocations and advance `TuringSystem::time` by exact integrated physical time.
2. **Trapezoidal `OpenNeumann` Control Volumes, `PolarSphere` Synchronization & Ping-Pong Substepping (`laplace_beltrami/stencil.rs`, `laplace_beltrami/mod.rs`)**:
   - Weight `OpenNeumann` edge nodes by `0.5` and corner nodes by `0.25` in both divergence stencils and `surface_integral`, and apply one-sided tangential derivatives on `OpenNeumann` edges for mixed contravariant metric terms so trapezoidal surface mass is conserved and `cos(u)` achieves `O(du^2 + dv^2)` boundary convergence.
   - Average all azimuthal samples on north and south polar rings in `DiffusionModel::apply`, `SpatialDiffusion::map_diffusion`, and `step_fused`.
   - Pre-allocate a ping-pong scratch buffer inside `LaplaceBeltramiDiffusion2D::from_surface` so standalone `step_fused` substeps execute with zero heap allocations up to a deterministic cap (`256`).
3. **Batch Stride Validation (`morphogenesis/spatial_reaction.rs`)**:
   - Guard `SpatialSchnakenbergKinetics::add_reaction_batch` on `rates.num_species() >= 2` and split `rates.grid` at `rates.grid_size()`.
4. **Dynamic `64x64` Stack-Buffered Lenia Probes & Radius-Sweep Reseeding (`lenia/fft_radix2.rs`, `lenia/fft_probe.rs`, `lenia/mod.rs`, `apps/math_explorer_gui/src/tabs/morphogenesis/lenia/atlas.rs`)**:
   - Generalize radix-2 2D FFT and Hermitian convolution to fixed `32x32` (`1024`) and `64x64` (`4096`) stack buffers with zero heap allocations.
   - Dispatch `evaluate_lenia_probe_32` to `evaluate_lenia_probe_64` whenever `seed_radius > 16.0 || kernel_radius > 16.0` and scale blob mass thresholds quadratically with radius.
   - Reseed at each swept radius in `LeniaCartographer::evaluate_cell` during `radius` sweeps so canonical `Orbium` remains classified as `StableSoliton` from `R = 13.0` through `R = 32.0`.

## Consequences

- Masked reaction-diffusion and walled advection hold conserved mass drift below `1e-12` relative error over 200 steps with zero heap allocations.
- `LaplaceBeltramiDiffusion2D` achieves second-order boundary accuracy on `[0, pi]^2`, exact trapezoidal divergence conservation on non-orthogonal curved patches, azimuthally uniform polar updates, and exact physical clock tracking on `TuringSystem`.
- All existing `Certified` public signatures remain backward-compatible; additive `64x64` probe helpers and defaulted trait hooks are recorded in `apps/unified_verification/api_baseline/domain_biology.json`.
