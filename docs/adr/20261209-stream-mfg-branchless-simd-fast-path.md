# ADR 20261209: Stream MFG Sweeps with Branchless SIMD Loops and Quadratic Fast Path

## Status

Accepted

## Context

Profiling `apps/oxidize-cli/examples/bench_mfg.rs` (`nx = 200`, `nt = 2000`, 100 Mann fixed-point iterations) showed that the 1D Mean-Field Game (MFG) solver in `engine_opt` was limited by four inner-loop and memory-bandwidth bottlenecks:

- `backward_hjb_sweep` (`crates/02_engines/engine_opt/src/mfg/hjb.rs`) and `forward_fp_sweep` (`crates/02_engines/engine_opt/src/mfg/fp.rs`) performed three `copy_from_slice` calls per macro time step instead of writing directly when `n_sub == 1` or ping-ponging slice references with `core::mem::swap` when `n_sub > 1`.
- `step_hjb_once` and `forward_fp_sweep` checked boundary indices (`i == 0`, `i + 1 == nx`) and early-returned on `!val.is_finite()` inside the spatial loop, while `max_hjb_wave_speed` and `fill_interface_velocities` used per-edge early-return finiteness guards, preventing LLVM SIMD auto-vectorization.
- `forward_fp_sweep` evaluated each interior donor-cell face flux twice via `StencilOperators::conservative_upwind_flux` and materialized a full 3.20 MB `m_cand` grid before running a separate three-pass `mann_blend_and_normalize` sweep.
- `FixedPointSolver::new` defaulted to `QuadraticHamiltonian` (`H(p) = p^2 / (2m)`), which routed every grid cell through the general branching `godunov_hamiltonian` routine.

## Decision

1. **Single-Face Donor-Cell Helper (`crates/02_engines/engine_pde/src/stencil.rs`)**:
   - Add `StencilOperators::donor_cell_face_flux(v_face, left, right)` with 4-part mathematical rustdoc and delegate `conservative_upwind_flux` to it.
2. **Defaulted Quadratic Hint (`engine_opt`, `domain_economics`)**:
   - Add a backwards-compatible defaulted `quadratic_coeff(&self) -> Option<f64>` method (returning `None`) with 4-part mathematical rustdoc to `MfgHamiltonian` (`engine_opt/src/mfg.rs`) and `Hamiltonian` (`domain_economics/.../mean_field/physics.rs`).
   - Implement `quadratic_coeff` on `QuadraticMfgHamiltonian` and `QuadraticHamiltonian` and forward it in `DomainHamiltonianAdapter` (`domain_economics/.../mean_field/solver.rs`).
3. **Zero-Copy Branchless HJB Sweep (`crates/02_engines/engine_opt/src/mfg/hjb.rs`)**:
   - Use `split_at_mut` for direct column-to-column writes when `n_sub == 1` and zero-copy `core::mem::swap` ping-pong across `work_a` and `work_b` when `n_sub > 1`.
   - Peel boundary cells `0` and `nx - 1` out of the interior loop `1..nx - 1`, dispatch quadratic Hamiltonians to the closed-form Godunov formula `0.5 * c * max(max(d_minus, 0)^2, min(d_plus, 0)^2)`, and track finiteness via a branchless integer exponent bitmask checked once after each loop.
   - Replace per-edge early returns in `max_hjb_wave_speed` with the same post-loop finiteness check.
4. **L1-Streaming Tiled Fokker-Planck Sweep (`crates/02_engines/engine_opt/src/mfg/fp.rs`, `mfg.rs`)**:
   - Stream candidate densities through two L1-resident `nx`-sized scratch slices (`work_a`, `work_b`) via `core::mem::swap`, avoiding all reads and writes to the 3.20 MB `m_cand` grid while preserving `mfg_1d_workspace_len` for backwards compatibility.
   - Peel boundaries `0` and `nx - 1`, evaluate each interior face flux once in stack-resident tiles (`FP_TILE = 64`), use 4-lane vectorizable reductions for mass summation and L1 residual accumulation, and fuse candidate normalization, Mann blending, non-negative clamping, and density normalization into a single per-column pass.
   - Replace per-edge early returns in `fill_interface_velocities` with a post-loop finiteness check.

## Consequences

- **Performance**: Cuts `bench_mfg` median runtime by >50% (from ~281 ms to ~132 ms in local release benchmarks) while preserving exact checksum parity (`u_sum=544168.683414`, `m_sum=99549.750000`), `#![no_std]` compatibility, zero `unsafe`, zero heap allocations under `VerifiedAllocator`, discrete unit mass within `1e-12`, and inviscid stability at `viscosity == 0.0`.
- **API Baseline**: Adds three strictly backwards-compatible public methods (`StencilOperators::donor_cell_face_flux`, `MfgHamiltonian::quadratic_coeff`, and `Hamiltonian::quadratic_coeff`), reflected in `apps/unified_verification/api_baseline/{engine_pde,engine_opt,domain_economics}.json`.
