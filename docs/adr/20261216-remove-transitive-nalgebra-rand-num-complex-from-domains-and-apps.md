# 20261216 Remove Transitive `nalgebra`, Direct `rand`, and Direct `num-complex` from `03_domains`, `apps`, and `scientific_verification`

## Status

Accepted

## Context

Following PR #12a/3 (reordering `pure_math` above `02_engines` and promoting `#![no_std]` optimization kernels) and PR #12b/3 (splitting `domain_physics` into `domain_physics`, `domain_quantum`, and `domain_medical_physics`), third-party dependency leakage remained in Tier 3 domains, Tier 4 `scientific_verification`, and `apps/*`:

1. Ten `03_domains` manifests and `apps/math_explorer_gui` (plus `gui_workbench_*` crates) still enabled transitive `features = ["nalgebra"]` on `engine_linalg`, `engine_diffeq`, and `oxidizemath`.
2. `crates/04_bindings/scientific_verification` still depended directly on `nalgebra` and remained on `LEGACY_NALGEBRA_ALLOWLIST`.
3. `03_domains` and `apps/*` crates still declared direct `rand` and `num-complex` dependencies instead of routing through Tier 0 `math_rng` and `math_scalars`.
4. `engine_diffeq::kalman` and `engine_diffeq::ekf` helpers required `nalgebra::DMatrix`/`DVector` rather than native `math_scalars::{DenseMatrix, DenseVector}`.

## Decision

1. **Native `engine_diffeq` Kalman & EKF types**: Migrate `KalmanModel`, `KalmanSystem`, `KalmanFilter`, `KalmanFilterBuilder`, and EKF array helpers in `crates/02_engines/engine_diffeq` to `math_scalars::{DenseMatrix, DenseVector}` with `engine_linalg` dense operations.
2. **Fallible `math_scalars` companions**: Add `DenseMatrix::try_exp` and `DenseVector::try_dotc` alongside `exp` and `dotc` so every panicking public library method has a typed `Result` companion.
3. **Strip transitive `nalgebra` and direct `rand` / `num-complex` across `03_domains`, `apps/*`, and `scientific_verification`**:
   - Remove all `"nalgebra"` feature flags and direct `rand` / `num-complex` dependencies from `crates/03_domains/*/Cargo.toml`, `apps/*/Cargo.toml`, and `crates/04_bindings/scientific_verification/Cargo.toml`.
   - Migrate call sites to `math_scalars` (`DenseMatrix`, `DenseVector`, `Vec2`/`Vec3`/`Vec4`, `Point2`/`Point3`, `Mat2`/`Mat3`/`Mat4`, `Quat`, `Complex`/`Complex32`/`Complex64`), `engine_linalg`, and `math_rng` (`OxidizeRng`, `RngCore`, `sample_closed_open`, `sample_symmetric_open`, `sample_bounded_usize`, `sample_standard_normal_f64`).
   - Preserve all `Certified` `0.5.0` SemVer public API signatures (e.g., `domain_epidemiology`, `domain_medicine::clinical_trials`, `domain_quantum::quantum`, `pure_math`, and `math_commons`).
4. **Enforce policy in `dag_gate`**:
   - Remove `"scientific_verification"` from `LEGACY_NALGEBRA_ALLOWLIST`.
   - Add `"rand"` and `"num-complex"` to `FORBIDDEN_DOMAIN_AND_APP_DEPS` in `apps/unified_verification/src/dag_gate_dep_policy.rs`.
   - Track per-dependency features in `manifest_model.rs` and forbid transitive `"nalgebra"` feature flags in `03_domains` and `apps/*`.
5. **Lockfile duplicate family ceiling**: Keep `max_duplicate_crate_families = 36` and `max_host_duplicate_crate_families = 12` in `verification_whitelist.toml`; the remaining `rand` (`0.8.8` vs `0.10.4` from `proptest`) and `glam` (optional `nalgebra` dependency) families cannot be removed without breaking `Certified` `0.5.0` `pure_math` and optional `engine_linalg/nalgebra` SemVer compatibility.

## Consequences

- Zero `03_domains` or `apps` crates declare direct `nalgebra`, `rand`, or `num-complex` or enable transitive `"nalgebra"` features, enforced continuously by `dag_gate`.
- `scientific_verification` is completely migrated off `nalgebra` and removed from `LEGACY_NALGEBRA_ALLOWLIST`.
- Non-Certified (`Validated`/`Experimental`) API baseline shards are regenerated to reflect native `math_scalars`/`engine_linalg`/`math_rng` types, while all `Certified` `0.5.0` APIs remain locked with zero breaking changes.
