# 20261208 — Owned Native Matrix & Geometry Types and Direct `nalgebra` Removal

## Status

Accepted

## Context

Previously, `pure_math` (Tier 1), eight domain/app crates (`domain_epidemiology`, `domain_applied`, `domain_biology`, `domain_engineering`, `domain_climate`, `domain_physics`, `domain_ai`, and `math_explorer_gui`), and the `oxidizemath` facade (Tier 4) depended directly on `nalgebra` for dynamic dense matrices/vectors (`DMatrix`/`DVector`), fixed-size 2D/3D/4D geometry (`Vector2`/`Vector3`/`Vector4`/`Point2`/`Point3`/`Matrix2`/`Matrix3`/`Matrix4`/`UnitQuaternion`/`SVector`/`SMatrix`), and symmetric eigensolves (`SymmetricEigen`).

Because `nalgebra` was allowlisted via `LEGACY_DIRECT_NALGEBRA_ALLOWLIST` in `apps/unified_verification/src/dag_gate.rs` and unconditionally required by `pure_math`, it leaked third-party types across every tier's public API, prevented pure `#![no_std]` / WASM-minimal builds without `nalgebra`, and duplicated numerical linear algebra infrastructure already provided by `engine_linalg`.

## Decision

1. **Tier 0 (`math_scalars`) Native Owned Types (`#![no_std]`)**:
   - Introduce fixed-size geometry types (`Vec2`, `Vec3`, `Vec4`, `Point2`, `Point3`, `Mat2`, `Mat3`, `Mat4`, `Quat`, `StaticVec<T, N>`, `StaticMat<T, N>`) unconditionally in `#![no_std]` with optional `serde` support.
   - Introduce `alloc`-gated dynamic linear algebra containers (`DenseMatrix<T>`, `DenseVector<T>`) with row-major storage, arithmetic, indexing, and small dense solvers.
2. **Tier 2 (`engine_linalg`) Re-exports, Dense Wrappers, and Feature-Gated Interop**:
   - Re-export all native geometry and `alloc`-gated `DenseMatrix`/`DenseVector` types at the crate root.
   - Provide `dense_ops` wrappers around `engine_linalg`'s LU, Cholesky, SVD, QR/least-squares, Tikhonov, symmetric Jacobi, and Francis real-Schur solvers.
   - Gate `nalgebra` conversion traits (`IntoNalgebra`/`FromNalgebra`) behind `#[cfg(feature = "nalgebra")]`.
3. **Tier 1 (`pure_math`), Tier 3 (`domain_*`), Tier 4 (`oxidizemath`), and `math_explorer_gui` Migration**:
   - Migrate `pure_math` public signatures to native `math_scalars` types, making `nalgebra` an optional feature (`nalgebra = { workspace = true, optional = true }`), and add zero-allocation `Optimizer::update_slice` for slice-backed callers.
   - Replace `nalgebra::SymmetricEigen::new` in `domain_physics::physics::quantum::schrodinger` with `engine_linalg::symmetric_eigen_jacobi`.
   - Remove `nalgebra = { workspace = true }` from all 8 previously allowlisted manifests.
   - Expose native matrix/geometry types unconditionally in `oxidizemath::prelude` and gate `nalgebra` interop behind a dedicated `nalgebra` feature.
4. **DAG Gate Ratchet (`apps/unified_verification/src/dag_gate.rs`)**:
   - Remove `LEGACY_DIRECT_NALGEBRA_ALLOWLIST` and enforce `nalgebra` in `FORBIDDEN_DOMAIN_AND_APP_DEPS` across all Tier 3 domains and `apps/*`.

## Consequences

- `math_scalars`, `engine_linalg`, `pure_math`, and `oxidizemath` (default and `--features pure_math`) compile without `nalgebra` on native, `thumbv7em-none-eabihf` (`#![no_std]`), and `wasm32-unknown-unknown`.
- Public signatures in `pure_math` and `oxidizemath` now use owned OxidizeMath types (`DenseMatrix`, `DenseVector`, `Vec2`..`Vec4`, `Point2`, `Point3`, `Mat2`..`Mat4`, `Quat`, `StaticVec`, `StaticMat`); the sharded `api_baseline/*.json` snapshots are regenerated accordingly.
- Any future attempt to add a direct `nalgebra` dependency to a Tier 3 domain crate or `apps/*` crate is rejected by `unified_verification check-dag`.
