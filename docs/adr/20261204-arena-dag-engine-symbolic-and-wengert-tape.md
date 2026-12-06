# ADR 20261204: Arena Symbolic DAG Engine (`engine_symbolic`), `#![no_std]` + `alloc` AST Promotion, and Flat Wengert `ReverseTape`

## Status

Accepted

## Context

Prior to this decision, OxidizeMath lacked a `#![no_std]` symbolic canonicalization, exact differentiation, polynomial factorization, and reverse-mode automatic differentiation engine in Tier 2 (`02_engines`):

1. **Unsimplified AST Bytecode & `std`-Locked `math_commons::ast`**: `math_commons::ast` was gated on `#[cfg(feature = "std")]`, forcing `oxidize_wasm` to pull `math_commons/std` on `wasm32-unknown-unknown`, while unsimplified user formulas (such as `0 * x + 1 * x`) emitted redundant bytecode instructions and verbose WGSL kernels.
2. **Case-Insensitive Axis Collision in AST Codegen & LaTeX**: `math_commons::ast` matched bound axis names case-insensitively before checking parameter tables, causing uppercase physical parameters (`T`, `X`, `Y`, `Z`, such as temperature `T = 300.0` in `a * exp(-x / T)`) to collide with lowercase spatial/temporal axes (`t`, `x`, `y`, `z`).
3. **Hardcoded Custom Metric Christoffel Placeholders & Hand-Rolled Backpropagation**: Custom radial-lapse $f(r)$ and wormhole shape $b(l)$ sandboxes in `math_explorer_gui` fell back to hardcoded `SchwarzschildBlackHole` and `MorrisThorneWormhole` Christoffel symbols instead of differentiating user expressions, while neural and differentiable-rendering models across `domain_ai` and `domain_climate` relied on ad-hoc layer-specific gradient routines.

## Decision

1. **Promote `math_commons::ast` to `#![no_std]` + `alloc` and Fix Symbol Precedence**:
   - Gate [`math_commons::ast`](../../crates/01_pure/math_commons/src/ast/mod.rs) on `#[cfg(feature = "alloc")]` using `libm`-backed scalar kernels and slice-based parameter/variable APIs while preserving `#[cfg(feature = "std")]` `HashMap` wrappers for SemVer compatibility, switching [`oxidize_wasm`](../../crates/04_bindings/oxidize_wasm/Cargo.toml) to `math_commons/alloc`.
   - Enforce case-sensitive explicit axis matching and parameter-first resolution for uppercase identifiers (`T`, `X`, `Y`, `Z`) across [`compiled.rs`](../../crates/01_pure/math_commons/src/ast/compiled.rs), [`codegen.rs`](../../crates/01_pure/math_commons/src/ast/codegen.rs), and [`latex.rs`](../../crates/01_pure/math_commons/src/ast/latex.rs).
2. **Create `#![no_std]` Tier 2 [`engine_symbolic`](../../crates/02_engines/engine_symbolic/README.md) (`default = []`)**:
   - Implement hash-consed [`ArenaDag`](../../crates/02_engines/engine_symbolic/src/dag/arena_dag.rs) inside `ByteArena` (`SolverWorkspace`) with bottom-up constant folding, algebraic canonicalization, iterative memoized higher-order partial differentiation, and `alloc`-gated `Expr` / `CompiledExpr` bridges, wired into `oxidize_wasm`, `volumetric_studio/compute_wgsl.rs`, and `sensitivity.rs`.
   - Implement arena-backed univariate polynomial division, Euclidean GCD, Yun square-free factorization, Sylvester resultants, and Sturm real-root isolation in `engine_symbolic::poly`, alongside ring/field division and Euclidean GCD helpers on [`Polynomial<T>`](../../crates/01_pure/pure_math/src/pure_math/algebra/polynomial.rs).
   - Implement symbolic Christoffel evaluators ([`SymbolicLapseConnection4D`](../../crates/03_domains/domain_physics/src/physics/high_energy/general_relativity/custom_christoffel.rs) and `SymbolicWormholeConnection3D`) in `domain_physics` and wire them into [`relativity/inspector/sandbox.rs`](../../apps/math_explorer_gui/src/tabs/relativity/inspector/sandbox.rs).
3. **Unify Backpropagation onto Zero-Allocation `ReverseTape<T>`**:
   - Implement `RealField`-generic [`ReverseTape`](../../crates/02_engines/engine_symbolic/src/tape/wengert.rs) over `SolverWorkspace` supporting scalar, dense affine/matmul, `LayerNorm`, `Softmax`, scaled dot-product attention, volumetric NeRF ray marching, and 2D Gaussian splatting pullbacks with zero heap allocations.
   - Migrate `TwoLayerMLP`, `Autoencoder`, `Predictor`, `Transformer`, `VolumetricRadianceNeRF` (`DifferentiableNeRF`), and `gaussian_splatting/optimization.rs` onto `ReverseTape<T>`.

## Consequences

- **Positive**: Embedded, bare-metal (`thumbv7em-none-eabihf`), and WebAssembly targets gain zero-allocation symbolic DAG simplification, memoized differentiation, Sturm polynomial root isolation, and generic reverse-mode AD without pulling `std`, keeping `@oxidizemath/wasm <= 256,000` bytes.
- **Positive**: Custom spacetime sandboxes evaluate exact analytical Christoffel symbols for arbitrary radial-lapse and wormhole formulas (e.g., Reissner-Nordström to `< 1e-9` accuracy with zero hot-loop allocations), and all five neural/rendering models achieve `< 1e-6` gradient parity with zero heap allocations under `VerifiedEngine::run_verified`.
- **Neutral**: Workspace member count advances from `33` to `34` crates (`22 -> 23` release crates, `12 -> 13` mathematical specification crates), recorded across [`system_overview.md`](../architecture/system_overview.md), [`traceability.toml`](../../traceability.toml), and [`api_baseline.json`](../../apps/unified_verification/api_baseline.json).
