# ADR 20261207: Create Standalone Tier 3 `domain_or` Crate with Combinatorial and DP Solvers

## Status

Accepted

## Context

Prior to this decision, OxidizeMath contained 35 workspace crates across five architectural tiers but lacked an Operations Research domain crate. Existing graph and optimization modules (`pure_math::graph_theory` and `engine_opt`) provided continuous Wardrop traffic equilibria, costless Edmonds-Karp max-flow, continuous Simplex LP, and `#![no_std]` dynamic programming (`DiscreteMdp`, `solve_infinite_horizon_dp`, `solve_finite_horizon_dp`), leaving discrete vehicle routing, minimum-cost network flows, shop/project scheduling, and stochastic inventory control unimplemented.

## Decision

1. **Create Isolated Tier 3 [`domain_or`](../../crates/03_domains/domain_or/README.md)**:
   - Establish `crates/03_domains/domain_or` (`Validated` maturity tier) depending strictly on Tier 0–2 engines (`math_diagnostics`, `math_memory`, `math_scalars`, `verified_engine`, `math_commons`, `engine_opt`) and `pure_math`, with zero sideways `domain_* -> domain_*` edges.
   - Provide `OrScratch` over `math_memory::OwnedByteArena` so all hot `*_in_place` solvers execute with zero heap allocations under `VerifiedAllocator`.
   - Organize solvers into four focused submodules:
     - `or::routing`: exact Held-Karp bitmask DP `TSP`, 2-opt tour improvement, Clarke-Wright parallel savings + 2-opt/relocate `CVRP`, and Solomon I1 insertion `VRPTW`.
     - `or::network`: exact $O(n^3)$ Hungarian/Kuhn-Munkres assignment, successive shortest paths min-cost flow over CSR residual networks, exact 0-1 knapsack DP, and 1-swap uncapacitated facility location.
     - `or::scheduling`: exact 2-machine flow-shop sequencing via Johnson's rule, topological `CPM`, disjunctive job-shop scheduling (`J || C_max`), and Serial Schedule Generation Scheme (`RCPSP`).
     - `or::inventory`: `EOQ`, `(Q, R)`, exact Wagner-Whitin dynamic lot-sizing, `DiscreteMdp`-backed `(s, S)` replenishment via `engine_opt::dp::solve_infinite_horizon_dp`, critical-fractile newsvendor (Gaussian and empirical), and Chen-Drezner-Ryan-Simchi-Levi bullwhip amplification ratios.
   - Define `RoutingError`, `NetworkFlowError`, `SchedulingError`, `InventoryError`, and `#[non_exhaustive]` `OrDomainError` implementing `math_diagnostics::Diagnostic`.
2. **Wire Feature-Isolated Facades and Verification Gates**:
   - Wire the `or` Cargo feature into `oxidizemath`, `math_explorer`, `math_explorer_gui`, `oxidize-cli`, and `markdown_tests`, keeping `or` isolated from all sibling `domain_*` crates.
   - Register `domain_or` and `or` in `dag_gate.rs`, `maturity.rs`, `xtask/src/features.rs`, `xtask/src/staged/tests.rs`, `api_drift/facade_context.rs`, `doc_audit/facade_imports.rs`, `doc_audit/math_contracts.rs`, `traceability.toml`, [`docs/math_specs/domain_or.md`](../math_specs/domain_or.md), and [`docs/architecture/system_overview.md`](../architecture/system_overview.md).
3. **Preserve SemVer Compatibility**:
   - Leave continuous Wardrop solvers in `pure_math` and Almgren-Chriss execution in `engine_opt` untouched.

## Consequences

- **Positive**: Downstream Rust users can enable `oxidizemath = { features = ["or"] }` to compile verified zero-allocation Operations Research solvers without pulling in unrelated scientific domains.
- **Positive**: Reuses `OwnedByteArena` and `engine_opt::dp::DiscreteMdp` directly without duplicating dynamic programming or linear algebra engines.
- **Trade-offs**: Workspace crate count increases from 35 to 36 crates (25 release crates), recorded across `traceability.toml`, `api_baseline.json`, and `Verification_Certificate.json`.
