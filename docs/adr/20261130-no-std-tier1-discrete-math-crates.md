# ADR 20261130: Modular `#![no_std]` Tier 1 Discrete Mathematics Crates (`pure_logic_order`, `pure_combinatorics`, `pure_coding`) and Zero-Copy `engine_linalg` CSR Bridges

## Status
Accepted (2026-11-30; extends [ADR 20261125](20261125-metadata-driven-tier-migration.md), [ADR 20261126](20261126-bytemuck-byte-arena-and-solver-workspaces.md), [ADR 20261127](20261127-dynamic-no-std-bare-metal-ci-gate.md), and [ADR 20261127](20261127-enforce-tier-dag-and-kernel-promotion.md))

## Context

Prior to this decision, OxidizeMath's discrete mathematics coverage in `crates/03_domains/pure_math` relied on `std` heap allocations (`Vec`, `HashMap`, `petgraph::Graph`) and lacked dedicated zero-allocation `#![no_std]` primitives for automated reasoning, order/lattice theory, spectral combinatorics, matroid optimization, and algebraic error-correcting codes:

1. **Logic & Order Gaps:** `pure_math::logic` contained only boxed/iterator quantifier closures and a toy `verify_induction` loop, with no propositional/FOL arenas, Tseitin CNF conversion, watched-literal DPLL/CDCL SAT solvers, syntactic unification, SKI combinator reduction, finite posets/lattices, Galois connections, Knaster-Tarski fixed points, or fuzzy/rough sets.
2. **`petgraph`-Coupled Network Metrics & Missing Combinatorics:** `pure_math::graph_theory::parameters::network_metrics` invoked `petgraph::algo::dijkstra` (`HashMap` per vertex) even for unweighted BFS metrics, and the workspace lacked `#![no_std]` CSR graphs/hypergraphs, combinatorial/normalized Laplacians, Cheeger conductance bounds, matroid greedy/intersection solvers, exact checked enumerative sequences, truncated OGF/EGF series, Ramsey witness search, and Steiner/BIBD block designs.
3. **Missing Algebraic Coding Theory:** Extension fields $\mathbb{F}_{p^m}$ / $\mathbb{F}_{2^m}$, $[n, k, d]_q$ linear/cyclic codes, Hamming $[7, 4, 3]_2$, Binary Golay $[23, 12, 7]_2$, and Berlekamp-Massey Reed-Solomon $[15, 11, 5]_{16}$ decoders were absent from the `#![no_std]` substrate.

## Decision

1. **Create Three `#![no_std]` Tier 1 Crates under `crates/01_pure/`:**
   - **`pure_logic_order`**: Caller-slice `PropArena` and `TermArena`/`FolFormulaArena`, Tseitin CNF and `encode_pigeonhole`, 2-watched-literal DPLL (`solve_dpll`) and conflict-budgeted 1-UIP CDCL (`solve_cdcl`), iterative Martelli-Montanari `unify_terms` (occurs-check + depth cap), bounded normal-order SKI reduction, `Poset` (Hasse covers, chains/antichains), `BoundedLattice`/`Lattice`/`DistributiveLattice`/`CompleteLattice`, `GaloisConnection`, closure operators, `solve_tarski_lfp`/`solve_tarski_gfp`, t-norm `FuzzySet`, and Pawlak `RoughSet`.
   - **`pure_combinatorics`**: Validated `CsrGraph` and `CsrHypergraph` views, `#![no_std]` BFS centrality/diameter/clustering kernels, dense and CSR combinatorial ($L = D - A$) and normalized ($\mathcal{L} = I - D^{-1/2} A D^{-1/2}$) Laplacians, `#![no_std]` cyclic Jacobi symmetric eigensolver (`solve_symmetric_jacobi`), Fiedler connectivity $\lambda_2$ & Cheeger inequality verifier (`verify_cheeger_bounds`), `Matroid` (`UniformMatroid`, `GraphicMatroid`, `LinearMatroid`, `BinaryLinearMatroid`) with `solve_matroid_greedy` and Edmonds' `solve_matroid_intersection`, checked `u128` Catalan/Stirling/Bell/binomial/derangement sequences, truncated OGF/EGF arithmetic, bounded Ramsey witness search, and Steiner/BIBD `BlockDesign` verifiers (`fano_plane_bibd`, `affine_plane_sts9`).
   - **`pure_coding`**: `FiniteField`, `GfPrime<P>`, quotient extension fields `GfExtField<P, M>`, carry-less binary fields `Gf2m<M, POLY>` (`Gf4`, `Gf8`, `Gf16`, `Gf256Prim`), slice-backed polynomial arithmetic, `LinearCode` with coset-leader `solve_syndrome_decode` and `Hamming74Code`, `CyclicCode` and perfect `Golay23Code` ($[23, 12, 7]_2$), and narrow-sense Reed-Solomon (`Rs1511Gf16` $[15, 11, 5]_{16}$) with `solve_berlekamp_massey` + Chien + Forney decoding.
2. **Preserve Strict Five-Tier Downward DAG (`04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`):**
   - Register `tier = "01_pure"` (`TierKind::Pure01`) in `oxidize_core::workspace_meta` and `unified_verification::dag_gate` so `xtask check-no-std` automatically audits all three crates across `wasm32-unknown-unknown` and bare-metal `thumbv7em-none-eabihf` without adding external Cargo dependencies.
   - Provide zero-copy `csr_graph_as_matrix_view`, `csr_laplacian_into_view`, `solve_laplacian_eigen_jacobi`, and `solve_normalized_laplacian_eigen_jacobi` in `engine_linalg::graph_bridge` (`02_engines -> 01_pure`).
3. **Domain Decoupling & Unified Facade Re-Exports:**
   - Delegate `pure_math::logic::verify_induction` to `pure_logic_order::verify_bounded_induction` and decouple `pure_math::graph_theory::parameters::network_metrics` from `petgraph::algo::dijkstra` via `Graph::to_csr_buffers` + `CsrGraph` while preserving existing signatures.
   - Re-export `pure_logic_order`, `pure_combinatorics`, `pure_coding`, their typed errors (`LogicOrderError`, `CombinatoricsError`, `CodingError`), and `graph_bridge` across `pure_math`, `oxidizemath`, and `math_explorer`.

## Consequences

- **Positive:** Embedded (`thumbv7em-none-eabihf`), `wasm32`, and host consumers gain certified zero-allocation (`VerifiedAllocator` `MEMORY_LOCK`) SAT, unification, lattice/Galois, spectral CSR graph, matroid, and Reed-Solomon/Golay coding primitives with zero new external runtime dependencies.
- **Neutral:** Workspace crate count advances from `33` to `36` (`22` to `25` release crates), recorded across `traceability.toml`, `docs/architecture/system_overview.md`, and `apps/unified_verification/api_baseline.json`.
