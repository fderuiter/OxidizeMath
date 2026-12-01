# `pure_logic_order`

`#![no_std]` zero-allocation discrete logic, automated reasoning, order theory, lattice theory, monotone Galois connections, t-norm fuzzy sets, and Pawlak rough sets in Tier 1 (`crates/01_pure`).

## 1. Overview & Architecture

- **Propositional AST & Tseitin CNF (`prop_ast`, `cnf`)**: Caller-slice DAG arenas (`PropArena`), non-recursive evaluation, finite-domain quantifiers (`forall_slice`, `exists_slice`), bounded induction verification, equisatisfiable Tseitin transformation (`tseitin_to_cnf`), and pigeonhole principle (`encode_pigeonhole`) encodings.
- **Watched-Literal DPLL & CDCL SAT (`sat_dpll`, `sat_cdcl`)**: Iterative Boolean constraint propagation, chronological watched-literal DPLL (`solve_dpll`), and 2-watched-literal 1-UIP Conflict-Driven Clause Learning (`solve_cdcl`) with strict conflict budgets and zero heap allocations.
- **First-Order Unification & SKI Combinators (`fol`, `ski`)**: Arena-indexed first-order terms and formulas, iterative Martelli-Montanari syntactic unification (`unify_terms`) with explicit occurs-check and configurable term-depth caps, and bounded normal-order SKI combinator reduction (`reduce_ski`).
- **Posets, Lattices, Galois Connections & Tarski Fixed Points (`poset`, `lattice`, `galois`)**: Finite `Poset` axiom verification, Hasse cover extraction, chains/antichains, `BoundedLattice` / `Lattice` / `DistributiveLattice` / `CompleteLattice` traits and finite verifiers, monotone `GaloisConnection` pairs, closure operators, and Knaster-Tarski least/greatest fixed-point solvers (`solve_tarski_lfp`, `solve_tarski_gfp`).
- **Fuzzy & Rough Sets (`fuzzy_rough`)**: Gödel, Product, and Łukasiewicz t-norm/t-conorm `FuzzySet` operations, $\alpha$-cuts, max-$T$ relation composition, and Pawlak `RoughSet` lower/upper approximations, boundary regions, and approximation accuracy.

## 2. Developer Instructions

```rust
use pure_logic_order::{
    CnfBuilder, DpllConfig, DpllScratch, Lit, SatOutcome, encode_pigeonhole, solve_dpll,
};

let mut offsets = [0usize; 32];
let mut lits = [Lit::pos(0); 96];
let mut row = [Lit::pos(0); 2];
let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
let vars = encode_pigeonhole(3, 2, &mut row, &mut builder).unwrap();
let cnf = builder.finish(vars).unwrap();

let mut assign = [0i8; 6];
let mut trail = [Lit::pos(0); 6];
let mut trail_lim = [0usize; 6];
let mut phase = [0u8; 6];
let mut clause_lits = [Lit::pos(0); 96];
let mut watch_head = [usize::MAX; 12];
let mut watch_next = [usize::MAX; 64];
let mut scratch = DpllScratch {
    assign: &mut assign,
    trail: &mut trail,
    trail_lim: &mut trail_lim,
    decision_phase: &mut phase,
    clause_lits: &mut clause_lits,
    watch_head: &mut watch_head,
    watch_next: &mut watch_next,
};
let mut model = [false; 6];
let out = solve_dpll(&cnf, DpllConfig { max_conflicts: 500 }, &mut scratch, &mut model).unwrap();
assert_eq!(out, SatOutcome::Unsat);
```
