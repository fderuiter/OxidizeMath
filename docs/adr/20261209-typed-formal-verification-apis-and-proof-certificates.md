# ADR 20261209: Redesign Formal Verification APIs with Typed Symbols, Validated CNF Views, and Proof Certificates

## Status

Accepted

## Context

An audit of `domain_cs::cs::formal_verification` identified six soundness and boundary defects rooted in raw CSR slices, sentinel-encoded NFA symbols, saturating 64-bit arithmetic, and uncertified `Unsat` verdicts:

1. **1-UIP Conflict Analysis (`sat.rs`)**: `analyze_conflict_1uip` cleared `seen[pivot_var]` before scanning `reasons[pivot_var]` on the next resolution iteration, re-marking `pivot_var` and inflating the active decision-level literal counter.
2. **Learned-Clause Arena Exhaustion (`sat.rs`)**: `solve_sat_in_place` capped learned clauses at `max_conflicts.min(512)` and assigned `learned[0]` with `reasons[var] = -1` once full, causing subsequent conflicts to treat propagated literals as decisions and derive false `SatStatus::Unsat` verdicts on satisfiable formulas.
3. **Non-Monotonic CSR Offsets (`sat.rs`, `smt_diff.rs`)**: Raw `(clause_lits, clause_offsets)` slices checked only the first and last offset entries (and `solve_smt_diff_cnf_in_place` panicked on empty `clause_offsets`), allowing subtraction underflow panics on non-monotonic offsets.
4. **Difference-Logic Saturation & Overflow (`smt_diff.rs`)**: `solve_diff_logic_in_place` used `i64::saturating_add`, masking negative cycles such as `x - x <= i64::MIN` as `SmtStatus::Sat` and panicking on satisfiable chains below `i64::MIN`; `solve_smt_diff_cnf_in_place` negated bounds with `-dc.bound - 1`, overflowing on `i64::MIN`.
5. **NFA Sentinel Collision (`automata.rs`)**: `NFA_EPSILON = u16::MAX` collided with input symbol `u16::MAX` in `nfa_accepts_in_place`, causing epsilon transitions to fire on literal `u16::MAX` inputs.
6. **Uncertified `Unsat` Verdicts**: Neither `solve_sat_in_place` nor `solve_diff_logic_in_place` exposed a zero-allocation witness or proof-checking hook to independently certify `Unsat` results.

## Decision

1. **Validated `CnfView<'a>` ([`cnf.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/cnf.rs))**: Introduce `CnfView::try_new(num_vars, clause_lits, clause_offsets)` enforcing `num_vars >= 1`, non-empty monotonic CSR offsets starting at `0` and ending at `clause_lits.len()`, and non-zero literals in `1..=num_vars`. Update `solve_sat_in_place` and `solve_smt_diff_cnf_in_place` to accept `&CnfView<'_>`.
2. **Typed `NfaSymbol` ([`automata.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/automata.rs))**: Replace `pub const NFA_EPSILON: u16` with `pub enum NfaSymbol { Epsilon, Literal(u16) }` on `NfaTransition.symbol`. We intentionally remove `NFA_EPSILON` without a backward-compatible sentinel shim so epsilon/literal collisions are unrepresentable at compile time across the full `0..=u16::MAX` alphabet.
3. **Typed Error Variants ([`error.rs`](../../crates/03_domains/domain_cs/src/error.rs))**: Extend `FormalVerificationError` with `InvalidInput { field, reason }` and `ArithmeticOverflow { operation, reason }`, automatically emitting structured `math_diagnostics::Diagnostic` metadata through `CsDomainError` and `oxidizemath::error::Error`.
4. **Arena-Compacted CDCL & 1-UIP Fix ([`sat.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/sat.rs), [`sat_clauses.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/sat_clauses.rs))**: Preserve `seen[pivot_var] = 1` across resolution steps, place a `backjump`-level literal in `learned[1]`, and compact learned clauses in-place inside `CsScratch` while retaining all trail-locked reason clauses and remapping `reasons` so `learned_id` is never `-1`.
5. **Exact `i128` Difference Logic & `!dc.bound` Negation ([`smt_diff.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/smt_diff.rs))**: Perform Bellman-Ford relaxation in `i128` with shift-centered projection to `i64` (returning `ArithmeticOverflow` if feasible spread exceeds `u64::MAX`), and negate difference bounds in DPLL(T) via overflow-free `!dc.bound`.
6. **Zero-Allocation Proof Certificates ([`proof.rs`](../../crates/03_domains/domain_cs/src/cs/formal_verification/proof.rs))**: Add optional `SatProofReport` RUP verification in `solve_sat_in_place` plus standalone `verify_rup_clause_in_place`, and optional `DiffUnsatWitness` negative-cycle extraction in `solve_diff_logic_in_place` plus standalone `verify_diff_unsat_witness`.
7. **Baseline & Documentation Synchronization**: Update [`docs/math_specs/domain_cs.md`](../math_specs/domain_cs.md), [`apps/math_explorer_gui/src/tabs/computer_science/formal_verification.rs`](../../apps/math_explorer_gui/src/tabs/computer_science/formal_verification.rs), and regenerate `apps/unified_verification/api_baseline/domain_cs.json` via `cargo run -p xtask -- regenerate-baseline`.

## Consequences

- **Positive**: Eliminates all six formal verification soundness and boundary defects at the type and algorithm level, enables independent zero-allocation verification of `SatStatus::Unsat` and `SmtStatus::Unsat` verdicts, and preserves zero heap allocations under `VerifiedAllocator` and `wasm32-unknown-unknown`.
- **Breaking (Intentional SemVer Change)**: `NFA_EPSILON` is removed in favor of `NfaSymbol`, `solve_sat_in_place` and `solve_smt_diff_cnf_in_place` accept `&CnfView<'_>`, `solve_sat_in_place` takes `Option<&mut SatProofReport>`, `solve_diff_logic_in_place` takes `Option<&mut DiffUnsatWitness<'_>>`, and `FormalVerificationError` gains `InvalidInput` and `ArithmeticOverflow` variants. All workspace consumers and `api_baseline` shards are updated in the same change.
