// [cite:cs]
//! Formal verification solvers: Tseitin `CNF`, validated `CnfView`, watched-literal `CDCL` `SAT`
//! with optional RUP checking, difference-logic `SMT` with negative-cycle witnesses, typed
//! `DFA`/`NFA` automata, and `CTL`/`LTL` Kripke model checkers.

/// Arena-backed `DFA`/`NFA` simulation, epsilon-closure, and product emptiness checking.
pub mod automata;
/// Validated CSR `CNF` formula view.
pub mod cnf;
/// Zero-allocation RUP and difference-logic negative-cycle proof verification.
pub mod proof;
/// Tseitin `CNF` circuit encoding and watched-literal `CDCL` `SAT` solver.
pub mod sat;
mod sat_clauses;
/// Difference-logic `SMT` (`QF_IDL`) Bellman-Ford and lazy `DPLL(T)` solver.
pub mod smt_diff;
/// Kripke structure `CTL` fixpoint model checking and `LTL` Büchi/lasso counterexample search.
pub mod temporal;
mod tseitin;

pub use automata::{
    DfaView, NfaSymbol, NfaTransition, NfaView, dfa_accepts, dfa_is_empty_in_place,
    dfa_product_empty_in_place, nfa_accepts_in_place,
};
pub use cnf::CnfView;
pub use proof::{
    DiffUnsatWitness, SatProofReport, verify_diff_unsat_witness, verify_rup_clause_in_place,
};
pub use sat::{Gate, SatStatus, TseitinSummary, solve_sat_in_place, tseitin_encode_in_place};
pub use smt_diff::{
    DiffConstraint, SmtStatus, solve_diff_logic_in_place, solve_smt_diff_cnf_in_place,
};
pub use temporal::{
    CtlNode, KripkeView, LtlCheckResult, LtlProperty, check_ctl_in_place, check_ltl_in_place,
};
