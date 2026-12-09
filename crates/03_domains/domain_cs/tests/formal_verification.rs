//! Verification tests for Tseitin CNF, validated `CnfView`, watched-literal CDCL SAT,
//! difference-logic SMT, typed `NfaSymbol` automata, CTL, and LTL.

use domain_cs::cs::CsScratch;
use domain_cs::cs::formal_verification::{
    CnfView, CtlNode, DfaView, DiffConstraint, Gate, KripkeView, LtlProperty, NfaSymbol,
    NfaTransition, NfaView, SatProofReport, SatStatus, SmtStatus, check_ctl_in_place,
    check_ltl_in_place, dfa_accepts, dfa_is_empty_in_place, dfa_product_empty_in_place,
    nfa_accepts_in_place, solve_diff_logic_in_place, solve_sat_in_place,
    solve_smt_diff_cnf_in_place, tseitin_encode_in_place,
};

#[test]
fn test_tseitin_and_cdcl_sat_unsat() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    // Satisfiable circuit: (x0 XOR x1) AND (NOT x1)
    let gates = [
        Gate::Input,
        Gate::Input,
        Gate::Xor(0, 1),
        Gate::Not(1),
        Gate::And(2, 3),
    ];
    let mut lits = [0_i32; 64];
    let mut offs = [0_usize; 32];
    let sum = tseitin_encode_in_place(&gates, 4, &mut lits, &mut offs).unwrap();
    let cnf = CnfView::try_new(
        sum.num_vars,
        &lits[..sum.num_lits],
        &offs[..=sum.num_clauses],
    )
    .unwrap();
    let mut model = [0_i8; 5];
    let st = solve_sat_in_place(&cnf, 128, &mut model, None, &mut scratch).unwrap();
    assert_eq!(st, SatStatus::Sat);
    assert_eq!(model[0], 1);
    assert_eq!(model[1], -1);

    // Unsatisfiable 3-pigeon / 2-hole CNF (6 variables: p_ij for i in 0..3, j in 0..2).
    let php_lits = [
        1, 2, 3, 4, 5, 6, -1, -3, -1, -5, -3, -5, -2, -4, -2, -6, -4, -6,
    ];
    let php_offs = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18];
    let php_cnf = CnfView::try_new(6, &php_lits, &php_offs).unwrap();
    let mut php_model = [0_i8; 6];
    let mut proof = SatProofReport::default();
    let php_st = solve_sat_in_place(
        &php_cnf,
        256,
        &mut php_model,
        Some(&mut proof),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(php_st, SatStatus::Unsat);
    assert!(proof.unsat_certified);
    assert!(proof.verified_lemmas >= 1);
}

#[test]
fn test_difference_logic_smt() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let sat_cs = [
        DiffConstraint {
            x: 0,
            y: 1,
            bound: 3,
        },
        DiffConstraint {
            x: 1,
            y: 2,
            bound: -1,
        },
        DiffConstraint {
            x: 2,
            y: 0,
            bound: -1,
        },
    ];
    let mut vals = [0_i64; 3];
    assert_eq!(
        solve_diff_logic_in_place(3, &sat_cs, &mut vals, None, &mut scratch).unwrap(),
        SmtStatus::Sat
    );
    for c in &sat_cs {
        assert!(i128::from(vals[c.x]) - i128::from(vals[c.y]) <= i128::from(c.bound));
    }

    let unsat_cs = [
        DiffConstraint {
            x: 0,
            y: 1,
            bound: 1,
        },
        DiffConstraint {
            x: 1,
            y: 2,
            bound: 1,
        },
        DiffConstraint {
            x: 2,
            y: 0,
            bound: -3,
        },
    ];
    assert_eq!(
        solve_diff_logic_in_place(3, &unsat_cs, &mut vals, None, &mut scratch).unwrap(),
        SmtStatus::Unsat
    );
}

#[test]
fn test_dpll_t_difference_logic_and_i64_min_negation() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let atoms = [
        (
            1,
            DiffConstraint {
                x: 0,
                y: 1,
                bound: -1,
            },
        ),
        (
            2,
            DiffConstraint {
                x: 1,
                y: 0,
                bound: 0,
            },
        ),
    ];
    let mut bmod = [0_i8; 2];
    let mut imod = [0_i64; 2];
    let unsat_cnf = CnfView::try_new(2, &[1, 2], &[0, 1, 2]).unwrap();
    let r_unsat = solve_smt_diff_cnf_in_place(
        &unsat_cnf,
        2,
        &atoms,
        16,
        &mut bmod,
        &mut imod,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(r_unsat, SmtStatus::Unsat);

    let sat_cnf = CnfView::try_new(2, &[1, 2], &[0, 2]).unwrap();
    let r_sat =
        solve_smt_diff_cnf_in_place(&sat_cnf, 2, &atoms, 16, &mut bmod, &mut imod, &mut scratch)
            .unwrap();
    assert_eq!(r_sat, SmtStatus::Sat);
}

#[test]
fn test_dpll_t_i64_min_negation_no_overflow() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let mut imod = [0_i64; 2];
    // Negating an atom with bound = i64::MIN must not overflow (uses !i64::MIN == i64::MAX).
    let min_atom = [(
        1,
        DiffConstraint {
            x: 0,
            y: 1,
            bound: i64::MIN,
        },
    )];
    let neg_cnf = CnfView::try_new(1, &[-1], &[0, 1]).unwrap();
    let mut bmod1 = [0_i8; 1];
    let r_neg = solve_smt_diff_cnf_in_place(
        &neg_cnf,
        2,
        &min_atom,
        8,
        &mut bmod1,
        &mut imod,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(r_neg, SmtStatus::Sat);
    assert_eq!(bmod1[0], -1);
    assert!(i128::from(imod[1]) - i128::from(imod[0]) <= i128::from(i64::MAX));
}

#[test]
fn test_dfa_nfa_typed_symbols_and_product_emptiness() {
    let mut scratch = CsScratch::with_capacity(64 * 1024);
    let dfa_even = DfaView {
        num_states: 2,
        alphabet_size: 2,
        start: 0,
        transitions: &[0, 1, 1, 0],
        accepting: &[1, 0],
    };
    let dfa_odd = DfaView {
        num_states: 2,
        alphabet_size: 2,
        start: 0,
        transitions: &[0, 1, 1, 0],
        accepting: &[0, 1],
    };
    assert!(dfa_accepts(&dfa_even, &[1, 0, 1]).unwrap());
    assert!(!dfa_accepts(&dfa_even, &[1, 0]).unwrap());
    assert!(!dfa_is_empty_in_place(&dfa_even, &mut scratch).unwrap());
    assert!(dfa_product_empty_in_place(&dfa_even, &dfa_odd, &mut scratch).unwrap());

    // NFA with epsilon transition AND literal u16::MAX transition: u16::MAX must not fire epsilon.
    let nfa = NfaView {
        num_states: 4,
        start: 0,
        transitions: &[
            NfaTransition {
                from: 0,
                symbol: NfaSymbol::Epsilon,
                to: 1,
            },
            NfaTransition {
                from: 1,
                symbol: NfaSymbol::Literal(0),
                to: 2,
            },
            NfaTransition {
                from: 1,
                symbol: NfaSymbol::Literal(u16::MAX),
                to: 3,
            },
        ],
        accepting: &[0, 0, 1, 1],
    };
    assert!(nfa_accepts_in_place(&nfa, &[0], &mut scratch).unwrap());
    assert!(nfa_accepts_in_place(&nfa, &[u16::MAX], &mut scratch).unwrap());
    assert!(!nfa_accepts_in_place(&nfa, &[1], &mut scratch).unwrap());

    let eps_only = NfaView {
        num_states: 2,
        start: 0,
        transitions: &[NfaTransition {
            from: 0,
            symbol: NfaSymbol::Epsilon,
            to: 1,
        }],
        accepting: &[0, 1],
    };
    assert!(nfa_accepts_in_place(&eps_only, &[], &mut scratch).unwrap());
    assert!(!nfa_accepts_in_place(&eps_only, &[u16::MAX], &mut scratch).unwrap());
}

#[test]
fn test_ctl_and_ltl_model_checking() {
    let mut scratch = CsScratch::with_capacity(64 * 1024);
    let kripke = KripkeView {
        num_states: 3,
        row_ptr: &[0, 1, 2, 3],
        col_idx: &[1, 2, 2],
        labels: &[0b001, 0b011, 0b101],
        initial: &[1, 0, 0],
    };
    let ctl_ag_p0 = [CtlNode::Atom(0), CtlNode::Ag(0)];
    let mut sat_s = [0_u8; 3];
    assert!(check_ctl_in_place(&kripke, &ctl_ag_p0, 1, &mut sat_s, &mut scratch).unwrap());

    let ctl_af_p2 = [CtlNode::Atom(2), CtlNode::Af(0)];
    assert!(check_ctl_in_place(&kripke, &ctl_af_p2, 1, &mut sat_s, &mut scratch).unwrap());

    let mut wit = [0_usize; 4];
    let ltl_ok = check_ltl_in_place(
        &kripke,
        LtlProperty::Globally(0b001),
        &mut wit,
        &mut scratch,
    )
    .unwrap();
    assert!(ltl_ok.holds);
    let ltl_fail = check_ltl_in_place(
        &kripke,
        LtlProperty::Globally(0b010),
        &mut wit,
        &mut scratch,
    )
    .unwrap();
    assert!(!ltl_fail.holds);
    assert!(ltl_fail.witness_len >= 1);
    let ltl_gf_ok = check_ltl_in_place(
        &kripke,
        LtlProperty::GloballyEventually(0b100),
        &mut wit,
        &mut scratch,
    )
    .unwrap();
    assert!(ltl_gf_ok.holds);
}
