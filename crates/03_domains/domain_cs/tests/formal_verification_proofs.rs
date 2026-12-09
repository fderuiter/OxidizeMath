//! Boundary, proof-certificate, diagnostic metadata, and high-conflict compaction tests for
//! `domain_cs::cs::formal_verification`.

use domain_cs::cs::CsScratch;
use domain_cs::cs::formal_verification::{
    CnfView, DiffConstraint, DiffUnsatWitness, SatProofReport, SatStatus, SmtStatus,
    solve_diff_logic_in_place, solve_sat_in_place, verify_diff_unsat_witness,
    verify_rup_clause_in_place,
};
use domain_cs::error::FormalVerificationError;
use math_diagnostics::collect_diagnostic_metadata;

#[test]
fn test_cnf_view_rejects_malformed_inputs_and_emits_diagnostics() {
    let err_empty = CnfView::try_new(2, &[], &[]).unwrap_err();
    assert!(matches!(
        err_empty,
        FormalVerificationError::InvalidInput {
            field: "clause_offsets",
            ..
        }
    ));
    let meta = collect_diagnostic_metadata(&err_empty);
    assert_eq!(
        meta.get("field").map(String::as_str),
        Some("clause_offsets")
    );

    let err_non_mono = CnfView::try_new(2, &[1, 2], &[0, 2, 1, 2]).unwrap_err();
    assert!(matches!(
        err_non_mono,
        FormalVerificationError::InvalidInput {
            field: "clause_offsets",
            ..
        }
    ));

    let err_zero = CnfView::try_new(2, &[1, 0], &[0, 2]).unwrap_err();
    assert!(matches!(
        err_zero,
        FormalVerificationError::InvalidInput {
            field: "clause_lits",
            ..
        }
    ));

    let err_oob = CnfView::try_new(2, &[1, -3], &[0, 2]).unwrap_err();
    assert!(matches!(
        err_oob,
        FormalVerificationError::IndexOutOfBounds { index: 3, limit: 2 }
    ));

    let err_vars = CnfView::try_new(0, &[], &[0]).unwrap_err();
    assert!(matches!(
        err_vars,
        FormalVerificationError::InvalidInput {
            field: "num_vars",
            ..
        }
    ));
}

fn build_php_cnf(pigeons: usize, holes: usize) -> (usize, Vec<i32>, Vec<usize>) {
    let num_vars = pigeons * holes;
    let mut lits = Vec::new();
    let mut offs = vec![0_usize];
    for i in 0..pigeons {
        for j in 0..holes {
            lits.push((i * holes + j + 1) as i32);
        }
        offs.push(lits.len());
    }
    for j in 0..holes {
        for i1 in 0..pigeons {
            for i2 in (i1 + 1)..pigeons {
                lits.push(-((i1 * holes + j + 1) as i32));
                lits.push(-((i2 * holes + j + 1) as i32));
                offs.push(lits.len());
            }
        }
    }
    (num_vars, lits, offs)
}

#[test]
fn test_sat_arena_compaction_past_1000_conflicts_and_rup() {
    let (num_vars, lits, offs) = build_php_cnf(5, 4);
    let cnf = CnfView::try_new(num_vars, &lits, &offs).unwrap();
    let mut scratch = CsScratch::with_capacity(2 * 1024 * 1024);
    let mut model = vec![0_i8; num_vars];
    let mut proof = SatProofReport::default();
    let st = solve_sat_in_place(&cnf, 5000, &mut model, Some(&mut proof), &mut scratch).unwrap();
    assert_eq!(st, SatStatus::Unsat);
    assert!(proof.unsat_certified);
    assert!(proof.verified_lemmas >= 1);

    // 8-pigeon / 7-hole CNF (56 vars) exceeds 1000 conflicts, exercising arena compaction past
    // the 512-clause pool ceiling while RUP-verifying every learned clause.
    let (n87, l87, o87) = build_php_cnf(8, 7);
    let cnf87 = CnfView::try_new(n87, &l87, &o87).unwrap();
    let mut scratch_big = CsScratch::with_capacity(4 * 1024 * 1024);
    let mut mod87 = vec![0_i8; n87];
    let mut proof87 = SatProofReport::default();
    let st87 = solve_sat_in_place(
        &cnf87,
        1200,
        &mut mod87,
        Some(&mut proof87),
        &mut scratch_big,
    )
    .unwrap();
    assert!(matches!(st87, SatStatus::Unsat | SatStatus::Unknown));
    assert!(
        proof87.verified_lemmas >= 1000,
        "expected >= 1000 RUP-verified conflicts past compaction, got {}",
        proof87.verified_lemmas
    );
}

#[test]
fn test_sat_guarded_php_backjumps_to_valid_model_and_rup() {
    let (num_vars, lits, offs) = build_php_cnf(5, 4);
    let cnf = CnfView::try_new(num_vars, &lits, &offs).unwrap();
    let mut sat_lits = Vec::new();
    let mut sat_offs = vec![0_usize];
    for c in 0..cnf.num_clauses() {
        sat_lits.push(-1);
        for &lit in cnf.clause(c).unwrap() {
            sat_lits.push(if lit > 0 { lit + 1 } else { lit - 1 });
        }
        sat_offs.push(sat_lits.len());
    }
    let sat_cnf = CnfView::try_new(num_vars + 1, &sat_lits, &sat_offs).unwrap();
    let mut scratch = CsScratch::with_capacity(2 * 1024 * 1024);
    let mut sat_model = vec![0_i8; num_vars + 1];
    let mut sat_proof = SatProofReport::default();
    let sat_st = solve_sat_in_place(
        &sat_cnf,
        5000,
        &mut sat_model,
        Some(&mut sat_proof),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(sat_st, SatStatus::Sat);
    assert_eq!(sat_model[0], -1);
    for c in 0..sat_cnf.num_clauses() {
        let clause_sat = sat_cnf.clause(c).unwrap().iter().any(|&lit| {
            let v = lit.unsigned_abs() as usize - 1;
            if lit > 0 {
                sat_model[v] == 1
            } else {
                sat_model[v] == -1
            }
        });
        assert!(clause_sat, "clause {c} not satisfied");
    }

    let unit_cnf = CnfView::try_new(2, &[1, -1, 2], &[0, 1, 3]).unwrap();
    assert!(verify_rup_clause_in_place(&unit_cnf, &[2], &mut scratch).unwrap());
    assert!(!verify_rup_clause_in_place(&unit_cnf, &[-2], &mut scratch).unwrap());
}

#[test]
fn test_difference_logic_negative_cycle_witnesses() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let mut vals = [0_i64; 3];
    let mut wit_buf = [0_usize; 4];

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
    let mut wit = DiffUnsatWitness::new(&mut wit_buf);
    assert_eq!(
        solve_diff_logic_in_place(3, &unsat_cs, &mut vals, Some(&mut wit), &mut scratch).unwrap(),
        SmtStatus::Unsat
    );
    assert_eq!(wit.edges().len(), 3);
    assert!(verify_diff_unsat_witness(3, &unsat_cs, wit.edges()).unwrap());

    // Self-loop x - x <= i64::MIN must be detected as Unsat with verified 1-edge witness.
    let self_loop = [DiffConstraint {
        x: 0,
        y: 0,
        bound: i64::MIN,
    }];
    let mut val1 = [0_i64; 1];
    let mut wit1 = DiffUnsatWitness::new(&mut wit_buf);
    assert_eq!(
        solve_diff_logic_in_place(1, &self_loop, &mut val1, Some(&mut wit1), &mut scratch).unwrap(),
        SmtStatus::Unsat
    );
    assert_eq!(wit1.edges(), &[0]);
    assert!(verify_diff_unsat_witness(1, &self_loop, wit1.edges()).unwrap());
}

#[test]
fn test_difference_logic_i64_min_shift_and_overflow() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let mut vals = [0_i64; 3];

    // Satisfiable chain dropping below i64::MIN whose spread fits in u64::MAX succeeds via shift.
    let chain = [
        DiffConstraint {
            x: 1,
            y: 0,
            bound: -5_000_000_000_000_000_000,
        },
        DiffConstraint {
            x: 2,
            y: 1,
            bound: -5_000_000_000_000_000_000,
        },
    ];
    assert_eq!(
        solve_diff_logic_in_place(3, &chain, &mut vals, None, &mut scratch).unwrap(),
        SmtStatus::Sat
    );
    for c in &chain {
        assert!(i128::from(vals[c.x]) - i128::from(vals[c.y]) <= i128::from(c.bound));
    }

    // Spread exceeding u64::MAX must return ArithmeticOverflow with diagnostic metadata.
    let wide_chain = [
        DiffConstraint {
            x: 1,
            y: 0,
            bound: i64::MIN,
        },
        DiffConstraint {
            x: 2,
            y: 1,
            bound: i64::MIN,
        },
        DiffConstraint {
            x: 3,
            y: 2,
            bound: -1,
        },
    ];
    let mut vals4 = [0_i64; 4];
    let ovf =
        solve_diff_logic_in_place(4, &wide_chain, &mut vals4, None, &mut scratch).unwrap_err();
    assert!(matches!(
        ovf,
        FormalVerificationError::ArithmeticOverflow { .. }
    ));
    let meta = collect_diagnostic_metadata(&ovf);
    assert!(meta.contains_key("operation"));
}
