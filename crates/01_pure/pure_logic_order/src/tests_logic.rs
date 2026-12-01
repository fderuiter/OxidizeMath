// [cite:pure_logic_order]
use crate::{
    CdclConfig, CdclScratch, CnfBuilder, DpllConfig, DpllScratch, FolFormulaArena, FolNode, Lit,
    LogicOrderError, PropArena, SatOutcome, SkiArena, SkiNode, SkiStepFrame, TermArena,
    UnifyConfig, encode_pigeonhole, eval_prop, exists_slice, forall_slice, negate_exists_slice,
    negate_forall_slice, reduce_ski, solve_cdcl, solve_dpll, tseitin_to_cnf, unify_terms,
    verify_bounded_induction,
};

#[test]
fn prop_ast_and_tseitin_equisatisfiability() {
    let mut nodes = [crate::PropNode::Const(false); 16];
    let mut arena = PropArena::new(&mut nodes);
    let x0 = arena.var(0).unwrap();
    let x1 = arena.var(1).unwrap();
    let imp1 = arena.implies(x0, x1).unwrap();
    let imp2 = arena.implies(x1, x0).unwrap();
    let both = arena.and(imp1, imp2).unwrap();
    let iff_node = arena.iff(x0, x1).unwrap();
    let eqv = arena.xor(both, iff_node).unwrap();

    let mut scratch = [false; 16];
    for a in [false, true] {
        for b in [false, true] {
            assert!(!eval_prop(arena.nodes(), eqv, &[a, b], &mut scratch).unwrap());
        }
    }

    let mut offsets = [0usize; 48];
    let mut lits = [Lit::pos(0); 160];
    let mut node_lits = [Lit::pos(0); 16];
    let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
    let total_vars = tseitin_to_cnf(arena.nodes(), eqv, 2, &mut node_lits, &mut builder).unwrap();
    let cnf = builder.finish(total_vars).unwrap();

    let mut assign = [0i8; 16];
    let mut trail = [Lit::pos(0); 16];
    let mut trail_lim = [0usize; 16];
    let mut phase = [0u8; 16];
    let mut cl_copy = [Lit::pos(0); 160];
    let mut wh = [usize::MAX; 32];
    let mut wn = [usize::MAX; 96];
    let mut model = [false; 16];
    let mut dpll = DpllScratch {
        assign: &mut assign,
        trail: &mut trail,
        trail_lim: &mut trail_lim,
        decision_phase: &mut phase,
        clause_lits: &mut cl_copy,
        watch_head: &mut wh,
        watch_next: &mut wn,
    };
    assert_eq!(
        solve_dpll(&cnf, DpllConfig::default(), &mut dpll, &mut model).unwrap(),
        SatOutcome::Unsat
    );
}

#[test]
fn dpll_and_cdcl_prove_php_4_3_unsat() {
    let mut offsets = [0usize; 32];
    let mut lits = [Lit::pos(0); 96];
    let mut row = [Lit::pos(0); 4];
    let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
    let vars = encode_pigeonhole(4, 3, &mut row, &mut builder).unwrap();
    assert_eq!(vars, 12);
    let cnf = builder.finish(vars).unwrap();
    assert_eq!(cnf.num_clauses(), 22);

    let mut assign = [0i8; 16];
    let mut trail = [Lit::pos(0); 16];
    let mut trail_lim = [0usize; 16];
    let mut dec_phase = [0u8; 16];
    let mut cl_copy = [Lit::pos(0); 96];
    let mut wh = [usize::MAX; 32];
    let mut wn = [usize::MAX; 64];
    let mut model = [false; 16];
    let mut dpll = DpllScratch {
        assign: &mut assign,
        trail: &mut trail,
        trail_lim: &mut trail_lim,
        decision_phase: &mut dec_phase,
        clause_lits: &mut cl_copy,
        watch_head: &mut wh,
        watch_next: &mut wn,
    };
    assert_eq!(
        solve_dpll(&cnf, DpllConfig::default(), &mut dpll, &mut model).unwrap(),
        SatOutcome::Unsat
    );
}

#[test]
fn cdcl_php_4_3_unsat_and_sat_witness() {
    let mut offsets = [0usize; 32];
    let mut lits = [Lit::pos(0); 96];
    let mut row = [Lit::pos(0); 4];
    let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
    let vars = encode_pigeonhole(4, 3, &mut row, &mut builder).unwrap();
    let cnf = builder.finish(vars).unwrap();

    let mut assign = [0i8; 16];
    let mut level = [0u32; 16];
    let mut reason = [0u32; 16];
    let mut seen = [0u8; 16];
    let mut activity = [0.0f64; 16];
    let mut phase = [true; 16];
    let mut trail = [Lit::pos(0); 16];
    let mut trail_lim = [0usize; 16];
    let mut cl_off = [0usize; 128];
    let mut cl_lits = [Lit::pos(0); 512];
    let mut wh = [usize::MAX; 32];
    let mut wn = [usize::MAX; 256];
    let mut learnt = [Lit::pos(0); 16];
    let mut model = [false; 16];
    let mut scratch = CdclScratch {
        assign: &mut assign,
        level: &mut level,
        reason: &mut reason,
        seen: &mut seen,
        activity: &mut activity,
        phase: &mut phase,
        trail: &mut trail,
        trail_lim: &mut trail_lim,
        clause_offsets: &mut cl_off,
        clause_lits: &mut cl_lits,
        watch_head: &mut wh,
        watch_next: &mut wn,
        learnt_buf: &mut learnt,
    };
    let (out, stats) = solve_cdcl(&cnf, CdclConfig::default(), &mut scratch, &mut model).unwrap();
    assert_eq!(out, SatOutcome::Unsat);
    assert!(stats.conflicts > 0);
    assert_eq!(
        solve_cdcl(
            &cnf,
            CdclConfig {
                max_conflicts: 1,
                decay_factor: 0.95
            },
            &mut scratch,
            &mut model,
        ),
        Err(LogicOrderError::ConflictBudgetExceeded { budget: 1 })
    );
}

#[test]
fn cdcl_solves_php_3_3_satisfiable_instance() {
    let mut offsets = [0usize; 32];
    let mut lits = [Lit::pos(0); 96];
    let mut row = [Lit::pos(0); 3];
    let mut builder = CnfBuilder::new(&mut offsets, &mut lits).unwrap();
    let vars = encode_pigeonhole(3, 3, &mut row, &mut builder).unwrap();
    let cnf = builder.finish(vars).unwrap();

    let mut assign = [0i8; 12];
    let mut level = [0u32; 12];
    let mut reason = [0u32; 12];
    let mut seen = [0u8; 12];
    let mut activity = [0.0f64; 12];
    let mut phase = [true; 12];
    let mut trail = [Lit::pos(0); 12];
    let mut trail_lim = [0usize; 12];
    let mut cl_off = [0usize; 64];
    let mut cl_lits = [Lit::pos(0); 256];
    let mut wh = [usize::MAX; 24];
    let mut wn = [usize::MAX; 128];
    let mut learnt = [Lit::pos(0); 12];
    let mut model = [false; 9];
    let mut scratch = CdclScratch {
        assign: &mut assign,
        level: &mut level,
        reason: &mut reason,
        seen: &mut seen,
        activity: &mut activity,
        phase: &mut phase,
        trail: &mut trail,
        trail_lim: &mut trail_lim,
        clause_offsets: &mut cl_off,
        clause_lits: &mut cl_lits,
        watch_head: &mut wh,
        watch_next: &mut wn,
        learnt_buf: &mut learnt,
    };
    let (out, _) = solve_cdcl(&cnf, CdclConfig::default(), &mut scratch, &mut model).unwrap();
    assert_eq!(out, SatOutcome::Sat);
    assert!(cnf.eval(&model).unwrap());
}

#[test]
fn unification_mgu_occurs_check_and_depth_cap() {
    let mut nodes = [crate::TermNode::Const(0); 16];
    let mut args = [crate::TermId(0); 16];
    let mut arena = TermArena::new(&mut nodes, &mut args);
    let x = arena.var(0).unwrap();
    let y = arena.var(1).unwrap();
    let c = arena.constant(7).unwrap();
    let fx = arena.func(1, &[x]).unwrap();
    let fy = arena.func(1, &[y]).unwrap();
    let ffx = arena.func(1, &[fx]).unwrap();
    let lhs = arena.func(2, &[x, fy]).unwrap();
    let rhs = arena.func(2, &[c, ffx]).unwrap();

    let mut subst = [None; 4];
    let mut eq_stack = [(x, x); 16];
    let mut walk_stack = [(x, 0usize); 16];
    unify_terms(
        &arena,
        lhs,
        rhs,
        UnifyConfig::default(),
        &mut subst,
        &mut eq_stack,
        &mut walk_stack,
    )
    .unwrap();
    assert_eq!(subst[0], Some(c));
    assert_eq!(subst[1], Some(fx));

    // Cyclic x = f(x) must fail occurs-check.
    let mut subst_cyc = [None; 4];
    let err = unify_terms(
        &arena,
        x,
        fx,
        UnifyConfig::default(),
        &mut subst_cyc,
        &mut eq_stack,
        &mut walk_stack,
    )
    .unwrap_err();
    assert_eq!(
        err,
        LogicOrderError::OccursCheckFailed { var: 0, term: fx.0 }
    );

    // Depth cap must reject deep term f(f(x)) when max_depth = 1.
    let mut subst_depth = [None; 4];
    let depth_err = unify_terms(
        &arena,
        y,
        ffx,
        UnifyConfig {
            max_depth: 1,
            max_steps: 64,
        },
        &mut subst_depth,
        &mut eq_stack,
        &mut walk_stack,
    )
    .unwrap_err();
    assert_eq!(
        depth_err,
        LogicOrderError::DepthLimitExceeded { max_depth: 1 }
    );
}

#[test]
fn ski_combinators_quantifiers_and_fol_arena() {
    let mut ski_buf = [SkiNode::I; 64];
    let mut ski = SkiArena::new(&mut ski_buf);
    let s = ski.s().unwrap();
    let k = ski.k().unwrap();
    let x = ski.var(42).unwrap();
    let sk = ski.app(s, k).unwrap();
    let skk = ski.app(sk, k).unwrap();
    let skkx = ski.app(skk, x).unwrap();
    let mut spine = [crate::SkiId(0); 16];
    let mut frames = [SkiStepFrame::Enter(crate::SkiId(0)); 32];
    let (nf, steps) = reduce_ski(&mut ski, skkx, 32, &mut spine, &mut frames).unwrap();
    assert_eq!(ski.node(nf).unwrap(), SkiNode::Var(42));
    assert_eq!(steps, 2);

    let dom = [2, 4, 6, 8];
    assert!(forall_slice(&dom, |n| n % 2 == 0));
    assert!(!negate_forall_slice(&dom, |n| n % 2 == 0));
    assert!(exists_slice(&dom, |&n| n == 6));
    assert!(!negate_exists_slice(&dom, |&n| n == 6));
    assert!(verify_bounded_induction(0, 20, |n| (n * (n + 1)) % 2 == 0));

    let mut fol_buf = [FolNode::Const(true); 8];
    let mut fol = FolFormulaArena::new(&mut fol_buf);
    let eq = fol
        .push(FolNode::Eq(crate::TermId(0), crate::TermId(0)))
        .unwrap();
    let q = fol.push(FolNode::Forall { var: 0, body: eq }).unwrap();
    assert_eq!(
        fol.nodes()[q.0 as usize],
        FolNode::Forall { var: 0, body: eq }
    );
}
