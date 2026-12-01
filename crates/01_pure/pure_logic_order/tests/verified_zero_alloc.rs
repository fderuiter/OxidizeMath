//! Zero-allocation steady-state verification tests for `pure_logic_order`.
// [cite:pure_logic_order]

use pure_logic_order::{
    CdclConfig, CdclScratch, CnfBuilder, Lit, Poset, PowersetLattice, SatOutcome, SkiArena,
    SkiNode, SkiStepFrame, TermArena, UnifyConfig, encode_pigeonhole, reduce_ski, solve_cdcl,
    solve_tarski_lfp, unify_terms,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn verified_zero_alloc_cdcl_sat() {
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

    let (sat, _) = VerifiedEngine::run_verified(|| {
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
        solve_cdcl(&cnf, CdclConfig::default(), &mut scratch, &mut model)
            .unwrap()
            .0
    });
    assert_eq!(sat, SatOutcome::Unsat);
}

#[test]
fn verified_zero_alloc_unification_ski_and_order() {
    let mut tnodes = [pure_logic_order::TermNode::Const(0); 8];
    let mut targs = [pure_logic_order::TermId(0); 8];
    let mut subst = [None; 4];
    let mut eq_stack = [(pure_logic_order::TermId(0), pure_logic_order::TermId(0)); 8];
    let mut walk_stack = [(pure_logic_order::TermId(0), 0usize); 8];
    let mut ski_nodes = [SkiNode::I; 32];
    let mut spine = [pure_logic_order::SkiId(0); 8];
    let mut frames = [SkiStepFrame::Enter(pure_logic_order::SkiId(0)); 16];
    let rel = [true, true, false, true];
    let mut covers = [(0usize, 0usize); 4];

    let (outcome, _) = VerifiedEngine::run_verified(|| {
        let mut arena = TermArena::new(&mut tnodes, &mut targs);
        let x = arena.var(0).unwrap();
        let c = arena.constant(5).unwrap();
        unify_terms(
            &arena,
            x,
            c,
            UnifyConfig::default(),
            &mut subst,
            &mut eq_stack,
            &mut walk_stack,
        )
        .unwrap();

        let mut ski = SkiArena::new(&mut ski_nodes);
        let i = ski.i().unwrap();
        let v = ski.var(9).unwrap();
        let app = ski.app(i, v).unwrap();
        let (nf, _) = reduce_ski(&mut ski, app, 8, &mut spine, &mut frames).unwrap();

        let poset = Poset::new(2, &rel).unwrap();
        let n_cov = poset.hasse_covers(&mut covers).unwrap();
        let ps = PowersetLattice::new(3).unwrap();
        let lfp = solve_tarski_lfp(&ps, |&s| s | 1, 8).unwrap();
        (ski.node(nf).unwrap(), n_cov, lfp)
    });
    assert_eq!(outcome, (SkiNode::Var(9), 1, 1));
}
