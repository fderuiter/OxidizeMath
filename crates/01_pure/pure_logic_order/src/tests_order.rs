// [cite:pure_logic_order]
use crate::{
    BoundedLattice, CompleteLattice, FiniteLattice, FuzzySet, GaloisConnection, Lattice,
    LogicOrderError, Poset, PowersetLattice, TNorm, fuzzy_compose_max_tnorm,
    pawlak_rough_approximations, solve_tarski_gfp, solve_tarski_lfp, verify_closure_operator,
};
use verified_engine::engine::VerifiedEngine;

#[test]
fn poset_hasse_covers_chains_and_distributive_lattice() {
    // Boolean lattice B_3 on {0..8} ordered by bitwise subset.
    let mut rel = [false; 64];
    for a in 0..8usize {
        for b in 0..8usize {
            rel[a * 8 + b] = (a & b) == a;
        }
    }
    let poset = Poset::new(8, &rel).unwrap();
    let mut covers = [(0usize, 0usize); 16];
    let n_cov = poset.hasse_covers(&mut covers).unwrap();
    assert_eq!(n_cov, 12);
    assert!(poset.is_chain(&[0, 1, 3, 7]).unwrap());
    assert!(poset.is_antichain(&[1, 2, 4]).unwrap());
    let mut dp = [0usize; 8];
    assert_eq!(poset.height(&mut dp).unwrap(), 4);

    let mut jbuf = [0usize; 64];
    let mut mbuf = [0usize; 64];
    let lat = FiniteLattice::from_poset(poset, &mut jbuf, &mut mbuf).unwrap();
    assert_eq!(lat.bottom(), 0);
    assert_eq!(lat.top(), 7);
    assert_eq!(lat.join(&1, &2), 3);
    assert_eq!(lat.meet(&3, &6), 2);
    assert_eq!(lat.sup_slice(&[1, 4]), 5);
    assert_eq!(lat.inf_slice(&[3, 5, 7]), 1);
    lat.verify_distributive().unwrap();
}

#[test]
fn diamond_m3_is_non_distributive_lattice() {
    // M_3 diamond lattice: 0 = bottom, {1, 2, 3} atoms, 4 = top.
    let mut rel = [false; 25];
    for i in 0..5 {
        rel[i * 5 + i] = true;
        rel[i] = true; // 0 <= i
        rel[i * 5 + 4] = true; // i <= 4
    }
    let poset = Poset::new(5, &rel).unwrap();
    let mut jbuf = [0usize; 25];
    let mut mbuf = [0usize; 25];
    let lat = FiniteLattice::from_poset(poset, &mut jbuf, &mut mbuf).unwrap();
    assert!(matches!(
        lat.verify_distributive(),
        Err(LogicOrderError::NotDistributive { .. })
    ));
}

#[test]
fn galois_connection_closure_and_tarski_fixed_points() {
    // Lower poset P: {0 <= 1 <= 2 <= 3}; Upper poset Q: {0 <= 1}.
    // alpha = [0, 0, 1, 1], gamma = [1, 3]: alpha(x) <= y <=> x <= gamma(y).
    let mut p_rel = [false; 16];
    for a in 0..4 {
        for b in a..4 {
            p_rel[a * 4 + b] = true;
        }
    }
    let mut q_rel = [false; 4];
    for a in 0..2 {
        for b in a..2 {
            q_rel[a * 2 + b] = true;
        }
    }
    let p = Poset::new(4, &p_rel).unwrap();
    let q = Poset::new(2, &q_rel).unwrap();
    let alpha = [0, 0, 1, 1];
    let gamma = [1, 3];
    let gc = GaloisConnection::new(p, q, &alpha, &gamma).unwrap();

    let mut cl = [0usize; 4];
    gc.induced_closure(&mut cl).unwrap();
    assert_eq!(cl, [1, 1, 3, 3]);
    verify_closure_operator(&p, &cl).unwrap();

    let mut ker = [0usize; 2];
    gc.induced_kernel(&mut ker).unwrap();
    assert_eq!(ker, [0, 1]);

    // Powerset complete lattice on 4 bits: f(S) = S | {0} | (if 0 in S then {2} else 0).
    let ps = PowersetLattice::new(4).unwrap();
    let lfp = solve_tarski_lfp(
        &ps,
        |&s| {
            let mut out = s | 0b0001;
            if (s & 0b0001) != 0 {
                out |= 0b0100;
            }
            out
        },
        16,
    )
    .unwrap();
    assert_eq!(lfp, 0b0101);

    let gfp = solve_tarski_gfp(&ps, |&s| s & 0b0110, 16).unwrap();
    assert_eq!(gfp, 0b0110);
}

#[test]
fn fuzzy_tnorms_and_pawlak_rough_sets() {
    let a = FuzzySet::new(&[0.2, 0.7, 1.0]).unwrap();
    let b = FuzzySet::new(&[0.5, 0.6, 0.4]).unwrap();
    let mut inter = [0.0; 3];
    let mut uni = [0.0; 3];
    let mut cut = [false; 3];
    a.intersect_into(&b, TNorm::Lukasiewicz, &mut inter)
        .unwrap();
    a.union_into(&b, TNorm::Godel, &mut uni).unwrap();
    a.alpha_cut_into(0.7, &mut cut).unwrap();
    assert!((inter[0] - 0.0).abs() < 1e-12);
    assert!((inter[1] - 0.3).abs() < 1e-12);
    assert!((inter[2] - 0.4).abs() < 1e-12);
    assert_eq!(uni, [0.5, 0.7, 1.0]);
    assert_eq!(cut, [false, true, true]);

    let r = [0.8, 0.3, 0.4, 0.9];
    let s = [0.5, 0.7, 0.6, 0.2];
    let mut comp = [0.0; 4];
    fuzzy_compose_max_tnorm(&r, 2, 2, &s, 2, TNorm::Product, &mut comp).unwrap();
    assert!((comp[0] - 0.4).abs() < 1e-12);
    assert!((comp[2] - 0.54).abs() < 1e-12);

    // Equivalence classes: {0, 1}, {2, 3}, {4}; target X = {0, 1, 2}.
    let classes = [0, 0, 1, 1, 2];
    let target = [true, true, true, false, false];
    let mut lower = [false; 5];
    let mut upper = [false; 5];
    let mut bound = [false; 5];
    let stats =
        pawlak_rough_approximations(&classes, &target, &mut lower, &mut upper, &mut bound).unwrap();
    assert_eq!(lower, [true, true, false, false, false]);
    assert_eq!(upper, [true, true, true, true, false]);
    assert_eq!(bound, [false, false, true, true, false]);
    assert_eq!(stats.lower_count, 2);
    assert_eq!(stats.upper_count, 4);
    assert_eq!(stats.boundary_count, 2);
    assert!((stats.accuracy - 0.5).abs() < 1e-12);
}

#[test]
fn verified_zero_alloc_poset_bounds_and_residuum_laws() {
    let mut rel = [false; 16];
    for a in 0..4usize {
        for b in 0..4usize {
            rel[crate::mat_idx(a, b, 4)] = (a & b) == a;
        }
    }
    let ((mins_cnt, maxs_cnt, lfp_val, gfp_val), _) = VerifiedEngine::run_verified(|| {
        let p = Poset::new(4, &rel).unwrap();
        let mut mins = [0usize; 4];
        let mut maxs = [0usize; 4];
        let mc = p.minimal_elements(&mut mins).unwrap();
        let xc = p.maximal_elements(&mut maxs).unwrap();
        let ps = PowersetLattice::new(3).unwrap();
        let lfp = solve_tarski_lfp(&ps, |&s| s | 0b011, 8).unwrap();
        let gfp = solve_tarski_gfp(&ps, |&s| s & 0b101, 8).unwrap();
        (mc, xc, lfp, gfp)
    });
    assert_eq!(mins_cnt, 1);
    assert_eq!(maxs_cnt, 1);
    assert_eq!(lfp_val, 0b011);
    assert_eq!(gfp_val, 0b101);

    let p = Poset::new(4, &rel).unwrap();
    assert!(!p.is_empty());
    assert_eq!(p.len(), 4);
    assert!(p.leq(1, 3).unwrap());
    assert!(p.strict_lt(1, 3).unwrap());
    assert!(!p.strict_lt(2, 2).unwrap());
    assert!(p.covers(0, 1).unwrap());
    assert!(!p.covers(0, 3).unwrap());
    assert!(!p.is_chain(&[1, 2]).unwrap());
    assert!(!p.is_antichain(&[0, 1]).unwrap());

    let mut jbuf = [0usize; 16];
    let mut mbuf = [0usize; 16];
    let lat = FiniteLattice::from_poset(p, &mut jbuf, &mut mbuf).unwrap();
    assert_eq!(lat.len(), 4);
    assert!(!lat.is_empty());
    assert_eq!(lat.try_join(1, 2).unwrap(), 3);
    assert_eq!(lat.try_meet(1, 2).unwrap(), 0);
    assert_eq!(TNorm::Godel.residuum(0.8, 0.3), 0.3);
    assert!((TNorm::Lukasiewicz.residuum(0.8, 0.5) - 0.7).abs() < 1e-12);
    assert!((TNorm::Product.residuum(0.8, 0.4) - 0.5).abs() < 1e-12);
}
