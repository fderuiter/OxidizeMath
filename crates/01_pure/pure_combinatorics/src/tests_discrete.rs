// [cite:pure_combinatorics]
//! Unit tests for hypergraphs, matroids, sequences, generating functions, Ramsey witnesses, and BIBDs.

use crate::{
    BlockDesign, CombinatoricsError, CsrHypergraph, GraphicMatroid, LinearMatroid, Matroid,
    RamseyWitnessOutcome, UniformMatroid, affine_plane_sts9, bell_number, binomial, catalan,
    derangement, egf_exp_zero_const, egf_mul, fano_plane_bibd, find_ramsey_coloring,
    is_ramsey_coloring_valid, ogf_inv, ogf_mul, solve_matroid_greedy, solve_matroid_intersection,
    stirling_first_signed, stirling_first_unsigned, stirling_second,
};

#[test]
fn hypergraph_dual_and_matroid_greedy_match_exact_optimum() {
    let ep = [0, 3, 6];
    let ev = [0, 1, 2, 1, 2, 3];
    let hg = CsrHypergraph::new(4, &ep, &ev).unwrap();
    let mut degs = [0usize; 4];
    hg.vertex_degrees_into(&mut degs).unwrap();
    assert_eq!(degs, [1, 2, 2, 1]);
    let mut dp = [0usize; 5];
    let mut dv = [0usize; 6];
    let mut cur = [0usize; 4];
    let dual = hg.transpose_into(&mut dp, &mut dv, &mut cur).unwrap();
    assert_eq!(
        (dual.num_vertices(), dual.num_hyperedges(), dual.num_pins()),
        (2, 4, 6)
    );

    let edges = [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3)];
    let weights = [5.0, 4.0, 10.0, 3.0, 8.0];
    let gm = GraphicMatroid::new(4, &edges).unwrap();
    let mut ord = [0usize; 5];
    let (indep, total) = solve_matroid_greedy(&gm, &weights, &mut ord).unwrap();
    assert_eq!(indep.count_ones(), 3);
    assert!((total - 23.0).abs() < 1e-12);

    let cols = [0b001u64, 0b010, 0b011, 0b100, 0b101];
    let lin_weights = [2.0, 3.0, 6.0, 4.0, 9.0];
    let lm = LinearMatroid::new(&cols).unwrap();
    let (lin_set, lin_w) = solve_matroid_greedy(&lm, &lin_weights, &mut ord).unwrap();
    let mut brute_best = 0.0f64;
    for mask in 0..(1u64 << 5) {
        if lm.is_independent(mask) {
            let w: f64 = (0..5)
                .filter(|&i| ((mask >> i) & 1) != 0)
                .map(|i| lin_weights[i])
                .sum();
            brute_best = brute_best.max(w);
        }
    }
    assert_eq!(lm.rank(lin_set), 3);
    assert!((lin_w - 19.0).abs() < 1e-12 && (lin_w - brute_best).abs() < 1e-12);
}

#[test]
fn matroid_intersection_satisfies_edmonds_min_max_duality() {
    let g1_edges = [(0, 1), (1, 2), (0, 2), (2, 3), (0, 3), (1, 3)];
    let g2_edges = [(0, 1), (0, 1), (1, 2), (1, 2), (2, 3), (0, 3)];
    let m1 = GraphicMatroid::new(4, &g1_edges).unwrap();
    let m2 = GraphicMatroid::new(4, &g2_edges).unwrap();
    let common = solve_matroid_intersection(&m1, &m2).unwrap();
    assert!(m1.is_independent(common) && m2.is_independent(common));

    let mut min_cut_rank = usize::MAX;
    let full = (1u64 << 6) - 1;
    for u_mask in 0..(1u64 << 6) {
        let bound = m1.rank(u_mask) + m2.rank(full ^ u_mask);
        min_cut_rank = min_cut_rank.min(bound);
    }
    assert_eq!(common.count_ones() as usize, min_cut_rank);

    let u2 = UniformMatroid::new(2, 6).unwrap();
    let capped = solve_matroid_intersection(&m1, &u2).unwrap();
    assert_eq!(capped.count_ones(), 2);
}

#[test]
fn catalan_stirling_bell_and_generating_function_identities() {
    let expected_cat = [1u128, 1, 2, 5, 14, 42, 132, 429];
    for (n, &exp) in expected_cat.iter().enumerate() {
        assert_eq!(catalan(n as u64).unwrap(), exp);
    }
    let c5_conv: u128 = (0..5)
        .map(|i| catalan(i).unwrap() * catalan(4 - i).unwrap())
        .sum();
    assert_eq!(catalan(5).unwrap(), c5_conv);

    let x = 3i128;
    let rising: i128 = (0..=5)
        .map(|k| (stirling_first_unsigned(5, k).unwrap() as i128) * x.pow(k as u32))
        .sum();
    assert_eq!(rising, 3 * 4 * 5 * 6 * 7);
    let x6 = 6i128;
    let falling: i128 = (0..=5)
        .map(|k| stirling_first_signed(5, k).unwrap() * x6.pow(k as u32))
        .sum();
    assert_eq!(falling, 6 * 5 * 4 * 3 * 2);

    let power_sum: u128 = (0..=5)
        .map(|k| stirling_second(5, k).unwrap() * (0..k as u128).fold(1, |acc, j| acc * (4 - j)))
        .sum();
    assert_eq!(power_sum, 4u128.pow(5));
    assert_eq!(bell_number(6).unwrap(), 203);
    assert_eq!(derangement(5).unwrap(), 44);
    assert_eq!(binomial(10, 5).unwrap(), 252);

    let fib_denom = [1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0];
    let mut fib = [0.0f64; 7];
    let mut prod = [0.0f64; 7];
    ogf_inv(&fib_denom, &mut fib).unwrap();
    ogf_mul(&fib_denom, &fib, &mut prod).unwrap();
    assert!((fib[6] - 13.0).abs() < 1e-12);
    assert!((prod[0] - 1.0).abs() < 1e-12 && prod[5].abs() < 1e-12);

    let non_empty_set = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut bell_egf = [0.0f64; 7];
    let mut sq_egf = [0.0f64; 7];
    egf_exp_zero_const(&non_empty_set, &mut bell_egf).unwrap();
    assert!((bell_egf[6] - 203.0).abs() < 1e-9);
    let ones = [1.0; 5];
    egf_mul(&ones, &ones, &mut sq_egf[..5]).unwrap();
    assert!((sq_egf[4] - 16.0).abs() < 1e-12);
}

#[test]
fn ramsey_r33_witness_and_fano_bibd_incidence() {
    let mut red5 = [0u16; 5];
    let out5 = find_ramsey_coloring(5, 3, 3, 10_000, &mut red5).unwrap();
    assert!(matches!(out5, RamseyWitnessOutcome::ColoringFound { .. }));
    assert!(is_ramsey_coloring_valid(5, 3, 3, &red5).unwrap());

    let mut red6 = [0u16; 6];
    let out6 = find_ramsey_coloring(6, 3, 3, 50_000, &mut red6).unwrap();
    assert!(matches!(out6, RamseyWitnessOutcome::ExhaustedUnsat { .. }));
    assert!(matches!(
        find_ramsey_coloring(6, 3, 3, 3, &mut red6),
        Err(CombinatoricsError::StepLimitExceeded { max_steps: 3 })
    ));

    let fano = fano_plane_bibd().unwrap();
    assert_eq!(
        (
            fano.params().v,
            fano.params().b,
            fano.params().r,
            fano.params().k,
            fano.params().lambda
        ),
        (7, 7, 3, 3, 1)
    );
    assert!(fano.is_symmetric() && fano.is_steiner_two_design());

    let ag23 = affine_plane_sts9().unwrap();
    assert_eq!(
        (ag23.params().v, ag23.params().b, ag23.params().r),
        (9, 12, 4)
    );
    assert!(BlockDesign::validate_bibd(7, 3, 1, &[0b0111, 0b1110]).is_err());
}
