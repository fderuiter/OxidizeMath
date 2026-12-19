use super::*;

#[test]
#[verified_engine::verified]
fn test_tonelli_shanks_branches_and_refinement() {
    assert!(AmbsDsp::tonelli_shanks(&Integer::from(1), &Integer::from(0)).is_err());
    assert!(AmbsDsp::tonelli_shanks(&Integer::from(1), &Integer::from(1)).is_err());
    assert!(AmbsDsp::tonelli_shanks(&Integer::from(1), &Integer::from(-3)).is_err());

    let p2 = Integer::from(2);
    assert_eq!(
        AmbsDsp::tonelli_shanks(&Integer::from(0), &p2).unwrap(),
        vec![Integer::from(0)]
    );
    assert_eq!(
        AmbsDsp::tonelli_shanks(&Integer::from(1), &p2).unwrap(),
        vec![Integer::from(1)]
    );
    assert_eq!(
        AmbsDsp::compute_modular_square_roots(&Integer::from(1), &Integer::from(6)).unwrap(),
        vec![Integer::from(1), Integer::from(5)]
    );

    let p7 = Integer::from(7);
    assert_eq!(
        AmbsDsp::tonelli_shanks(&Integer::from(0), &p7).unwrap(),
        vec![Integer::from(0)]
    );
    assert!(
        AmbsDsp::tonelli_shanks(&Integer::from(3), &p7)
            .unwrap()
            .is_empty()
    );
    let mut r7 = AmbsDsp::tonelli_shanks(&Integer::from(2), &p7).unwrap();
    r7.sort();
    assert_eq!(r7, vec![Integer::from(3), Integer::from(4)]);

    // p = 41 (p - 1 = 5 * 2^3) exercises multi-step Tonelli-Shanks refinement
    let p41 = Integer::from(41);
    let mut r41 = AmbsDsp::tonelli_shanks(&Integer::from(2), &p41).unwrap();
    r41.sort();
    assert_eq!(r41, vec![Integer::from(17), Integer::from(24)]);

    // p = 17 (p - 1 = 2^4) exercises high 2-adic valuation
    let p17 = Integer::from(17);
    let mut r17 = AmbsDsp::tonelli_shanks(&Integer::from(2), &p17).unwrap();
    r17.sort();
    assert_eq!(r17, vec![Integer::from(6), Integer::from(11)]);
}

fn brute_force_modular_roots(a: i64, modulus: u64) -> Vec<Integer> {
    let m_i64 = i64::try_from(modulus).unwrap();
    let target = a.rem_euclid(m_i64);
    (0..m_i64)
        .filter(|&x| (x * x).rem_euclid(m_i64) == target)
        .map(Integer::from)
        .collect()
}

#[test]
fn test_hensels_lifting_singular_two_adic_and_edge_cases() {
    assert!(AmbsDsp::hensels_lifting(&Integer::from(1), &Integer::from(0), 2).is_err());
    assert!(AmbsDsp::hensels_lifting(&Integer::from(1), &Integer::from(1), 2).is_err());
    assert!(AmbsDsp::hensels_lifting(&Integer::from(1), &Integer::from(-2), 2).is_err());
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(5), &Integer::from(2), 0).unwrap(),
        vec![Integer::from(0)]
    );

    let p2 = Integer::from(2);
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(9), &p2, 4).unwrap(),
        vec![3, 5, 11, 13]
            .into_iter()
            .map(Integer::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(1), &p2, 3).unwrap(),
        vec![1, 3, 5, 7]
            .into_iter()
            .map(Integer::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(4), &p2, 4).unwrap(),
        vec![2, 6, 10, 14]
            .into_iter()
            .map(Integer::from)
            .collect::<Vec<_>>()
    );
    assert!(
        AmbsDsp::hensels_lifting(&Integer::from(5), &p2, 3)
            .unwrap()
            .is_empty()
    );
    assert!(
        AmbsDsp::hensels_lifting(&Integer::from(3), &p2, 2)
            .unwrap()
            .is_empty()
    );
    assert!(
        AmbsDsp::hensels_lifting(&Integer::from(2), &p2, 3)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(0), &p2, 3).unwrap(),
        vec![Integer::from(0), Integer::from(4)]
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(17), &p2, 5).unwrap(),
        brute_force_modular_roots(17, 32)
    );
}

#[test]
fn test_hensels_lifting_singular_odd_prime_and_negative_residues() {
    let p3 = Integer::from(3);
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(9), &p3, 3).unwrap(),
        vec![3, 6, 12, 15, 21, 24]
            .into_iter()
            .map(Integer::from)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(0), &p3, 2).unwrap(),
        vec![Integer::from(0), Integer::from(3), Integer::from(6)]
    );
    assert!(
        AmbsDsp::hensels_lifting(&Integer::from(3), &p3, 2)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(2), &Integer::from(7), 2).unwrap(),
        vec![Integer::from(10), Integer::from(39)]
    );

    // Negative residues must normalize identically to their Euclidean representatives
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(-7), &Integer::from(2), 4).unwrap(),
        brute_force_modular_roots(-7, 16)
    );
    assert!(
        AmbsDsp::hensels_lifting(&Integer::from(-1), &Integer::from(2), 3)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(-18), &p3, 3).unwrap(),
        brute_force_modular_roots(-18, 27)
    );
    assert_eq!(
        AmbsDsp::hensels_lifting(&Integer::from(-9), &p3, 2).unwrap(),
        brute_force_modular_roots(-9, 9)
    );
}

#[test]
fn test_compute_modular_square_roots_composite_singular_moduli() {
    for &modulus in &[36_u64, 72_u64] {
        let m_int = Integer::from(modulus);
        for &a in &[0_i64, 1, 4, 9, 16, 25, 36, -7, -27] {
            let roots = AmbsDsp::compute_modular_square_roots(&Integer::from(a), &m_int).unwrap();
            assert_eq!(
                roots,
                brute_force_modular_roots(a, modulus),
                "mismatch for a={a} mod {modulus}"
            );
        }
    }
}
