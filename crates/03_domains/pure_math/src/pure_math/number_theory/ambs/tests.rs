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

#[test]
#[verified_engine::verified]
fn test_brent_pollard_rho_trivial_cycles_and_64bit_sigma() {
    assert!(prime_factors(0).is_empty());
    assert!(prime_factors(1).is_empty());
    assert_eq!(brent_pollard_rho(4), 2);
    // n = 25 hits a trivial cycle g == 25 at c = 1, y0 = 2 and increments c to find 5
    assert_eq!(brent_pollard_rho(25), 5);
    assert_eq!(brent_pollard_rho(49), 7);
    let sq = 4_294_967_291_u64 * 4_294_967_291_u64;
    assert_eq!(brent_pollard_rho(sq), 4_294_967_291);
    assert_eq!(prime_factors(sq), vec![(4_294_967_291, 2)]);
    assert_eq!(
        prime_factors(18_446_744_073_709_551_557),
        vec![(18_446_744_073_709_551_557, 1)]
    );

    assert_eq!(sigma(0), 0);
    assert_eq!(sigma(1), 1);
    assert_eq!(sigma(6), 12);
    assert_eq!(sigma(28), 56);
    assert_eq!(
        sigma(18_446_744_073_709_551_557),
        18_446_744_073_709_551_558
    );
    assert_eq!(sigma(18_446_744_073_709_551_612), u64::MAX);
}
