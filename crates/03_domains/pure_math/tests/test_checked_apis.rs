//! Integration tests for checked APIs and typed `NumberTheoryError` / `MathError`
//! return values across `pure_math`.

use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use num_complex::Complex64;
use pure_math::error::NumberTheoryError;
use pure_math::math_types::Integer;
use pure_math::pure_math::algebra::fields::Fp;
use pure_math::pure_math::algebra::group::{CyclicElement, Permutation, Zn};
use pure_math::pure_math::algebra::traits::{Field, Group, Monoid, Ring, Semigroup};
use pure_math::pure_math::analysis::complex::mapping::SchwarzChristoffel;
use pure_math::pure_math::analysis::complex::surfaces::NthRootSurface;
use pure_math::pure_math::number_theory::ambs::{prime_factors, sigma};
use pure_math::pure_math::number_theory::primes::{MAX_SIEVE_LIMIT, is_prime, try_primes_up_to};
use pure_math::pure_math::number_theory::q_series::QSeries;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn integer_modular_and_parsing_apis_return_stack_allocated_errors() {
    assert_eq!(
        Integer::from_str_radix("101", 1),
        Err(NumberTheoryError::InvalidRadix { radix: 1 })
    );
    assert_eq!(
        Integer::from_str_radix("101", 37),
        Err(NumberTheoryError::InvalidRadix { radix: 37 })
    );
    assert_eq!(
        Integer::parse("not_an_integer"),
        Err(NumberTheoryError::InvalidIntegerLiteral { radix: 10 })
    );

    let a = Integer::from(6);
    let m_zero = Integer::from(0);
    let m_nine = Integer::from(9);
    assert_eq!(
        a.pow_mod(&Integer::from(3), &m_zero),
        Err(NumberTheoryError::ZeroModulus)
    );
    assert_eq!(a.invert(&m_zero), Err(NumberTheoryError::ZeroModulus));
    assert_eq!(a.invert(&m_nine), Err(NumberTheoryError::NoModularInverse));
    assert_eq!(
        Integer::from(3).invert(&Integer::from(7)),
        Ok(Integer::from(5))
    );

    let (no_alloc_ok, _) = VerifiedEngine::run_verified(|| {
        Integer::from_str_radix("xyz", 10).is_err() && Integer::parse("bad").is_err()
    });
    assert!(no_alloc_ok);
}

#[test]
fn qseries_checked_div_and_fp_checked_inverse_handle_singular_divisors() {
    let num = QSeries::from_vec(vec![1_i64, 2, 3]);
    let empty: QSeries<i64> = QSeries::new();
    let zero_const = QSeries::from_vec(vec![0_i64, 1, 0]);
    let valid_den = QSeries::from_vec(vec![1_i64, -1, 0]);

    assert_eq!(
        num.checked_div(&empty),
        Err(NumberTheoryError::DivisionByZeroQSeries)
    );
    assert_eq!(
        num.checked_div(&zero_const),
        Err(NumberTheoryError::DivisionByZeroConstantTerm)
    );
    assert_eq!(num.checked_div(&valid_den), Ok(&num / &valid_den));

    let zero = Fp::<7>::new(0);
    let three = Fp::<7>::new(3);
    assert_eq!(
        zero.checked_inverse(),
        Err(NumberTheoryError::DivisionByZeroFieldElement)
    );
    assert_eq!(three.checked_inverse(), Ok(three.multiplicative_inverse()));
}

#[test]
fn group_complex_and_pde_try_constructors_reject_invalid_parameters() {
    assert_eq!(
        CyclicElement::try_new(3, 0),
        Err(NumberTheoryError::ZeroModulus)
    );
    assert_eq!(Zn::<0>::try_new(1), Err(NumberTheoryError::ZeroModulus));

    let c5 = CyclicElement::try_new(2, 5).unwrap();
    let c7 = CyclicElement::try_new(2, 7).unwrap();
    assert_eq!(
        CyclicElement::try_operate(&c5, &c7),
        Err(MathError::DimensionMismatch {
            expected: Dimension(5),
            actual: Dimension(7),
        })
    );

    assert_eq!(
        Permutation::try_new(vec![0, 2, 2]),
        Err(MathError::InvalidPermutation {
            index: 2,
            value: 2,
            len: 3,
        })
    );
    let p2 = Permutation::identity(2);
    let p3 = Permutation::identity(3);
    assert!(matches!(
        Permutation::try_operate(&p2, &p3),
        Err(MathError::DimensionMismatch { .. })
    ));

    assert!(matches!(
        NthRootSurface::try_new(0),
        Err(MathError::StrictlyOutOfBounds { .. })
    ));
    assert!(matches!(
        SchwarzChristoffel::try_new(
            vec![0.0, 1.0],
            vec![0.5],
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ),
        Err(MathError::DimensionMismatch { .. })
    ));
}

#[test]
fn fp_try_new_and_large_prime_arithmetic_avoid_overflow() {
    assert_eq!(
        Fp::<0>::try_new(1),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: 0 })
    );
    assert_eq!(
        Fp::<1>::try_new(1),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: 1 })
    );
    assert_eq!(
        Fp::<-7>::try_new(1),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: -7 })
    );
    assert_eq!(
        Fp::<4>::try_new(3),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: 4 })
    );

    const P: i64 = 4_294_967_291;
    const P_MAX: i64 = 9_223_372_036_854_775_783;
    let ((prod_val, sum_val, inv_ok, max_prod), metrics) = VerifiedEngine::run_verified(|| {
        let a = Fp::<P>::try_new(P - 1).unwrap();
        let b = Fp::<P>::new(P - 2);
        let prod = a * b;
        let sum = a.ring_ref_add(&b);
        let inv = a.checked_inverse().unwrap();
        let big = Fp::<P_MAX>::new(P_MAX - 1);
        let big_sq = big.ring_ref_mul(&big);
        (
            prod.value(),
            sum.value(),
            (a * inv) == Fp::<P>::one(),
            big_sq.value(),
        )
    });
    assert!(metrics.function_calls > 0);
    assert_eq!(prod_val, 2);
    assert_eq!(sum_val, P - 3);
    assert!(inv_ok);
    assert_eq!(max_prod, 1);
}

#[test]
fn zn_and_cyclic_element_encapsulation_and_u128_addition() {
    assert_eq!(Zn::<0>::try_new(0), Err(NumberTheoryError::ZeroModulus));
    const M: usize = usize::MAX;
    let ((zn_sum, zn_inv_ok, cyc_sum, cyc_mod), metrics) = VerifiedEngine::run_verified(|| {
        let a = Zn::<M>::new(M - 1);
        let b = Zn::<M>::new(M - 2);
        let sum = Zn::<M>::operate(&a, &b);
        let inv_check = Zn::<M>::operate(&a, &a.inverse()) == Zn::<M>::identity();

        let ca = CyclicElement::new(M - 1, M);
        let cb = CyclicElement::new(M - 2, M);
        let csum = CyclicElement::operate(&ca, &cb);
        (sum.value(), inv_check, csum.value(), csum.modulo())
    });
    assert!(metrics.function_calls > 0);
    assert_eq!(zn_sum, M - 3);
    assert!(zn_inv_ok);
    assert_eq!(cyc_sum, M - 3);
    assert_eq!(cyc_mod, M);
}

#[test]
fn miller_rabin_pollard_rho_and_sigma_64bit_boundaries() {
    const P64: u64 = 18_446_744_073_709_551_557;
    const { assert!(is_prime(P64)) };
    assert_eq!(
        try_primes_up_to(MAX_SIEVE_LIMIT + 1),
        Err(NumberTheoryError::SieveLimitExceeded {
            limit: MAX_SIEVE_LIMIT + 1,
            max: MAX_SIEVE_LIMIT,
        })
    );

    let ((mr_ok, empty_ok, sig_sat), metrics) = VerifiedEngine::run_verified(|| {
        let checks = !is_prime(0)
            && !is_prime(1)
            && is_prime(2)
            && is_prime(5)
            && !is_prime(325)
            && !is_prime(2_047)
            && !is_prime(341_550_071_728_321)
            && !is_prime(3_825_123_056_546_413_051)
            && is_prime(4_294_967_291)
            && is_prime(P64)
            && !is_prime(u64::MAX);
        let empty = prime_factors(0).is_empty() && prime_factors(1).is_empty();
        let abundant = sigma(18_446_744_073_709_551_612);
        (checks, empty, abundant)
    });
    assert!(metrics.function_calls > 0);
    assert!(mr_ok);
    assert!(empty_ok);
    assert_eq!(sig_sat, u64::MAX);

    assert_eq!(prime_factors(4), vec![(2, 2)]);
    assert_eq!(prime_factors(25), vec![(5, 2)]);
    assert_eq!(
        prime_factors(4_294_967_291_u64 * 4_294_967_291_u64),
        vec![(4_294_967_291, 2)]
    );
    assert_eq!(prime_factors(P64), vec![(P64, 1)]);
    assert_eq!(
        prime_factors(u64::MAX),
        vec![
            (3, 1),
            (5, 1),
            (17, 1),
            (257, 1),
            (641, 1),
            (65_537, 1),
            (6_700_417, 1),
        ]
    );
}

#[test]
#[should_panic(expected = "Fp<P> modulus P must be a prime integer greater than 1")]
fn fp_composite_modulus_new_panics() {
    let _ = Fp::<4>::new(1);
}

#[test]
#[should_panic(expected = "Zn<N> modulus N must be non-zero")]
fn zn_zero_modulus_identity_panics() {
    let _ = Zn::<0>::identity();
}
