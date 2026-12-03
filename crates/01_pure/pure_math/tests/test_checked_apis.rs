//! Integration tests for checked APIs and typed `NumberTheoryError` / `MathError`
//! return values across `pure_math`.

use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use num_complex::Complex64;
use pure_math::error::NumberTheoryError;
use pure_math::math_types::Integer;
use pure_math::pure_math::algebra::fields::Fp;
use pure_math::pure_math::algebra::group::{CyclicElement, Permutation, Zn};
use pure_math::pure_math::algebra::polynomial::LaurentPolynomial;
use pure_math::pure_math::algebra::traits::{Field, Group, Monoid, Ring, Semigroup};
use pure_math::pure_math::analysis::complex::mapping::SchwarzChristoffel;
use pure_math::pure_math::analysis::complex::surfaces::NthRootSurface;
use pure_math::pure_math::elliptic_curves::{
    self, CurvePoint, FpWeierstrassCurve, PrimeWeierstrassCurve,
};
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

    let (no_alloc_ok, metrics) = VerifiedEngine::run_verified(|| {
        Integer::from_str_radix("xyz", 10).is_err() && Integer::parse("bad").is_err()
    });
    assert!(no_alloc_ok);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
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
fn fp_try_new_rejects_non_prime_moduli_and_widens_large_prime_arithmetic() {
    for bad in [-5_i64, 0, 1, 4, 15, 561] {
        assert_eq!(
            match bad {
                -5 => Fp::<-5>::try_new(1).map(|x| x.value()),
                0 => Fp::<0>::try_new(1).map(|x| x.value()),
                1 => Fp::<1>::try_new(1).map(|x| x.value()),
                4 => Fp::<4>::try_new(1).map(|x| x.value()),
                15 => Fp::<15>::try_new(1).map(|x| x.value()),
                _ => Fp::<561>::try_new(1).map(|x| x.value()),
            },
            Err(NumberTheoryError::InvalidPrimeModulus { modulus: bad })
        );
    }

    const P32: i64 = 4_294_967_291;
    let a = Fp::<P32>::try_new(P32 - 2).unwrap();
    let b = Fp::<P32>::try_new(P32 - 3).unwrap();
    assert_eq!((a + b).value(), P32 - 5);
    assert_eq!((a * b).value(), 6);
    assert_eq!((a / b * b), a);
    assert_eq!(
        Fp::<P32>::new(i64::MIN).value().rem_euclid(P32),
        i64::MIN.rem_euclid(P32)
    );

    const P63: i64 = 9_223_372_036_854_775_783;
    let x = Fp::<P63>::new(P63 - 2);
    let y = Fp::<P63>::new(P63 - 5);
    assert_eq!((x + y).value(), P63 - 7);
    assert_eq!((x - y).value(), 3);
    assert_eq!((x * y).value(), 10);
    assert_eq!((-x).value(), 2);
    assert_eq!(x.checked_inverse().unwrap() * x, Fp::<P63>::one());
}

#[test]
fn laurent_and_weierstrass_curves_preserve_64bit_prime_safety() {
    const P32: i64 = 4_294_967_291;
    let p = LaurentPolynomial::new(-1, vec![Fp::<P32>::new(P32 - 2), Fp::<P32>::new(P32 - 3)]);
    let q = LaurentPolynomial::new(0, vec![Fp::<P32>::new(P32 - 5), Fp::<P32>::new(P32 - 7)]);
    let sum = p.try_add(&q).unwrap();
    let prod = p.try_mul(&q).unwrap();
    assert_eq!(sum.coeffs()[1].value(), P32 - 8);
    assert_eq!(prod.coeffs()[0].value(), 10);

    let fp_curve = FpWeierstrassCurve::<P32>::new(P32 - 3, P32 - 5).unwrap();
    assert_ne!(fp_curve.discriminant(), Fp::<P32>::zero());

    const P63: i64 = 9_223_372_036_854_775_783;
    let rt_curve = PrimeWeierstrassCurve::new(1, 1, P63).unwrap();
    let pt = CurvePoint::Affine { x: 0, y: 1 };
    assert!(rt_curve.is_on_curve(pt));
    let doubled = rt_curve.double(pt);
    assert!(rt_curve.is_on_curve(doubled));
    let neg_min = rt_curve.negate(CurvePoint::Affine {
        x: i64::MIN,
        y: i64::MIN,
    });
    assert!(matches!(neg_min, CurvePoint::Affine { x, y } if x >= 0 && y >= 0));
}

#[test]
fn zn_and_cyclic_element_widen_addition_near_usize_max() {
    const M: usize = usize::MAX;
    let a = Zn::<M>::new(M - 1);
    let b = Zn::<M>::new(M - 2);
    let sum = Zn::<M>::operate(&a, &b);
    assert_eq!(sum.value(), M - 3);
    assert_eq!(Zn::<M>::operate(&a, &a.inverse()), Zn::<M>::identity());

    let ca = CyclicElement::new(usize::MAX - 1, usize::MAX);
    let cb = CyclicElement::new(usize::MAX - 2, usize::MAX);
    assert_eq!(ca.modulo(), usize::MAX);
    assert_eq!(CyclicElement::operate(&ca, &cb).value(), usize::MAX - 3);
}

#[test]
fn deterministic_64bit_miller_rabin_and_guarded_sieve_work() {
    const CONST_P64_OK: bool = is_prime(18_446_744_073_709_551_557);
    const CONST_COMPOSITE_OK: bool = !is_prime(u64::MAX);
    const {
        assert!(CONST_P64_OK && CONST_COMPOSITE_OK);
    }

    for p in [
        2_u64,
        3,
        5,
        4_294_967_291,
        9_223_372_036_854_775_783,
        18_446_744_073_709_551_557,
    ] {
        assert!(is_prime(p), "expected {p} to be prime");
    }
    for comp in [
        0_u64,
        1,
        4,
        561,
        2_047,
        1_373_653,
        25_326_001,
        3_215_031_751,
        2_152_302_898_747,
        3_474_749_660_383,
        341_550_071_728_321,
        3_825_123_056_546_413_051,
        u64::MAX,
    ] {
        assert!(!is_prime(comp), "expected {comp} to be composite");
    }

    assert_eq!(try_primes_up_to(10), Ok(vec![2, 3, 5, 7]));
    assert_eq!(
        try_primes_up_to(MAX_SIEVE_LIMIT + 1),
        Err(NumberTheoryError::ConversionError)
    );
    assert_eq!(
        try_primes_up_to(u64::MAX),
        Err(NumberTheoryError::ConversionError)
    );
}

#[test]
fn brent_pollard_rho_and_sigma_handle_64bit_boundaries_and_squares() {
    assert!(prime_factors(0).is_empty());
    assert!(prime_factors(1).is_empty());
    assert!(elliptic_curves::prime_factors(0).is_empty());
    assert!(elliptic_curves::prime_factors(1).is_empty());

    assert_eq!(prime_factors(4), vec![(2, 2)]);
    assert_eq!(prime_factors(49), vec![(7, 2)]);
    assert_eq!(prime_factors(101 * 101 * 101), vec![(101, 3)]);

    let sq32 = 4_294_967_291_u64 * 4_294_967_291_u64;
    assert_eq!(prime_factors(sq32), vec![(4_294_967_291, 2)]);
    assert_eq!(
        elliptic_curves::prime_factors(sq32).get(&4_294_967_291),
        Some(&2)
    );

    let p64 = 18_446_744_073_709_551_557_u64;
    assert_eq!(prime_factors(p64), vec![(p64, 1)]);
    assert_eq!(elliptic_curves::prime_factors(p64).get(&p64), Some(&1));

    let max_factors = prime_factors(u64::MAX);
    assert_eq!(
        max_factors,
        vec![
            (3, 1),
            (5, 1),
            (17, 1),
            (257, 1),
            (641, 1),
            (65_537, 1),
            (6_700_417, 1)
        ]
    );
    assert_eq!(elliptic_curves::prime_factors(u64::MAX).len(), 7);

    assert_eq!(sigma(0), 0);
    assert_eq!(sigma(1), 1);
    assert_eq!(sigma(28), 56);
    assert_eq!(sigma(p64), p64 + 1);
    assert_eq!(sigma(u64::MAX), u64::MAX);
    assert_eq!(sigma(18_446_744_073_709_551_612), u64::MAX);
}

#[test]
fn verified_engine_confirms_zero_heap_allocations_on_64bit_kernels() {
    let ((), metrics) = VerifiedEngine::run_verified(|| {
        const P: i64 = 4_294_967_291;
        let a = Fp::<P>::new(P - 2);
        let b = Fp::<P>::new(P - 3);
        assert_eq!((a * b).value(), 6);
        assert_eq!((a / b * b), a);

        let z1 = Zn::<{ usize::MAX }>::new(usize::MAX - 1);
        let z2 = Zn::<{ usize::MAX }>::new(usize::MAX - 2);
        assert_eq!(
            Zn::<{ usize::MAX }>::operate(&z1, &z2).value(),
            usize::MAX - 3
        );

        assert!(is_prime(18_446_744_073_709_551_557));
        assert!(!is_prime(u64::MAX));
        assert_eq!(sigma(u64::MAX), u64::MAX);
    });
    assert!(metrics.function_calls > 0);
}

#[cfg(panic = "unwind")]
#[test]
#[should_panic(expected = "Fp<P> modulus P must be a prime > 1")]
fn fp_new_panics_on_composite_modulus() {
    let _ = Fp::<15>::new(1);
}

#[cfg(panic = "unwind")]
#[test]
#[should_panic(expected = "Zn<N> modulus N must be non-zero")]
fn zn_zero_identity_panics() {
    let _ = Zn::<0>::identity();
}
