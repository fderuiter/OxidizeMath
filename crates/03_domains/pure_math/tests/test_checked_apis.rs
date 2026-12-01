//! Integration tests for checked APIs and typed `NumberTheoryError` / `MathError`
//! return values across `pure_math`.

use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use num_complex::Complex64;
use pure_math::error::NumberTheoryError;
use pure_math::math_types::Integer;
use pure_math::pure_math::algebra::fields::Fp;
use pure_math::pure_math::algebra::group::{CyclicElement, Permutation, Zn};
use pure_math::pure_math::algebra::traits::Field;
use pure_math::pure_math::analysis::complex::mapping::SchwarzChristoffel;
use pure_math::pure_math::analysis::complex::surfaces::NthRootSurface;
use pure_math::pure_math::number_theory::class_number::{
    BQF, MAX_DISCRIMINANT_MAGNITUDE, checked_class_number, class_number,
};
use pure_math::pure_math::number_theory::hurwitz_kronecker::{
    MAX_HURWITZ_SUM_PRIME, checked_hurwitz_class_number, checked_verify_summation_formula,
    checked_weighted_class_number, hurwitz_class_number, verify_summation_formula,
};
use pure_math::pure_math::number_theory::q_series::QSeries;
use verified_engine::engine::VerifiedEngine;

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
fn qseries_checked_div_inexact_overflow_and_pow_trailing_square() {
    let one = QSeries::from_vec(vec![1_i64, 0, 0]);
    let two_minus_q = QSeries::from_vec(vec![2_i64, -1, 0]);
    assert_eq!(
        one.checked_div(&two_minus_q),
        Err(NumberTheoryError::InexactQSeriesDivision)
    );

    let min_num = QSeries::from_vec(vec![i64::MIN]);
    let neg_one = QSeries::from_vec(vec![-1_i64]);
    assert_eq!(
        min_num.checked_div(&neg_one),
        Err(NumberTheoryError::ArithmeticOverflow)
    );

    let mut num64 = vec![0_i64; 64];
    num64[0] = 1;
    let mut den64 = vec![0_i64; 64];
    den64[0] = 1;
    den64[1] = -2;
    assert_eq!(
        QSeries::from_vec(num64).checked_div(&QSeries::from_vec(den64)),
        Err(NumberTheoryError::ArithmeticOverflow)
    );

    let base_i32 = QSeries::from_vec(vec![40_000_i32, 0]);
    assert_eq!(base_i32.pow(2).coeffs, vec![1_600_000_000, 0]);
    assert_eq!(base_i32.checked_pow(2), Ok(base_i32.pow(2)));

    let half_max = QSeries::from_vec(vec![i64::MAX / 2, 0]);
    assert_eq!(half_max.pow(1).coeffs, vec![i64::MAX / 2, 0]);
}

#[test]
fn bqf_is_reduced_strict_positive_definite_and_i128_discriminant() {
    for bad in [
        BQF::new(-1, 0, -2),
        BQF::new(1, 0, -2),
        BQF::new(1, 2, 1),
        BQF::new(1, -1, 1),
        BQF::new(2, -2, 3),
        BQF::new(2, -1, 2),
        BQF::new(1, i64::MIN, 1),
    ] {
        assert!(!bad.is_reduced(), "expected non-reduced BQF for {bad:?}");
    }

    for good in [BQF::new(1, 1, 1), BQF::new(2, 1, 2), BQF::new(2, -1, 3)] {
        assert!(good.is_reduced(), "expected reduced BQF for {good:?}");
    }

    let min_b = BQF::new(1, i64::MIN, 1);
    let expected_min_b = (1_i128 << 126) - 4;
    assert_eq!(min_b.checked_discriminant(), Ok(expected_min_b));
    assert_eq!(min_b.discriminant(), expected_min_b);

    let extreme_neg = BQF::new(i64::MAX, i64::MIN, i64::MAX);
    assert_eq!(
        extreme_neg.checked_discriminant(),
        Err(NumberTheoryError::ArithmeticOverflow)
    );
    assert_eq!(extreme_neg.discriminant(), i128::MIN);

    let extreme_pos = BQF::new(i64::MAX, i64::MIN, i64::MIN);
    assert_eq!(
        extreme_pos.checked_discriminant(),
        Err(NumberTheoryError::ArithmeticOverflow)
    );
    assert_eq!(extreme_pos.discriminant(), i128::MAX);
}

#[test]
fn checked_class_number_and_hurwitz_caps_prevent_overflow_and_abort() {
    assert_eq!(checked_class_number(-3), Ok(1));
    assert_eq!(checked_class_number(-23), Ok(3));
    assert_eq!(
        checked_class_number(i64::MIN),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert_eq!(
        checked_class_number(-(MAX_DISCRIMINANT_MAGNITUDE as i64) - 1),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert_eq!(class_number(i64::MIN), 0);

    assert_eq!(
        checked_weighted_class_number(i64::MIN),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert_eq!(
        checked_hurwitz_class_number(i64::MIN),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert_eq!(hurwitz_class_number(i64::MIN), 0.0);

    assert_eq!(checked_verify_summation_formula(0), Ok(false));
    assert_eq!(checked_verify_summation_formula(1), Ok(false));
    assert_eq!(checked_verify_summation_formula(23), Ok(true));
    assert_eq!(
        checked_verify_summation_formula(MAX_HURWITZ_SUM_PRIME + 1),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert_eq!(
        checked_verify_summation_formula(u64::MAX),
        Err(NumberTheoryError::DiscriminantMagnitudeExceedsCap)
    );
    assert!(!verify_summation_formula(0));
    assert!(!verify_summation_formula(u64::MAX));
}
