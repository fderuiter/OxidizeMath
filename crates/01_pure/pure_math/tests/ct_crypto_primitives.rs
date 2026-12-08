//! Verification tests for constant-time Montgomery limbs, slice-backed NTT, and projective curve ladders.

use pure_math::pure_math::algebra::fields::{
    MontgomeryContext, MontgomeryLimbs, ct_mod_inv_u64, ct_mod_pow_u64,
};
use pure_math::pure_math::algebra::polynomial::{
    cyclotomic_reduce_in_place, ntt_forward_in_place, ntt_inverse_in_place,
    ntt_mul_negacyclic_in_place,
};
use pure_math::pure_math::elliptic_curves::{ConstantTimeWeierstrassCurve, ProjectivePoint};

const P256_P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];
const P256_A: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFFC,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];
const P256_B: [u64; 4] = [
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
];
const P256_GX: [u64; 4] = [
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
];
const P256_GY: [u64; 4] = [
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
];
const P256_N: [u64; 4] = [
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

#[test]
fn test_montgomery_limbs_p256_arithmetic_and_inverse() {
    let ctx = MontgomeryContext::new(P256_P).expect("P-256 prime context");
    let a = ctx.to_montgomery([7, 11, 13, 17]);
    let b = ctx.to_montgomery([19, 23, 29, 31]);
    let sum = ctx.add(a, b);
    let diff = ctx.sub(sum, b);
    assert_eq!(ctx.from_montgomery(diff), [7, 11, 13, 17]);

    let inv_a = ctx.ct_inverse(a).expect("nonzero element invertible");
    let prod = ctx.mul(a, inv_a);
    assert_eq!(ctx.from_montgomery(prod), [1, 0, 0, 0]);
    assert!(ctx.ct_inverse(MontgomeryLimbs::zero()).is_none());

    assert_eq!(ct_mod_pow_u64(3, 5, 17), 5);
    let inv_3329 = ct_mod_inv_u64(17, 3329).expect("17 mod 3329");
    assert_eq!((17 * inv_3329) % 3329, 1);
}

#[test]
fn test_ntt_roundtrip_and_negacyclic_mul() {
    // ML-DSA prime q = 8380417, n = 256, primitive 512th root psi = 1753, omega = psi^2 mod q
    let q = 8_380_417_u64;
    let psi = 1_753_u64;
    let omega = (psi * psi) % q;
    let mut a = [0_u64; 256];
    let mut b = [0_u64; 256];
    a[0] = 3;
    a[1] = 5;
    a[255] = 7;
    b[0] = 2;
    b[1] = 11;

    let mut roundtrip = a;
    ntt_forward_in_place(&mut roundtrip, q, omega).expect("forward NTT");
    ntt_inverse_in_place(&mut roundtrip, q, omega).expect("inverse NTT");
    assert_eq!(roundtrip, a);

    let mut sa = [0_u64; 256];
    let mut sb = [0_u64; 256];
    let mut prod = [0_u64; 256];
    ntt_mul_negacyclic_in_place(&a, &b, q, psi, &mut sa, &mut sb, &mut prod)
        .expect("negacyclic NTT product");

    // Reference schoolbook negacyclic product mod (X^256 + 1)
    let mut full = [0_u64; 512];
    for i in 0..256 {
        for j in 0..256 {
            full[i + j] = (full[i + j] + a[i] * b[j]) % q;
        }
    }
    let mut expected = [0_u64; 256];
    cyclotomic_reduce_in_place(&full, q, &mut expected).expect("cyclotomic reduce");
    assert_eq!(prod, expected);
}

#[test]
fn test_ntt_mul_negacyclic_rejects_invalid_q_and_n_without_panicking() {
    use pure_math::error::NumberTheoryError;

    let a = [1_u64; 4];
    let b = [2_u64; 4];
    let mut sa = [0_u64; 4];
    let mut sb = [0_u64; 4];
    let mut out = [0_u64; 4];

    assert_eq!(
        ntt_mul_negacyclic_in_place(&a, &b, 0, 3, &mut sa, &mut sb, &mut out),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: 0 })
    );
    assert_eq!(
        ntt_mul_negacyclic_in_place(&a, &b, 2, 3, &mut sa, &mut sb, &mut out),
        Err(NumberTheoryError::InvalidPrimeModulus { modulus: 2 })
    );

    let mut empty = [];
    let mut empty_sa = [];
    let mut empty_sb = [];
    assert_eq!(
        ntt_mul_negacyclic_in_place(&[], &[], 0, 3, &mut empty_sa, &mut empty_sb, &mut empty),
        Err(NumberTheoryError::ModuloError)
    );

    let a3 = [1_u64; 3];
    let b3 = [2_u64; 3];
    let mut sa3 = [0_u64; 3];
    let mut sb3 = [0_u64; 3];
    let mut out3 = [0_u64; 3];
    assert_eq!(
        ntt_mul_negacyclic_in_place(&a3, &b3, 0, 3, &mut sa3, &mut sb3, &mut out3),
        Err(NumberTheoryError::ModuloError)
    );
}

#[test]
fn test_constant_time_p256_ladder() {
    let ctx = MontgomeryContext::new(P256_P).expect("P-256 prime");
    let curve = ConstantTimeWeierstrassCurve::new(ctx, P256_A, P256_B).expect("P-256 curve");
    let g = ProjectivePoint::from_affine(&ctx, P256_GX, P256_GY);
    assert!(curve.is_on_curve(&g));

    let g2_add = curve.add(&g, &g);
    let g2_dbl = curve.double(&g);
    let g2_mul = curve.scalar_mul(&g, &[2, 0, 0, 0]);
    assert_eq!(g2_add.to_affine(&ctx), g2_dbl.to_affine(&ctx));
    assert_eq!(g2_dbl.to_affine(&ctx), g2_mul.to_affine(&ctx));

    let g3_add = curve.add(&g2_dbl, &g);
    let g3_mul = curve.scalar_mul(&g, &[3, 0, 0, 0]);
    assert_eq!(g3_add.to_affine(&ctx), g3_mul.to_affine(&ctx));

    // [n]G == Infinity on P-256!
    let inf = curve.scalar_mul(&g, &P256_N);
    assert_eq!(inf.ct_is_infinity(), 1);
    assert!(inf.to_affine(&ctx).is_none());
}
