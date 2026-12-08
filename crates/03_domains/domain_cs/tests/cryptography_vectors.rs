//! Verification tests for NIST FIPS 203 ML-KEM, ML-DSA, constant-time ECDSA/EdDSA, and Tate pairings.

use domain_cs::cs::CsScratch;
use domain_cs::cs::cryptography::{
    BilinearPairingCurve, MlDsaSecurityLevel, MlKemVariant, PairingPoint, ecdsa_p256_public_key,
    ecdsa_p256_sign, ecdsa_p256_verify, ed25519_public_key, ed25519_sign, ed25519_verify,
    ml_dsa_keygen_in_place, ml_dsa_sign_in_place, ml_dsa_verify_in_place, ml_kem_decaps_in_place,
    ml_kem_encaps_derand_in_place, ml_kem_encaps_in_place, ml_kem_keygen_derand_in_place,
    ml_kem_keygen_in_place, sha3_256, tate_pairing_with_distortion,
};
use math_rng::{BASE_SEED, OxidizeRng};

#[test]
fn test_sha3_256_nist_empty_vector() {
    let digest = sha3_256(b"");
    let expected: [u8; 32] = [
        0xa7, 0xff, 0xc6, 0xf8, 0xbf, 0x1e, 0xd7, 0x66, 0x51, 0xc1, 0x47, 0x56, 0xa0, 0x61, 0xd6,
        0x62, 0xf5, 0x80, 0xff, 0x4d, 0xe4, 0x3b, 0x49, 0xfa, 0x82, 0xd8, 0x0a, 0x4b, 0x80, 0xf8,
        0x43, 0x4a,
    ];
    assert_eq!(digest, expected);
}

#[test]
fn test_ml_kem_all_variants_and_implicit_rejection() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let mut rng = OxidizeRng::new(BASE_SEED);
    for variant in [
        MlKemVariant::MlKem512,
        MlKemVariant::MlKem768,
        MlKemVariant::MlKem1024,
    ] {
        let sz = variant.sizes();
        let mut ek = vec![0_u8; sz.ek_bytes];
        let mut dk = vec![0_u8; sz.dk_bytes];
        let mut ct = vec![0_u8; sz.ct_bytes];
        let mut ss_enc = [0_u8; 32];
        let mut ss_dec = [0_u8; 32];

        ml_kem_keygen_in_place(variant, &mut rng, &mut ek, &mut dk, &mut scratch).unwrap();
        ml_kem_encaps_in_place(variant, &ek, &mut rng, &mut ct, &mut ss_enc, &mut scratch).unwrap();
        ml_kem_decaps_in_place(variant, &dk, &ct, &mut ss_dec, &mut scratch).unwrap();
        assert_eq!(ss_enc, ss_dec);

        // Tamper ciphertext -> implicit rejection must return a different deterministic key.
        ct[0] ^= 0x01;
        let mut ss_bad = [0_u8; 32];
        ml_kem_decaps_in_place(variant, &dk, &ct, &mut ss_bad, &mut scratch).unwrap();
        assert_ne!(ss_bad, ss_enc);
    }
}

#[test]
fn test_ml_kem_512_deterministic_reproducibility() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let d = [0x42_u8; 32];
    let z = [0x99_u8; 32];
    let m = [0xAB_u8; 32];
    let mut ek1 = [0_u8; 800];
    let mut dk1 = [0_u8; 1632];
    let mut ct1 = [0_u8; 768];
    let mut ss1 = [0_u8; 32];
    let mut ek2 = [0_u8; 800];
    let mut dk2 = [0_u8; 1632];
    let mut ct2 = [0_u8; 768];
    let mut ss2 = [0_u8; 32];
    ml_kem_keygen_derand_in_place(
        MlKemVariant::MlKem512,
        &d,
        &z,
        &mut ek1,
        &mut dk1,
        &mut scratch,
    )
    .unwrap();
    ml_kem_keygen_derand_in_place(
        MlKemVariant::MlKem512,
        &d,
        &z,
        &mut ek2,
        &mut dk2,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(ek1, ek2);
    assert_eq!(dk1, dk2);
    ml_kem_encaps_derand_in_place(
        MlKemVariant::MlKem512,
        &ek1,
        &m,
        &mut ct1,
        &mut ss1,
        &mut scratch,
    )
    .unwrap();
    ml_kem_encaps_derand_in_place(
        MlKemVariant::MlKem512,
        &ek2,
        &m,
        &mut ct2,
        &mut ss2,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(ct1, ct2);
    assert_eq!(ss1, ss2);
}

#[test]
fn test_ml_dsa_sign_verify_and_tamper_rejection() {
    let mut scratch = CsScratch::with_capacity(512 * 1024);
    let seed = [0x5A_u8; 32];
    for level in [MlDsaSecurityLevel::MlDsa44, MlDsaSecurityLevel::MlDsa65] {
        let sz = level.sizes();
        let mut pk = vec![0_u8; sz.pk_bytes];
        let mut sk = vec![0_u8; sz.sk_bytes];
        let mut sig = vec![0_u8; sz.sig_bytes];
        ml_dsa_keygen_in_place(level, &seed, &mut pk, &mut sk, &mut scratch).unwrap();
        ml_dsa_sign_in_place(level, &sk, b"post-quantum-msg", &mut sig, &mut scratch).unwrap();
        ml_dsa_verify_in_place(level, &pk, b"post-quantum-msg", &sig, &mut scratch).unwrap();
        assert!(ml_dsa_verify_in_place(level, &pk, b"tampered-msg", &sig, &mut scratch).is_err());
    }
}

#[test]
fn test_ecdsa_p256_and_ed25519_signatures() {
    let sk = [0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF, 0x42, 0];
    let pk_ec = ecdsa_p256_public_key(&sk).unwrap();
    let sig_ec = ecdsa_p256_sign(&sk, b"hello p256").unwrap();
    ecdsa_p256_verify(&pk_ec, b"hello p256", &sig_ec).unwrap();
    assert!(ecdsa_p256_verify(&pk_ec, b"wrong msg", &sig_ec).is_err());

    let pk_ed = ed25519_public_key(&sk).unwrap();
    let sig_ed = ed25519_sign(&sk, b"hello ed25519").unwrap();
    ed25519_verify(&pk_ed, b"hello ed25519", &sig_ed).unwrap();
    assert!(ed25519_verify(&pk_ed, b"wrong msg", &sig_ed).is_err());
}

#[test]
fn test_tate_pairing_bilinearity_and_non_degeneracy() {
    // Supersingular E(F_59): y^2 = x^3 + x has order p + 1 = 60, divisible by r = 5.
    // Point (25, 30) satisfies 30^2 = 900 = 15 (mod 59) and 25^3 + 25 = 15650 = 15 (mod 59), order 5.
    let curve = BilinearPairingCurve::new(59, 5).unwrap();
    let p = PairingPoint::from_fp(25, 30, 59);
    assert!(curve.is_on_curve(p));
    assert_eq!(curve.scalar_mul(p, 5), PairingPoint::Infinity);

    let e_pp = tate_pairing_with_distortion(&curve, p, p).unwrap();
    assert_ne!(e_pp, domain_cs::cs::cryptography::Fp2Element::one());
    assert_eq!(
        e_pp.pow_u128(5, 59),
        domain_cs::cs::cryptography::Fp2Element::one()
    );

    let p2 = curve.scalar_mul(p, 2);
    let p3 = curve.scalar_mul(p, 3);
    let e_2p_3p = tate_pairing_with_distortion(&curve, p2, p3).unwrap();
    assert_eq!(e_2p_3p, e_pp.pow_u128(6, 59));
}
