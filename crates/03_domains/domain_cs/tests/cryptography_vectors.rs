//! Verification tests for NIST FIPS 203 ML-KEM, ML-DSA, constant-time ECDSA/EdDSA, and Tate pairings.

use domain_cs::cs::CsScratch;
use domain_cs::cs::cryptography::{
    BilinearPairingCurve, Ed25519PublicKey, Ed25519Signature, Fp2Element, MlDsaSecurityLevel,
    MlKemVariant, PairingPoint, ecdsa_p256_public_key, ecdsa_p256_sign, ecdsa_p256_verify,
    ed25519_public_key, ed25519_sign, ed25519_verify, ml_dsa_keygen_in_place, ml_dsa_sign_in_place,
    ml_dsa_verify_in_place, ml_kem_decaps_in_place, ml_kem_encaps_derand_in_place,
    ml_kem_encaps_in_place, ml_kem_keygen_derand_in_place, ml_kem_keygen_in_place, sha3_256,
    tate_pairing, tate_pairing_with_distortion,
};
use domain_cs::error::CryptoError;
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

const ED25519_P_LIMBS: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFED,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];

const ED25519_SMALL_ORDER_POINTS: [([u64; 4], [u64; 4]); 8] = [
    ([0, 0, 0, 0], [1, 0, 0, 0]),
    (
        [
            0x215e_b9b9_3aba_2ea3,
            0xa3e6_c38f_ec1a_1dc7,
            0x16cc_66cd_c721_b544,
            0x602a_465f_f9c6_b5d7,
        ],
        [
            0x4fd8_4d3d_706a_17c7,
            0x0f67_100d_760b_3cba,
            0xc6cc_392c_fa53_202a,
            0x7a03_ac92_77fd_c74e,
        ],
    ),
    (
        [
            0xc4ee_1b27_4a0e_a0b0,
            0x2f43_1806_ad2f_e478,
            0x2b4d_0099_3dfb_d7a7,
            0x2b83_2480_4fc1_df0b,
        ],
        [0, 0, 0, 0],
    ),
    (
        [
            0x215e_b9b9_3aba_2ea3,
            0xa3e6_c38f_ec1a_1dc7,
            0x16cc_66cd_c721_b544,
            0x602a_465f_f9c6_b5d7,
        ],
        [
            0xb027_b2c2_8f95_e826,
            0xf098_eff2_89f4_c345,
            0x3933_c6d3_05ac_dfd5,
            0x05fc_536d_8802_38b1,
        ],
    ),
    (
        [0, 0, 0, 0],
        [
            0xffff_ffff_ffff_ffec,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x7fff_ffff_ffff_ffff,
        ],
    ),
    (
        [
            0xdea1_4646_c545_d14a,
            0x5c19_3c70_13e5_e238,
            0xe933_9932_38de_4abb,
            0x1fd5_b9a0_0639_4a28,
        ],
        [
            0xb027_b2c2_8f95_e826,
            0xf098_eff2_89f4_c345,
            0x3933_c6d3_05ac_dfd5,
            0x05fc_536d_8802_38b1,
        ],
    ),
    (
        [
            0x3b11_e4d8_b5f1_5f3d,
            0xd0bc_e7f9_52d0_1b87,
            0xd4b2_ff66_c204_2858,
            0x547c_db7f_b03e_20f4,
        ],
        [0, 0, 0, 0],
    ),
    (
        [
            0xdea1_4646_c545_d14a,
            0x5c19_3c70_13e5_e238,
            0xe933_9932_38de_4abb,
            0x1fd5_b9a0_0639_4a28,
        ],
        [
            0x4fd8_4d3d_706a_17c7,
            0x0f67_100d_760b_3cba,
            0xc6cc_392c_fa53_202a,
            0x7a03_ac92_77fd_c74e,
        ],
    ),
];

#[test]
fn test_ed25519_rejects_identity_and_all_small_order_keys() {
    let forged_sig = Ed25519Signature {
        rx: [0, 0, 0, 0],
        ry: [1, 0, 0, 0],
        s: [0, 0, 0, 0],
    };
    for (x, y) in ED25519_SMALL_ORDER_POINTS {
        let pk = Ed25519PublicKey { x, y };
        assert!(matches!(
            ed25519_verify(&pk, b"forged", &forged_sig),
            Err(CryptoError::VerificationFailed { .. })
        ));
    }
}

#[test]
fn test_ed25519_rejects_off_curve_and_non_canonical_coordinates() {
    let sk = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x99, 0];
    let pk = ed25519_public_key(&sk).unwrap();
    let sig = ed25519_sign(&sk, b"canonical-check").unwrap();
    ed25519_verify(&pk, b"canonical-check", &sig).unwrap();

    let off_curve_pk = Ed25519PublicKey {
        x: [1, 0, 0, 0],
        y: [1, 0, 0, 0],
    };
    let off_curve_sig = Ed25519Signature {
        rx: [1, 0, 0, 0],
        ry: [1, 0, 0, 0],
        s: sig.s,
    };
    let bad_pk_x = Ed25519PublicKey {
        x: ED25519_P_LIMBS,
        y: pk.y,
    };
    let bad_pk_y = Ed25519PublicKey {
        x: pk.x,
        y: ED25519_P_LIMBS,
    };
    let bad_sig_rx = Ed25519Signature {
        rx: ED25519_P_LIMBS,
        ry: sig.ry,
        s: sig.s,
    };
    let bad_sig_ry = Ed25519Signature {
        rx: sig.rx,
        ry: ED25519_P_LIMBS,
        s: sig.s,
    };
    for (test_pk, test_sig) in [
        (&off_curve_pk, &sig),
        (&pk, &off_curve_sig),
        (&bad_pk_x, &sig),
        (&bad_pk_y, &sig),
        (&pk, &bad_sig_rx),
        (&pk, &bad_sig_ry),
    ] {
        assert!(matches!(
            ed25519_verify(test_pk, b"canonical-check", test_sig),
            Err(CryptoError::VerificationFailed { .. })
        ));
    }
}

#[test]
fn test_ml_dsa_rejects_non_canonical_sig_and_pk() {
    let mut scratch = CsScratch::with_capacity(512 * 1024);
    let seed = [0x7B_u8; 32];
    let ml_dsa_q: u32 = 8_380_417;
    for level in [
        MlDsaSecurityLevel::MlDsa44,
        MlDsaSecurityLevel::MlDsa65,
        MlDsaSecurityLevel::MlDsa87,
    ] {
        let sz = level.sizes();
        let mut pk = vec![0_u8; sz.pk_bytes];
        let mut sk = vec![0_u8; sz.sk_bytes];
        let mut sig = vec![0_u8; sz.sig_bytes];
        ml_dsa_keygen_in_place(level, &seed, &mut pk, &mut sk, &mut scratch).unwrap();
        ml_dsa_sign_in_place(level, &sk, b"malleability-test", &mut sig, &mut scratch).unwrap();
        ml_dsa_verify_in_place(level, &pk, b"malleability-test", &sig, &mut scratch).unwrap();

        let mut bad_sig = sig.clone();
        let orig_z0 = u32::from_le_bytes(bad_sig[32..36].try_into().unwrap());
        bad_sig[32..36].copy_from_slice(&(orig_z0 + ml_dsa_q).to_le_bytes());
        assert!(matches!(
            ml_dsa_verify_in_place(level, &pk, b"malleability-test", &bad_sig, &mut scratch),
            Err(CryptoError::VerificationFailed { .. })
        ));

        let mut bad_pk = pk.clone();
        let orig_t0 = u32::from_le_bytes(bad_pk[32..36].try_into().unwrap());
        bad_pk[32..36].copy_from_slice(&(orig_t0 + ml_dsa_q).to_le_bytes());
        assert!(matches!(
            ml_dsa_verify_in_place(level, &bad_pk, b"malleability-test", &sig, &mut scratch),
            Err(CryptoError::VerificationFailed { .. })
        ));
    }
}

#[test]
fn test_ml_kem_encaps_rejects_non_canonical_12bit_ek() {
    let mut scratch = CsScratch::with_capacity(256 * 1024);
    let d = [0x21_u8; 32];
    let z = [0x32_u8; 32];
    let m = [0x43_u8; 32];
    for variant in [
        MlKemVariant::MlKem512,
        MlKemVariant::MlKem768,
        MlKemVariant::MlKem1024,
    ] {
        let sz = variant.sizes();
        let mut ek = vec![0_u8; sz.ek_bytes];
        let mut dk = vec![0_u8; sz.dk_bytes];
        let mut ct = vec![0_u8; sz.ct_bytes];
        let mut ss = [0_u8; 32];
        ml_kem_keygen_derand_in_place(variant, &d, &z, &mut ek, &mut dk, &mut scratch).unwrap();

        // Corrupt low 12-bit coefficient to 3329 (0xD01).
        let mut bad_ek_low = ek.clone();
        bad_ek_low[0] = 0x01;
        bad_ek_low[1] = (bad_ek_low[1] & 0xF0) | 0x0D;
        assert!(matches!(
            ml_kem_encaps_derand_in_place(variant, &bad_ek_low, &m, &mut ct, &mut ss, &mut scratch),
            Err(CryptoError::InvalidParameter { .. })
        ));

        // Corrupt high 12-bit coefficient in the last 3-byte group to 4095 (0xFFF).
        let mut bad_ek_high = ek.clone();
        let last_poly_byte = 384 * sz.k;
        bad_ek_high[last_poly_byte - 2] |= 0xF0;
        bad_ek_high[last_poly_byte - 1] = 0xFF;
        assert!(matches!(
            ml_kem_encaps_derand_in_place(
                variant,
                &bad_ek_high,
                &m,
                &mut ct,
                &mut ss,
                &mut scratch
            ),
            Err(CryptoError::InvalidParameter { .. })
        ));
    }
}

#[test]
fn test_tate_pairing_bilinearity_with_extension_point() {
    let curve = BilinearPairingCurve::new(59, 5).unwrap();
    let p = PairingPoint::from_fp(25, 30, 59);
    let q = curve.add(p, p.distortion_map(59));
    assert!(curve.is_on_curve(p));
    assert!(curve.is_on_curve(q));
    match q {
        PairingPoint::Affine { x, .. } => assert_ne!(x.c1, 0, "x_Q must have nonzero c1"),
        PairingPoint::Infinity => panic!("Q must be affine"),
    }

    let e_pq = tate_pairing(&curve, p, q).unwrap();
    let e_p_phip = tate_pairing_with_distortion(&curve, p, p).unwrap();
    assert_ne!(e_pq, Fp2Element::one());
    assert_eq!(e_pq, e_p_phip);
    assert_eq!(e_pq.pow_u128(5, 59), Fp2Element::one());

    for (a, b) in [(2_u64, 3_u64), (3, 4), (2, 2), (4, 3)] {
        let pa = curve.scalar_mul(p, a);
        let qb = curve.scalar_mul(q, b);
        let lhs = tate_pairing(&curve, pa, qb).unwrap();
        let rhs = e_pq.pow_u128(u128::from(a * b), 59);
        assert_eq!(lhs, rhs, "bilinearity failed for a={a}, b={b}");
    }
}

#[test]
fn test_fp2_mul_and_inv_large_prime_no_overflow() {
    // Prime p > 2^63.5 with p == 3 (mod 4).
    let p: u64 = 0xFFFF_FFFF_FFFF_FF43;
    let a = Fp2Element {
        c0: p - 1,
        c1: p - 2,
    };
    let b = Fp2Element {
        c0: p - 3,
        c1: p - 4,
    };
    // (-1 - 2i)(-3 - 4i) = (3 - 8) + (4 + 6)i = -5 + 10i (mod p).
    let prod = a.mul(b, p);
    assert_eq!(prod, Fp2Element { c0: p - 5, c1: 10 });

    let a_inv = a.inv(p).expect("nonzero Fp2 element must be invertible");
    assert_eq!(a.mul(a_inv, p), Fp2Element::one());
    assert_eq!(a_inv.mul(a, p), Fp2Element::one());
}
