//! RFC 8032 Section 7.1, FIPS 180-4 SHA-512, small-order torsion rejection, and zeroization tests.

use oxidize_ed25519::{
    SecretBytes, Sha512, decode_hex_fixed, ed25519_public_key, ed25519_sign, ed25519_verify,
    encode_hex_lower_32, encode_hex_lower_64, encode_hex_lower_buf, sha512, sha512_slices,
    zeroize_bytes,
};

fn hex32(bytes: &[u8; 32]) -> String {
    String::from_utf8(encode_hex_lower_32(bytes).to_vec()).unwrap()
}

fn hex64(bytes: &[u8; 64]) -> String {
    String::from_utf8(encode_hex_lower_64(bytes).to_vec()).unwrap()
}

#[test]
fn sha512_matches_nist_fips_180_4_vectors() {
    assert_eq!(
        hex64(&sha512(b"")),
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
    );
    assert_eq!(
        hex64(&sha512_slices(&[b"a", b"bc"])),
        "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
    );
    // Multi-block NIST FIPS 180-4 896-bit vector (112 bytes, forces 2-block padding boundary)
    let long_msg = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    assert_eq!(long_msg.len(), 112);
    assert_eq!(
        hex64(&sha512(long_msg)),
        "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
    );
    // Streaming chunk-by-chunk parity
    let mut streaming = Sha512::new();
    for chunk in long_msg.chunks(7) {
        streaming.update(chunk);
    }
    assert_eq!(streaming.finalize(), sha512(long_msg));
}

#[test]
fn ed25519_matches_rfc8032_section_7_1_vectors() {
    // TEST 1: empty message
    let seed1: [u8; 32] =
        decode_hex_fixed("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
            .unwrap();
    let pk1 = ed25519_public_key(&seed1);
    assert_eq!(
        hex32(&pk1),
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    );
    let sig1 = ed25519_sign(&seed1, b"");
    assert_eq!(
        hex64(&sig1),
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    );
    assert!(ed25519_verify(&pk1, b"", &sig1));
    assert!(!ed25519_verify(&pk1, b"tampered", &sig1));

    // TEST 2: 1-byte message 0x72
    let seed2: [u8; 32] =
        decode_hex_fixed("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
            .unwrap();
    let pk2 = ed25519_public_key(&seed2);
    assert_eq!(
        hex32(&pk2),
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
    );
    let sig2 = ed25519_sign(&seed2, &[0x72]);
    assert_eq!(
        hex64(&sig2),
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
    );
    assert!(ed25519_verify(&pk2, &[0x72], &sig2));

    // TEST 3: 2-byte message 0xaf82
    let seed3: [u8; 32] =
        decode_hex_fixed("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
            .unwrap();
    let pk3 = ed25519_public_key(&seed3);
    assert_eq!(
        hex32(&pk3),
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"
    );
    let sig3 = ed25519_sign(&seed3, &[0xaf, 0x82]);
    assert_eq!(
        hex64(&sig3),
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
    );
    assert!(ed25519_verify(&pk3, &[0xaf, 0x82], &sig3));

    let mut bad_sig = sig3;
    bad_sig[0] ^= 0x01;
    assert!(!ed25519_verify(&pk3, &[0xaf, 0x82], &bad_sig));
}

/// All 8 canonical Ed25519 small-order torsion points (order 1, 2, 4, 8).
const SMALL_ORDER_KEYS_HEX: [&str; 8] = [
    // Order 1 (identity): (0, 1)
    "0100000000000000000000000000000000000000000000000000000000000000",
    // Order 2: (0, -1) = (0, p - 1)
    "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    // Order 4: (+sqrt(-1), 0) and (-sqrt(-1), 0)
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000080",
    // Order 8: all four points of exact order 8
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
];

#[test]
fn ed25519_rejects_all_eight_small_order_torsion_keys() {
    let mut forged_sig = [0u8; 64];
    forged_sig[0] = 1; // R = identity (0, 1), S = 0
    for key_hex in SMALL_ORDER_KEYS_HEX {
        let pk: [u8; 32] = decode_hex_fixed(key_hex).unwrap();
        assert!(
            !ed25519_verify(&pk, b"forged-message", &forged_sig),
            "small-order public key {key_hex} must be rejected"
        );
    }
}

#[test]
fn ed25519_rejects_non_canonical_y_and_s() {
    let seed = [0x42u8; 32];
    let pk = ed25519_public_key(&seed);
    let sig = ed25519_sign(&seed, b"canonical");
    assert!(ed25519_verify(&pk, b"canonical", &sig));

    // Non-canonical y == p (2^255 - 19)
    let mut non_canon_p = [0xffu8; 32];
    non_canon_p[0] = 0xed;
    non_canon_p[31] = 0x7f;
    assert!(!ed25519_verify(&non_canon_p, b"canonical", &sig));

    // Non-canonical S == L
    let mut bad_s_sig = sig;
    let l_bytes: [u8; 32] = [
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde,
        0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x10,
    ];
    bad_s_sig[32..64].copy_from_slice(&l_bytes);
    assert!(!ed25519_verify(&pk, b"canonical", &bad_s_sig));

    // Negative zero (x = 0, sign bit = 1) for y = 1
    let mut neg_zero_pk = [0u8; 32];
    neg_zero_pk[0] = 1;
    neg_zero_pk[31] = 0x80;
    assert!(!ed25519_verify(&neg_zero_pk, b"canonical", &sig));
}

#[test]
fn zeroize_and_hex_helpers_work() {
    let mut buf = [0xAAu8; 32];
    zeroize_bytes(&mut buf);
    assert_eq!(buf, [0u8; 32]);

    let mut guard = SecretBytes::new([0x55u8; 16]);
    assert_eq!(guard.as_bytes(), &[0x55u8; 16]);
    guard.as_bytes_mut()[0] = 0x11;
    assert_eq!(guard.as_bytes()[0], 0x11);
    drop(guard);

    let mut hex_out = [0u8; 8];
    assert_eq!(
        encode_hex_lower_buf(&[0xde, 0xad, 0xbe, 0xef], &mut hex_out),
        Some(8)
    );
    assert_eq!(&hex_out, b"deadbeef");
    assert_eq!(encode_hex_lower_buf(&[0x01, 0x02], &mut [0u8; 3]), None);
    assert_eq!(decode_hex_fixed::<2>("0aFF"), Some([0x0a, 0xff]));
    assert_eq!(decode_hex_fixed::<2>("0aFG"), None);
}
