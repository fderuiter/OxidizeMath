//! Deterministic round-trip tests for CRC-32, Hamming SECDED, Reed-Solomon, LDPC, Polar, rANS, and tANS.

use domain_cs::cs::CsScratch;
use domain_cs::cs::coding::{
    crc32_ieee, crc32_verify, hamming_secded_decode, hamming_secded_decode_slice_in_place,
    hamming_secded_encode, hamming_secded_encode_slice_in_place, ldpc_decode_min_sum_in_place,
    ldpc_syndrome_weight, polar_decode_sc_in_place, polar_encode_in_place, rans_decode_in_place,
    rans_encode_in_place, reed_solomon_decode_in_place, reed_solomon_encode_in_place,
    tans_decode_in_place, tans_encode_in_place,
};

#[test]
fn test_crc32_and_hamming_secded() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert!(crc32_verify(b"123456789", 0xCBF4_3926));
    assert!(!crc32_verify(b"123456780", 0xCBF4_3926));

    // Every 4-bit nibble survives every single-bit flip, and rejects double-bit flips.
    for nibble in 0_u8..16 {
        let cw = hamming_secded_encode(nibble).unwrap();
        assert_eq!(hamming_secded_decode(cw).unwrap().data, nibble);
        for bit in 0_u8..8 {
            let dec = hamming_secded_decode(cw ^ (1 << bit)).unwrap();
            assert_eq!(dec.data, nibble);
            assert_eq!(dec.corrected_bit, Some(bit));
        }
        assert!(hamming_secded_decode(cw ^ 0b0000_0011).is_err());
    }

    let msg = b"UART";
    let mut enc = [0_u8; 8];
    let mut dec = [0_u8; 4];
    hamming_secded_encode_slice_in_place(msg, &mut enc).unwrap();
    enc[0] ^= 1 << 5;
    enc[7] ^= 1 << 0;
    let fixed = hamming_secded_decode_slice_in_place(&enc, &mut dec).unwrap();
    assert_eq!(fixed, 2);
    assert_eq!(&dec, msg);
}

#[test]
fn test_reed_solomon_bounded_error_recovery() {
    let mut scratch = CsScratch::with_capacity(64 * 1024);
    let payload = b"OxidizeMath-RS-GF256!";
    let nsym = 6; // corrects up to 3 symbol errors
    let mut cw = vec![0_u8; payload.len() + nsym];
    reed_solomon_encode_in_place(payload, nsym, &mut cw, &mut scratch).unwrap();

    // Corrupt 3 symbols across data and parity.
    cw[0] ^= 0x7F;
    cw[10] ^= 0xC3;
    cw[payload.len() + 2] ^= 0x19;
    let rep = reed_solomon_decode_in_place(&mut cw, nsym, &mut scratch).unwrap();
    assert_eq!(rep.errors_corrected, 3);
    assert!(!rep.syndrome_zero_initially);
    assert_eq!(&cw[..payload.len()], payload);

    // 4 symbol errors exceed t = 3 and must be rejected.
    cw[0] ^= 1;
    cw[1] ^= 2;
    cw[2] ^= 3;
    cw[3] ^= 4;
    assert!(reed_solomon_decode_in_place(&mut cw, nsym, &mut scratch).is_err());
}

#[test]
fn test_ldpc_and_polar_channel_recovery() {
    let mut scratch = CsScratch::with_capacity(64 * 1024);
    // Hamming(7,4) represented as a sparse LDPC parity-check matrix H (3 checks x 7 bits).
    let row_ptr = [0_usize, 4, 8, 12];
    let col_idx = [0, 2, 4, 6, 1, 2, 5, 6, 3, 4, 5, 6];
    let valid_cw = [0_u8; 7];
    assert_eq!(
        ldpc_syndrome_weight(&valid_cw, 3, &row_ptr, &col_idx).unwrap(),
        0
    );

    // Inject a single soft bit error at index 6.
    let llrs = [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, -1.0];
    let mut decoded = [0_u8; 7];
    let rep =
        ldpc_decode_min_sum_in_place(&llrs, 3, &row_ptr, &col_idx, 20, &mut decoded, &mut scratch)
            .unwrap();
    assert!(rep.converged);
    assert_eq!(decoded, valid_cw);

    // Polar(16, 8) encode + soft-noise SC decode.
    let frozen = [1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    let info = [1_u8, 0, 1, 1, 0, 1, 0, 1];
    let mut p_cw = [0_u8; 16];
    polar_encode_in_place(&info, &frozen, &mut p_cw).unwrap();
    let mut p_llrs = [0.0_f64; 16];
    for i in 0..16 {
        p_llrs[i] = if p_cw[i] == 0 { 6.0 } else { -6.0 };
    }
    p_llrs[2] *= -0.2; // mild soft flip on one channel bit
    let mut p_out = [0_u8; 8];
    polar_decode_sc_in_place(&p_llrs, &frozen, &mut p_out, &mut scratch).unwrap();
    assert_eq!(p_out, info);
}

#[test]
fn test_duda_rans_and_tans_exact_roundtrip() {
    let mut scratch = CsScratch::with_capacity(64 * 1024);
    let freqs = [32_u16, 16, 8, 4, 4]; // sums to 64 = 2^6
    let input = [
        0_u8, 0, 1, 0, 2, 0, 3, 4, 0, 1, 1, 0, 0, 2, 0, 4, 3, 1, 0, 0,
    ];

    let mut rans_buf = [0_u8; 128];
    let rmeta = rans_encode_in_place(&input, &freqs, 6, &mut rans_buf).unwrap();
    let mut rans_dec = [0_u8; 20];
    rans_decode_in_place(&rans_buf, rmeta, &freqs, 6, &mut rans_dec, &mut scratch).unwrap();
    assert_eq!(rans_dec, input);

    let mut tans_buf = [0_u8; 128];
    let tmeta = tans_encode_in_place(&input, &freqs, 6, &mut tans_buf, &mut scratch).unwrap();
    let mut tans_dec = [0_u8; 20];
    tans_decode_in_place(&tans_buf, tmeta, &freqs, 6, &mut tans_dec, &mut scratch).unwrap();
    assert_eq!(tans_dec, input);
}
