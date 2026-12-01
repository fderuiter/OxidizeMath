// [cite:pure_coding]
//! Unit tests for prime/extension finite fields, polynomials, Hamming [7,4,3]_2, Golay [23,12,7]_2, and RS [15,11,5]_16.

use crate::{
    CodingError, CyclicCode, F2, F3, F5, F7, FiniteField, Gf4, Gf8, Gf16, Gf256Prim, GfExtElem,
    GfExtField, Golay23Code, Hamming74Code, LinearCode, Rs1511Gf16, hamming_distance,
    hamming_weight, poly_add, poly_div_rem, poly_eval, poly_formal_deriv, poly_gcd, poly_mul,
    poly_sub, rs_decode_in_place, rs_encode_systematic,
};
use verified_engine::engine::VerifiedEngine;

#[test]
fn prime_and_extension_fields_satisfy_inverses_and_irreducibility() {
    for a in 1..7u32 {
        let x = F7::try_new(a).unwrap();
        let inv = x.gf_inv().unwrap();
        assert_eq!(x * inv, F7::ONE);
    }
    assert_eq!(F7::ZERO.gf_inv(), Err(CodingError::DivisionByZero));

    let f9 = GfExtField::<3, 2>::new([F3::new(1), F3::new(0)]).unwrap();
    let elem = GfExtElem {
        coeffs: [F3::new(2), F3::new(1)],
    };
    let inv = f9.inv(elem).unwrap();
    assert_eq!(f9.mul(elem, inv).unwrap(), GfExtElem::one());
    assert!(GfExtField::<3, 2>::new([F3::new(2), F3::new(0)]).is_err());

    for bits in 1..16u16 {
        let a = Gf16::new(bits);
        assert_eq!(a * a.gf_inv().unwrap(), Gf16::ONE);
    }
    for bits in 1..256u16 {
        let a = Gf256Prim::new(bits);
        assert_eq!(a * a.gf_inv().unwrap(), Gf256Prim::ONE);
    }
}

#[test]
fn polynomial_division_and_gcd_over_finite_fields() {
    let a = [F7::new(6), F7::new(5), F7::new(1)];
    let b = [F7::new(4), F7::new(4), F7::new(1)];
    let mut prod = [F7::ZERO; 6];
    let mut q = [F7::ZERO; 6];
    let mut r = [F7::ZERO; 6];
    let plen = poly_mul(&a, &b, &mut prod).unwrap();
    let (qlen, rlen) = poly_div_rem(&prod[..plen], &a, &mut q, &mut r).unwrap();
    assert_eq!((qlen, rlen), (3, 0));
    assert_eq!(&q[..3], &b);
    assert_eq!(poly_eval(&prod[..plen], F7::new(5)), F7::ZERO);

    let mut gcd = [F7::ZERO; 6];
    let glen = poly_gcd::<F7, 8>(&a, &b, &mut gcd).unwrap();
    assert_eq!(&gcd[..glen], &[F7::new(2), F7::new(1)]);
}

#[test]
fn hamming_7_4_3_encodes_and_corrects_all_single_bit_errors() {
    let code = Hamming74Code::as_linear_code().unwrap();
    let mut min_wt = usize::MAX;
    for m_mask in 0..16u8 {
        let msg = [
            m_mask & 1,
            (m_mask >> 1) & 1,
            (m_mask >> 2) & 1,
            (m_mask >> 3) & 1,
        ];
        let cw = Hamming74Code::encode_bits(msg).unwrap();
        if m_mask != 0 {
            let f2_cw = cw.map(|b| F2::new(u32::from(b)));
            min_wt = min_wt.min(hamming_weight(&f2_cw));
        }
        assert_eq!(Hamming74Code::decode_bits(cw).unwrap(), (msg, 0));
        for flip in 0..7 {
            let mut noisy = cw;
            noisy[flip] ^= 1;
            assert_eq!(Hamming74Code::decode_bits(noisy).unwrap(), (msg, 1));
        }
    }
    assert_eq!(min_wt, 3);
    assert_eq!(code.params(), (7, 4, 3));

    let p = [F3::new(1), F3::new(1), F3::new(1), F3::new(2)];
    let mut g_buf = [F3::ZERO; 8];
    let mut h_buf = [F3::ZERO; 8];
    let ternary_hamming =
        LinearCode::from_systematic_parity(4, 2, 3, &p, &mut g_buf, &mut h_buf).unwrap();
    let mut cw3 = [F3::ZERO; 4];
    ternary_hamming
        .encode(&[F3::new(2), F3::new(1)], &mut cw3)
        .unwrap();
    assert_eq!(hamming_weight(&cw3), 3);
    let mut noisy3 = cw3;
    noisy3[2] = noisy3[2] + F3::new(2);
    let mut corr3 = [F3::ZERO; 4];
    let mut syn3 = [F3::ZERO; 2];
    assert_eq!(
        crate::solve_syndrome_decode(&ternary_hamming, &noisy3, &mut corr3, &mut syn3).unwrap(),
        1
    );
    assert_eq!(corr3, cw3);
}

#[test]
fn golay_23_12_7_and_cyclic_code_correct_up_to_three_errors() {
    let gen_poly = [F2::ONE, F2::ONE, F2::ZERO, F2::ONE];
    let cyc = CyclicCode::<F2, 7>::new(&gen_poly).unwrap();
    let mut c7 = [F2::ZERO; 7];
    let mut syn7 = [F2::ZERO; 3];
    cyc.encode(&[F2::ONE, F2::ZERO, F2::ONE, F2::ONE], &mut c7)
        .unwrap();
    assert_eq!(cyc.syndrome(&c7, &mut syn7).unwrap(), 0);

    let mut min_golay_wt = 23u32;
    for m in 1..128u16 {
        let cw = Golay23Code::encode_u32(m).unwrap();
        min_golay_wt = min_golay_wt.min(cw.count_ones());
    }
    assert!(min_golay_wt >= 7);

    let msg = 0b1011_0100_1101u16;
    let cw = Golay23Code::encode_u32(msg).unwrap();
    assert_eq!(Golay23Code::decode_u32(cw).unwrap(), (msg, 0));
    assert_eq!(Golay23Code::decode_u32(cw ^ (1 << 17)).unwrap(), (msg, 1));
    assert_eq!(
        Golay23Code::decode_u32(cw ^ (1 << 2) ^ (1 << 19)).unwrap(),
        (msg, 2)
    );
    for (a, b, c) in [(0, 7, 22), (3, 11, 15), (5, 12, 20)] {
        let corrupted = cw ^ (1 << a) ^ (1 << b) ^ (1 << c);
        assert_eq!(Golay23Code::decode_u32(corrupted).unwrap(), (msg, 3));
    }
}

#[test]
fn reed_solomon_15_11_5_gf16_and_gf7_correct_burst_and_random_errors() {
    let rs = Rs1511Gf16::new();
    let msg = [
        Gf16::new(1),
        Gf16::new(4),
        Gf16::new(9),
        Gf16::new(2),
        Gf16::new(15),
        Gf16::new(7),
        Gf16::new(0),
        Gf16::new(11),
        Gf16::new(3),
        Gf16::new(12),
        Gf16::new(6),
    ];
    let cw = rs.encode(&msg).unwrap();
    assert_eq!(rs.decode(&cw).unwrap(), (msg, 0));

    for i in 0..15 {
        let mut one_err = cw;
        one_err[i] = one_err[i] + Gf16::new(((i % 14) + 1) as u16);
        assert_eq!(rs.decode(&one_err).unwrap(), (msg, 1));
    }
    for (i, j) in [(0, 14), (2, 9), (4, 5), (7, 13)] {
        let mut two_err = cw;
        two_err[i] = two_err[i] + Gf16::new(13);
        two_err[j] = two_err[j] + Gf16::new(6);
        assert_eq!(rs.decode(&two_err).unwrap(), (msg, 2));
    }
    let mut three_err = cw;
    three_err[0] = three_err[0] + Gf16::new(8);
    three_err[1] = three_err[1] + Gf16::new(6);
    three_err[2] = three_err[2] + Gf16::new(1);
    assert!(matches!(
        rs.decode(&three_err),
        Err(CodingError::UncorrectableErrors { .. })
    ));

    let alpha7 = F7::new(3);
    let msg7 = [F7::new(2), F7::new(5)];
    let mut cw7 = [F7::ZERO; 6];
    rs_encode_systematic::<F7, 6, 4>(alpha7, &msg7, &mut cw7).unwrap();
    let clean7 = cw7;
    cw7[1] = cw7[1] + F7::new(4);
    cw7[4] = cw7[4] + F7::new(6);
    assert_eq!(rs_decode_in_place::<F7, 6, 4>(alpha7, &mut cw7).unwrap(), 2);
    assert_eq!(cw7, clean7);
}

#[test]
fn verified_zero_alloc_coding_invariants_and_field_identities() {
    let rs = Rs1511Gf16::new();
    let msg = [Gf16::new(7); 11];
    let ((h_dec, g_dec, rs_dec, dist), _) = VerifiedEngine::run_verified(|| {
        let mut h_cw = Hamming74Code::encode_bits([1, 1, 0, 1]).unwrap();
        h_cw[3] ^= 1;
        let h_out = Hamming74Code::decode_bits(h_cw).unwrap();
        let g_cw = Golay23Code::encode_u32(0x5A3).unwrap();
        let g_out = Golay23Code::decode_u32(g_cw ^ (1 << 0) ^ (1 << 8) ^ (1 << 22)).unwrap();
        let mut r_cw = rs.encode(&msg).unwrap();
        let orig = r_cw;
        r_cw[2] = r_cw[2] + Gf16::new(9);
        r_cw[14] = r_cw[14] + Gf16::new(4);
        let d = hamming_distance(&orig, &r_cw).unwrap();
        let r_out = rs.decode(&r_cw).unwrap();
        (h_out, g_out, r_out, d)
    });
    assert_eq!(h_dec, ([1, 1, 0, 1], 1));
    assert_eq!(g_dec, (0x5A3, 3));
    assert_eq!(rs_dec, (msg, 2));
    assert_eq!(dist, 2);

    let mut sum = [F5::ZERO; 4];
    let mut diff = [F5::ZERO; 4];
    let mut deriv = [F5::ZERO; 4];
    let p = [F5::new(2), F5::new(3), F5::new(4)];
    let q = [F5::new(3), F5::new(2), F5::new(1)];
    assert_eq!(poly_add(&p, &q, &mut sum).unwrap(), 0);
    assert_eq!(poly_sub(&p, &p, &mut diff).unwrap(), 0);
    assert_eq!(poly_formal_deriv(&p, &mut deriv).unwrap(), 2);
    assert_eq!(&deriv[..2], &[F5::new(3), F5::new(3)]);
    assert_eq!(Gf4::new(2) * Gf4::new(3), Gf4::ONE);
    assert_eq!(Gf8::new(3) * Gf8::new(3).gf_inv().unwrap(), Gf8::ONE);
    assert_eq!(Hamming74Code::syndrome_bits([0; 7]).unwrap(), [0, 0, 0]);
}
