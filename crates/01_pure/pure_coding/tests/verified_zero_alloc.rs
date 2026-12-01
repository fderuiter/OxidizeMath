//! Zero-allocation steady-state verification tests for `pure_coding`.
// [cite:pure_coding]

use pure_coding::{Gf16, Golay23Code, Hamming74Code, Rs1511Gf16};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn verified_zero_alloc_hamming_golay_and_reed_solomon() {
    let rs = Rs1511Gf16::new();
    let rs_msg = [Gf16::new(5); 11];

    let ((h_out, g_out, rs_out), _) = VerifiedEngine::run_verified(|| {
        let mut h_cw = Hamming74Code::encode_bits([1, 1, 0, 1]).unwrap();
        h_cw[4] ^= 1;
        let h_dec = Hamming74Code::decode_bits(h_cw).unwrap();

        let g_cw = Golay23Code::encode_u32(0x7C9).unwrap();
        let g_dec = Golay23Code::decode_u32(g_cw ^ (1 << 1) ^ (1 << 9) ^ (1 << 21)).unwrap();

        let mut r_cw = rs.encode(&rs_msg).unwrap();
        r_cw[0] = r_cw[0] + Gf16::new(7);
        r_cw[12] = r_cw[12] + Gf16::new(14);
        let r_dec = rs.decode(&r_cw).unwrap();

        (h_dec, g_dec, r_dec)
    });

    assert_eq!(h_out, ([1, 1, 0, 1], 1));
    assert_eq!(g_out, (0x7C9, 3));
    assert_eq!(rs_out, (rs_msg, 2));
}
