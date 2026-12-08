// [cite:cs]
//! Channel error-correction and entropy codecs (`CRC-32`, Hamming `SECDED`, `GF(2^8)` Reed-Solomon, `LDPC`, Polar, `rANS`, `tANS`).

/// Duda (arXiv:1311.2540) `rANS` and `tANS` asymmetric numeral systems entropy codecs.
pub mod ans;
/// IEEE 802.3 `CRC-32` and extended Hamming `SECDED` single-error-correcting double-error-detecting codes.
pub mod crc_hamming;
/// Binary `LDPC` min-sum belief propagation and Arıkan `Polar` successive-cancellation codecs.
pub mod ldpc_polar;
/// Systematic `GF(2^8)` Reed-Solomon encoder and Berlekamp-Massey/Chien/Forney decoder.
pub mod reed_solomon;

pub use ans::{
    RansEncodedMeta, TansEncodedMeta, rans_decode_in_place, rans_encode_in_place,
    tans_decode_in_place, tans_encode_in_place,
};
pub use crc_hamming::{
    SecdedDecoded, crc32_ieee, crc32_verify, hamming_secded_decode,
    hamming_secded_decode_slice_in_place, hamming_secded_encode,
    hamming_secded_encode_slice_in_place,
};
pub use ldpc_polar::{
    LdpcDecodeReport, ldpc_decode_min_sum_in_place, ldpc_syndrome_weight, polar_decode_sc_in_place,
    polar_encode_in_place,
};
pub use reed_solomon::{
    RsDecodeReport, gf256_inv, gf256_mul, reed_solomon_decode_in_place,
    reed_solomon_encode_in_place,
};
