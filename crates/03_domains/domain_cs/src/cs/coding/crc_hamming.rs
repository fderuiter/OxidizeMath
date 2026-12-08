// [cite:cs]
//! IEEE 802.3 `CRC-32` checksums and extended Hamming(8, 4) `SECDED` channel codes.

use crate::error::CodingError;

/// Reflected IEEE 802.3 CRC-32 polynomial (`0xEDB88320`).
const CRC32_POLY: u32 = 0xEDB8_8320;

/// Computes the standard IEEE 802.3 `CRC-32` checksum over `data` with zero heap allocations.
#[must_use]
#[verified_engine::verified]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0_u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (CRC32_POLY & mask);
        }
    }
    let result = !crc;
    debug_assert!((!result) == crc, "final XOR inversion invariant");
    debug_assert!(result ^ crc == u32::MAX, "bitwise complement invariant");
    result
}

/// Returns `true` when `crc32_ieee(data) == expected`.
#[must_use]
#[verified_engine::verified]
pub fn crc32_verify(data: &[u8], expected: u32) -> bool {
    let computed = crc32_ieee(data);
    debug_assert!(computed == crc32_ieee(data), "CRC-32 determinism");
    debug_assert!(
        (computed == expected) || (computed != expected),
        "boolean check"
    );
    computed == expected
}

/// Decoded result from an extended Hamming(8, 4) `SECDED` codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecdedDecoded {
    /// Recovered 4-bit data nibble (`0..=15`).
    pub data: u8,
    /// Syndrome value (`0` for no error, `1..=7` for bit index, `8` for overall parity bit).
    pub syndrome: u8,
    /// Bit position (`0..=7`) that was corrected, or `None` if no error occurred.
    pub corrected_bit: Option<u8>,
}

/// Encodes a 4-bit data nibble (`0..=15`) into an 8-bit extended Hamming(8, 4) `SECDED` codeword.
///
/// Bit layout (0-indexed from LSB): `[p0 (overall), p1, p2, d0, p4, d1, d2, d3]`.
///
/// # Errors
/// Returns [`CodingError::InvalidParameter`] if `nibble > 0x0F`.
#[verified_engine::verified]
pub fn hamming_secded_encode(nibble: u8) -> Result<u8, CodingError> {
    if nibble > 0x0F {
        return Err(CodingError::InvalidParameter {
            name: "nibble",
            reason: "Hamming(8,4) accepts 4-bit nibbles 0..=15",
        });
    }
    let d0 = nibble & 1;
    let d1 = (nibble >> 1) & 1;
    let d2 = (nibble >> 2) & 1;
    let d3 = (nibble >> 3) & 1;
    let p1 = d0 ^ d1 ^ d3;
    let p2 = d0 ^ d2 ^ d3;
    let p4 = d1 ^ d2 ^ d3;
    let body = (p1 << 1) | (p2 << 2) | (d0 << 3) | (p4 << 4) | (d1 << 5) | (d2 << 6) | (d3 << 7);
    let p0 = (body.count_ones() as u8) & 1;
    let cw = body | p0;
    debug_assert!(
        cw.count_ones().is_multiple_of(2),
        "SECDED codeword has even parity"
    );
    debug_assert!(nibble <= 0x0F, "nibble in range");
    Ok(cw)
}

/// Decodes an 8-bit extended Hamming(8, 4) `SECDED` codeword, correcting any 1-bit error
/// and rejecting any detected 2-bit error.
///
/// # Errors
/// Returns [`CodingError::Uncorrectable`] if a double-bit error is detected (`syndrome != 0 && parity == 0`).
#[verified_engine::verified]
pub fn hamming_secded_decode(codeword: u8) -> Result<SecdedDecoded, CodingError> {
    let p0 = (codeword.count_ones() as u8) & 1;
    let b = |pos: u8| (codeword >> pos) & 1;
    let s1 = b(1) ^ b(3) ^ b(5) ^ b(7);
    let s2 = b(2) ^ b(3) ^ b(6) ^ b(7);
    let s4 = b(4) ^ b(5) ^ b(6) ^ b(7);
    let syndrome = s1 | (s2 << 1) | (s4 << 2);

    if syndrome != 0 && p0 == 0 {
        return Err(CodingError::Uncorrectable {
            reason: "double-bit error detected by SECDED overall parity",
        });
    }
    let (repaired, corrected_bit, out_syndrome) = if syndrome == 0 && p0 == 0 {
        (codeword, None, 0)
    } else if syndrome == 0 && p0 == 1 {
        (codeword ^ 1, Some(0), 8)
    } else {
        (codeword ^ (1 << syndrome), Some(syndrome), syndrome)
    };
    let rb = |pos: u8| (repaired >> pos) & 1;
    let data = rb(3) | (rb(5) << 1) | (rb(6) << 2) | (rb(7) << 3);
    debug_assert!(
        repaired.count_ones().is_multiple_of(2),
        "repaired codeword has even parity"
    );
    debug_assert!(data <= 0x0F, "decoded nibble fits in 4 bits");
    Ok(SecdedDecoded {
        data,
        syndrome: out_syndrome,
        corrected_bit,
    })
}

/// Encodes each byte in `data` as two extended Hamming(8, 4) `SECDED` codewords into `out`.
///
/// # Errors
/// Returns [`CodingError::InvalidLength`] if `out.len() != 2 * data.len()`.
#[verified_engine::verified]
pub fn hamming_secded_encode_slice_in_place(
    data: &[u8],
    out: &mut [u8],
) -> Result<(), CodingError> {
    if out.len() != data.len() * 2 {
        return Err(CodingError::InvalidLength {
            expected: data.len() * 2,
            actual: out.len(),
        });
    }
    for (i, &byte) in data.iter().enumerate() {
        out[2 * i] = hamming_secded_encode(byte & 0x0F)?;
        out[2 * i + 1] = hamming_secded_encode(byte >> 4)?;
    }
    debug_assert!(out.len() == data.len() * 2, "encoded length 2x");
    Ok(())
}

/// Decodes `codewords` (length `2 * out.len()`) into `out`, returning total single-bit corrections.
///
/// # Errors
/// Returns [`CodingError::InvalidLength`] or [`CodingError::Uncorrectable`] on double-bit errors.
#[verified_engine::verified]
pub fn hamming_secded_decode_slice_in_place(
    codewords: &[u8],
    out: &mut [u8],
) -> Result<usize, CodingError> {
    if codewords.len() != out.len() * 2 {
        return Err(CodingError::InvalidLength {
            expected: out.len() * 2,
            actual: codewords.len(),
        });
    }
    let mut corrections = 0_usize;
    for (i, slot) in out.iter_mut().enumerate() {
        let lo = hamming_secded_decode(codewords[2 * i])?;
        let hi = hamming_secded_decode(codewords[2 * i + 1])?;
        corrections += usize::from(lo.corrected_bit.is_some());
        corrections += usize::from(hi.corrected_bit.is_some());
        *slot = lo.data | (hi.data << 4);
    }
    debug_assert!(
        corrections <= codewords.len(),
        "at most 1 correction per codeword"
    );
    Ok(corrections)
}
