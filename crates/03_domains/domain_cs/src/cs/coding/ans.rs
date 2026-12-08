// [cite:cs]
//! Duda (arXiv:1311.2540) `rANS` and `tANS` Asymmetric Numeral Systems entropy codecs.
//!
//! All encoding and decoding hot loops operate over caller-supplied buffers and `CsScratch`
//! with zero dynamic heap allocations.

use crate::cs::CsScratch;
use crate::error::CodingError;

/// Lower renormalization threshold for 32-bit byte-renormalized `rANS` ($L = 2^{23}$).
const RANS_L: u32 = 1 << 23;

/// Metadata produced by [`rans_encode_in_place`] required for exact decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansEncodedMeta {
    /// Final 32-bit `rANS` coder state after encoding all symbols.
    pub final_state: u32,
    /// Number of renormalization bytes written to `out_bytes[..bytes_written]`.
    pub bytes_written: usize,
    /// Number of symbols encoded.
    pub symbol_count: usize,
}

/// Metadata produced by [`tans_encode_in_place`] required for exact decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TansEncodedMeta {
    /// Final `tANS` state in `[table_size, 2 * table_size)`.
    pub final_state: u32,
    /// Total number of renormalization bits written to `out_bits`.
    pub bits_written: usize,
    /// Number of symbols encoded.
    pub symbol_count: usize,
}

#[verified_engine::verified]
fn validate_ans_freqs(freqs: &[u16], scale_bits: u32) -> Result<u32, CodingError> {
    if freqs.is_empty() || freqs.len() > 256 || !(2..=12).contains(&scale_bits) {
        return Err(CodingError::InvalidParameter {
            name: "scale_bits",
            reason: "ANS requires 1..=256 symbols and scale_bits in 2..=12",
        });
    }
    let expected_sum = 1_u32 << scale_bits;
    let sum: u32 = freqs.iter().map(|&f| u32::from(f)).sum();
    if sum != expected_sum {
        return Err(CodingError::InvalidParameter {
            name: "freqs",
            reason: "symbol frequencies must sum to 2^scale_bits",
        });
    }
    assert!(sum == expected_sum, "frequency sum equals M = 2^scale_bits");
    Ok(expected_sum)
}

/// Encodes `symbols` using Duda's byte-renormalized `rANS` into `out_bytes` with zero heap allocations.
///
/// Symbols are encoded in reverse order so [`rans_decode_in_place`] recovers them in forward order.
///
/// # Errors
/// Returns [`CodingError`] if frequency parameters are invalid or `out_bytes` is too small.
#[verified_engine::verified]
pub fn rans_encode_in_place(
    symbols: &[u8],
    freqs: &[u16],
    scale_bits: u32,
    out_bytes: &mut [u8],
) -> Result<RansEncodedMeta, CodingError> {
    let m = validate_ans_freqs(freqs, scale_bits)?;
    let mut cum = [0_u32; 257];
    for (i, &f) in freqs.iter().enumerate() {
        cum[i + 1] = cum[i] + u32::from(f);
    }
    let mut state = RANS_L;
    let mut written = 0_usize;
    let mut idx = symbols.len();
    while idx > 0 {
        idx -= 1;
        let sym = usize::from(symbols[idx]);
        if sym >= freqs.len() || freqs[sym] == 0 {
            return Err(CodingError::InvalidParameter {
                name: "symbols",
                reason: "symbol has zero frequency or is out of alphabet",
            });
        }
        let f = u32::from(freqs[sym]);
        let start = cum[sym];
        let x_max = ((RANS_L >> scale_bits) << 8) * f;
        while state >= x_max {
            if written >= out_bytes.len() {
                return Err(CodingError::InvalidLength {
                    expected: written + 1,
                    actual: out_bytes.len(),
                });
            }
            out_bytes[written] = (state & 0xFF) as u8;
            written += 1;
            state >>= 8;
        }
        state = ((state / f) << scale_bits) + (state % f) + start;
    }
    assert!(cum[freqs.len()] == m, "cumulative table sum == M");
    assert!(state >= RANS_L, "rANS state remains normalized");
    Ok(RansEncodedMeta {
        final_state: state,
        bytes_written: written,
        symbol_count: symbols.len(),
    })
}

/// Decodes a `rANS` bitstream produced by [`rans_encode_in_place`] into `out_symbols` inside [`CsScratch`].
///
/// # Errors
/// Returns [`CodingError`] on invalid parameters, truncated bitstream, or length mismatch.
#[verified_engine::verified]
pub fn rans_decode_in_place(
    encoded: &[u8],
    meta: RansEncodedMeta,
    freqs: &[u16],
    scale_bits: u32,
    out_symbols: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CodingError> {
    let m = validate_ans_freqs(freqs, scale_bits)? as usize;
    if out_symbols.len() != meta.symbol_count || meta.bytes_written > encoded.len() {
        return Err(CodingError::InvalidLength {
            expected: meta.symbol_count,
            actual: out_symbols.len(),
        });
    }
    let mut cur = scratch.cursor();
    let slot_to_sym = cur.alloc_slice::<u8>(m)?;
    let mut cum = [0_u32; 257];
    for (sym, &f) in freqs.iter().enumerate() {
        let start = cum[sym] as usize;
        let count = usize::from(f);
        for s in 0..count {
            slot_to_sym[start + s] = sym as u8;
        }
        cum[sym + 1] = cum[sym] + u32::from(f);
    }

    let mask = (m as u32) - 1;
    let mut state = meta.final_state;
    let mut pos = meta.bytes_written;
    for out in out_symbols.iter_mut() {
        let slot = state & mask;
        let sym = usize::from(slot_to_sym[slot as usize]);
        *out = sym as u8;
        let f = u32::from(freqs[sym]);
        state = f * (state >> scale_bits) + slot - cum[sym];
        while state < RANS_L && pos > 0 {
            pos -= 1;
            state = (state << 8) | u32::from(encoded[pos]);
        }
    }
    assert!(
        pos == 0,
        "rANS decoder must consume all renormalization bytes"
    );
    assert!(state == RANS_L, "rANS final state must return to RANS_L");
    Ok(())
}

/// Builds the Duda `tANS` state-to-symbol spread table and cumulative state offsets in arena memory.
#[verified_engine::verified]
fn build_tans_spread(freqs: &[u16], table_size: usize, sym_table: &mut [u8]) {
    assert!(
        sym_table.len() == table_size && table_size.is_power_of_two(),
        "table size"
    );
    let step = (table_size >> 1) + (table_size >> 3) + 3;
    let mask = table_size - 1;
    let mut pos = 0_usize;
    for (sym, &f) in freqs.iter().enumerate() {
        for _ in 0..usize::from(f) {
            sym_table[pos] = sym as u8;
            pos = (pos + step) & mask;
        }
    }
    assert!(step & 1 == 1, "odd step guarantees full table permutation");
}

/// Encodes `symbols` using Duda's `tANS` finite-state entropy coder into `out_bits` inside [`CsScratch`].
///
/// # Errors
/// Returns [`CodingError`] if frequency parameters are invalid or `out_bits` capacity is exceeded.
#[verified_engine::verified]
pub fn tans_encode_in_place(
    symbols: &[u8],
    freqs: &[u16],
    table_log: u32,
    out_bits: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<TansEncodedMeta, CodingError> {
    let table_size = validate_ans_freqs(freqs, table_log)? as usize;
    let mut cur = scratch.cursor();
    let sym_table = cur.alloc_slice::<u8>(table_size)?;
    let enc_table = cur.alloc_slice::<u32>(table_size)?;
    build_tans_spread(freqs, table_size, sym_table);

    let mut sym_start = [0_usize; 256];
    let mut next_occ = [0_usize; 256];
    let mut offset = 0_usize;
    for (sym, &f) in freqs.iter().enumerate() {
        sym_start[sym] = offset;
        offset += usize::from(f);
    }
    for (x, &sym_u8) in sym_table.iter().enumerate() {
        let sym = usize::from(sym_u8);
        let idx = sym_start[sym] + next_occ[sym];
        enc_table[idx] = (table_size + x) as u32;
        next_occ[sym] += 1;
    }

    out_bits.fill(0);
    let mut bit_pos = 0_usize;
    let mut state = table_size as u32;
    let mut idx = symbols.len();
    while idx > 0 {
        idx -= 1;
        let sym = usize::from(symbols[idx]);
        if sym >= freqs.len() || freqs[sym] == 0 {
            return Err(CodingError::InvalidParameter {
                name: "symbols",
                reason: "symbol has zero frequency or is out of alphabet",
            });
        }
        let f = u32::from(freqs[sym]);
        let max_state = 2 * f;
        while state >= max_state {
            if bit_pos / 8 >= out_bits.len() {
                return Err(CodingError::InvalidLength {
                    expected: bit_pos / 8 + 1,
                    actual: out_bits.len(),
                });
            }
            out_bits[bit_pos / 8] |= ((state & 1) as u8) << (bit_pos % 8);
            bit_pos += 1;
            state >>= 1;
        }
        let occ = (state - f) as usize;
        state = enc_table[sym_start[sym] + occ];
    }
    assert!(
        state >= table_size as u32 && state < (2 * table_size) as u32,
        "valid tANS state"
    );
    Ok(TansEncodedMeta {
        final_state: state,
        bits_written: bit_pos,
        symbol_count: symbols.len(),
    })
}

/// Decodes a `tANS` bitstream produced by [`tans_encode_in_place`] into `out_symbols` inside [`CsScratch`].
///
/// # Errors
/// Returns [`CodingError`] on invalid parameters or mismatched lengths.
#[verified_engine::verified]
pub fn tans_decode_in_place(
    encoded_bits: &[u8],
    meta: TansEncodedMeta,
    freqs: &[u16],
    table_log: u32,
    out_symbols: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CodingError> {
    let table_size = validate_ans_freqs(freqs, table_log)? as usize;
    if out_symbols.len() != meta.symbol_count || meta.bits_written.div_ceil(8) > encoded_bits.len()
    {
        return Err(CodingError::InvalidLength {
            expected: meta.symbol_count,
            actual: out_symbols.len(),
        });
    }
    let mut cur = scratch.cursor();
    let sym_table = cur.alloc_slice::<u8>(table_size)?;
    let dec_next = cur.alloc_slice::<u32>(table_size)?;
    let dec_nbits = cur.alloc_slice::<u8>(table_size)?;
    build_tans_spread(freqs, table_size, sym_table);

    let mut occ = [0_u32; 256];
    for (x, &sym_u8) in sym_table.iter().enumerate() {
        let sym = usize::from(sym_u8);
        let mut next = u32::from(freqs[sym]) + occ[sym];
        occ[sym] += 1;
        let mut nb = 0_u8;
        while next < table_size as u32 {
            next <<= 1;
            nb += 1;
        }
        dec_next[x] = next;
        dec_nbits[x] = nb;
    }

    let mut state = meta.final_state;
    let mut bit_pos = meta.bits_written;
    for slot in out_symbols.iter_mut() {
        let x = (state as usize) - table_size;
        *slot = sym_table[x];
        let nb = usize::from(dec_nbits[x]);
        let mut bits_val = 0_u32;
        for _ in 0..nb {
            bit_pos -= 1;
            let bit = u32::from((encoded_bits[bit_pos / 8] >> (bit_pos % 8)) & 1);
            bits_val = (bits_val << 1) | bit;
        }
        state = dec_next[x] + bits_val;
    }
    assert!(bit_pos == 0, "tANS decoder consumed all bits");
    assert!(state == table_size as u32, "tANS returned to initial state");
    Ok(())
}
