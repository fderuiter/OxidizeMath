// [cite:cs]
//! Polynomial arithmetic, rejection sampling, and packing helpers for FIPS 204 `ML-DSA`.

use super::keccak::KeccakSponge;
use super::ml_dsa::{ML_DSA_N, ML_DSA_Q};

#[inline]
pub(super) fn add_q(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= ML_DSA_Q { s - ML_DSA_Q } else { s }
}

#[inline]
pub(super) fn sub_q(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + ML_DSA_Q - b }
}

#[inline]
pub(super) fn centered_inf_norm(val: u64) -> i64 {
    let half = ML_DSA_Q / 2;
    if val <= half {
        val as i64
    } else {
        (ML_DSA_Q - val) as i64
    }
}

/// FIPS 204 Algorithm 36 (`Decompose`): splits `r` mod `q` into `(r1, r0)` with `alpha = 2 * gamma2`.
#[verified_engine::verified]
pub(super) fn decompose(r: u64, gamma2: i64) -> (u32, i64) {
    assert!(r < ML_DSA_Q && gamma2 > 0, "valid decompose inputs");
    let alpha = 2 * gamma2;
    let r_plus = r as i64;
    let mut r0 = r_plus % alpha;
    if r0 > gamma2 {
        r0 -= alpha;
    }
    if r_plus - r0 == (ML_DSA_Q as i64) - 1 {
        assert!(r0.abs() <= gamma2, "r0 bounded");
        (0, r0 - 1)
    } else {
        let r1 = ((r_plus - r0) / alpha) as u32;
        assert!(r0.abs() <= gamma2, "r0 bounded");
        (r1, r0)
    }
}

#[verified_engine::verified]
pub(super) fn expand_poly_a(rho: &[u8; 32], row: usize, col: usize, out: &mut [u64]) {
    assert!(out.len() == ML_DSA_N, "A poly length 256");
    let mut sp = KeccakSponge::new_shake128();
    sp.absorb(rho);
    sp.absorb(&[col as u8, row as u8]);
    let mut buf = [0_u8; 3];
    let mut idx = 0_usize;
    let mut steps = 0_usize;
    while idx < ML_DSA_N && steps < 2048 {
        steps += 1;
        sp.squeeze(&mut buf);
        let cand =
            u64::from(buf[0]) | (u64::from(buf[1]) << 8) | ((u64::from(buf[2] & 0x7F)) << 16);
        if cand < ML_DSA_Q {
            out[idx] = cand;
            idx += 1;
        }
    }
    assert!(idx == ML_DSA_N, "filled 256 A coefficients");
}

#[verified_engine::verified]
pub(super) fn sample_bounded_eta(seed: &[u8; 32], nonce: u16, eta: i64, out: &mut [u64]) {
    assert!(out.len() == ML_DSA_N && eta > 0, "valid eta poly");
    let mut sp = KeccakSponge::new_shake256();
    sp.absorb(seed);
    sp.absorb(&nonce.to_le_bytes());
    let mut raw = [0_u8; 256];
    sp.squeeze(&mut raw);
    let span = (2 * eta + 1) as u64;
    for (slot, &b) in out.iter_mut().zip(raw.iter()) {
        let centered = (u64::from(b) % span) as i64 - eta;
        *slot = if centered >= 0 {
            centered as u64
        } else {
            (ML_DSA_Q as i64 + centered) as u64
        };
    }
    assert!(out.iter().all(|&v| v < ML_DSA_Q), "eta poly reduced");
}

#[verified_engine::verified]
pub(super) fn sample_mask_y(seed: &[u8; 32], nonce: u16, gamma1: i64, out: &mut [u64]) {
    assert!(out.len() == ML_DSA_N && gamma1 > 0, "valid mask poly");
    let mut sp = KeccakSponge::new_shake256();
    sp.absorb(seed);
    sp.absorb(&nonce.to_le_bytes());
    let mut buf = [0_u8; 4];
    let span = (2 * gamma1) as u64;
    for slot in out.iter_mut() {
        sp.squeeze(&mut buf);
        let v = u64::from(u32::from_le_bytes(buf)) % span;
        let centered = v as i64 - gamma1 + 1;
        *slot = if centered >= 0 {
            centered as u64
        } else {
            (ML_DSA_Q as i64 + centered) as u64
        };
    }
    assert!(out.iter().all(|&v| v < ML_DSA_Q), "mask poly reduced");
}

#[verified_engine::verified]
pub(super) fn sample_in_ball(c_tilde: &[u8; 32], tau: usize, out: &mut [u64]) {
    assert!(out.len() == ML_DSA_N && tau <= 64, "valid challenge ball");
    out.fill(0);
    let mut sp = KeccakSponge::new_shake256();
    sp.absorb(c_tilde);
    let mut signs_bytes = [0_u8; 8];
    sp.squeeze(&mut signs_bytes);
    let mut signs = u64::from_le_bytes(signs_bytes);
    let mut byte = [0_u8; 1];
    for i in (ML_DSA_N - tau)..ML_DSA_N {
        let mut steps = 0_usize;
        let j = loop {
            steps += 1;
            sp.squeeze(&mut byte);
            if (byte[0] as usize) <= i || steps >= 512 {
                break (byte[0] as usize).min(i);
            }
        };
        out[i] = out[j];
        out[j] = if (signs & 1) == 1 { ML_DSA_Q - 1 } else { 1 };
        signs >>= 1;
    }
    assert!(out.iter().all(|&v| v < ML_DSA_Q), "challenge reduced");
}

#[verified_engine::verified]
pub(super) fn pack_polys(polys: &[u64], out: &mut [u8]) {
    assert!(out.len() == polys.len() * 4, "pack byte length");
    for (i, &coeff) in polys.iter().enumerate() {
        out[4 * i..4 * (i + 1)].copy_from_slice(&(coeff as u32).to_le_bytes());
    }
    assert!(out.len() / 4 == polys.len(), "packed exact coeff count");
}

#[verified_engine::verified]
pub(super) fn unpack_polys(bytes: &[u8], out: &mut [u64]) {
    assert!(bytes.len() == out.len() * 4, "unpack byte length");
    for (i, slot) in out.iter_mut().enumerate() {
        let mut b = [0_u8; 4];
        b.copy_from_slice(&bytes[4 * i..4 * (i + 1)]);
        *slot = u64::from(u32::from_le_bytes(b)) % ML_DSA_Q;
    }
    assert!(out.iter().all(|&v| v < ML_DSA_Q), "unpacked coeffs < q");
}
