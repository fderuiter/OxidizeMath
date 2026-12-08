// [cite:cs]
//! Binary `LDPC` min-sum belief propagation and Arıkan `Polar` successive-cancellation codecs.

use crate::cs::CsScratch;
use crate::error::CodingError;

/// Diagnostic report returned by [`ldpc_decode_min_sum_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LdpcDecodeReport {
    /// Whether all parity-check equations are satisfied (`syndrome_weight == 0`).
    pub converged: bool,
    /// Number of belief-propagation iterations executed.
    pub iterations: usize,
    /// Number of unsatisfied parity checks at termination.
    pub syndrome_weight: usize,
}

/// Computes the number of unsatisfied parity-check equations for a CSR parity-check matrix $H$.
///
/// # Errors
/// Returns [`CodingError`] if CSR row pointers or column indices are out of bounds.
#[verified_engine::verified]
pub fn ldpc_syndrome_weight(
    bits: &[u8],
    num_checks: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
) -> Result<usize, CodingError> {
    if row_ptr.len() != num_checks + 1 || row_ptr[num_checks] != col_idx.len() {
        return Err(CodingError::InvalidLength {
            expected: num_checks + 1,
            actual: row_ptr.len(),
        });
    }
    let mut unsat = 0_usize;
    for r in 0..num_checks {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        if start > end || end > col_idx.len() {
            return Err(CodingError::InvalidParameter {
                name: "row_ptr",
                reason: "CSR row pointers must be monotonic within col_idx",
            });
        }
        let mut parity = 0_u8;
        for &c in &col_idx[start..end] {
            if c >= bits.len() {
                return Err(CodingError::InvalidParameter {
                    name: "col_idx",
                    reason: "column index exceeds block length",
                });
            }
            parity ^= bits[c] & 1;
        }
        unsat += usize::from(parity != 0);
    }
    assert!(unsat <= num_checks, "syndrome weight bounded by num_checks");
    Ok(unsat)
}

#[verified_engine::verified]
fn ldpc_check_node_step(num_checks: usize, row_ptr: &[usize], v_to_c: &[f64], c_to_v: &mut [f64]) {
    assert!(row_ptr.len() == num_checks + 1, "CSR pointer length");
    let scale = 0.75_f64;
    for r in 0..num_checks {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        let mut sign_prod = 1.0_f64;
        let mut min1 = f64::INFINITY;
        let mut min2 = f64::INFINITY;
        let mut min_idx = start;
        for (e, &msg) in v_to_c.iter().enumerate().take(end).skip(start) {
            if msg < 0.0 {
                sign_prod = -sign_prod;
            }
            let mag = msg.abs();
            if mag < min1 {
                min2 = min1;
                min1 = mag;
                min_idx = e;
            } else if mag < min2 {
                min2 = mag;
            }
        }
        for e in start..end {
            let s = if v_to_c[e] < 0.0 {
                -sign_prod
            } else {
                sign_prod
            };
            let m = if e == min_idx { min2 } else { min1 };
            c_to_v[e] = scale * s * m;
        }
    }
    assert!(c_to_v.len() == v_to_c.len(), "edge message symmetry");
}

/// Decodes channel log-likelihood ratios (`LLR > 0 => bit 0`, `LLR < 0 => bit 1`) using
/// normalized min-sum LDPC belief propagation inside [`CsScratch`] with zero heap allocations.
///
/// # Errors
/// Returns [`CodingError`] on invalid CSR geometry or insufficient scratch space.
#[verified_engine::verified]
pub fn ldpc_decode_min_sum_in_place(
    channel_llrs: &[f64],
    num_checks: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    max_iters: usize,
    decoded_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<LdpcDecodeReport, CodingError> {
    let n = channel_llrs.len();
    if decoded_out.len() != n {
        return Err(CodingError::InvalidLength {
            expected: n,
            actual: decoded_out.len(),
        });
    }
    if n == 0 || max_iters == 0 || row_ptr.len() != num_checks + 1 {
        return Err(CodingError::InvalidParameter {
            name: "ldpc",
            reason: "requires non-empty block, max_iters >= 1, and valid CSR",
        });
    }
    let nnz = col_idx.len();
    let mut cur = scratch.cursor();
    let v_to_c = cur.alloc_slice::<f64>(nnz)?;
    let c_to_v = cur.alloc_slice::<f64>(nnz)?;
    let post = cur.alloc_slice::<f64>(n)?;

    for (i, &llr) in channel_llrs.iter().enumerate() {
        decoded_out[i] = u8::from(llr < 0.0);
    }
    let init_w = ldpc_syndrome_weight(decoded_out, num_checks, row_ptr, col_idx)?;
    if init_w == 0 {
        return Ok(LdpcDecodeReport {
            converged: true,
            iterations: 0,
            syndrome_weight: 0,
        });
    }
    for (e, &col) in col_idx.iter().enumerate() {
        v_to_c[e] = channel_llrs[col];
    }
    let mut last_w = init_w;
    for iter in 1..=max_iters {
        ldpc_check_node_step(num_checks, row_ptr, v_to_c, c_to_v);
        post.copy_from_slice(channel_llrs);
        for (e, &col) in col_idx.iter().enumerate() {
            post[col] += c_to_v[e];
        }
        for i in 0..n {
            decoded_out[i] = u8::from(post[i] < 0.0);
        }
        last_w = ldpc_syndrome_weight(decoded_out, num_checks, row_ptr, col_idx)?;
        if last_w == 0 {
            return Ok(LdpcDecodeReport {
                converged: true,
                iterations: iter,
                syndrome_weight: 0,
            });
        }
        for (e, &col) in col_idx.iter().enumerate() {
            v_to_c[e] = post[col] - c_to_v[e];
        }
    }
    assert!(last_w <= num_checks, "syndrome bounded");
    Ok(LdpcDecodeReport {
        converged: false,
        iterations: max_iters,
        syndrome_weight: last_w,
    })
}

/// Encodes information bits into an Arıkan Polar codeword $x = u \cdot F^{\otimes n}$ in place.
///
/// `frozen_mask[i] != 0` marks frozen bit positions (set to `0`); `info_bits` fills the
/// non-frozen positions in ascending index order.
///
/// # Errors
/// Returns [`CodingError`] if `codeword_out.len()` is not a power of two or `info_bits.len()` mismatches.
#[verified_engine::verified]
pub fn polar_encode_in_place(
    info_bits: &[u8],
    frozen_mask: &[u8],
    codeword_out: &mut [u8],
) -> Result<(), CodingError> {
    let n = codeword_out.len();
    if n == 0 || !n.is_power_of_two() || frozen_mask.len() != n {
        return Err(CodingError::InvalidParameter {
            name: "n",
            reason: "Polar block length must be a power of two matching frozen_mask",
        });
    }
    let info_count = frozen_mask.iter().filter(|&&f| f == 0).count();
    if info_bits.len() != info_count {
        return Err(CodingError::InvalidLength {
            expected: info_count,
            actual: info_bits.len(),
        });
    }
    let mut info_idx = 0_usize;
    for i in 0..n {
        if frozen_mask[i] == 0 {
            codeword_out[i] = info_bits[info_idx] & 1;
            info_idx += 1;
        } else {
            codeword_out[i] = 0;
        }
    }
    let mut step = 1_usize;
    while step < n {
        let mut base = 0_usize;
        while base < n {
            for j in 0..step {
                codeword_out[base + j] ^= codeword_out[base + j + step];
            }
            base += 2 * step;
        }
        step <<= 1;
    }
    assert!(info_idx == info_count, "all info bits placed");
    assert!(step == n, "all polar butterfly stages completed");
    Ok(())
}

#[inline]
fn polar_f_min_sum(a: f64, b: f64) -> f64 {
    let sign = if (a < 0.0) ^ (b < 0.0) { -1.0 } else { 1.0 };
    sign * a.abs().min(b.abs())
}

#[inline]
fn polar_g(a: f64, b: f64, u_hat: u8) -> f64 {
    if (u_hat & 1) == 0 { b + a } else { b - a }
}

/// Decodes channel LLRs (`LLR > 0 => bit 0`, `LLR < 0 => bit 1`) using iterative Arıkan Polar
/// Successive Cancellation (SC) decoding inside [`CsScratch`] with zero heap allocations.
///
/// # Errors
/// Returns [`CodingError`] on invalid block length, mask mismatch, or insufficient scratch space.
#[verified_engine::verified]
pub fn polar_decode_sc_in_place(
    channel_llrs: &[f64],
    frozen_mask: &[u8],
    info_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CodingError> {
    let n = channel_llrs.len();
    if n == 0 || !n.is_power_of_two() || frozen_mask.len() != n {
        return Err(CodingError::InvalidParameter {
            name: "n",
            reason: "Polar SC block length must be a power of two matching frozen_mask",
        });
    }
    let info_count = frozen_mask.iter().filter(|&&f| f == 0).count();
    if info_out.len() != info_count {
        return Err(CodingError::InvalidLength {
            expected: info_count,
            actual: info_out.len(),
        });
    }
    let stages = n.trailing_zeros() as usize;
    let mut cur = scratch.cursor();
    let llrs = cur.alloc_slice::<f64>((stages + 1) * n)?;
    let bits = cur.alloc_slice::<u8>((stages + 1) * n)?;
    llrs[stages * n..(stages + 1) * n].copy_from_slice(channel_llrs);

    let mut info_pos = 0_usize;
    for phi in 0..n {
        let mut s = stages;
        while s > 0 {
            let half = 1_usize << (s - 1);
            let block = (phi >> s) << s;
            let parent_off = s * n + block;
            let child_off = (s - 1) * n + block;
            let right_branch = ((phi >> (s - 1)) & 1) == 1;
            if !right_branch {
                for j in 0..half {
                    llrs[child_off + j] =
                        polar_f_min_sum(llrs[parent_off + j], llrs[parent_off + half + j]);
                }
            } else {
                for j in 0..half {
                    let u_left = bits[child_off + j];
                    llrs[child_off + half + j] =
                        polar_g(llrs[parent_off + j], llrs[parent_off + half + j], u_left);
                }
            }
            s -= 1;
        }
        let decided = if frozen_mask[phi] != 0 {
            0_u8
        } else {
            let b = u8::from(llrs[phi] < 0.0);
            info_out[info_pos] = b;
            info_pos += 1;
            b
        };
        bits[phi] = decided;

        let mut up = 0_usize;
        while up < stages && ((phi >> up) & 1) == 1 {
            let half = 1_usize << up;
            let block = (phi >> (up + 1)) << (up + 1);
            let child_off = up * n + block;
            let parent_off = (up + 1) * n + block;
            for j in 0..half {
                let left = bits[child_off + j];
                let right = bits[child_off + half + j];
                bits[parent_off + j] = left ^ right;
                bits[parent_off + half + j] = right;
            }
            up += 1;
        }
    }
    assert!(info_pos == info_count, "decoded exact number of info bits");
    Ok(())
}
