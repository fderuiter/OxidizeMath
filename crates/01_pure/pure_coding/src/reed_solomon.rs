// [cite:pure_coding]
//! Narrow-sense Reed-Solomon systematic encoding and Berlekamp-Massey + Chien + Forney decoding,
//! including `Rs1511Gf16` ($[15, 11, 5]_{16}$).

use crate::error::{CodingError, CodingResult};
use crate::gf_ext::Gf16;
use crate::gf_poly::{poly_div_rem, poly_eval, poly_formal_deriv, poly_mul};
use crate::gf_prime::FiniteField;

/// Computes the minimal-degree error locator polynomial $\Lambda(x) = 1 + \Lambda_1 x + \dots + \Lambda_L x^L$
/// for a syndrome sequence $S_0, S_1, \dots, S_{2t - 1}$ via the Berlekamp-Massey LFSR synthesis recurrence:
/// $$\Delta_n = S_n + \sum_{i=1}^{L} \Lambda_i S_{n - i}, \qquad \Lambda^{(n+1)}(x) = \Lambda^{(n)}(x) - \frac{\Delta_n}{b} x^m B(x)$$
///
/// Reference: Massey (1969), "Shift-register synthesis and BCH decoding", *IEEE Trans. Inf. Theory* 15(1),
/// DOI: `10.1109/TIT.1969.1054260`, and `docs/math_specs/pure_math.md`.
///
/// # Stability
/// Exact finite-field recurrence over `F` with zero rounding drift; requires stack capacity `CAP > syndromes.len()`.
///
/// # Domain of Validity
/// Syndrome slices over any [`FiniteField`] with `syndromes.len() < CAP` and `lambda_out.len() > syndromes.len()`.
pub fn solve_berlekamp_massey<F: FiniteField, const CAP: usize>(
    syndromes: &[F],
    lambda_out: &mut [F],
) -> CodingResult<usize> {
    let s_len = syndromes.len();
    if s_len + 1 > CAP || lambda_out.len() <= s_len {
        return Err(CodingError::ScratchCapacityExceeded {
            required: s_len + 1,
            available: lambda_out.len().min(CAP),
        });
    }
    let mut c = [F::ZERO; CAP];
    let mut b = [F::ZERO; CAP];
    let mut t_poly = [F::ZERO; CAP];
    c[0] = F::ONE;
    b[0] = F::ONE;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut b_scalar = F::ONE;

    for n in 0..s_len {
        let mut d = syndromes[n];
        for i in 1..=l {
            d = d.gf_add(c[i].gf_mul(syndromes[n - i]));
        }
        if d.is_zero() {
            m += 1;
            continue;
        }
        t_poly[..=s_len].copy_from_slice(&c[..=s_len]);
        let scale = d.gf_div(b_scalar)?;
        for i in 0..=(s_len - m) {
            if !b[i].is_zero() {
                c[i + m] = c[i + m].gf_sub(scale.gf_mul(b[i]));
            }
        }
        if 2 * l <= n {
            l = n + 1 - l;
            b[..=s_len].copy_from_slice(&t_poly[..=s_len]);
            b_scalar = d;
            m = 1;
        } else {
            m += 1;
        }
    }
    lambda_out[..=l].copy_from_slice(&c[..=l]);
    Ok(l)
}

/// Builds the narrow-sense Reed-Solomon monic generator polynomial $g(x) = \prod_{j=1}^{2t} (x - \alpha^j)$
/// into `gen_out[..=2t]`.
pub fn build_rs_generator<F: FiniteField, const CAP: usize>(
    alpha: F,
    two_t: usize,
    gen_out: &mut [F],
) -> CodingResult<()> {
    if two_t == 0 || two_t + 1 > CAP || gen_out.len() <= two_t {
        return Err(CodingError::ScratchCapacityExceeded {
            required: two_t + 1,
            available: gen_out.len().min(CAP),
        });
    }
    let mut cur = [F::ZERO; CAP];
    let mut next = [F::ZERO; CAP];
    cur[0] = F::ONE;
    let mut cur_len = 1usize;
    let mut root = alpha;
    for _ in 0..two_t {
        let factor = [root.gf_neg(), F::ONE];
        cur_len = poly_mul(&cur[..cur_len], &factor, &mut next)?;
        cur[..cur_len].copy_from_slice(&next[..cur_len]);
        root = root.gf_mul(alpha);
    }
    gen_out[..=two_t].copy_from_slice(&cur[..=two_t]);
    Ok(())
}

/// Systematic narrow-sense Reed-Solomon encoder for $[N, N - 2t, 2t + 1]_q$ ($N \le 63$).
pub fn rs_encode_systematic<F: FiniteField, const N: usize, const TWO_T: usize>(
    alpha: F,
    msg: &[F],
    codeword_out: &mut [F; N],
) -> CodingResult<()> {
    if TWO_T == 0 || TWO_T >= N || N > 63 {
        return Err(CodingError::InvalidCodeParameters);
    }
    let k = N - TWO_T;
    if msg.len() != k {
        return Err(CodingError::DimensionMismatch {
            expected: k,
            actual: msg.len(),
        });
    }
    let mut g = [F::ZERO; 64];
    build_rs_generator::<F, 64>(alpha, TWO_T, &mut g)?;
    let mut shifted = [F::ZERO; 64];
    shifted[TWO_T..N].copy_from_slice(msg);
    let mut q = [F::ZERO; 64];
    let mut rem = [F::ZERO; 64];
    let (_, rlen) = poly_div_rem(&shifted[..N], &g[..=TWO_T], &mut q, &mut rem)?;
    codeword_out.fill(F::ZERO);
    for (i, slot) in codeword_out.iter_mut().enumerate().take(rlen) {
        *slot = rem[i].gf_neg();
    }
    codeword_out[TWO_T..N].copy_from_slice(msg);
    Ok(())
}

/// Decodes a narrow-sense $[N, N - 2t, 2t + 1]_q$ Reed-Solomon word ($N \le 63$) via
/// Berlekamp-Massey, Chien search, and Forney's $b = 1$ error-value formula
/// $e_{p_k} = -\Omega(X_k^{-1}) / \Lambda'(X_k^{-1})$, returning corrected error count.
pub fn rs_decode_in_place<F: FiniteField, const N: usize, const TWO_T: usize>(
    alpha: F,
    word: &mut [F; N],
) -> CodingResult<usize> {
    if TWO_T == 0 || TWO_T >= N || N > 63 {
        return Err(CodingError::InvalidCodeParameters);
    }
    let max_t = TWO_T / 2;
    let mut syndromes = [F::ZERO; 64];
    compute_rs_syndromes::<F, N>(alpha, TWO_T, word, &mut syndromes);
    if syndromes[..TWO_T].iter().all(|s| s.is_zero()) {
        return Ok(0);
    }
    let mut lambda = [F::ZERO; 64];
    let l = solve_berlekamp_massey::<F, 64>(&syndromes[..TWO_T], &mut lambda)?;
    if l == 0 || l > max_t {
        return Err(CodingError::UncorrectableErrors {
            detected_errors: l.max(max_t + 1),
            max_correctable: max_t,
        });
    }
    let mut err_pos = [0usize; 32];
    let found = chien_find_positions::<F, N>(alpha, &lambda[..=l], &mut err_pos)?;
    if found != l {
        return Err(CodingError::UncorrectableErrors {
            detected_errors: l,
            max_correctable: max_t,
        });
    }
    apply_forney_corrections::<F, N>(
        alpha,
        &syndromes[..TWO_T],
        &lambda[..=l],
        &err_pos[..found],
        word,
    )?;
    compute_rs_syndromes::<F, N>(alpha, TWO_T, word, &mut syndromes);
    if syndromes[..TWO_T].iter().any(|s| !s.is_zero()) {
        return Err(CodingError::UncorrectableErrors {
            detected_errors: max_t + 1,
            max_correctable: max_t,
        });
    }
    Ok(found)
}

fn compute_rs_syndromes<F: FiniteField, const N: usize>(
    alpha: F,
    two_t: usize,
    word: &[F; N],
    syndromes_out: &mut [F],
) {
    let mut root = alpha;
    for slot in syndromes_out.iter_mut().take(two_t) {
        *slot = poly_eval(word, root);
        root = root.gf_mul(alpha);
    }
}

fn chien_find_positions<F: FiniteField, const N: usize>(
    alpha: F,
    lambda: &[F],
    positions_out: &mut [usize],
) -> CodingResult<usize> {
    let mut count = 0usize;
    let mut x_k = F::ONE;
    for pos in 0..N {
        let x_inv = x_k.gf_inv()?;
        if poly_eval(lambda, x_inv).is_zero() {
            if count >= positions_out.len() {
                return Err(CodingError::ScratchCapacityExceeded {
                    required: count + 1,
                    available: positions_out.len(),
                });
            }
            positions_out[count] = pos;
            count += 1;
        }
        x_k = x_k.gf_mul(alpha);
    }
    Ok(count)
}

fn apply_forney_corrections<F: FiniteField, const N: usize>(
    alpha: F,
    syndromes: &[F],
    lambda: &[F],
    positions: &[usize],
    word: &mut [F; N],
) -> CodingResult<()> {
    let two_t = syndromes.len();
    let mut prod = [F::ZERO; 128];
    let plen = poly_mul(syndromes, lambda, &mut prod)?;
    let omega_len = plen.min(two_t);
    let mut lambda_deriv = [F::ZERO; 64];
    let dlen = poly_formal_deriv(lambda, &mut lambda_deriv)?;
    for &pos in positions {
        let x_k = alpha.gf_pow(pos as u64);
        let x_inv = x_k.gf_inv()?;
        let num = poly_eval(&prod[..omega_len], x_inv);
        let den = poly_eval(&lambda_deriv[..dlen], x_inv);
        if den.is_zero() {
            return Err(CodingError::DivisionByZero);
        }
        let err_val = num.gf_div(den)?.gf_neg();
        word[pos] = word[pos].gf_sub(err_val);
    }
    Ok(())
}

/// Canonical $\[15, 11, 5\]_{16}$ 2-symbol-error-correcting Reed-Solomon codec over $\mathbb{F}_{16} = \mathbb{F}_2\[x\]/(x^4 + x + 1)$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rs1511Gf16;

impl Rs1511Gf16 {
    /// Primitive element $\alpha = x = 2 \in \mathbb{F}_{16}$ of multiplicative order 15.
    pub const PRIMITIVE_ALPHA: Gf16 = Gf16::new(0b0010);

    /// Creates a stateless $[15, 11, 5]_{16}$ Reed-Solomon codec instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Systematically encodes 11 $\mathbb{F}_{16}$ symbols into a 15-symbol codeword `[parity4 | msg11]`.
    pub fn encode(&self, msg: &[Gf16; 11]) -> CodingResult<[Gf16; 15]> {
        let mut cw = [Gf16::ZERO; 15];
        rs_encode_systematic::<Gf16, 15, 4>(Self::PRIMITIVE_ALPHA, msg, &mut cw)?;
        Ok(cw)
    }

    /// Decodes a 15-symbol received word, correcting up to $t = 2$ arbitrary symbol errors
    /// and returning `(decoded_msg11, corrected_symbol_count)`.
    pub fn decode(&self, received: &[Gf16; 15]) -> CodingResult<([Gf16; 11], usize)> {
        let mut work = *received;
        let errs = rs_decode_in_place::<Gf16, 15, 4>(Self::PRIMITIVE_ALPHA, &mut work)?;
        let mut msg = [Gf16::ZERO; 11];
        msg.copy_from_slice(&work[4..15]);
        Ok((msg, errs))
    }
}
