// [cite:pure_coding]
//! Linear $[n, k, d]_q$ block codes, generator/parity-check duality ($G H^\top = 0$),
//! syndrome decoding, and the Hamming $[7, 4, 3]_2$ code.

use crate::error::{CodingError, CodingResult};
use crate::gf_prime::{F2, FiniteField};
use crate::mat_idx;

/// Hamming weight $w_H(v) = |\{i : v_i \ne 0\}|$.
#[must_use]
pub fn hamming_weight<F: FiniteField>(v: &[F]) -> usize {
    v.iter().filter(|c| !c.is_zero()).count()
}

/// Hamming distance $d_H(a, b) = |\{i : a_i \ne b_i\}|$.
pub fn hamming_distance<F: FiniteField>(a: &[F], b: &[F]) -> CodingResult<usize> {
    if a.len() != b.len() {
        return Err(CodingError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    Ok(a.iter().zip(b.iter()).filter(|(x, y)| x != y).count())
}

/// Validated $[n, k, d]_q$ linear block code with row-major $G \in F^{k \times n}$ and $H \in F^{(n - k) \times n}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearCode<'a, F: FiniteField> {
    n: usize,
    k: usize,
    d: usize,
    generator: &'a [F],
    parity_check: &'a [F],
}

impl<'a, F: FiniteField> LinearCode<'a, F> {
    /// Validates matrix dimensions and orthogonality $G H^\top = 0$ over $F$.
    pub fn new(
        n: usize,
        k: usize,
        d: usize,
        generator: &'a [F],
        parity_check: &'a [F],
    ) -> CodingResult<Self> {
        if k == 0 || k >= n || d == 0 || d > n - k + 1 {
            return Err(CodingError::InvalidCodeParameters);
        }
        let r = n - k;
        if generator.len() != k * n || parity_check.len() != r * n {
            return Err(CodingError::DimensionMismatch {
                expected: k * n,
                actual: generator.len(),
            });
        }
        for row_g in 0..k {
            for row_h in 0..r {
                let mut dot = F::ZERO;
                for col in 0..n {
                    dot = dot.gf_add(
                        generator[mat_idx(row_g, col, n)]
                            .gf_mul(parity_check[mat_idx(row_h, col, n)]),
                    );
                }
                if !dot.is_zero() {
                    return Err(CodingError::InvalidCodeParameters);
                }
            }
        }
        Ok(Self {
            n,
            k,
            d,
            generator,
            parity_check,
        })
    }

    /// Builds systematic $G = [I_k \mid P]$ and $H = [-P^\top \mid I_{n - k}]$ from $P \in F^{k \times (n - k)}$.
    pub fn from_systematic_parity(
        n: usize,
        k: usize,
        d: usize,
        parity_submatrix: &[F],
        g_out: &'a mut [F],
        h_out: &'a mut [F],
    ) -> CodingResult<Self> {
        if k == 0 || k >= n {
            return Err(CodingError::InvalidCodeParameters);
        }
        let r = n - k;
        if parity_submatrix.len() != k * r || g_out.len() < k * n || h_out.len() < r * n {
            return Err(CodingError::ScratchCapacityExceeded {
                required: (k * n).max(r * n),
                available: g_out.len().min(h_out.len()),
            });
        }
        g_out[..k * n].fill(F::ZERO);
        h_out[..r * n].fill(F::ZERO);
        for i in 0..k {
            g_out[mat_idx(i, i, n)] = F::ONE;
            for j in 0..r {
                let p = parity_submatrix[mat_idx(i, j, r)];
                g_out[mat_idx(i, k + j, n)] = p;
                h_out[mat_idx(j, i, n)] = p.gf_neg();
            }
        }
        for j in 0..r {
            h_out[mat_idx(j, k + j, n)] = F::ONE;
        }
        Self::new(n, k, d, &g_out[..k * n], &h_out[..r * n])
    }

    /// Block length $n$, message dimension $k$, and designed minimum distance $d$.
    #[must_use]
    pub const fn params(&self) -> (usize, usize, usize) {
        (self.n, self.k, self.d)
    }

    /// Encodes message $m \in F^k$ into codeword $c = m G \in F^n$.
    pub fn encode(&self, msg: &[F], codeword_out: &mut [F]) -> CodingResult<()> {
        if msg.len() != self.k || codeword_out.len() < self.n {
            return Err(CodingError::DimensionMismatch {
                expected: self.k,
                actual: msg.len(),
            });
        }
        codeword_out[..self.n].fill(F::ZERO);
        for (row, &m_i) in msg.iter().enumerate() {
            if !m_i.is_zero() {
                for (col, slot) in codeword_out.iter_mut().enumerate().take(self.n) {
                    *slot = slot.gf_add(m_i.gf_mul(self.generator[mat_idx(row, col, self.n)]));
                }
            }
        }
        Ok(())
    }

    /// Computes syndrome $s = H r^\top \in F^{n - k}$ for received word $r \in F^n$.
    pub fn syndrome(&self, received: &[F], syndrome_out: &mut [F]) -> CodingResult<()> {
        let r = self.n - self.k;
        if received.len() != self.n || syndrome_out.len() < r {
            return Err(CodingError::DimensionMismatch {
                expected: self.n,
                actual: received.len(),
            });
        }
        for (row, slot) in syndrome_out.iter_mut().enumerate().take(r) {
            let mut acc = F::ZERO;
            for (col, &rv) in received.iter().enumerate() {
                acc = acc.gf_add(self.parity_check[mat_idx(row, col, self.n)].gf_mul(rv));
            }
            *slot = acc;
        }
        Ok(())
    }
}

/// Decodes single-symbol errors ($t \ge 1$) via parity-check column syndrome matching:
/// $$s = H r^\top = e_j H_{:, j} \implies \hat{c} = r - e_j u_j$$
///
/// Reference: MacWilliams & Sloane (1977), *The Theory of Error-Correcting Codes*, Ch. 1,
/// DOI: `10.1016/S0924-6509(08)70004-7`, and `docs/math_specs/pure_math.md`.
///
/// # Stability
/// Exact finite-field arithmetic over `F` with zero rounding error; rejects non-matching syndromes
/// via [`CodingError::UncorrectableErrors`].
///
/// # Domain of Validity
/// Any validated [`LinearCode`] with minimum distance $d \ge 3$ and at most $1$ symbol error.
pub fn solve_syndrome_decode<F: FiniteField>(
    code: &LinearCode<'_, F>,
    received: &[F],
    corrected_out: &mut [F],
    syndrome_scratch: &mut [F],
) -> CodingResult<usize> {
    let (n, k, d) = code.params();
    let r = n - k;
    if corrected_out.len() < n {
        return Err(CodingError::DimensionMismatch {
            expected: n,
            actual: corrected_out.len(),
        });
    }
    code.syndrome(received, syndrome_scratch)?;
    corrected_out[..n].copy_from_slice(received);
    if syndrome_scratch[..r].iter().all(|s| s.is_zero()) {
        return Ok(0);
    }
    if d < 3 {
        return Err(CodingError::UncorrectableErrors {
            detected_errors: 1,
            max_correctable: 0,
        });
    }
    for (col, slot) in corrected_out.iter_mut().enumerate().take(n) {
        if let Some(scale) =
            match_proportional_column(code.parity_check, n, r, col, &syndrome_scratch[..r])?
        {
            *slot = slot.gf_sub(scale);
            return Ok(1);
        }
    }
    Err(CodingError::UncorrectableErrors {
        detected_errors: 2,
        max_correctable: 1,
    })
}

fn match_proportional_column<F: FiniteField>(
    h: &[F],
    n: usize,
    r: usize,
    col: usize,
    syn: &[F],
) -> CodingResult<Option<F>> {
    let mut scale: Option<F> = None;
    for (row, &sv) in syn.iter().enumerate().take(r) {
        let hv = h[mat_idx(row, col, n)];
        match (hv.is_zero(), sv.is_zero()) {
            (true, false) | (false, true) => return Ok(None),
            (true, true) => {}
            (false, false) => {
                let ratio = sv.gf_div(hv)?;
                if let Some(prev) = scale {
                    if prev != ratio {
                        return Ok(None);
                    }
                } else {
                    scale = Some(ratio);
                }
            }
        }
    }
    Ok(scale)
}

/// Systematic binary Hamming $[7, 4, 3]_2$ single-error-correcting linear code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hamming74Code;

const HAMMING74_G: [F2; 28] = [
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(1),
    F2::new(1),
];

const HAMMING74_H: [F2; 21] = [
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
    F2::new(1),
    F2::new(1),
    F2::new(0),
    F2::new(0),
    F2::new(1),
];

impl Hamming74Code {
    /// Returns the validated `LinearCode<'static, F2>` view of Hamming $[7, 4, 3]_2$.
    pub fn as_linear_code() -> CodingResult<LinearCode<'static, F2>> {
        LinearCode::new(7, 4, 3, &HAMMING74_G, &HAMMING74_H)
    }

    /// Encodes 4 binary message bits (`0` or `1`) into a 7-bit systematic codeword.
    pub fn encode_bits(msg: [u8; 4]) -> CodingResult<[u8; 7]> {
        for &b in &msg {
            if b > 1 {
                return Err(CodingError::InvalidFieldElement {
                    value: u32::from(b),
                    modulus: 2,
                });
            }
        }
        let m_f2 = msg.map(|b| F2::new(u32::from(b)));
        let mut cw_f2 = [F2::ZERO; 7];
        Self::as_linear_code()?.encode(&m_f2, &mut cw_f2)?;
        Ok(cw_f2.map(|x| x.value() as u8))
    }

    /// Computes the 3-bit syndrome $H r^\top$ of a 7-bit word.
    pub fn syndrome_bits(received: [u8; 7]) -> CodingResult<[u8; 3]> {
        for &b in &received {
            if b > 1 {
                return Err(CodingError::InvalidFieldElement {
                    value: u32::from(b),
                    modulus: 2,
                });
            }
        }
        let r_f2 = received.map(|b| F2::new(u32::from(b)));
        let mut syn = [F2::ZERO; 3];
        Self::as_linear_code()?.syndrome(&r_f2, &mut syn)?;
        Ok(syn.map(|x| x.value() as u8))
    }

    /// Decodes a 7-bit word, correcting any single-bit flip and returning `(msg4, corrected_count)`.
    pub fn decode_bits(received: [u8; 7]) -> CodingResult<([u8; 4], usize)> {
        for &b in &received {
            if b > 1 {
                return Err(CodingError::InvalidFieldElement {
                    value: u32::from(b),
                    modulus: 2,
                });
            }
        }
        let code = Self::as_linear_code()?;
        let r_f2 = received.map(|b| F2::new(u32::from(b)));
        let mut corr = [F2::ZERO; 7];
        let mut syn = [F2::ZERO; 3];
        let count = solve_syndrome_decode(&code, &r_f2, &mut corr, &mut syn)?;
        Ok((
            [
                corr[0].value() as u8,
                corr[1].value() as u8,
                corr[2].value() as u8,
                corr[3].value() as u8,
            ],
            count,
        ))
    }
}
