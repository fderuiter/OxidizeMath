// [cite:cs]
//! NIST FIPS 204 `ML-DSA-44`, `ML-DSA-65`, and `ML-DSA-87` lattice-based digital signatures.
//!
//! Operates in $\mathbb{Z}_q\[X\]/(X^{256}+1)$ with $q = 8{,}380{,}417$ and primitive 512th root
//! $\psi = 1{,}753$ via slice-backed negacyclic NTT from `pure_math`, using `CsScratch` with
//! zero heap allocations.

use crate::cs::CsScratch;
use crate::cs::cryptography::keccak::KeccakSponge;
use crate::error::CryptoError;
use pure_math::pure_math::algebra::polynomial::ntt_mul_negacyclic_in_place;

use super::ct_ops::{ct_abs_i64, ct_ge_i64};
use super::ml_dsa_poly::{
    add_q, centered_inf_norm, decompose, expand_poly_a, pack_polys, sample_bounded_eta,
    sample_in_ball, sample_mask_y, sub_q, unpack_polys,
};
/// ML-DSA prime modulus $q = 2^{23} - 2^{13} + 1 = 8{,}380{,}417$.
pub const ML_DSA_Q: u64 = 8_380_417;
/// ML-DSA polynomial degree $n = 256$.
pub const ML_DSA_N: usize = 256;
/// Primitive 512th root of unity $\psi = 1753 \bmod q$ ($\psi^{256} \equiv -1 \pmod q$).
const ML_DSA_PSI: u64 = 1_753;
/// Bounded rejection-sampling cap for deterministic signing.
const MAX_SIGN_ATTEMPTS: usize = 512;

/// Standardized ML-DSA security levels (FIPS 204).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlDsaSecurityLevel {
    /// ML-DSA-44 ($k = 4, \ell = 4, \eta = 2, \tau = 39, \gamma_1 = 2^{17}, \gamma_2 = (q-1)/88$).
    MlDsa44,
    /// ML-DSA-65 ($k = 6, \ell = 5, \eta = 4, \tau = 49, \gamma_1 = 2^{19}, \gamma_2 = (q-1)/32$).
    MlDsa65,
    /// ML-DSA-87 ($k = 8, \ell = 7, \eta = 2, \tau = 60, \gamma_1 = 2^{19}, \gamma_2 = (q-1)/32$).
    MlDsa87,
}

/// Key and signature byte sizes for an [`MlDsaSecurityLevel`] in canonical 4-byte-per-coeff encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlDsaKeySizes {
    /// Matrix rows $k$.
    pub k: usize,
    /// Matrix columns $\ell$.
    pub l: usize,
    /// Public verification key size in bytes (`32 + 4 * k * 256`).
    pub pk_bytes: usize,
    /// Secret signing key size in bytes (`96 + 4 * (l + k + k) * 256`).
    pub sk_bytes: usize,
    /// Signature size in bytes (`32 + 4 * l * 256`).
    pub sig_bytes: usize,
}

impl MlDsaSecurityLevel {
    /// Returns exact module dimensions and canonical buffer lengths for this security level.
    #[must_use]
    pub const fn sizes(self) -> MlDsaKeySizes {
        let (k, l, _, _, _, _) = self.params();
        MlDsaKeySizes {
            k,
            l,
            pk_bytes: 32 + 4 * k * ML_DSA_N,
            sk_bytes: 96 + 4 * (l + k + k) * ML_DSA_N,
            sig_bytes: 32 + 4 * l * ML_DSA_N,
        }
    }

    const fn params(self) -> (usize, usize, i64, usize, i64, i64) {
        match self {
            Self::MlDsa44 => (4, 4, 2, 39, 1 << 17, 95_232),
            Self::MlDsa65 => (6, 5, 4, 49, 1 << 19, 261_888),
            Self::MlDsa87 => (8, 7, 2, 60, 1 << 19, 261_888),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn mat_vec_mul_acc(
    rho: &[u8; 32],
    k: usize,
    l: usize,
    vec: &[u64],
    out: &mut [u64],
    a_buf: &mut [u64],
    sa: &mut [u64],
    sb: &mut [u64],
    prod: &mut [u64],
) -> Result<(), CryptoError> {
    assert!(
        out.len() == k * ML_DSA_N && vec.len() == l * ML_DSA_N,
        "dims"
    );
    for row in 0..k {
        for col in 0..l {
            expand_poly_a(rho, row, col, a_buf);
            let v_slice = &vec[col * ML_DSA_N..(col + 1) * ML_DSA_N];
            ntt_mul_negacyclic_in_place(a_buf, v_slice, ML_DSA_Q, ML_DSA_PSI, sa, sb, prod)
                .map_err(|_| CryptoError::InvalidParameter {
                    name: "ntt",
                    reason: "negacyclic NTT failed",
                })?;
            let dst = &mut out[row * ML_DSA_N..(row + 1) * ML_DSA_N];
            for idx in 0..ML_DSA_N {
                dst[idx] = add_q(dst[idx], prod[idx]);
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn hash_commitment_highbits(tr: &[u8; 32], message: &[u8], w: &[u64], gamma2: i64) -> [u8; 32] {
    assert!(!w.is_empty() && gamma2 > 0, "commitment vector non-empty");
    let mut sp = KeccakSponge::new_shake256();
    sp.absorb(tr);
    sp.absorb(message);
    for &coeff in w {
        let (r1, _) = decompose(coeff, gamma2);
        sp.absorb(&r1.to_le_bytes());
    }
    let mut c_tilde = [0_u8; 32];
    sp.squeeze(&mut c_tilde);
    assert!(c_tilde.len() == 32, "challenge hash is 32 bytes");
    c_tilde
}

/// Generates an ML-DSA key pair deterministically from a 32-byte `seed` with zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError`] on buffer size mismatch or insufficient scratch space.
#[verified_engine::verified]
pub fn ml_dsa_keygen_in_place(
    level: MlDsaSecurityLevel,
    seed: &[u8; 32],
    pk_out: &mut [u8],
    sk_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = level.sizes();
    if pk_out.len() != sizes.pk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.pk_bytes,
            actual: pk_out.len(),
        });
    }
    if sk_out.len() != sizes.sk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.sk_bytes,
            actual: sk_out.len(),
        });
    }
    let (k, l, eta, _, _, _) = level.params();
    let mut sp = KeccakSponge::new_shake256();
    sp.absorb(seed);
    let mut expanded = [0_u8; 96];
    sp.squeeze(&mut expanded);
    let rho: [u8; 32] = expanded[..32].try_into().expect("32");
    let rho_prime: [u8; 32] = expanded[32..64].try_into().expect("32");
    let k_seed: [u8; 32] = expanded[64..96].try_into().expect("32");

    let mut cur = scratch.cursor();
    let s1 = cur.alloc_slice::<u64>(l * ML_DSA_N)?;
    let s2 = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let t = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let a_buf = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sa = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sb = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let prod = cur.alloc_slice::<u64>(ML_DSA_N)?;

    for i in 0..l {
        sample_bounded_eta(
            &rho_prime,
            i as u16,
            eta,
            &mut s1[i * ML_DSA_N..(i + 1) * ML_DSA_N],
        );
    }
    for i in 0..k {
        sample_bounded_eta(
            &rho_prime,
            (l + i) as u16,
            eta,
            &mut s2[i * ML_DSA_N..(i + 1) * ML_DSA_N],
        );
    }
    t.copy_from_slice(s2);
    mat_vec_mul_acc(&rho, k, l, s1, t, a_buf, sa, sb, prod)?;

    pk_out[..32].copy_from_slice(&rho);
    pack_polys(t, &mut pk_out[32..]);
    let mut tr_sp = KeccakSponge::new_shake256();
    tr_sp.absorb(pk_out);
    let mut tr = [0_u8; 32];
    tr_sp.squeeze(&mut tr);

    sk_out[..32].copy_from_slice(&rho);
    sk_out[32..64].copy_from_slice(&k_seed);
    sk_out[64..96].copy_from_slice(&tr);
    let s1_end = 96 + 4 * l * ML_DSA_N;
    let s2_end = s1_end + 4 * k * ML_DSA_N;
    pack_polys(s1, &mut sk_out[96..s1_end]);
    pack_polys(s2, &mut sk_out[s1_end..s2_end]);
    pack_polys(t, &mut sk_out[s2_end..]);
    assert!(s2_end + 4 * k * ML_DSA_N == sizes.sk_bytes, "sk packed");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn check_sign_bounds(
    k: usize,
    l: usize,
    gamma1: i64,
    gamma2: i64,
    beta: i64,
    c_poly: &[u64],
    s1: &[u64],
    s2: &[u64],
    y: &[u64],
    w: &[u64],
    z: &mut [u64],
    sa: &mut [u64],
    sb: &mut [u64],
    prod: &mut [u64],
) -> Result<bool, CryptoError> {
    assert!(z.len() == l * ML_DSA_N && w.len() == k * ML_DSA_N, "dims");
    let mut reject_mask = 0_u64;
    let z_bound = gamma1 - beta;
    for i in 0..l {
        let s1_i = &s1[i * ML_DSA_N..(i + 1) * ML_DSA_N];
        ntt_mul_negacyclic_in_place(c_poly, s1_i, ML_DSA_Q, ML_DSA_PSI, sa, sb, prod).map_err(
            |_| CryptoError::InvalidParameter {
                name: "ntt",
                reason: "c * s1 NTT failed",
            },
        )?;
        for (j, &p) in prod.iter().enumerate().take(ML_DSA_N) {
            let idx = math_scalars::flatten_2d_index(j, i, ML_DSA_N);
            let val = add_q(y[idx], p);
            z[idx] = val;
            reject_mask |= ct_ge_i64(centered_inf_norm(val), z_bound);
        }
    }
    let r0_bound = gamma2 - beta;
    for i in 0..k {
        let s2_i = &s2[i * ML_DSA_N..(i + 1) * ML_DSA_N];
        ntt_mul_negacyclic_in_place(c_poly, s2_i, ML_DSA_Q, ML_DSA_PSI, sa, sb, prod).map_err(
            |_| CryptoError::InvalidParameter {
                name: "ntt",
                reason: "c * s2 NTT failed",
            },
        )?;
        for (j, &p) in prod.iter().enumerate().take(ML_DSA_N) {
            let idx = math_scalars::flatten_2d_index(j, i, ML_DSA_N);
            let w_minus = sub_q(w[idx], p);
            let (_, r0) = decompose(w_minus, gamma2);
            reject_mask |= ct_ge_i64(ct_abs_i64(r0), r0_bound);
        }
    }
    Ok(reject_mask == 0)
}

/// Signs `message` deterministically using ML-DSA with bounded rejection sampling and zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError`] on buffer size mismatch, scratch exhaustion, or sampling cap.
#[verified_engine::verified]
pub fn ml_dsa_sign_in_place(
    level: MlDsaSecurityLevel,
    sk: &[u8],
    message: &[u8],
    sig_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = level.sizes();
    if sk.len() != sizes.sk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.sk_bytes,
            actual: sk.len(),
        });
    }
    if sig_out.len() != sizes.sig_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.sig_bytes,
            actual: sig_out.len(),
        });
    }
    let (k, l, eta, tau, gamma1, gamma2) = level.params();
    let beta = (tau as i64) * eta;
    let rho: [u8; 32] = sk[..32].try_into().expect("32");
    let k_seed: [u8; 32] = sk[32..64].try_into().expect("32");
    let tr: [u8; 32] = sk[64..96].try_into().expect("32");

    let mut cur = scratch.cursor();
    let s1 = cur.alloc_slice::<u64>(l * ML_DSA_N)?;
    let s2 = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let y = cur.alloc_slice::<u64>(l * ML_DSA_N)?;
    let z = cur.alloc_slice::<u64>(l * ML_DSA_N)?;
    let w = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let c_poly = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let a_buf = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sa = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sb = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let prod = cur.alloc_slice::<u64>(ML_DSA_N)?;

    let s1_end = 96 + 4 * l * ML_DSA_N;
    let s2_end = s1_end + 4 * k * ML_DSA_N;
    unpack_polys(&sk[96..s1_end], s1)?;
    unpack_polys(&sk[s1_end..s2_end], s2)?;

    let mut rho_pp_sp = KeccakSponge::new_shake256();
    rho_pp_sp.absorb(&k_seed);
    rho_pp_sp.absorb(&tr);
    rho_pp_sp.absorb(message);
    let mut rho_pp = [0_u8; 32];
    rho_pp_sp.squeeze(&mut rho_pp);

    for attempt in 0..MAX_SIGN_ATTEMPTS {
        let base_nonce = (attempt * l) as u16;
        for i in 0..l {
            sample_mask_y(
                &rho_pp,
                base_nonce + i as u16,
                gamma1,
                &mut y[i * ML_DSA_N..(i + 1) * ML_DSA_N],
            );
        }
        w.fill(0);
        mat_vec_mul_acc(&rho, k, l, y, w, a_buf, sa, sb, prod)?;
        let c_tilde = hash_commitment_highbits(&tr, message, w, gamma2);
        sample_in_ball(&c_tilde, tau, c_poly);
        if check_sign_bounds(
            k, l, gamma1, gamma2, beta, c_poly, s1, s2, y, w, z, sa, sb, prod,
        )? {
            sig_out[..32].copy_from_slice(&c_tilde);
            pack_polys(z, &mut sig_out[32..]);
            assert!(sig_out.len() == sizes.sig_bytes, "signature length exact");
            return Ok(());
        }
    }
    Err(CryptoError::SamplingExhausted {
        max_attempts: MAX_SIGN_ATTEMPTS,
    })
}

/// Verifies an ML-DSA signature against `pk` and `message` with zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError`] on buffer size mismatch, norm bound failure, or challenge mismatch.
#[verified_engine::verified]
pub fn ml_dsa_verify_in_place(
    level: MlDsaSecurityLevel,
    pk: &[u8],
    message: &[u8],
    sig: &[u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = level.sizes();
    if pk.len() != sizes.pk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.pk_bytes,
            actual: pk.len(),
        });
    }
    if sig.len() != sizes.sig_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.sig_bytes,
            actual: sig.len(),
        });
    }
    let (k, l, eta, tau, gamma1, gamma2) = level.params();
    let beta = (tau as i64) * eta;
    let rho: [u8; 32] = pk[..32].try_into().expect("32");
    let c_tilde: [u8; 32] = sig[..32].try_into().expect("32");

    let mut tr_sp = KeccakSponge::new_shake256();
    tr_sp.absorb(pk);
    let mut tr = [0_u8; 32];
    tr_sp.squeeze(&mut tr);

    let mut cur = scratch.cursor();
    let t = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let z = cur.alloc_slice::<u64>(l * ML_DSA_N)?;
    let w_prime = cur.alloc_slice::<u64>(k * ML_DSA_N)?;
    let c_poly = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let a_buf = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sa = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let sb = cur.alloc_slice::<u64>(ML_DSA_N)?;
    let prod = cur.alloc_slice::<u64>(ML_DSA_N)?;

    unpack_polys(&pk[32..], t)?;
    unpack_polys(&sig[32..], z)?;
    for &coeff in z.iter() {
        if centered_inf_norm(coeff) >= gamma1 - beta {
            return Err(CryptoError::VerificationFailed {
                reason: "signature response vector exceeds norm bound",
            });
        }
    }
    sample_in_ball(&c_tilde, tau, c_poly);
    w_prime.fill(0);
    mat_vec_mul_acc(&rho, k, l, z, w_prime, a_buf, sa, sb, prod)?;
    for i in 0..k {
        let t_i = &t[i * ML_DSA_N..(i + 1) * ML_DSA_N];
        ntt_mul_negacyclic_in_place(c_poly, t_i, ML_DSA_Q, ML_DSA_PSI, sa, sb, prod).map_err(
            |_| CryptoError::InvalidParameter {
                name: "ntt",
                reason: "c * t NTT failed",
            },
        )?;
        let dst = &mut w_prime[i * ML_DSA_N..(i + 1) * ML_DSA_N];
        for j in 0..ML_DSA_N {
            dst[j] = sub_q(dst[j], prod[j]);
        }
    }
    let c_check = hash_commitment_highbits(&tr, message, w_prime, gamma2);
    let mut diff = 0_u8;
    for i in 0..32 {
        diff |= c_check[i] ^ c_tilde[i];
    }
    if diff != 0 {
        return Err(CryptoError::VerificationFailed {
            reason: "ML-DSA commitment challenge mismatch",
        });
    }
    Ok(())
}
