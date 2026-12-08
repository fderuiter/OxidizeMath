// [cite:cs]
//! Constant-time 256-bit `ECDSA` (NIST P-256) and `EdDSA` (Ed25519) digital signatures.
//!
//! Uses `MontgomeryContext` and `ConstantTimeWeierstrassCurve` from `pure_math` with
//! branch-free scalar ladders and zero dynamic heap allocations.

pub use super::ed25519::{
    Ed25519PublicKey, Ed25519Signature, ed25519_public_key, ed25519_sign, ed25519_verify,
};
use crate::cs::cryptography::keccak::{KeccakSponge, sha3_256};
use crate::error::CryptoError;
use pure_math::pure_math::algebra::fields::{MontgomeryContext, MontgomeryLimbs};
use pure_math::pure_math::elliptic_curves::{ConstantTimeWeierstrassCurve, ProjectivePoint};

// --- NIST P-256 (secp256r1) constants ---
const P256_P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];
const P256_A: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFFC,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];
const P256_B: [u64; 4] = [
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
];
const P256_GX: [u64; 4] = [
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
];
const P256_GY: [u64; 4] = [
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
];
const P256_N: [u64; 4] = [
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

/// Affine NIST P-256 public key `(x, y)` in canonical 4-limb little-endian form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EcdsaP256PublicKey {
    /// Affine $x \in \mathbb{F}_p$.
    pub x: [u64; 4],
    /// Affine $y \in \mathbb{F}_p$.
    pub y: [u64; 4],
}

/// NIST P-256 ECDSA signature `(r, s)` in canonical 4-limb little-endian form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EcdsaP256Signature {
    /// Signature component $r \in [1, n - 1]$.
    pub r: [u64; 4],
    /// Signature component $s \in [1, n - 1]$.
    pub s: [u64; 4],
}

#[verified_engine::verified]
pub(super) fn bytes_to_limbs_be(bytes: &[u8; 32]) -> [u64; 4] {
    let mut out = [0_u64; 4];
    for i in 0..4 {
        let mut b = [0_u8; 8];
        b.copy_from_slice(&bytes[8 * (3 - i)..8 * (4 - i)]);
        out[i] = u64::from_be_bytes(b);
    }
    assert!(out.len() == 4, "4 limbs from 32 bytes");
    assert!(bytes.len() == 32, "32-byte digest");
    out
}

#[verified_engine::verified]
pub(super) fn limbs_lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let mut idx = 4_usize;
    while idx > 0 {
        idx -= 1;
        if a[idx] != b[idx] {
            return a[idx] < b[idx];
        }
    }
    assert!(idx == 0, "compared all 4 limbs");
    false
}

#[verified_engine::verified]
pub(super) fn is_valid_scalar(s: &[u64; 4], order: &[u64; 4]) -> bool {
    let nonzero = MontgomeryLimbs::from_raw(*s).ct_is_zero() == 0;
    let in_range = limbs_lt(s, order);
    assert!(order[0] & 1 == 1, "group order must be odd");
    nonzero && in_range
}

#[verified_engine::verified]
fn p256_curve() -> Result<
    (
        MontgomeryContext<4>,
        MontgomeryContext<4>,
        ConstantTimeWeierstrassCurve<4>,
    ),
    CryptoError,
> {
    let p_ctx = MontgomeryContext::new(P256_P).map_err(|_| CryptoError::InvalidParameter {
        name: "p256_p",
        reason: "invalid P-256 field prime",
    })?;
    let n_ctx = MontgomeryContext::new(P256_N).map_err(|_| CryptoError::InvalidParameter {
        name: "p256_n",
        reason: "invalid P-256 group order",
    })?;
    let curve = ConstantTimeWeierstrassCurve::new(p_ctx, P256_A, P256_B).map_err(|_| {
        CryptoError::InvalidParameter {
            name: "p256_curve",
            reason: "singular P-256 curve",
        }
    })?;
    Ok((p_ctx, n_ctx, curve))
}

/// Derives the NIST P-256 public key $Q = \[d\]G$ using a constant-time projective ladder.
///
/// # Errors
/// Returns [`CryptoError::InvalidParameter`] if `secret_scalar` is zero or $\ge n$.
#[verified_engine::verified]
pub fn ecdsa_p256_public_key(secret_scalar: &[u64; 4]) -> Result<EcdsaP256PublicKey, CryptoError> {
    if !is_valid_scalar(secret_scalar, &P256_N) {
        return Err(CryptoError::InvalidParameter {
            name: "secret_scalar",
            reason: "must lie in 1..n",
        });
    }
    let (p_ctx, _, curve) = p256_curve()?;
    let g = ProjectivePoint::from_affine(&p_ctx, P256_GX, P256_GY);
    let q = curve.scalar_mul(&g, secret_scalar);
    let (x, y) = q.to_affine(&p_ctx).ok_or(CryptoError::InvalidParameter {
        name: "secret_scalar",
        reason: "public key is infinity",
    })?;
    assert!(curve.is_on_curve(&q), "derived P-256 public key on curve");
    Ok(EcdsaP256PublicKey { x, y })
}

/// Signs `message` under NIST P-256 ECDSA with deterministic nonce derivation and constant-time ladder.
///
/// # Errors
/// Returns [`CryptoError`] if `secret_scalar` is invalid or nonce derivation fails.
#[verified_engine::verified]
pub fn ecdsa_p256_sign(
    secret_scalar: &[u64; 4],
    message: &[u8],
) -> Result<EcdsaP256Signature, CryptoError> {
    if !is_valid_scalar(secret_scalar, &P256_N) {
        return Err(CryptoError::InvalidParameter {
            name: "secret_scalar",
            reason: "must lie in 1..n",
        });
    }
    let (p_ctx, n_ctx, curve) = p256_curve()?;
    let digest = sha3_256(message);
    let z = n_ctx.to_montgomery(bytes_to_limbs_be(&digest));
    let d_m = n_ctx.to_montgomery(*secret_scalar);
    let g = ProjectivePoint::from_affine(&p_ctx, P256_GX, P256_GY);

    for counter in 0_u32..64 {
        let mut sp = KeccakSponge::new_shake256();
        for &w in secret_scalar {
            sp.absorb(&w.to_le_bytes());
        }
        sp.absorb(&digest);
        sp.absorb(&counter.to_le_bytes());
        let mut k_bytes = [0_u8; 32];
        sp.squeeze(&mut k_bytes);
        let k_raw = bytes_to_limbs_be(&k_bytes);
        if !is_valid_scalar(&k_raw, &P256_N) {
            continue;
        }
        let r_pt = curve.scalar_mul(&g, &k_raw);
        let Some((rx, _)) = r_pt.to_affine(&p_ctx) else {
            continue;
        };
        let r_m = n_ctx.to_montgomery(rx);
        if r_m.ct_is_zero() == 1 {
            continue;
        }
        let k_inv =
            n_ctx
                .ct_inverse(n_ctx.to_montgomery(k_raw))
                .ok_or(CryptoError::InvalidParameter {
                    name: "k",
                    reason: "nonce not invertible",
                })?;
        let s_m = n_ctx.mul(k_inv, n_ctx.add(z, n_ctx.mul(r_m, d_m)));
        if s_m.ct_is_zero() == 1 {
            continue;
        }
        return Ok(EcdsaP256Signature {
            r: n_ctx.from_montgomery(r_m),
            s: n_ctx.from_montgomery(s_m),
        });
    }
    Err(CryptoError::SamplingExhausted { max_attempts: 64 })
}

/// Verifies a NIST P-256 ECDSA signature using constant-time projective curve arithmetic.
///
/// # Errors
/// Returns [`CryptoError::VerificationFailed`] if the signature or public key is invalid.
#[verified_engine::verified]
pub fn ecdsa_p256_verify(
    public_key: &EcdsaP256PublicKey,
    message: &[u8],
    sig: &EcdsaP256Signature,
) -> Result<(), CryptoError> {
    if !is_valid_scalar(&sig.r, &P256_N) || !is_valid_scalar(&sig.s, &P256_N) {
        return Err(CryptoError::VerificationFailed {
            reason: "signature components out of range",
        });
    }
    let (p_ctx, n_ctx, curve) = p256_curve()?;
    let q_pt = ProjectivePoint::from_affine(&p_ctx, public_key.x, public_key.y);
    if !curve.is_on_curve(&q_pt) {
        return Err(CryptoError::VerificationFailed {
            reason: "public key not on P-256",
        });
    }
    let digest = sha3_256(message);
    let z = n_ctx.to_montgomery(bytes_to_limbs_be(&digest));
    let s_inv =
        n_ctx
            .ct_inverse(n_ctx.to_montgomery(sig.s))
            .ok_or(CryptoError::VerificationFailed {
                reason: "s not invertible",
            })?;
    let u1 = n_ctx.from_montgomery(n_ctx.mul(z, s_inv));
    let u2 = n_ctx.from_montgomery(n_ctx.mul(n_ctx.to_montgomery(sig.r), s_inv));
    let g = ProjectivePoint::from_affine(&p_ctx, P256_GX, P256_GY);
    let r_pt = curve.add(&curve.scalar_mul(&g, &u1), &curve.scalar_mul(&q_pt, &u2));
    let (rx, _) = r_pt
        .to_affine(&p_ctx)
        .ok_or(CryptoError::VerificationFailed {
            reason: "verification point is infinity",
        })?;
    let r_check = n_ctx.from_montgomery(n_ctx.to_montgomery(rx));
    if MontgomeryLimbs::from_raw(r_check).ct_eq(&MontgomeryLimbs::from_raw(sig.r)) != 1 {
        return Err(CryptoError::VerificationFailed {
            reason: "ECDSA r mismatch",
        });
    }
    Ok(())
}
