// [cite:cs]
//! Constant-time 256-bit `EdDSA` (Ed25519) over extended twisted Edwards coordinates.

use super::keccak::KeccakSponge;
use super::signatures::{bytes_to_limbs_be, is_valid_scalar, limbs_lt};
use crate::error::CryptoError;
use pure_math::pure_math::algebra::fields::{MontgomeryContext, MontgomeryLimbs};

// --- Ed25519 (Twisted Edwards -x^2 + y^2 = 1 + d x^2 y^2 over F_{2^255 - 19}) constants ---
const ED25519_P: [u64; 4] = [
    0xFFFF_FFFF_FFFF_FFED,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0x7FFF_FFFF_FFFF_FFFF,
];
const ED25519_D: [u64; 4] = [
    0x75EB_4DCA_1359_78A3,
    0x0070_0A4D_4141_D8AB,
    0x8CC7_4079_7779_E898,
    0x5203_6CEE_2B6F_FE73,
];
const ED25519_BX: [u64; 4] = [
    0xC956_2D60_8F25_D51A,
    0x692C_C760_9525_A7B2,
    0xC0A4_E231_FDD6_DC5C,
    0x2169_36D3_CD6E_53FE,
];
const ED25519_BY: [u64; 4] = [
    0x6666_6666_6666_6658,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
    0x6666_6666_6666_6666,
];
const ED25519_L: [u64; 4] = [
    0x5812_631A_5CF5_D3ED,
    0x14DE_F9DE_A2F7_9CD6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Affine Ed25519 public key `(x, y)` in canonical 4-limb little-endian form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ed25519PublicKey {
    /// Twisted Edwards $x \in \mathbb{F}_{2^{255}-19}$.
    pub x: [u64; 4],
    /// Twisted Edwards $y \in \mathbb{F}_{2^{255}-19}$.
    pub y: [u64; 4],
}

/// Ed25519 EdDSA signature `(R, S)` where `R` is a curve point and `S` is a scalar modulo $L$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ed25519Signature {
    /// Nonce commitment point $R_x$.
    pub rx: [u64; 4],
    /// Nonce commitment point $R_y$.
    pub ry: [u64; 4],
    /// Response scalar $S \in [0, L - 1]$.
    pub s: [u64; 4],
}

// --- Ed25519 Extended Twisted Edwards Arithmetic ---

#[derive(Clone, Copy)]
struct EdwardsPoint {
    x: MontgomeryLimbs<4>,
    y: MontgomeryLimbs<4>,
    z: MontgomeryLimbs<4>,
    t: MontgomeryLimbs<4>,
}

impl EdwardsPoint {
    fn identity(ctx: &MontgomeryContext<4>) -> Self {
        Self {
            x: MontgomeryLimbs::zero(),
            y: ctx.one(),
            z: ctx.one(),
            t: MontgomeryLimbs::zero(),
        }
    }

    fn from_affine(ctx: &MontgomeryContext<4>, x_raw: [u64; 4], y_raw: [u64; 4]) -> Self {
        let x = ctx.to_montgomery(x_raw);
        let y = ctx.to_montgomery(y_raw);
        Self {
            x,
            y,
            z: ctx.one(),
            t: ctx.mul(x, y),
        }
    }

    #[verified_engine::verified]
    fn ct_swap(a: &mut Self, b: &mut Self, choice: u64) {
        MontgomeryLimbs::ct_swap(&mut a.x, &mut b.x, choice);
        MontgomeryLimbs::ct_swap(&mut a.y, &mut b.y, choice);
        MontgomeryLimbs::ct_swap(&mut a.z, &mut b.z, choice);
        MontgomeryLimbs::ct_swap(&mut a.t, &mut b.t, choice);
        assert!(choice <= 1, "edwards swap choice boolean");
        assert!(a.x.limbs.len() == 4, "edwards 4 limbs");
    }

    #[verified_engine::verified]
    fn add(ctx: &MontgomeryContext<4>, d: MontgomeryLimbs<4>, p: &Self, q: &Self) -> Self {
        let a = ctx.mul(ctx.sub(p.y, p.x), ctx.sub(q.y, q.x));
        let b = ctx.mul(ctx.add(p.y, p.x), ctx.add(q.y, q.x));
        let two = ctx.add(ctx.one(), ctx.one());
        let c = ctx.mul(ctx.mul(two, d), ctx.mul(p.t, q.t));
        let dd = ctx.mul(two, ctx.mul(p.z, q.z));
        let e = ctx.sub(b, a);
        let f = ctx.sub(dd, c);
        let g = ctx.add(dd, c);
        let h = ctx.add(b, a);
        assert!(two.ct_is_zero() == 0, "2 != 0 mod p");
        assert!(d.ct_is_zero() == 0, "d != 0 mod p");
        Self {
            x: ctx.mul(e, f),
            y: ctx.mul(g, h),
            z: ctx.mul(f, g),
            t: ctx.mul(e, h),
        }
    }

    #[verified_engine::verified]
    fn scalar_mul(
        ctx: &MontgomeryContext<4>,
        d: MontgomeryLimbs<4>,
        p: &Self,
        s: &[u64; 4],
    ) -> Self {
        let mut r0 = Self::identity(ctx);
        let mut r1 = *p;
        let mut limb_idx = 4_usize;
        while limb_idx > 0 {
            limb_idx -= 1;
            let word = s[limb_idx];
            let mut bit = 64_u32;
            while bit > 0 {
                bit -= 1;
                let flag = (word >> bit) & 1;
                Self::ct_swap(&mut r0, &mut r1, flag);
                r1 = Self::add(ctx, d, &r0, &r1);
                r0 = Self::add(ctx, d, &r0, &r0);
                Self::ct_swap(&mut r0, &mut r1, flag);
            }
        }
        assert!(limb_idx == 0, "all 256 scalar bits processed");
        r0
    }

    #[verified_engine::verified]
    fn is_on_curve(
        ctx: &MontgomeryContext<4>,
        d: MontgomeryLimbs<4>,
        x_raw: [u64; 4],
        y_raw: [u64; 4],
    ) -> bool {
        let x = ctx.to_montgomery(x_raw);
        let y = ctx.to_montgomery(y_raw);
        let x2 = ctx.mul(x, x);
        let y2 = ctx.mul(y, y);
        let lhs = ctx.sub(y2, x2);
        let rhs = ctx.add(ctx.one(), ctx.mul(d, ctx.mul(x2, y2)));
        assert!(d.ct_is_zero() == 0, "edwards d != 0");
        lhs.ct_eq(&rhs) == 1
    }

    #[verified_engine::verified]
    fn is_small_order(&self, ctx: &MontgomeryContext<4>, d: MontgomeryLimbs<4>) -> bool {
        let a2 = Self::add(ctx, d, self, self);
        let a4 = Self::add(ctx, d, &a2, &a2);
        let a8 = Self::add(ctx, d, &a4, &a4);
        assert!(a8.x.limbs.len() == 4, "edwards 4 limbs");
        (a8.x.ct_is_zero() & a8.y.ct_eq(&a8.z)) == 1
    }

    #[verified_engine::verified]
    fn to_affine(&self, ctx: &MontgomeryContext<4>) -> Option<([u64; 4], [u64; 4])> {
        let z_inv = ctx.ct_inverse(self.z)?;
        let ax = ctx.from_montgomery(ctx.mul(self.x, z_inv));
        let ay = ctx.from_montgomery(ctx.mul(self.y, z_inv));
        assert!(ax.len() == 4 && ay.len() == 4, "edwards affine limbs");
        Some((ax, ay))
    }
}

#[verified_engine::verified]
fn ed25519_contexts() -> Result<
    (
        MontgomeryContext<4>,
        MontgomeryContext<4>,
        MontgomeryLimbs<4>,
    ),
    CryptoError,
> {
    let p_ctx = MontgomeryContext::new(ED25519_P).map_err(|_| CryptoError::InvalidParameter {
        name: "ed25519_p",
        reason: "invalid Ed25519 prime",
    })?;
    let l_ctx = MontgomeryContext::new(ED25519_L).map_err(|_| CryptoError::InvalidParameter {
        name: "ed25519_l",
        reason: "invalid Ed25519 order",
    })?;
    let d = p_ctx.to_montgomery(ED25519_D);
    Ok((p_ctx, l_ctx, d))
}

#[verified_engine::verified]
fn ed25519_challenge(
    rx: &[u64; 4],
    ry: &[u64; 4],
    pk: &Ed25519PublicKey,
    message: &[u8],
    l_ctx: &MontgomeryContext<4>,
) -> MontgomeryLimbs<4> {
    let mut sp = KeccakSponge::new_shake256();
    for arr in [rx, ry, &pk.x, &pk.y] {
        for &w in arr {
            sp.absorb(&w.to_le_bytes());
        }
    }
    sp.absorb(message);
    let mut h_bytes = [0_u8; 32];
    sp.squeeze(&mut h_bytes);
    let mut raw = bytes_to_limbs_be(&h_bytes);
    raw[3] &= 0x0FFF_FFFF_FFFF_FFFF;
    assert!(raw[3] < ED25519_L[3], "challenge reduced below L");
    l_ctx.to_montgomery(raw)
}

/// Derives the Ed25519 public key $A = \[a\]B$ using a constant-time twisted Edwards ladder.
///
/// # Errors
/// Returns [`CryptoError::InvalidParameter`] if `secret_scalar` is zero or $\ge L$.
#[verified_engine::verified]
pub fn ed25519_public_key(secret_scalar: &[u64; 4]) -> Result<Ed25519PublicKey, CryptoError> {
    if !is_valid_scalar(secret_scalar, &ED25519_L) {
        return Err(CryptoError::InvalidParameter {
            name: "secret_scalar",
            reason: "must lie in 1..L",
        });
    }
    let (p_ctx, _, d) = ed25519_contexts()?;
    let b = EdwardsPoint::from_affine(&p_ctx, ED25519_BX, ED25519_BY);
    let a_pt = EdwardsPoint::scalar_mul(&p_ctx, d, &b, secret_scalar);
    let (x, y) = a_pt
        .to_affine(&p_ctx)
        .ok_or(CryptoError::InvalidParameter {
            name: "secret_scalar",
            reason: "affine conversion failed",
        })?;
    Ok(Ed25519PublicKey { x, y })
}

/// Signs `message` under Ed25519 EdDSA with deterministic nonce derivation and constant-time ladder.
///
/// # Errors
/// Returns [`CryptoError`] if `secret_scalar` is invalid.
#[verified_engine::verified]
pub fn ed25519_sign(
    secret_scalar: &[u64; 4],
    message: &[u8],
) -> Result<Ed25519Signature, CryptoError> {
    let pk = ed25519_public_key(secret_scalar)?;
    let (p_ctx, l_ctx, d) = ed25519_contexts()?;
    let mut sp = KeccakSponge::new_shake256();
    for &w in secret_scalar {
        sp.absorb(&w.to_le_bytes());
    }
    sp.absorb(message);
    let mut r_bytes = [0_u8; 32];
    sp.squeeze(&mut r_bytes);
    let mut r_raw = bytes_to_limbs_be(&r_bytes);
    r_raw[3] &= 0x0FFF_FFFF_FFFF_FFFF;
    let b = EdwardsPoint::from_affine(&p_ctx, ED25519_BX, ED25519_BY);
    let r_pt = EdwardsPoint::scalar_mul(&p_ctx, d, &b, &r_raw);
    let (rx, ry) = r_pt
        .to_affine(&p_ctx)
        .ok_or(CryptoError::InvalidParameter {
            name: "r",
            reason: "nonce point invalid",
        })?;
    let h_m = ed25519_challenge(&rx, &ry, &pk, message, &l_ctx);
    let r_m = l_ctx.to_montgomery(r_raw);
    let a_m = l_ctx.to_montgomery(*secret_scalar);
    let s_m = l_ctx.add(r_m, l_ctx.mul(h_m, a_m));
    Ok(Ed25519Signature {
        rx,
        ry,
        s: l_ctx.from_montgomery(s_m),
    })
}

#[verified_engine::verified]
fn validate_ed25519_verify_inputs(
    p_ctx: &MontgomeryContext<4>,
    d: MontgomeryLimbs<4>,
    public_key: &Ed25519PublicKey,
    sig: &Ed25519Signature,
) -> Result<(EdwardsPoint, EdwardsPoint), CryptoError> {
    if !limbs_lt(&public_key.x, &ED25519_P) || !limbs_lt(&public_key.y, &ED25519_P) {
        return Err(CryptoError::VerificationFailed {
            reason: "public key coordinate >= p",
        });
    }
    if !limbs_lt(&sig.rx, &ED25519_P) || !limbs_lt(&sig.ry, &ED25519_P) {
        return Err(CryptoError::VerificationFailed {
            reason: "signature R coordinate >= p",
        });
    }
    if !EdwardsPoint::is_on_curve(p_ctx, d, public_key.x, public_key.y) {
        return Err(CryptoError::VerificationFailed {
            reason: "public key not on Ed25519 curve",
        });
    }
    if !EdwardsPoint::is_on_curve(p_ctx, d, sig.rx, sig.ry) {
        return Err(CryptoError::VerificationFailed {
            reason: "signature R not on Ed25519 curve",
        });
    }
    let a_pt = EdwardsPoint::from_affine(p_ctx, public_key.x, public_key.y);
    if a_pt.is_small_order(p_ctx, d) {
        return Err(CryptoError::VerificationFailed {
            reason: "public key has small order",
        });
    }
    let r_pt = EdwardsPoint::from_affine(p_ctx, sig.rx, sig.ry);
    assert!(ED25519_P[0] & 1 == 1, "Ed25519 prime is odd");
    Ok((a_pt, r_pt))
}

/// Verifies an Ed25519 EdDSA signature $\[S\]B == R + \[H(R, A, M)\]A$ with constant-time arithmetic.
///
/// # Errors
/// Returns [`CryptoError::VerificationFailed`] if the equation does not hold.
#[verified_engine::verified]
pub fn ed25519_verify(
    public_key: &Ed25519PublicKey,
    message: &[u8],
    sig: &Ed25519Signature,
) -> Result<(), CryptoError> {
    if !limbs_lt(&sig.s, &ED25519_L) {
        return Err(CryptoError::VerificationFailed {
            reason: "signature scalar >= L",
        });
    }
    let (p_ctx, l_ctx, d) = ed25519_contexts()?;
    let (a_pt, r_pt) = validate_ed25519_verify_inputs(&p_ctx, d, public_key, sig)?;
    let b = EdwardsPoint::from_affine(&p_ctx, ED25519_BX, ED25519_BY);
    let h_raw = l_ctx.from_montgomery(ed25519_challenge(
        &sig.rx, &sig.ry, public_key, message, &l_ctx,
    ));
    let lhs = EdwardsPoint::scalar_mul(&p_ctx, d, &b, &sig.s);
    let rhs = EdwardsPoint::add(
        &p_ctx,
        d,
        &r_pt,
        &EdwardsPoint::scalar_mul(&p_ctx, d, &a_pt, &h_raw),
    );
    let (lx, ly) = lhs
        .to_affine(&p_ctx)
        .ok_or(CryptoError::VerificationFailed {
            reason: "LHS invalid",
        })?;
    let (rx, ry) = rhs
        .to_affine(&p_ctx)
        .ok_or(CryptoError::VerificationFailed {
            reason: "RHS invalid",
        })?;
    let eq_x = MontgomeryLimbs::from_raw(lx).ct_eq(&MontgomeryLimbs::from_raw(rx));
    let eq_y = MontgomeryLimbs::from_raw(ly).ct_eq(&MontgomeryLimbs::from_raw(ry));
    if (eq_x & eq_y) != 1 {
        return Err(CryptoError::VerificationFailed {
            reason: "Ed25519 signature equation failed",
        });
    }
    Ok(())
}
