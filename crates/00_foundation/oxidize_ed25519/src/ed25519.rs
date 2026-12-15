//! RFC 8032 Ed25519 key derivation, deterministic signing, and fail-closed verification.

use crate::point::ExtPoint;
use crate::scalar::{
    L_BYTES, clamp_scalar, ct_eq_bytes_32, ct_lt_le_32, reduce_mod_l, scalar_muladd_mod_l,
};
use crate::sha512::sha512_slices;
use crate::zeroize::SecretBytes;

/// Derives the 32-byte RFC 8032 Ed25519 public key from a 32-byte secret `seed`.
#[must_use]
pub fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let digest = SecretBytes::new(sha512_slices(&[seed]));
    let scalar = SecretBytes::new(clamp_scalar(&digest.as_bytes()[..32]));
    ExtPoint::basepoint().scalar_mul(scalar.as_bytes()).encode()
}

/// Produces a deterministic 64-byte RFC 8032 Ed25519 signature over `message` using `seed`.
///
/// ```rust
/// use oxidize_ed25519::{ed25519_public_key, ed25519_sign, ed25519_verify};
///
/// let seed = [0x42u8; 32];
/// let pk = ed25519_public_key(&seed);
/// let sig = ed25519_sign(&seed, b"hello");
/// assert!(ed25519_verify(&pk, b"hello", &sig));
/// ```
#[must_use]
pub fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let digest = SecretBytes::new(sha512_slices(&[seed]));
    let a_scalar = SecretBytes::new(clamp_scalar(&digest.as_bytes()[..32]));
    let prefix = &digest.as_bytes()[32..64];
    let public_key = ExtPoint::basepoint()
        .scalar_mul(a_scalar.as_bytes())
        .encode();

    let r_hash = SecretBytes::new(sha512_slices(&[prefix, message]));
    let r_scalar = SecretBytes::new(reduce_mod_l(r_hash.as_bytes()));
    let r_encoded = ExtPoint::basepoint()
        .scalar_mul(r_scalar.as_bytes())
        .encode();

    let k_hash = sha512_slices(&[&r_encoded, &public_key, message]);
    let k_scalar = reduce_mod_l(&k_hash);
    let s_scalar = scalar_muladd_mod_l(&k_scalar, a_scalar.as_bytes(), r_scalar.as_bytes());

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_encoded);
    sig[32..64].copy_from_slice(&s_scalar);
    sig
}

/// Verifies an RFC 8032 Ed25519 `signature` over `message` against `public_key`.
///
/// Rejects non-canonical encodings, off-curve points, all 8 small-order torsion public keys
/// (including the identity point), and non-canonical scalars `S >= L`.
#[must_use]
pub fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let Some(a_point) = ExtPoint::decode(public_key) else {
        return false;
    };
    if a_point.is_small_order() {
        return false;
    }
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    let Some(r_point) = ExtPoint::decode(&r_bytes) else {
        return false;
    };
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&signature[32..64]);
    if ct_lt_le_32(&s_bytes, &L_BYTES) == 0 {
        return false;
    }

    let k_hash = sha512_slices(&[&r_bytes, public_key, message]);
    let k_scalar = reduce_mod_l(&k_hash);

    let lhs = ExtPoint::basepoint().scalar_mul(&s_bytes).encode();
    let rhs = r_point.add(a_point.scalar_mul(&k_scalar)).encode();
    ct_eq_bytes_32(&lhs, &rhs) == 1
}
