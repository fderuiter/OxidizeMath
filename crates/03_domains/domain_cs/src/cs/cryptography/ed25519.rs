// [cite:cs]
//! Thin RFC 8032 `EdDSA` (Ed25519) adapters delegating to Tier 0 `oxidize_ed25519`.

use crate::error::CryptoError;

/// Canonical 32-byte RFC 8032 compressed Ed25519 public key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ed25519PublicKey {
    /// Compressed twisted Edwards curve point encoding $A \in \{0, 1\}^{256}$.
    pub bytes: [u8; 32],
}

/// Canonical 64-byte RFC 8032 Ed25519 signature `(R || S)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ed25519Signature {
    /// Concatenated 32-byte commitment point $R$ and 32-byte little-endian scalar $S < L$.
    pub bytes: [u8; 64],
}

/// Derives the RFC 8032 Ed25519 public key from a 32-byte secret `seed` via constant-time
/// Tier 0 `oxidize_ed25519`.
///
/// # Errors
/// Infallible for 32-byte RFC 8032 seeds; returns `Result` for uniform `domain_cs` ergonomics.
#[verified_engine::verified]
pub fn ed25519_public_key(seed: &[u8; 32]) -> Result<Ed25519PublicKey, CryptoError> {
    let bytes = oxidize_ed25519::ed25519_public_key(seed);
    assert!(bytes.len() == 32, "RFC 8032 public key is 32 bytes");
    Ok(Ed25519PublicKey { bytes })
}

/// Produces a deterministic RFC 8032 Ed25519 signature over `message` using a 32-byte secret
/// `seed` via constant-time Tier 0 `oxidize_ed25519`.
///
/// # Errors
/// Infallible for 32-byte RFC 8032 seeds; returns `Result` for uniform `domain_cs` ergonomics.
#[verified_engine::verified]
pub fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> Result<Ed25519Signature, CryptoError> {
    let bytes = oxidize_ed25519::ed25519_sign(seed, message);
    assert!(bytes.len() == 64, "RFC 8032 signature is 64 bytes");
    Ok(Ed25519Signature { bytes })
}

/// Verifies an RFC 8032 Ed25519 signature via constant-time Tier 0 `oxidize_ed25519`, rejecting
/// non-canonical encodings, off-curve points, small-order torsion public keys, and $S \ge L$.
///
/// # Errors
/// Returns [`CryptoError::VerificationFailed`] if the public key, signature encoding, or
/// verification equation is invalid.
#[verified_engine::verified]
pub fn ed25519_verify(
    public_key: &Ed25519PublicKey,
    message: &[u8],
    sig: &Ed25519Signature,
) -> Result<(), CryptoError> {
    assert!(
        public_key.bytes.len() == 32,
        "RFC 8032 public key is 32 bytes"
    );
    assert!(sig.bytes.len() == 64, "RFC 8032 signature is 64 bytes");
    if !oxidize_ed25519::ed25519_verify(&public_key.bytes, message, &sig.bytes) {
        return Err(CryptoError::VerificationFailed {
            reason: "RFC 8032 Ed25519 signature verification failed",
        });
    }
    Ok(())
}
