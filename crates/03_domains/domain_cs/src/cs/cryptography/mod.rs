// [cite:cs]
//! Post-quantum cryptography (`ML-KEM`, `ML-DSA`), constant-time `ECDSA`/`EdDSA`, and bilinear pairings.

mod ct_ops;
mod ed25519;
/// Zero-allocation FIPS 202 `Keccak-f[1600]` sponge (`SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256`).
pub mod keccak;
/// NIST FIPS 204 `ML-DSA-44/65/87` lattice-based digital signatures over $q = 8{,}380{,}417$.
pub mod ml_dsa;
mod ml_dsa_poly;
/// NIST FIPS 203 `ML-KEM-512/768/1024` module-LWE key encapsulation mechanism.
pub mod ml_kem;
mod ml_kem_poly;
/// Bilinear Tate pairings over $\mathbb{F}_{p^2}$ with Miller's algorithm and final exponentiation.
pub mod pairings;
/// Constant-time 256-bit `ECDSA` (P-256) and `EdDSA` (Ed25519) signatures.
pub mod signatures;

pub use keccak::{KeccakSponge, sha3_256, sha3_512, shake128, shake256};
pub use ml_dsa::{
    MlDsaKeySizes, MlDsaSecurityLevel, ml_dsa_keygen_in_place, ml_dsa_sign_in_place,
    ml_dsa_verify_in_place,
};
pub use ml_kem::{
    MlKemSizes, MlKemVariant, ml_kem_decaps_in_place, ml_kem_encaps_derand_in_place,
    ml_kem_encaps_in_place, ml_kem_keygen_derand_in_place, ml_kem_keygen_in_place,
};
pub use pairings::{
    BilinearPairingCurve, Fp2Element, PairingPoint, tate_pairing, tate_pairing_with_distortion,
};
pub use signatures::{
    EcdsaP256PublicKey, EcdsaP256Signature, Ed25519PublicKey, Ed25519Signature,
    ecdsa_p256_public_key, ecdsa_p256_sign, ecdsa_p256_verify, ed25519_public_key, ed25519_sign,
    ed25519_verify,
};
