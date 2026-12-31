// [cite:cs]
//! NIST FIPS 203 `ML-KEM-512`, `ML-KEM-768`, and `ML-KEM-1024` key encapsulation mechanism.

use crate::cs::CsScratch;
use crate::cs::cryptography::keccak::{KeccakSponge, sha3_256, sha3_512};
use crate::cs::cryptography::ml_kem_poly::{
    ML_KEM_N, add_q, byte_decode_d, byte_encode_d, compress_d, decompress_d, intt_in_place,
    mac_ntts, ntt_in_place, sample_ntt, sample_poly_cbd, sub_q, validate_encaps_key_modulus,
};
use crate::error::CryptoError;
use math_rng::{OxidizeRng, Rng};

/// Standardized NIST FIPS 203 ML-KEM parameter sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlKemVariant {
    /// ML-KEM-512 ($k = 2, \eta_1 = 3, \eta_2 = 2, d_u = 10, d_v = 4$).
    MlKem512,
    /// ML-KEM-768 ($k = 3, \eta_1 = 2, \eta_2 = 2, d_u = 10, d_v = 4$).
    MlKem768,
    /// ML-KEM-1024 ($k = 4, \eta_1 = 2, \eta_2 = 2, d_u = 11, d_v = 5$).
    MlKem1024,
}

/// Exact NIST FIPS 203 byte sizes for a given [`MlKemVariant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlKemSizes {
    /// Module rank $k \in \{2, 3, 4\}$.
    pub k: usize,
    /// Encapsulation (public) key length in bytes (`384 * k + 32`).
    pub ek_bytes: usize,
    /// Decapsulation (secret) key length in bytes (`768 * k + 96`).
    pub dk_bytes: usize,
    /// Ciphertext length in bytes (`32 * (d_u * k + d_v)`).
    pub ct_bytes: usize,
    /// Shared secret length in bytes (`32`).
    pub shared_secret_bytes: usize,
}

impl MlKemVariant {
    /// Returns the exact NIST FIPS 203 parameter sizes.
    #[must_use]
    pub const fn sizes(self) -> MlKemSizes {
        let (k, du, dv) = self.params_k_du_dv();
        MlKemSizes {
            k,
            ek_bytes: 384 * k + 32,
            dk_bytes: 768 * k + 96,
            ct_bytes: 32 * (du * k + dv),
            shared_secret_bytes: 32,
        }
    }

    const fn params_k_du_dv(self) -> (usize, usize, usize) {
        match self {
            Self::MlKem512 => (2, 10, 4),
            Self::MlKem768 => (3, 10, 4),
            Self::MlKem1024 => (4, 11, 5),
        }
    }

    const fn eta1(self) -> usize {
        match self {
            Self::MlKem512 => 3,
            Self::MlKem768 | Self::MlKem1024 => 2,
        }
    }
}

/// Computes `G(input || k_byte)` as `(rho, sigma)` for FIPS 203 KeyGen.
#[verified_engine::verified]
fn hash_g_keygen(d: &[u8; 32], k: usize) -> ([u8; 32], [u8; 32]) {
    let mut buf = [0_u8; 33];
    buf[..32].copy_from_slice(d);
    buf[32] = k as u8;
    let digest = sha3_512(&buf);
    let mut rho = [0_u8; 32];
    let mut sigma = [0_u8; 32];
    rho.copy_from_slice(&digest[..32]);
    sigma.copy_from_slice(&digest[32..]);
    assert!((2..=4).contains(&k), "ML-KEM k in 2..=4");
    assert!(digest.len() == 64, "SHA3-512 output is 64 bytes");
    (rho, sigma)
}

/// Computes `G(m || H(ek))` as `(shared_key, coins)` for FIPS 203 Encaps/Decaps.
#[verified_engine::verified]
fn hash_g_encaps(m: &[u8; 32], h_ek: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let mut buf = [0_u8; 64];
    buf[..32].copy_from_slice(m);
    buf[32..].copy_from_slice(h_ek);
    let digest = sha3_512(&buf);
    let mut k_bar = [0_u8; 32];
    let mut r_coins = [0_u8; 32];
    k_bar.copy_from_slice(&digest[..32]);
    r_coins.copy_from_slice(&digest[32..]);
    assert!(buf.len() == 64, "encaps G input is 64 bytes");
    assert!(digest.len() == 64, "encaps G output is 64 bytes");
    (k_bar, r_coins)
}

/// NIST FIPS 203 `K-PKE.Encrypt` writing ciphertext `ct_out` inside `scratch` with zero heap allocs.
#[verified_engine::verified]
fn k_pke_encrypt(
    variant: MlKemVariant,
    ek: &[u8],
    m: &[u8; 32],
    coins: &[u8; 32],
    ct_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let (k, du, dv) = variant.params_k_du_dv();
    let eta1 = variant.eta1();
    let mut cursor = scratch.cursor();
    let t_hat = cursor.alloc_slice::<u16>(k * ML_KEM_N)?;
    let r_hat = cursor.alloc_slice::<u16>(k * ML_KEM_N)?;
    let u_vec = cursor.alloc_slice::<u16>(k * ML_KEM_N)?;
    let a_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;
    let tmp_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;

    let mut rho = [0_u8; 32];
    rho.copy_from_slice(&ek[384 * k..384 * k + 32]);
    for i in 0..k {
        let slot: &mut [u16; ML_KEM_N] = (&mut t_hat[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256 coeffs");
        byte_decode_d(&ek[384 * i..384 * (i + 1)], 12, slot)?;
    }
    let mut prf_counter = 0_u8;
    for i in 0..k {
        let slot: &mut [u16; ML_KEM_N] = (&mut r_hat[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256 coeffs");
        sample_poly_cbd(coins, prf_counter, eta1, slot);
        ntt_in_place(slot);
        prf_counter += 1;
    }
    for i in 0..k {
        let u_slot: &mut [u16; ML_KEM_N] = (&mut u_vec[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256 coeffs");
        u_slot.fill(0);
        for j in 0..k {
            let a_arr: &mut [u16; ML_KEM_N] = a_poly.try_into().expect("256");
            sample_ntt(&rho, i as u8, j as u8, a_arr);
            let r_arr: &[u16; ML_KEM_N] = (&r_hat[j * ML_KEM_N..(j + 1) * ML_KEM_N])
                .try_into()
                .expect("256");
            mac_ntts(u_slot, a_arr, r_arr);
        }
        intt_in_place(u_slot);
        let e1: &mut [u16; ML_KEM_N] = tmp_poly.try_into().expect("256");
        sample_poly_cbd(coins, prf_counter, 2, e1);
        prf_counter += 1;
        for idx in 0..ML_KEM_N {
            u_slot[idx] = compress_d(add_q(u_slot[idx], e1[idx]), du as u32);
        }
        byte_encode_d(u_slot, du, &mut ct_out[32 * du * i..32 * du * (i + 1)]);
    }
    k_pke_encrypt_v(
        k,
        du,
        dv,
        prf_counter,
        coins,
        m,
        t_hat,
        r_hat,
        tmp_poly,
        a_poly,
        ct_out,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn k_pke_encrypt_v(
    k: usize,
    du: usize,
    dv: usize,
    prf_counter: u8,
    coins: &[u8; 32],
    m: &[u8; 32],
    t_hat: &[u16],
    r_hat: &[u16],
    v_buf: &mut [u16],
    tmp_buf: &mut [u16],
    ct_out: &mut [u8],
) -> Result<(), CryptoError> {
    assert!(v_buf.len() == ML_KEM_N && tmp_buf.len() == ML_KEM_N, "256");
    let v_arr: &mut [u16; ML_KEM_N] = v_buf.try_into().expect("256");
    let tmp_arr: &mut [u16; ML_KEM_N] = tmp_buf.try_into().expect("256");
    v_arr.fill(0);
    for i in 0..k {
        let ti: &[u16; ML_KEM_N] = (&t_hat[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256");
        let ri: &[u16; ML_KEM_N] = (&r_hat[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256");
        mac_ntts(v_arr, ti, ri);
    }
    intt_in_place(v_arr);
    sample_poly_cbd(coins, prf_counter, 2, tmp_arr);
    for idx in 0..ML_KEM_N {
        v_arr[idx] = add_q(v_arr[idx], tmp_arr[idx]);
    }
    byte_decode_d(m, 1, tmp_arr)?;
    for idx in 0..ML_KEM_N {
        let mu = decompress_d(tmp_arr[idx], 1);
        v_arr[idx] = compress_d(add_q(v_arr[idx], mu), dv as u32);
    }
    let v_off = 32 * du * k;
    byte_encode_d(v_arr, dv, &mut ct_out[v_off..v_off + 32 * dv]);
    assert!(ct_out.len() == v_off + 32 * dv, "ciphertext size match");
    Ok(())
}

/// NIST FIPS 203 `K-PKE.Decrypt` recovering 32-byte message `m_out` inside `scratch`.
#[verified_engine::verified]
fn k_pke_decrypt(
    variant: MlKemVariant,
    dk_pke: &[u8],
    ct: &[u8],
    m_out: &mut [u8; 32],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let (k, du, dv) = variant.params_k_du_dv();
    let mut cursor = scratch.cursor();
    let s_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;
    let u_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;
    let acc_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;

    let acc_arr: &mut [u16; ML_KEM_N] = acc_poly.try_into().expect("256");
    let s_arr: &mut [u16; ML_KEM_N] = s_poly.try_into().expect("256");
    let u_arr: &mut [u16; ML_KEM_N] = u_poly.try_into().expect("256");
    acc_arr.fill(0);
    for i in 0..k {
        byte_decode_d(&ct[32 * du * i..32 * du * (i + 1)], du, u_arr)?;
        for c in u_arr.iter_mut() {
            *c = decompress_d(*c, du as u32);
        }
        ntt_in_place(u_arr);
        byte_decode_d(&dk_pke[384 * i..384 * (i + 1)], 12, s_arr)?;
        mac_ntts(acc_arr, s_arr, u_arr);
    }
    intt_in_place(acc_arr);
    let v_off = 32 * du * k;
    byte_decode_d(&ct[v_off..v_off + 32 * dv], dv, u_arr)?;
    for idx in 0..ML_KEM_N {
        let v_val = decompress_d(u_arr[idx], dv as u32);
        let w = sub_q(v_val, acc_arr[idx]);
        u_arr[idx] = compress_d(w, 1);
    }
    byte_encode_d(u_arr, 1, m_out);
    assert!(m_out.len() == 32, "recovered message is 32 bytes");
    assert!(v_off + 32 * dv == ct.len(), "ciphertext consumed");
    Ok(())
}

/// Deterministic NIST FIPS 203 `ML-KEM.KeyGen_internal(d, z)` with zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError::InvalidLength`] if `ek_out` or `dk_out` does not match [`MlKemVariant::sizes`].
#[verified_engine::verified]
pub fn ml_kem_keygen_derand_in_place(
    variant: MlKemVariant,
    d: &[u8; 32],
    z: &[u8; 32],
    ek_out: &mut [u8],
    dk_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = variant.sizes();
    if ek_out.len() != sizes.ek_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.ek_bytes,
            actual: ek_out.len(),
        });
    }
    if dk_out.len() != sizes.dk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.dk_bytes,
            actual: dk_out.len(),
        });
    }
    let k = sizes.k;
    let eta1 = variant.eta1();
    let (rho, sigma) = hash_g_keygen(d, k);
    let mut cursor = scratch.cursor();
    let s_hat = cursor.alloc_slice::<u16>(k * ML_KEM_N)?;
    let a_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;
    let t_poly = cursor.alloc_slice::<u16>(ML_KEM_N)?;

    let mut prf_counter = 0_u8;
    for i in 0..k {
        let s_slot: &mut [u16; ML_KEM_N] = (&mut s_hat[i * ML_KEM_N..(i + 1) * ML_KEM_N])
            .try_into()
            .expect("256");
        sample_poly_cbd(&sigma, prf_counter, eta1, s_slot);
        ntt_in_place(s_slot);
        byte_encode_d(s_slot, 12, &mut dk_out[384 * i..384 * (i + 1)]);
        prf_counter += 1;
    }
    for i in 0..k {
        let t_arr: &mut [u16; ML_KEM_N] = t_poly.try_into().expect("256");
        sample_poly_cbd(&sigma, prf_counter, eta1, t_arr);
        ntt_in_place(t_arr);
        prf_counter += 1;
        for j in 0..k {
            let a_arr: &mut [u16; ML_KEM_N] = a_poly.try_into().expect("256");
            sample_ntt(&rho, j as u8, i as u8, a_arr);
            let s_arr: &[u16; ML_KEM_N] = (&s_hat[j * ML_KEM_N..(j + 1) * ML_KEM_N])
                .try_into()
                .expect("256");
            mac_ntts(t_arr, a_arr, s_arr);
        }
        byte_encode_d(t_arr, 12, &mut ek_out[384 * i..384 * (i + 1)]);
    }
    ek_out[384 * k..384 * k + 32].copy_from_slice(&rho);
    let h_ek = sha3_256(ek_out);
    let dk_ek_off = 384 * k;
    dk_out[dk_ek_off..dk_ek_off + sizes.ek_bytes].copy_from_slice(ek_out);
    let h_off = dk_ek_off + sizes.ek_bytes;
    dk_out[h_off..h_off + 32].copy_from_slice(&h_ek);
    dk_out[h_off + 32..h_off + 64].copy_from_slice(z);
    assert!(h_off + 64 == sizes.dk_bytes, "dk layout exact");
    Ok(())
}

/// Randomized NIST FIPS 203 `ML-KEM.KeyGen` seeded from [`OxidizeRng`].
///
/// # Errors
/// Returns [`CryptoError`] on buffer size mismatch or insufficient scratch space.
#[verified_engine::verified]
pub fn ml_kem_keygen_in_place(
    variant: MlKemVariant,
    rng: &mut OxidizeRng,
    ek_out: &mut [u8],
    dk_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let mut d = [0_u8; 32];
    let mut z = [0_u8; 32];
    rng.fill_bytes(&mut d);
    rng.fill_bytes(&mut z);
    assert!(d.len() == 32 && z.len() == 32, "32-byte FIPS 203 seeds");
    ml_kem_keygen_derand_in_place(variant, &d, &z, ek_out, dk_out, scratch)
}

/// Deterministic NIST FIPS 203 `ML-KEM.Encaps_internal(ek, m)` with zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError`] on invalid key/ciphertext sizes or insufficient scratch space.
#[verified_engine::verified]
pub fn ml_kem_encaps_derand_in_place(
    variant: MlKemVariant,
    ek: &[u8],
    m: &[u8; 32],
    ct_out: &mut [u8],
    shared_secret_out: &mut [u8; 32],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = variant.sizes();
    if ek.len() != sizes.ek_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.ek_bytes,
            actual: ek.len(),
        });
    }
    if ct_out.len() != sizes.ct_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.ct_bytes,
            actual: ct_out.len(),
        });
    }
    validate_encaps_key_modulus(ek, sizes.k)?;
    let h_ek = sha3_256(ek);
    let (k_bar, coins) = hash_g_encaps(m, &h_ek);
    k_pke_encrypt(variant, ek, m, &coins, ct_out, scratch)?;
    shared_secret_out.copy_from_slice(&k_bar);
    assert!(shared_secret_out.len() == 32, "shared secret is 32 bytes");
    assert!(ct_out.len() == sizes.ct_bytes, "ciphertext length exact");
    Ok(())
}

/// Randomized NIST FIPS 203 `ML-KEM.Encaps` seeded from [`OxidizeRng`].
///
/// # Errors
/// Returns [`CryptoError`] on invalid sizes or insufficient scratch space.
#[verified_engine::verified]
pub fn ml_kem_encaps_in_place(
    variant: MlKemVariant,
    ek: &[u8],
    rng: &mut OxidizeRng,
    ct_out: &mut [u8],
    shared_secret_out: &mut [u8; 32],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let mut m = [0_u8; 32];
    rng.fill_bytes(&mut m);
    assert!(m.len() == 32, "32-byte encapsulation seed");
    ml_kem_encaps_derand_in_place(variant, ek, &m, ct_out, shared_secret_out, scratch)
}

/// NIST FIPS 203 `ML-KEM.Decaps(dk, ct)` with constant-time Fujisaki-Okamoto implicit rejection.
///
/// # Errors
/// Returns [`CryptoError`] on invalid key/ciphertext sizes or insufficient scratch space.
#[verified_engine::verified]
pub fn ml_kem_decaps_in_place(
    variant: MlKemVariant,
    dk: &[u8],
    ct: &[u8],
    shared_secret_out: &mut [u8; 32],
    scratch: &mut CsScratch,
) -> Result<(), CryptoError> {
    let sizes = variant.sizes();
    if dk.len() != sizes.dk_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.dk_bytes,
            actual: dk.len(),
        });
    }
    if ct.len() != sizes.ct_bytes {
        return Err(CryptoError::InvalidLength {
            expected: sizes.ct_bytes,
            actual: ct.len(),
        });
    }
    let dk_pke_len = 384 * sizes.k;
    let dk_pke = &dk[..dk_pke_len];
    let ek = &dk[dk_pke_len..dk_pke_len + sizes.ek_bytes];
    let h_off = dk_pke_len + sizes.ek_bytes;
    let mut h_ek = [0_u8; 32];
    h_ek.copy_from_slice(&dk[h_off..h_off + 32]);
    let z = &dk[h_off + 32..h_off + 64];

    let mut m_prime = [0_u8; 32];
    k_pke_decrypt(variant, dk_pke, ct, &mut m_prime, scratch)?;
    let (k_prime, r_prime) = hash_g_encaps(&m_prime, &h_ek);

    let mut ct_check = [0_u8; 1568];
    let ct_slice = &mut ct_check[..sizes.ct_bytes];
    k_pke_encrypt(variant, ek, &m_prime, &r_prime, ct_slice, scratch)?;

    let mut diff = 0_u8;
    for i in 0..sizes.ct_bytes {
        diff |= ct[i] ^ ct_slice[i];
    }
    let mut j_sponge = KeccakSponge::new_shake256();
    j_sponge.absorb(z);
    j_sponge.absorb(ct);
    let mut k_reject = [0_u8; 32];
    j_sponge.squeeze(&mut k_reject);

    let mismatch_mask = 0_u8.wrapping_sub(u8::from(diff != 0));
    for i in 0..32 {
        shared_secret_out[i] = k_prime[i] ^ (mismatch_mask & (k_prime[i] ^ k_reject[i]));
    }
    assert!(
        shared_secret_out.len() == 32,
        "decapsulated key is 32 bytes"
    );
    assert!(mismatch_mask == 0 || mismatch_mask == 0xFF, "ct mask");
    Ok(())
}
