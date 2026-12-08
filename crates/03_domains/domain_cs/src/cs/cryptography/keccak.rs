// [cite:cs]
//! Zero-allocation FIPS 202 `Keccak-f[1600]` sponge (`SHA3-256`, `SHA3-512`, `SHAKE128`, `SHAKE256`).

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAK_ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Executes the 24-round `Keccak-f[1600]` permutation in place on a 25-lane state.
#[verified_engine::verified]
pub fn keccak_f1600(state: &mut [u64; 25]) {
    debug_assert!(state.len() == 25, "`Keccak-f[1600]` requires 25 lanes");
    for &rc in &KECCAK_RC {
        let mut c = [0_u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                state[x + 5 * y] ^= d;
            }
        }
        let mut cur = state[1];
        for i in 0..24 {
            let j = KECCAK_PI[i];
            let tmp = state[j];
            state[j] = cur.rotate_left(KECCAK_ROT[i]);
            cur = tmp;
        }
        for y in 0..5 {
            let base = 5 * y;
            let row = [
                state[base],
                state[base + 1],
                state[base + 2],
                state[base + 3],
                state[base + 4],
            ];
            for x in 0..5 {
                state[base + x] = row[x] ^ ((!row[(x + 1) % 5]) & row[(x + 2) % 5]);
            }
        }
        state[0] ^= rc;
    }
    debug_assert!(KECCAK_RC.len() == 24, "24 Keccak rounds completed");
}

/// Stack-allocated Keccak sponge supporting incremental absorb and squeeze with zero heap allocation.
#[derive(Clone, Debug)]
pub struct KeccakSponge {
    state: [u64; 25],
    rate: usize,
    offset: usize,
    domain: u8,
    finalized: bool,
}

impl KeccakSponge {
    /// Creates a new SHAKE128 sponge (rate = 168 bytes, domain separator `0x1F`).
    #[must_use]
    pub const fn new_shake128() -> Self {
        Self {
            state: [0; 25],
            rate: 168,
            offset: 0,
            domain: 0x1F,
            finalized: false,
        }
    }

    /// Creates a new SHAKE256 sponge (rate = 136 bytes, domain separator `0x1F`).
    #[must_use]
    pub const fn new_shake256() -> Self {
        Self {
            state: [0; 25],
            rate: 136,
            offset: 0,
            domain: 0x1F,
            finalized: false,
        }
    }

    /// Creates a new SHA3-256 sponge (rate = 136 bytes, domain separator `0x06`).
    #[must_use]
    pub const fn new_sha3_256() -> Self {
        Self {
            state: [0; 25],
            rate: 136,
            offset: 0,
            domain: 0x06,
            finalized: false,
        }
    }

    /// Creates a new SHA3-512 sponge (rate = 72 bytes, domain separator `0x06`).
    #[must_use]
    pub const fn new_sha3_512() -> Self {
        Self {
            state: [0; 25],
            rate: 72,
            offset: 0,
            domain: 0x06,
            finalized: false,
        }
    }

    /// Absorbs `data` bytes into the sponge state.
    #[verified_engine::verified]
    pub fn absorb(&mut self, data: &[u8]) {
        debug_assert!(!self.finalized, "cannot absorb after sponge finalization");
        debug_assert!(self.rate <= 200 && self.offset < self.rate, "valid rate");
        for &byte in data {
            let lane = self.offset / 8;
            let shift = (self.offset % 8) * 8;
            self.state[lane] ^= u64::from(byte) << shift;
            self.offset += 1;
            if self.offset == self.rate {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
        }
    }

    /// Applies domain-separation padding and transitions the sponge to squeeze mode.
    #[verified_engine::verified]
    pub fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        debug_assert!(self.offset < self.rate && self.rate <= 200, "valid offset");
        let lane = self.offset / 8;
        let shift = (self.offset % 8) * 8;
        self.state[lane] ^= u64::from(self.domain) << shift;
        let last = self.rate - 1;
        self.state[last / 8] ^= 0x80_u64 << ((last % 8) * 8);
        keccak_f1600(&mut self.state);
        self.offset = 0;
        self.finalized = true;
        debug_assert!(self.finalized, "sponge must be finalized");
    }

    /// Squeezes `out.len()` bytes from the finalized sponge.
    #[verified_engine::verified]
    pub fn squeeze(&mut self, out: &mut [u8]) {
        if !self.finalized {
            self.finalize();
        }
        debug_assert!(
            self.finalized && self.rate <= 200,
            "sponge ready to squeeze"
        );
        for slot in out.iter_mut() {
            if self.offset == self.rate {
                keccak_f1600(&mut self.state);
                self.offset = 0;
            }
            let lane = self.offset / 8;
            let shift = (self.offset % 8) * 8;
            *slot = (self.state[lane] >> shift) as u8;
            self.offset += 1;
        }
    }
}

/// Computes the 32-byte `SHA3-256` digest of `data` without heap allocation.
#[must_use]
#[verified_engine::verified]
pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let mut sponge = KeccakSponge::new_sha3_256();
    sponge.absorb(data);
    let mut out = [0_u8; 32];
    sponge.squeeze(&mut out);
    debug_assert!(out.len() == 32, "SHA3-256 produces 32 bytes");
    debug_assert!(sponge.finalized, "sponge finalized");
    out
}

/// Computes the 64-byte `SHA3-512` digest of `data` without heap allocation.
#[must_use]
#[verified_engine::verified]
pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    let mut sponge = KeccakSponge::new_sha3_512();
    sponge.absorb(data);
    let mut out = [0_u8; 64];
    sponge.squeeze(&mut out);
    debug_assert!(out.len() == 64, "SHA3-512 produces 64 bytes");
    debug_assert!(sponge.finalized, "sponge finalized");
    out
}

/// Computes `out.len()` bytes of `SHAKE128` XOF output for `data`.
#[verified_engine::verified]
pub fn shake128(data: &[u8], out: &mut [u8]) {
    let mut sponge = KeccakSponge::new_shake128();
    sponge.absorb(data);
    sponge.squeeze(out);
    debug_assert!(sponge.finalized, "SHAKE128 sponge finalized");
    debug_assert!(sponge.rate == 168, "SHAKE128 rate is 168");
}

/// Computes `out.len()` bytes of `SHAKE256` XOF output for `data`.
#[verified_engine::verified]
pub fn shake256(data: &[u8], out: &mut [u8]) {
    let mut sponge = KeccakSponge::new_shake256();
    sponge.absorb(data);
    sponge.squeeze(out);
    debug_assert!(sponge.finalized, "SHAKE256 sponge finalized");
    debug_assert!(sponge.rate == 136, "SHAKE256 rate is 136");
}
