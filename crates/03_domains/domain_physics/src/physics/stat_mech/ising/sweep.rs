//! Chunked branchless red-black Metropolis sweep helpers for [`super::SpinLattice`].

use math_rng::RngCore;

const TWO_POW_32: f64 = 4_294_967_296.0;
const SWEEP_CHUNK: usize = 32;

#[inline]
#[verified_engine::verified]
pub(super) fn prob_to_u32_threshold(prob: f64) -> u32 {
    if prob <= 0.0 || !prob.is_finite() {
        0
    } else if prob >= 1.0 {
        u32::MAX
    } else {
        (prob * TWO_POW_32) as u32
    }
}

#[inline]
pub(super) fn try_flip_site_4(
    spins: &mut [i8],
    rng: &mut oxidize_core::rng::OxidizeRng,
    lut: &[[u32; 5]; 2],
    idx: usize,
    nbrs: [usize; 4],
) {
    let s = spins[idx];
    let nbr_sum = i32::from(spins[nbrs[0]])
        .wrapping_add(i32::from(spins[nbrs[1]]))
        .wrapping_add(i32::from(spins[nbrs[2]]))
        .wrapping_add(i32::from(spins[nbrs[3]]));
    let sum_idx = ((nbr_sum.wrapping_add(4)) >> 1).clamp(0, 4) as usize;
    let thresh = lut[usize::from(s > 0)][sum_idx];
    if thresh == u32::MAX || (thresh > 0 && rng.next_u32() < thresh) {
        spins[idx] = s.wrapping_neg();
    }
}

#[inline]
fn fill_u32_chunk(
    rng: &mut oxidize_core::rng::OxidizeRng,
    out: &mut [u32; SWEEP_CHUNK],
    len: usize,
) {
    let mut bytes = [0_u8; SWEEP_CHUNK * 4];
    let byte_len = len * 4;
    rng.fill_bytes(&mut bytes[..byte_len]);
    let (chunks, _) = bytes[..byte_len].as_chunks::<4>();
    for (slot, word) in out[..len].iter_mut().zip(chunks.iter()) {
        *slot = u32::from_le_bytes(*word);
    }
}

#[inline]
fn apply_branchless_flips(
    s_buf: &mut [i8; SWEEP_CHUNK],
    thresh_buf: &[u32; SWEEP_CHUNK],
    rand_buf: &[u32; SWEEP_CHUNK],
    len: usize,
) {
    for k in 0..len {
        let thresh = thresh_buf[k];
        let flip = (thresh == u32::MAX) | (rand_buf[k] < thresh);
        let s = s_buf[k];
        s_buf[k] = if flip { s.wrapping_neg() } else { s };
    }
}

#[inline]
fn sweep_interior_chunk(
    spins: &mut [i8],
    rng: &mut oxidize_core::rng::OxidizeRng,
    lut: &[[u32; 5]; 2],
    rows: [usize; 3],
    x0: usize,
    len: usize,
) {
    let [row, up_row, down_row] = rows;
    let mut s_buf = [0_i8; SWEEP_CHUNK];
    let mut thresh_buf = [0_u32; SWEEP_CHUNK];
    let mut rand_buf = [0_u32; SWEEP_CHUNK];
    for k in 0..len {
        let x = x0 + (k << 1);
        let idx = row + x;
        let s = spins[idx];
        let nbr_sum = i32::from(spins[idx - 1])
            .wrapping_add(i32::from(spins[idx + 1]))
            .wrapping_add(i32::from(spins[up_row + x]))
            .wrapping_add(i32::from(spins[down_row + x]));
        let sum_idx = ((nbr_sum.wrapping_add(4)) >> 1).clamp(0, 4) as usize;
        s_buf[k] = s;
        thresh_buf[k] = lut[usize::from(s > 0)][sum_idx];
    }
    fill_u32_chunk(rng, &mut rand_buf, len);
    apply_branchless_flips(&mut s_buf, &thresh_buf, &rand_buf, len);
    for (k, &s_new) in s_buf[..len].iter().enumerate() {
        spins[row + x0 + (k << 1)] = s_new;
    }
}

#[inline]
pub(super) fn sweep_row_unpinned(
    spins: &mut [i8],
    rng: &mut oxidize_core::rng::OxidizeRng,
    lut: &[[u32; 5]; 2],
    rows: [usize; 3],
    w: usize,
    start_x: usize,
) {
    let [row, up_row, down_row] = rows;
    if start_x == 0 {
        try_flip_site_4(
            spins,
            rng,
            lut,
            row,
            [row + w - 1, row + 1, up_row, down_row],
        );
    }
    let first_interior = if start_x == 0 { 2 } else { 1 };
    let mut rem = (w.saturating_sub(first_interior)) >> 1;
    let mut x = first_interior;
    while rem > 0 {
        let len = rem.min(SWEEP_CHUNK);
        sweep_interior_chunk(spins, rng, lut, rows, x, len);
        x += len << 1;
        rem -= len;
    }
    if (w & 1) != start_x {
        let last = w - 1;
        let last_idx = row + last;
        try_flip_site_4(
            spins,
            rng,
            lut,
            last_idx,
            [last_idx - 1, row, up_row + last, down_row + last],
        );
    }
}
