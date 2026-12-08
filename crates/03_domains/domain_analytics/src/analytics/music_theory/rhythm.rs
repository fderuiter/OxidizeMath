//! Bjorklund Euclidean rhythm generator with zero heap allocations.

use crate::error::MusicTheoryError;
use math_memory::{OwnedByteArena, SolverWorkspace};
use verified_engine::verified;

/// Generates the Bjorklund Euclidean rhythm $E(k, n)$ into `out`, distributing
/// `pulses` ($k$) onsets as evenly as possible across `steps` ($n$) beats.
///
/// # Mathematical Formulation
///
/// Starting from $k$ sequences `[1]` and $n - k$ sequences `[0]`, Bjorklund's
/// algorithm repeatedly appends remainder sequences to prefix sequences in
/// lockstep with Euclid's algorithm until at most one remainder remains, then
/// concatenates the resulting bit patterns. For example:
/// - $E(5, 8) = [1, 0, 1, 1, 0, 1, 1, 0]$ (Cuban tresillo / cinquillo)
/// - $E(5, 16) = [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0]$ (Bossa-nova necklace)
///
/// # Complexity & Allocation
///
/// $O(n^2)$ worst-case time using caller [`OwnedByteArena`] scratch storage and
/// zero heap allocations.
///
/// # Errors
///
/// Returns [`MusicTheoryError::InvalidEuclideanRhythm`] when `steps == 0` or
/// `pulses > steps`, [`MusicTheoryError::DimensionMismatch`] when
/// `out.len() != steps`, or [`MusicTheoryError::Arena`] if `arena` lacks
/// scratch capacity.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::bjorklund_rhythm_into;
/// use math_memory::OwnedByteArena;
///
/// let mut arena = OwnedByteArena::with_capacity(4096);
/// let mut out = [false; 8];
/// bjorklund_rhythm_into(5, 8, &mut arena, &mut out).unwrap();
/// assert_eq!(out, [true, false, true, true, false, true, true, false]);
/// ```
#[verified]
pub fn bjorklund_rhythm_into(
    pulses: usize,
    steps: usize,
    arena: &mut OwnedByteArena,
    out: &mut [bool],
) -> Result<(), MusicTheoryError> {
    if steps == 0 || pulses > steps {
        return Err(MusicTheoryError::InvalidEuclideanRhythm { pulses, steps });
    }
    if out.len() != steps {
        return Err(MusicTheoryError::DimensionMismatch {
            expected: steps,
            actual: out.len(),
        });
    }
    if pulses == 0 {
        out.fill(false);
        return Ok(());
    }
    if pulses == steps {
        out.fill(true);
        return Ok(());
    }

    run_bjorklund(pulses, steps, arena, out)?;
    assert_eq!(out.iter().filter(|&&b| b).count(), pulses);
    Ok(())
}

fn run_bjorklund(
    pulses: usize,
    steps: usize,
    arena: &mut OwnedByteArena,
    out: &mut [bool],
) -> Result<(), MusicTheoryError> {
    arena.reset();
    let mut scope = arena.cursor();
    let buf_a = scope.alloc_slice::<u8>(steps)?;
    let buf_b = scope.alloc_slice::<u8>(steps)?;
    let lens_a = scope.alloc_slice::<usize>(steps)?;
    let lens_b = scope.alloc_slice::<usize>(steps)?;

    for (i, slot) in buf_a.iter_mut().enumerate() {
        *slot = u8::from(i < pulses);
    }
    lens_a.fill(1);

    let mut head_count = pulses;
    let mut rem_count = steps - pulses;
    let mut cur_bits = buf_a;
    let mut nxt_bits = buf_b;
    let mut cur_lens = lens_a;
    let mut nxt_lens = lens_b;

    while rem_count > 1 {
        let pairs = head_count.min(rem_count);
        merge_bjorklund_round(
            cur_bits, cur_lens, head_count, rem_count, pairs, nxt_bits, nxt_lens,
        );
        let leftover_heads = head_count - pairs;
        let leftover_rems = rem_count - pairs;
        head_count = pairs;
        rem_count = if leftover_heads > 0 {
            leftover_heads
        } else {
            leftover_rems
        };
        core::mem::swap(&mut cur_bits, &mut nxt_bits);
        core::mem::swap(&mut cur_lens, &mut nxt_lens);
    }

    for (dst, &b) in out.iter_mut().zip(cur_bits.iter()) {
        *dst = b != 0;
    }
    Ok(())
}

fn merge_bjorklund_round(
    src_bits: &[u8],
    src_lens: &[usize],
    head_count: usize,
    rem_count: usize,
    pairs: usize,
    dst_bits: &mut [u8],
    dst_lens: &mut [usize],
) {
    let mut head_off = 0usize;
    let mut rem_off = 0usize;
    for &l in &src_lens[..head_count] {
        rem_off += l;
    }
    let mut out_off = 0usize;
    let mut out_groups = 0usize;

    // Pair each of the first `pairs` heads with a remainder.
    for i in 0..pairs {
        let hl = src_lens[i];
        let rl = src_lens[head_count + i];
        dst_bits[out_off..out_off + hl].copy_from_slice(&src_bits[head_off..head_off + hl]);
        out_off += hl;
        head_off += hl;
        dst_bits[out_off..out_off + rl].copy_from_slice(&src_bits[rem_off..rem_off + rl]);
        out_off += rl;
        rem_off += rl;
        dst_lens[out_groups] = hl + rl;
        out_groups += 1;
    }

    // Copy any unpaired heads.
    for &hl in &src_lens[pairs..head_count] {
        dst_bits[out_off..out_off + hl].copy_from_slice(&src_bits[head_off..head_off + hl]);
        out_off += hl;
        head_off += hl;
        dst_lens[out_groups] = hl;
        out_groups += 1;
    }

    // Copy any unpaired remainders.
    for &rl in &src_lens[head_count + pairs..head_count + rem_count] {
        dst_bits[out_off..out_off + rl].copy_from_slice(&src_bits[rem_off..rem_off + rl]);
        out_off += rl;
        rem_off += rl;
        dst_lens[out_groups] = rl;
        out_groups += 1;
    }
}
