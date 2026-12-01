//! Zero-allocation runtime and misalignment/diagnostic verification tests for `math_memory`.

use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};
use math_memory::{
    AlignedBytes, ArenaError, ArenaLayout, BitSlice, ByteArena, ByteCursor, FlagSlice,
    MAX_ARENA_ALIGN, OwnedByteArena, RawByteCursor, SolverWorkspace,
};
use num_complex::Complex;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOC: VerifiedAllocator = VerifiedAllocator;

struct CodeCapture {
    code: Option<&'static str>,
}

impl DiagnosticVisitor for CodeCapture {
    fn record_str(&mut self, key: &str, value: &str) {
        if key == "code" {
            self.code = match value {
                "MEM-001" => Some("MEM-001"),
                "MEM-002" => Some("MEM-002"),
                "MEM-003" => Some("MEM-003"),
                "MEM-004" => Some("MEM-004"),
                "MEM-005" => Some("MEM-005"),
                "MEM-008" => Some("MEM-008"),
                _ => None,
            };
        }
    }

    fn record_display(&mut self, _key: &str, _value: &dyn core::fmt::Display) {}
}

#[test]
fn misaligned_stack_byte_arena_heterogeneous_reborrow_zero_alloc() {
    let mut stack_raw = [0_u8; 512];
    let (value, _metrics) = VerifiedEngine::run_verified(|| {
        // Deliberately slice at odd byte offset 1 to exercise runtime address alignment padding.
        let mut arena = ByteArena::new(&mut stack_raw[1..]);
        let initial_cap = arena.byte_capacity();
        assert_eq!(initial_cap, 511);

        let cp = arena.checkpoint();
        {
            let head = arena.alloc_slice::<u64>(2).expect("head u64");
            assert_eq!((head.as_ptr() as usize) % core::mem::align_of::<u64>(), 0);
            head[0] = 11;
            head[1] = 22;
        }
        let after_head = arena.used_bytes();
        assert!(after_head >= 16);

        {
            let mut sub = arena.reborrow();
            let mut cur = sub.cursor();
            let idx = cur.alloc_slice::<usize>(4).expect("usize slice");
            let words = cur.alloc_slice::<u64>(3).expect("u64 slice");
            let f32s = cur.alloc_slice::<f32>(5).expect("f32 slice");
            let f64s = cur.alloc_slice::<f64>(4).expect("f64 slice");
            let c32s = cur.alloc_slice::<Complex<f32>>(2).expect("c32 slice");
            let c64s = cur.alloc_slice::<Complex<f64>>(2).expect("c64 slice");
            let mut flags = cur.alloc_flags(7).expect("flag slice");
            let mut bits = cur.alloc_bits(130).expect("bit slice");

            assert_eq!((f64s.as_ptr() as usize) % core::mem::align_of::<f64>(), 0);
            assert_eq!(
                (c64s.as_ptr() as usize) % core::mem::align_of::<Complex<f64>>(),
                0
            );

            idx[3] = 9;
            words[2] = 99;
            f32s[4] = 1.25;
            f64s[3] = -4.5;
            c32s[1] = Complex::new(1.0, -2.0);
            c64s[1] = Complex::new(3.0, 4.0);
            flags.set(5, true);
            bits.set(0, true);
            bits.set(64, true);
            bits.set(129, true);

            assert!(flags.get(5));
            assert!(!flags.get(4));
            assert_eq!(bits.count_ones(), 3);
            assert_eq!(idx[3] + words[2] as usize, 108);
        }

        // Dropping `sub` automatically restores `arena`'s cursor to `after_head`.
        assert_eq!(arena.used_bytes(), after_head);

        // Rewinding `cp` restores cursor to 0 and zeroes freshly carved memory.
        arena.rewind(cp).expect("valid checkpoint");
        assert_eq!(arena.used_bytes(), 0);
        let fresh = arena.alloc_slice::<u64>(2).expect("re-carved u64");
        assert_eq!(fresh, &[0, 0]);
        fresh.len()
    });

    assert_eq!(value, 2);
}

#[test]
fn owned_byte_arena_layout_and_solver_workspace_zero_alloc() {
    let mut layout = ArenaLayout::new();
    let r_f64 = layout.reserve::<f64>(8).unwrap();
    let r_flags = layout.reserve_flags(6).unwrap();
    let r_bits = layout.reserve_bits(70).unwrap();
    let mut owned = OwnedByteArena::from_layout(&layout);
    let mut scratch_owned = OwnedByteArena::with_capacity(256);

    let (value, _metrics) = VerifiedEngine::run_verified(|| {
        {
            let mut raw = owned.raw_cursor();
            let vals = raw.region_mut(r_f64);
            let mut flags = raw.flags_mut(r_flags);
            let mut bits = raw.bits_mut(r_bits);
            vals[0] = 2.5;
            vals[7] = 7.5;
            flags.set(3, true);
            bits.set(69, true);
        }
        assert_eq!(
            owned.region_slice(r_f64)[0] + owned.region_slice(r_f64)[7],
            10.0
        );
        assert!(owned.flag_get(r_flags, 3));
        assert_eq!(BitSlice::required_words(70), owned.bit_words(r_bits).len());

        // Exercise `&mut impl SolverWorkspace` scoped reborrow in a loop.
        fn step(ws: &mut impl SolverWorkspace, scale: f64) -> Result<f64, ArenaError> {
            let mut frame = ws.reborrow();
            let buf = frame.alloc_slice::<f64>(8)?;
            buf[0] = scale * 2.0;
            Ok(buf[0])
        }

        let mut acc = 0.0;
        for k in 1..=4 {
            acc += step(&mut scratch_owned, k as f64).unwrap();
            assert_eq!(scratch_owned.used_bytes(), 0);
        }
        acc
    });

    assert_eq!(value, 20.0);
}

#[test]
fn arena_error_overflow_exhaustion_and_serde_diagnostics() {
    let mut small = [0_u8; 16];
    let mut arena = ByteArena::new(&mut small);

    let ovf = arena.alloc_slice::<u64>(usize::MAX).unwrap_err();
    assert_eq!(ovf, ArenaError::ArithmeticOverflow);
    assert_eq!(arena.used_bytes(), 0);

    let exh = arena.alloc_slice::<f64>(4).unwrap_err();
    assert!(matches!(exh, ArenaError::InsufficientBytes { .. }));
    assert_eq!(arena.used_bytes(), 0);

    let mut cap = CodeCapture { code: None };
    let (_, _) = VerifiedEngine::run_verified(|| {
        exh.visit_fields(&mut cap);
    });
    assert_eq!(exh.severity(), Severity::Error);
    assert_eq!(cap.code, Some("MEM-003"));

    #[cfg(feature = "serde")]
    {
        let json = serde_json::to_string(&exh).expect("serialize ArenaError");
        let roundtrip: ArenaError = serde_json::from_str(&json).expect("deserialize ArenaError");
        assert_eq!(roundtrip, exh);
    }
}

#[test]
fn aligned_bytes_and_owned_arena_preserve_16_byte_alignment() {
    assert_eq!(MAX_ARENA_ALIGN, 16);
    assert_eq!(core::mem::align_of::<AlignedBytes<32>>(), 16);
    assert_eq!(core::mem::size_of::<AlignedBytes<32>>(), 32);

    let mut stack_buf = AlignedBytes::<64>::zeroed();
    assert_eq!((stack_buf.as_ptr() as usize) % MAX_ARENA_ALIGN, 0);

    let mut layout = ArenaLayout::new();
    let r_u128 = layout.reserve::<u128>(2).expect("reserve u128");
    let r_f64 = layout.reserve::<f64>(2).expect("reserve f64");
    assert_eq!(layout.max_align(), core::mem::align_of::<u128>().max(8));
    {
        let mut raw = RawByteCursor::new(&mut stack_buf);
        let wide = raw.try_region_mut(r_u128).expect("aligned u128 region");
        let doubles = raw.try_region_mut(r_f64).expect("aligned f64 region");
        wide[1] = 0x1234_5678_9abc_def0;
        doubles[0] = -3.25;
        assert_eq!(wide[1], 0x1234_5678_9abc_def0);
        assert_eq!(doubles[0], -3.25);
    }

    let mut owned = OwnedByteArena::new();
    assert_eq!((owned.as_bytes().as_ptr() as usize) % MAX_ARENA_ALIGN, 0);
    for cap in [1_usize, 17, 65, 257, 1025] {
        owned.ensure_capacity(cap);
        assert_eq!((owned.as_bytes().as_ptr() as usize) % MAX_ARENA_ALIGN, 0);
        assert!(owned.as_bytes().len() >= cap);
        owned.as_bytes_mut()[0] = 0xA5;
    }
    assert_eq!(owned.as_bytes()[0], 0xA5);
    let cloned = owned.clone();
    assert_eq!(cloned, owned);
    assert_eq!((cloned.as_bytes().as_ptr() as usize) % MAX_ARENA_ALIGN, 0);
}

#[test]
fn raw_cursor_unaligned_buffer_fails_closed_preserving_cursor_state() {
    let mut layout = ArenaLayout::new();
    let r_bytes = layout.reserve::<u8>(3).expect("u8 region");
    let r_u64 = layout.reserve::<u64>(2).expect("u64 region");
    assert_eq!(layout.max_align(), core::mem::align_of::<u64>());
    assert_eq!(
        layout.padded_bytes_for_unaligned(),
        layout.total_bytes() + core::mem::align_of::<u64>() - 1
    );

    let mut raw = AlignedBytes::<64>::zeroed();
    let mut cur = RawByteCursor::new(&mut raw[1..]);
    let head = cur.try_region_mut(r_bytes).expect("u8 region aligned");
    head.copy_from_slice(&[7, 8, 9]);
    let rem_before = cur.remaining_bytes();
    let off_before = cur.base_offset();
    assert_eq!(off_before, 3);
    assert_eq!(rem_before, 60);

    let err = cur.try_region_mut(r_u64).unwrap_err();
    assert!(matches!(
        err,
        ArenaError::UnalignedBuffer {
            align: _,
            misalignment: 1
        }
    ));
    assert_eq!(cur.remaining_bytes(), rem_before);
    assert_eq!(cur.base_offset(), off_before);

    let mut cap = CodeCapture { code: None };
    err.visit_fields(&mut cap);
    assert_eq!(cap.code, Some("MEM-008"));

    // Verify `padded_bytes_for_unaligned` suffices across all 16 byte shifts for ByteCursor.
    let padded = layout.padded_bytes_for_unaligned();
    let mut wide_raw = AlignedBytes::<128>::zeroed();
    for shift in 0..MAX_ARENA_ALIGN {
        let mut bc = ByteCursor::new(&mut wide_raw[shift..shift + padded]);
        assert_eq!(bc.alloc_slice::<u8>(3).unwrap().len(), 3);
        assert_eq!(bc.alloc_slice::<u64>(2).unwrap().len(), 2);
    }
}

#[test]
fn owned_arena_reserved_layout_floor_survives_growth_and_solver_workspace_ops() {
    let mut layout = ArenaLayout::new();
    let r_f64 = layout.reserve::<f64>(4).unwrap();
    let r_u32 = layout.reserve::<u32>(3).unwrap();
    let r_flags = layout.reserve_flags(5).unwrap();
    let r_bits = layout.reserve_bits(65).unwrap();

    let mut owned = OwnedByteArena::from_layout(&layout);
    assert_eq!(owned.reserved_bytes(), layout.total_bytes());
    assert_eq!(SolverWorkspace::byte_capacity(&owned), 0);
    assert_eq!(SolverWorkspace::remaining_bytes(&owned), 0);

    owned
        .region_slice_mut(r_f64)
        .copy_from_slice(&[1.5, -2.5, 3.25, 9.0]);
    owned.region_slice_mut(r_u32).copy_from_slice(&[11, 22, 33]);
    owned.flags_mut(r_flags).set(4, true);
    owned.bits_mut(r_bits).words_mut()[1] = 1;

    // Grow extra scratch beyond the persistent layout floor and exercise every SolverWorkspace method.
    owned.ensure_capacity(layout.total_bytes() + 128);
    assert_eq!(owned.reserved_bytes(), layout.total_bytes());
    assert_eq!(SolverWorkspace::byte_capacity(&owned), 128);
    assert_eq!(SolverWorkspace::remaining_bytes(&owned), 128);

    {
        let scratch = SolverWorkspace::alloc_slice::<f64>(&mut owned, 4).unwrap();
        scratch.fill(999.0);
    }
    assert!(SolverWorkspace::remaining_bytes(&owned) <= 96);
    {
        let mut sub = SolverWorkspace::reborrow(&mut owned);
        sub.alloc_slice::<u64>(4).unwrap().fill(u64::MAX);
    }
    {
        let mut cur = SolverWorkspace::cursor(&mut owned);
        cur.alloc_slice::<u32>(6).unwrap().fill(0xDEAD_BEEF);
    }
    SolverWorkspace::reset(&mut owned);
    assert_eq!(SolverWorkspace::remaining_bytes(&owned), 128);
    SolverWorkspace::alloc_slice::<f64>(&mut owned, 8)
        .unwrap()
        .fill(-77.0);

    assert_eq!(owned.region_slice(r_f64), &[1.5, -2.5, 3.25, 9.0]);
    assert_eq!(owned.region_slice(r_u32), &[11, 22, 33]);
    assert!(owned.flag_get(r_flags, 4));
    assert!(!owned.flag_get(r_flags, 0));
    assert_eq!(owned.bit_words(r_bits)[1], 1);
}

#[test]
fn observational_slice_equality_and_checkpoint_arena_identity() {
    let mut bytes_a = [0_u8, 1, 255];
    let mut bytes_b = [0_u8, 7, 2];
    let flags_a = FlagSlice::from_existing_bytes(&mut bytes_a);
    let mut flags_b = FlagSlice::from_existing_bytes(&mut bytes_b);
    assert_eq!(flags_a, flags_b);
    flags_b.set(0, true);
    assert_ne!(flags_a, flags_b);

    let mut words_clean = [0b1_0101_u64];
    let mut words_dirty = [0b1_0101_u64 | (u64::MAX << 5)];
    let bits_clean = BitSlice::from_existing_words(&mut words_clean, 5);
    let mut bits_dirty = BitSlice::from_existing_words(&mut words_dirty, 5);
    assert_eq!(bits_clean, bits_dirty);
    bits_dirty.set(4, false);
    assert_ne!(bits_clean, bits_dirty);

    let mut empty_dirty = [u64::MAX];
    let bits_zero_a = BitSlice::from_existing_words(&mut empty_dirty, 0);
    let bits_zero_b = BitSlice::from_existing_words(&mut [], 0);
    assert_eq!(bits_zero_a, bits_zero_b);

    let mut buf_a = AlignedBytes::<64>::zeroed();
    let mut buf_b = AlignedBytes::<64>::zeroed();
    let mut arena_a = ByteArena::new(&mut buf_a);
    let mut arena_b = ByteArena::new(&mut buf_b);
    let _ = arena_a.alloc_slice::<u64>(2).unwrap();
    let cp_b = arena_b.checkpoint();
    assert!(matches!(
        arena_a.rewind(cp_b),
        Err(ArenaError::InvalidCheckpoint { .. })
    ));

    let parent_cp = arena_b.checkpoint();
    let sub_cp = {
        let mut sub = arena_b.reborrow();
        let _ = sub.alloc_slice::<u8>(8).unwrap();
        assert!(matches!(
            sub.rewind(parent_cp),
            Err(ArenaError::InvalidCheckpoint { .. })
        ));
        sub.checkpoint()
    };
    let _ = arena_b.alloc_slice::<u8>(16).unwrap();
    assert!(matches!(
        arena_b.rewind(sub_cp),
        Err(ArenaError::InvalidCheckpoint { .. })
    ));

    let mut owned_a = OwnedByteArena::with_capacity(32);
    let owned_b = OwnedByteArena::with_capacity(32);
    let _ = SolverWorkspace::alloc_slice::<u64>(&mut owned_a, 1).unwrap();
    assert!(matches!(
        owned_a.rewind(owned_b.checkpoint()),
        Err(ArenaError::InvalidCheckpoint { .. })
    ));
}
