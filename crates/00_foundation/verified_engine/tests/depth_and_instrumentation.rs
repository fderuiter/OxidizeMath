//! Integration tests for thread-local lock/verification depths, nested `run_verified` metric
//! deltas, zero-allocation `StaticTheoryDescribable` queries, and expanded `#[verified]` AST
//! instrumentation (`*Assign`, closures, `match`, `else if`, short-circuit `&&`/`||`, and
//! `memory_loads` vs `memory_stores`).

use verified_engine::allocator::{
    MEMORY_LOCK, THREAD_LOCK_DEPTH, VerifiedAllocator, is_allocation_locked,
};
use verified_engine::engine::VerifiedEngine;
use verified_engine::scientific_metadata::theory::{MaturityTier, StaticTheoryDescribable};
use verified_engine::{Theory, verified};

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[derive(Theory)]
#[theory(
    description = "Damped harmonic oscillator",
    phonetic = "Damped harmonic oscillator",
    citation = "Rayleigh (1877)",
    maturity = "Certified"
)]
struct OscillatorTheory {
    #[theory(min = 0.0, max = 10.0, step = 0.1)]
    damping: f64,
    #[theory(min = 0.5, max = 50.0, step = 0.5)]
    omega: f64,
}

#[verified]
fn scaled_add(a: f64, b: f64) -> f64 {
    a * 2.0 + b
}

#[verified]
fn exercise_compound_assigns(seed: u32) -> u32 {
    let mut v = seed;
    v += 5;
    v -= 2;
    v *= 3;
    v /= 2;
    v %= 7;
    v ^= 0b1010;
    v &= 0b1111;
    v |= 0b0001;
    v <<= 2;
    v >>= 1;
    v
}

#[verified]
fn exercise_branches_closures_and_stores(buf: &mut [i32; 4], mode: i32, run_rhs: bool) -> i32 {
    // Pure write (1 store, 0 loads) and read+write (1 load, 1 store).
    buf[0] = 10;
    buf[1] = buf[0];
    // Compound indexed assignment (1 arith, 1 load, 1 store).
    buf[1] += 5;

    // Unbraced closure counted on each invocation, not at construction.
    let unused_closure = |x: i32| x + 99;
    let _ = unused_closure;
    let step = |x: i32| x * 2 + 1;
    let c_out = step(3) + step(4);

    // Match arm instrumentation: only the selected arm executes.
    let m_out = match mode {
        0 => c_out + 100 + 200,
        1 if mode + 1 == 2 => c_out - 3,
        _ => c_out * 4 * 5 * 6,
    };

    // Short-circuit `&&` and `||`: untaken RHS must not record ops.
    let mut sc = 0;
    if run_rhs && (m_out + 1 > 0) {
        sc += 1;
    }
    if !run_rhs || (m_out * 7 > 999_999) {
        sc += 2;
    }

    // `else if` condition instrumentation: only evaluated `else if` heads record ops.
    if mode > 10 {
        buf[2] = sc;
    } else if mode + 2 == 3 {
        buf[2] = sc + 1;
    } else if mode * 9 == 99 {
        buf[2] = sc + 2 + 3;
    }

    buf[3] = buf[1] + buf[2];
    buf[3]
}

#[test]
fn test_static_theory_descriptor_runs_zero_alloc_inside_run_verified() {
    let model = OscillatorTheory {
        damping: 0.25,
        omega: 4.0,
    };
    let (param_count, _metrics) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            model.static_theory_description(),
            "Damped harmonic oscillator"
        );
        assert_eq!(
            model.static_phonetic_description(),
            "Damped harmonic oscillator"
        );
        assert_eq!(model.static_theory_citation(), "Rayleigh (1877)");
        assert_eq!(model.static_maturity_tier(), MaturityTier::Certified);
        let params = model.static_theory_parameters();
        assert_eq!(params[0].0, "damping");
        assert_eq!(params[1].0, "omega");
        params.len()
    });
    assert_eq!(param_count, 2);
}

#[test]
fn test_nested_run_verified_computes_exact_deltas_and_preserves_outer_lock() {
    let (total, outer_metrics) = VerifiedEngine::run_verified(|| {
        let a = scaled_add(3.0, 1.0); // 1 call, 2 arith
        let (b, inner_metrics) = VerifiedEngine::run_verified(|| {
            scaled_add(a, 2.0) + scaled_add(1.0, 4.0) // 2 verified calls, 2 + 2 = 4 arith
        });
        assert_eq!(inner_metrics.function_calls, 2);
        assert_eq!(inner_metrics.arithmetic_ops, 4);
        // Outer lock must remain engaged after inner `run_verified` exits!
        assert_eq!(THREAD_LOCK_DEPTH.with(core::cell::Cell::get), 1);
        assert!(is_allocation_locked());
        assert!(MEMORY_LOCK.load(std::sync::atomic::Ordering::SeqCst));

        scaled_add(b, 5.0) // 1 call, 2 arith
    });

    assert!(!is_allocation_locked());
    assert!((total - 49.0).abs() < 1e-12);
    assert_eq!(outer_metrics.function_calls, 4);
    assert_eq!(outer_metrics.arithmetic_ops, 8);
}

#[cfg(not(target_arch = "wasm32"))]
struct AtomicSignal(std::sync::atomic::AtomicBool);

#[cfg(not(target_arch = "wasm32"))]
impl AtomicSignal {
    fn new() -> Self {
        Self(std::sync::atomic::AtomicBool::new(false))
    }

    fn signal(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }

    fn wait(&self) {
        while !self.0.load(std::sync::atomic::Ordering::Acquire) {
            std::thread::yield_now();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_concurrent_locked_thread_does_not_trap_unlocked_verifier_sibling() {
    use std::sync::Arc;
    use verified_engine::metrics::{
        disable_verification, enable_verification, get_metrics, reset_metrics,
    };

    let locked_ready = Arc::new(AtomicSignal::new());
    let sibling_done = Arc::new(AtomicSignal::new());
    let lr = Arc::clone(&locked_ready);
    let sd = Arc::clone(&sibling_done);

    let locked_handle = std::thread::spawn(move || {
        VerifiedEngine::run_verified(|| {
            lr.signal();
            let v = scaled_add(5.0, 2.0);
            sd.wait();
            v
        })
    });

    locked_ready.wait();
    assert!(MEMORY_LOCK.load(std::sync::atomic::Ordering::SeqCst));

    // Sibling thread enables verification metrics WITHOUT locking allocations and allocates on heap.
    reset_metrics();
    enable_verification();
    let mut heap_vec = Vec::with_capacity(32);
    for i in 0..8 {
        heap_vec.push(scaled_add(f64::from(i), 1.0));
    }
    let sibling_metrics = get_metrics();
    disable_verification();

    sibling_done.signal();
    let (locked_val, locked_metrics) = locked_handle.join().expect("locked thread succeeded");

    assert_eq!(heap_vec.len(), 8);
    assert_eq!(sibling_metrics.function_calls, 8);
    assert_eq!(sibling_metrics.arithmetic_ops, 16);
    assert!((locked_val - 12.0).abs() < 1e-12);
    assert_eq!(locked_metrics.function_calls, 1);
    assert_eq!(locked_metrics.arithmetic_ops, 2);
    assert_eq!(locked_metrics.heap_allocations, 0);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_sibling_lock_keeps_memory_lock_set_while_exiting_thread_unlocks_cleanly() {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    let holder_locked = Arc::new(AtomicSignal::new());
    let releaser_done = Arc::new(AtomicSignal::new());
    let hl = Arc::clone(&holder_locked);
    let rd = Arc::clone(&releaser_done);

    let holder = std::thread::spawn(move || {
        VerifiedEngine::run_verified(|| {
            assert!(is_allocation_locked());
            hl.signal();
            rd.wait();
            scaled_add(2.0, 3.0)
        })
    });

    holder_locked.wait();
    assert!(MEMORY_LOCK.load(Ordering::SeqCst));
    assert!(!is_allocation_locked());

    // Enter and exit `run_verified` on the current thread while `holder` still keeps MEMORY_LOCK true.
    let (res, metrics) = VerifiedEngine::run_verified(|| {
        assert!(is_allocation_locked());
        scaled_add(4.0, 1.0)
    });
    assert!((res - 9.0).abs() < 1e-12);
    assert_eq!(metrics.function_calls, 1);
    assert_eq!(metrics.heap_allocations, 0);
    assert!(MEMORY_LOCK.load(Ordering::SeqCst));
    assert!(!is_allocation_locked());

    // Post-exit heap allocation on the unlocked thread must succeed even while MEMORY_LOCK is true.
    let post_exit_vec: Vec<u64> = std::hint::black_box(vec![1, 2, 3, 4]);
    assert_eq!(post_exit_vec.len(), 4);

    releaser_done.signal();
    let (holder_val, holder_metrics) = holder.join().expect("holder thread succeeded");
    assert!((holder_val - 7.0).abs() < 1e-12);
    assert_eq!(holder_metrics.heap_allocations, 0);
    assert!(!is_allocation_locked());
}

#[test]
fn test_compound_assigns_closures_branches_and_load_store_separation() {
    let (bit_res, bit_metrics) = VerifiedEngine::run_verified(|| exercise_compound_assigns(9));
    assert_eq!(bit_res, 30);
    assert_eq!(bit_metrics.function_calls, 1);
    assert_eq!(bit_metrics.arithmetic_ops, 10);
    assert_eq!(bit_metrics.memory_loads, 0);
    assert_eq!(bit_metrics.memory_stores, 0);

    // Case 1: mode = 1, run_rhs = false -> short-circuits skip both RHS blocks and second `else if`.
    let mut buf = [0_i32; 4];
    let (out_skip, m_skip) =
        VerifiedEngine::run_verified(|| exercise_branches_closures_and_stores(&mut buf, 1, false));
    assert_eq!(out_skip, 18);
    assert_eq!(m_skip.function_calls, 1);
    assert_eq!(m_skip.arithmetic_ops, 12);
    assert_eq!(m_skip.memory_loads, 5);
    assert_eq!(m_skip.memory_stores, 5);

    // Case 2: mode = 1, run_rhs = true -> both short-circuit RHS expressions evaluate (+2 net arith).
    let mut buf2 = [0_i32; 4];
    let (out_take, m_take) =
        VerifiedEngine::run_verified(|| exercise_branches_closures_and_stores(&mut buf2, 1, true));
    assert_eq!(out_take, 17);
    assert_eq!(m_take.arithmetic_ops, 14);
}
