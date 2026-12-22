//! Tier 5 numerical boundary and zero-allocation security suite for `engine_graph`.

use engine_graph::{CsrStructureView, CsrView, dijkstra_into};
use math_memory::{AlignedBytes, ByteArena};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_csr_and_dijkstra_reject_nan_inf_and_invalid_weights_zero_alloc() {
    let row_ptr = [0usize, 2, 3, 3];
    let col_ind = [1usize, 2, 2];
    let bad_row_ptr = [0usize, 3, 2, 3];
    let bad_col_ind = [1usize, 99, 2];
    let nan_weights = [f64::NAN, 1.0, 2.0];
    let inf_weights = [f64::INFINITY, 1.0, 2.0];
    let neg_weights = [-1.0, 1.0, 2.0];

    let mut buf = [AlignedBytes::<512>::zeroed()];
    let mut dist = [0.0_f64; 3];
    let mut parent = [0usize; 3];

    let (all_rejected, _) = VerifiedEngine::run_verified(|| {
        let r1 = CsrStructureView::try_new(3, 3, &bad_row_ptr, &col_ind).is_err();
        let r2 = CsrStructureView::try_new(3, 3, &row_ptr, &bad_col_ind).is_err();

        let g_nan = CsrView::try_new(3, 3, &row_ptr, &col_ind, &nan_weights);
        let r3 = match g_nan {
            Err(_) => true,
            Ok(g) => {
                let mut arena = ByteArena::new(buf[0].as_mut_slice());
                dijkstra_into(g, 0, &mut dist, &mut parent, &mut arena).is_err()
            }
        };

        let g_inf = CsrView::try_new(3, 3, &row_ptr, &col_ind, &inf_weights);
        let r4 = match g_inf {
            Err(_) => true,
            Ok(g) => {
                let mut arena = ByteArena::new(buf[0].as_mut_slice());
                dijkstra_into(g, 0, &mut dist, &mut parent, &mut arena).is_err()
            }
        };

        let g_neg = CsrView::try_new(3, 3, &row_ptr, &col_ind, &neg_weights);
        let r5 = match g_neg {
            Err(_) => true,
            Ok(g) => {
                let mut arena = ByteArena::new(buf[0].as_mut_slice());
                dijkstra_into(g, 0, &mut dist, &mut parent, &mut arena).is_err()
            }
        };

        r1 && r2 && r3 && r4 && r5
    });

    assert!(all_rejected);
}

#[test]
#[verified_engine::verified]
fn security_dijkstra_subnormal_weights_zero_alloc() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let row_ptr = [0usize, 2, 3, 3];
    let col_ind = [1usize, 2, 2];
    let weights = [sub, sub * 4.0, sub];
    let mut buf = [AlignedBytes::<512>::zeroed()];
    let mut dist = [0.0_f64; 3];
    let mut parent = [0usize; 3];

    let (ok, _) = VerifiedEngine::run_verified(|| {
        let g = CsrView::try_new(3, 3, &row_ptr, &col_ind, &weights).expect("valid CSR");
        let mut arena = ByteArena::new(buf[0].as_mut_slice());
        dijkstra_into(g, 0, &mut dist, &mut parent, &mut arena).is_ok()
    });

    assert!(ok);
    assert!(dist.iter().all(|d| d.is_finite() && *d >= 0.0));
}
