// [cite:engine_symbolic]
//! Regression tests for symbolic DAG canonicalization, CSE lowering, polynomial scaling, and Wengert tape kernels.
#![cfg(feature = "alloc")]

use engine_symbolic::{
    ArenaDag, DagFunc1, ReverseTape, RootInterval, SquareFreeFactor, SymbolicError, TapeCapacity,
    TapeVar, compile_simplified_with_vars, dag_workspace_bytes, isolate_real_roots_into,
    poly_div_rem_into, poly_eval_horner, poly_extended_gcd_into, poly_gcd_into,
    poly_gcd_workspace_bytes, sturm_workspace_bytes, tape_workspace_bytes, yun_square_free_into,
    yun_workspace_bytes,
};
use math_commons::ast::parse;
use math_memory::OwnedByteArena;

#[test]
fn dag_product_coalescing_and_multi_factor_fraction_cancellation() {
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(256)).unwrap();
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();
    let x = dag.variable(0).unwrap();
    let y = dag.variable(1).unwrap();

    // Order-independent coalescing: x * y * x == x^2 * y
    let p1 = dag.mul(x, y).unwrap();
    let p2 = dag.mul(p1, x).unwrap();
    let two = dag.constant(2.0).unwrap();
    let x2 = dag.pow(x, two).unwrap();
    let expected = dag.mul(x2, y).unwrap();
    assert_eq!(p2, expected);

    // Multi-factor fraction cancellation on strictly positive bases exp(x), exp(y)
    let ex = dag.func1(DagFunc1::Exp, x).unwrap();
    let ey = dag.func1(DagFunc1::Exp, y).unwrap();
    let c3 = dag.constant(3.0).unwrap();
    let c2 = dag.constant(2.0).unwrap();
    let ex3 = dag.pow(ex, c3).unwrap();
    let ey2 = dag.pow(ey, c2).unwrap();
    let num = dag.mul(ex3, ey2).unwrap();
    let den = dag.mul(ex, ey).unwrap();
    let frac = dag.div(num, den).unwrap();
    let v = dag.eval(frac, &[1.2, -0.7]).unwrap();
    let target = (2.0 * 1.2_f64).exp() * (-0.7_f64).exp();
    assert!((v - target).abs() < 1e-12);
}

#[test]
fn dag_real_domain_guards_and_nan_pow_propagation() {
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(256)).unwrap();
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();
    let x = dag.variable(0).unwrap();
    let zero = dag.constant(0.0).unwrap();
    let half = dag.constant(0.5).unwrap();
    let two = dag.constant(2.0).unwrap();

    // Total finite variable x still simplifies 0 * x -> 0 and x^0 -> 1
    assert_eq!(dag.mul(zero, x).unwrap(), zero);
    assert_eq!(dag.pow(x, zero).unwrap(), dag.constant(1.0).unwrap());

    // Non-total / singular expressions must NOT collapse across undefined domains
    let lnx = dag.func1(DagFunc1::Ln, x).unwrap();
    let zero_ln = dag.mul(zero, lnx).unwrap();
    assert!(dag.eval(zero_ln, &[-1.0]).unwrap().is_nan());

    let sub_ln = dag.sub(lnx, lnx).unwrap();
    assert!(dag.eval(sub_ln, &[-1.0]).unwrap().is_nan());

    let div_x = dag.div(x, x).unwrap();
    assert!(dag.eval(div_x, &[0.0]).unwrap().is_nan());

    let sqrt_x = dag.pow(x, half).unwrap();
    let sq_sqrt = dag.pow(sqrt_x, two).unwrap();
    assert!(dag.eval(sq_sqrt, &[-4.0]).unwrap().is_nan());

    let lnx_pow_zero = dag.pow(lnx, zero).unwrap();
    assert!(dag.eval(lnx_pow_zero, &[-1.0]).unwrap().is_nan());
}

#[test]
fn dag_diff_memo_flush_multi_var_and_deep_chain() {
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(256)).unwrap();
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();
    let x = dag.variable(0).unwrap();
    let y = dag.variable(1).unwrap();
    let mut cur = dag.add(x, y).unwrap();
    for _ in 0..25 {
        let s = dag.func1(DagFunc1::Sin, cur).unwrap();
        cur = dag.add(s, x).unwrap();
    }
    let dx = dag.differentiate(cur, 0).unwrap();
    let dy = dag.differentiate(cur, 1).unwrap();
    let val_dx = dag.eval(dx, &[0.3, -0.2]).unwrap();
    let val_dy = dag.eval(dy, &[0.3, -0.2]).unwrap();
    assert!(val_dx.is_finite() && val_dy.is_finite());
}

#[test]
fn dag_cse_bytecode_lowering_and_to_expr_bound() {
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(512)).unwrap();
    let mut dag = ArenaDag::new(&mut arena, 512).unwrap();
    let x = dag.variable(0).unwrap();
    let one = dag.constant(1.0).unwrap();
    let mut cur = dag.add(x, one).unwrap();
    for _ in 0..14 {
        let sq = dag.mul(cur, cur).unwrap();
        cur = dag.add(sq, cur).unwrap();
    }
    // Tree unrolling must fail cleanly instead of exploding memory
    assert!(matches!(
        dag.to_expr(cur, &["x".to_string()]),
        Err(SymbolicError::CapacityExceeded { .. })
    ));

    // Direct CSE lowering via bridge succeeds in compact bytecode
    let expr = parse("((x + 1)^2 + (x + 1))^2 + ((x + 1)^2 + (x + 1))").unwrap();
    let compiled = compile_simplified_with_vars(&expr, &["x"]).unwrap();
    let expected = {
        let t1 = 2.5_f64 * 2.5 + 2.5;
        t1 * t1 + t1
    };
    assert!((compiled.eval_1d(1.5, &[]) - expected).abs() < 1e-12);

    // EvalError mapping must preserve error category rather than hardcoding CapacityExceeded
    let bad_expr = math_commons::ast::Expr::function(
        math_commons::ast::Func::Min,
        vec![math_commons::ast::Expr::Number(1.0)],
    );
    let err = compile_simplified_with_vars(&bad_expr, &["x"]).unwrap_err();
    assert!(!matches!(err, SymbolicError::CapacityExceeded { .. }));
}

#[test]
fn poly_gcd_yun_sturm_large_roots_and_ulp_pairs() {
    let bytes = poly_gcd_workspace_bytes::<f64>(16)
        .max(yun_workspace_bytes::<f64>(16))
        .max(sturm_workspace_bytes::<f64>(16));
    let mut arena = OwnedByteArena::try_with_capacity(bytes).unwrap();

    // p(x) = (x - 1000)^2 (x - 2000), q(x) = (x - 1000)(x - 3000)
    let p = [-2.0e9_f64, 5.0e6, -4000.0, 1.0];
    let q = [3.0e6_f64, -4000.0, 1.0];
    let mut g = [0.0_f64; 8];
    let g_len = poly_gcd_into(&p, &q, &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(g_len, 2);
    assert!((g[0] / g[1] + 1000.0).abs() < 1e-6);

    let (mut eg, mut es, mut et) = ([0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8]);
    let (eg_len, _, _) =
        poly_extended_gcd_into(&p, &q, &mut eg, &mut es, &mut et, 1e-10, &mut arena).unwrap();
    assert_eq!(eg_len, 2);

    // Yun square-free decomposition on (x - 500)^3 (x + 1)
    let yun_p = [-125_000_000.0_f64, -124_250_000.0, 748_500.0, -1499.0, 1.0];
    let mut f_buf = [0.0_f64; 32];
    let mut factors = [SquareFreeFactor {
        offset: 0,
        len: 0,
        multiplicity: 0,
    }; 8];
    let (_, n_fac) =
        yun_square_free_into(&yun_p, &mut f_buf, &mut factors, 1e-10, &mut arena).unwrap();
    assert!(n_fac >= 2);
    assert!(factors[..n_fac].iter().any(|f| f.multiplicity == 3));

    // Sturm isolation on large roots (x - 1000)(x - 1001) and near-zero pair (x - 1e-12)(x + 1e-12)
    let large = [1_001_000.0_f64, -2001.0, 1.0];
    let mut intervals = [RootInterval {
        low: 0.0_f64,
        high: 0.0_f64,
    }; 8];
    let n_large = isolate_real_roots_into(&large, &mut intervals, 1e-9, 1e-10, &mut arena).unwrap();
    assert_eq!(n_large, 2);

    let tiny = [-1.0e-24_f64, 0.0, 1.0];
    let n_tiny = isolate_real_roots_into(&tiny, &mut intervals, 1e-15, 1e-12, &mut arena).unwrap();
    assert_eq!(n_tiny, 2);
}

#[test]
fn tape_active_bounds_scalar_attention_and_f32_layer_norm() {
    let cap = TapeCapacity::new(64, 64);
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let mut tape = ReverseTape::<f64>::new(&mut arena, cap).unwrap();
    let x0 = tape.push_input(0.0).unwrap();

    // Unallocated index < capacity must return InvalidIndex
    assert!(matches!(
        tape.value(TapeVar(5)),
        Err(SymbolicError::InvalidIndex { .. })
    ));
    assert!(matches!(
        tape.grad(TapeVar(5)),
        Err(SymbolicError::InvalidIndex { .. })
    ));

    // powf(0, 0) => (1, 0) without NaN; softplus(-50) > 0 without underflow to 0
    let p0 = tape.powf(x0, 0.0).unwrap();
    assert_eq!(tape.value(p0).unwrap(), 1.0);
    tape.backward(p0).unwrap();
    assert_eq!(tape.grad(x0).unwrap(), 0.0);

    let xn = tape.push_input(-50.0).unwrap();
    let sp = tape.softplus(xn).unwrap();
    assert!(tape.value(sp).unwrap() > 0.0);

    // All -inf softmax row yields finite zeros and zero gradients
    let infs = tape
        .push_inputs(&[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY])
        .unwrap();
    let sm = tape.softmax_slice(infs).unwrap();
    assert_eq!(tape.values_slice(sm).unwrap(), &[0.0, 0.0, 0.0]);
    tape.backward_with_grad(sm, &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(tape.grad_slice(infs).unwrap(), &[0.0, 0.0, 0.0]);

    // f32 LayerNorm on extreme activations must not overflow variance
    let mut arena32 = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f32>(cap)).unwrap();
    let mut t32 = ReverseTape::<f32>::new(&mut arena32, cap).unwrap();
    let vx = t32.push_inputs(&[1e20_f32, -1e20_f32]).unwrap();
    let vg = t32.push_inputs(&[1.0_f32, 1.0_f32]).unwrap();
    let vb = t32.push_inputs(&[0.0_f32, 0.0_f32]).unwrap();
    let ln = t32.layer_norm(vx, vg, vb, 1e-5_f32, false).unwrap();
    let out = t32.values_slice(ln).unwrap();
    assert!((out[0] - 1.0).abs() < 1e-5 && (out[1] + 1.0).abs() < 1e-5);
}

#[test]
fn tape_render_optical_depth_and_splat_opacity_clamps() {
    let cap = TapeCapacity::new(64, 64);
    let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
    let mut tape = ReverseTape::<f64>::new(&mut arena, cap).unwrap();

    // Negative density clamps optical depth to 0 with zero density gradient
    let dens = tape.push_inputs(&[-2.0, 0.5]).unwrap();
    let cols = tape.push_inputs(&[0.8, 0.2, 0.1, 0.3, 0.7, 0.9]).unwrap();
    let rgb = tape.volume_ray_march(dens, cols, &[0.5, 0.5], 0.0).unwrap();
    tape.backward_with_grad(rgb, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(tape.grad(dens.var(0)).unwrap(), 0.0);

    // Saturated splat opacity (> 0.99) clamps alpha to 0.99 with zero opacity/mean/conic partials
    tape.reset();
    let means = tape.push_inputs(&[0.0, 0.0]).unwrap();
    let conics = tape.push_inputs(&[-0.5, 0.0, -0.5]).unwrap();
    let opac = tape.push_inputs(&[1.5]).unwrap();
    let s_cols = tape.push_inputs(&[1.0, 0.5, 0.25]).unwrap();
    let out = tape
        .gaussian_splat_alpha_blend(means, conics, opac, s_cols, [0.0, 0.0], 0.0)
        .unwrap();
    assert!((tape.values_slice(out).unwrap()[0] - 0.99).abs() < 1e-12);
    tape.backward_with_grad(out, &[1.0, 1.0, 1.0]).unwrap();
    assert_eq!(tape.grad(opac.var(0)).unwrap(), 0.0);
    assert_eq!(tape.grad_slice(means).unwrap(), &[0.0, 0.0]);
    assert_eq!(tape.grad_slice(conics).unwrap(), &[0.0, 0.0, 0.0]);
}

#[test]
fn poly_div_rem_large_divisor_quotient_scaling() {
    let mut q64 = [0.0_f64; 4];
    let mut r64 = [0.0_f64; 4];
    let (ql64, rl64) =
        poly_div_rem_into(&[0.0_f64, 1.0], &[0.0_f64, 1e10], &mut q64, &mut r64, 1e-12).unwrap();
    assert_eq!((ql64, rl64), (1, 0));
    assert!((q64[0] - 1e-10_f64).abs() < 1e-22);

    let mut q32 = [0.0_f32; 4];
    let mut r32 = [0.0_f32; 4];
    let (ql32, rl32) =
        poly_div_rem_into(&[0.0_f32, 1.0], &[0.0_f32, 1e4], &mut q32, &mut r32, 1e-6).unwrap();
    assert_eq!((ql32, rl32), (1, 0));
    assert!((q32[0] - 1e-4_f32).abs() < 1e-10);
}

#[test]
fn poly_gcd_extreme_root_scaling_and_zero_inputs() {
    let mut arena = OwnedByteArena::try_with_capacity(poly_gcd_workspace_bytes::<f64>(16)).unwrap();
    let mut g = [0.0_f64; 8];

    let small = [-1e-12_f64, 1.0];
    let g_small = poly_gcd_into(&small, &small, &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(g_small, 2);
    assert_eq!(g[1], 1.0);
    assert!((g[0] + 1e-12).abs() < 1e-24);

    let large = [-1e12_f64, 1.0];
    let g_large = poly_gcd_into(&large, &large, &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(g_large, 2);
    assert_eq!(g[1], 1.0);
    assert!((g[0] + 1e12).abs() < 1e-2);

    let g_zero_a = poly_gcd_into(&[], &large, &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(g_zero_a, 2);
    assert!((g[0] + 1e12).abs() < 1e-2);

    let g_zero_b = poly_gcd_into(&small, &[], &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(g_zero_b, 2);
    assert!((g[0] + 1e-12).abs() < 1e-24);
}

#[test]
fn poly_extended_gcd_large_norm_bezout_identity() {
    let mut arena = OwnedByteArena::try_with_capacity(poly_gcd_workspace_bytes::<f64>(16)).unwrap();
    let a = [-1e12_f64, 1e12];
    let b = [-2e12_f64, 1e12];
    let (mut g, mut s, mut t) = ([0.0_f64; 8], [0.0_f64; 8], [0.0_f64; 8]);
    let (ng, ns, nt) =
        poly_extended_gcd_into(&a, &b, &mut g, &mut s, &mut t, 1e-10, &mut arena).unwrap();
    assert_eq!(ng, 1);
    assert!(ns > 0 && nt > 0);
    assert!((g[0] - 1.0).abs() < 1e-12);
    for &x in &[-3.0_f64, 0.0, 1.5, 4.0] {
        let lhs = poly_eval_horner(&s[..ns], x) * poly_eval_horner(&a, x)
            + poly_eval_horner(&t[..nt], x) * poly_eval_horner(&b, x);
        let rhs = poly_eval_horner(&g[..ng], x);
        assert!((lhs - rhs).abs() < 1e-9);
    }

    let (ng0, ns0, nt0) =
        poly_extended_gcd_into(&[], &b, &mut g, &mut s, &mut t, 1e-10, &mut arena).unwrap();
    assert_eq!((ng0, ns0, nt0), (2, 0, 1));
    assert!((t[0] * b[1] - 1.0).abs() < 1e-12);
}

#[test]
fn dag_power_cancellation_guards_undefined_real_powers() {
    let mut arena = OwnedByteArena::try_with_capacity(dag_workspace_bytes(256)).unwrap();
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();
    let x = dag.variable(0).unwrap();
    let one = dag.constant(1.0).unwrap();
    let two = dag.constant(2.0).unwrap();
    let three = dag.constant(3.0).unwrap();
    let half = dag.constant(0.5).unwrap();
    let three_halves = dag.constant(1.5).unwrap();

    let x2 = dag.pow(x, two).unwrap();
    let pos_base = dag.add(x2, one).unwrap();
    let neg_base = dag.neg(pos_base).unwrap();

    let neg_half = dag.pow(neg_base, half).unwrap();
    let neg_3_2 = dag.pow(neg_base, three_halves).unwrap();
    let ratio_same = dag.div(neg_half, neg_half).unwrap();
    let ratio_diff = dag.div(neg_3_2, neg_half).unwrap();
    assert!(dag.eval(ratio_same, &[1.0]).unwrap().is_nan());
    assert!(dag.eval(ratio_diff, &[1.0]).unwrap().is_nan());

    let lnx = dag.func1(DagFunc1::Ln, x).unwrap();
    let pos_ln = dag.pow(pos_base, lnx).unwrap();
    let ratio_ln = dag.div(pos_ln, pos_ln).unwrap();
    assert!(dag.eval(ratio_ln, &[-1.0]).unwrap().is_nan());
    assert!((dag.eval(ratio_ln, &[2.0]).unwrap() - 1.0).abs() < 1e-12);

    // Valid integer-exponent cancellation on non-zero negative base still simplifies
    let neg_cube = dag.pow(neg_base, three).unwrap();
    let neg_sq = dag.pow(neg_base, two).unwrap();
    let ratio_int = dag.div(neg_cube, neg_sq).unwrap();
    assert_eq!(ratio_int, neg_base);
    assert!((dag.eval(ratio_int, &[1.0]).unwrap() + 2.0).abs() < 1e-12);
}

#[test]
fn yun_square_free_perturbed_multiple_root_and_non_finite_regression() {
    let mut arena = OwnedByteArena::try_with_capacity(yun_workspace_bytes::<f64>(16)).unwrap();
    let mut coeff_pool = [0.0_f64; 32];
    let mut out = [SquareFreeFactor {
        offset: 0,
        len: 0,
        multiplicity: 0,
    }; 8];

    let perturbed_cubic = [-0.03125_f64 + 3e-8, 0.3125, -1.0, 1.0];
    assert_eq!(
        yun_square_free_into(
            &perturbed_cubic,
            &mut coeff_pool,
            &mut out,
            1e-6,
            &mut arena
        ),
        Err(SymbolicError::DepthLimitExceeded { limit: 3 })
    );

    // Exact pure power 3 * (x - 2)^4 preserves full multiplicity without tripping the bound
    let scaled_fourth = [48.0_f64, -96.0, 72.0, -24.0, 3.0];
    let (lead, count) =
        yun_square_free_into(&scaled_fourth, &mut coeff_pool, &mut out, 1e-10, &mut arena).unwrap();
    assert!((lead - 3.0).abs() < 1e-12);
    assert_eq!(count, 1);
    assert_eq!(out[0].multiplicity, 4);
    assert_eq!(out[0].len, 2);
    let fac = &coeff_pool[out[0].offset..out[0].offset + out[0].len];
    assert!((fac[0] + 2.0).abs() < 1e-8 && (fac[1] - 1.0).abs() < 1e-8);

    assert_eq!(
        yun_square_free_into(
            &[1.0_f64, f64::NAN, 1.0],
            &mut coeff_pool,
            &mut out,
            1e-10,
            &mut arena,
        ),
        Err(SymbolicError::NonFiniteValue)
    );
    assert_eq!(
        yun_square_free_into(
            &[1.0_f64, -2.0, f64::INFINITY],
            &mut coeff_pool,
            &mut out,
            1e-10,
            &mut arena,
        ),
        Err(SymbolicError::NonFiniteValue)
    );
}
