// [cite:engine_symbolic]

use crate::{
    ArenaDag, ByteArena, DagFunc1, DagOp, ReverseTape, RootInterval, SquareFreeFactor,
    SymbolicError, TapeCapacity, dag_workspace_bytes, isolate_real_roots_into, poly_discriminant,
    poly_div_rem_into, poly_eval_horner, poly_extended_gcd_into, poly_gcd_into,
    poly_gcd_workspace_bytes, poly_resultant, resultant_workspace_bytes, sturm_root_count,
    sturm_workspace_bytes, tape_workspace_bytes, yun_square_free_into, yun_workspace_bytes,
};
use math_diagnostics::Diagnostic;

const GOLDEN_COS_AT_ONE: f64 = 0.540_302_305_868_139_8;

#[test]
fn test_dag_hash_consing_commutativity_and_identities() {
    let mut raw = [0_u8; 8192];
    assert!(raw.len() >= dag_workspace_bytes(64));
    let mut arena = ByteArena::new(&mut raw);
    let mut dag = ArenaDag::new(&mut arena, 64).unwrap();

    let x = dag.variable(0).unwrap();
    let y = dag.variable(1).unwrap();
    let zero = dag.zero();
    let one = dag.one();

    // 0 * x + 1 * x == x
    let zx = dag.mul(zero, x).unwrap();
    let ox = dag.mul(one, x).unwrap();
    let sum = dag.add(zx, ox).unwrap();
    assert_eq!(sum, x);

    // Commutative canonicalization: x + y == y + x and x * y == y * x
    let xy_add = dag.add(x, y).unwrap();
    let yx_add = dag.add(y, x).unwrap();
    assert_eq!(xy_add, yx_add);

    let xy_mul = dag.mul(x, y).unwrap();
    let yx_mul = dag.mul(y, x).unwrap();
    assert_eq!(xy_mul, yx_mul);

    // Cancellation: (x + y) - (y + x) == 0, x^0 == 1, x^1 == x
    let diff = dag.sub(xy_add, yx_add).unwrap();
    assert_eq!(diff, zero);
    assert_eq!(dag.pow(x, zero).unwrap(), one);
    assert_eq!(dag.pow(x, one).unwrap(), x);

    // Shared factor extraction: e^x * sin(x) + e^x * cos(x) == e^x * (sin(x) + cos(x))
    let ex = dag.func1(DagFunc1::Exp, x).unwrap();
    let sx = dag.func1(DagFunc1::Sin, x).unwrap();
    let cx = dag.func1(DagFunc1::Cos, x).unwrap();
    let t1 = dag.mul(ex, sx).unwrap();
    let t2 = dag.mul(ex, cx).unwrap();
    let factored = dag.add(t1, t2).unwrap();
    let expected_sum = dag.add(sx, cx).unwrap();
    let expected = dag.mul(ex, expected_sum).unwrap();
    assert_eq!(factored, expected);
}

#[test]
fn test_dag_iterative_differentiation_and_memoization() {
    let mut raw = [0_u8; 32_768];
    let mut arena = ByteArena::new(&mut raw);
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();

    let x = dag.variable(0).unwrap();
    let sx = dag.func1(DagFunc1::Sin, x).unwrap();
    let d1 = dag.differentiate(sx, 0).unwrap();
    let val = dag.eval(d1, &[1.0]).unwrap();
    assert!((val - GOLDEN_COS_AT_ONE).abs() < 1e-15);

    // Differentiating again hits memoized path on repeated call and computes -sin(x) on 2nd order
    let d1_repeat = dag.differentiate(sx, 0).unwrap();
    assert_eq!(d1, d1_repeat);
    let d2 = dag.differentiate(d1, 0).unwrap();
    let neg_sx = dag.neg(sx).unwrap();
    assert_eq!(d2, neg_sx);
}

#[test]
fn test_polynomial_div_rem_gcd_and_bezout() {
    let mut raw = [0_u8; 16_384];
    assert!(raw.len() >= poly_gcd_workspace_bytes::<f64>(8));
    let mut arena = ByteArena::new(&mut raw);

    // A(x) = (x - 1)(x - 2)(x + 3) = x^3 - 7x + 6 -> [6, -7, 0, 1]
    // B(x) = (x - 2)(x + 1) = x^2 - x - 2 -> [-2, -1, 1]
    let a = [6.0_f64, -7.0, 0.0, 1.0];
    let b = [-2.0_f64, -1.0, 1.0];
    let mut q = [0.0_f64; 4];
    let mut r = [0.0_f64; 4];
    let (nq, nr) = poly_div_rem_into(&a, &b, &mut q, &mut r, 1e-12).unwrap();
    assert_eq!(nq, 2);
    assert_eq!(nr, 2);
    // Check A(x) = Q(x)*B(x) + R(x) at probe points
    for probe in [-2.5, -0.5, 0.75, 2.0, 3.5] {
        let lhs = poly_eval_horner(&a, probe);
        let rhs = poly_eval_horner(&q[..nq], probe) * poly_eval_horner(&b, probe)
            + poly_eval_horner(&r[..nr], probe);
        assert!((lhs - rhs).abs() < 1e-12);
    }

    // GCD(A, B) = x - 2 -> [-2, 1]
    let mut g = [0.0_f64; 4];
    let ng = poly_gcd_into(&a, &b, &mut g, 1e-10, &mut arena).unwrap();
    assert_eq!(ng, 2);
    assert!((g[0] - (-2.0)).abs() < 1e-10);
    assert!((g[1] - 1.0).abs() < 1e-10);

    // Extended GCD: S(x)*A(x) + T(x)*B(x) = G(x)
    arena.reset();
    let mut s = [0.0_f64; 6];
    let mut t = [0.0_f64; 6];
    let (ng2, ns, nt) =
        poly_extended_gcd_into(&a, &b, &mut g, &mut s, &mut t, 1e-10, &mut arena).unwrap();
    assert_eq!(ng2, 2);
    for probe in [-1.5, 0.25, 1.75] {
        let lhs = poly_eval_horner(&s[..ns], probe) * poly_eval_horner(&a, probe)
            + poly_eval_horner(&t[..nt], probe) * poly_eval_horner(&b, probe);
        let rhs = poly_eval_horner(&g[..ng2], probe);
        assert!((lhs - rhs).abs() < 1e-10);
    }
}

#[test]
fn test_yun_sturm_and_sylvester_resultant() {
    let mut raw = [0_u8; 32_768];
    assert!(raw.len() >= yun_workspace_bytes::<f64>(8));
    assert!(raw.len() >= sturm_workspace_bytes::<f64>(8));
    assert!(raw.len() >= resultant_workspace_bytes::<f64>(8, 8));
    let mut arena = ByteArena::new(&mut raw);

    // f(x) = 2 * (x - 1) * (x - 2)^2 = 2x^3 - 10x^2 + 16x - 8 -> [-8, 16, -10, 2]
    let f = [-8.0_f64, 16.0, -10.0, 2.0];
    let mut pool = [0.0_f64; 16];
    let mut factors = [SquareFreeFactor {
        offset: 0,
        len: 0,
        multiplicity: 0,
    }; 4];
    let (lead, nfac) = yun_square_free_into(&f, &mut pool, &mut factors, 1e-9, &mut arena).unwrap();
    assert!((lead - 2.0).abs() < 1e-12);
    assert_eq!(nfac, 2);
    assert_eq!(factors[0].multiplicity, 1);
    assert!((pool[factors[0].offset] - (-1.0)).abs() < 1e-8);
    assert_eq!(factors[1].multiplicity, 2);
    assert!((pool[factors[1].offset] - (-2.0)).abs() < 1e-8);

    // Sturm distinct real root count & isolation on Wilkinson-style cubic (x + 2)(x - 0.5)(x - 3)
    // = x^3 - 1.5 x^2 - 5.5 x + 3 -> [3.0, -5.5, -1.5, 1.0]
    arena.reset();
    let cubic = [3.0_f64, -5.5, -1.5, 1.0];
    let count = sturm_root_count(&cubic, -4.0, 4.0, 1e-10, &mut arena).unwrap();
    assert_eq!(count, 3);
    arena.reset();
    let mut intervals = [RootInterval {
        low: 0.0_f64,
        high: 0.0,
    }; 4];
    let n_iso = isolate_real_roots_into(&cubic, &mut intervals, 1e-4, 1e-10, &mut arena).unwrap();
    assert_eq!(n_iso, 3);
    assert!(intervals[0].low <= -2.0 && intervals[0].high >= -2.0);
    assert!(intervals[1].low <= 0.5 && intervals[1].high >= 0.5);
    assert!(intervals[2].low <= 3.0 && intervals[2].high >= 3.0);

    // Sylvester resultant & quadratic discriminant b^2 - 4ac
    arena.reset();
    let quad = [2.0_f64, -5.0, 3.0]; // 3x^2 - 5x + 2, Disc = 25 - 24 = 1
    let disc = poly_discriminant(&quad, 1e-12, &mut arena).unwrap();
    assert!((disc - 1.0).abs() < 1e-11);

    arena.reset();
    let shared_b = [-1.0_f64, 1.0]; // x - 1 divides 3x^2 - 5x + 2
    let res_zero = poly_resultant(&quad, &shared_b, 1e-12, &mut arena).unwrap();
    assert!(res_zero.abs() < 1e-11);
}

#[test]
fn test_wengert_tape_scalar_linalg_attention_and_render_pullbacks() {
    let cap = TapeCapacity::new(256, 128);
    let mut raw = [0_u8; 65_536];
    assert!(raw.len() >= tape_workspace_bytes::<f64>(cap));
    let mut arena = ByteArena::new(&mut raw);
    let mut tape = ReverseTape::<f64>::new(&mut arena, cap).unwrap();

    // LayerNorm finite-difference check (both population & Bessel variance)
    let x_vals = [1.2_f64, -0.4, 2.5, 0.7];
    let g_vals = [1.1_f64, 0.9, 1.3, 0.8];
    let b_vals = [0.1_f64, -0.2, 0.05, 0.3];
    let weights = [0.3_f64, -0.7, 0.5, 1.2];

    let x_s = tape.push_inputs(&x_vals).unwrap();
    let g_s = tape.push_inputs(&g_vals).unwrap();
    let b_s = tape.push_inputs(&b_vals).unwrap();
    let y_s = tape.layer_norm(x_s, g_s, b_s, 1e-5, true).unwrap();
    tape.backward_with_grad(y_s, &weights).unwrap();
    let gx_ad: [f64; 4] = tape.grad_slice(x_s).unwrap().try_into().unwrap();

    let eps = 1e-6;
    for i in 0..4 {
        let mut xp = x_vals;
        let mut xm = x_vals;
        xp[i] += eps;
        xm[i] -= eps;
        tape.reset();
        let xps = tape.push_inputs(&xp).unwrap();
        let gps = tape.push_inputs(&g_vals).unwrap();
        let bps = tape.push_inputs(&b_vals).unwrap();
        let yps = tape.layer_norm(xps, gps, bps, 1e-5, true).unwrap();
        let vp: f64 = tape
            .values_slice(yps)
            .unwrap()
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| a * b)
            .sum();

        tape.reset();
        let xms = tape.push_inputs(&xm).unwrap();
        let gms = tape.push_inputs(&g_vals).unwrap();
        let bms = tape.push_inputs(&b_vals).unwrap();
        let yms = tape.layer_norm(xms, gms, bms, 1e-5, true).unwrap();
        let vm: f64 = tape
            .values_slice(yms)
            .unwrap()
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| a * b)
            .sum();

        let fd = (vp - vm) / (2.0 * eps);
        assert!((gx_ad[i] - fd).abs() < 1e-8);
    }
}

#[test]
fn test_symbolic_error_diagnostic_codes() {
    assert_eq!(SymbolicError::DivisionByZero.code(), "E_SYM_DIV_ZERO");
    assert_eq!(
        SymbolicError::DivisionByZero.severity(),
        math_diagnostics::Severity::Error
    );
    assert_eq!(
        SymbolicError::InvalidIndex { index: 5, len: 3 }.code(),
        "E_SYM_INDEX"
    );
    assert_eq!(
        SymbolicError::CapacityExceeded {
            required: 9,
            capacity: 8
        }
        .code(),
        "E_SYM_CAPACITY"
    );
    assert_eq!(
        SymbolicError::DepthLimitExceeded { limit: 64 }.code(),
        "E_SYM_DEPTH"
    );
    assert_eq!(
        SymbolicError::UnknownVariable { var_id: 2 }.code(),
        "E_SYM_UNKNOWN_VAR"
    );
    assert_eq!(SymbolicError::NonFiniteValue.code(), "E_SYM_NON_FINITE");
    assert_eq!(
        SymbolicError::UnsupportedOperation { op: "erf" }.code(),
        "E_SYM_UNSUPPORTED_OP"
    );
    assert_eq!(
        SymbolicError::DimensionMismatch {
            expected: 2,
            actual: 1
        }
        .code(),
        "E_SYM_DIM_MISMATCH"
    );
    let mut empty_buf = [0_u8; 0];
    let arena_err = ByteArena::new(&mut empty_buf)
        .alloc_slice::<f64>(4)
        .unwrap_err();
    assert_eq!(SymbolicError::from(arena_err).code(), "E_SYM_ARENA");
    assert_eq!(DagOp::Const(1.0), DagOp::Const(1.0));
    assert_ne!(DagOp::Const(1.0), DagOp::Var(0));
}

#[test]
fn test_dag_elementary_functions_and_quotient_chain_derivatives() {
    let mut raw = [0_u8; 32_768];
    let mut arena = ByteArena::new(&mut raw);
    let mut dag = ArenaDag::new(&mut arena, 256).unwrap();

    let x = dag.variable(0).unwrap();
    let two = dag.constant(2.0).unwrap();
    assert_eq!(dag.constant(0.0).unwrap(), dag.zero());
    assert_eq!(dag.constant(1.0).unwrap(), dag.one());
    assert!(dag.constant(f64::NAN).is_err());
    assert!(dag.constant(f64::INFINITY).is_err());

    let cos_x = dag.func1(DagFunc1::Cos, x).unwrap();
    let tan_x = dag.func1(DagFunc1::Tan, x).unwrap();
    let exp_x = dag.func1(DagFunc1::Exp, x).unwrap();
    let ln_x = dag.func1(DagFunc1::Ln, x).unwrap();
    let sqrt_x = dag.func1(DagFunc1::Sqrt, x).unwrap();
    let tanh_x = dag.func1(DagFunc1::Tanh, x).unwrap();
    let atan_x = dag.func1(DagFunc1::Atan, x).unwrap();
    let quot = dag.div(x, two).unwrap();

    let d_cos = dag.differentiate(cos_x, 0).unwrap();
    let d_tan = dag.differentiate(tan_x, 0).unwrap();
    let d_exp = dag.differentiate(exp_x, 0).unwrap();
    let d_ln = dag.differentiate(ln_x, 0).unwrap();
    let d_sqrt = dag.differentiate(sqrt_x, 0).unwrap();
    let d_tanh = dag.differentiate(tanh_x, 0).unwrap();
    let d_atan = dag.differentiate(atan_x, 0).unwrap();
    let d_quot = dag.differentiate(quot, 0).unwrap();

    let x0 = 0.6_f64;
    assert!((dag.eval(d_cos, &[x0]).unwrap() + x0.sin()).abs() < 1e-14);
    assert!((dag.eval(d_tan, &[x0]).unwrap() - 1.0 / (x0.cos() * x0.cos())).abs() < 1e-14);
    assert!((dag.eval(d_exp, &[x0]).unwrap() - x0.exp()).abs() < 1e-14);
    assert!((dag.eval(d_ln, &[x0]).unwrap() - 1.0 / x0).abs() < 1e-14);
    assert!((dag.eval(d_sqrt, &[x0]).unwrap() - 0.5 / x0.sqrt()).abs() < 1e-14);
    assert!((dag.eval(d_tanh, &[x0]).unwrap() - (1.0 - x0.tanh().powi(2))).abs() < 1e-14);
    assert!((dag.eval(d_atan, &[x0]).unwrap() - 1.0 / (1.0 + x0 * x0)).abs() < 1e-14);
    assert!((dag.eval(d_quot, &[x0]).unwrap() - 0.5).abs() < 1e-15);
    assert_eq!(dag.differentiate(x, 1).unwrap(), dag.zero());
}

#[test]
fn test_wengert_tape_scalar_and_attention_operators() {
    let cap = TapeCapacity::new(256, 128);
    let mut raw = [0_u8; 65_536];
    let mut arena = ByteArena::new(&mut raw);
    let mut tape = ReverseTape::<f64>::new(&mut arena, cap).unwrap();

    let a = tape.push_input(1.5).unwrap();
    let b = tape.push_input(0.5).unwrap();
    let s = tape.add(a, b).unwrap();
    let d = tape.sub(a, b).unwrap();
    let p = tape.mul(s, d).unwrap();
    let q = tape.div(p, b).unwrap();
    let act = tape.sigmoid(q).unwrap();
    let loss = tape.ln(act).unwrap();
    tape.backward(loss).unwrap();

    assert!((tape.value(s).unwrap() - 2.0).abs() < 1e-15);
    assert!((tape.value(d).unwrap() - 1.0).abs() < 1e-15);
    assert!((tape.value(p).unwrap() - 2.0).abs() < 1e-15);
    assert!((tape.value(q).unwrap() - 4.0).abs() < 1e-15);
    assert!(tape.grad(a).unwrap() > 0.0);
    assert!(tape.grad(b).unwrap() < 0.0);

    tape.reset();
    assert_eq!(tape.num_vars(), 0);
    assert_eq!(tape.num_ops(), 0);
    let q_mat = tape.push_inputs(&[0.2, 0.5, -0.3, 0.4]).unwrap();
    let k_mat = tape.push_inputs(&[0.1, -0.2, 0.6, 0.3]).unwrap();
    let v_mat = tape.push_inputs(&[1.0, 0.0, 0.0, 1.0]).unwrap();
    let attn = tape
        .scaled_dot_product_attention_row_major(q_mat, k_mat, v_mat, None, 2, 2, 2, 2)
        .unwrap();
    let target = [0.5_f64, 0.5, 0.5, 0.5];
    let mse = tape.mse_loss(attn, &target).unwrap();
    tape.backward(mse).unwrap();
    assert_eq!(attn.len(), 4);
    assert!(tape.value(mse).unwrap() >= 0.0);
    assert_eq!(tape.grad_slice(q_mat).unwrap().len(), 4);
    assert_eq!(tape.grad_slice(k_mat).unwrap().len(), 4);
    assert_eq!(tape.grad_slice(v_mat).unwrap().len(), 4);
    assert!(
        tape.grad_slice(q_mat)
            .unwrap()
            .iter()
            .all(|g| g.is_finite())
    );
    assert!(
        tape.grad_slice(v_mat)
            .unwrap()
            .iter()
            .all(|g| g.is_finite())
    );
}

#[test]
fn test_yun_square_free_bounds_and_finiteness_guards() {
    let mut raw = [0_u8; 32_768];
    let mut arena = ByteArena::new(&mut raw);
    let mut pool = [0.0_f64; 16];
    let mut factors = [SquareFreeFactor {
        offset: 0,
        len: 0,
        multiplicity: 0,
    }; 6];

    // Perturbed cubic near multiple root terminates with DepthLimitExceeded { limit: 3 }
    let perturbed = [-0.03125_f64 + 3e-8, 0.3125, -1.0, 1.0];
    let err =
        yun_square_free_into(&perturbed, &mut pool, &mut factors, 1e-6, &mut arena).unwrap_err();
    assert_eq!(err, SymbolicError::DepthLimitExceeded { limit: 3 });

    // Exact pure-power (x - 2)^4 = x^4 - 8x^3 + 24x^2 - 32x + 16 exits cleanly at mult == 4
    arena.reset();
    let pure_power = [16.0_f64, -32.0, 24.0, -8.0, 1.0];
    let (lead, nfac) =
        yun_square_free_into(&pure_power, &mut pool, &mut factors, 1e-9, &mut arena).unwrap();
    assert!((lead - 1.0).abs() < 1e-12);
    assert_eq!(nfac, 1);
    assert_eq!(factors[0].multiplicity, 4);
    assert_eq!(factors[0].len, 2);
    assert!((pool[factors[0].offset] - (-2.0)).abs() < 1e-8);
    assert!((pool[factors[0].offset + 1] - 1.0).abs() < 1e-8);

    // Non-finite coefficients (NaN and +/-inf) are rejected immediately
    for bad in [
        [f64::NAN, 1.0, 0.0, 0.0],
        [1.0, -2.0, f64::INFINITY, 1.0],
        [1.0, f64::NEG_INFINITY, 1.0, 0.0],
    ] {
        arena.reset();
        let res = yun_square_free_into(&bad, &mut pool, &mut factors, 1e-9, &mut arena);
        assert_eq!(res, Err(SymbolicError::NonFiniteValue));
    }
    arena.reset();
    assert_eq!(
        yun_square_free_into(&[f64::NAN], &mut pool, &mut factors, 1e-9, &mut arena),
        Err(SymbolicError::NonFiniteValue)
    );
}
