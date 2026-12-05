// [cite:engine_symbolic]
//! Integration and `VerifiedAllocator` zero-heap-allocation tests for `engine_symbolic`.

#[cfg(feature = "std")]
#[global_allocator]
static ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

use engine_symbolic::{ByteArena, ReverseTape, TapeCapacity};

#[cfg(feature = "alloc")]
#[test]
fn test_zero_mul_plus_one_mul_lowers_to_single_loadvar_and_wgsl_x() {
    use engine_symbolic::{compile_simplified_with_vars, simplify_expr};
    use math_commons::ast::{Instruction, parse};

    let raw_expr = parse("0 * x + 1 * x").unwrap();
    let simplified = simplify_expr(&raw_expr).unwrap();
    assert_eq!(simplified.to_wgsl().unwrap(), "x");

    let compiled = compile_simplified_with_vars(&raw_expr, &["x"]).unwrap();
    assert_eq!(compiled.instructions(), &[Instruction::LoadVar(0)]);
    assert!((compiled.eval_slice(&[42.5]) - 42.5).abs() < 1e-15);
}

#[cfg(feature = "alloc")]
#[test]
fn test_third_order_dag_derivative_stays_within_256_instructions_and_matches_fd() {
    use engine_symbolic::{compile_derivative_with_vars, differentiate_expr};
    use math_commons::ast::{MAX_COMPILED_INSTRUCTIONS, parse};

    let f = parse("sin(x) * cos(x) * exp(x) * ln(x)").unwrap();
    let d3_expr = differentiate_expr(&f, "x", 3).unwrap();
    let compiled_d3 = compile_derivative_with_vars(&f, "x", 3, &["x"], &[]).unwrap();
    assert!(
        compiled_d3.instructions().len() <= MAX_COMPILED_INSTRUCTIONS,
        "3rd derivative instruction count {} exceeded {}",
        compiled_d3.instructions().len(),
        MAX_COMPILED_INSTRUCTIONS
    );
    assert!(!d3_expr.to_wgsl().unwrap().is_empty());

    // Cross-check against exact Leibniz reference (-2.150076593521935) and central stencil at x = 1.7
    const GOLDEN_D3_AT_1_7: f64 = -2.150_076_593_521_935;
    let g = |x: f64| x.sin() * x.cos() * x.exp() * x.ln();
    let x0 = 1.7_f64;
    let stencil3 = |step: f64| {
        (g(x0 + 2.0 * step) - 2.0 * g(x0 + step) + 2.0 * g(x0 - step) - g(x0 - 2.0 * step))
            / (2.0 * step * step * step)
    };
    let fd3 = (4.0 * stencil3(2e-3) - stencil3(4e-3)) / 3.0;
    let exact_d3 = compiled_d3.eval_slice(&[x0]);
    assert!(
        (exact_d3 - GOLDEN_D3_AT_1_7).abs() < 1e-13,
        "exact_d3={exact_d3}, golden={GOLDEN_D3_AT_1_7}"
    );
    assert!(
        (exact_d3 - fd3).abs() / exact_d3.abs().max(1.0) < 1e-6,
        "exact_d3={exact_d3}, fd3={fd3}"
    );
}

#[cfg(feature = "std")]
#[test]
fn test_zero_heap_allocations_for_dag_and_wengert_tape_under_verified_engine() {
    use engine_symbolic::{ArenaDag, dag_workspace_bytes, tape_workspace_bytes};
    use verified_engine::engine::VerifiedEngine;

    let mut dag_slab = vec![0_u8; dag_workspace_bytes(128)];
    let cap = TapeCapacity::new(256, 128);
    let mut tape_slab = vec![0_u8; tape_workspace_bytes::<f64>(cap)];

    let densities = [0.4_f64, 0.9, 1.3];
    let colors = [0.8_f64, 0.2, 0.1, 0.1, 0.7, 0.3, 0.2, 0.4, 0.9];
    let deltas = [0.25_f64, 0.35, 0.40];
    let seeds = [0.6_f64, -0.3, 0.8];

    let means = [0.1_f64, -0.2, -0.15, 0.25];
    let conics = [-0.6_f64, 0.05, -0.8, -0.5, -0.1, -0.7];
    let opacities = [0.65_f64, 0.55];
    let splat_colors = [0.9_f64, 0.2, 0.3, 0.1, 0.8, 0.4];

    let ((dag_val, ray_grad0, splat_grad0), _metrics) = VerifiedEngine::run_verified(|| {
        let mut dag_ws = ByteArena::new(&mut dag_slab);
        let mut dag = ArenaDag::new(&mut dag_ws, 128).unwrap();
        let x = dag.variable(0).unwrap();
        let x2 = dag.mul(x, x).unwrap();
        let dx2 = dag.differentiate(x2, 0).unwrap();
        let v = dag.eval(dx2, &[3.5]).unwrap();

        let mut tape_ws = ByteArena::new(&mut tape_slab);
        let mut tape = ReverseTape::<f64>::new(&mut tape_ws, cap).unwrap();
        let d_s = tape.push_inputs(&densities).unwrap();
        let c_s = tape.push_inputs(&colors).unwrap();
        let rgb = tape.volume_ray_march(d_s, c_s, &deltas, 1e-4).unwrap();
        tape.backward_with_grad(rgb, &seeds).unwrap();
        let rg0 = tape.grad(d_s.var(0)).unwrap();

        tape.reset();
        let m_s = tape.push_inputs(&means).unwrap();
        let con_s = tape.push_inputs(&conics).unwrap();
        let op_s = tape.push_inputs(&opacities).unwrap();
        let col_s = tape.push_inputs(&splat_colors).unwrap();
        let pix = tape
            .gaussian_splat_alpha_blend(m_s, con_s, op_s, col_s, [0.05, -0.05], 1e-4)
            .unwrap();
        tape.backward_with_grad(pix, &seeds).unwrap();
        let sg0 = tape.grad(m_s.var(0)).unwrap();

        (v, rg0, sg0)
    });

    assert!((dag_val - 7.0).abs() < 1e-14);
    assert!(ray_grad0.is_finite());
    assert!(splat_grad0.is_finite());
}

#[test]
fn test_volume_ray_march_finite_diff_parity() {
    let cap = TapeCapacity::new(256, 128);
    let mut tape_slab = [0_u8; 65_536];
    let mut ws = ByteArena::new(&mut tape_slab);
    let mut tape = ReverseTape::<f64>::new(&mut ws, cap).unwrap();

    let densities = [0.45_f64, 0.85, 1.15];
    let colors = [0.8_f64, 0.25, 0.15, 0.2, 0.7, 0.35, 0.3, 0.4, 0.85];
    let deltas = [0.2_f64, 0.3, 0.25];
    let seeds = [0.7_f64, -0.4, 0.5];

    let d_s = tape.push_inputs(&densities).unwrap();
    let c_s = tape.push_inputs(&colors).unwrap();
    let out = tape.volume_ray_march(d_s, c_s, &deltas, 1e-4).unwrap();
    tape.backward_with_grad(out, &seeds).unwrap();
    let ad_sigma: [f64; 3] = tape.grad_slice(d_s).unwrap().try_into().unwrap();

    let eps = 1e-6;
    for i in 0..3 {
        let mut dp = densities;
        let mut dm = densities;
        dp[i] += eps;
        dm[i] -= eps;
        tape.reset();
        let ds_p = tape.push_inputs(&dp).unwrap();
        let cs_p = tape.push_inputs(&colors).unwrap();
        let yp = tape.volume_ray_march(ds_p, cs_p, &deltas, 1e-4).unwrap();
        let vp: f64 = tape
            .values_slice(yp)
            .unwrap()
            .iter()
            .zip(seeds.iter())
            .map(|(a, b)| a * b)
            .sum();

        tape.reset();
        let ds_m = tape.push_inputs(&dm).unwrap();
        let cs_m = tape.push_inputs(&colors).unwrap();
        let ym = tape.volume_ray_march(ds_m, cs_m, &deltas, 1e-4).unwrap();
        let vm: f64 = tape
            .values_slice(ym)
            .unwrap()
            .iter()
            .zip(seeds.iter())
            .map(|(a, b)| a * b)
            .sum();
        let fd = (vp - vm) / (2.0 * eps);
        assert!((ad_sigma[i] - fd).abs() < 1e-8);
    }
}

#[test]
fn test_gaussian_splat_finite_diff_parity() {
    let cap = TapeCapacity::new(256, 128);
    let mut tape_slab = [0_u8; 65_536];
    let mut ws = ByteArena::new(&mut tape_slab);
    let mut tape = ReverseTape::<f64>::new(&mut ws, cap).unwrap();
    let seeds = [0.7_f64, -0.4, 0.5];
    let eps = 1e-6;

    let means = [0.12_f64, -0.18, -0.22, 0.14];
    let conics = [-0.65_f64, 0.08, -0.75, -0.55, -0.06, -0.7];
    let opacities = [0.6_f64, 0.5];
    let splat_colors = [0.85_f64, 0.25, 0.35, 0.15, 0.75, 0.45];
    let m_s = tape.push_inputs(&means).unwrap();
    let con_s = tape.push_inputs(&conics).unwrap();
    let op_s = tape.push_inputs(&opacities).unwrap();
    let col_s = tape.push_inputs(&splat_colors).unwrap();
    let pix = tape
        .gaussian_splat_alpha_blend(m_s, con_s, op_s, col_s, [0.05, -0.03], 1e-4)
        .unwrap();
    tape.backward_with_grad(pix, &seeds).unwrap();
    let ad_means: [f64; 4] = tape.grad_slice(m_s).unwrap().try_into().unwrap();

    for i in 0..4 {
        let mut mp = means;
        let mut mm = means;
        mp[i] += eps;
        mm[i] -= eps;
        tape.reset();
        let ms_p = tape.push_inputs(&mp).unwrap();
        let cs_p = tape.push_inputs(&conics).unwrap();
        let os_p = tape.push_inputs(&opacities).unwrap();
        let cls_p = tape.push_inputs(&splat_colors).unwrap();
        let yp = tape
            .gaussian_splat_alpha_blend(ms_p, cs_p, os_p, cls_p, [0.05, -0.03], 1e-4)
            .unwrap();
        let vp: f64 = tape
            .values_slice(yp)
            .unwrap()
            .iter()
            .zip(seeds.iter())
            .map(|(a, b)| a * b)
            .sum();

        tape.reset();
        let ms_m = tape.push_inputs(&mm).unwrap();
        let cs_m = tape.push_inputs(&conics).unwrap();
        let os_m = tape.push_inputs(&opacities).unwrap();
        let cls_m = tape.push_inputs(&splat_colors).unwrap();
        let ym = tape
            .gaussian_splat_alpha_blend(ms_m, cs_m, os_m, cls_m, [0.05, -0.03], 1e-4)
            .unwrap();
        let vm: f64 = tape
            .values_slice(ym)
            .unwrap()
            .iter()
            .zip(seeds.iter())
            .map(|(a, b)| a * b)
            .sum();
        let fd = (vp - vm) / (2.0 * eps);
        assert!((ad_means[i] - fd).abs() < 1e-8);
    }
}

#[test]
fn test_f32_tape_activations_and_linalg_pullbacks() {
    let cap = TapeCapacity::new(128, 64);
    let mut slab = [0_u8; 16_384];
    let mut ws = ByteArena::new(&mut slab);
    let mut tape = ReverseTape::<f32>::new(&mut ws, cap).unwrap();

    let w = tape
        .push_inputs(&[0.5_f32, -0.25, 0.75, 0.4, -0.6, 0.2])
        .unwrap();
    let x = tape.push_inputs(&[1.2_f32, -0.8, 0.5]).unwrap();
    let b = tape.push_inputs(&[0.1_f32, -0.2]).unwrap();
    let pre = tape.linear_col_major(w, x, Some(b), 2, 3).unwrap();
    let h_relu = tape.relu_slice(pre).unwrap();
    let h_lrelu = tape.leaky_relu_slice(pre, 0.1).unwrap();
    let h_sm = tape.softmax_slice(pre).unwrap();
    let sum_a = tape.add_slices(h_relu, h_lrelu).unwrap();
    let comb = tape.add_slices(sum_a, h_sm).unwrap();
    let loss = tape.mse_loss(comb, &[0.0_f32, 0.0]).unwrap();
    tape.backward(loss).unwrap();

    assert_eq!(pre.len(), 2);
    assert_eq!(h_relu.len(), 2);
    assert_eq!(h_lrelu.len(), 2);
    assert_eq!(h_sm.len(), 2);
    assert_eq!(sum_a.len(), 2);
    assert_eq!(comb.len(), 2);
    assert!(
        (tape.values_slice(h_sm).unwrap()[0] + tape.values_slice(h_sm).unwrap()[1] - 1.0).abs()
            < 1e-6
    );
    assert!(tape.value(loss).unwrap() > 0.0);
    assert_eq!(tape.grad_slice(w).unwrap().len(), 6);
    assert_eq!(tape.grad_slice(x).unwrap().len(), 3);
    assert_eq!(tape.grad_slice(b).unwrap().len(), 2);
    assert!(tape.grad_slice(w).unwrap().iter().all(|v| v.is_finite()));
    assert!(tape.grad_slice(x).unwrap().iter().all(|v| v.is_finite()));
    assert!(tape.grad_slice(b).unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn test_polynomial_utility_invariants() {
    use engine_symbolic::{
        poly_degree, poly_derivative_into, poly_effective_len, poly_make_monic, poly_max_norm,
    };

    let mut p = [4.0_f64, -8.0, 2.0, 0.0];
    assert_eq!(poly_effective_len(&p, 1e-12), 3);
    assert_eq!(poly_degree(&p, 1e-12), Some(2));
    assert_eq!(poly_degree(&[0.0_f64, 0.0], 1e-12), None);
    assert!((poly_max_norm(&p) - 8.0).abs() < 1e-15);

    let eff = poly_make_monic(&mut p, 3, 1e-12).unwrap();
    assert_eq!(eff, 3);
    assert!((p[0] - 2.0).abs() < 1e-15);
    assert!((p[1] + 4.0).abs() < 1e-15);
    assert!((p[2] - 1.0).abs() < 1e-15);

    let mut dp = [0.0_f64; 3];
    let nd = poly_derivative_into(&p[..eff], &mut dp, 1e-12).unwrap();
    assert_eq!(nd, 2);
    assert!((dp[0] + 4.0).abs() < 1e-15);
    assert!((dp[1] - 2.0).abs() < 1e-15);
    assert_eq!(poly_make_monic(&mut [0.0_f64, 0.0], 2, 1e-12).unwrap(), 0);
}
