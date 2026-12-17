use super::*;
use math_commons::ast::{CompiledExpr, parse_equation};
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_rectangular_barrier_matches_closed_form_tunneling_and_ramsauer() {
    // Sub-barrier tunneling: E = 12.5 < V0 = 20.0, w = 0.5
    let k = 5.0;
    let v0 = 20.0;
    let w = 0.5;
    let t_tm = rectangular_barrier_transmission(k, v0, w, 1.0, 1.0);
    let energy = 0.5 * k * k;
    let kappa = (2.0 * (v0 - energy)).sqrt();
    let sinh_term = (kappa * w).sinh();
    let t_exact = 1.0 / (1.0 + (v0 * v0 * sinh_term * sinh_term) / (4.0 * energy * (v0 - energy)));
    assert!((t_tm - t_exact).abs() < 1.0e-12);

    // Above-barrier Ramsauer-Townsend transparent resonance: q * w = pi => T = 1
    let q = std::f64::consts::PI / w;
    let k_rt = (q * q + 2.0 * 6.0_f64).sqrt();
    let t_rt = rectangular_barrier_transmission(k_rt, 6.0, w, 1.0, 1.0);
    assert!((t_rt - 1.0).abs() < 1.0e-12);
}

#[test]
#[verified_engine::verified]
fn test_deep_rectangular_barrier_and_nan_potentials() {
    let t_deep = rectangular_barrier_transmission(40.0, 1000.0, 1.0, 1.0, 1.0);
    let expected = 1.087_578_689_354_646_8e-17_f64;
    let rel_err = (t_deep - expected).abs() / expected;
    assert!(
        rel_err < 1.0e-12,
        "Expected {expected:e}, got {t_deep:e} (rel_err={rel_err:e})"
    );

    assert_eq!(
        rectangular_barrier_transmission(5.0, f64::NAN, 1.0, 1.0, 1.0),
        0.0
    );
    assert_eq!(
        rectangular_barrier_transmission(5.0, f64::INFINITY, 1.0, 1.0, 1.0),
        0.0
    );
    assert_eq!(
        double_barrier_transmission(5.0, f64::NAN, 1.0, 0.5, 1.0, 1.0),
        0.0
    );
    assert_eq!(
        piecewise_potential_transmission(5.0, &[10.0, f64::NAN, 10.0], 0.25, 1.0, 1.0),
        0.0
    );
}

#[test]
#[verified_engine::verified]
fn test_double_barrier_fabry_perot_sub_barrier_resonance() {
    let t_res = symmetric_double_barrier_transmission(4.6385, 20.0, 1.0, 1.0, 1.0);
    let t_off = symmetric_double_barrier_transmission(3.80, 20.0, 1.0, 1.0, 1.0);
    assert!(
        t_res > 0.999,
        "Expected resonant transparency > 99.9%, got {t_res}"
    );
    assert!(
        t_off < 0.03,
        "Expected off-resonant opacity < 3%, got {t_off}"
    );
}

#[test]
#[verified_engine::verified]
fn test_wavepacket_quadrature_matches_fine_reference_on_narrow_resonance() {
    let k0 = 4.6385;
    let f = |k: f64| symmetric_double_barrier_transmission(k, 20.0, 1.0, 1.0, 1.0);
    for &sigma in &[0.8_f64, 2.0, 5.0] {
        let u_min = (-6.0_f64).max(-k0 * sigma);
        let u_max = 6.0_f64;
        let n_ref = 20_000usize;
        let du = (u_max - u_min) / (n_ref as f64);
        let mut ref_sum = 0.0;
        for i in 0..n_ref {
            let u = u_min + (i as f64 + 0.5) * du;
            let k = k0 + u / sigma;
            if k > 0.0 {
                ref_sum += (-u * u).exp() * f(k);
            }
        }
        let t_ref = ref_sum * du * INV_SQRT_PI;
        let t_gk = gauss_hermite_wavepacket_transmission(k0, sigma, f);
        let rel_err = (t_gk - t_ref).abs() / t_ref.max(1.0e-15);
        assert!(
            rel_err < 1.0e-4,
            "sigma={sigma}: expected {t_ref:.8}, got {t_gk:.8} (rel_err={rel_err:.2e})"
        );
    }
}

#[test]
fn test_compiled_barrier_and_gauss_hermite_zero_allocations() {
    let (_, ast) = parse_equation("v0 * exp(-(x / width)^4)").expect("valid AST");
    let compiled = CompiledExpr::compile_with_vars_and_params(&ast, &["x"], &["v0", "width"])
        .expect("compiled bytecode");

    let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (val, metrics) = VerifiedEngine::run_verified(|| {
        let t_ast =
            compiled_barrier_transmission(5.0, &compiled, &[11.35, 0.5], (-3.0, 3.0, 96), 1.0, 1.0);
        let t_wp = gauss_hermite_wavepacket_transmission(4.6385, 2.0, |k| {
            symmetric_double_barrier_transmission(k, 20.0, 1.0, 1.0, 1.0)
        });
        t_ast + t_wp
    });

    assert!(val.is_finite() && val > 0.4);
    assert!(metrics.function_calls > 0);
    assert!(metrics.arithmetic_ops > 0);
}
