use super::*;
use math_memory::OwnedByteArena;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_leslie_and_euler_lotka_renewal_identity_zero_alloc() {
    let fertilities = [0.0, 1.4, 1.1, 0.4];
    let survivals = [0.85, 0.75, 0.55];
    let leslie = LeslieMatrix::new(&fertilities, &survivals).unwrap();
    let mut arena = OwnedByteArena::with_capacity(leslie_workspace_bytes(4));
    let mut stable = [0.0_f64; 4];

    // Corresponding Euler-Lotka life table: l_0 = 1, l_1 = P_0, l_2 = P_0 P_1, l_3 = P_0 P_1 P_2
    let ages = [1.0, 2.0, 3.0, 4.0];
    let lx = [
        1.0,
        survivals[0],
        survivals[0] * survivals[1],
        survivals[0] * survivals[1] * survivals[2],
    ];

    let ((growth, el), metrics) = VerifiedEngine::run_verified(|| {
        let growth = leslie
            .dominant_eigen_into(&mut arena, &mut stable, 300, 1e-12)
            .unwrap();
        let el = euler_lotka_summary(&ages, &lx, &fertilities).unwrap();
        (growth, el)
    });
    assert_eq!(metrics.heap_allocations, 0);

    // Dominant eigenvalue of Leslie matrix must equal exp(r) from Euler-Lotka!
    assert!((growth.lambda - el.finite_rate).abs() < 1e-9);
    assert!((growth.intrinsic_rate - el.intrinsic_rate).abs() < 1e-9);
    assert!(el.net_reproductive_rate > 1.0);
    assert!(el.mean_generation_time > 1.5 && el.mean_generation_time < 4.0);
}

#[test]
#[verified_engine::verified]
fn test_lee_carter_svd_and_multi_decade_65_plus_survival_gains() {
    // 5 elderly age groups (65-69, 70-74, 75-79, 80-84, 85-89) x 6 decades with ~1.5%/yr mortality decline
    let base_rates: [f64; 5] = [0.018, 0.030, 0.052, 0.090, 0.155];
    let sensitivities = [0.24, 0.22, 0.20, 0.18, 0.16];
    let ages = base_rates.len();
    let years = 6usize;
    let mut table = [0.0_f64; 30];
    for x in 0..ages {
        for t in 0..years {
            let k = -0.15 * (t as f64);
            let idx = math_scalars::flatten_2d_index(t, x, years);
            table[idx] = (base_rates[x].ln() + sensitivities[x] * k).exp();
        }
    }

    let mut arena = OwnedByteArena::with_capacity(lee_carter_workspace_bytes(ages, years));
    let mut a_out = [0.0_f64; 5];
    let mut b_out = [0.0_f64; 5];
    let mut k_out = [0.0_f64; 6];

    let ((drift, explained), metrics) = VerifiedEngine::run_verified(|| {
        lee_carter_fit_into(
            &table, ages, years, &mut arena, &mut a_out, &mut b_out, &mut k_out,
        )
        .unwrap()
    });
    assert_eq!(metrics.heap_allocations, 0);

    assert!(explained > 0.999);
    assert!(drift < 0.0);
    assert!((b_out.iter().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(k_out.iter().sum::<f64>().abs() < 1e-10);

    let model = LeeCarterModel::fit(&table, ages, years, &mut arena).unwrap();
    let mut rates_now = [0.0_f64; 5];
    let mut rates_20y = [0.0_f64; 5];
    model.forecast_rates_into(0.0, &mut rates_now).unwrap();
    model.forecast_rates_into(20.0, &mut rates_20y).unwrap();
    let surv_now = cohort_survival_from_rates(&rates_now, 5.0).unwrap();
    let surv_20y = cohort_survival_from_rates(&rates_20y, 5.0).unwrap();
    assert!(surv_20y > surv_now + 0.05);
}
