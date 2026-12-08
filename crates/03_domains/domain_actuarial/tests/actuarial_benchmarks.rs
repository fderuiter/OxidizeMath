//! Exact actuarial benchmark and zero-allocation verification tests for `domain_actuarial`.
#![cfg(feature = "alloc")]

use approx::assert_relative_eq;
use domain_actuarial::actuarial::evt::{
    ClaytonCopula, GevDistribution, GpdDistribution, GumbelCopula, StudentTCopula,
    compare_tail_crash_copulas, fit_gev_pwm, fit_gpd_pwm, pot_var_tvar,
};
use domain_actuarial::actuarial::mortality::{
    ConstantHazard, GompertzMakeham, LifeTable, SurvivalObservation, ThieleConfig,
    ThieleTrajectoryPoint, fit_lee_carter, fit_lee_carter_into, greenwood_survival,
    greenwood_survival_into, solve_thiele_reserve, solve_thiele_reserve_into,
};
use domain_actuarial::actuarial::reserving::{
    CredibilityClass, LossTriangle, bornhuetter_ferguson, buhlmann_rate,
    buhlmann_straub_credibility, mack_chain_ladder, mack_chain_ladder_into,
};
use domain_actuarial::actuarial::risk::{
    FrequencyLaw, ParetoSeverity, exponential_ruin_exact, panjer_recursion, panjer_recursion_into,
    panjer_summary, pollaczek_khinchine_pareto_ruin, pollaczek_khinchine_ruin_into,
    stop_loss_net_premium, xl_layer_expected_loss,
};
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

fn run_zero_alloc<T, F: FnOnce() -> T>(f: F) -> T {
    let (res, metrics) = VerifiedEngine::run_verified(f);
    assert_eq!(metrics.heap_allocations, 0, "Expected 0 heap allocations");
    assert_eq!(metrics.allocated_bytes, 0, "Expected 0 allocated bytes");
    res
}

#[test]
fn test_gompertz_makeham_a35_and_reserves_benchmark() {
    let law = GompertzMakeham::soa_sult();
    let table = LifeTable::from_gompertz_makeham(&law, 0, 130, 100_000.0).unwrap();
    let nsp_35 = table.whole_life_nsp(35, 0.05).unwrap() * 1_000_000.0;
    let res_20_35 = table.net_level_reserve(35, 20, 0.05).unwrap() * 1_000_000.0;

    assert!((nsp_35 - 96_534.59).abs() < 0.05, "A_35 = {nsp_35:.2}");
    assert!(
        (res_20_35 - 153_530.90).abs() < 0.05,
        "20V35 = {res_20_35:.2}"
    );

    let ddot = table.annuity_due(35, 0.05).unwrap();
    let imm = table.annuity_immediate(35, 0.05).unwrap();
    assert_relative_eq!(ddot - imm, 1.0, epsilon = 1e-12);

    // Constant hazard baseline yields zero reserve at every duration (large horizon omega=220).
    let flat = ConstantHazard::new(0.005).unwrap();
    let flat_table = LifeTable::from_law(&flat, 0, 220, 100_000.0).unwrap();
    assert!(flat_table.net_level_reserve(35, 20, 0.05).unwrap() < 1e-3);
}

#[test]
fn test_thiele_continuous_reserve_20v35_and_zero_alloc() {
    let law = GompertzMakeham::soa_sult();
    let cfg = ThieleConfig {
        issue_age: 35.0,
        face_benefit: 1_000_000.0,
        interest_rate: 0.05,
        dt: 0.01,
        horizon: 20.0,
    };
    let (_prem, traj) = solve_thiele_reserve(&law, &cfg).unwrap();
    let v20 = traj.last().unwrap().reserve;
    assert!((v20 - 157_728.30).abs() < 0.25, "Thiele 20V35 = {v20:.2}");

    let mut scratch = vec![ThieleTrajectoryPoint::default(); 2001];
    let (_p2, written) =
        run_zero_alloc(|| solve_thiele_reserve_into(&law, &cfg, &mut scratch)).unwrap();
    assert_eq!(written, 2001);
    assert_relative_eq!(scratch[2000].reserve, v20, epsilon = 1e-9);
}

#[test]
fn test_lee_carter_fit_and_greenwood_se_zero_alloc() {
    // Exact rank-1 log-mortality matrix: ln(m_{x,t}) = a_x + b_x * k_t
    let a: [f64; 4] = [-6.0, -5.0, -4.0, -3.0];
    let b: [f64; 4] = [0.1, 0.2, 0.3, 0.4];
    let k: [f64; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let mut rates = Vec::with_capacity(20);
    for i in 0..4 {
        for &kj in &k {
            rates.push((a[i] + b[i] * kj).exp());
        }
    }
    let fit = fit_lee_carter(&rates, 4, 5).unwrap();
    assert_relative_eq!(fit.b_x.iter().sum::<f64>(), 1.0, epsilon = 1e-9);
    assert_relative_eq!(fit.kappa_t.iter().sum::<f64>(), 0.0, epsilon = 1e-9);
    for i in 0..4 {
        for j in 0..5 {
            assert_relative_eq!(
                fit.predicted_rate(i, j).unwrap(),
                rates[i * 5 + j],
                max_relative = 1e-8
            );
        }
    }

    let (mut ao, mut bo, mut ko, mut zs) = ([0.0; 4], [0.0; 4], [0.0; 5], [0.0; 20]);
    run_zero_alloc(|| fit_lee_carter_into(&rates, 4, 5, &mut ao, &mut bo, &mut ko, &mut zs))
        .unwrap();

    // Greenwood survival SE test
    let obs = [
        SurvivalObservation {
            time: 1.0,
            event_occurred: true,
        },
        SurvivalObservation {
            time: 2.0,
            event_occurred: true,
        },
        SurvivalObservation {
            time: 2.0,
            event_occurred: false,
        },
        SurvivalObservation {
            time: 3.0,
            event_occurred: true,
        },
        SurvivalObservation {
            time: 4.0,
            event_occurred: false,
        },
    ];
    let curve = greenwood_survival(&obs).unwrap();
    // At t=1: n=5, d=1 => S=0.8, var = 0.8^2 * 1/(5*4) = 0.032, se = sqrt(0.032)
    assert_relative_eq!(curve[0].survival, 0.8, epsilon = 1e-12);
    assert_relative_eq!(curve[0].greenwood_variance, 0.032, epsilon = 1e-12);
    assert_relative_eq!(curve[0].greenwood_se, 0.032_f64.sqrt(), epsilon = 1e-12);

    let mut s_buf = [SurvivalObservation::default(); 5];
    let mut g_buf = [domain_actuarial::actuarial::mortality::GreenwoodPoint::default(); 5];
    let written = run_zero_alloc(|| greenwood_survival_into(&obs, &mut s_buf, &mut g_buf)).unwrap();
    assert_eq!(written, curve.len());
}

#[test]
fn test_panjer_pollaczek_khinchine_and_reinsurance() {
    let sev = [0.0, 0.5, 0.3, 0.2];
    let pmf = panjer_recursion(FrequencyLaw::Poisson { lambda: 2.0 }, &sev, 30).unwrap();
    let summary = panjer_summary(&pmf, 1.0).unwrap();
    // Exact E[S] = lambda * E[X] = 2.0 * (0.5*1 + 0.3*2 + 0.2*3) = 3.4
    assert_relative_eq!(summary.mean, 3.4, epsilon = 1e-4);
    assert!(summary.captured_mass > 0.9999);

    let mut scratch_pmf = [0.0; 31];
    run_zero_alloc(|| {
        panjer_recursion_into(
            FrequencyLaw::NegativeBinomial { r: 3.0, p: 0.6 },
            &sev,
            &mut scratch_pmf,
        )
    })
    .unwrap();
    assert!(scratch_pmf.iter().sum::<f64>() > 0.99);

    let xl = xl_layer_expected_loss(&pmf, 1.0, 2.0, 4.0).unwrap();
    assert!(xl.expected_ceded_loss > 0.0 && xl.rate_on_line < 1.0);
    let sl = stop_loss_net_premium(&pmf, 1.0, 2.0, 3.4).unwrap();
    assert!(sl.expected_ceded_loss >= xl.expected_ceded_loss);

    // Pollaczek-Khinchine exponential exact verification
    let exact = exponential_ruin_exact(10.0, 0.25, 1.0).unwrap();
    let mut fe = vec![0.0; 401];
    let mut gm = vec![0.0; 401];
    let pk_exp = run_zero_alloc(|| {
        pollaczek_khinchine_ruin_into(10.0, 0.25, 400, |x| (-x).exp(), &mut fe, &mut gm)
    })
    .unwrap();
    assert_relative_eq!(
        pk_exp.ruin_probability,
        exact.ruin_probability,
        epsilon = 5e-4
    );

    // Heavy-tailed Pareto ruin recovers 0.5100% benchmark (alpha=3.0, scale=2.0, theta=0.25, u=76.0)
    let pareto = ParetoSeverity::new(3.0, 2.0).unwrap();
    let pk_pareto = pollaczek_khinchine_pareto_ruin(pareto, 76.0, 0.25, 400).unwrap();
    assert!(
        (pk_pareto.ruin_probability - 0.0051).abs() < 3e-4,
        "Pareto ruin = {:.6}",
        pk_pareto.ruin_probability
    );
    // Exponential ruin with same mean=1.0 at u=76.0 is ~2e-7 (dramatically understates heavy-tailed ruin!)
    let exp_same_mean = exponential_ruin_exact(76.0, 0.25, pareto.mean()).unwrap();
    assert!(pk_pareto.ruin_probability > 1000.0 * exp_same_mean.ruin_probability);
}

#[test]
fn test_mack_chain_ladder_bf_and_buhlmann_straub() {
    let tri = LossTriangle::benchmark_4x4();
    let cl = mack_chain_ladder(&tri).unwrap();
    assert_relative_eq!(cl.total_paid, 11_710.0, epsilon = 1e-6);
    assert!(
        (cl.total_ibnr - 5_563.0).abs() < 0.05,
        "IBNR = {:.2}",
        cl.total_ibnr
    );
    assert!(cl.total_se > 0.0);

    let (mut f, mut s2, mut u, mut ib, mut se, mut full) =
        ([0.0; 3], [0.0; 3], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 16]);
    run_zero_alloc(|| {
        mack_chain_ladder_into(&tri, &mut f, &mut s2, &mut u, &mut ib, &mut se, &mut full)
    })
    .unwrap();

    let bf = bornhuetter_ferguson(&tri, &[3900.0, 4200.0, 4400.0, 4800.0]).unwrap();
    assert!(bf.total_ibnr > 0.0 && bf.total_ultimate > cl.total_paid);

    // Bühlmann benchmark: w=20, k=100, cell_mean=2500, collective=500 => Z=16.67%, rate=$833.33
    let (z, rate) = buhlmann_rate(2500.0, 500.0, 20.0, 100.0).unwrap();
    assert_relative_eq!(z, 1.0 / 6.0, epsilon = 1e-12);
    assert!((rate - 833.333_333_3).abs() < 1e-4);

    let classes = [
        CredibilityClass {
            observations: &[480.0, 520.0, 500.0],
            weights: &[10.0, 12.0, 8.0],
        },
        CredibilityClass {
            observations: &[900.0, 950.0, 880.0],
            weights: &[15.0, 15.0, 10.0],
        },
        CredibilityClass {
            observations: &[2400.0, 2600.0],
            weights: &[10.0, 10.0],
        },
    ];
    let bs = buhlmann_straub_credibility(&classes).unwrap();
    assert!(bs.epv > 0.0 && bs.vhm > 0.0 && bs.k > 0.0);
    assert_eq!(bs.credibility_rates.len(), 3);
}

#[test]
fn test_evt_gev_gpd_scr_pml_and_tail_copulas() {
    // GEV PWM recovery
    let gev_true = GevDistribution::new(10.0, 3.0, 0.2).unwrap();
    let sample: Vec<f64> = (1..=50)
        .map(|i| gev_true.quantile((i as f64 - 0.5) / 50.0).unwrap())
        .collect();
    let gev_fit = fit_gev_pwm(&sample).unwrap();
    assert_relative_eq!(gev_fit.mu, 10.0, epsilon = 0.5);
    assert_relative_eq!(gev_fit.sigma, 3.0, epsilon = 0.5);

    // GPD 99.5% SCR ($77.47M) and 99.6% PML ($85.64M)
    // With u = 10.0M, zeta_u = 0.20, sigma = 8.0M, xi = 0.40:
    let gpd = GpdDistribution::new(8.0, 0.40).unwrap();
    let scr_995 = gpd.var_at(10.0, 0.20, 0.995).unwrap();
    let pml_996 = gpd.var_at(10.0, 0.20, 0.996).unwrap();
    assert!((scr_995 - 77.47).abs() < 0.10, "99.5% SCR = {scr_995:.2}M");
    assert!((pml_996 - 85.64).abs() < 0.15, "99.6% PML = {pml_996:.2}M");
    let tvar_995 = gpd.tvar_at(10.0, 0.20, 0.995).unwrap();
    assert!(tvar_995 > scr_995);

    // POT fit on a 50-year catalog
    let mut catalog = vec![5.0; 40];
    for i in 1..=10 {
        let p = (i as f64 - 0.5) / 10.0;
        let y = (gpd.sigma / gpd.xi) * ((1.0 - p).powf(-gpd.xi) - 1.0);
        catalog.push(10.0 + y);
    }
    let pot = pot_var_tvar(&catalog, 10.0, 0.995).unwrap();
    assert_eq!(pot.n_exceedances, 10);
    assert!(pot.var > *catalog.last().unwrap());
    assert!(fit_gpd_pwm(&[1.0, 2.5, 4.0, 8.0, 15.0]).is_ok());

    // Tail-dependent copulas: d=4, rho=0.45, nu=4, q=0.005
    let cmp = compare_tail_crash_copulas(4, 0.45, 4.0, 0.005).unwrap();
    assert!(
        (cmp.clayton - 9.80e-4).abs() < 1e-5,
        "Clayton = {:.4e}",
        cmp.clayton
    );
    assert!(
        (cmp.clayton_amplification - 38.81).abs() < 0.25,
        "Clayton amp = {:.2}x",
        cmp.clayton_amplification
    );
    assert!(
        cmp.student_t > 2.8e-4 && cmp.student_t < 3.8e-4,
        "Student-t(4) = {:.4e}",
        cmp.student_t
    );
    let clayton = ClaytonCopula::from_gaussian_rho(0.45).unwrap();
    let gumbel = GumbelCopula::from_gaussian_rho(0.45).unwrap();
    let st = StudentTCopula::new(4.0, 0.45).unwrap();
    assert!(clayton.lower_tail_dependence() > 0.4);
    assert!(gumbel.upper_tail_dependence() > 0.3);
    assert!(st.tail_dependence() > 0.2);
}
