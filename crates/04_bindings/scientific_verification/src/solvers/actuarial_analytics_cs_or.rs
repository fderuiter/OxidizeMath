use crate::mms::{SolverCertificate, ols_convergence_order};
use domain_actuarial::actuarial::mortality::{GompertzMakeham, ThieleConfig, solve_thiele_reserve};
use domain_analytics::analytics::demography::euler_lotka_intrinsic_rate;
use domain_cs::cs::vision::kabsch_umeyama_into;
use domain_engineering::engineering::{
    CuttingSpeed, MaterialConstant, ToolExponent, calculate_taylor_tool_life,
};
use domain_finance::finance::copula::{Correlation, GaussianCopula, Probability};
use domain_medicine::medicine::clinical_trials::survival_analysis::{Observation, kaplan_meier};
use domain_medicine::medicine::clinical_trials::types::SurvivalTime;
use domain_or::or::OrScratch;
use domain_or::or::inventory::solve_wagner_whitin;
use engine_opt::ScalarWorkspace;

fn certify_thiele_reserve() -> Result<SolverCertificate, String> {
    let sult = GompertzMakeham::soa_sult();
    let eval_reserve = |dt: f64| -> Result<f64, String> {
        let cfg = ThieleConfig {
            issue_age: 35.0,
            horizon: 10.0,
            dt,
            interest_rate: 0.05,
            face_benefit: 1_000_000.0,
        };
        let (_prem, traj) = solve_thiele_reserve(&sult, &cfg).map_err(|e| format!("{e}"))?;
        traj.last()
            .map(|pt| pt.reserve)
            .ok_or_else(|| "empty Thiele reserve trajectory".to_string())
    };
    let ref_val = eval_reserve(0.015_625)?;
    let hs = [0.5_f64, 0.25, 0.125];
    let mut errs = [0.0_f64; 3];
    for (idx, &dt) in hs.iter().enumerate() {
        errs[idx] = ((eval_reserve(dt)? - ref_val) / ref_val.abs().max(1.0)).abs();
    }
    Ok(SolverCertificate::evaluate(
        "ThieleReserveSolver",
        "domain_actuarial",
        3.5,
        ols_convergence_order(&hs, &errs),
        errs[2],
        1e-6,
    ))
}

fn certify_euler_lotka() -> Result<SolverCertificate, String> {
    let r_exact = 0.25_f64;
    let ages = [1.0, 2.0, 3.0];
    let lx = [0.8, 0.5, 0.2];
    let base_mx = [0.5, 0.8, 1.0];
    let mx = [
        base_mx[0] * (r_exact * ages[0]).exp(),
        base_mx[1] * (r_exact * ages[1]).exp(),
        base_mx[2] * (r_exact * ages[2]).exp(),
    ];
    let r_est = euler_lotka_intrinsic_rate(&ages, &lx, &mx).map_err(|e| format!("{e}"))?;
    let euler_residual = (0..3)
        .map(|i| lx[i] * mx[i] * (-r_est * ages[i]).exp())
        .sum::<f64>()
        - 1.0;
    let err = (r_est - r_exact).abs().max(euler_residual.abs());
    Ok(SolverCertificate::evaluate(
        "EulerLotkaSolver",
        "domain_analytics",
        0.0,
        1.0,
        err,
        1e-10,
    ))
}

fn certify_kabsch_umeyama() -> Result<SolverCertificate, String> {
    let theta = 0.7_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let rot_exact = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
    let scale_exact = 1.5_f64;
    let trans_exact = [2.0, -3.0, 4.5];
    let source = [
        [1.0, 0.0, 0.5],
        [0.0, 2.0, -1.0],
        [-1.5, 0.5, 1.0],
        [0.5, -1.0, 2.0],
    ];
    let target: Vec<[f64; 3]> = source
        .iter()
        .map(|p| {
            [
                scale_exact * (rot_exact[0] * p[0] + rot_exact[1] * p[1]) + trans_exact[0],
                scale_exact * (rot_exact[3] * p[0] + rot_exact[4] * p[1]) + trans_exact[1],
                scale_exact * p[2] + trans_exact[2],
            ]
        })
        .collect();
    let mut buf = [0.0_f64; 128];
    let mut ws = ScalarWorkspace::new(&mut buf);
    let tf = kabsch_umeyama_into(&source, &target, true, &mut ws).map_err(|e| format!("{e}"))?;
    let rot_err = tf
        .rotation
        .iter()
        .zip(rot_exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let trans_err = tf
        .translation
        .iter()
        .zip(trans_exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let err = rot_err
        .max(trans_err)
        .max((tf.scale - scale_exact).abs())
        .max(tf.rmse);
    Ok(SolverCertificate::evaluate(
        "KabschUmeyamaSolver",
        "domain_cs",
        0.0,
        1.0,
        err,
        1e-11,
    ))
}

fn certify_wagner_whitin() -> Result<SolverCertificate, String> {
    let demands = [10.0, 10.0, 10.0, 10.0];
    let mut scratch = OrScratch::with_capacity(1024);
    let res = solve_wagner_whitin(&demands, 50.0, 2.0, &mut scratch).map_err(|e| format!("{e}"))?;
    let exact_cost = 140.0_f64;
    let total_ordered: f64 = res.orders.iter().sum();
    let err = (res.total_cost - exact_cost)
        .abs()
        .max((total_ordered - 40.0).abs());
    Ok(SolverCertificate::evaluate(
        "WagnerWhitinSolver",
        "domain_or",
        0.0,
        1.0,
        err,
        1e-12,
    ))
}

fn certify_taylor_tool_life() -> Result<SolverCertificate, String> {
    let c_mat = MaterialConstant::new(120.0).map_err(|e| format!("{e:?}"))?;
    let n_exp = ToolExponent::new(0.25).map_err(|e| format!("{e:?}"))?;
    let v = CuttingSpeed::new(60.0).map_err(|e| format!("{e:?}"))?;
    let t = calculate_taylor_tool_life(v, c_mat, n_exp).value();
    let err = (t - 16.0)
        .abs()
        .max((v.value() * t.powf(0.25) - 120.0).abs());
    Ok(SolverCertificate::evaluate(
        "TaylorToolLifeSolver",
        "domain_engineering",
        0.0,
        1.0,
        err,
        1e-12,
    ))
}

fn certify_gaussian_copula() -> Result<SolverCertificate, String> {
    let cop = GaussianCopula::bivariate(Correlation::new(0.0).map_err(|e| format!("{e:?}"))?)
        .map_err(|e| format!("{e:?}"))?;
    let u = Probability::new(0.4).map_err(|e| format!("{e:?}"))?;
    let v = Probability::new(0.6).map_err(|e| format!("{e:?}"))?;
    let cdf = cop.cdf(&[u, v]).map_err(|e| format!("{e:?}"))?;
    let err = (cdf.value() - 0.24).abs();
    Ok(SolverCertificate::evaluate(
        "GaussianCopulaSolver",
        "domain_finance",
        0.0,
        1.0,
        err,
        1e-9,
    ))
}

fn certify_kaplan_meier() -> Result<SolverCertificate, String> {
    let obs: Vec<Observation> = [1.0, 2.0, 3.0, 4.0]
        .iter()
        .map(|&t| {
            Ok(Observation {
                time: SurvivalTime::new(t).map_err(|e| format!("{e:?}"))?,
                event_occurred: true,
            })
        })
        .collect::<Result<_, String>>()?;
    let curve = kaplan_meier(&obs);
    let expected = [0.75, 0.5, 0.25, 0.0];
    let err = curve
        .iter()
        .zip(expected.iter())
        .map(|(pt, &ex)| (pt.survival_probability - ex).abs())
        .fold(0.0_f64, f64::max);
    Ok(SolverCertificate::evaluate(
        "KaplanMeierSolver",
        "domain_medicine",
        0.0,
        1.0,
        err,
        1e-12,
    ))
}

/// Certifies actuarial, analytics, cs, engineering, finance, medicine, and or solvers (7 solvers).
pub(super) fn certify_actuarial_analytics_cs_or() -> Result<Vec<SolverCertificate>, String> {
    Ok(vec![
        certify_thiele_reserve()?,
        certify_euler_lotka()?,
        certify_kabsch_umeyama()?,
        certify_wagner_whitin()?,
        certify_taylor_tool_life()?,
        certify_gaussian_copula()?,
        certify_kaplan_meier()?,
    ])
}

#[cfg(test)]
mod tests {
    use crate::solvers::verify_all_solvers;
    use oxidize_traceability::traceability::CERTIFIED_SOLVER_COUNT;
    use std::collections::BTreeSet;

    #[test]
    fn verify_all_solvers_covers_all_domain_crates_with_accurate_labels() {
        let certs = verify_all_solvers().expect("all Tier 1 solver certificates must pass");
        assert_eq!(certs.len(), CERTIFIED_SOLVER_COUNT);
        let crates: BTreeSet<&str> = certs.iter().map(|c| c.crate_name).collect();
        assert!(
            !crates.contains("domain_applied"),
            "mislabeled domain_applied must not appear"
        );
        for dom in [
            "domain_actuarial",
            "domain_ai",
            "domain_analytics",
            "domain_biology",
            "domain_climate",
            "domain_cs",
            "domain_economics",
            "domain_engineering",
            "domain_epidemiology",
            "domain_finance",
            "domain_medicine",
            "domain_or",
            "domain_physics",
        ] {
            assert!(
                crates.contains(dom),
                "missing Tier 1 certificate for `{dom}` (found: {crates:?})"
            );
        }
    }
}
