#![doc = include_str!("../README.md")]
#![no_std]
// [cite:actuarial_mathematics]

#[cfg(feature = "alloc")]
extern crate alloc;

/// Actuarial science solvers covering mortality, collective risk, loss reserving, and EVT.
///
/// ```rust
/// # use domain_actuarial::__doctest_facade as oxidizemath;
/// use oxidizemath::actuarial::evt::GpdDistribution;
///
/// let gpd = GpdDistribution::new(8.0, 0.40).unwrap();
/// let scr = gpd.var_at(10.0, 0.20, 0.995).unwrap();
/// assert!((scr - 77.47).abs() < 0.10);
/// ```
pub mod actuarial;
/// Typed `#![no_std]` actuarial error diagnostics.
pub mod error;

/// Convenience re-exports of core `domain_actuarial` modules and error types.
pub mod prelude {
    pub use crate::actuarial::*;
    pub use crate::error::ActuarialError;
}

/// Hidden facade re-exporting workspace modules under `oxidizemath` / `math_explorer` for doctests.
#[doc(hidden)]
pub mod __doctest_facade {
    /// Doctest error re-exports.
    pub mod error {
        pub use crate::error::ActuarialError;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::actuarial::*;
        pub use crate::error::ActuarialError;
    }
    pub use crate::actuarial;
}

#[allow(unused_macros)]
macro_rules! theory_verification {
    (module = $mod_name:expr, constants = {}, test = $body:block) => {
        #[cfg(all(test, feature = "alloc"))]
        #[test]
        fn verify_actuarial_theory_invariants() $body
    };
}

#[cfg(all(test, feature = "alloc"))]
fn check_mortality_and_risk_invariants() {
    use crate::actuarial::mortality::{
        GompertzMakeham, LifeTable, ThieleConfig, solve_thiele_reserve,
    };
    use crate::actuarial::risk::{
        FrequencyLaw, ParetoSeverity, exponential_ruin_exact, panjer_recursion,
        pollaczek_khinchine_pareto_ruin,
    };

    let sult = GompertzMakeham::soa_sult();
    let table = LifeTable::from_gompertz_makeham(&sult, 0, 120, 100_000.0).unwrap();
    let a35 = table.whole_life_nsp(35, 0.05).unwrap() * 1_000_000.0;
    let ann35 = table.annuity_due(35, 0.05).unwrap();
    let v20 = table.net_level_reserve(35, 20, 0.05).unwrap() * 1_000_000.0;
    assert!((a35 - 96_534.59).abs() < 0.05);
    assert!(ann35 > 18.0 && ann35 < 20.0);
    assert!((v20 - 153_530.90).abs() < 0.05);

    let cfg = ThieleConfig {
        issue_age: 35.0,
        horizon: 20.0,
        dt: 0.25,
        interest_rate: 0.05,
        face_benefit: 1_000_000.0,
    };
    let (prem, traj) = solve_thiele_reserve(&sult, &cfg).unwrap();
    assert!(prem > 0.0 && prem < 10_000.0);
    assert_eq!(traj.len(), 81);
    assert!((traj.last().unwrap().reserve - 157_728.30).abs() < 0.10);
    assert!(traj[0].reserve.abs() < 1e-12);
    assert!(traj[0].survival_probability > 0.999_999);

    let pmf =
        panjer_recursion(FrequencyLaw::Poisson { lambda: 2.0 }, &[0.0, 0.5, 0.5], 20).unwrap();
    let pmf_sum: f64 = pmf.iter().sum();
    assert!(pmf_sum > 0.99 && pmf_sum <= 1.0 + 1e-12);
    let pareto = ParetoSeverity::new(3.0, 2.0).unwrap();
    assert!((pareto.mean() - 1.0).abs() < 1e-12);
    let pk = pollaczek_khinchine_pareto_ruin(pareto, 76.0, 0.25, 400).unwrap();
    let ex = exponential_ruin_exact(76.0, 0.25, pareto.mean()).unwrap();
    assert!((pk.ruin_probability - 0.0051).abs() < 3e-4);
    assert!(pk.ruin_probability > 1000.0 * ex.ruin_probability);
    assert!(ex.ruin_probability > 0.0 && ex.ruin_probability < 1e-5);
}

#[cfg(all(test, feature = "alloc"))]
fn check_reserving_and_evt_invariants() {
    use crate::actuarial::evt::{GpdDistribution, compare_tail_crash_copulas};
    use crate::actuarial::reserving::{LossTriangle, buhlmann_rate, mack_chain_ladder};

    let tri = LossTriangle::benchmark_4x4();
    let cl = mack_chain_ladder(&tri).unwrap();
    assert!((cl.total_paid - 11_710.0).abs() < 1e-6);
    assert!((cl.total_ibnr - 5_563.0).abs() < 0.05);
    assert!((cl.total_ultimate - 17_273.0).abs() < 0.05);
    assert!(cl.total_se > 0.0);
    let (z, rate) = buhlmann_rate(2500.0, 500.0, 20.0, 100.0).unwrap();
    assert!((z - 1.0 / 6.0).abs() < 1e-12);
    assert!((rate - 833.333_333_333).abs() < 0.01);

    let gpd = GpdDistribution::new(8.0, 0.40).unwrap();
    let scr = gpd.var_at(10.0, 0.20, 0.995).unwrap();
    let pml = gpd.var_at(10.0, 0.20, 0.996).unwrap();
    let tvar = gpd.tvar_at(10.0, 0.20, 0.995).unwrap();
    assert!((scr - 77.47).abs() < 0.10);
    assert!((pml - 85.64).abs() < 0.15);
    assert!(tvar > scr);
    let cmp = compare_tail_crash_copulas(4, 0.45, 4.0, 0.005).unwrap();
    assert!((cmp.clayton - 9.80e-4).abs() < 1e-5);
    assert!((cmp.clayton_amplification - 38.81).abs() < 0.25);
    assert!(cmp.student_t > 2.8e-4 && cmp.student_t < 3.8e-4);
    assert!(cmp.clayton > cmp.student_t);
    assert!(cmp.student_t > cmp.gaussian);
    assert!(cmp.gaussian > 0.0);
    assert!(cmp.gumbel_upper > cmp.gaussian);
}

theory_verification!(
    module = "actuarial",
    constants = {},
    test = {
        check_mortality_and_risk_invariants();
        check_reserving_and_evt_invariants();
    }
);

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
