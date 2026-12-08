// [cite:actuarial_mathematics]
//! Mortality laws, radix life tables, continuous Thiele reserves, and Greenwood survival variance.

/// Nonparametric Kaplan-Meier survival estimation with Greenwood standard errors.
pub mod greenwood;
/// Parametric (`Gompertz-Makeham`, `Weibull`, `ConstantHazard`) and `Lee-Carter` mortality models.
pub mod laws;
/// Discrete radix life tables, net single premiums ($A_x$), annuities ($a_x$, $\ddot{a}_x$), and reserves.
pub mod life_table;
/// 4th-order Runge-Kutta (`RK4`) solvers for Thiele's continuous policy reserve differential equation.
pub mod thiele;

#[cfg(feature = "alloc")]
pub use greenwood::greenwood_survival;
pub use greenwood::{GreenwoodPoint, SurvivalObservation, greenwood_survival_into};
pub use laws::{
    ConstantHazard, GompertzMakeham, MortalityLaw, WeibullMortality, fit_lee_carter_into,
};
#[cfg(feature = "alloc")]
pub use laws::{LeeCarterFit, fit_lee_carter};
#[cfg(feature = "alloc")]
pub use life_table::LifeTable;
pub use life_table::LifeTableRow;
#[cfg(feature = "alloc")]
pub use thiele::solve_thiele_reserve;
pub use thiele::{
    ThieleConfig, ThieleTrajectoryPoint, continuous_whole_life_nsp, solve_thiele_reserve_into,
};
