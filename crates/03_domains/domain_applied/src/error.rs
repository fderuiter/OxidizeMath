mod umbrella;

pub use crate::applied::algorithms::kalman::KalmanError;
pub use pure_math::error::GameTheoryError;
pub use umbrella::AppliedError;

#[cfg(test)]
mod tests;
