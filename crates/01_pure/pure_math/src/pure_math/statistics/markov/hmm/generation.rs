use super::model::HiddenMarkovModel;
use crate::error::MarkovError;
/// Type alias `Result` used across this module.
pub type Result<T> = std::result::Result<T, MarkovError>;
use math_scalars::RealField;
use num_traits::ToPrimitive;

impl<T: RealField + Copy + ToPrimitive> HiddenMarkovModel<T> {
    /// Generates a random observation sequence from the HMM.
    ///
    /// # Arguments
    ///
    /// * `length` - Length of the sequence to generate
    /// * `rng` - Random number generator
    ///
    /// # Returns
    ///
    /// A pair (state_sequence, observation_sequence).
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn generate<R: rand::Rng>(
        &self,
        length: usize,
        rng: &mut R,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        use math_commons::math_kernel::types::sample_categorical_index;

        if length == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut states = Vec::with_capacity(length);
        let mut observations = Vec::with_capacity(length);
        let mut weight_buf = Vec::with_capacity(self.num_states().max(self.num_observations()));

        // Sample initial state
        weight_buf.clear();
        weight_buf.extend(self.initial.iter().map(|&x| x.to_f64()));
        let mut current_state = sample_categorical_index(&weight_buf, rng).ok_or({
            crate::error::MarkovError::Math(math_commons::error::MathError::NumericalError {
                reason: "Failed to create initial distribution",
            })
        })?;
        states.push(current_state);

        // Sample initial observation
        weight_buf.clear();
        weight_buf.extend(
            self.emissions
                .row(current_state)
                .iter()
                .map(|&x| x.to_f64()),
        );
        let obs0 = sample_categorical_index(&weight_buf, rng).ok_or({
            crate::error::MarkovError::Math(math_commons::error::MathError::NumericalError {
                reason: "Failed to create emission distribution",
            })
        })?;
        observations.push(obs0);

        // Generate remaining sequence
        for _ in 1..length {
            weight_buf.clear();
            weight_buf.extend(
                self.transitions
                    .row(current_state)
                    .iter()
                    .map(|&x| x.to_f64()),
            );
            current_state = sample_categorical_index(&weight_buf, rng).ok_or({
                crate::error::MarkovError::Math(math_commons::error::MathError::NumericalError {
                    reason: "Failed to create transition distribution",
                })
            })?;
            states.push(current_state);

            weight_buf.clear();
            weight_buf.extend(
                self.emissions
                    .row(current_state)
                    .iter()
                    .map(|&x| x.to_f64()),
            );
            let obs = sample_categorical_index(&weight_buf, rng).ok_or({
                crate::error::MarkovError::Math(math_commons::error::MathError::NumericalError {
                    reason: "Failed to create emission distribution",
                })
            })?;
            observations.push(obs);
        }

        Ok((states, observations))
    }
}
