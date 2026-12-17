use super::types::ClinicalTrialError;
use math_rng::{RngCore as Rng, sample_bounded_usize};
use std::collections::HashMap;

/// Represents the group assignment for a patient in a clinical trial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    /// Active experimental intervention arm.
    Treatment,
    /// Placebo or standard-of-care comparator arm.
    Control,
}

/// Represents a patient with an ID and a stratum identifier (e.g., "Male-Young").
#[derive(Debug, Clone)]
pub struct Patient {
    /// Unique participant identifier.
    pub id: String,
    /// Baseline prognostic stratum label used for stratified randomization.
    pub stratum: String,
}

/// A strategy for allocating subjects to groups.
///
/// This trait adheres to the Strategy Pattern, allowing different randomization
/// algorithms to be swapped interchangeably.
pub trait AllocationStrategy {
    /// Assigns `n_subjects` to groups using the provided RNG.
    #[verified_engine::verified]
    fn assign<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        n_subjects: usize,
    ) -> Result<Vec<Group>, ClinicalTrialError>;
}

/// Simple Randomization Strategy.
///
/// Each patient is assigned to Treatment or Control with equal probability (0.5).
pub struct SimpleRandomizer;

impl AllocationStrategy for SimpleRandomizer {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn assign<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        n_subjects: usize,
    ) -> Result<Vec<Group>, ClinicalTrialError> {
        let mut assignments = Vec::with_capacity(n_subjects);
        for _ in 0..n_subjects {
            if (rng.next_u32() & 1) == 0 {
                assignments.push(Group::Treatment);
            } else {
                assignments.push(Group::Control);
            }
        }
        debug_assert_eq!(assignments.len(), n_subjects);
        Ok(assignments)
    }
}

/// Block Randomization Strategy.
///
/// Ensures balanced allocation within blocks of a fixed size.
pub struct BlockRandomizer {
    block_size: usize,
}

impl BlockRandomizer {
    /// Creates a new BlockRandomizer.
    ///
    /// # Arguments
    /// * `block_size` - The size of each block. Must be even.
    #[verified_engine::verified]
    pub fn new(block_size: usize) -> Result<Self, ClinicalTrialError> {
        if !block_size.is_multiple_of(2) {
            return Err(ClinicalTrialError::InvalidData(
                "Block size must be even for 1:1 allocation.".to_string(),
            ));
        }
        debug_assert!(block_size.is_multiple_of(2));
        Ok(Self { block_size })
    }
}

impl AllocationStrategy for BlockRandomizer {
    /// Assigns subjects to groups using block randomization.
    ///
    /// # Behavior
    ///
    /// This method generates enough full blocks to cover the requested `n_subjects` and then
    /// truncates the list to the exact size.
    ///
    /// If `n_subjects` is not a multiple of the block size, the final block will be incomplete.
    /// This means the assignments in the last incomplete block may not be perfectly balanced
    /// (e.g., you might get 2 Treatments and 1 Control if the block size is 4 and you request 3 subjects).
    ///
    /// # Examples
    ///
    /// ```
    /// # use domain_medicine::__doctest_facade as math_explorer;
    /// use math_explorer::applied::clinical_trials::design::{BlockRandomizer, AllocationStrategy, Group};
    ///
    /// let mut rng = math_explorer::rng::OxidizeRng::default();
    /// let randomizer = BlockRandomizer::new(4).unwrap();
    ///
    /// // Request 5 subjects (1 full block + 1 partial block)
    /// let assignments = randomizer.assign(&mut rng, 5).unwrap();
    ///
    /// assert_eq!(assignments.len(), 5);
    /// // The first 4 are balanced (2 Treatment, 2 Control)
    /// let first_four = &assignments[0..4];
    /// let t_count = first_four.iter().filter(|&&g| g == Group::Treatment).count();
    /// assert_eq!(t_count, 2);
    /// ```
    #[verified_engine::verified(alloc_ok = "constructor")]
    fn assign<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        n_subjects: usize,
    ) -> Result<Vec<Group>, ClinicalTrialError> {
        if self.block_size == 0 {
            return Err(ClinicalTrialError::InvalidData(
                "Block size must be positive".to_string(),
            ));
        }
        let num_blocks = n_subjects.div_ceil(self.block_size);
        let cap = num_blocks.checked_mul(self.block_size).ok_or_else(|| {
            ClinicalTrialError::InvalidData(
                "Block randomization schedule capacity overflow".to_string(),
            )
        })?;
        let mut assignments = Vec::with_capacity(cap);

        for _ in 0..num_blocks {
            let mut block = Vec::with_capacity(self.block_size);
            for _ in 0..(self.block_size / 2) {
                block.push(Group::Treatment);
                block.push(Group::Control);
            }
            for i in (1..block.len()).rev() {
                let j = sample_bounded_usize(rng, i + 1);
                block.swap(i, j);
            }
            assignments.extend(block);
        }

        assignments.truncate(n_subjects);
        Ok(assignments)
    }
}

/// Stratified Randomization Strategy.
///
/// Uses an underlying strategy (usually Block Randomization) within each stratum.
pub struct StratifiedRandomizer<S: AllocationStrategy> {
    strategy: S,
}

impl<S: AllocationStrategy> StratifiedRandomizer<S> {
    /// Wraps an inner [`AllocationStrategy`] to apply independently within each patient stratum.
    #[verified_engine::verified]
    pub fn new(strategy: S) -> Self {
        Self { strategy }
    }

    /// Assigns patients to groups based on their strata.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn assign_stratified<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        patients: &[Patient],
    ) -> Result<HashMap<String, Group>, ClinicalTrialError> {
        let mut strata_map: std::collections::BTreeMap<String, Vec<&Patient>> =
            std::collections::BTreeMap::new();
        for p in patients {
            strata_map.entry(p.stratum.clone()).or_default().push(p);
        }

        let mut final_assignments = HashMap::with_capacity(patients.len());

        for (_stratum, patients_in_stratum) in strata_map {
            let n = patients_in_stratum.len();
            let assignments = self.strategy.assign(rng, n)?;

            for (i, p) in patients_in_stratum.iter().enumerate() {
                final_assignments.insert(p.id.clone(), assignments[i]);
            }
        }

        Ok(final_assignments)
    }
}
