//! Iterative Tarjan strongly connected components for discrete-time Markov chains.

use super::MarkovChain;
use math_commons::stochastic::{
    TarjanSccOutput, tarjan_scc_with_workspace, tarjan_scc_workspace_bytes,
};
use math_memory::OwnedByteArena;
use math_scalars::RealField;
use num_traits::ToPrimitive;

/// A strongly connected communicating class of a Markov chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommunicatingClass {
    /// State indices in this class, sorted in ascending order.
    pub states: Vec<usize>,
    /// True if no positive-probability transition leaves this class (closed / recurrent).
    pub is_closed: bool,
}

impl<T: RealField + Copy + ToPrimitive> MarkovChain<T> {
    /// Fallible companion to [`communicating_classes`](Self::communicating_classes).
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_communicating_classes(
        &self,
    ) -> core::result::Result<Vec<CommunicatingClass>, math_commons::error::MathError> {
        let n = self.num_states();
        if n == 0 {
            return Ok(Vec::new());
        }
        let eps = T::from_f64(1e-15);
        let mut arena =
            OwnedByteArena::try_with_capacity(tarjan_scc_workspace_bytes(n)).map_err(|_| {
                math_commons::error::MathError::NumericalError {
                    reason: "numerical computation failure",
                }
            })?;
        let mut component_id = vec![0usize; n];
        let mut members = vec![0usize; n];
        let mut member_spans = vec![[0usize; 2]; n];
        let mut is_closed = vec![false; n];
        let mut out = TarjanSccOutput {
            component_id: &mut component_id,
            members: &mut members,
            member_spans: &mut member_spans,
            is_closed: &mut is_closed,
        };
        let summary = tarjan_scc_with_workspace(
            n,
            |u, v| self.transition_matrix[(u, v)] > eps,
            &mut out,
            &mut arena,
        )
        .map_err(|_| math_commons::error::MathError::NumericalError {
            reason: "numerical computation failure",
        })?;

        let mut classes: Vec<CommunicatingClass> = (0..summary.num_components)
            .map(|cid| {
                let [start, end] = member_spans[cid];
                CommunicatingClass {
                    states: members[start..end].to_vec(),
                    is_closed: is_closed[cid],
                }
            })
            .collect();
        classes.sort_by_key(|c| c.states.first().copied().unwrap_or(usize::MAX));
        debug_assert!(!classes.is_empty());
        Ok(classes)
    }

    /// Computes all communicating classes via iterative Tarjan strongly connected components.
    #[must_use]
    #[verified_engine::verified]
    pub fn communicating_classes(&self) -> Vec<CommunicatingClass> {
        self.try_communicating_classes()
            .expect("communicating_classes preconditions must hold")
    }

    /// Returns only the closed (recurrent) communicating classes of the chain.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "output_container")]
    pub fn closed_classes(&self) -> Vec<CommunicatingClass> {
        self.communicating_classes()
            .into_iter()
            .filter(|c| c.is_closed)
            .collect()
    }

    /// Returns `true` if the entire state space forms a single communicating class.
    #[must_use]
    #[verified_engine::verified]
    pub fn is_irreducible(&self) -> bool {
        let n = self.num_states();
        n > 0 && self.communicating_classes().len() == 1
    }
}

// [cite:clinical_trials_statistics]
