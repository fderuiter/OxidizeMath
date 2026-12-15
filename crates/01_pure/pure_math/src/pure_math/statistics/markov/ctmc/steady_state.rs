//! Rank-checked QR steady-state solver and communicating classes for CTMCs.

use super::ContinuousMarkovChain;
use crate::pure_math::statistics::markov::dtmc::CommunicatingClass;
use math_commons::math_kernel::types::flatten_2d_index;
use math_commons::stochastic::{
    StochasticWorkspace, TarjanSccOutput, tarjan_scc_with_workspace, tarjan_scc_workspace_bytes,
};
use math_memory::OwnedByteArena;
use math_scalars::{DenseVector as DVector, RealField};
use num_traits::ToPrimitive;

impl<T: RealField + Copy + ToPrimitive> ContinuousMarkovChain<T> {
    /// Computes communicating classes of the CTMC from positive off-diagonal rates $G_{ij} > 0$.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn communicating_classes(&self) -> Vec<CommunicatingClass> {
        let n = self.num_states;
        if n == 0 {
            return Vec::new();
        }
        let zero = T::zero();
        let mut arena = OwnedByteArena::with_capacity(tarjan_scc_workspace_bytes(n));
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
        let Ok(summary) = tarjan_scc_with_workspace(
            n,
            |u, v| u != v && self.generator[(u, v)] > zero,
            &mut out,
            &mut arena,
        ) else {
            return Vec::new();
        };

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
        classes
    }

    /// Returns the closed (recurrent) communicating classes of the generator.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "output_container")]
    pub fn closed_classes(&self) -> Vec<CommunicatingClass> {
        self.communicating_classes()
            .into_iter()
            .filter(|c| c.is_closed)
            .collect()
    }

    /// Fallible companion to [`steady_state`](Self::steady_state).
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_steady_state(
        &self,
    ) -> core::result::Result<Option<DVector<T>>, math_commons::error::MathError> {
        if self.num_states == 0 {
            return Err(math_commons::error::MathError::NumericalError {
                reason: "ContinuousMarkovChain state space must be non-empty",
            });
        }
        let mut ws = StochasticWorkspace::new(self.num_states, 0);
        let mut out = DVector::zeros(self.num_states);
        debug_assert!(self.num_states > 0);
        Ok(self
            .steady_state_with_workspace(&mut ws, &mut out)
            .then_some(out))
    }

    /// Computes the unique steady-state distribution $\pi$ satisfying $\pi^T G = 0$ and
    /// $\sum_i \pi_i = 1$ via Tarjan SCC sink isolation and scale-normalized Householder QR.
    ///
    /// Returns `None` when multiple closed sink classes exist (non-unique steady state).
    #[must_use]
    #[verified_engine::verified]
    pub fn steady_state(&self) -> Option<DVector<T>> {
        self.try_steady_state()
            .expect("steady_state preconditions must hold")
    }

    /// Computes the unique steady-state distribution into `out` using preallocated
    /// [`StochasticWorkspace`] buffers with zero heap allocations when
    /// `ws.state_capacity() >= self.num_states`.
    #[verified_engine::verified]
    pub fn steady_state_with_workspace(
        &self,
        ws: &mut StochasticWorkspace,
        out: &mut DVector<T>,
    ) -> bool {
        let n = self.num_states;
        debug_assert_eq!(out.len(), n);
        if n == 0 || out.len() != n {
            return false;
        }
        {
            let staged = ws.operator_staging_mut(n);
            for r in 0..n {
                for c in 0..n {
                    let v = self.generator[(r, c)].to_f64();
                    if !v.is_finite() {
                        return false;
                    }
                    staged[flatten_2d_index(c, r, n)] = v;
                }
            }
        }
        let Some(pi_f64) = ws.solve_staged_ctmc_steady_state_slice(n) else {
            return false;
        };
        for (i, &val) in pi_f64.iter().enumerate() {
            let cast = T::from_f64(val);
            if !cast.is_finite() {
                return false;
            }
            out[i] = cast;
        }
        true
    }
}

// [cite:clinical_trials_statistics]
