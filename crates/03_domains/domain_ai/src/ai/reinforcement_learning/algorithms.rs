use super::q_function::TabularQFunction;
use super::strategies::{EpsilonGreedy, ExplorationStrategy};
use super::types::{Action, QFunction, State};
use math_commons::primitives::UnitInterval;

use std::hash::Hash;

/// Q-Learning Update Rule.
/// $Q(s, a) \leftarrow Q(s, a) + \alpha [R + \gamma \max_{a'} Q(s', a') - Q(s, a)]$
#[verified_engine::verified]
pub fn q_learning_update(
    current_q: f64,
    reward: f64,
    max_next_q: f64,
    alpha: UnitInterval,
    gamma: UnitInterval,
) -> f64 {
    let target = reward + gamma.value() * max_next_q;
    current_q + alpha.value() * (target - current_q)
}

/// A generic Q-Learning Agent using the Strategy Pattern for Q-Function storage.
///
/// This agent is decoupled from the storage mechanism, allowing for:
/// - Tabular storage (via `TabularQFunction`)
/// - Function Approximation (e.g., Linear, Neural Networks)
pub struct QLearningAgent<S, A, Q>
where
    S: State,
    A: Action,
    Q: QFunction<S, A>,
{
    /// Underlying action-value function representation $Q(s, a)$.
    pub q_func: Q,
    learning_rate: UnitInterval,
    discount_factor: UnitInterval,
    strategy: Box<dyn ExplorationStrategy<S, A> + Send>,
    /// Deterministic pseudo-random number generator driving exploration policies.
    pub rng: oxidize_core::rng::OxidizeRng,
}

/// Legacy alias for the Tabular Q-Learning Agent.
///
/// This preserves backward compatibility for existing code using `TabularQAgent`.
pub type TabularQAgent<S, A> = QLearningAgent<S, A, TabularQFunction<S, A>>;

impl<S, A, Q> QLearningAgent<S, A, Q>
where
    S: State,
    A: Action,
    Q: QFunction<S, A>,
{
    /// Creates a new generic Q-Learning agent. Optionally provide a seed.
    #[verified_engine::verified]
    pub fn new_generic(
        q_func: Q,
        learning_rate: UnitInterval,
        discount_factor: UnitInterval,
        strategy: Box<dyn ExplorationStrategy<S, A> + Send>,
        seed: Option<u64>,
    ) -> Self {
        let rng = if let Some(s) = seed {
            oxidize_core::rng::OxidizeRng::new(s)
        } else {
            oxidize_core::rng::OxidizeRng::default()
        };
        Self {
            q_func,
            learning_rate,
            discount_factor,
            strategy,
            rng,
        }
    }

    /// Returns the current action-value estimate $Q(s, a)$ for `(state, action)`.
    #[verified_engine::verified]
    pub fn get_q_value(&self, state: &S, action: &A) -> f64 {
        self.q_func.value(state, action)
    }

    /// Applies one off-policy Bellman temporal-difference update from transition $(s, a, r, s')$.
    #[verified_engine::verified]
    pub fn update(
        &mut self,
        state: &S,
        action: &A,
        reward: f64,
        next_state: &S,
        possible_next_actions: &[A],
    ) {
        let current_q = self.get_q_value(state, action);

        let max_next_q = if possible_next_actions.is_empty() {
            0.0
        } else {
            possible_next_actions
                .iter()
                .map(|a| self.get_q_value(next_state, a))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        // Handle case where max_next_q is still NEG_INFINITY (e.g. no entries yet and fold default?)
        // actually fold with NEG_INFINITY on empty list is problematic if not checked, but we check is_empty.
        // If map returns 0.0 for defaults, then max is at least 0.0.

        let new_q = q_learning_update(
            current_q,
            reward,
            if max_next_q == f64::NEG_INFINITY {
                0.0
            } else {
                max_next_q
            },
            self.learning_rate,
            self.discount_factor,
        );

        self.q_func.update(state, action, new_q);
    }

    /// Selects an action using the injected strategy.
    /// This method uses the internal owned RNG.
    pub fn select_action(&mut self, state: &S, available_actions: &[A]) -> Option<A> {
        let q_values: Vec<f64> = available_actions
            .iter()
            .map(|a| self.get_q_value(state, a))
            .collect();

        self.strategy
            .select_action(state, available_actions, &q_values, &mut self.rng)
    }

    /// Selects an action using a caller-preallocated Q-value scratch slice without heap allocations.
    ///
    /// Evaluates `available_actions.len().min(q_scratch.len())` candidate actions in place.
    #[verified_engine::verified]
    pub fn select_action_into(
        &mut self,
        state: &S,
        available_actions: &[A],
        q_scratch: &mut [f64],
    ) -> Option<A> {
        let count = available_actions.len().min(q_scratch.len());
        if count == 0 {
            return None;
        }
        let actions = &available_actions[..count];
        let q_values = &mut q_scratch[..count];
        for (slot, action) in q_values.iter_mut().zip(actions.iter()) {
            *slot = self.get_q_value(state, action);
        }
        self.strategy
            .select_action(state, actions, q_values, &mut self.rng)
    }

    /// Updates the learning rate $\alpha$ and discount factor $\gamma$ in place without reallocating Q-values.
    #[verified_engine::verified]
    pub fn set_learning_params(
        &mut self,
        learning_rate: UnitInterval,
        discount_factor: UnitInterval,
    ) {
        self.learning_rate = learning_rate;
        self.discount_factor = discount_factor;
    }

    /// Re-seeds the internal RNG of the agent.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = oxidize_core::rng::OxidizeRng::new(seed);
    }
}

// Backward compatibility implementation for TabularQAgent
impl<S, A> QLearningAgent<S, A, TabularQFunction<S, A>>
where
    S: State + Hash + Eq,
    A: Action + Hash + Eq,
{
    /// Creates a new Tabular Q-Agent. Optionally provide a seed.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        learning_rate: UnitInterval,
        discount_factor: UnitInterval,
        epsilon: UnitInterval,
        seed: Option<u64>,
    ) -> Self {
        Self::new_generic(
            TabularQFunction::new(),
            learning_rate,
            discount_factor,
            Box::new(EpsilonGreedy::new(epsilon)),
            seed,
        )
    }

    /// Creates a new Tabular Q-Agent with a custom exploration strategy. Optionally provide a seed.
    #[verified_engine::verified]
    pub fn new_with_strategy(
        learning_rate: UnitInterval,
        discount_factor: UnitInterval,
        strategy: Box<dyn ExplorationStrategy<S, A>>,
        seed: Option<u64>,
    ) -> Self {
        Self::new_generic(
            TabularQFunction::new(),
            learning_rate,
            discount_factor,
            strategy,
            seed,
        )
    }
}

/// Zero-allocation Policy Gradient Update (REINFORCE rule sketch) written into `out`.
///
/// Computes $\Delta\theta_i = \alpha \, G_t \, (\nabla \ln \pi(a_t \mid s_t, \theta))_i$
/// for `i < grad_log_pi.len().min(out.len())`.
#[verified_engine::verified]
pub fn policy_gradient_step_into(
    return_gt: f64,
    grad_log_pi: &[f64],
    learning_rate: UnitInterval,
    out: &mut [f64],
) {
    let count = grad_log_pi.len().min(out.len());
    let scale = learning_rate.value() * return_gt;
    for (dst, &g) in out[..count].iter_mut().zip(grad_log_pi[..count].iter()) {
        *dst = scale * g;
    }
}

/// Policy Gradient Update (REINFORCE rule sketch).
/// $\theta \leftarrow \theta + \alpha \gamma^t G_t \nabla \ln \pi(a_t | s_t, \theta)$
///
/// This function calculates the gradient component for a single step.
/// * `return_gt`: The cumulative return $G_t$.
/// * `grad_log_pi`: The gradient of the log probability of the action taken.
pub fn policy_gradient_step(
    return_gt: f64,
    grad_log_pi: &[f64],
    learning_rate: UnitInterval,
) -> Vec<f64> {
    let mut out = vec![0.0; grad_log_pi.len()];
    policy_gradient_step_into(return_gt, grad_log_pi, learning_rate, &mut out);
    out
}

pub use super::rollouts::{
    RlStepOutcome, compute_softmax_pg_delta, flush_reinforce_episode_in_place,
    softmax_action_probs, step_softmax_pg_into, step_tabular_q_into, try_step_softmax_pg_into,
    try_step_tabular_q_into,
};
