use super::*;

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for GridWorldTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn theory_description(&self) -> String {
        format!(
            "Sculptable Markov Decision Process with bounce-back walls, wind slip $p = {:.2}$, Bellman optimality $V^*(s) = \\max_a \\sum_{{s'}} P(s'|s,a)[R + \\gamma V^*(s')]$, and {} ($\\alpha = {:.2}, \\gamma = {:.2}, \\epsilon = {:.2}$).",
            self.mdp.wind_slip_prob,
            self.solver_mode.label(),
            self.learning_rate,
            self.discount_factor,
            self.exploration_rate
        )
    }
    fn phonetic_description(&self) -> String {
        "Reinforcement Learning involves an agent navigating a sculptable Markov Decision Process using Bellman optimality value iteration, Q-learning, or policy gradients.".into()
    }
    fn theory_citation(&self) -> String {
        "Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction. MIT press."
            .into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        crate::theory_descriptions! {
            "learning_rate" => "Step size α updating Q-values or softmax policy preferences.",
            "discount_factor" => "Discount factor γ weighting future cumulative rewards.",
            "exploration_rate" => "Epsilon-greedy probability ε of sampling exploratory moves.",
        }
    }
}
