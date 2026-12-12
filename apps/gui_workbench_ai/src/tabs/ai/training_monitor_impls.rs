use super::*;

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for TrainingMonitorTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn theory_description(&self) -> String {
        format!(
            "Neural network training dynamics for a two-layer MLP with hidden dimension {}, {} initialization, and {} optimizer ($\\alpha = {:.4}$): empirical risk minimization with live $p(y=0 \\mid x) = 0.50$ decision-boundary contour.",
            self.hidden_dim,
            self.weight_init.label(),
            self.optimizer_choice.label(),
            self.learning_rate
        )
    }
    fn phonetic_description(&self) -> String {
        "Neural network training monitor and optimization theory".into()
    }
    fn theory_citation(&self) -> String {
        "Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014); Delving Deep into Rectifiers (He et al., 2015); Deep Learning (Goodfellow et al., 2016)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}
