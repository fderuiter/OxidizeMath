use super::*;

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for WinRatioTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn theory_description(&self) -> String {
        format!(
            "Prioritized composite endpoint Win Ratio $R = N_W / N_L$ across {} pairs and Clenshaw-Curtis probability win ratio $PR(c) = W(c)/L(c)$ under bivariate Weibull survival $S_j(t,x) = \\exp[-(\\theta_j \\lambda_1 t + \\theta_j \\lambda_2 x)^\\alpha]$ ($PR_W = \\theta^{{-\\alpha}} = {:.3}$).",
            self.eval.total_pairs, self.eval.weibull_pr_w
        )
    }

    fn phonetic_description(&self) -> String {
        "Prioritized composite endpoint Win Ratio and bivariate Weibull probability win ratio theory"
            .into()
    }

    fn theory_citation(&self) -> String {
        "The win ratio: a new approach to the analysis of composite endpoints in clinical trials based on clinical priorities (Pocock et al., 2012)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        crate::theory_descriptions! {
            "Sample Win Ratio" => "Hierarchical pairwise evaluation across fatal, hospitalization, and continuous tiers",
            "Probability Win Ratio PR(c)" => "Clenshaw-Curtis numerical integration of bivariate Weibull survival models",
        }
    }
}
