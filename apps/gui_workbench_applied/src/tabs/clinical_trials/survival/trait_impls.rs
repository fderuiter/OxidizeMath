use super::*;

impl Default for SurvivalAnalysisTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        let default_text = "6.0, 1\n6.0, 1\n6.0, 1\n7.0, 1\n10.0, 1\n13.0, 1\n16.0, 1\n22.0, 1\n23.0, 1\n6.0, 0\n9.0, 0\n10.0, 0\n11.0, 0\n17.0, 0\n19.0, 0\n20.0, 0\n25.0, 0\n32.0, 0\n32.0, 0\n34.0, 0\n35.0, 0";
        let mut tool = Self {
            input_text: default_text.to_string(),
            control_text: String::new(),
            observations: Vec::new(),
            control_observations: Vec::new(),
            curve: Vec::new(),
            control_curve: Vec::new(),
            arms: Vec::new(),
            hazard_ratio: None,
            log_rank: None,
            error_message: None,
            io_state: ClinicalIoState::default(),
        };
        tool.recalculate();
        tool
    }
}
