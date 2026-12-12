use super::*;

impl Default for FractranMachineTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        let cfg = FractranToolConfig::default();
        let (program, live) = cfg
            .validate()
            .expect("default FractranToolConfig must be valid");
        let mut tool = Self {
            initial_input_text: cfg.initial_value.to_string(),
            config: cfg,
            program,
            live,
            is_playing: false,
            last_rule_index: None,
            next_rule_index: None,
            emitted_primes: Vec::new(),
            trajectory: Vec::new(),
            validation_error: None,
            status_banner: None,
            dyadic_demo_k: 0.0,
            revision: 1,
        };
        tool.rebuild_machine(tool.config.warmup_steps);
        tool
    }
}
