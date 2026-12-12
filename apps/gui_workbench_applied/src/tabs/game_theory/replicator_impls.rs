use super::*;

impl Default for ReplicatorDynamicsTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        let payoff = DMatrix::from_row_slice(2, 2, &[-1.0, 2.0, 0.0, 1.0]);
        let init = DVector::from_vec(vec![0.1, 0.9]);
        let (bars, exprs) = build_static_symbolic_grid(presets::HAWK_DOVE_FORMULAS);
        let rows = bars.len();
        let mut sliders = ParameterSliderBank::new().with_range(-5.0..=10.0, 2.0);
        sliders.set_params_map(&presets::default_hawk_dove_params());
        let mut tool = Self {
            payoff_matrix: payoff,
            initial_population: init,
            trajectory: Vec::new(),
            mean_fitness_series: Vec::new(),
            time_horizon: 20.0,
            dt: 0.05,
            strategy_names: vec!["Hawk".to_string(), "Dove".to_string()],
            playback_time: 0.0,
            is_playing: false,
            playback_speed: 1.0,
            callout_manager: CalloutManager::new(),
            spatial: spatial::SpatialReplicatorState::default(),
            symbolic_mode: false,
            symbolic_bars: bars,
            last_valid_exprs: exprs,
            symbolic_compiled: vec![vec![None; rows]; rows],
            symbolic_sliders: sliders,
            symbolic_error: None,
            topology_source: TopologySource::SharedBus,
            synced_bus_revision: None,
            shared_mean_degree: None,
        };
        tool.run_simulation();
        tool
    }
}
