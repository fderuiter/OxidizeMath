use super::*;

impl Default for AttractorPlotter {
    fn default() -> Self {
        let twin = TwinConfig::default();
        let init = twin.initial_state;
        let system = LorenzBuilder::new().build(LorenzState::new(init.x, init.y, init.z));
        let flow_bank = default_flow_bank();
        let custom_flow = Some(Arc::new(CompiledFlowJob::from_bank(&flow_bank)));
        let params = Arc::new(std::sync::RwLock::new(AttractorSharedParams {
            sigma: system.sigma,
            rho: system.rho,
            beta: system.beta,
            dt: 0.01,
            simulation_speed: 5,
            max_points: 2000,
            mode: AttractorMode::Lorenz,
            custom_flow,
            twin,
            sim_bus: None,
        }));
        let runner = AttractorRunner::from_params(Arc::clone(&params));
        let worker = BackgroundWorker::new(runner);
        let camera = Camera3D::new(0.0, 0.0, 1.0).with_perspective_distance(75.0);
        Self {
            mode: AttractorMode::Lorenz,
            flow_bank,
            system,
            twin_cfg: twin,
            twin_state: TwinRunnerState::from_config(twin, 2000),
            execution_state: SolverExecutionState::Ready,
            step_count: 0,
            simulation_speed: 5,
            dt: 0.01,
            tube_radius: export::DEFAULT_TUBE_RADIUS,
            history: VecDeque::with_capacity(ATTRACTOR_RING_CAPACITY),
            max_points: 2000,
            camera,
            scene_builder: Scene3DBuilder::new(camera),
            trajectory_scratch: Vec::with_capacity(2000),
            twin_scratch: Vec::new(),
            params,
            worker,
            show_annotations: true,
            fixed_callout_offsets: DEFAULT_FIXED_CALLOUT_OFFSETS.map(egui::Vec2::from),
            dragged_callout: None,
            audio_settings: crate::audio::AcousticSettings::default(),
            twin: None,
            branch_engine: crate::framework::CounterfactualBranchEngine::default(),
            latest_sonification: crate::audio::mappings::attractor_frame(
                [init.x, init.y, init.z],
                [0.0, 26.0, -1.67],
                false,
            ),
            invariants_cache: invariants::CachedAttractorInvariants::default(),
            atlas: ParameterAtlasController::new(ATTRACTOR_ATLAS_AXIS_PAIRS.to_vec()),
            bus_cache: dataflow::AttractorBusCache::default(),
        }
    }
}
