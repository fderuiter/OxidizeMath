use super::*;

impl Default for DoseCalculationTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn default() -> Self {
        let standalone_4d = Standalone4dStepper::default();
        let latest_telemetry = standalone_4d.latest;
        let mut tool = Self {
            amplitude: 1.0,
            beta: 1.0,
            width: 200,
            height: 200,
            imrt_mode: false,
            gating_4d_enabled: false,
            playing_4d: false,
            display_mode: DoseDisplayMode::StaticPlan,
            beam_current_ma: NOMINAL_BEAM_CURRENT_MA,
            beam_angles_deg: BASELINE_IMRT_ANGLES_DEG,
            beam_weights: BASELINE_IMRT_WEIGHTS,
            prescription_gy: CHALLENGE_IMRT_PRESCRIPTION_GY,
            oar_limit_gy: CHALLENGE_IMRT_OAR_LIMIT_GY,
            active_challenge: None,
            imrt_workspace: ImrtWorkspace::default(),
            callout_manager: CalloutManager::new(),
            brush_kit: SpatialBrushKit::new(BrushMode::PtvTarget, 0.95)
                .with_radius_bounds(0.35, 3.85, 0.35)
                .with_cursor_step(0.50, 0.50),
            canvas_key_target: CanvasKeyTarget::Brush,
            selected_beam: 0,
            dragging_beam: None,
            focused_canvas: None,
            bus_cursor_seq: current_write_seq(),
            linked_to_radar_bus: false,
            latest_telemetry,
            standalone_4d,
            opt_state: opt_panel::ImrtParetoUiState::default(),
            high_contrast: false,
            texture: None,
        };
        tool.refresh_model();
        tool
    }
}
