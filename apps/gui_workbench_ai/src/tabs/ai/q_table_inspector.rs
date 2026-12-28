//! Background Q-Table and Bellman optimality inspector with live maze sculpting and TD sonification.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::rl_sculpt::{
    apply_rl_brush_stroke, build_rl_sculpt_payload, new_rl_brush_kit, render_rl_sculpt_toolbar,
    solve_bellman_with_policy, RlMazePreset, RlSolverMode,
};
use crate::accessibility::AccessibleHoverText;
use crate::async_sim::{BackgroundWorker, SimCommand, SimWorkerState};
use crate::audio::{render_sonification_panel, SonificationFrame};
use crate::framework::{
    InputMode, InteractionContext, InteractiveTool, PlaybackAction, PlaybackTransport,
    SpatialBrushKit,
};
use eframe::egui;
use oxidizemath::ai::reinforcement_learning::{DenseRlWorkspace, SculptedGridMdp};

#[path = "q_table_inspector/canvas.rs"]
mod canvas;
#[path = "q_table_inspector/export.rs"]
mod export;
#[path = "q_table_inspector/preset.rs"]
mod preset;
#[path = "q_table_inspector/runner.rs"]
mod runner;
#[cfg(test)]
#[path = "q_table_inspector/tests.rs"]
mod tests;

pub use runner::*;

/// Scalar heatmap layer displayed in [`QTableInspectorTool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum HeatmapView {
    MaxQ,
    Up,
    Down,
    Left,
    Right,
    BellmanVStar,
    PolicyVPi,
    BellmanResidual,
}

impl HeatmapView {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::MaxQ => "Max Q(s, a)",
            Self::Up => "Move Up Q",
            Self::Down => "Move Down Q",
            Self::Left => "Move Left Q",
            Self::Right => "Move Right Q",
            Self::BellmanVStar => "Bellman Optimal V*(s)",
            Self::PolicyVPi => "Policy Value V_π(s)",
            Self::BellmanResidual => "Residual |V - V*|",
        }
    }
}

/// Interactive Q-table & Bellman value-function inspector backed by a worker thread.
pub struct QTableInspectorTool {
    pub(super) mdp: SculptedGridMdp,
    pub(super) solver_mode: RlSolverMode,
    pub(super) maze_preset: RlMazePreset,
    pub(super) brush_kit: SpatialBrushKit,
    pub(super) latest_snap: QTableSnapshot,
    pub(super) episodes_trained: u32,
    pub(super) view: HeatmapView,
    pub(super) latest_audio: SonificationFrame,
    pub(super) revision: u64,
    #[doc(hidden)]
    pub worker: BackgroundWorker<SculptedQTableRunner>,
}

impl Default for QTableInspectorTool {
    fn default() -> Self {
        let mdp = SculptedGridMdp::default_with_traps(5, 5, 0.9);
        let runner = SculptedQTableRunner::from_mdp(mdp.clone(), RlSolverMode::TabularQ);
        let latest_snap = runner.build_q_snapshot();
        let worker = BackgroundWorker::new(runner);
        let mut tool = Self {
            mdp,
            solver_mode: RlSolverMode::TabularQ,
            maze_preset: RlMazePreset::BaselineTraps,
            brush_kit: new_rl_brush_kit(),
            latest_snap,
            episodes_trained: 0,
            view: HeatmapView::MaxQ,
            latest_audio: SonificationFrame::silent(),
            revision: 1,
            worker,
        };
        tool.sync_from_latest();
        tool
    }
}

fn extract_snapshot_parts(
    snapshot: &crate::async_sim::StateSnapshot,
) -> (Option<SonificationFrame>, Option<QTableSnapshot>) {
    let audio = if snapshot.sonification.is_audible() {
        Some(snapshot.sonification)
    } else {
        None
    };
    let data = snapshot
        .structured_data
        .as_ref()
        .and_then(|d| d.downcast_ref::<QTableSnapshot>())
        .cloned();
    (audio, data)
}

impl QTableInspectorTool {
    pub(super) fn sync_from_latest(&mut self) {
        let parts = self.worker.latest_snapshot().map(extract_snapshot_parts);
        if let Some((audio, data)) = parts {
            self.apply_snapshot_parts(audio, data);
        }
    }

    fn apply_snapshot_parts(
        &mut self,
        audio: Option<SonificationFrame>,
        data: Option<QTableSnapshot>,
    ) {
        if let Some(frame) = audio {
            self.latest_audio = frame;
        }
        if let Some(snap) = data {
            self.episodes_trained = snap.episodes_trained;
            self.mdp = snap.mdp.clone();
            self.solver_mode = snap.solver_mode;
            self.latest_snap = snap;
        }
    }

    fn refresh_snapshot_bellman(&mut self) {
        let step_budget = episode_step_budget(&self.mdp);
        let mut temp_ws = DenseRlWorkspace::new(
            self.mdp.width as usize,
            self.mdp.height as usize,
            step_budget,
            None,
        );
        if self.latest_snap.q_table.len() == temp_ws.q_table().len() {
            temp_ws
                .q_table_mut()
                .copy_from_slice(&self.latest_snap.q_table);
            if self.latest_snap.theta_logits.len() == temp_ws.theta_logits().len() {
                temp_ws
                    .theta_logits_mut()
                    .copy_from_slice(&self.latest_snap.theta_logits);
            }
            temp_ws
                .state_values_mut()
                .copy_from_slice(&self.latest_snap.state_values);
            temp_ws.sync_topology(&self.mdp);
        } else {
            self.latest_snap.greedy_actions = vec![None; temp_ws.q_table().len()];
        }
        self.latest_snap.q_table = temp_ws.q_table().to_vec();
        self.latest_snap.theta_logits = temp_ws.theta_logits().to_vec();
        self.latest_snap.state_values = temp_ws.state_values().to_vec();
        self.latest_snap.mdp = self.mdp.clone();
        self.latest_snap.solver_mode = self.solver_mode;
        self.latest_snap.bellman = solve_bellman_with_policy(&self.mdp, &temp_ws, self.solver_mode);
    }

    fn sync_sculpt_to_worker(&mut self) {
        self.refresh_snapshot_bellman();
        let (payload, mdp_clone, solver) = (
            build_rl_sculpt_payload(&self.mdp, self.solver_mode),
            self.mdp.clone(),
            self.solver_mode,
        );
        let _ = self
            .worker
            .sync_or_recover(Some(SimCommand::SyncSculptState(payload)), move || {
                SculptedQTableRunner::from_mdp(mdp_clone, solver)
            });
        self.revision = self.revision.wrapping_add(1);
    }

    /// Resets the background RL agent in place or respawns a disconnected worker.
    pub fn reset(&mut self) {
        let mdp_clone = self.mdp.clone();
        let solver = self.solver_mode;
        self.worker
            .reset_or_respawn(move || SculptedQTableRunner::from_mdp(mdp_clone, solver));
        let payload = build_rl_sculpt_payload(&self.mdp, self.solver_mode);
        let _ = self
            .worker
            .send_command(SimCommand::SyncSculptState(payload));
        let step_budget = episode_step_budget(&self.mdp);
        let ws = DenseRlWorkspace::new(
            self.mdp.width as usize,
            self.mdp.height as usize,
            step_budget,
            None,
        );
        self.latest_snap = QTableSnapshot {
            episodes_trained: 0,
            mdp: self.mdp.clone(),
            solver_mode: self.solver_mode,
            q_table: ws.q_table().to_vec(),
            theta_logits: ws.theta_logits().to_vec(),
            state_values: ws.state_values().to_vec(),
            greedy_actions: vec![None; ws.q_table().len()],
            bellman: solve_bellman_with_policy(&self.mdp, &ws, self.solver_mode),
        };
        self.episodes_trained = 0;
        self.latest_audio = SonificationFrame::silent();
        self.sync_from_latest();
    }

    #[cfg(test)]
    /// Runs `episodes` Q-learning training episodes for tests.
    pub fn train(&mut self, episodes: u32) {
        let target = self.episodes_trained + episodes;
        let _ = self
            .worker
            .send_command(SimCommand::TrainEpisodes(episodes as usize));
        let start = crate::web_io::PlatformInstant::now();
        while start.elapsed() < std::time::Duration::from_secs(60) {
            let parts = self.worker.update().map(extract_snapshot_parts);
            if let Some((audio, data)) = parts {
                self.apply_snapshot_parts(audio, data);
                if self.episodes_trained >= target {
                    break;
                }
            }
            if self.worker.state().is_faulted() || self.worker.state().is_terminated() {
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn handle_transport_action(&mut self, action: PlaybackAction, ctx: &egui::Context) {
        match action {
            PlaybackAction::Play => {
                let _ = self.worker.send_command(SimCommand::TrainEpisodes(100));
            }
            PlaybackAction::Pause => {
                let _ = self.worker.send_command(SimCommand::Pause);
            }
            PlaybackAction::Step => {
                let _ = self.worker.send_command(SimCommand::Step(1));
            }
            PlaybackAction::StepBack | PlaybackAction::ScrubTo(_) => {}
            PlaybackAction::Reset => {
                self.reset();
                ctx.request_repaint();
            }
        }
    }

    fn draw_side_panel(&mut self, parent_ui: &mut egui::Ui, ctx: &egui::Context, legend_size: f32) {
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "q_table_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
            parent_ui,
            self,
            |this, ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    this.draw_training_transport(ui, ctx);
                    ui.separator();
                    ui.heading("Maze Sculpting");
                    if render_rl_sculpt_toolbar(
                        ui,
                        "q_table_inspector",
                        &mut this.mdp,
                        &mut this.brush_kit,
                        &mut this.maze_preset,
                    ) {
                        this.sync_sculpt_to_worker();
                    }
                    if ui
                        .add(egui::Slider::new(&mut this.mdp.gamma, 0.0..=1.0).text("Discount (γ)"))
                        .changed()
                    {
                        this.sync_sculpt_to_worker();
                    }
                    this.draw_view_and_legend(ui, legend_size);
                    ui.separator();
                    render_sonification_panel(
                        ui,
                        "q_table_inspector",
                        &this.latest_audio,
                        !this.worker.state().is_running(),
                    );
                });
            },
            |this, ui| this.run_transport(ui, ctx, false),
        );
    }

    fn run_transport(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, render: bool) {
        let focused = self
            .brush_kit
            .focused_plot_id()
            .is_some_and(|id| ui.ctx().memory(|m| m.has_focus(id)));
        let t = PlaybackTransport::from_worker_state(
            "q_table_transport",
            "Q-Table Inspector",
            self.worker.state(),
        )
        .play_label("▶ Train 100")
        .step_label("⏭ Step Episode")
        .can_reset(true)
        .allow_space_shortcut(!focused);
        if let Some(a) = if render {
            t.show(ui)
        } else {
            t.poll_headless(ui)
        } {
            self.handle_transport_action(a, ctx);
        }
    }

    fn draw_training_transport(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Training Controls");
        let state = self.worker.state();
        ui.label(format!("Episodes Trained: {}", self.episodes_trained));
        if state.is_running() {
            let info = crate::app::SemanticPalette::from_visuals(ui.visuals()).info;
            ui.colored_label(info, "⏳ Training in background...");
        }
        ui.horizontal(|ui| {
            let lbl = ui.label("Solver:");
            let combo = egui::ComboBox::from_id_salt("q_table_solver")
                .selected_text(self.solver_mode.label())
                .show_ui(ui, |ui| {
                    for mode in [RlSolverMode::TabularQ, RlSolverMode::PolicyGradient] {
                        if ui
                            .selectable_value(&mut self.solver_mode, mode, mode.label())
                            .changed()
                        {
                            self.sync_sculpt_to_worker();
                        }
                    }
                });
            combo.response.labelled_by(lbl.id);
        });
        self.run_transport(ui, ctx, true);
        if ui
            .add_enabled(state.is_ready(), egui::Button::new("▶ Train 1000 Episodes"))
            .accessible_hover_text("Train the agent for 1000 episodes in the background")
            .clicked()
        {
            let _ = self.worker.send_command(SimCommand::TrainEpisodes(1000));
        }
    }
}

pub use canvas::q_value_cell_color;

impl InteractiveTool for QTableInspectorTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Q-Table Inspector"
    }
    fn domain(&self) -> &'static str {
        "ai"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let parts = self.worker.update().map(extract_snapshot_parts);
        if let Some((audio, data)) = parts {
            self.apply_snapshot_parts(audio, data);
        }
        if matches!(
            self.worker.state(),
            SimWorkerState::Running | SimWorkerState::Stepping
        ) {
            ctx.request_repaint();
        }

        let input_mode = ctx.data(|d| {
            d.get_temp(egui::Id::unique("INPUT_MODE"))
                .unwrap_or(InputMode::Mouse)
        });
        let legend_size = if input_mode == InputMode::Touch {
            44.0
        } else {
            15.0
        };
        self.draw_side_panel(ui, &ctx, legend_size);
        self.draw_heatmap(ui, 60.0);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for QTableInspectorTool {
    fn input_mut(&mut self) -> Option<&mut dyn crate::framework::ToolInputTarget> {
        Some(self)
    }
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
}

impl crate::framework::ToolInputTarget for QTableInspectorTool {
    fn on_brush(&mut self, ctx: &InteractionContext) {
        let Some(stroke) = ctx.brush_stroke else {
            return;
        };
        if apply_rl_brush_stroke(&mut self.mdp, &stroke) {
            self.refresh_snapshot_bellman();
            let _ = self
                .worker
                .send_command(SimCommand::ApplyBrushStroke(stroke));
            self.revision = self.revision.wrapping_add(1);
        }
    }
}

impl crate::framework::ToolPersistence for QTableInspectorTool {
    fn state_revision(&self) -> u64 {
        self.revision.max(1)
    }
    fn save_state(&self) -> Option<String> {
        self.save_preset_state()
    }
    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.try_load_preset_state(state)).map_err(crate::GuiError::from)
    }
    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        crate::async_sim::ui::worker_divergence_status(
            self.worker.state(),
            self.worker.diagnostic_report(),
        )
    }
    fn apply_runtime_recovery(&mut self, _action: crate::framework::RecoveryAction) -> bool {
        self.reset();
        true
    }
}
impl crate::framework::ToolExporter for QTableInspectorTool {
    fn export_capabilities(&self) -> crate::framework::ExportCapabilities {
        crate::framework::ExportCapabilities::plot()
    }
    fn export_plot_primitives(&self) -> Vec<egui_plot::ExportPrimitive> {
        self.build_q_table_primitives()
    }
    fn export_tables(&self) -> Vec<crate::framework::ExportTable> {
        self.build_q_table_export_tables()
    }
}
impl crate::framework::ToolStepping for QTableInspectorTool {
    fn step_simulation(&mut self) {
        self.step_q_table_episode();
    }
    fn set_suspended(&mut self, suspended: bool) {
        self.worker.set_suspended(suspended);
    }
}

// [cite:graph_parameters_rust]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "QTableInspectorTool",
        display_name: "Q-Table Inspector",
        domain: "ai",
        tags: &[
            "q-learning", "bellman", "temporal difference", "action-value",
            "reinforcement learning", "rl", "sonification",
        ],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(QTableInspectorTool::default()),
    }
}
