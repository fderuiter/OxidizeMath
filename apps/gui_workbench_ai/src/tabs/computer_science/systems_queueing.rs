#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::labeled_controls::{labeled_bounded_drag_value, labeled_drag_value};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use crate::framework::InteractiveTool;
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use oxidizemath::cs::systems::{
    ClosedJacksonNetwork, OpenJacksonNetwork, QuorumSystem, VectorClock,
};
use oxidizemath::cs::CsScratch;

const SCRATCH_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum SystemsMode {
    OpenJackson,
    ClosedJackson,
    VectorClock,
    QuorumSystem,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SystemsState {
    mode: SystemsMode,
    arrival_rate: f64,
    service_rate: f64,
    population: usize,
    node_uptime: f64,
    quorum_nodes: usize,
    clock_ticks_a: usize,
    clock_ticks_b: usize,
}

/// Interactive distributed systems & queueing workbench (`oxidizemath::cs::systems`).
pub struct SystemsQueueingTool {
    mode: SystemsMode,
    arrival_rate: f64,
    service_rate: f64,
    population: usize,
    node_uptime: f64,
    quorum_nodes: usize,
    clock_ticks_a: usize,
    clock_ticks_b: usize,
    scratch: CsScratch,
}

impl Default for SystemsQueueingTool {
    fn default() -> Self {
        Self {
            mode: SystemsMode::OpenJackson,
            arrival_rate: 1.5,
            service_rate: 4.0,
            population: 12,
            node_uptime: 0.9,
            quorum_nodes: 5,
            clock_ticks_a: 3,
            clock_ticks_b: 2,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

struct SystemsOutput {
    headline: String,
    rows: Vec<(String, String)>,
    curve_label: &'static str,
    curve_pts: Vec<[f64; 2]>,
}

impl SystemsQueueingTool {
    fn evaluate(&mut self) -> SystemsOutput {
        self.scratch.reset();
        match self.mode {
            SystemsMode::OpenJackson => self.eval_open_jackson(),
            SystemsMode::ClosedJackson => self.eval_closed_jackson(),
            SystemsMode::VectorClock => self.eval_vector_clock(),
            SystemsMode::QuorumSystem => self.eval_quorum(),
        }
    }

    fn eval_open_jackson(&mut self) -> SystemsOutput {
        let mu = self.service_rate.clamp(1.0, 20.0);
        let lam = self.arrival_rate.clamp(0.1, mu * 0.45);
        let routing = vec![0.0, 0.6, 0.2, 0.1, 0.0, 0.5, 0.0, 0.2, 0.0];
        let Ok(net) = OpenJacksonNetwork::new(
            vec![lam, 0.2 * lam, 0.1 * lam],
            vec![mu, mu * 0.9, mu * 0.8],
            routing,
        ) else {
            return SystemsOutput {
                headline: "Invalid Open Jackson parameters".into(),
                rows: Vec::new(),
                curve_label: "Response Time",
                curve_pts: Vec::new(),
            };
        };
        let mut tp = [0.0; 3];
        let mut util = [0.0; 3];
        let mut ql = [0.0; 3];
        let mut rt = [0.0; 3];
        let mut rows = Vec::new();
        let headline = match net.solve_into(&mut self.scratch, &mut tp, &mut util, &mut ql, &mut rt)
        {
            Ok((total_n, total_r)) => {
                for i in 0..3 {
                    rows.push((
                        format!("Station {}", i + 1),
                        format!(
                            "lambda={:.2}, rho={:.2}, L={:.2}, W={:.3}",
                            tp[i], util[i], ql[i], rt[i]
                        ),
                    ));
                }
                format!("Open Jackson Network: E[N]={total_n:.3}, E[R]={total_r:.3}")
            }
            Err(e) => format!("Unstable network: {e}"),
        };
        let curve_pts: Vec<[f64; 2]> = (0..3).map(|i| [(i + 1) as f64, ql[i]]).collect();
        SystemsOutput {
            headline,
            rows,
            curve_label: "Mean Queue Length L_i",
            curve_pts,
        }
    }

    fn eval_closed_jackson(&self) -> SystemsOutput {
        let mu = self.service_rate.clamp(1.0, 20.0);
        let pop = self.population.clamp(1, 30);
        let Ok(net) = ClosedJacksonNetwork::from_visit_ratios(
            vec![mu, mu * 0.8, mu * 1.2],
            vec![1.0, 0.7, 0.5],
        ) else {
            return SystemsOutput {
                headline: "Invalid Closed Jackson parameters".into(),
                rows: Vec::new(),
                curve_label: "Throughput",
                curve_pts: Vec::new(),
            };
        };
        let mut curve_pts = Vec::new();
        for n in 1..=pop {
            if let Ok(sol) = net.solve_mva(n) {
                curve_pts.push([n as f64, sol.system_throughput]);
            }
        }
        let rows = match net.solve_mva(pop) {
            Ok(sol) => (0..3)
                .map(|i| {
                    (
                        format!("Station {}", i + 1),
                        format!(
                            "rho={:.2}, L={:.2}, R={:.3}",
                            sol.utilizations[i],
                            sol.mean_queue_lengths[i],
                            sol.mean_response_times[i]
                        ),
                    )
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        SystemsOutput {
            headline: format!("Closed Jackson MVA (N={pop} jobs, 3 stations)"),
            rows,
            curve_label: "System Throughput X(N)",
            curve_pts,
        }
    }

    fn eval_vector_clock(&self) -> SystemsOutput {
        let mut vc_a = VectorClock::<3>::new();
        let mut vc_b = VectorClock::<3>::new();
        for _ in 0..self.clock_ticks_a.clamp(1, 20) {
            let _ = vc_a.tick(0);
        }
        for _ in 0..self.clock_ticks_b.clamp(1, 20) {
            let _ = vc_b.tick(1);
        }
        let order_before_merge = vc_a.compare(&vc_b);
        let mut vc_c = vc_a;
        vc_c.merge(&vc_b);
        let _ = vc_c.tick(2);
        let order_after = vc_a.compare(&vc_c);
        SystemsOutput {
            headline: format!(
                "VectorClock<3>: A vs B = {order_before_merge:?} · A vs C(merged) = {order_after:?}"
            ),
            rows: vec![
                ("Clock A".into(), format!("{:?}", vc_a.entries())),
                ("Clock B".into(), format!("{:?}", vc_b.entries())),
                (
                    "Clock C (merge+tick)".into(),
                    format!("{:?}", vc_c.entries()),
                ),
                (
                    "A happens-before C".into(),
                    vc_a.happens_before(&vc_c).to_string(),
                ),
            ],
            curve_label: "Clock C Logical Timestamps",
            curve_pts: vc_c
                .entries()
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v as f64])
                .collect(),
        }
    }

    fn eval_quorum(&self) -> SystemsOutput {
        let n = self.quorum_nodes.clamp(3, 9) | 1;
        let p = self.node_uptime.clamp(0.1, 0.99);
        let Ok(qs) = QuorumSystem::majority(n) else {
            return SystemsOutput {
                headline: "Invalid quorum size".into(),
                rows: Vec::new(),
                curve_label: "Availability",
                curve_pts: Vec::new(),
            };
        };
        let avail = qs.availability(p).unwrap_or(0.0);
        let curve_pts: Vec<[f64; 2]> = (1..=19)
            .map(|i| {
                let pi = i as f64 * 0.05;
                [
                    pi,
                    QuorumSystem::majority_availability(n, pi).unwrap_or(0.0),
                ]
            })
            .collect();
        SystemsOutput {
            headline: format!("Majority Quorum (N={n}): availability(p={p:.2}) = {avail:.4}"),
            rows: vec![
                ("Quorums Count".into(), qs.quorums().len().to_string()),
                (
                    "Intersection Property".into(),
                    qs.has_intersection_property().to_string(),
                ),
                ("Minimal Quorums".into(), qs.is_minimal().to_string()),
                ("Availability".into(), format!("{:.2}%", avail * 100.0)),
            ],
            curve_label: "Quorum Availability A(p)",
            curve_pts,
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Model:");
            for (mode, label) in [
                (SystemsMode::OpenJackson, "Open Jackson"),
                (SystemsMode::ClosedJackson, "Closed Jackson MVA"),
                (SystemsMode::VectorClock, "Vector Clock"),
                (SystemsMode::QuorumSystem, "Quorum System"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        self.draw_mode_inputs(ui);
    }

    fn draw_mode_inputs(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| match self.mode {
            SystemsMode::OpenJackson => {
                labeled_bounded_drag_value(
                    ui,
                    "Arrival lambda:",
                    &mut self.arrival_rate,
                    0.1..=8.0,
                    0.1,
                );
                labeled_bounded_drag_value(
                    ui,
                    "Service mu:",
                    &mut self.service_rate,
                    1.0..=20.0,
                    0.2,
                );
            }
            SystemsMode::ClosedJackson => {
                labeled_drag_value(
                    ui,
                    "Population N:",
                    egui::DragValue::new(&mut self.population).range(1..=30),
                );
                labeled_bounded_drag_value(
                    ui,
                    "Service mu:",
                    &mut self.service_rate,
                    1.0..=20.0,
                    0.2,
                );
            }
            SystemsMode::VectorClock => {
                labeled_drag_value(
                    ui,
                    "Node A Ticks:",
                    egui::DragValue::new(&mut self.clock_ticks_a).range(1..=20),
                );
                labeled_drag_value(
                    ui,
                    "Node B Ticks:",
                    egui::DragValue::new(&mut self.clock_ticks_b).range(1..=20),
                );
            }
            SystemsMode::QuorumSystem => {
                labeled_drag_value(
                    ui,
                    "Nodes (odd):",
                    egui::DragValue::new(&mut self.quorum_nodes).range(3..=9),
                );
                labeled_bounded_drag_value(
                    ui,
                    "Node Uptime p:",
                    &mut self.node_uptime,
                    0.1..=0.99,
                    0.02,
                );
            }
        });
    }
}

impl InteractiveTool for SystemsQueueingTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Systems & Queueing"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::TopBottomPanel::top("cs_systems_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let out = self.evaluate();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.colored_label(palette.info, egui::RichText::new(&out.headline).strong());
            egui::Grid::new("cs_systems_table")
                .striped(true)
                .show(ui, |ui| {
                    for (k, v) in &out.rows {
                        ui.strong(k);
                        ui.monospace(v);
                        ui.end_row();
                    }
                });
            ui.add_space(4.0_f32);
            Plot::new("cs_systems_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(
                        Line::new(out.curve_label, PlotPoints::new(out.curve_pts))
                            .width(2.0_f32)
                            .color(palette.series[4]),
                    );
                });
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
impl crate::framework::ToolCapabilitiesMut for SystemsQueueingTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}
impl crate::framework::ToolPersistence for SystemsQueueingTool {
    fn has_finite_parameters(&self) -> bool {
        self.arrival_rate.is_finite()
            && self.service_rate.is_finite()
            && self.node_uptime.is_finite()
            && (0.1..=20.0).contains(&self.service_rate)
            && (0.05..=0.99).contains(&self.node_uptime)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            self.arrival_rate,
            self.service_rate,
            self.population,
            self.node_uptime,
            self.quorum_nodes,
            self.clock_ticks_a,
            self.clock_ticks_b,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&SystemsState {
            mode: self.mode,
            arrival_rate: self.arrival_rate,
            service_rate: self.service_rate,
            population: self.population,
            node_uptime: self.node_uptime,
            quorum_nodes: self.quorum_nodes,
            clock_ticks_a: self.clock_ticks_a,
            clock_ticks_b: self.clock_ticks_b,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let parsed: SystemsState =
            serde_json::from_str(state).map_err(|e| format!("Invalid systems state: {e}"))?;
        if !parsed.arrival_rate.is_finite()
            || !parsed.service_rate.is_finite()
            || !parsed.node_uptime.is_finite()
            || !(0.1..=20.0).contains(&parsed.service_rate)
            || !(0.05..=0.99).contains(&parsed.node_uptime)
        {
            return Err("Systems parameters out of valid range".into());
        }
        self.mode = parsed.mode;
        self.arrival_rate = parsed.arrival_rate;
        self.service_rate = parsed.service_rate;
        self.population = parsed.population.clamp(1, 30);
        self.node_uptime = parsed.node_uptime;
        self.quorum_nodes = parsed.quorum_nodes.clamp(3, 9);
        self.clock_ticks_a = parsed.clock_ticks_a.clamp(1, 20);
        self.clock_ticks_b = parsed.clock_ticks_b.clamp(1, 20);
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for SystemsQueueingTool {
    fn theory_description(&self) -> String {
        "Open and closed Jackson queueing networks (traffic equations and Mean Value Analysis), Lamport/Fidge-Mattern vector clocks, and majority/grid quorum availability.".into()
    }

    fn phonetic_description(&self) -> String {
        "Distributed systems queueing networks, vector clocks, and quorum availability".into()
    }

    fn theory_citation(&self) -> String {
        "Jackson (1957); Reiser & Lavenberg (1980); Lamport (1978)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const SYSTEMS_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Majority Quorum Availability",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "QuorumSystem",
    "arrival_rate": 1.8,
    "service_rate": 5.0,
    "population": 16,
    "node_uptime": 0.85,
    "quorum_nodes": 7,
    "clock_ticks_a": 4,
    "clock_ticks_b": 3
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "SystemsQueueingTool",
        display_name: "Systems & Queueing",
        domain: "cs",
        tags: &["jackson", "queueing", "mva", "vector-clock", "quorum", "distributed"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 6,
        build: || Box::new(SystemsQueueingTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_systems_quorum",
        title: "Majority Quorum Availability",
        description: "Analyze intersection properties and exact availability curves for a 7-node quorum.",
        category: "Distributed Systems",
        icon: "🌐",
        domain: "cs",
        tool_name: Some("SystemsQueueingTool"),
        preset_generator: || SYSTEMS_PRESET_JSON,
    }
}

// [cite:cs]
