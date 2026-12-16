#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::turbulence_atlas::{TurbulenceCartographer, TURBULENCE_ATLAS_AXIS_PAIRS};
use crate::async_sim::atlas::{AtlasTeleportEvent, RegimeCartographer};
use eframe::egui;
use egui_plot::{Line, Plot, PlotPoints};
use oxidizemath::physics::fluid_dynamics::regimes::{
    FlatPlateClassifier, FlowClassifier, FlowRegime, PipeFlowClassifier,
};

#[derive(PartialEq, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(crate) enum Geometry {
    Pipe,
    FlatPlate,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TurbulenceState {
    density: f64,
    dynamic_viscosity: f64,
    velocity: f64,
    length: f64,
    geometry: Geometry,
}

/// `TurbulenceTool` (a struct).
pub struct TurbulenceTool {
    // Physics Parameters
    pub(crate) density: f64,           // kg/m^3
    pub(crate) dynamic_viscosity: f64, // Pa.s
    #[doc(hidden)]
    pub velocity: f64, // m/s
    pub(crate) length: f64,            // m (Diameter or Length)
    pub(crate) geometry: Geometry,

    // Visualization State
    /// `time` (a struct field).
    pub time: f64,
    /// `paused` (a struct field).
    pub paused: bool,
}

const TURBULENCE_STEP_DT: f64 = 0.05;

impl Default for TurbulenceTool {
    fn default() -> Self {
        Self {
            density: 1000.0,          // Water
            dynamic_viscosity: 0.001, // Water at 20C
            velocity: 1.0,
            length: 1.0,
            geometry: Geometry::Pipe,
            time: 0.0,
            paused: false,
        }
    }
}

use crate::framework::{InteractiveTool, PlaybackAction, PlaybackTransport};

impl TurbulenceTool {
    fn run_transport(&mut self, ui: &mut egui::Ui, reset_this_frame: &mut bool, render: bool) {
        let transport =
            PlaybackTransport::in_thread("turbulence_transport", "Turbulence", !self.paused);
        let action = if render {
            transport.show(ui)
        } else {
            transport.poll_headless(ui)
        };
        if let Some(action) = action {
            match action {
                PlaybackAction::Play => self.paused = false,
                PlaybackAction::Pause => self.paused = true,
                PlaybackAction::Step => {
                    self.paused = true;
                    self.update(TURBULENCE_STEP_DT);
                }
                PlaybackAction::Reset => {
                    self.time = 0.0;
                    *reset_this_frame = true;
                }
                PlaybackAction::StepBack | PlaybackAction::ScrubTo(_) => {}
            }
        }
    }
}

impl InteractiveTool for TurbulenceTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Turbulence / Reynolds Analysis"
    }

    fn domain(&self) -> &'static str {
        "fluid_dynamics"
    }

    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();

        let mut reynolds_number = 0.0;

        // Calculate Reynolds Number
        // Re = (rho * v * L) / mu
        if self.dynamic_viscosity > 0.0 {
            reynolds_number = (self.density * self.velocity * self.length) / self.dynamic_viscosity;
        }

        // Classify Regime
        let regime = match self.geometry {
            Geometry::Pipe => {
                let classifier = PipeFlowClassifier;
                classifier.classify(reynolds_number)
            }
            Geometry::FlatPlate => {
                let classifier = FlatPlateClassifier;
                classifier.classify(reynolds_number)
            }
        };

        let mut reset_this_frame = false;
        let panel_id = crate::framework::scoped_panel_id(ui, "turbulence_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
            ui,
            &mut (&mut *self, &mut reset_this_frame),
            |(tool, reset_this_frame), ui| {
                ui.heading("Turbulence Analysis");
                ui.separator();

                tool.run_transport(ui, reset_this_frame, true);
                ui.separator();

                ui.label("Geometry");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut tool.geometry, Geometry::Pipe, "Pipe Flow");
                    ui.radio_value(&mut tool.geometry, Geometry::FlatPlate, "Flat Plate");
                });

                ui.separator();
                ui.heading("Fluid Properties");
                crate::accessibility::labeled_controls::labeled_drag_value(
                    ui,
                    "Density (kg/m³)",
                    egui::DragValue::new(&mut tool.density)
                        .speed(10.0)
                        .range(0.0..=20000.0),
                );
                crate::accessibility::labeled_controls::labeled_drag_value(
                    ui,
                    "Dynamic Viscosity (Pa·s)",
                    egui::DragValue::new(&mut tool.dynamic_viscosity)
                        .speed(0.0001)
                        .range(1e-6..=10.0),
                );

                ui.separator();
                ui.heading("Flow Parameters");
                crate::accessibility::labeled_controls::labeled_drag_value(
                    ui,
                    "Velocity (m/s)",
                    egui::DragValue::new(&mut tool.velocity)
                        .speed(0.1)
                        .range(0.0..=1000.0),
                );
                let length_label = match tool.geometry {
                    Geometry::Pipe => "Diameter (m)",
                    Geometry::FlatPlate => "Length (m)",
                };
                crate::accessibility::labeled_controls::labeled_drag_value(
                    ui,
                    length_label,
                    egui::DragValue::new(&mut tool.length)
                        .speed(0.01)
                        .range(0.0..=100.0),
                );

                ui.separator();
                ui.heading("Results");
                ui.label(format!("Reynolds Number: {:.2}", reynolds_number));

                let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
                let (regime_text, color) = match regime {
                    FlowRegime::Laminar => ("Laminar", palette.success),
                    FlowRegime::Transitional => ("Transitional", palette.warning),
                    FlowRegime::Turbulent => ("Turbulent", palette.error),
                };
                ui.colored_label(color, format!("Regime: {}", regime_text));

                ui.separator();
                ui.label("Presets:");
                if ui.button("💧 Water in Pipe").clicked() {
                    tool.density = 1000.0;
                    tool.dynamic_viscosity = 0.001;
                    tool.geometry = Geometry::Pipe;
                    tool.length = 0.1;
                    tool.velocity = 0.5;
                }
                if ui.button("💨 Air over Wing").clicked() {
                    tool.density = 1.225;
                    tool.dynamic_viscosity = 1.81e-5;
                    tool.geometry = Geometry::FlatPlate;
                    tool.length = 1.0;
                    tool.velocity = 50.0;
                }
                if ui.button("🍯 Honey").clicked() {
                    tool.density = 1420.0;
                    tool.dynamic_viscosity = 10.0;
                    tool.velocity = 0.1;
                }
            },
            |(tool, reset_this_frame), ui| tool.run_transport(ui, reset_this_frame, false),
        );

        egui::CentralPanel::default().show_inside(ui, |ui| {
            Plot::new("turbulence_plot")
                .data_aspect(1.0)
                .view_aspect(0.5)
                .show(ui, |plot_ui| {
                    // Visualize flow lines
                    let n_lines = 10;
                    let length = 10.0;

                    for i in 0..n_lines {
                        let y_base = (i as f64 - n_lines as f64 / 2.0) * 1.0;

                        let points: PlotPoints = (0..100)
                            .map(|j| {
                                let x = (j as f64 / 100.0) * length;

                                let noise = match regime {
                                    FlowRegime::Laminar => 0.0,
                                    FlowRegime::Transitional => {
                                        if x > length * 0.3 {
                                            0.2 * (3.0 * x + self.time * 5.0 + (i as f64)).sin()
                                        } else {
                                            0.0
                                        }
                                    }
                                    FlowRegime::Turbulent => {
                                        // Simple pseudo-randomness based on position and time
                                        let phase1 = x * 10.0 + self.time * 10.0 + (i as f64);
                                        let phase2 = x * 23.0 - self.time * 15.0 + (i as f64 * 2.0);
                                        let amp = (x / length).powf(0.5); // Turbulence increases downstream
                                        amp * (0.2 * phase1.sin()
                                            + 0.1 * phase2.sin()
                                            + 0.1 * (phase1 * 3.0).cos())
                                    }
                                };

                                [x, y_base + noise]
                            })
                            .collect();

                        // Line::new requires name as first argument in egui_plot 0.34
                        let line_color = crate::app::SemanticPalette::from_visuals(
                            &plot_ui.ctx().style().visuals,
                        )
                        .series_color(0);
                        plot_ui.line(Line::new("Streamline", points).color(line_color));
                    }
                });
        });

        if !self.paused && !reset_this_frame {
            let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
            self.update(dt);
            ctx.request_repaint();
        }
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            atlas: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for TurbulenceTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn atlas_mut(&mut self) -> Option<&mut dyn crate::framework::ToolAtlasProvider> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for TurbulenceTool {
    fn state_revision(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.density.to_bits().hash(&mut h);
        self.dynamic_viscosity.to_bits().hash(&mut h);
        self.velocity.to_bits().hash(&mut h);
        self.length.to_bits().hash(&mut h);
        (self.geometry as u8).hash(&mut h);
        h.finish().max(1)
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&TurbulenceState {
            density: self.density,
            dynamic_viscosity: self.dynamic_viscosity,
            velocity: self.velocity,
            length: self.length,
            geometry: self.geometry,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let loaded: TurbulenceState =
            serde_json::from_str(state).map_err(|e| format!("Invalid turbulence state: {e}"))?;
        if ![
            loaded.density,
            loaded.dynamic_viscosity,
            loaded.velocity,
            loaded.length,
        ]
        .iter()
        .all(|v| v.is_finite())
            || !(0.0..=20_000.0).contains(&loaded.density)
            || loaded.density <= 0.0
            || !(1e-6..=10.0).contains(&loaded.dynamic_viscosity)
            || !(0.0..=1000.0).contains(&loaded.velocity)
            || !(0.0..=100.0).contains(&loaded.length)
            || loaded.length <= 0.0
        {
            return Err("Turbulence fluid or geometry parameters out of bounds".into());
        }
        self.density = loaded.density;
        self.dynamic_viscosity = loaded.dynamic_viscosity;
        self.velocity = loaded.velocity;
        self.length = loaded.length;
        self.geometry = loaded.geometry;
        Ok(())
    }
}

impl crate::framework::ToolAtlasProvider for TurbulenceTool {
    fn atlas_axis_pairs(&self) -> &'static [(&'static str, &'static str)] {
        TURBULENCE_ATLAS_AXIS_PAIRS
    }

    fn active_atlas_coords(&self, axis_keys: (&'static str, &'static str)) -> (f64, f64) {
        self.turb_atlas_coords(axis_keys)
    }

    fn atlas_context_signature(&self, axis_keys: (&'static str, &'static str)) -> u64 {
        self.turb_atlas_signature(axis_keys)
    }

    fn build_atlas_cartographer(
        &self,
        axis_keys: (&'static str, &'static str),
    ) -> Option<std::sync::Arc<dyn RegimeCartographer>> {
        TurbulenceCartographer::new(self, axis_keys)
            .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn RegimeCartographer>)
    }

    fn apply_atlas_teleport(&mut self, ev: AtlasTeleportEvent) {
        self.apply_turbulence_teleport(ev);
    }
}

impl TurbulenceTool {
    /// `update` (a method).
    pub fn update(&mut self, dt: f64) {
        self.time += dt;
    }
}

// [cite:generative_turbulence]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "TurbulenceTool",
        display_name: "Turbulence / Reynolds Analysis",
        domain: "fluid_dynamics",
        tags: &["reynolds", "laminar", "boundary layer", "pipe flow", "viscosity"],
        legacy_aliases: &[],
        module_tokens: &["generative_turbulence"],
        paper_tokens: &["generative_turbulence"],
        default_priority: 1,
        build: || Box::new(TurbulenceTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for TurbulenceTool {
    fn theory_description(&self) -> String {
        let re = (self.density * self.velocity * self.length) / self.dynamic_viscosity;
        let geom_str = match self.geometry {
            Geometry::Pipe => "pipe flow with critical threshold $Re_c \\approx 2300$",
            Geometry::FlatPlate => "boundary layer over a flat plate with transition threshold $Re_c \\approx 5 \\times 10^5$",
        };
        format!(
            "Fluid flow regime analysis for {} governed by Reynolds number $Re = \\frac{{\\rho v L}}{{\\mu}} = {:.1}$.",
            geom_str, re
        )
    }
    fn phonetic_description(&self) -> String {
        "Reynolds number and turbulence flow regime theory".into()
    }
    fn theory_citation(&self) -> String {
        "Turbulent Flows (Pope, 2000); Boundary-Layer Theory (Schlichting & Gersten, 2016)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "Laminar".into(),
            "Viscous forces dominate, smooth streamline flow".into(),
        );
        map.insert(
            "Transitional".into(),
            "Onset of turbulent spots and velocity fluctuations".into(),
        );
        map.insert(
            "Turbulent".into(),
            "Inertial forces dominate, chaotic eddy vortex cascades".into(),
        );
        map
    }

    fn theory_parameters(
        &self,
    ) -> std::collections::HashMap<
        String,
        oxidizemath::scientific_metadata::theory::ParameterConstraint,
    > {
        use oxidizemath::scientific_metadata::theory::ParameterConstraint;
        let c = |min, max, step| ParameterConstraint { min, max, step };
        std::collections::HashMap::from([
            ("density".to_string(), c(0.1, 20_000.0, 10.0)),
            ("dynamic_viscosity".to_string(), c(1e-6, 10.0, 1e-4)),
            ("velocity".to_string(), c(0.01, 1000.0, 0.1)),
            ("length".to_string(), c(0.001, 100.0, 0.01)),
        ])
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Reynolds Flow Regime Analysis",
    "domain": "fluid_dynamics",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "density": 1.225,
    "dynamic_viscosity": 0.0000181,
    "velocity": 25.0,
    "length": 1.0,
    "geometry": "FlatPlate"
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "turbulence_starter",
        title: "Reynolds Flow Regime Analysis",
        description: "Re = ρvL/μ: Laminar, transitional, and turbulent flow classification in pipe and flat-plate geometries.",
        category: "Turbulent Flow",
        icon: "🌪️",
        domain: "fluid_dynamics",
        tool_name: Some("TurbulenceTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

#[cfg(test)]
#[path = "turbulence_tests.rs"]
mod tests;
