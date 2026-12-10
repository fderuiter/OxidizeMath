#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::framework::{ExportCapabilities, InteractiveTool, PlaybackAction, PlaybackTransport};
use eframe::egui;
use egui_plot::{Bar, BarChart, Line, Plot, PlotPoint, Points};
use oxidizemath::biology::neuroscience::HodgkinHuxleyNeuron;
use std::collections::VecDeque;

#[path = "spike_analysis/sonification.rs"]
mod sonification;

/// `SpikeAnalysisTool` (a struct).
pub struct SpikeAnalysisTool {
    pub(super) neuron: HodgkinHuxleyNeuron,
    time: f64,
    pub(super) is_running: bool,
    history_points: Vec<PlotPoint>,
    spike_times: Vec<f64>,
    spike_plot_points: Vec<PlotPoint>,
    pub(super) isis: VecDeque<f64>,
    pub(super) last_voltage: f64,
    pub(super) input_current: f64,
    pub(super) spike_threshold: f64,
    pub(super) simulation_speed: usize,
    spiked_in_frame: bool,
    pub(super) sonification: crate::audio::SonificationFrame,
    pub(super) audio_settings: crate::audio::AcousticSettings,
}

impl Default for SpikeAnalysisTool {
    fn default() -> Self {
        Self {
            neuron: HodgkinHuxleyNeuron::new(-65.0),
            time: 0.0,
            is_running: false,
            history_points: Vec::new(),
            spike_times: Vec::new(),
            spike_plot_points: Vec::new(),
            isis: VecDeque::new(),
            last_voltage: -65.0,
            input_current: 10.0,
            spike_threshold: 0.0,
            simulation_speed: 10,
            spiked_in_frame: false,
            sonification: crate::audio::SonificationFrame::silent(),
            audio_settings: crate::audio::AcousticSettings::default(),
        }
    }
}

impl InteractiveTool for SpikeAnalysisTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Spike Train Analysis"
    }
    fn domain(&self) -> &'static str {
        "neuroscience"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.draw_controls(ui);
        self.draw_plots(ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            sonifier: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
impl crate::framework::ToolCapabilitiesMut for SpikeAnalysisTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn stepping_mut(&mut self) -> Option<&mut dyn crate::framework::ToolStepping> {
        Some(self)
    }
    fn sonifier_mut(&mut self) -> Option<&mut dyn crate::framework::ToolSonifier> {
        Some(self)
    }
}
impl crate::framework::ToolPersistence for SpikeAnalysisTool {
    fn state_revision(&self) -> u64 {
        self.compute_state_revision()
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.deserialize_state(state)).map_err(crate::GuiError::from)
    }
}
impl crate::framework::ToolExporter for SpikeAnalysisTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot().with_audio()
    }
}
impl crate::framework::ToolStepping for SpikeAnalysisTool {
    fn step_simulation(&mut self) {
        Self::step_simulation(self);
    }
}
impl crate::framework::ToolSonifier for SpikeAnalysisTool {
    fn sonification_frame(&self) -> Option<crate::audio::SonificationFrame> {
        Some(self.current_sonification_frame())
    }

    fn acoustic_settings(&self) -> crate::audio::AcousticSettings {
        self.get_audio_settings()
    }

    fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        self.update_audio_settings(settings);
    }

    fn sample_sonification_frames(
        &mut self,
        frame_count: usize,
    ) -> Vec<crate::audio::SonificationFrame> {
        self.render_wav_frames(frame_count)
    }
}

// [cite:dwarf_galaxy_empirical_dependencies]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "SpikeAnalysisTool",
        display_name: "Spike Train Analysis",
        domain: "neuroscience",
        tags: &["isi", "inter-spike interval", "firing rate", "electrophysiology"],
        legacy_aliases: &[],
        module_tokens: &["computational_biology", "biology"],
        paper_tokens: &["computational_biology"],
        default_priority: 1,
        build: || Box::new(SpikeAnalysisTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for SpikeAnalysisTool {
    fn theory_description(&self) -> String {
        format!(
            "Hodgkin-Huxley action potential kinetics and inter-spike interval (ISI) statistical distribution under injected current $I_{{ext}} = {:.1}\\,\\mu\\text{{A/cm}}^2$: $C_m \\frac{{dV}}{{dt}} = I_{{ext}} - \\bar{{g}}_{{Na}} m^3 h (V - E_{{Na}}) - \\bar{{g}}_K n^4 (V - E_K) - g_L (V - E_L)$ with detection threshold ${:.1}\\,\\text{{mV}}$.",
            self.input_current, self.spike_threshold
        )
    }
    fn phonetic_description(&self) -> String {
        "Hodgkin-Huxley action potential spike train and inter-spike interval theory".into()
    }
    fn theory_citation(&self) -> String {
        "A Quantitative Description of Membrane Current and Its Application to Conduction and Excitation in Nerve (Hodgkin & Huxley, 1952); Neuronal Dynamics (Gerstner et al., 2014)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spike_analysis_simulation_and_borrowed_slices() {
        let mut tool = SpikeAnalysisTool::default();
        assert!(tool.history_points.is_empty());
        assert!(tool.spike_plot_points.is_empty());

        tool.step_once();
        assert!(!tool.is_running);
        assert_eq!(tool.history_points.len(), 1);
        assert!((tool.time - 0.01).abs() < 1e-9);

        tool.simulation_speed = 50;
        tool.input_current = 20.0;
        for _ in 0..100 {
            tool.step_simulation();
        }

        assert!(!tool.history_points.is_empty());

        {
            let history_slice: &[PlotPoint] = &tool.history_points[..];
            let history_points: egui_plot::PlotPoints<'_> = history_slice.into();
            assert!(matches!(history_points, egui_plot::PlotPoints::Borrowed(_)));
            assert_eq!(history_points.points().len(), tool.history_points.len());

            let spike_slice: &[PlotPoint] = &tool.spike_plot_points[..];
            let spike_plot_points: egui_plot::PlotPoints<'_> = spike_slice.into();
            assert!(matches!(
                spike_plot_points,
                egui_plot::PlotPoints::Borrowed(_)
            ));
            assert_eq!(
                spike_plot_points.points().len(),
                tool.spike_plot_points.len()
            );
        }

        let old_threshold = tool.spike_threshold;
        tool.record_spike(12.34);
        assert!(!tool.spike_plot_points.is_empty());
        assert_eq!(tool.spike_plot_points.last().unwrap().y, old_threshold);

        let new_threshold = 15.0;
        tool.spike_threshold = new_threshold;
        for pt in &mut tool.spike_plot_points {
            pt.y = tool.spike_threshold;
        }
        assert_eq!(tool.spike_plot_points.last().unwrap().y, new_threshold);

        tool.reset();
        assert!(tool.history_points.is_empty());
        assert!(tool.spike_plot_points.is_empty());
        assert!(tool.spike_times.is_empty());
        assert_eq!(tool.time, 0.0);
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Spike Train Raster & ISI",
    "domain": "neuroscience",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "input_current": 15.0,
    "spike_threshold": 0.0,
    "simulation_speed": 20,
    "is_running": false
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "spike_analysis_starter",
        title: "Spike Train Raster & ISI",
        description: "Hodgkin-Huxley membrane voltage spike raster and inter-spike interval (ISI) histogram analysis.",
        category: "Electrophysiology",
        icon: "📈",
        domain: "neuroscience",
        tool_name: Some("SpikeAnalysisTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

#[path = "spike_analysis_impls.rs"]
mod spike_analysis_impls;
