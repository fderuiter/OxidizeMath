#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

#[path = "ualbf_diagram.rs"]
mod diagram;
use crate::accessibility::AccessibleHoverText;
use crate::framework::{ExportCapabilities, ExportCell, ExportTable, InteractiveTool};
use eframe::egui;
use oxidizemath::pure_math::number_theory::ualbf::{ualbf_search, UalbfSearchResult};

/// `UalbfWidget` (a struct).
pub struct UalbfWidget {
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
    result: Option<UalbfSearchResult>,
    status_message: String,
    selected_phase: usize,
}

impl Default for UalbfWidget {
    fn default() -> Self {
        Self {
            limit_p: 200,
            max_exponent: 1,
            stop_threshold_log: 10.0,
            result: None,
            status_message: String::from("Ready. Configure parameters and click Run."),
            selected_phase: 0,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct UalbfState {
    limit_p: u64,
    max_exponent: u32,
    stop_threshold_log: f64,
}

impl InteractiveTool for UalbfWidget {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "UALBF"
    }
    fn domain(&self) -> &'static str {
        "number_theory"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("UALBF: Unified Algebraic-Lattice Bipartition Framework");
            ui.label(
                "A synthesis of ALCF and AMBS for proving lower bounds on quasiperfect numbers.",
            );
            ui.add_space(10.0);
            self.render_parameters_group(ui);
            ui.label(&self.status_message);
            ui.add_space(6.0);
            diagram::render_ualbf_bounds_diagram(
                ui,
                self.limit_p,
                self.max_exponent,
                self.stop_threshold_log,
                self.result.as_ref(),
                &mut self.selected_phase,
            );
            self.render_results_panel(ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for UalbfWidget {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for UalbfWidget {
    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.limit_p,
            self.max_exponent,
            self.stop_threshold_log,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&UalbfState {
            limit_p: self.limit_p,
            max_exponent: self.max_exponent,
            stop_threshold_log: self.stop_threshold_log,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: UalbfState =
            serde_json::from_str(state).map_err(|e| format!("Invalid UALBF state: {e}"))?;
        if !(100..=10_000).contains(&parsed.limit_p)
            || !(1..=4).contains(&parsed.max_exponent)
            || !parsed.stop_threshold_log.is_finite()
            || !(10.0..=15.0).contains(&parsed.stop_threshold_log)
        {
            return Err("UALBF parameters out of bounds".into());
        }
        self.limit_p = parsed.limit_p;
        self.max_exponent = parsed.max_exponent;
        self.stop_threshold_log = parsed.stop_threshold_log;
        self.result = None;
        self.status_message = String::from("Ready. Configure parameters and click Run.");
        Ok(())
    }
}

impl crate::framework::ToolExporter for UalbfWidget {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::dataset_only()
    }
    fn export_tables(&self) -> Vec<ExportTable> {
        self.build_ualbf_tables()
    }
}

impl UalbfWidget {
    fn build_ualbf_tables(&self) -> Vec<ExportTable> {
        let (status, valid, pruned, prefixes, rejected, checked) = match &self.result {
            Some(r) => (
                "completed",
                r.valid_components as i64,
                r.pruned_components as i64,
                r.prefix_count as i64,
                r.rejected_by_lattice as i64,
                r.candidates_checked as i64,
            ),
            None => ("starter_summary", 0, 0, 0, 0, 0),
        };
        let row = vec![
            ExportCell::Int(self.limit_p as i64),
            ExportCell::Int(i64::from(self.max_exponent)),
            ExportCell::Float(self.stop_threshold_log),
            ExportCell::text(status),
            ExportCell::Int(valid),
            ExportCell::Int(pruned),
            ExportCell::Int(prefixes),
            ExportCell::Int(rejected),
            ExportCell::Int(checked),
        ];
        vec![ExportTable::new(
            "UALBF Search Summary",
            vec![
                "limit_p".into(),
                "max_exponent".into(),
                "stop_threshold_log".into(),
                "status".into(),
                "valid_components".into(),
                "pruned_components".into(),
                "prefix_count".into(),
                "rejected_by_lattice".into(),
                "candidates_checked".into(),
            ],
            vec![row],
        )]
    }

    fn render_parameters_group(&mut self, ui: &mut egui::Ui) {
        ui.group(|ui| {
            ui.label(egui::RichText::new("UALBF Parameters").strong());
            let mut limit_p_f = self.limit_p as f64;
            ui.add(egui::Slider::new(&mut limit_p_f, 100.0..=10000.0).text("Prime limit"));
            self.limit_p = limit_p_f as u64;

            let mut max_exp_f = self.max_exponent as f64;
            ui.add(
                egui::Slider::new(&mut max_exp_f, 1.0..=4.0)
                    .text("Max exponent")
                    .step_by(1.0),
            );
            self.max_exponent = max_exp_f as u32;

            ui.add(
                egui::Slider::new(&mut self.stop_threshold_log, 10.0..=15.0)
                    .text("Stop threshold (10^x)"),
            );

            if ui
                .button("▶ Run UALBF Pipeline")
                .accessible_hover_text(
                    "Execute the Unified Algebraic-Lattice Bipartition Framework search pipeline",
                )
                .clicked()
            {
                self.execute_pipeline();
            }
        });
    }

    fn execute_pipeline(&mut self) {
        let threshold_str = format!("{:.0}", 10f64.powf(self.stop_threshold_log));
        let target_max = "1000000000000";
        match ualbf_search(self.limit_p, self.max_exponent, &threshold_str, target_max) {
            Ok(result) => {
                self.status_message = format!(
                    "Done. Valid: {}, Pruned: {}, Prefixes: {}, Rejected: {}, Candidates: {}",
                    result.valid_components,
                    result.pruned_components,
                    result.prefix_count,
                    result.rejected_by_lattice,
                    result.candidates_checked,
                );
                self.result = Some(result);
            }
            Err(e) => {
                self.status_message = format!("Error: {e}");
                self.result = None;
            }
        }
    }

    fn render_results_panel(&self, ui: &mut egui::Ui) {
        let Some(ref result) = self.result else {
            return;
        };
        ui.separator();
        ui.label(egui::RichText::new("Results").strong());
        ui.label(format!(
            "Phase 1 — Valid components: {}",
            result.valid_components
        ));
        ui.label(format!(
            "Phase 1 — Pruned components: {}",
            result.pruned_components
        ));
        ui.label(format!("Phase 2 — Prefix count: {}", result.prefix_count));
        ui.label(format!(
            "Phase 3 — Rejected by lattice oracle: {}",
            result.rejected_by_lattice
        ));
        ui.label(format!(
            "Phase 4 — Candidates checked: {}",
            result.candidates_checked
        ));
    }
}

// [cite:ualbf_quasiperfect]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "UalbfWidget",
        display_name: "UALBF",
        domain: "number_theory",
        tags: &["quasiperfect", "divisor", "abundant", "algebraic lattice", "sigma"],
        legacy_aliases: &[],
        module_tokens: &["ualbf_quasiperfect", "quasiperfect_alcf"],
        paper_tokens: &["ualbf_quasiperfect", "quasiperfect_alcf"],
        default_priority: 1,
        build: || Box::new(UalbfWidget::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for UalbfWidget {
    fn theory_description(&self) -> String {
        format!(
            "Unified Algebraic-Lattice Bipartition Framework (UALBF) for establishing lower bounds on hypothetical quasiperfect numbers, searching prime base $p \\le {}$ with maximum exponent {}.",
            self.limit_p, self.max_exponent
        )
    }
    fn phonetic_description(&self) -> String {
        "Unified Algebraic-Lattice Bipartition Framework for quasiperfect numbers theory".into()
    }
    fn theory_citation(&self) -> String {
        "Unified Algebraic-Lattice Bipartition Framework for Quasiperfect Numbers (de Ruiter, 2025)"
            .into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "UALBF Quasiperfect Search",
    "domain": "number_theory",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "limit_p": 500,
    "max_exponent": 2,
    "stop_threshold_log": 12.0
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "ualbf_starter",
        title: "UALBF Quasiperfect Search",
        description: "Unified Algebraic-Lattice Bipartition Framework search for quasiperfect number lower bounds.",
        category: "Number Theory",
        icon: "🧮",
        domain: "number_theory",
        tool_name: Some("UalbfWidget"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}
