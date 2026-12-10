#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use crate::accessibility::AccessibleHoverText;
use crate::framework::InteractiveTool;
use eframe::egui;
use egui_plot::{Bar, BarChart, Plot};
use oxidizemath::pure_math::number_theory::partitions;

#[derive(PartialEq, Clone, Copy, serde::Serialize, serde::Deserialize)]
enum PartitionFunctionType {
    PStar,
    M,
    TStar,
    A,
    B,
    K,
    L,
    FK,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PartitionsState {
    precision: usize,
    selected_function: PartitionFunctionType,
    f_k_val: usize,
}

/// `PartitionsWidget` (a struct).
pub struct PartitionsWidget {
    precision: usize,
    selected_function: PartitionFunctionType,
    f_k_val: usize,
    coeffs: Vec<i64>,
}

impl Default for PartitionsWidget {
    fn default() -> Self {
        let mut widget = Self {
            precision: 20,
            selected_function: PartitionFunctionType::PStar,
            f_k_val: 1,
            coeffs: Vec::new(),
        };
        widget.calculate();
        widget
    }
}

impl PartitionsWidget {
    fn calculate(&mut self) {
        let q_series = match self.selected_function {
            PartitionFunctionType::PStar => partitions::gen_p_star(self.precision),
            PartitionFunctionType::M => partitions::gen_m(self.precision),
            PartitionFunctionType::TStar => partitions::gen_t_star(self.precision),
            PartitionFunctionType::A => partitions::gen_a(self.precision),
            PartitionFunctionType::B => partitions::gen_b(self.precision),
            PartitionFunctionType::K => partitions::gen_k(self.precision),
            PartitionFunctionType::L => partitions::gen_l(self.precision),
            PartitionFunctionType::FK => partitions::f_k(self.f_k_val, self.precision),
        };

        self.coeffs = q_series.coeffs;
    }
}

impl InteractiveTool for PartitionsWidget {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Partition Function"
    }
    fn domain(&self) -> &'static str {
        "number_theory"
    }

    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    fn show_inside(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Partition Function & Q-Series");
            ui.label("Calculate and visualize restricted partition functions.");

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.set_min_width(200.0);
                    ui.heading("Configuration");

                    ui.add(
                        egui::Slider::new(&mut self.precision, 1..=200)
                            .text("Precision (max q power)"),
                    );

                    ui.separator();
                    ui.label("Select Partition Function:");

                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::PStar,
                        "P*(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::M,
                        "M(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::TStar,
                        "T*(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::A,
                        "A(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::B,
                        "B(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::K,
                        "K(n)",
                    );
                    ui.radio_value(
                        &mut self.selected_function,
                        PartitionFunctionType::L,
                        "L(n)",
                    );
                    ui.horizontal(|ui| {
                        ui.radio_value(
                            &mut self.selected_function,
                            PartitionFunctionType::FK,
                            "f_k(n)",
                        );
                        if self.selected_function == PartitionFunctionType::FK {
                            ui.add(egui::DragValue::new(&mut self.f_k_val).range(1..=100));
                            ui.label("k");
                        }
                    });

                    ui.separator();

                    if ui
                        .button("▶ Calculate")
                        .accessible_hover_text(
                            "Calculate the Q-series coefficients up to the given precision",
                        )
                        .clicked()
                    {
                        self.calculate();
                    }

                    if !self.coeffs.is_empty() {
                        ui.separator();
                        ui.label("Calculated Coefficients:");
                        let scroll_out =
                            egui::ScrollArea::vertical()
                                .max_height(300.0)
                                .show(ui, |ui| {
                                    for (n, coeff) in self.coeffs.iter().enumerate() {
                                        ui.label(format!("n = {}: {}", n, coeff));
                                    }
                                });
                        crate::accessibility::labeled_controls::register_scroll_area_a11y(
                            ui.ctx(),
                            scroll_out.id,
                            "Calculated coefficients",
                            true,
                            false,
                        );
                    }
                });

                ui.separator();

                ui.vertical(|ui| {
                    ui.heading("Partition Function Plot");
                    ui.label("Bar chart of coefficients for the selected generating function.");

                    if self.coeffs.is_empty() {
                        ui.label(
                            "Click 'Calculate' to generate the Q-series and display the plot.",
                        );
                        return;
                    }

                    let bars: Vec<Bar> = self
                        .coeffs
                        .iter()
                        .enumerate()
                        .map(|(n, &coeff)| Bar::new(n as f64, coeff as f64).width(0.8))
                        .collect();

                    let chart = BarChart::new("Coefficients", bars).name("Coefficients");

                    Plot::new("partition_plot")
                        .allow_zoom(true)
                        .allow_drag(true)
                        .show(ui, |plot_ui| {
                            plot_ui.bar_chart(chart);
                        });
                });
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

impl crate::framework::ToolCapabilitiesMut for PartitionsWidget {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for PartitionsWidget {
    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.precision,
            self.selected_function,
            self.f_k_val,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&PartitionsState {
            precision: self.precision,
            selected_function: self.selected_function,
            f_k_val: self.f_k_val,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: PartitionsState =
            serde_json::from_str(state).map_err(|e| format!("Invalid partitions state: {e}"))?;
        if !(1..=200).contains(&parsed.precision) || !(1..=100).contains(&parsed.f_k_val) {
            return Err("Partition precision or f_k_val out of bounds".into());
        }
        self.precision = parsed.precision;
        self.selected_function = parsed.selected_function;
        self.f_k_val = parsed.f_k_val;
        self.calculate();
        Ok(())
    }
}

// [cite:partitions_implementation]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "PartitionsWidget",
        display_name: "Partition Function",
        domain: "number_theory",
        tags: &["partition", "eisenstein", "q-series", "euler", "ramanujan"],
        legacy_aliases: &[],
        module_tokens: &["partitions_implementation"],
        paper_tokens: &["partitions_implementation"],
        default_priority: 1,
        build: || Box::new(PartitionsWidget::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for PartitionsWidget {
    fn theory_description(&self) -> String {
        format!(
            "Number theoretic partition functions, colored partitions, and Eisenstein series q-series expansions calculated to precision order $O(q^{{{}}})$: Euler generating function $P(q) = \\prod_{{n=1}}^\\infty \\frac{{1}}{{1 - q^n}}$.",
            self.precision
        )
    }
    fn phonetic_description(&self) -> String {
        "Integer partition functions and Eisenstein series theory".into()
    }
    fn theory_citation(&self) -> String {
        "On Eisenstein series, color partition and divisor function (Pushpa & Vasuki, 2022); The Theory of Partitions (Andrews, 1976)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "PStar".into(),
            "Unrestricted partition counting function generating series".into(),
        );
        map.insert(
            "Eisenstein".into(),
            "Modular forms and divisor sum Eisenstein series components".into(),
        );
        map
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Partition Functions & Q-Series",
    "domain": "number_theory",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "precision": 25,
    "selected_function": "PStar",
    "f_k_val": 1
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "partitions_starter",
        title: "Partition Functions & Q-Series",
        description: "Euler and colored partition generating function q-series coefficient expansions.",
        category: "Combinatorics",
        icon: "🧱",
        domain: "number_theory",
        tool_name: Some("PartitionsWidget"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}
