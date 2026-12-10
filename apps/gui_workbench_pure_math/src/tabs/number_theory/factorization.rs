#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

#[path = "factorization_diagram.rs"]
mod diagram;
use crate::accessibility::AccessibleHoverText;
use crate::framework::{ExportCapabilities, ExportCell, ExportTable, InteractiveTool};
use eframe::egui;
use oxidizemath::pure_math::number_theory::ambs::prime_factors;
use oxidizemath::pure_math::number_theory::primes::is_prime;

/// Maximum 64-bit integer accepted for synchronous deterministic Miller-Rabin primality
/// and Brent-Pollard rho factorization.
pub const MAX_SYNC_FACTORIZATION_INPUT: u64 = u64::MAX;

type FactorizationResult = Result<(u64, bool, Vec<(u64, u32)>), String>;

fn factorize_bounded(num: u64) -> FactorizationResult {
    if num < 2 {
        return Err("Number must be at least 2.".to_string());
    }
    Ok((num, is_prime(num), prime_factors(num)))
}

#[derive(Default)]
/// `FactorizationTool` (a struct).
pub struct FactorizationTool {
    input_text: String,
    results: Option<FactorizationResult>,
    selected_factor_idx: usize,
}

impl FactorizationTool {
    #[doc(hidden)]
    pub fn set_test_input(&mut self, input: &str) {
        self.input_text = input.to_string();
        self.results = None;
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorizationState {
    input_text: String,
}

impl InteractiveTool for FactorizationTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Factorization Tool"
    }
    fn domain(&self) -> &'static str {
        "number_theory"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Large Number Factorization and Primality Testing");
            ui.label("Enter an integer to test for primality and find its prime factors.");
            ui.add_space(10.0);

            self.render_input_row(ui);
            self.render_chord_presets_row(ui);
            ui.add_space(12.0);
            self.render_results_and_sonification(ui);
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

impl crate::framework::ToolCapabilitiesMut for FactorizationTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for FactorizationTool {
    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&self.input_text)
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&FactorizationState {
            input_text: self.input_text.clone(),
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        self.state_bounds().validate_json(state)?;
        let parsed: FactorizationState =
            serde_json::from_str(state).map_err(|e| format!("Invalid factorization state: {e}"))?;
        let trimmed = parsed.input_text.trim();
        if trimmed.is_empty() {
            self.input_text = parsed.input_text;
            self.results = None;
            return Ok(());
        }
        let num = trimmed
            .parse::<u64>()
            .map_err(|_| "input_text must be an integer >= 2 or empty".to_string())?;
        let computed = factorize_bounded(num)?;
        self.input_text = parsed.input_text;
        self.results = Some(Ok(computed));
        Ok(())
    }
}

impl crate::framework::ToolExporter for FactorizationTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::dataset_only()
    }
    fn export_tables(&self) -> Vec<ExportTable> {
        self.build_factorization_tables()
    }
}

impl FactorizationTool {
    fn build_factorization_tables(&self) -> Vec<ExportTable> {
        let resolved = match &self.results {
            Some(Ok((num, prime_check, factors))) => {
                Some((*num, *prime_check, factors.clone(), "analyzed"))
            }
            Some(Err(_)) => None,
            None => {
                let trimmed = self.input_text.trim();
                if trimmed.is_empty() {
                    factorize_bounded(42)
                        .ok()
                        .map(|(n, p, f)| (n, p, f, "starter_preview"))
                } else {
                    trimmed
                        .parse::<u64>()
                        .ok()
                        .and_then(|n| factorize_bounded(n).ok())
                        .map(|(n, p, f)| (n, p, f, "evaluated_input"))
                }
            }
        };
        let Some((num, prime_check, factors, status)) = resolved else {
            return Vec::new();
        };
        let mut rows = Vec::with_capacity(factors.len().max(1));
        for &(p, exp) in &factors {
            let ratio = crate::audio::mappings::just_intonation_ratio(p);
            let power = p.saturating_pow(exp);
            rows.push(vec![
                u64_export_cell(num),
                ExportCell::text(status),
                ExportCell::Bool(prime_check),
                u64_export_cell(p),
                ExportCell::Int(i64::from(exp)),
                u64_export_cell(power),
                ExportCell::Float(f64::from(ratio)),
            ]);
        }
        vec![ExportTable::new(
            "Prime Factorization",
            vec![
                "input".into(),
                "status".into(),
                "is_prime".into(),
                "prime_factor".into(),
                "exponent".into(),
                "prime_power".into(),
                "just_intonation_ratio".into(),
            ],
            rows,
        )]
    }

    fn analyze_current_input(&mut self) {
        self.results = Some(match self.input_text.trim().parse::<u64>() {
            Ok(num) => factorize_bounded(num),
            Err(_) => Err(format!(
                "Please enter a valid integer in 2..={MAX_SYNC_FACTORIZATION_INPUT}."
            )),
        });
    }

    fn render_input_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let response = crate::accessibility::labeled_controls::labeled_text_edit(
                ui,
                "Number:",
                egui::TextEdit::singleline(&mut self.input_text).hint_text("e.g. 42"),
            );
            egui_plot::commands::CommandRegistryData::register(
                ui.ctx(),
                "Analyze Factorization",
                "Analyze the number for primality and calculate its prime factors",
                egui_plot::commands::CommandTrigger::Key(egui::Key::Enter),
                false,
                "Factorization Tool",
            );
            let dispatched = egui_plot::commands::CommandRegistryData::take_dispatched(
                ui.ctx(),
                "Analyze Factorization",
                "Factorization Tool",
            );
            let enter_pressed =
                response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if enter_pressed {
                egui_plot::emit_plot_live_message(
                    ui.ctx(),
                    "Action executed: Analyze Factorization".to_string(),
                    false,
                );
            }
            if ui
                .button("▶ Analyze")
                .accessible_hover_text(
                    "Analyze the number for primality and calculate its prime factors",
                )
                .clicked()
                || enter_pressed
                || dispatched
            {
                self.analyze_current_input();
            }
        });
    }

    fn render_chord_presets_row(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Just-Intonation Chords:");
            for (label, n_str) in [
                ("12 (2²×3)", "12"),
                ("60 (2²×3×5)", "60"),
                ("180 (2²×3²×5)", "180"),
                ("210 (2×3×5×7)", "210"),
            ] {
                if ui
                    .add(egui::Button::new(label).min_size(egui::vec2(24.0, 24.0)))
                    .accessible_hover_text(format!("Factorize {n_str} into a prime harmonic chord"))
                    .clicked()
                {
                    self.input_text = n_str.to_string();
                    self.analyze_current_input();
                }
            }
        });
    }

    fn render_results_and_sonification(&mut self, ui: &mut egui::Ui) {
        let mut chord_frame = crate::audio::SonificationFrame::silent();
        let mut diagram_data: Option<diagram::PrimeDiagramData> = None;
        if let Some(ref res) = self.results {
            match res {
                Ok((num, prime_check, factors)) => {
                    chord_frame = crate::audio::mappings::prime_chord_frame(
                        factors,
                        crate::audio::WaveformPreset::JustHarmonic,
                    );
                    render_factorization_summary(ui, *num, *prime_check, factors);
                    diagram_data = Some(diagram::PrimeDiagramData {
                        num: *num,
                        is_prime: *prime_check,
                        factors: factors.clone(),
                        seeded_preview: false,
                    });
                }
                Err(err_msg) => {
                    let err_color = crate::app::SemanticPalette::from_visuals(ui.visuals()).error;
                    ui.label(egui::RichText::new(err_msg).color(err_color));
                }
            }
            ui.add_space(8.0);
        } else if let Ok((num, prime_check, factors)) = factorize_bounded(42) {
            diagram_data = Some(diagram::PrimeDiagramData {
                num,
                is_prime: prime_check,
                factors,
                seeded_preview: true,
            });
        }

        let data = diagram_data.unwrap_or(diagram::PrimeDiagramData {
            num: 0,
            is_prime: false,
            factors: Vec::new(),
            seeded_preview: false,
        });
        diagram::render_prime_power_diagram(ui, &data, &mut self.selected_factor_idx);
        ui.add_space(8.0);
        crate::audio::render_sonification_panel(ui, "factorization", &chord_frame, false);
    }
}

fn u64_export_cell(value: u64) -> ExportCell {
    i64::try_from(value).map_or_else(|_| ExportCell::text(value.to_string()), ExportCell::Int)
}

fn render_factorization_summary(
    ui: &mut egui::Ui,
    num: u64,
    prime_check: bool,
    factors: &[(u64, u32)],
) {
    ui.group(|ui| {
        ui.label(egui::RichText::new(format!("Analysis for {num}")).strong());
        ui.add_space(5.0);

        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.horizontal(|ui| {
            ui.label("Is Prime:");
            if prime_check {
                ui.label(egui::RichText::new("Yes").color(palette.success));
            } else {
                ui.label(egui::RichText::new("No").color(palette.error));
            }
        });

        ui.add_space(5.0);
        ui.label("Prime Factors & Just-Intonation Ratios:");
        if factors.is_empty() {
            ui.label("None (less than 2)");
        } else {
            let parts: Vec<String> = factors
                .iter()
                .map(|&(p, e)| {
                    let ratio = crate::audio::mappings::just_intonation_ratio(p);
                    if e == 1 {
                        format!("{p} ({ratio:.3}×)")
                    } else {
                        format!("{p}^{e} ({ratio:.3}×)")
                    }
                })
                .collect();
            ui.label(parts.join(" × "));
        }
    });
}

// [cite:algorithmic_information_rust]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "FactorizationTool",
        display_name: "Factorization Tool",
        domain: "number_theory",
        tags: &["prime", "miller-rabin", "trial division", "primality", "arithmetic"],
        legacy_aliases: &[],
        module_tokens: &[],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(FactorizationTool::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for FactorizationTool {
    fn theory_description(&self) -> String {
        "Integer factorization into unique prime powers by the Fundamental Theorem of Arithmetic: $n = \\prod_{i=1}^k p_i^{a_i}$, with deterministic 64-bit Miller-Rabin primality certification and Brent-Pollard rho factorization.".into()
    }
    fn phonetic_description(&self) -> String {
        "Fundamental Theorem of Arithmetic prime factorization theory".into()
    }
    fn theory_citation(&self) -> String {
        "An Introduction to the Theory of Numbers (Hardy & Wright, 2008)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Prime Factorization",
    "domain": "number_theory",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "input_text": "104729"
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "factorization_starter",
        title: "Prime Factorization",
        description: "Fundamental theorem of arithmetic prime power decomposition and deterministic primality testing.",
        category: "Arithmetic",
        icon: "🔢",
        domain: "number_theory",
        tool_name: Some("FactorizationTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}

#[cfg(test)]
#[path = "factorization_tests.rs"]
mod tests;
