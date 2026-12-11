use super::*;
use crate::framework::{ExportCell, ExportTable};
use egui_plot::{ExportPrimitive, SharedPoints};

impl InteractiveTool for FormalVerificationTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Formal Verification"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        self.scratch.reset();
        let outcome = match self.mode {
            VerificationMode::CdclSat => {
                eval_sat_with(&self.cnf_text, self.max_conflicts, &mut self.scratch)
            }
            VerificationMode::DiffLogicSmt => eval_smt_with(self.smt_bound, &mut self.scratch),
            VerificationMode::DfaAutomata => self.evaluate_readonly(),
            VerificationMode::CtlLtlModelCheck => eval_temporal_with(
                self.ctl_formula_idx,
                self.ltl_property_idx,
                &mut self.scratch,
            ),
        };
        egui::TopBottomPanel::top("cs_fv_controls").show_inside(parent_ui, |ui| {
            self.draw_top_strip(ui, &outcome.meta_badge);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.columns(2, |cols| {
                canvas::render_implication_graph(&mut cols[0], &palette, &outcome);
                canvas::render_assignment_panel(&mut cols[1], &palette, &outcome);
            });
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

impl crate::framework::ToolCapabilitiesMut for FormalVerificationTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolExporter for FormalVerificationTool {
    fn export_plot_primitives(&self) -> Vec<ExportPrimitive> {
        let outcome = self.evaluate_readonly();
        let palette = SemanticPalette::for_theme(ThemeMode::Dark);
        let count = outcome.assignments.len().clamp(1, 6);
        let points: Vec<[f64; 2]> = (0..count)
            .map(|i| [f64::from(i as u32), if i % 2 == 0 { 1.0 } else { -1.0 }])
            .collect();
        let mut primitives = Vec::with_capacity(3);
        if points.len() >= 2 {
            primitives.push(ExportPrimitive::Polyline {
                name: "Implication Edges".to_string(),
                points: SharedPoints::from(points.clone()),
                color: palette.info,
                stroke_width: 2.0,
                closed: false,
                fill: None,
            });
        }
        primitives.push(ExportPrimitive::Points {
            name: "Decision Node".to_string(),
            points: SharedPoints::from(vec![points[0]]),
            color: palette.info,
            radius: 6.0,
        });
        if points.len() > 1 {
            primitives.push(ExportPrimitive::Points {
                name: "Implied Nodes".to_string(),
                points: SharedPoints::from(points[1..].to_vec()),
                color: palette.success,
                radius: 5.5,
            });
        }
        primitives
    }

    fn export_tables(&self) -> Vec<ExportTable> {
        let outcome = self.evaluate_readonly();
        let status = if outcome.sat_ok { "SAT" } else { "UNSAT" };
        let mut rows: Vec<Vec<ExportCell>> = outcome
            .assignments
            .iter()
            .map(|(var, val, lvl)| {
                vec![
                    ExportCell::text(var),
                    ExportCell::text(val),
                    ExportCell::text(lvl),
                    ExportCell::text(status),
                    ExportCell::text(&outcome.meta_badge),
                ]
            })
            .collect();
        if rows.is_empty() {
            rows.push(vec![
                ExportCell::text("x1"),
                ExportCell::text("x1 = Unassigned"),
                ExportCell::text("@1"),
                ExportCell::text(status),
                ExportCell::text(&outcome.meta_badge),
            ]);
        }
        vec![ExportTable::new(
            "Formal Verification Assignments",
            vec![
                "variable".into(),
                "assignment".into(),
                "level".into(),
                "status".into(),
                "summary".into(),
            ],
            rows,
        )]
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let outcome = self.evaluate_readonly();
        let count = outcome.assignments.len().clamp(1, 6);
        let pts = (0..count)
            .map(|i| [f64::from(i as u32), if i % 2 == 0 { 1.0 } else { -1.0 }])
            .collect();
        vec![("Implication Graph Nodes".to_string(), pts)]
    }
}

impl crate::framework::ToolPersistence for FormalVerificationTool {
    fn has_finite_parameters(&self) -> bool {
        (16..=4096).contains(&self.max_conflicts) && (-100..=100).contains(&self.smt_bound)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            &self.cnf_text,
            self.smt_bound,
            &self.dfa_word,
            self.ctl_formula_idx,
            self.ltl_property_idx,
            self.max_conflicts,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&FormalVerificationState {
            mode: self.mode,
            cnf_text: self.cnf_text.clone(),
            smt_bound: self.smt_bound,
            dfa_word: self.dfa_word.clone(),
            ctl_formula_idx: self.ctl_formula_idx,
            ltl_property_idx: self.ltl_property_idx,
            max_conflicts: self.max_conflicts,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: FormalVerificationState =
            serde_json::from_str(state).map_err(|e| format!("Invalid FV state: {e}"))?;
        if !(16..=4096).contains(&parsed.max_conflicts) || !(-100..=100).contains(&parsed.smt_bound)
        {
            return Err("Formal verification bounds out of range".into());
        }
        self.mode = parsed.mode;
        self.cnf_text = parsed.cnf_text;
        self.smt_bound = parsed.smt_bound;
        self.dfa_word = parsed.dfa_word;
        self.ctl_formula_idx = parsed.ctl_formula_idx;
        self.ltl_property_idx = parsed.ltl_property_idx;
        self.max_conflicts = parsed.max_conflicts;
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for FormalVerificationTool {
    fn theory_description(&self) -> String {
        "Watched-literal CDCL SAT solving, QF_IDL difference-logic SMT, finite automata acceptance, and CTL/LTL Kripke model checking.".into()
    }

    fn phonetic_description(&self) -> String {
        "Formal verification SAT, SMT, automata, and temporal logic model checking".into()
    }

    fn theory_citation(&self) -> String {
        "Biere et al. Handbook of Satisfiability; Baier & Katoen (2008)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}
