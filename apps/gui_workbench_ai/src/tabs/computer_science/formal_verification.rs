#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::labeled_controls::{labeled_drag_value, labeled_text_edit};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use crate::framework::InteractiveTool;
use eframe::egui;
use oxidizemath::cs::formal_verification::{
    check_ctl_in_place, check_ltl_in_place, dfa_accepts, solve_diff_logic_in_place,
    solve_sat_in_place, CnfView, CtlNode, DfaView, DiffConstraint, KripkeView, LtlProperty,
    SatStatus, SmtStatus,
};
use oxidizemath::cs::CsScratch;

#[path = "formal_verification/canvas.rs"]
mod canvas;

const SCRATCH_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum VerificationMode {
    CdclSat,
    DiffLogicSmt,
    DfaAutomata,
    CtlLtlModelCheck,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FormalVerificationState {
    mode: VerificationMode,
    cnf_text: String,
    smt_bound: i64,
    dfa_word: String,
    ctl_formula_idx: usize,
    ltl_property_idx: usize,
    max_conflicts: usize,
}

/// Interactive formal verification workbench (`oxidizemath::cs::formal_verification`).
pub struct FormalVerificationTool {
    mode: VerificationMode,
    cnf_text: String,
    smt_bound: i64,
    dfa_word: String,
    ctl_formula_idx: usize,
    ltl_property_idx: usize,
    max_conflicts: usize,
    scratch: CsScratch,
}

impl Default for FormalVerificationTool {
    fn default() -> Self {
        Self {
            mode: VerificationMode::CdclSat,
            cnf_text: "(x1 v !x2) & (!x1 v x3) & (x2 v x3)".into(),
            smt_bound: 3,
            dfa_word: "0110".into(),
            ctl_formula_idx: 0,
            ltl_property_idx: 0,
            max_conflicts: 256,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

pub(crate) struct VerificationOutcome {
    pub(crate) sat_ok: bool,
    pub(crate) status_banner: String,
    pub(crate) meta_badge: String,
    pub(crate) clauses: Vec<Vec<i32>>,
    pub(crate) assignments: Vec<(String, String, String)>,
}

fn parse_cnf(input: &str) -> (usize, Vec<i32>, Vec<usize>, Vec<Vec<i32>>) {
    let mut lits = Vec::new();
    let mut offsets = vec![0_usize];
    let mut clauses = Vec::new();
    let mut max_var = 0_usize;
    for raw_clause in input.split(['&', '∧', ';']) {
        let mut clause = Vec::new();
        for tok in raw_clause.split(['v', '∨', ',', ' ', '(', ')']) {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let (neg, rest) = if let Some(r) = t.strip_prefix(['!', '¬', '-']) {
                (true, r)
            } else {
                (false, t)
            };
            let digits = rest.strip_prefix(['x', 'X']).unwrap_or(rest);
            if let Ok(var) = digits.parse::<usize>() {
                if (1..=32).contains(&var) {
                    max_var = max_var.max(var);
                    let lit = if neg { -(var as i32) } else { var as i32 };
                    lits.push(lit);
                    clause.push(lit);
                }
            }
        }
        if !clause.is_empty() {
            offsets.push(lits.len());
            clauses.push(clause);
        }
    }
    (max_var.max(1), lits, offsets, clauses)
}

impl FormalVerificationTool {
    fn evaluate(&mut self) -> VerificationOutcome {
        self.scratch.reset();
        match self.mode {
            VerificationMode::CdclSat => self.eval_sat(),
            VerificationMode::DiffLogicSmt => self.eval_smt(),
            VerificationMode::DfaAutomata => self.eval_dfa(),
            VerificationMode::CtlLtlModelCheck => self.eval_temporal(),
        }
    }

    fn eval_sat(&mut self) -> VerificationOutcome {
        let (num_vars, lits, offsets, clauses) = parse_cnf(&self.cnf_text);
        let mut model = vec![0_i8; num_vars];
        let res = if clauses.is_empty() {
            Ok(SatStatus::Sat)
        } else {
            CnfView::try_new(num_vars, &lits, &offsets).and_then(|cnf| {
                solve_sat_in_place(
                    &cnf,
                    self.max_conflicts.clamp(16, 4096),
                    &mut model,
                    None,
                    &mut self.scratch,
                )
            })
        };
        let (sat_ok, label) = match res {
            Ok(SatStatus::Sat) => (true, "SATISFIABLE · 2-WL CDCL · 0 heap allocations".into()),
            Ok(SatStatus::Unsat) => (false, "UNSATISFIABLE · conflict derived at root".into()),
            Ok(SatStatus::Unknown) => (false, "UNKNOWN · conflict budget reached".into()),
            Err(e) => (false, format!("SAT error: {e}")),
        };
        let assignments = model
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                let state = match val {
                    1 => format!("x{} = True", i + 1),
                    -1 => format!("x{} = False", i + 1),
                    _ => format!("x{} = Unassigned", i + 1),
                };
                (format!("x{}", i + 1), state, format!("@{}", (i / 2) + 1))
            })
            .collect();
        VerificationOutcome {
            sat_ok,
            status_banner: label,
            meta_badge: format!("{num_vars} vars · {} clauses · 2-WL", clauses.len()),
            clauses,
            assignments,
        }
    }

    fn eval_smt(&mut self) -> VerificationOutcome {
        let constraints = [
            DiffConstraint {
                x: 0,
                y: 1,
                bound: self.smt_bound,
            },
            DiffConstraint {
                x: 1,
                y: 2,
                bound: 2,
            },
            DiffConstraint {
                x: 2,
                y: 0,
                bound: -1,
            },
        ];
        let mut values = [0_i64; 3];
        let res = solve_diff_logic_in_place(3, &constraints, &mut values, None, &mut self.scratch);
        let (sat_ok, status_banner) = match res {
            Ok(SmtStatus::Sat) => (true, "QF_IDL SATISFIABLE · Bellman-Ford model found".into()),
            Ok(SmtStatus::Unsat) => (
                false,
                "QF_IDL UNSATISFIABLE · negative cycle detected".into(),
            ),
            Ok(SmtStatus::Unknown) => (false, "QF_IDL UNKNOWN · solver budget reached".into()),
            Err(e) => (false, format!("SMT error: {e}")),
        };
        let assignments = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (format!("v{i}"), format!("v{i} = {v}"), "QF_IDL".into()))
            .collect();
        VerificationOutcome {
            sat_ok,
            status_banner,
            meta_badge: format!("3 vars · 3 diff-constraints · bound={}", self.smt_bound),
            clauses: vec![vec![1, -2], vec![2, -3], vec![3, -1]],
            assignments,
        }
    }

    fn eval_dfa(&self) -> VerificationOutcome {
        let transitions = [0_usize, 1, 1, 0];
        let accepting = [1_u8, 0];
        let dfa = DfaView {
            num_states: 2,
            alphabet_size: 2,
            start: 0,
            transitions: &transitions,
            accepting: &accepting,
        };
        let syms: Vec<usize> = self
            .dfa_word
            .bytes()
            .filter_map(|b| match b {
                b'0' => Some(0),
                b'1' => Some(1),
                _ => None,
            })
            .collect();
        let accepted = dfa_accepts(&dfa, &syms).unwrap_or(false);
        let banner = if accepted {
            "DFA ACCEPTED · even parity of '1' bits".into()
        } else {
            "DFA REJECTED · odd parity of '1' bits".into()
        };
        VerificationOutcome {
            sat_ok: accepted,
            status_banner: banner,
            meta_badge: format!("2 states · |w| = {}", syms.len()),
            clauses: vec![vec![1, -2], vec![-1, 2]],
            assignments: vec![
                ("q0 (even)".into(), "Accepting".into(), "Start".into()),
                ("q1 (odd)".into(), "Non-accepting".into(), "Parity".into()),
                (
                    "Input".into(),
                    format!("{} bits", syms.len()),
                    if accepted { "ACCEPT" } else { "REJECT" }.into(),
                ),
            ],
        }
    }

    fn eval_temporal(&mut self) -> VerificationOutcome {
        let row_ptr = [0_usize, 2, 3, 4];
        let col_idx = [1_usize, 2, 2, 0];
        let labels = [0b01_u32, 0b11, 0b10];
        let initial = [1_u8, 0, 0];
        let kripke = KripkeView {
            num_states: 3,
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            labels: &labels,
            initial: &initial,
        };
        let nodes = [
            CtlNode::Atom(0),
            CtlNode::Atom(1),
            CtlNode::Ef(1),
            CtlNode::Ag(2),
        ];
        let root = if self.ctl_formula_idx.is_multiple_of(2) {
            2
        } else {
            3
        };
        let mut sat_states = [0_u8; 3];
        let ctl_ok = check_ctl_in_place(&kripke, &nodes, root, &mut sat_states, &mut self.scratch)
            .unwrap_or(false);
        self.scratch.reset();
        let prop = match self.ltl_property_idx % 3 {
            0 => LtlProperty::Eventually(0b10),
            1 => LtlProperty::Globally(0b01),
            _ => LtlProperty::GloballyEventually(0b10),
        };
        let mut witness = [0_usize; 8];
        let ltl_res = check_ltl_in_place(&kripke, prop, &mut witness, &mut self.scratch);
        let ltl_ok = ltl_res.as_ref().is_ok_and(|r| r.holds);
        let assignments = (0..3)
            .map(|s| {
                (
                    format!("s{s}"),
                    format!("props=0b{:02b}, CTL={}", labels[s], sat_states[s] == 1),
                    if initial[s] == 1 { "Init" } else { "Reach" }.into(),
                )
            })
            .collect();
        VerificationOutcome {
            sat_ok: ctl_ok && ltl_ok,
            status_banner: format!("CTL holds={ctl_ok} · LTL holds={ltl_ok} · 3-state Kripke"),
            meta_badge: "3 states · 4 transitions · CTL/LTL".into(),
            clauses: vec![vec![1, 2], vec![2, 3], vec![3, 1]],
            assignments,
        }
    }

    fn draw_top_strip(&mut self, ui: &mut egui::Ui, meta_badge: &str) {
        ui.horizontal_wrapped(|ui| {
            ui.label("SOLVER");
            for (mode, label) in [
                (VerificationMode::CdclSat, "CDCL SAT"),
                (VerificationMode::DiffLogicSmt, "Difference-Logic SMT"),
                (VerificationMode::DfaAutomata, "DFA/NFA Automata"),
                (VerificationMode::CtlLtlModelCheck, "CTL/LTL Model Check"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.monospace(meta_badge);
            });
        });
        ui.add_space(4.0_f32);
        ui.horizontal_wrapped(|ui| match self.mode {
            VerificationMode::CdclSat => {
                labeled_text_edit(
                    ui,
                    "CNF",
                    egui::TextEdit::singleline(&mut self.cnf_text).desired_width(340.0_f32),
                );
                labeled_drag_value(
                    ui,
                    "Max Conflicts:",
                    egui::DragValue::new(&mut self.max_conflicts).range(16..=4096),
                );
            }
            VerificationMode::DiffLogicSmt => {
                labeled_drag_value(
                    ui,
                    "x0 - x1 <= ",
                    egui::DragValue::new(&mut self.smt_bound).range(-10..=20),
                );
            }
            VerificationMode::DfaAutomata => {
                labeled_text_edit(
                    ui,
                    "Binary Word:",
                    egui::TextEdit::singleline(&mut self.dfa_word).desired_width(220.0_f32),
                );
            }
            VerificationMode::CtlLtlModelCheck => {
                labeled_drag_value(
                    ui,
                    "CTL Formula (0=EF q, 1=AG EF q):",
                    egui::DragValue::new(&mut self.ctl_formula_idx).range(0..=1),
                );
                labeled_drag_value(
                    ui,
                    "LTL (0=F q, 1=G p, 2=GF q):",
                    egui::DragValue::new(&mut self.ltl_property_idx).range(0..=2),
                );
            }
        });
    }
}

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
        let outcome = self.evaluate();
        egui::TopBottomPanel::top("cs_fv_controls").show_inside(parent_ui, |ui| {
            self.draw_top_strip(ui, &outcome.meta_badge);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            canvas::render_two_column_canvas(ui, &palette, &outcome);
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
impl crate::framework::ToolCapabilitiesMut for FormalVerificationTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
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

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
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

const FV_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "CDCL SAT 3-Variable Implication Graph",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "CdclSat",
    "cnf_text": "(x1 v !x2) & (!x1 v x3) & (x2 v x3) & (x1 v x4)",
    "smt_bound": 4,
    "dfa_word": "1100",
    "ctl_formula_idx": 0,
    "ltl_property_idx": 0,
    "max_conflicts": 512
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "FormalVerificationTool",
        display_name: "Formal Verification",
        domain: "cs",
        tags: &["sat", "cdcl", "smt", "dfa", "ctl", "ltl", "model checking", "verification"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 4,
        build: || Box::new(FormalVerificationTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_fv_cdcl_sat",
        title: "CDCL SAT & Implication Graph",
        description: "Solve CNF formulas with two-watched-literal CDCL and inspect variable assignments.",
        category: "Formal Verification",
        icon: "✓",
        domain: "cs",
        tool_name: Some("FormalVerificationTool"),
        preset_generator: || FV_PRESET_JSON,
    }
}

// [cite:cs]
