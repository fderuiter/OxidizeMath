//! Declarative Guided Story HUD, `math_commons::ast` predicate engine, and playable AST goal
//! challenges for [`super::SimulationFramework`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{CalloutSpec, SimulationFramework};
use crate::starter_gallery::{GoalChallengeMetadata, PresetStoryMetadata};
use eframe::egui;
use math_commons::ast::{parse as parse_ast, CompiledExpr, MAX_EVAL_DEPTH};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[path = "story_hud/banner.rs"]
pub(super) mod banner;

/// Returns `true` when the enclosing [`SimulationFramework`] currently has an active inverse or AST goal challenge.
#[must_use]
pub fn is_challenge_mode_active(ui: &egui::Ui) -> bool {
    ui.ctx()
        .data(|d| d.get_temp::<bool>(egui::Id::new("FRAMEWORK_CHALLENGE_ACTIVE")))
        .unwrap_or(false)
}

/// Maximum relational clauses permitted in a single compiled goal predicate.
pub const MAX_GOAL_CLAUSES: usize = 16;

/// Relational comparison operator evaluated between two `math_commons::ast::CompiledExpr` programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonOp {
    /// Strict greater-than (`>`).
    Gt,
    /// Greater-than or equal (`>=`).
    Ge,
    /// Strict less-than (`<`).
    Lt,
    /// Less-than or equal (`<=`).
    Le,
    /// Approximate equality (`==` / `=`).
    ApproxEq,
}

impl ComparisonOp {
    fn evaluate(self, lhs: f64, rhs: f64) -> bool {
        lhs.is_finite()
            && rhs.is_finite()
            && match self {
                Self::Gt => lhs > rhs,
                Self::Ge => lhs >= rhs - 1e-9,
                Self::Lt => lhs < rhs,
                Self::Le => lhs <= rhs + 1e-9,
                Self::ApproxEq => (lhs - rhs).abs() <= 1e-3,
            }
    }
}
#[derive(Clone, Debug)]
struct CompiledGoalClause {
    lhs: CompiledExpr,
    op: ComparisonOp,
    rhs: CompiledExpr,
}

fn eval_compiled_side(
    compiled: &CompiledExpr,
    observables: &[(&'static str, f64)],
) -> Result<f64, String> {
    let vars = compiled.var_names();
    let mut vals = [0.0_f64; MAX_EVAL_DEPTH];
    if vars.len() > vals.len() {
        return Err("Predicate exceeds maximum variable slots".to_string());
    }
    for (idx, var_name) in vars.iter().enumerate() {
        let found = observables
            .iter()
            .find(|&&(obs, _)| obs == var_name)
            .or_else(|| {
                observables
                    .iter()
                    .find(|&&(obs, _)| obs.eq_ignore_ascii_case(var_name))
            });
        let Some(&(_, val)) = found else {
            return Err(format!("Unknown variable '{var_name}'"));
        };
        vals[idx] = val;
    }
    Ok(compiled.eval_slice(&vals[..vars.len()]))
}

/// Conjunction of compiled AST comparison clauses evaluated against finite tool observables.
#[derive(Clone, Debug)]
pub struct CompiledGoalPredicate {
    raw: String,
    clauses: Vec<CompiledGoalClause>,
}

fn split_comparison_operator(clause: &str) -> (ComparisonOp, &str, &str) {
    for (token, op) in [
        (">=", ComparisonOp::Ge),
        ("<=", ComparisonOp::Le),
        ("==", ComparisonOp::ApproxEq),
        (">", ComparisonOp::Gt),
        ("<", ComparisonOp::Lt),
        ("=", ComparisonOp::ApproxEq),
    ] {
        if let Some((lhs, rhs)) = clause.split_once(token) {
            return (op, lhs.trim(), rhs.trim());
        }
    }
    (ComparisonOp::Gt, clause.trim(), "0.0")
}

impl CompiledGoalPredicate {
    /// Compiles a conjunction (`&&` or `;`) of relational AST formulas via `math_commons::ast::CompiledExpr`.
    pub fn compile(formula: &str) -> Result<Self, String> {
        let trimmed = formula.trim();
        let parts: Vec<&str> = trimmed
            .split("&&")
            .flat_map(|chunk| chunk.split(';'))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("Predicate formula cannot be empty".to_string());
        }
        if parts.len() > MAX_GOAL_CLAUSES {
            return Err(format!(
                "Predicate exceeds max clauses ({MAX_GOAL_CLAUSES})"
            ));
        }
        let mut clauses = Vec::with_capacity(parts.len());
        for part in parts {
            let (op, lhs_str, rhs_str) = split_comparison_operator(part);
            if lhs_str.is_empty() || rhs_str.is_empty() {
                return Err(format!("Incomplete comparison in '{part}'"));
            }
            let lhs_ast = parse_ast(lhs_str).map_err(|e| e.user_message_for_input(lhs_str))?;
            let rhs_ast = parse_ast(rhs_str).map_err(|e| e.user_message_for_input(rhs_str))?;
            let lhs = CompiledExpr::compile(&lhs_ast).map_err(|e| e.to_string())?;
            let rhs = CompiledExpr::compile(&rhs_ast).map_err(|e| e.to_string())?;
            clauses.push(CompiledGoalClause { lhs, op, rhs });
        }
        Ok(Self {
            raw: trimmed.to_string(),
            clauses,
        })
    }

    /// Returns the raw predicate string.
    #[must_use]
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Evaluates all clauses via `CompiledExpr::eval_slice` (bounded by `MAX_EVAL_DEPTH = 64`) over finite observables.
    pub fn eval_observables(
        &self,
        observables: &[(&'static str, f64)],
        _scratch: &mut HashMap<String, f64>,
    ) -> Result<bool, String> {
        if observables.is_empty() || observables.iter().any(|(_, v)| !v.is_finite()) {
            return Ok(false);
        }
        for clause in &self.clauses {
            let lhs_val = eval_compiled_side(&clause.lhs, observables)?;
            let rhs_val = eval_compiled_side(&clause.rhs, observables)?;
            if !clause.op.evaluate(lhs_val, rhs_val) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Interactive AST sandbox state allowing custom user predicates over live tool observables.
#[derive(Clone, Debug)]
pub struct AstSandboxState {
    /// Whether the sandbox input row is expanded.
    pub is_open: bool,
    /// User-edited predicate text.
    pub formula: String,
    compiled: Result<CompiledGoalPredicate, String>,
    /// Latest evaluation result (`Ok(true/false)` or `Err(reason)`).
    pub last_eval: Result<bool, String>,
    announced_satisfied: bool,
}

impl Default for AstSandboxState {
    fn default() -> Self {
        Self {
            is_open: false,
            formula: String::new(),
            compiled: Err("Enter a target inequality".to_string()),
            last_eval: Ok(false),
            announced_satisfied: false,
        }
    }
}

impl AstSandboxState {
    /// Updates the custom sandbox formula and recompiles its AST clauses.
    pub fn set_formula(&mut self, formula: &str) {
        self.formula = formula.to_string();
        self.compiled = CompiledGoalPredicate::compile(formula);
        self.last_eval = Ok(false);
        self.announced_satisfied = false;
    }
}

/// Active mode of the `SimulationFramework` Guided Story & AST Challenge HUD.
#[derive(Clone, Debug, Default)]
pub enum ChallengeHudMode {
    /// No active guided story or AST target challenge.
    #[default]
    Inactive,
    /// Multi-step guided story tour.
    Story {
        /// Static metadata for the active story.
        story: &'static PresetStoryMetadata,
        /// Current 0-based step index.
        step_index: usize,
        /// Compact serialized tool state for this step's baseline.
        step_state: Option<String>,
    },
    /// Playable AST target challenge.
    Challenge {
        /// Static metadata for the active AST goal challenge.
        challenge: &'static GoalChallengeMetadata,
        /// Compiled AST goal predicate.
        compiled: Result<CompiledGoalPredicate, String>,
        /// Compact serialized tool state for the initial challenge baseline.
        initial_state: Option<String>,
        /// Whether the predicate currently evaluates to `true`.
        currently_satisfied: bool,
        /// Latched completion status once the target predicate holds.
        solved: bool,
        /// Whether the optional hint callout text is expanded.
        show_hint: bool,
    },
}

/// Runtime state for guided stories, AST target challenges, and live ARIA announcements.
#[derive(Default)]
pub struct ChallengeHudState {
    /// Active story or AST target challenge mode.
    pub mode: ChallengeHudMode,
    /// Interactive AST sandbox state.
    pub sandbox: AstSandboxState,
    vars_scratch: HashMap<String, f64>,
    last_announced_story: Option<(&'static str, usize)>,
    announced_challenge_win: Option<&'static str>,
}

pub(in crate::framework) fn active_goal_challenge_id(
    fw: &SimulationFramework,
) -> Option<&'static str> {
    match fw.challenge.challenge_hud.mode {
        ChallengeHudMode::Challenge { challenge, .. } => Some(challenge.id),
        ChallengeHudMode::Inactive | ChallengeHudMode::Story { .. } => None,
    }
}

pub(in crate::framework) fn hash_hud_for_url(fw: &SimulationFramework, hasher: &mut impl Hasher) {
    match &fw.challenge.challenge_hud.mode {
        ChallengeHudMode::Inactive => 0_u8.hash(hasher),
        ChallengeHudMode::Story {
            story, step_index, ..
        } => {
            (1_u8, story.id, step_index).hash(hasher);
        }
        ChallengeHudMode::Challenge { challenge, .. } => (2_u8, challenge.id).hash(hasher),
    }
}

/// Clears any active guided story or AST target challenge banner and automated plot callouts.
pub(in crate::framework) fn clear_challenge_hud(fw: &mut SimulationFramework) {
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Inactive;
    fw.challenge.challenge_hud.sandbox.is_open = false;
    fw.challenge.challenge_hud.last_announced_story = None;
    fw.challenge.challenge_hud.announced_challenge_win = None;
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(&[]);
    }
}

/// Opens the interactive AST Sandbox banner initialized with `formula`.
pub(in crate::framework) fn open_ast_sandbox(fw: &mut SimulationFramework, formula: &str) {
    fw.challenge.challenge_hud.sandbox.is_open = true;
    fw.challenge.challenge_hud.sandbox.set_formula(formula);
}

/// Resets solved challenge latch and re-applies HUD callout pins after parameter reset.
pub(in crate::framework) fn on_hud_parameters_reset(fw: &mut SimulationFramework) {
    if let ChallengeHudMode::Challenge {
        ref mut solved,
        ref mut currently_satisfied,
        ..
    } = fw.challenge.challenge_hud.mode
    {
        *solved = false;
        *currently_satisfied = false;
    }
    fw.challenge.challenge_hud.announced_challenge_win = None;
    resync_active_hud_callouts(fw);
}

/// Re-applies active story step or challenge callout pins to the active tool.
pub(in crate::framework) fn resync_active_hud_callouts(fw: &mut SimulationFramework) {
    let specs: &[CalloutSpec] = match &fw.challenge.challenge_hud.mode {
        ChallengeHudMode::Story {
            story, step_index, ..
        } => story.steps.get(*step_index).map_or(&[], |s| s.callouts),
        ChallengeHudMode::Challenge { challenge, .. } => challenge.callouts,
        ChallengeHudMode::Inactive => &[],
    };
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(specs);
    }
}

/// Launches a multi-step guided story at `step_index`, syncing tool state, callouts, and baseline.
pub(in crate::framework) fn launch_story(
    fw: &mut SimulationFramework,
    story: &'static PresetStoryMetadata,
    step_index: usize,
) -> Result<(), String> {
    let step = story
        .steps
        .get(step_index)
        .ok_or_else(|| format!("Story '{}' step {step_index} out of bounds", story.id))?;
    crate::framework::state_guard::rollback::apply_starter_card(
        fw,
        story.title,
        Some(story.tool_name),
        Some((step.preset_generator)()),
    )?;
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(step.callouts);
    }
    let step_state = fw.active_tool.as_ref().and_then(|t| t.export_url_state());
    if fw.challenge.challenge_hud.sandbox.formula.is_empty() {
        if let Some((obs, _)) = fw
            .active_tool
            .as_ref()
            .and_then(|t| t.observables().first().copied())
        {
            fw.challenge
                .challenge_hud
                .sandbox
                .set_formula(&format!("{obs} > 0.0"));
        }
    }
    fw.challenge.challenge_hud.announced_challenge_win = None;
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Story {
        story,
        step_index,
        step_state,
    };
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    Ok(())
}

/// Advances or rewinds the active guided story to `step_index`.
pub(in crate::framework) fn step_story(
    fw: &mut SimulationFramework,
    step_index: usize,
) -> Result<(), String> {
    let ChallengeHudMode::Story { story, .. } = fw.challenge.challenge_hud.mode else {
        return Err("No active guided story to step".to_string());
    };
    launch_story(fw, story, step_index)
}

/// Launches a playable AST target challenge, compiling its goal formula and syncing baseline state.
pub(in crate::framework) fn launch_challenge(
    fw: &mut SimulationFramework,
    challenge: &'static GoalChallengeMetadata,
) -> Result<(), String> {
    let compiled = CompiledGoalPredicate::compile(challenge.predicate_expr);
    crate::framework::state_guard::rollback::apply_starter_card(
        fw,
        challenge.title,
        Some(challenge.tool_name),
        Some((challenge.initial_preset_generator)()),
    )?;
    if let Some(tool) = &mut fw.active_tool {
        tool.sync_callouts(challenge.callouts);
    }
    let initial_state = fw.active_tool.as_ref().and_then(|t| t.export_url_state());
    fw.challenge
        .challenge_hud
        .sandbox
        .set_formula(challenge.predicate_expr);
    fw.challenge.challenge_hud.last_announced_story = None;
    fw.challenge.challenge_hud.announced_challenge_win = None;
    fw.challenge.challenge_hud.mode = ChallengeHudMode::Challenge {
        challenge,
        compiled,
        initial_state,
        currently_satisfied: false,
        solved: false,
        show_hint: false,
    };
    crate::framework::state_guard::rollback::sync_active_baseline(fw);
    let _ = evaluate_challenge_predicates(fw, None);
    Ok(())
}

/// Resets the active AST target challenge back to its initial unsolved parameter configuration.
pub(in crate::framework) fn reset_active_challenge(
    fw: &mut SimulationFramework,
) -> Result<(), String> {
    let ChallengeHudMode::Challenge { challenge, .. } = fw.challenge.challenge_hud.mode else {
        return Err("No active challenge to reset".to_string());
    };
    launch_challenge(fw, challenge)
}

/// Evaluates active AST goal challenge and AST sandbox predicates when `!self.is_diverged`.
pub(in crate::framework) fn evaluate_challenge_predicates(
    fw: &mut SimulationFramework,
    ctx: Option<&egui::Context>,
) -> Option<bool> {
    if fw.is_diverged {
        return None;
    }
    let observables = fw
        .active_tool
        .as_ref()
        .map(|t| t.observables())
        .unwrap_or_default();
    if fw.challenge.challenge_hud.sandbox.is_open {
        eval_sandbox_with_observables(fw, &observables, ctx);
    }
    let ChallengeHudMode::Challenge {
        challenge,
        ref compiled,
        ref mut currently_satisfied,
        ref mut solved,
        ..
    } = fw.challenge.challenge_hud.mode
    else {
        return None;
    };
    let satisfied = compiled
        .as_ref()
        .ok()
        .and_then(|p| {
            p.eval_observables(&observables, &mut fw.challenge.challenge_hud.vars_scratch)
                .ok()
        })
        .unwrap_or(false);
    *currently_satisfied = satisfied;
    if satisfied {
        *solved = true;
        if let Some(egui_ctx) = ctx {
            if fw.challenge.challenge_hud.announced_challenge_win != Some(challenge.id) {
                crate::accessibility::announce_live_status(egui_ctx, challenge.win_message);
                fw.challenge.challenge_hud.announced_challenge_win = Some(challenge.id);
            }
        }
    }
    Some(satisfied)
}

pub(in crate::framework) fn eval_sandbox_with_observables(
    fw: &mut SimulationFramework,
    observables: &[(&'static str, f64)],
    ctx: Option<&egui::Context>,
) {
    let eval_res = match &fw.challenge.challenge_hud.sandbox.compiled {
        Ok(pred) => {
            pred.eval_observables(observables, &mut fw.challenge.challenge_hud.vars_scratch)
        }
        Err(err) => Err(err.clone()),
    };
    let now_true = matches!(eval_res, Ok(true));
    if now_true && !fw.challenge.challenge_hud.sandbox.announced_satisfied {
        if let Some(egui_ctx) = ctx {
            let msg = format!(
                "Sandbox AST goal satisfied: {}",
                fw.challenge.challenge_hud.sandbox.formula
            );
            crate::accessibility::announce_live_status(egui_ctx, msg);
            fw.challenge.challenge_hud.sandbox.announced_satisfied = true;
        }
    } else if !now_true {
        fw.challenge.challenge_hud.sandbox.announced_satisfied = false;
    }
    fw.challenge.challenge_hud.sandbox.last_eval = eval_res;
}

/// Dispatches polite ARIA live announcements for newly entered story steps or solved AST challenges.
pub(in crate::framework) fn flush_hud_announcements(
    fw: &mut SimulationFramework,
    ctx: &egui::Context,
) {
    if let ChallengeHudMode::Story {
        story, step_index, ..
    } = fw.challenge.challenge_hud.mode
    {
        if fw.challenge.challenge_hud.last_announced_story != Some((story.id, step_index)) {
            if let Some(step) = story.steps.get(step_index) {
                let msg = format!(
                    "Guided story {}, step {} of {}: {}. {}",
                    story.title,
                    step_index + 1,
                    story.steps.len(),
                    step.title,
                    step.narrative
                );
                crate::accessibility::announce_live_status(ctx, msg);
                fw.challenge.challenge_hud.last_announced_story = Some((story.id, step_index));
            }
        }
    }
    let _ = evaluate_challenge_predicates(fw, Some(ctx));
}
