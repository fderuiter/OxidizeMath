//! Reusable egui mathematical expression input bar with live syntax validation, LaTeX preview,
//! coordinate scope validation, `CompiledExpr` bytecode caching, and `AnimatedSlider` synthesis.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
pub mod coupled;
pub mod params;
mod preview;
mod scope;

#[cfg(test)]
mod limit_tests;
#[cfg(test)]
mod tests;

pub use coupled::{CoupledExpressionBank, MAX_COUPLED_BANK_INSTRUCTIONS};
pub use crate::math_commons::ast::{MAX_AST_NODES, MAX_COMPILED_INSTRUCTIONS, MAX_EXPR_BYTES};
pub use params::{
    ParamSliderSpec, ParameterRangeConfig, ParameterSliderBank, MAX_SYNTHESIZED_PARAMS,
};
use scope::VariableScopePolicy;

use eframe::egui;
use crate::math_commons::ast::{parse_equation, CompiledExpr, Expr, LexError, ParseError};
use preview::{render_presets, render_status_row, update_latex_preview};
use std::collections::{BTreeMap, HashMap};
use std::ops::RangeInclusive;

/// Reusable input bar component for dynamic mathematical equations.
#[derive(Clone, Debug)]
pub struct MathExpressionInputBar {
    /// Raw expression string typed by the user.
    pub raw_text: String,
    /// Default left-hand side equation label (e.g. "y'" or "w").
    pub default_lhs: String,
    /// Extracted LHS name if explicitly typed with '='.
    pub lhs_name: Option<String>,
    /// Compiled AST expression or syntax error.
    pub parsed_expr: Result<Expr, ParseError>,
    /// Last successfully compiled AST expression retained across mid-keystroke syntax errors.
    pub last_valid_expr: Option<Expr>,
    /// Formatted LaTeX string for preview rendering.
    pub latex_cache: String,
    /// Available presets as (Name, Equation String) pairs.
    pub presets: Vec<(&'static str, &'static str)>,
    /// Tracks whether an error was previously present so correction can be announced.
    pub had_error: bool,
    /// Last announced error message to prevent duplicate announcements on static frames.
    pub last_announced_error: Option<String>,
    /// Coordinate axis names bound to leading bytecode slots (e.g. `["x"]` or `["x", "y"]`).
    axes: Vec<String>,
    /// Whether coordinate scope & parameter slider synthesis are enabled.
    scope_enabled: bool,
    /// Whether `i` / `I` compiles as the imaginary unit (`Complex64::i()`).
    complex_mode: bool,
    /// Whether inline `AnimatedSlider` controls should be rendered inside [`Self::ui`].
    render_inline_sliders: bool,
    /// Semantic/arity/parameter-limit error message when syntax parsed but compilation failed.
    validation_error: Option<String>,
    /// Currently valid compiled bytecode (`None` when current text has an error).
    compiled_expr: Option<CompiledExpr>,
    /// Last valid compiled bytecode preserved across transient syntax edits.
    last_valid_compiled: Option<CompiledExpr>,
    /// Auto-synthesized free parameter sliders synchronized with `last_valid_compiled`.
    slider_bank: ParameterSliderBank,
    /// Optional tool-level allowed/disallowed variable validation rules.
    scope_policy: VariableScopePolicy,
    /// Maximum compiled bytecode instructions allowed for this formula.
    max_instructions: usize,
    /// Original UTF-8 byte length when an oversized input was truncated on assignment.
    oversized_byte_len: Option<usize>,
}

impl MathExpressionInputBar {
    /// Creates a new mathematical expression input bar (legacy constructor compatible with ODE tools).
    #[must_use]
    pub fn new(
        default_lhs: &str,
        initial_expr: &str,
        presets: Vec<(&'static str, &'static str)>,
    ) -> Self {
        let mut bar = Self {
            raw_text: initial_expr.to_string(),
            default_lhs: default_lhs.to_string(),
            lhs_name: None,
            parsed_expr: Err(ParseError::EmptyExpression),
            last_valid_expr: None,
            latex_cache: String::new(),
            presets,
            had_error: false,
            last_announced_error: if initial_expr.trim().is_empty() {
                Some(format!(
                    "Syntax Error: {}",
                    ParseError::EmptyExpression.user_message()
                ))
            } else {
                None
            },
            axes: Vec::new(),
            scope_enabled: false,
            complex_mode: false,
            render_inline_sliders: true,
            validation_error: None,
            compiled_expr: None,
            last_valid_compiled: None,
            slider_bank: ParameterSliderBank::new(),
            scope_policy: VariableScopePolicy::default(),
            max_instructions: MAX_COMPILED_INSTRUCTIONS,
            oversized_byte_len: None,
        };
        bar.set_expression(initial_expr);
        bar
    }

    /// Configures coordinate axis slots (e.g., `&["x"]`, `&["x", "y"]`, `&["x", "w", "b"]`) and
    /// activates `CompiledExpr` bytecode compilation + free parameter `AnimatedSlider` discovery.
    #[must_use]
    pub fn with_axes(mut self, axes: &[&str]) -> Self {
        self.axes = axes.iter().map(|&s| s.to_string()).collect();
        self.scope_enabled = true;
        self.reparse();
        self
    }

    /// Configures complex evaluation mode (`i` / `I` treated as imaginary unit rather than parameter).
    #[must_use]
    pub fn with_complex_mode(mut self, complex: bool) -> Self {
        self.complex_mode = complex;
        self.scope_enabled = true;
        self.reparse();
        self
    }

    /// Configures whether discovered free parameter sliders render inline inside [`Self::ui`].
    #[must_use]
    pub fn with_inline_sliders(mut self, inline: bool) -> Self {
        self.render_inline_sliders = inline;
        self
    }

    /// Configures the range and default value for synthesized parameter sliders.
    #[must_use]
    pub fn with_param_range(mut self, range: RangeInclusive<f64>, default_value: f64) -> Self {
        self.slider_bank = self.slider_bank.with_range(range, default_value);
        self
    }

    /// Restricts referenced identifiers to `vars` (plus configured axes and mathematical constants).
    #[must_use]
    pub fn with_allowed_vars(mut self, vars: &[&str]) -> Self {
        self.scope_policy.set_allowed_vars(vars);
        self.reparse();
        self
    }

    /// Rejects specific foreign coordinate identifiers with plain-language guidance.
    #[must_use]
    pub fn with_disallowed_vars(mut self, rules: &[(&str, &str)]) -> Self {
        self.scope_policy.set_disallowed_vars(rules);
        self.reparse();
        self
    }

    /// Registers display label, slider range, and default value for a named parameter.
    #[must_use]
    pub fn with_param_spec(
        mut self,
        name: &str,
        label: &str,
        range: RangeInclusive<f64>,
        default_value: f64,
    ) -> Self {
        self.slider_bank
            .register_param_spec(name, label, range, default_value);
        self.reparse();
        self
    }

    /// Configures a stricter per-expression compiled bytecode instruction ceiling.
    #[must_use]
    pub fn with_max_instructions(mut self, max_instructions: usize) -> Self {
        self.max_instructions = max_instructions.clamp(1, MAX_COMPILED_INSTRUCTIONS);
        self.reparse();
        self
    }

    /// Updates the expression text (bounding retained heap bytes) and reparses/recompiles the AST.
    pub fn set_expression(&mut self, text: &str) {
        if text.len() > MAX_EXPR_BYTES {
            self.oversized_byte_len = Some(text.len());
            let keep = text.floor_char_boundary((MAX_EXPR_BYTES + 4).min(text.len()));
            self.raw_text = text[..keep].to_string();
        } else {
            self.oversized_byte_len = None;
            self.raw_text = text.to_string();
        }
        self.reparse();
    }

    /// Returns the instruction count of the active (or last valid fallback) compiled formula.
    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.active_compiled()
            .map_or(0, CompiledExpr::instruction_count)
    }

    /// Returns a reference to the parsed AST if currently valid.
    #[must_use]
    pub fn expr(&self) -> Option<&Expr> {
        if self.validation_error.is_some() {
            None
        } else {
            self.parsed_expr.as_ref().ok()
        }
    }

    /// Returns the active parsed AST if valid, or falls back to the last valid cached AST
    /// during mid-keystroke syntax or validation errors.
    #[must_use]
    pub fn cached_expr(&self) -> Option<&Expr> {
        self.expr().or(self.last_valid_expr.as_ref())
    }

    /// Returns the currently valid compiled bytecode (`None` if current input has an error).
    #[must_use]
    pub const fn compiled(&self) -> Option<&CompiledExpr> {
        self.compiled_expr.as_ref()
    }

    /// Returns the active compiled bytecode, falling back to the last valid formula during edits.
    #[must_use]
    pub fn active_compiled(&self) -> Option<&CompiledExpr> {
        self.compiled_expr
            .as_ref()
            .or(self.last_valid_compiled.as_ref())
    }

    /// Returns the inline slice of parameter values synchronized with [`Self::active_compiled`].
    #[must_use]
    pub fn param_slice(&self) -> &[f64] {
        self.slider_bank.param_slice()
    }

    /// Returns the ordered list of active free parameter names aligned with [`Self::param_slice`].
    #[must_use]
    pub fn active_param_names(&self) -> &[String] {
        self.slider_bank.active_names()
    }

    /// Looks up the active parameter value assigned to `name`.
    #[must_use]
    pub fn active_param_value(&self, name: &str) -> Option<f64> {
        self.slider_bank.active_value(name)
    }

    /// Updates a single parameter value in the slider bank without clearing other remembered parameters.
    pub fn set_param(&mut self, name: &str, value: f64) {
        self.slider_bank.set_param(name, value);
    }

    /// Clamps active free parameter values to `range`.
    pub fn clamp_active_params(&mut self, range: RangeInclusive<f64>) {
        self.slider_bank.clamp_active_values(range);
    }

    /// Computes a deterministic fingerprint of the active formula and free-parameter sliders.
    #[must_use]
    pub fn state_fingerprint(&self) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.raw_text.hash(&mut h);
        self.complex_mode.hash(&mut h);
        self.validation_error.is_some().hash(&mut h);
        self.parsed_expr.is_ok().hash(&mut h);
        self.slider_bank.state_fingerprint().hash(&mut h);
        h.finish().max(1)
    }

    /// Exports active parameter values for JSON preset and `#state=` URL serialization.
    #[must_use]
    pub fn params_map(&self) -> BTreeMap<String, f64> {
        self.slider_bank.export_active_map()
    }

    /// Restores parameter values from a deserialized map.
    pub fn set_params_map(&mut self, map: &BTreeMap<String, f64>) {
        self.slider_bank.set_params_map(map);
    }

    /// Returns an immutable reference to the synthesized [`ParameterSliderBank`].
    #[must_use]
    pub const fn slider_bank(&self) -> &ParameterSliderBank {
        &self.slider_bank
    }

    /// Returns a mutable reference to the synthesized [`ParameterSliderBank`].
    pub fn slider_bank_mut(&mut self) -> &mut ParameterSliderBank {
        &mut self.slider_bank
    }

    /// Returns `true` if current input represents a valid, compilable mathematical expression.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.parsed_expr.is_ok() && self.validation_error.is_none()
    }

    /// Returns the current syntax or scope/arity error message, if any.
    #[must_use]
    pub fn error_message(&self) -> Option<String> {
        if let Some(err) = &self.validation_error {
            return Some(err.clone());
        }
        self.parsed_expr
            .as_ref()
            .err()
            .map(|e| e.user_message_for_input(self.raw_text.trim()))
    }

    /// Reparses `raw_text`, compiles bytecode, validates arity/scope, and syncs parameter sliders.
    pub fn reparse(&mut self) {
        if self.raw_text.len() > MAX_EXPR_BYTES {
            let reported_len = self.oversized_byte_len.unwrap_or(self.raw_text.len());
            self.parsed_expr = Err(ParseError::Lex(LexError::input_too_long(reported_len)));
            self.validation_error = None;
            self.compiled_expr = None;
            self.latex_cache.clear();
            return;
        }
        self.oversized_byte_len = None;
        let trimmed = self.raw_text.trim();
        if trimmed.is_empty() {
            self.parsed_expr = Err(ParseError::EmptyExpression);
            self.validation_error = None;
            self.compiled_expr = None;
            self.latex_cache.clear();
            self.lhs_name = None;
            return;
        }

        match parse_equation(trimmed) {
            Ok((lhs, expr)) => self.finish_valid_parse(lhs, expr),
            Err(err) => {
                self.parsed_expr = Err(err);
                self.validation_error = None;
                self.compiled_expr = None;
                self.latex_cache.clear();
            }
        }
    }

    fn reject_parsed_candidate(&mut self, expr: Expr, err: String, clear_latex: bool) {
        self.validation_error = Some(err);
        self.compiled_expr = None;
        if clear_latex {
            self.latex_cache.clear();
        }
        self.parsed_expr = Ok(expr);
    }

    fn finish_valid_parse(&mut self, lhs: Option<String>, expr: Expr) {
        if let Err(scope_err) = self
            .scope_policy
            .validate(&expr, &self.axes, self.complex_mode)
        {
            self.reject_parsed_candidate(expr, scope_err, true);
            return;
        }

        let axis_refs: Vec<&str> = self.axes.iter().map(String::as_str).collect();
        let compile_res = if self.complex_mode {
            CompiledExpr::compile_complex(&expr, &axis_refs)
        } else {
            CompiledExpr::compile_with_vars(&expr, &axis_refs)
        };

        match compile_res {
            Ok(compiled) => {
                if compiled.instruction_count() > self.max_instructions {
                    let msg = format!(
                        "Formula compiles to {} instructions (maximum {}). Simplify the expression",
                        compiled.instruction_count(),
                        self.max_instructions
                    );
                    self.reject_parsed_candidate(expr, msg, true);
                    return;
                }
                if self.scope_enabled && compiled.param_names().len() > MAX_SYNTHESIZED_PARAMS {
                    let msg = format!(
                        "Formula defines {} free parameters (maximum {MAX_SYNTHESIZED_PARAMS})",
                        compiled.param_names().len()
                    );
                    self.reject_parsed_candidate(expr, msg, false);
                    return;
                }
                if self.scope_enabled {
                    self.slider_bank.sync_names(compiled.param_names());
                }
                update_latex_preview(
                    &mut self.latex_cache,
                    lhs.as_deref(),
                    &self.default_lhs,
                    &expr,
                );
                self.lhs_name = lhs;
                self.validation_error = None;
                self.last_valid_expr = Some(expr.clone());
                self.last_valid_compiled = Some(compiled.clone());
                self.compiled_expr = Some(compiled);
                self.parsed_expr = Ok(expr);
            }
            Err(eval_err) => self.reject_parsed_candidate(expr, eval_err.to_string(), true),
        }
    }

    /// Renders the math expression input bar UI and optional synthesized `AnimatedSlider`s.
    ///
    /// Returns `true` if the expression or any synthesized parameter slider changed.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        let slider_params: HashMap<String, f64> = if self.scope_enabled {
            self.slider_bank.export_active_map().into_iter().collect()
        } else {
            HashMap::new()
        };
        self.ui_with_params(ui, &slider_params)
    }

    /// Renders the math expression input bar UI with live parameter-calibrated LaTeX preview and code copy/save actions.
    ///
    /// Returns `true` if the expression or any synthesized parameter slider changed.
    pub fn ui_with_params(&mut self, ui: &mut egui::Ui, params: &HashMap<String, f64>) -> bool {
        let mut changed = false;

        ui.group(|ui| {
            ui.vertical(|ui| {
                if let Some(preset_str) = render_presets(ui, &self.presets) {
                    self.set_expression(preset_str);
                    changed = true;
                }

                ui.horizontal(|ui| {
                    let lhs_label_id =
                        if !self.default_lhs.is_empty() && !self.raw_text.contains('=') {
                            Some(ui.label(format!("{} =", self.default_lhs)).id)
                        } else {
                            None
                        };
                    let res = ui.add(
                        egui::TextEdit::singleline(&mut self.raw_text)
                            .char_limit(MAX_EXPR_BYTES)
                            .hint_text("Enter mathematical expression...")
                            .desired_width((ui.available_width() - 8.0).max(48.0)),
                    );
                    let res = match lhs_label_id {
                        Some(id) => res.labelled_by(id),
                        None => crate::accessibility::labeled_controls::attach_accessible_label(
                            res,
                            "Mathematical expression",
                        ),
                    };
                    if res.changed() {
                        self.reparse();
                        changed = true;
                    }
                });

                ui.add_space(4.0);
                let default_prefix =
                    (!self.default_lhs.is_empty()).then_some(self.default_lhs.as_str());
                let lhs_prefix = self.lhs_name.as_deref().or(default_prefix);
                let err_detail = self.error_message();
                let valid_expr = if self.validation_error.is_none() {
                    self.parsed_expr.as_ref().ok()
                } else {
                    None
                };
                render_status_row(
                    ui,
                    (err_detail.as_deref(), valid_expr, lhs_prefix, params),
                    (&self.latex_cache, &self.raw_text, &self.axes),
                    &mut self.had_error,
                    &mut self.last_announced_error,
                );

                if self.scope_enabled && self.render_inline_sliders && self.slider_bank.ui(ui) {
                    changed = true;
                }
            });
        });

        changed
    }

    /// Renders only the synthesized parameter sliders under a scoped `id_salt`.
    pub fn sliders_ui(&mut self, ui: &mut egui::Ui, id_salt: &str) -> bool {
        if !self.scope_enabled {
            return false;
        }
        ui.push_id(id_salt, |ui| self.slider_bank.ui(ui)).inner
    }
}
