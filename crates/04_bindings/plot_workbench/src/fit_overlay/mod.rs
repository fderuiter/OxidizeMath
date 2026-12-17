//! Hoverable fitted curve & residual stem series injection, wrapping badge / error banner
//! rendering, `Fit Curve` menus, and custom regression callback registration.

mod badge;
mod menu;

pub(crate) use badge::{FitOverlayLayout, paint_fit_status_overlay};
pub(crate) use menu::render_fit_curve_menu;

use std::sync::Arc;

use egui::{Color32, Ui};
use egui_plot::{Line, LineStyle, MarkerShape, PlotItem, PlotTransform, Points, SharedPoints};

use crate::{
    fit::{
        CustomFitCallback, CustomFitEvaluator, FitResult, FitType, MAX_FIT_PARAMS,
        fit_custom_evaluator,
    },
    runtime_cache::{CachedItemSeries, FitRequest, PlotRuntimeCache},
    state::AccessState,
};

const DISPATCHED_PLOT_UI_ACTION_KEY: &str = "DISPATCHED_PLOT_UI_ACTION";

/// One-shot plot analysis or settings action dispatched from an external command palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchedPlotUiAction {
    /// Applies a curve-fitting model (`Some(FitType)`) or clears any active fit (`None`).
    SetFit(Option<FitType>),
    /// Toggles vertical residual stems on the active curve fit overlay.
    ToggleFitResiduals,
    /// Toggles the accessible tabular dataset view for the active plot.
    ToggleDataTable,
    /// Opens the plot axis and grid configuration modal.
    OpenPlotSettings,
}

/// Queues a [`DispatchedPlotUiAction`] for execution on the active focused plot on the next frame.
pub fn dispatch_plot_ui_action(ctx: &egui::Context, action: DispatchedPlotUiAction) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(DISPATCHED_PLOT_UI_ACTION_KEY), Some(action)));
    ctx.request_repaint();
}

pub(crate) fn take_dispatched_plot_ui_action(
    ctx: &egui::Context,
) -> Option<DispatchedPlotUiAction> {
    let allowed =
        ctx.data(
            |d| match d.get_temp::<usize>(egui::Id::new("CURRENT_RENDERING_PANE")) {
                Some(rp) => {
                    rp == d
                        .get_temp::<usize>(egui::Id::new("ACTIVE_FOCUSED_PANE"))
                        .unwrap_or(0)
                }
                None => true,
            },
        );
    if !allowed {
        return None;
    }
    ctx.data_mut(|d| {
        d.remove_temp::<Option<DispatchedPlotUiAction>>(egui::Id::new(
            DISPATCHED_PLOT_UI_ACTION_KEY,
        ))
        .flatten()
    })
}

/// Outcome of evaluating the active curve-fit request for the current frame.
#[derive(Clone, Debug)]
pub(crate) enum FitOverlayStatus {
    /// No fit model is currently selected.
    Inactive,
    /// Fit model is selected, but the overlay is hidden (`show_fit_overlay == false`).
    Hidden,
    /// Fit converged and produced a valid [`FitResult`].
    Succeeded {
        result: Arc<FitResult>,
        accent_color: Color32,
    },
    /// Fit was requested by the user, but failed on the active dataset.
    Failed {
        fit_type: FitType,
        dataset_name: String,
        reason: String,
    },
}

impl FitOverlayStatus {
    #[must_use]
    pub(crate) const fn can_toggle_visibility(&self) -> bool {
        matches!(self, Self::Succeeded { .. } | Self::Hidden)
    }
}

const CUSTOM_FIT_CALLBACK_KEY: &str = "PLOT_WORKBENCH_CUSTOM_FIT_CALLBACK";

#[derive(Clone, Default)]
struct CustomFitServiceSlot {
    callback: Option<CustomFitCallback>,
}

/// Registers an application-level custom formula compiler callback on `ctx` for `FitType::Custom` overlays.
pub fn register_custom_fit_callback(
    ctx: &egui::Context,
    callback: impl Fn(&str) -> Result<Arc<dyn CustomFitEvaluator>, String> + Send + Sync + 'static,
) {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<CustomFitServiceSlot>(egui::Id::new(CUSTOM_FIT_CALLBACK_KEY))
            .callback = Some(Arc::new(callback));
    });
}

/// Returns `true` when an application-level custom regression callback has been registered on `ctx`.
#[must_use]
pub fn has_custom_fit_callback(ctx: &egui::Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<CustomFitServiceSlot>(egui::Id::new(CUSTOM_FIT_CALLBACK_KEY))
            .is_some_and(|slot| slot.callback.is_some())
    })
}

pub(crate) fn custom_fit_callback_ptr(ctx: &egui::Context) -> usize {
    ctx.data(|d| {
        d.get_temp::<CustomFitServiceSlot>(egui::Id::new(CUSTOM_FIT_CALLBACK_KEY))
            .and_then(|slot| {
                slot.callback
                    .as_ref()
                    .map(|cb| Arc::as_ptr(cb) as *const () as usize)
            })
            .unwrap_or(0)
    })
}

/// Compiles `formula` via the callback registered on `ctx` and fits it to `points` using 6-parameter LM.
///
/// # Errors
/// Returns an error if no callback is registered, the formula fails to compile, or the fit fails.
pub fn fit_custom_with_registered_callback(
    ctx: &egui::Context,
    points: &[[f64; 2]],
    formula: &str,
    initial_seeds: &[f64],
    dataset_name: &str,
) -> Result<FitResult, crate::PlotWorkbenchError> {
    let cb = ctx
        .data(|d| {
            d.get_temp::<CustomFitServiceSlot>(egui::Id::new(CUSTOM_FIT_CALLBACK_KEY))
                .and_then(|slot| slot.callback)
        })
        .ok_or_else(|| {
            crate::PlotWorkbenchError::CurveFit(
                "No custom regression callback registered".to_owned(),
            )
        })?;
    let evaluator = cb(formula).map_err(crate::PlotWorkbenchError::CurveFit)?;
    fit_custom_evaluator(points, evaluator, formula, initial_seeds, dataset_name)
}

fn parse_seed_list(raw: &str) -> Result<Vec<f64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for tok in trimmed.split([',', ';', ' ']).filter(|s| !s.is_empty()) {
        let val: f64 = tok
            .parse()
            .map_err(|_| format!("Invalid initial seed '{tok}'"))?;
        if !val.is_finite() {
            return Err("Initial seeds must be finite".to_owned());
        }
        out.push(val);
        if out.len() > MAX_FIT_PARAMS {
            return Err(format!("At most {MAX_FIT_PARAMS} seeds are supported"));
        }
    }
    Ok(out)
}

pub(crate) fn solve_custom_fit(
    ctx: &egui::Context,
    ds_pts: &[[f64; 2]],
    ds_name: &str,
    formula: &str,
    seeds_text: &str,
) -> Result<FitResult, String> {
    let seeds = parse_seed_list(seeds_text)?;
    fit_custom_with_registered_callback(ctx, ds_pts, formula, &seeds, ds_name).map_err(String::from)
}

/// Inputs required to evaluate and inject the active curve fit series into a plot frame.
pub(crate) struct FitInjectionContext<'a> {
    pub(crate) base_series: &'a [CachedItemSeries],
    pub(crate) transform: &'a PlotTransform,
    pub(crate) log_x: bool,
    pub(crate) log_y: bool,
}

fn select_valid_dataset_index(base_series: &[CachedItemSeries], access_state: &mut AccessState) {
    let valid_first = base_series
        .iter()
        .enumerate()
        .find(|(_, entry)| entry.points.len() >= 2)
        .map(|(idx, _)| idx);
    if let Some(first_idx) = valid_first
        && base_series
            .get(access_state.fit_dataset_idx)
            .is_none_or(|entry| entry.points.len() < 2)
    {
        access_state.fit_dataset_idx = first_idx;
    }
}

/// Computes or reuses the memoized active regression fit (if enabled) and appends hoverable
/// fitted curve and optional vertical residual stem series directly into `items` BEFORE legend
/// construction.
pub(crate) fn compute_and_inject_fit_items<'a>(
    ui: &Ui,
    items: &mut Vec<Box<dyn PlotItem + 'a>>,
    ctx: &FitInjectionContext<'_>,
    runtime_cache: &mut PlotRuntimeCache,
    access_state: &mut AccessState,
) -> FitOverlayStatus {
    select_valid_dataset_index(ctx.base_series, access_state);

    let Some(fit_type) = access_state.fit_model else {
        access_state.custom_fit_error = None;
        access_state.last_fit_error_announced = None;
        runtime_cache.clear_fit();
        return FitOverlayStatus::Inactive;
    };
    if !access_state.show_fit_overlay {
        return FitOverlayStatus::Hidden;
    }
    let Some(target) = ctx.base_series.get(access_state.fit_dataset_idx) else {
        return FitOverlayStatus::Failed {
            fit_type,
            dataset_name: "Selected series".to_owned(),
            reason: "No visible series data available for curve fitting.".to_owned(),
        };
    };
    let disp_name = display_dataset_name(&target.name, access_state.fit_dataset_idx);
    let (fit_opt, curve_pts, custom_err) = resolve_fit_for_target(
        ui.ctx(),
        target,
        &disp_name,
        fit_type,
        ctx,
        runtime_cache,
        access_state,
    );
    access_state.custom_fit_error = custom_err.clone();
    let Some(fit_res) = fit_opt else {
        let reason = custom_err
            .filter(|_| fit_type == FitType::Custom)
            .unwrap_or_else(|| {
                diagnose_fit_failure(&target.points, fit_type, ctx.log_x, ctx.log_y)
            });
        return FitOverlayStatus::Failed {
            fit_type,
            dataset_name: disp_name,
            reason,
        };
    };

    access_state.last_fit_error_announced = None;
    let accent = resolve_fit_accent_color(ui, target.color);
    append_fitted_series(
        ui,
        items,
        &fit_res,
        curve_pts,
        &disp_name,
        accent,
        access_state,
    );
    FitOverlayStatus::Succeeded {
        result: fit_res,
        accent_color: accent,
    }
}

fn resolve_fit_for_target(
    egui_ctx: &egui::Context,
    target: &CachedItemSeries,
    disp_name: &str,
    fit_type: FitType,
    ctx: &FitInjectionContext<'_>,
    runtime_cache: &mut PlotRuntimeCache,
    access_state: &AccessState,
) -> (
    Option<std::sync::Arc<crate::fit::FitResult>>,
    egui_plot::SharedPoints,
    Option<String>,
) {
    let log_mode = access_state.fit_log_mode && fit_type.supports_log_mode();
    let cb_ptr = if fit_type == FitType::Custom {
        custom_fit_callback_ptr(egui_ctx)
    } else {
        0
    };
    runtime_cache.resolve_fit_and_curve(&FitRequest {
        egui_ctx,
        ds_pts: &target.points,
        ds_name: disp_name,
        fit_type,
        log_x: ctx.log_x,
        log_y: ctx.log_y,
        fit_log_mode: log_mode,
        custom_formula: &access_state.custom_fit_formula,
        custom_seeds_text: &access_state.custom_fit_seeds_text,
        custom_callback_ptr: cb_ptr,
        need_curve: true,
        transform: ctx.transform,
    })
}

fn resolve_fit_accent_color(ui: &Ui, ds_color: Color32) -> Color32 {
    if ds_color == Color32::TRANSPARENT {
        ui.visuals().widgets.active.bg_fill
    } else {
        ds_color
    }
}

fn append_fitted_series<'a>(
    ui: &Ui,
    items: &mut Vec<Box<dyn PlotItem + 'a>>,
    fit_res: &FitResult,
    curve_pts: SharedPoints,
    disp_name: &str,
    accent: Color32,
    access_state: &AccessState,
) {
    if curve_pts.len() >= 2 {
        let line_name = format!("Fit ({}): {disp_name}", fit_res.fit_type.short_label());
        let line = Line::new(line_name, curve_pts)
            .color(accent)
            .width(2.5_f32)
            .style(LineStyle::Dashed { length: 8.0 });
        items.push(Box::new(line));
    }
    if access_state.show_fit_residuals && !fit_res.residuals.is_empty() {
        let res_color = residual_stem_color(ui, accent);
        let stems = Points::new(format!("{disp_name} Residuals"), fit_res.residuals.clone())
            .color(res_color)
            .radius(3.2_f32)
            .shape(MarkerShape::Circle)
            .stems(0.0_f32);
        items.push(Box::new(stems));
    }
}

fn diagnose_fit_failure(
    points: &[[f64; 2]],
    fit_type: FitType,
    log_x: bool,
    log_y: bool,
) -> String {
    let min_pts = match fit_type {
        FitType::Quadratic | FitType::Logistic => 3,
        FitType::Cubic | FitType::Sinusoidal => 4,
        FitType::Quartic => 5,
        _ => 2,
    };
    let (mut finite_n, mut pos_x, mut pos_y, mut neg_y) = (0usize, 0usize, 0usize, 0usize);
    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in points {
        if x.is_finite() && y.is_finite() {
            finite_n += 1;
            pos_x += usize::from(x > 0.0);
            pos_y += usize::from(y > 0.0);
            neg_y += usize::from(y < 0.0);
            x_min = x_min.min(x);
            x_max = x_max.max(x);
        }
    }
    if finite_n < min_pts {
        return format!("Requires at least {min_pts} finite points (found {finite_n}).");
    }
    let needs_pos_x = log_x || matches!(fit_type, FitType::PowerLaw | FitType::Logarithmic);
    if needs_pos_x && pos_x < min_pts {
        return "Requires strictly positive X values (x > 0) for logarithmic/power domain."
            .to_owned();
    }
    if log_y && pos_y < min_pts {
        return "Requires strictly positive Y values (y > 0) on logarithmic Y-axis.".to_owned();
    }
    if matches!(fit_type, FitType::Exponential | FitType::PowerLaw) && pos_y < 2 && neg_y < 2 {
        return "Requires at least 2 non-zero Y values of matching sign.".to_owned();
    }
    if (x_max - x_min).abs() <= 1e-15 {
        return "Cannot fit constant-X dataset (zero X variance).".to_owned();
    }
    format!(
        "{} solver did not converge on this dataset.",
        fit_type.short_label()
    )
}

fn residual_stem_color(ui: &Ui, accent: Color32) -> Color32 {
    if ui.visuals().dark_mode {
        Color32::from_rgb(
            accent.r().saturating_add(45),
            accent.g().saturating_add(25),
            210,
        )
    } else {
        Color32::from_rgb(185, 68, 42)
    }
}

pub(super) fn display_dataset_name(raw: &str, idx: usize) -> String {
    if raw.trim().is_empty() {
        format!("Dataset {}", idx + 1)
    } else {
        raw.to_owned()
    }
}
