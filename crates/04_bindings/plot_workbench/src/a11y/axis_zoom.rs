//! Accessible interactive plot axis slider allocation, keyboard zoom, AccessKit slider actions,
//! and single-pointer axis nudge controls.

use egui::{Response, Sense, Ui, WidgetInfo, WidgetType};

/// Minimum bounded log2 zoom index exposed on interactive plot axis sliders.
pub const MIN_AXIS_ZOOM_INDEX: f64 = -10.0;
/// Maximum bounded log2 zoom index exposed on interactive plot axis sliders.
pub const MAX_AXIS_ZOOM_INDEX: f64 = 10.0;
/// Coarse log2 zoom step per keyboard press, nudge button click, or AccessKit Increment/Decrement.
pub const AXIS_ZOOM_STEP: f64 = 0.25;
/// Fine log2 zoom step for Shift+Arrow adjustments.
const AXIS_ZOOM_FINE_STEP: f64 = 0.05;

/// Context for processing keyboard, AccessKit, and single-pointer axis zoom interactions.
pub struct PlotAxisInteractionConfig<'a> {
    /// Unique identifier for the plot widget.
    pub plot_id: egui::Id,
    /// Screen-space rectangle of the plot canvas.
    pub plot_rect: egui::Rect,
    /// Per-axis flags indicating whether interactive axis zooming is enabled.
    pub allow_axis_zoom_drag: egui::Vec2b,
    /// Optional enforced data aspect ratio.
    pub data_aspect: Option<f32>,
    /// Optional linked-axes group identifier and per-axis linkage mask.
    pub linked_axes: &'a Option<(egui::Id, egui::Vec2b)>,
    /// Auto-computed content bounds used for Home/reset actions.
    pub auto_content_bounds: egui_plot::PlotBounds,
    /// Default auto-bounds flags.
    pub default_auto_bounds: egui::Vec2b,
}

fn format_axis_zoom_name(is_horizontal: bool, axis_label: &str) -> String {
    if axis_label.trim().is_empty() {
        if is_horizontal {
            "X axis zoom".to_owned()
        } else {
            "Y axis zoom".to_owned()
        }
    } else {
        format!("{} axis zoom", axis_label.trim())
    }
}

/// Allocates a 2D plot axis region with `Sense::hover()` when fixed, or a focusable `Role::Slider`
/// node when interactive axis zooming is enabled.
pub fn allocate_plot_axis_response(
    ui: &mut Ui,
    rect: egui::Rect,
    allow_drag: bool,
    is_horizontal: bool,
    axis_label: &str,
) -> Response {
    if !allow_drag {
        return ui.allocate_rect(rect, Sense::hover());
    }
    let resp = ui.allocate_rect(rect, Sense::click_and_drag());
    if resp.clicked() {
        resp.request_focus();
    }
    let name = format_axis_zoom_name(is_horizontal, axis_label);
    let enabled = ui.is_enabled();
    resp.widget_info({
        let info_name = name.clone();
        move || WidgetInfo::labeled(WidgetType::Slider, enabled, info_name.clone())
    });
    ui.ctx().accesskit_node_builder(resp.id, |builder| {
        builder.set_role(egui::accesskit::Role::Slider);
        builder.set_label(name);
        builder.set_orientation(if is_horizontal {
            egui::accesskit::Orientation::Horizontal
        } else {
            egui::accesskit::Orientation::Vertical
        });
    });
    if resp.has_focus() {
        let stroke = super::focus_ring_stroke(ui.visuals(), ui.visuals().extreme_bg_color);
        ui.painter().rect_stroke(
            rect.shrink(1.0),
            egui::CornerRadius::same(2),
            stroke,
            egui::StrokeKind::Inside,
        );
    }
    let cursor = if is_horizontal {
        egui::CursorIcon::ResizeHorizontal
    } else {
        egui::CursorIcon::ResizeVertical
    };
    resp.on_hover_cursor(cursor)
}

/// Mutable transform and auto-bounds target updated by axis zoom interactions.
pub struct AxisZoomTarget<'a> {
    /// Active plot coordinate transform.
    pub transform: &'a mut egui_plot::PlotTransform,
    /// Per-axis auto-bounds flags.
    pub auto_bounds: &'a mut egui::Vec2b,
}

fn axis_span(bounds: &egui_plot::PlotBounds, axis_idx: usize) -> f64 {
    let span = (bounds.max()[axis_idx] - bounds.min()[axis_idx]).abs();
    if span.is_finite() && span > 1e-12 {
        span
    } else {
        1.0
    }
}

fn baseline_axis_span(
    ctx: &egui::Context,
    plot_id: egui::Id,
    auto_bounds: &egui_plot::PlotBounds,
    current_bounds: &egui_plot::PlotBounds,
    axis_idx: usize,
) -> f64 {
    let valid_auto = if axis_idx == 0 {
        auto_bounds.is_valid_x()
    } else {
        auto_bounds.is_valid_y()
    };
    let key = plot_id.with(("axis_zoom_base_span", axis_idx));
    if valid_auto {
        let span = axis_span(auto_bounds, axis_idx);
        ctx.data_mut(|d| d.insert_temp(key, span));
        return span;
    }
    if let Some(cached) = ctx.data(|d| d.get_temp::<f64>(key))
        && cached.is_finite()
        && cached > 1e-12
    {
        return cached;
    }
    let fallback = axis_span(current_bounds, axis_idx);
    ctx.data_mut(|d| d.insert_temp(key, fallback));
    fallback
}

fn current_zoom_index(base_span: f64, cur_span: f64) -> f64 {
    let ratio = (base_span / cur_span.max(1e-12)).max(1e-12);
    let raw = ratio.log2();
    if raw.is_finite() {
        raw.clamp(MIN_AXIS_ZOOM_INDEX, MAX_AXIS_ZOOM_INDEX)
    } else {
        0.0
    }
}

pub(super) fn is_axis_modal_open(ctx: &egui::Context) -> bool {
    egui::Popup::is_any_open(ctx)
        || ctx.memory(|m| m.top_modal_layer().is_some())
        || crate::modal_lifecycle::active_top_modal_layer(ctx).is_some()
}

pub(super) enum AxisAction {
    ZoomDelta(f64),
    SetZoomIndex(f64),
    Reset,
}

fn poll_axis_keyboard_action(ctx: &egui::Context) -> (Option<AxisAction>, bool) {
    let mut action: Option<AxisAction> = None;
    let mut arrow_pressed = false;
    ctx.input_mut(|input| {
        input.events.retain(|event| {
            let egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } = event
            else {
                return true;
            };
            if modifiers.ctrl || modifiers.mac_cmd || modifiers.command || modifiers.alt {
                return true;
            }
            let step = if modifiers.shift {
                AXIS_ZOOM_FINE_STEP
            } else {
                AXIS_ZOOM_STEP
            };
            match key {
                egui::Key::Plus | egui::Key::Equals => {
                    action = Some(AxisAction::ZoomDelta(step));
                    false
                }
                egui::Key::Minus => {
                    action = Some(AxisAction::ZoomDelta(-step));
                    false
                }
                egui::Key::ArrowRight | egui::Key::ArrowUp => {
                    action = Some(AxisAction::ZoomDelta(step));
                    arrow_pressed = true;
                    false
                }
                egui::Key::ArrowLeft | egui::Key::ArrowDown => {
                    action = Some(AxisAction::ZoomDelta(-step));
                    arrow_pressed = true;
                    false
                }
                egui::Key::Home if !modifiers.shift => {
                    action = Some(AxisAction::Reset);
                    false
                }
                _ => true,
            }
        });
    });
    (action, arrow_pressed)
}

fn poll_axis_accesskit_action(ctx: &egui::Context, axis_id: egui::Id) -> Option<AxisAction> {
    use egui::accesskit::{Action, ActionData};
    let mut action = None;
    ctx.input(|input| {
        let inc = input.num_accesskit_action_requests(axis_id, Action::Increment);
        let dec = input.num_accesskit_action_requests(axis_id, Action::Decrement);
        if inc > 0 || dec > 0 {
            let net = inc as f64 - dec as f64;
            action = Some(AxisAction::ZoomDelta(net * AXIS_ZOOM_STEP));
        }
        for req in input.accesskit_action_requests(axis_id, Action::SetValue) {
            if let Some(ActionData::NumericValue(val)) = &req.data
                && val.is_finite()
            {
                action = Some(AxisAction::SetZoomIndex(*val));
            }
        }
    });
    action
}

struct AxisActionContext<'a> {
    cfg: &'a PlotAxisInteractionConfig<'a>,
    axis_idx: usize,
    axis_name: &'a str,
    base_span: f64,
}

fn apply_axis_action(
    ui: &mut Ui,
    target: &mut AxisZoomTarget<'_>,
    ctx_info: &AxisActionContext<'_>,
    action: AxisAction,
    on_bounds_changed: &mut dyn FnMut(&mut Ui, &mut AxisZoomTarget<'_>),
) {
    let cur_span = axis_span(target.transform.bounds(), ctx_info.axis_idx);
    let cur_idx = current_zoom_index(ctx_info.base_span, cur_span);
    match action {
        AxisAction::ZoomDelta(delta_idx) => {
            let target_idx = (cur_idx + delta_idx).clamp(MIN_AXIS_ZOOM_INDEX, MAX_AXIS_ZOOM_INDEX);
            let factor = 2.0_f64.powf(target_idx - cur_idx) as f32;
            apply_axis_zoom_factor(
                ui,
                target,
                ctx_info.cfg,
                ctx_info.axis_idx,
                factor,
                on_bounds_changed,
            );
        }
        AxisAction::SetZoomIndex(raw_idx) => {
            let target_idx = raw_idx.clamp(MIN_AXIS_ZOOM_INDEX, MAX_AXIS_ZOOM_INDEX);
            let factor = 2.0_f64.powf(target_idx - cur_idx) as f32;
            apply_axis_zoom_factor(
                ui,
                target,
                ctx_info.cfg,
                ctx_info.axis_idx,
                factor,
                on_bounds_changed,
            );
        }
        AxisAction::Reset => {
            reset_single_axis_bounds(
                ui,
                target,
                ctx_info.cfg,
                ctx_info.axis_idx,
                on_bounds_changed,
            );
            super::emit_plot_live_message(ui.ctx(), format!("{} reset", ctx_info.axis_name), false);
            return;
        }
    }
    let new_span = axis_span(target.transform.bounds(), ctx_info.axis_idx);
    super::emit_plot_live_message(
        ui.ctx(),
        format!("{} span {new_span:.3}", ctx_info.axis_name),
        false,
    );
}

fn apply_axis_zoom_factor(
    ui: &mut Ui,
    target: &mut AxisZoomTarget<'_>,
    cfg: &PlotAxisInteractionConfig<'_>,
    axis_idx: usize,
    factor: f32,
    on_bounds_changed: &mut dyn FnMut(&mut Ui, &mut AxisZoomTarget<'_>),
) {
    if !factor.is_finite() || (factor - 1.0).abs() <= 1e-6 {
        return;
    }
    let zoom = if cfg.data_aspect.is_some() {
        egui::Vec2::splat(factor)
    } else {
        let mut z = egui::Vec2::splat(1.0);
        z[axis_idx] = factor;
        z
    };
    target.transform.zoom(zoom, cfg.plot_rect.center());
    if cfg.data_aspect.is_some() {
        *target.auto_bounds = false.into();
    } else {
        target.auto_bounds[axis_idx] = false;
    }
    on_bounds_changed(ui, target);
}

fn reset_single_axis_bounds(
    ui: &mut Ui,
    target: &mut AxisZoomTarget<'_>,
    cfg: &PlotAxisInteractionConfig<'_>,
    axis_idx: usize,
    on_bounds_changed: &mut dyn FnMut(&mut Ui, &mut AxisZoomTarget<'_>),
) {
    if cfg.data_aspect.is_some() {
        *target.auto_bounds = true.into();
        if cfg.auto_content_bounds.is_valid() {
            target.transform.set_bounds(cfg.auto_content_bounds);
        }
    } else {
        let mut bounds = *target.transform.bounds();
        if axis_idx == 0 && cfg.auto_content_bounds.is_valid_x() {
            bounds.set_x(&cfg.auto_content_bounds);
        } else if axis_idx == 1 && cfg.auto_content_bounds.is_valid_y() {
            bounds.set_y(&cfg.auto_content_bounds);
        }
        target.transform.set_bounds(bounds);
        target.auto_bounds[axis_idx] = true;
    }
    on_bounds_changed(ui, target);
}

fn publish_axis_slider_a11y(
    ctx: &egui::Context,
    axis_id: egui::Id,
    is_horizontal: bool,
    axis_name: &str,
    base_span: f64,
    cur_span: f64,
) {
    use egui::accesskit::{Action, Orientation, Role};
    let zoom_idx = current_zoom_index(base_span, cur_span);
    let rounded_idx = (zoom_idx * 100.0).round() / 100.0;
    let pct = (2.0_f64.powf(zoom_idx) * 100.0).round();
    let value_text = format!("{pct:.0}% (span {cur_span:.3})");
    let owned_name = axis_name.to_owned();
    ctx.accesskit_node_builder(axis_id, |builder| {
        builder.set_role(Role::Slider);
        builder.set_label(owned_name);
        builder.set_orientation(if is_horizontal {
            Orientation::Horizontal
        } else {
            Orientation::Vertical
        });
        builder.set_numeric_value(rounded_idx);
        builder.set_min_numeric_value(MIN_AXIS_ZOOM_INDEX);
        builder.set_max_numeric_value(MAX_AXIS_ZOOM_INDEX);
        builder.set_numeric_value_step(AXIS_ZOOM_STEP);
        builder.set_value(value_text);
        builder.add_action(Action::Increment);
        builder.add_action(Action::Decrement);
        builder.add_action(Action::SetValue);
    });
}

fn process_single_axis_strip(
    ui: &mut Ui,
    target: &mut AxisZoomTarget<'_>,
    ctx_info: &AxisActionContext<'_>,
    axis_resp: &Response,
    modal_open: bool,
    on_bounds_changed: &mut dyn FnMut(&mut Ui, &mut AxisZoomTarget<'_>),
) {
    let ctx = ui.ctx().clone();
    if axis_resp.has_focus() {
        ctx.memory_mut(|m| {
            m.set_focus_lock_filter(
                axis_resp.id,
                egui::EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
        if !modal_open {
            let (kb_action, arrow_pressed) = poll_axis_keyboard_action(&ctx);
            if arrow_pressed {
                ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
            }
            if let Some(act) = kb_action {
                apply_axis_action(ui, target, ctx_info, act, on_bounds_changed);
            }
        }
    }
    if let Some(ak_action) = poll_axis_accesskit_action(&ctx, axis_resp.id) {
        apply_axis_action(ui, target, ctx_info, ak_action, on_bounds_changed);
    }
    if let Some(btn_action) = super::axis_nudge::render_axis_nudge_buttons(
        ui,
        axis_resp,
        ctx_info.axis_idx,
        ctx_info.axis_name,
    ) {
        apply_axis_action(ui, target, ctx_info, btn_action, on_bounds_changed);
    }
    let cur_span = axis_span(target.transform.bounds(), ctx_info.axis_idx);
    publish_axis_slider_a11y(
        &ctx,
        axis_resp.id,
        ctx_info.axis_idx == 0,
        ctx_info.axis_name,
        ctx_info.base_span,
        cur_span,
    );
}

/// Processes keyboard zoom, AccessKit slider actions, and single-pointer axis zoom controls for
/// all interactive X and Y axis strips and publishes numeric slider metadata.
pub fn handle_plot_axis_interactions(
    ui: &mut Ui,
    target: &mut AxisZoomTarget<'_>,
    cfg: &PlotAxisInteractionConfig<'_>,
    x_axes: &[(Response, String)],
    y_axes: &[(Response, String)],
    on_bounds_changed: &mut dyn FnMut(&mut Ui, &mut AxisZoomTarget<'_>),
) {
    let ctx = ui.ctx().clone();
    let modal_open = is_axis_modal_open(&ctx);
    for (axis_idx, axes) in [(0usize, x_axes), (1usize, y_axes)] {
        if !cfg.allow_axis_zoom_drag[axis_idx] {
            continue;
        }
        let base_span = baseline_axis_span(
            &ctx,
            cfg.plot_id,
            &cfg.auto_content_bounds,
            target.transform.bounds(),
            axis_idx,
        );
        for (axis_resp, raw_label) in axes {
            let axis_name = format_axis_zoom_name(axis_idx == 0, raw_label);
            let ctx_info = AxisActionContext {
                cfg,
                axis_idx,
                axis_name: &axis_name,
                base_span,
            };
            process_single_axis_strip(
                ui,
                target,
                &ctx_info,
                axis_resp,
                modal_open,
                on_bounds_changed,
            );
        }
    }
}
