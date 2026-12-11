//! Shared typed labeled control builders and axis/tab accessibility helpers for `egui_plot`.

use egui::{
    ComboBox, DragValue, Response, Sense, TextEdit, Ui, WidgetInfo, WidgetText, WidgetType,
};

/// Renders a visible label alongside a [`ComboBox`] and links them via `.labelled_by`.
pub fn labeled_combo_box<R>(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash,
    label: impl Into<WidgetText>,
    selected_text: impl Into<WidgetText>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let label_resp = ui.label(label);
    let inner = ComboBox::from_id_salt(id_salt)
        .selected_text(selected_text)
        .show_ui(ui, add_contents);
    let response = inner.response.labelled_by(label_resp.id);
    egui::InnerResponse::new(inner.inner, response)
}

/// Renders a visible label above or beside a [`TextEdit`] and links them via `.labelled_by`.
pub fn labeled_text_edit(
    ui: &mut Ui,
    label: impl Into<WidgetText>,
    text_edit: TextEdit<'_>,
) -> Response {
    let label_resp = ui.label(label);
    ui.add(text_edit).labelled_by(label_resp.id)
}

/// Renders a visible label alongside a [`DragValue`] and links them via `.labelled_by`.
pub fn labeled_drag_value(
    ui: &mut Ui,
    label: impl Into<WidgetText>,
    drag_value: DragValue<'_>,
) -> Response {
    let label_resp = ui.label(label);
    ui.add(drag_value).labelled_by(label_resp.id)
}

/// Exposes `Role::ScrollBar` on active `ScrollArea` scrollbar handles and removes `Action::Focus`
/// from the background touch-drag area so keyboard focus never lands on unnamed `Role::Unknown`
/// nodes.
pub(crate) fn register_scroll_area_a11y(
    ctx: &egui::Context,
    scroll_id: egui::Id,
    label: &str,
    has_vertical: bool,
    has_horizontal: bool,
) {
    if has_vertical && ctx.read_response(scroll_id.with(1usize)).is_some() {
        let owned = format!("{label} vertical scrollbar");
        ctx.accesskit_node_builder(scroll_id.with(1usize), |builder| {
            builder.set_role(egui::accesskit::Role::ScrollBar);
            builder.set_label(owned);
            builder.set_orientation(egui::accesskit::Orientation::Vertical);
        });
    }
    if has_horizontal && ctx.read_response(scroll_id.with(0usize)).is_some() {
        let owned = format!("{label} horizontal scrollbar");
        ctx.accesskit_node_builder(scroll_id.with(0usize), |builder| {
            builder.set_role(egui::accesskit::Role::ScrollBar);
            builder.set_label(owned);
            builder.set_orientation(egui::accesskit::Orientation::Horizontal);
        });
    }
    if ctx.read_response(scroll_id.with("area")).is_some() {
        let owned = format!("{label} scroll region");
        ctx.accesskit_node_builder(scroll_id.with("area"), |builder| {
            builder.set_role(egui::accesskit::Role::ScrollView);
            builder.set_label(owned);
            builder.remove_action(egui::accesskit::Action::Focus);
        });
    }
}

/// Minimum bounded log2 zoom index exposed on interactive plot axis sliders.
pub(crate) const MIN_AXIS_ZOOM_INDEX: f64 = -10.0;
/// Maximum bounded log2 zoom index exposed on interactive plot axis sliders.
pub(crate) const MAX_AXIS_ZOOM_INDEX: f64 = 10.0;
/// Coarse log2 zoom step per keyboard press, nudge button click, or AccessKit Increment/Decrement.
pub(crate) const AXIS_ZOOM_STEP: f64 = 0.25;
/// Fine log2 zoom step for Shift+Arrow adjustments.
const AXIS_ZOOM_FINE_STEP: f64 = 0.05;

/// Context for processing keyboard, AccessKit, and single-pointer axis zoom interactions.
pub(crate) struct PlotAxisInteractionConfig<'a> {
    pub plot_id: egui::Id,
    pub plot_rect: egui::Rect,
    pub allow_axis_zoom_drag: egui::Vec2b,
    pub data_aspect: Option<f32>,
    pub linked_axes: &'a Option<(egui::Id, egui::Vec2b)>,
    pub auto_content_bounds: crate::PlotBounds,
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
pub(crate) fn allocate_plot_axis_response(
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
        let stroke = crate::a11y::focus_ring_stroke(ui.visuals(), ui.visuals().extreme_bg_color);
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

fn axis_span(bounds: &crate::PlotBounds, axis_idx: usize) -> f64 {
    let span = (bounds.max[axis_idx] - bounds.min[axis_idx]).abs();
    if span.is_finite() && span > 1e-12 {
        span
    } else {
        1.0
    }
}

fn baseline_axis_span(
    ctx: &egui::Context,
    plot_id: egui::Id,
    auto_bounds: &crate::PlotBounds,
    current_bounds: &crate::PlotBounds,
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

fn is_axis_modal_open(ctx: &egui::Context) -> bool {
    egui::Popup::is_any_open(ctx)
        || ctx.memory(|m| m.top_modal_layer().is_some())
        || crate::active_top_modal_layer(ctx).is_some()
}

enum AxisAction {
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

fn apply_axis_action(
    ui: &mut Ui,
    mem: &mut crate::PlotMemory,
    cfg: &PlotAxisInteractionConfig<'_>,
    axis_idx: usize,
    axis_name: &str,
    base_span: f64,
    action: AxisAction,
) {
    let cur_span = axis_span(mem.transform.bounds(), axis_idx);
    let cur_idx = current_zoom_index(base_span, cur_span);
    match action {
        AxisAction::ZoomDelta(delta_idx) => {
            let target_idx = (cur_idx + delta_idx).clamp(MIN_AXIS_ZOOM_INDEX, MAX_AXIS_ZOOM_INDEX);
            let factor = 2.0_f64.powf(target_idx - cur_idx) as f32;
            apply_axis_zoom_factor(ui, mem, cfg, axis_idx, factor);
        }
        AxisAction::SetZoomIndex(raw_idx) => {
            let target_idx = raw_idx.clamp(MIN_AXIS_ZOOM_INDEX, MAX_AXIS_ZOOM_INDEX);
            let factor = 2.0_f64.powf(target_idx - cur_idx) as f32;
            apply_axis_zoom_factor(ui, mem, cfg, axis_idx, factor);
        }
        AxisAction::Reset => {
            reset_single_axis_bounds(ui, mem, cfg, axis_idx);
            crate::emit_plot_live_message(ui.ctx(), format!("{axis_name} reset"), false);
            return;
        }
    }
    let new_span = axis_span(mem.transform.bounds(), axis_idx);
    crate::emit_plot_live_message(ui.ctx(), format!("{axis_name} span {new_span:.3}"), false);
}

fn apply_axis_zoom_factor(
    ui: &mut Ui,
    mem: &mut crate::PlotMemory,
    cfg: &PlotAxisInteractionConfig<'_>,
    axis_idx: usize,
    factor: f32,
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
    mem.transform.zoom(zoom, cfg.plot_rect.center());
    if cfg.data_aspect.is_some() {
        mem.auto_bounds = false.into();
    } else {
        mem.auto_bounds[axis_idx] = false;
    }
    crate::apply_aspect_and_sync_linked(
        ui,
        mem,
        cfg.data_aspect,
        cfg.linked_axes,
        cfg.default_auto_bounds,
    );
}

fn reset_single_axis_bounds(
    ui: &mut Ui,
    mem: &mut crate::PlotMemory,
    cfg: &PlotAxisInteractionConfig<'_>,
    axis_idx: usize,
) {
    if cfg.data_aspect.is_some() {
        mem.auto_bounds = true.into();
        if cfg.auto_content_bounds.is_valid() {
            mem.transform.set_bounds(cfg.auto_content_bounds);
        }
    } else {
        let mut bounds = *mem.transform.bounds();
        if axis_idx == 0 && cfg.auto_content_bounds.is_valid_x() {
            bounds.set_x(&cfg.auto_content_bounds);
        } else if axis_idx == 1 && cfg.auto_content_bounds.is_valid_y() {
            bounds.set_y(&cfg.auto_content_bounds);
        }
        mem.transform.set_bounds(bounds);
        mem.auto_bounds[axis_idx] = true;
    }
    crate::apply_aspect_and_sync_linked(
        ui,
        mem,
        cfg.data_aspect,
        cfg.linked_axes,
        cfg.default_auto_bounds,
    );
}

fn render_axis_nudge_pair(ui: &mut Ui, axis_name: &str) -> (Option<AxisAction>, bool) {
    let dec_label = format!("Zoom out {axis_name}");
    let inc_label = format!("Zoom in {axis_name}");
    let dec = ui.add(egui::Button::new("−").min_size(egui::vec2(24.0, 24.0)));
    ui.ctx().accesskit_node_builder(dec.id, |b| {
        b.set_role(egui::accesskit::Role::Button);
        b.set_label(dec_label);
    });
    let inc = ui.add(egui::Button::new("+").min_size(egui::vec2(24.0, 24.0)));
    ui.ctx().accesskit_node_builder(inc.id, |b| {
        b.set_role(egui::accesskit::Role::Button);
        b.set_label(inc_label);
    });
    let action = if dec.clicked() {
        Some(AxisAction::ZoomDelta(-AXIS_ZOOM_STEP))
    } else if inc.clicked() {
        Some(AxisAction::ZoomDelta(AXIS_ZOOM_STEP))
    } else {
        None
    };
    let active = dec.hovered() || dec.has_focus() || inc.hovered() || inc.has_focus();
    (action, active)
}

fn render_axis_nudge_buttons(
    ui: &mut Ui,
    axis_resp: &Response,
    axis_idx: usize,
    axis_name: &str,
) -> Option<AxisAction> {
    let overlay_id = axis_resp.id.with("axis_nudge_overlay");
    let overlay_rect_key = overlay_id.with("prev_rect");
    let overlay_active_key = overlay_id.with("active");
    let was_overlay_active = ui
        .ctx()
        .data(|d| d.get_temp::<bool>(overlay_active_key).unwrap_or(false));
    let prev_rect = ui
        .ctx()
        .data(|d| d.get_temp::<egui::Rect>(overlay_rect_key));
    let pointer_on_prev = prev_rect.is_some_and(|r| {
        let expanded = r.expand(4.0);
        ui.ctx().input(|i| {
            i.pointer.hover_pos().is_some_and(|p| expanded.contains(p))
                || i.pointer
                    .interact_pos()
                    .is_some_and(|p| expanded.contains(p))
                || i.pointer
                    .press_origin()
                    .is_some_and(|p| expanded.contains(p))
        })
    });
    let show =
        axis_resp.has_focus() || axis_resp.hovered() || was_overlay_active || pointer_on_prev;
    if !show || is_axis_modal_open(ui.ctx()) {
        ui.ctx().data_mut(|d| {
            d.insert_temp(overlay_active_key, false);
            d.remove::<egui::Rect>(overlay_rect_key);
        });
        return None;
    }

    let content = ui.ctx().content_rect();
    let area_size = if axis_idx == 0 {
        egui::vec2(56.0, 28.0)
    } else {
        egui::vec2(28.0, 56.0)
    };
    let anchor = if axis_idx == 0 {
        egui::pos2(
            axis_resp.rect.center().x - area_size.x * 0.5,
            axis_resp.rect.min.y - area_size.y - 2.0,
        )
    } else {
        egui::pos2(
            axis_resp.rect.max.x + 2.0,
            axis_resp.rect.center().y - area_size.y * 0.5,
        )
    };
    let clamped = egui::pos2(
        anchor.x.clamp(
            content.min.x,
            (content.max.x - area_size.x).max(content.min.x),
        ),
        anchor.y.clamp(
            content.min.y,
            (content.max.y - area_size.y).max(content.min.y),
        ),
    );

    let mut action = None;
    let mut overlay_hovered_or_focused = false;
    let area_resp = egui::Area::new(overlay_id)
        .order(egui::Order::Middle)
        .movable(false)
        .sense(egui::Sense::hover())
        .fixed_pos(clamped)
        .show(ui.ctx(), |area_ui| {
            egui::Frame::popup(area_ui.style())
                .inner_margin(egui::Margin::same(2))
                .show(area_ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
                    let (act, active) = if axis_idx == 0 {
                        ui.horizontal(|ui| render_axis_nudge_pair(ui, axis_name))
                            .inner
                    } else {
                        ui.vertical(|ui| render_axis_nudge_pair(ui, axis_name))
                            .inner
                    };
                    action = act;
                    overlay_hovered_or_focused = active;
                });
        });
    let area_rect = area_resp.response.rect;
    let pointer_in_area = ui
        .ctx()
        .input(|i| i.pointer.hover_pos())
        .is_some_and(|p| area_rect.expand(4.0).contains(p));
    ui.ctx().data_mut(|d| {
        d.insert_temp(overlay_rect_key, area_rect);
        d.insert_temp(
            overlay_active_key,
            overlay_hovered_or_focused || pointer_in_area,
        );
    });
    action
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

/// Processes keyboard zoom, AccessKit slider actions, and single-pointer axis zoom controls for
/// all interactive X and Y axis strips and publishes numeric slider metadata.
pub(crate) fn handle_plot_axis_interactions(
    ui: &mut Ui,
    mem: &mut crate::PlotMemory,
    cfg: &PlotAxisInteractionConfig<'_>,
    x_axes: &[(Response, String)],
    y_axes: &[(Response, String)],
) {
    let ctx = ui.ctx().clone();
    let modal_open = is_axis_modal_open(&ctx);
    for (axis_idx, axes) in [(0usize, x_axes), (1usize, y_axes)] {
        if !cfg.allow_axis_zoom_drag[axis_idx] {
            continue;
        }
        let is_horizontal = axis_idx == 0;
        let base_span = baseline_axis_span(
            &ctx,
            cfg.plot_id,
            &cfg.auto_content_bounds,
            mem.transform.bounds(),
            axis_idx,
        );
        for (axis_resp, raw_label) in axes {
            let axis_name = format_axis_zoom_name(is_horizontal, raw_label);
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
                        apply_axis_action(ui, mem, cfg, axis_idx, &axis_name, base_span, act);
                    }
                }
            }
            if let Some(ak_action) = poll_axis_accesskit_action(&ctx, axis_resp.id) {
                apply_axis_action(ui, mem, cfg, axis_idx, &axis_name, base_span, ak_action);
            }
            if let Some(btn_action) = render_axis_nudge_buttons(ui, axis_resp, axis_idx, &axis_name)
            {
                apply_axis_action(ui, mem, cfg, axis_idx, &axis_name, base_span, btn_action);
            }
            let cur_span = axis_span(mem.transform.bounds(), axis_idx);
            publish_axis_slider_a11y(
                &ctx,
                axis_resp.id,
                is_horizontal,
                &axis_name,
                base_span,
                cur_span,
            );
        }
    }
}
