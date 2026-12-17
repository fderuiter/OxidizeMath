//! Single-pointer axis zoom nudge button overlay (`−` / `+`).

use egui::{Response, Ui};

use super::axis_zoom::{AXIS_ZOOM_STEP, AxisAction, is_axis_modal_open};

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

fn axis_nudge_anchor(content: egui::Rect, axis_rect: egui::Rect, axis_idx: usize) -> egui::Pos2 {
    let area_size = if axis_idx == 0 {
        egui::vec2(56.0, 28.0)
    } else {
        egui::vec2(28.0, 56.0)
    };
    let anchor = if axis_idx == 0 {
        egui::pos2(
            axis_rect.center().x - area_size.x * 0.5,
            axis_rect.min.y - area_size.y - 2.0,
        )
    } else {
        egui::pos2(
            axis_rect.max.x + 2.0,
            axis_rect.center().y - area_size.y * 0.5,
        )
    };
    egui::pos2(
        anchor.x.clamp(
            content.min.x,
            (content.max.x - area_size.x).max(content.min.x),
        ),
        anchor.y.clamp(
            content.min.y,
            (content.max.y - area_size.y).max(content.min.y),
        ),
    )
}

fn should_show_axis_nudge(
    ui: &Ui,
    axis_resp: &Response,
    overlay_active_key: egui::Id,
    overlay_rect_key: egui::Id,
) -> bool {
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
    (axis_resp.has_focus() || axis_resp.hovered() || was_overlay_active || pointer_on_prev)
        && !is_axis_modal_open(ui.ctx())
}

pub(super) fn render_axis_nudge_buttons(
    ui: &mut Ui,
    axis_resp: &Response,
    axis_idx: usize,
    axis_name: &str,
) -> Option<AxisAction> {
    let overlay_id = axis_resp.id.with("axis_nudge_overlay");
    let overlay_rect_key = overlay_id.with("prev_rect");
    let overlay_active_key = overlay_id.with("active");
    if !should_show_axis_nudge(ui, axis_resp, overlay_active_key, overlay_rect_key) {
        ui.ctx().data_mut(|d| {
            d.insert_temp(overlay_active_key, false);
            d.remove::<egui::Rect>(overlay_rect_key);
        });
        return None;
    }

    let clamped = axis_nudge_anchor(ui.ctx().content_rect(), axis_resp.rect, axis_idx);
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
