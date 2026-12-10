//! Single-pointer decrease/increase nudge overlay for focusable panel splitters.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::panel_splitter::{PanelSplitterConfig, PanelSplitterEdge, PANEL_SPLITTER_COARSE_STEP};
use eframe::egui;

fn render_nudge_pair(ui: &mut egui::Ui, label: &str) -> (f32, bool) {
    let dec = ui.add(egui::Button::new("−").min_size(egui::vec2(24.0, 24.0)));
    ui.ctx().accesskit_node_builder(dec.id, |b| {
        b.set_role(egui::accesskit::Role::Button);
        b.set_label(format!("Decrease {label}"));
    });
    let inc = ui.add(egui::Button::new("+").min_size(egui::vec2(24.0, 24.0)));
    ui.ctx().accesskit_node_builder(inc.id, |b| {
        b.set_role(egui::accesskit::Role::Button);
        b.set_label(format!("Increase {label}"));
    });
    let delta = if dec.clicked() {
        -PANEL_SPLITTER_COARSE_STEP
    } else if inc.clicked() {
        PANEL_SPLITTER_COARSE_STEP
    } else {
        0.0
    };
    (
        delta,
        dec.hovered() || dec.has_focus() || inc.hovered() || inc.has_focus(),
    )
}

fn nudge_overlay_pos(ctx: &egui::Context, cfg: &PanelSplitterConfig<'_>) -> egui::Pos2 {
    let content = ctx.content_rect();
    let area_size = if cfg.edge.is_vertical_bar() {
        egui::vec2(28.0, 56.0)
    } else {
        egui::vec2(56.0, 28.0)
    };
    let anchor = match cfg.edge {
        PanelSplitterEdge::LeftPanelRightEdge => egui::pos2(
            cfg.panel_rect.right() - area_size.x - 6.0,
            cfg.panel_rect.center().y - area_size.y * 0.5,
        ),
        PanelSplitterEdge::RightPanelLeftEdge => egui::pos2(
            cfg.panel_rect.left() + 6.0,
            cfg.panel_rect.center().y - area_size.y * 0.5,
        ),
        PanelSplitterEdge::BottomPanelTopEdge => egui::pos2(
            cfg.panel_rect.center().x - area_size.x * 0.5,
            cfg.panel_rect.top() - area_size.y - 4.0,
        ),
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

pub(super) fn render_nudge_overlay(
    ctx: &egui::Context,
    resp: &egui::Response,
    cfg: &PanelSplitterConfig<'_>,
    modal_open: bool,
) -> f32 {
    let overlay_id = resp.id.with("panel_nudge_overlay");
    let (rect_key, active_key) = (overlay_id.with("prev_rect"), overlay_id.with("active"));
    let was_active = ctx.data(|d| d.get_temp::<bool>(active_key).unwrap_or(false));
    let pointer_on_prev = ctx
        .data(|d| d.get_temp::<egui::Rect>(rect_key))
        .is_some_and(|r| {
            let exp = r.expand(4.0);
            ctx.input(|i| {
                i.pointer.hover_pos().is_some_and(|p| exp.contains(p))
                    || i.pointer.interact_pos().is_some_and(|p| exp.contains(p))
                    || i.pointer.press_origin().is_some_and(|p| exp.contains(p))
            })
        });
    if !(resp.has_focus() || resp.hovered() || was_active || pointer_on_prev) || modal_open {
        ctx.data_mut(|d| {
            d.insert_temp(active_key, false);
            d.remove::<egui::Rect>(rect_key);
        });
        return 0.0;
    }

    let (mut delta, mut overlay_active) = (0.0, false);
    let area_resp = egui::Area::new(overlay_id)
        .order(egui::Order::Middle)
        .movable(false)
        .sense(egui::Sense::hover())
        .fixed_pos(nudge_overlay_pos(ctx, cfg))
        .show(ctx, |area_ui| {
            egui::Frame::popup(area_ui.style())
                .inner_margin(egui::Margin::same(2))
                .show(area_ui, |ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(2.0, 2.0);
                    let (d, active) = if cfg.edge.is_vertical_bar() {
                        ui.vertical(|ui| render_nudge_pair(ui, cfg.label)).inner
                    } else {
                        ui.horizontal(|ui| render_nudge_pair(ui, cfg.label)).inner
                    };
                    delta = d;
                    overlay_active = active;
                });
        });
    let area_rect = area_resp.response.rect;
    let in_area = ctx
        .input(|i| i.pointer.hover_pos())
        .is_some_and(|p| area_rect.expand(4.0).contains(p));
    ctx.data_mut(|d| {
        d.insert_temp(rect_key, area_rect);
        d.insert_temp(active_key, overlay_active || in_area);
    });
    delta
}
