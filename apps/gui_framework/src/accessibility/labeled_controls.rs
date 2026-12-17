//! Shared typed labeled control builders and panel/scrollbar AccessKit helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;

/// Renders a visible label alongside a [`egui::DragValue`] and links them via `.labelled_by`.
pub fn labeled_drag_value(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    drag_value: egui::DragValue<'_>,
) -> egui::Response {
    let label_resp = ui.label(label);
    ui.add(drag_value).labelled_by(label_resp.id)
}

/// Renders a visible label alongside a [`crate::framework::bounded_drag_value`] and links `.labelled_by`.
pub fn labeled_bounded_drag_value(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
) -> egui::Response {
    let label_resp = ui.label(label);
    ui.add(crate::framework::bounded_drag_value(value, range, speed))
        .labelled_by(label_resp.id)
}

/// Renders a visible label and a radian angle [`egui::DragValue`] linked via `.labelled_by`.
pub fn labeled_drag_angle(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    radians: &mut f32,
) -> egui::Response {
    let label_resp = ui.label(label);
    ui.drag_angle(radians).labelled_by(label_resp.id)
}

/// Renders a visible label alongside a [`egui::ComboBox`] and links them via `.labelled_by`.
pub fn labeled_combo_box<R>(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    combo: egui::ComboBox,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let label_resp = ui.label(label);
    let inner = combo.show_ui(ui, add_contents);
    let response = inner.response.labelled_by(label_resp.id);
    egui::InnerResponse::new(inner.inner, response)
}

/// Renders a visible label alongside or above a [`egui::TextEdit`] and links `.labelled_by`.
pub fn labeled_text_edit(
    ui: &mut egui::Ui,
    label: impl Into<egui::WidgetText>,
    text_edit: egui::TextEdit<'_>,
) -> egui::Response {
    let label_resp = ui.label(label);
    ui.add(text_edit).labelled_by(label_resp.id)
}

/// Attaches an explicit AccessKit label onto a focusable widget response that has no separate visible label.
pub fn attach_accessible_label(
    response: egui::Response,
    label: impl Into<String>,
) -> egui::Response {
    let owned = label.into();
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_label(owned);
    });
    response
}

/// Tags a banner alert widget with AccessKit `Role::Alert`, `Live::Assertive`, `live_atomic`,
/// and complete alert text in both `label` and `value`.
pub fn attach_accessible_alert(
    response: egui::Response,
    alert_text: impl Into<String>,
) -> egui::Response {
    let owned = alert_text.into();
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_role(egui::accesskit::Role::Alert);
        builder.set_live(egui::accesskit::Live::Assertive);
        builder.set_live_atomic();
        builder.set_label(owned.clone());
        builder.set_value(owned);
    });
    response
}

/// Exposes `Role::ScrollBar` on active `ScrollArea` scrollbar handles and removes `Action::Focus`
/// from the background touch-drag area so keyboard focus never lands on unnamed `Role::Unknown` nodes.
pub use plot_workbench::a11y::register_scroll_area_a11y;
