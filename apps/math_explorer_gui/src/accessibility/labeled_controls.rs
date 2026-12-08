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

/// Exposes `Role::Splitter` metadata on an `egui::SidePanel` or `egui::TopBottomPanel` resize handle.
pub fn register_panel_resize_splitter(
    ctx: &egui::Context,
    panel_id: egui::Id,
    label: &str,
    orientation: egui::accesskit::Orientation,
    current_size: f32,
    min_size: f32,
    max_size: f32,
) {
    let resize_id = panel_id.with("__resize");
    let value = f64::from(current_size.round());
    let owned = label.to_owned();
    ctx.accesskit_node_builder(resize_id, |builder| {
        builder.set_role(egui::accesskit::Role::Splitter);
        builder.set_label(owned);
        builder.set_orientation(orientation);
        builder.set_numeric_value(value);
        builder.set_min_numeric_value(f64::from(min_size.round()));
        builder.set_max_numeric_value(f64::from(max_size.round()));
        builder.set_value(format!("{} px", current_size.round() as i32));
    });
}

/// Exposes `Role::ScrollBar` on active `ScrollArea` scrollbar handles and removes `Action::Focus`
/// from the background touch-drag area so keyboard focus never lands on unnamed `Role::Unknown` nodes.
pub fn register_scroll_area_a11y(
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
