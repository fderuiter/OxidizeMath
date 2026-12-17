//! Shared typed labeled control builders and scroll-area accessibility helpers.

use egui::{ComboBox, DragValue, Response, TextEdit, Ui, WidgetText};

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
