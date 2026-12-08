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

/// Allocates a 2D plot axis region with `Sense::hover()` when fixed, or a labeled `Role::Slider`
/// node when interactive drag-zooming is enabled.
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
    let resp = ui.allocate_rect(rect, Sense::drag());
    let name = if axis_label.trim().is_empty() {
        if is_horizontal {
            "X axis zoom".to_owned()
        } else {
            "Y axis zoom".to_owned()
        }
    } else {
        format!("{} axis zoom", axis_label.trim())
    };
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
    let cursor = if is_horizontal {
        egui::CursorIcon::ResizeHorizontal
    } else {
        egui::CursorIcon::ResizeVertical
    };
    resp.on_hover_cursor(cursor)
}
