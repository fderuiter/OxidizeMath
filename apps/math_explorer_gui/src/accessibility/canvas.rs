//! Typed `AccessKit` semantic roles and focus helpers for custom visualization canvases.
#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;

/// Typed WAI-ARIA semantic role for custom visualization canvases, images, and meters.
///
/// Rejects `egui::accesskit::Role::Canvas` at compile time so every custom painter
/// surface announces a structured graphics role per WAI-ARIA Graphics Module 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasSemanticRole {
    /// Structured interactive or static diagram, chart, or 2D/3D viewport (`Role::GraphicsDocument`).
    GraphicsDocument,
    /// Static or rasterized image surface (`Role::Image`).
    Image,
    /// Scalar gauge or level meter (`Role::Meter`).
    Meter,
}

impl CanvasSemanticRole {
    /// Converts this typed semantic role into its underlying `AccessKit` role.
    #[must_use]
    pub const fn into_accesskit_role(self) -> egui::accesskit::Role {
        match self {
            Self::GraphicsDocument => egui::accesskit::Role::GraphicsDocument,
            Self::Image => egui::accesskit::Role::Image,
            Self::Meter => egui::accesskit::Role::Meter,
        }
    }
}

fn register_widget_accessibility_with_role(
    ui: &egui::Ui,
    response: &egui::Response,
    role: egui::accesskit::Role,
    label: &str,
    value: Option<&str>,
) {
    let mut info = egui::WidgetInfo::labeled(egui::WidgetType::Other, ui.is_enabled(), label);
    if let Some(val) = value {
        info.current_text_value = Some(val.to_string());
    }
    response.widget_info({
        let info = info.clone();
        move || info.clone()
    });
    ui.ctx().data_mut(|d| {
        d.insert_temp(response.id.with("canvas_widget_info"), info);
    });
    ui.ctx().accesskit_node_builder(response.id, |builder| {
        builder.set_role(role);
        builder.set_label(label);
        if let Some(val) = value {
            builder.set_value(val);
        }
    });
}

/// Attaches `WidgetInfo` and `AccessKit` node metadata (`role`, `label`, and optional `value`)
/// to a custom canvas or visualization widget using a compile-time checked [`CanvasSemanticRole`].
pub fn register_canvas_accessibility(
    ui: &egui::Ui,
    response: &egui::Response,
    role: CanvasSemanticRole,
    label: &str,
    value: Option<&str>,
) {
    register_widget_accessibility_with_role(ui, response, role.into_accesskit_role(), label, value);
}

/// Attaches `Role::Application` `AccessKit` metadata for custom keyboard-pad widgets
/// (such as the LBM fairing keyboard sculpt pad) that are not graphics canvases.
pub fn register_application_widget_accessibility(
    ui: &egui::Ui,
    response: &egui::Response,
    label: &str,
    value: Option<&str>,
) {
    register_widget_accessibility_with_role(
        ui,
        response,
        egui::accesskit::Role::Application,
        label,
        value,
    );
}

/// Paints a high-contrast focus ring inside `response.rect` when the widget holds keyboard focus.
pub fn paint_canvas_focus_ring(ui: &egui::Ui, response: &egui::Response) {
    if response.has_focus() {
        let color = crate::app::SemanticPalette::from_visuals(ui.visuals()).accent;
        ui.painter().rect_stroke(
            response.rect,
            2.0_f32,
            egui::Stroke::new(2.0_f32, color),
            egui::StrokeKind::Inside,
        );
    }
}

/// Locks horizontal and vertical arrow keys to `response.id` strictly while focused,
/// leaving `Tab` and `Escape` unlocked so keyboard traversal is never trapped.
pub fn lock_canvas_arrow_keys(ui: &egui::Ui, response: &egui::Response) {
    if response.has_focus() {
        if response.gained_focus() {
            ui.ctx().request_repaint();
        }
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                response.id,
                egui::EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
    }
}
