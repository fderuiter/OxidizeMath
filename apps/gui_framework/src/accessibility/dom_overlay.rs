//! Cross-platform AccessKit-to-DOM projection, action-request queue, and `egui::Plugin` bridge.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
#[cfg(any(target_arch = "wasm32", test))]
use super::tree_adapter::root_tree_request;
#[cfg(any(target_arch = "wasm32", test))]
use eframe::egui;
#[cfg(any(target_arch = "wasm32", test))]
use eframe::egui::accesskit::{Action, ActionData, ActionRequest, Node, NodeId, Role, Toggled};
#[cfg(any(target_arch = "wasm32", test))]
use std::cell::RefCell;

/// DOM element ID for the sibling AccessKit overlay mounted beside `#the_canvas_id`.
#[cfg(any(target_arch = "wasm32", test))]
pub const DOM_ID_ACCESSKIT_OVERLAY: &str = "accesskit_dom_overlay";

/// Semantic HTML/ARIA projection of a single active `AccessKit` node.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Clone, PartialEq)]
pub struct MirroredControlSpec {
    /// Stable `AccessKit` node identifier (`u64`).
    pub node_id: NodeId,
    /// HTML element tag name (`"button"`, `"input"`, or `"div"`).
    pub tag: &'static str,
    /// Optional `<input type="...">` attribute when `tag == "input"`.
    pub input_type: Option<&'static str>,
    /// Explicit WAI-ARIA `role` attribute when not implied by `tag`.
    pub aria_role: Option<&'static str>,
    /// Accessible name (`aria-label` / text).
    pub label: String,
    /// Optional textual value (`aria-valuetext` / `<input>` value).
    pub value: Option<String>,
    /// Optional numeric value for range/spin controls.
    pub numeric_value: Option<f64>,
    /// Optional minimum numeric bound for range/spin controls.
    pub min_value: Option<f64>,
    /// Optional maximum numeric bound for range/spin controls.
    pub max_value: Option<f64>,
    /// Optional checked/pressed toggle state.
    pub checked: Option<bool>,
    /// Optional expanded state (`aria-expanded`) for disclosure/menu controls.
    pub expanded: Option<bool>,
    /// Whether the control is disabled.
    pub disabled: bool,
    /// Whether the control participates in keyboard focus.
    pub focusable: bool,
    /// CSS pixel bounding rectangle `[left, top, width, height]` relative to viewport.
    pub bounds_css: Option<[f64; 4]>,
}

#[cfg(any(target_arch = "wasm32", test))]
thread_local! {
    static PENDING_ACTION_REQUESTS: RefCell<Vec<ActionRequest>> = const { RefCell::new(Vec::new()) };
}

/// Queues an `AccessKit` action request from a mirrored DOM event for the next `egui` frame.
#[cfg(any(target_arch = "wasm32", test))]
pub fn enqueue_accesskit_action(request: ActionRequest) {
    PENDING_ACTION_REQUESTS.with(|q| q.borrow_mut().push(request));
}

/// Drains all queued `AccessKit` action requests for injection into `egui::RawInput::events`.
#[cfg(any(target_arch = "wasm32", test))]
pub fn drain_accesskit_actions() -> Vec<ActionRequest> {
    PENDING_ACTION_REQUESTS.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

/// Queues `Action::Focus` for `node_id`.
#[cfg(any(target_arch = "wasm32", test))]
pub fn queue_focus_action(node_id: NodeId) {
    enqueue_accesskit_action(root_tree_request(Action::Focus, node_id, None));
}

/// Queues `Action::Click` for `node_id`.
#[cfg(any(target_arch = "wasm32", test))]
pub fn queue_click_action(node_id: NodeId) {
    enqueue_accesskit_action(root_tree_request(Action::Click, node_id, None));
}

/// Queues `Action::SetValue` with a numeric value for slider/spinbutton controls.
#[cfg(any(target_arch = "wasm32", test))]
pub fn queue_numeric_value_action(node_id: NodeId, value: f64) {
    if !value.is_finite() {
        return;
    }
    enqueue_accesskit_action(root_tree_request(
        Action::SetValue,
        node_id,
        Some(ActionData::NumericValue(value)),
    ));
}

/// Queues `Action::SetValue` with a text value for text inputs.
#[cfg(any(target_arch = "wasm32", test))]
pub fn queue_text_value_action(node_id: NodeId, value: String) {
    enqueue_accesskit_action(root_tree_request(
        Action::SetValue,
        node_id,
        Some(ActionData::Value(value.into_boxed_str())),
    ));
}

#[cfg(any(target_arch = "wasm32", test))]
fn map_role_to_html(
    role: Role,
) -> Option<(&'static str, Option<&'static str>, Option<&'static str>)> {
    match role {
        Role::Button | Role::DisclosureTriangle => Some(("button", None, None)),
        Role::CheckBox => Some(("input", Some("checkbox"), None)),
        Role::RadioButton => Some(("input", Some("radio"), None)),
        Role::Switch => Some(("input", Some("checkbox"), Some("switch"))),
        Role::Slider | Role::SpinButton => Some(("input", Some("range"), None)),
        Role::TextInput | Role::MultilineTextInput => Some(("input", Some("text"), None)),
        Role::ComboBox => Some(("button", None, Some("combobox"))),
        Role::ListBoxOption => Some(("button", None, Some("option"))),
        Role::MenuItem => Some(("button", None, Some("menuitem"))),
        Role::MenuItemCheckBox => Some(("button", None, Some("menuitemcheckbox"))),
        Role::MenuItemRadio => Some(("button", None, Some("menuitemradio"))),
        Role::Tab => Some(("button", None, Some("tab"))),
        Role::Link => Some(("button", None, Some("link"))),
        Role::GraphicsDocument | Role::Canvas | Role::Image => Some(("div", None, Some("img"))),
        Role::Meter => Some(("div", None, Some("meter"))),
        Role::ProgressIndicator => Some(("div", None, Some("progressbar"))),
        Role::Status => Some(("div", None, Some("status"))),
        Role::Alert => Some(("div", None, Some("alert"))),
        Role::Dialog | Role::AlertDialog => Some(("div", None, Some("dialog"))),
        Role::Region => Some(("div", None, Some("region"))),
        _ => None,
    }
}

#[cfg(any(target_arch = "wasm32", test))]
fn project_bounds_css(node: &Node, pixels_per_point: f32) -> Option<[f64; 4]> {
    let rect = node.bounds()?;
    let scale = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        f64::from(pixels_per_point)
    } else {
        1.0
    };
    let left = rect.x0 / scale;
    let top = rect.y0 / scale;
    let width = ((rect.x1 - rect.x0) / scale).max(1.0);
    let height = ((rect.y1 - rect.y0) / scale).max(1.0);
    Some([left, top, width, height])
}

#[cfg(any(target_arch = "wasm32", test))]
fn project_node(
    node_id: NodeId,
    node: &Node,
    update: &egui::accesskit::TreeUpdate,
    pixels_per_point: f32,
) -> Option<MirroredControlSpec> {
    let (tag, input_type, aria_role) = map_role_to_html(node.role())?;
    let label = super::tree_adapter::accessible_name(node, update);

    let focusable = node.supports_action(Action::Focus);
    let interactive =
        focusable || node.supports_action(Action::Click) || node.supports_action(Action::SetValue);

    if label.is_empty() && !interactive {
        return None;
    }

    let checked = node.toggled().map(|t| matches!(t, Toggled::True));
    Some(MirroredControlSpec {
        node_id,
        tag,
        input_type,
        aria_role,
        label,
        value: node.value().map(ToOwned::to_owned),
        numeric_value: node.numeric_value(),
        min_value: node.min_numeric_value(),
        max_value: node.max_numeric_value(),
        checked,
        expanded: node.is_expanded(),
        disabled: node.is_disabled(),
        focusable,
        bounds_css: project_bounds_css(node, pixels_per_point),
    })
}

/// Projects active interactive and semantic `AccessKit` nodes into DOM overlay specs.
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub fn project_accesskit_update(
    update: &egui::accesskit::TreeUpdate,
    pixels_per_point: f32,
) -> Vec<MirroredControlSpec> {
    let root_id = update.tree.as_ref().map_or_else(
        || egui::accesskit::NodeId(egui::accesskit_root_id().value()),
        |tree| tree.root,
    );
    let mut specs = Vec::new();
    for (node_id, node) in &update.nodes {
        if *node_id == root_id {
            continue;
        }
        if let Some(spec) = project_node(*node_id, node, update, pixels_per_point) {
            specs.push(spec);
        }
    }
    specs
}

/// `egui::Plugin` bridging `AccessKit` tree updates and queued DOM action requests.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Default)]
pub struct AccessKitDomOverlayPlugin {
    #[cfg(target_arch = "wasm32")]
    last_signature: u64,
}

#[cfg(any(target_arch = "wasm32", test))]
impl egui::Plugin for AccessKitDomOverlayPlugin {
    fn debug_name(&self) -> &'static str {
        "accesskit_dom_overlay"
    }

    fn input_hook(&mut self, _ctx: &egui::Context, input: &mut egui::RawInput) {
        for req in drain_accesskit_actions() {
            input.events.push(egui::Event::AccessKitActionRequest(req));
        }
    }

    fn output_hook(&mut self, _ctx: &egui::Context, output: &mut egui::FullOutput) {
        #[cfg(target_arch = "wasm32")]
        if let Some(update) = output.platform_output.accesskit_update.as_ref() {
            self.last_signature = super::dom_overlay_wasm::sync_dom_overlay(
                update,
                output.pixels_per_point,
                self.last_signature,
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = output;
    }
}

/// Enables `AccessKit` updates on `ctx` and installs [`AccessKitDomOverlayPlugin`] idempotently.
#[cfg(any(target_arch = "wasm32", test))]
pub fn install_accesskit_dom_overlay(ctx: &egui::Context) {
    ctx.enable_accesskit();
    #[cfg(target_arch = "wasm32")]
    super::dom_overlay_wasm::register_active_context(ctx);
    ctx.add_plugin(AccessKitDomOverlayPlugin::default());
}

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn wasm_install_accesskit_dom_overlay_enables_accesskit() {
        let ctx = egui::Context::default();
        install_accesskit_dom_overlay(&ctx);
        assert!(drain_accesskit_actions().is_empty());
    }
}
