//! Incremental `accesskit_consumer` tree diffing and Shadow DOM patch/action translation.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use accesskit_consumer::{NodeRef, Tree, TreeChangeHandler};
use eframe::egui::accesskit::{
    Action, ActionData, ActionRequest, Live, Node, NodeId, Orientation, Rect, Role, Toggled,
    TreeId, TreeUpdate,
};

/// Semantic HTML tag and optional explicit ARIA role for an `AccessKit` node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DomRoleMapping {
    /// HTML element tag name (e.g., `"button"`, `"input"`, `"div"`).
    pub tag: &'static str,
    /// Optional `<input type="...">` attribute when `tag == "input"`.
    pub input_type: Option<&'static str>,
    /// Optional explicit WAI-ARIA `role` attribute.
    pub aria_role: Option<&'static str>,
}

/// Snapshot of attributes projected onto a Shadow DOM element for an `AccessKit` node.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedNode {
    /// Stable `AccessKit` node identifier.
    pub id: NodeId,
    /// Parent `AccessKit` node identifier, if not root.
    pub parent_id: Option<NodeId>,
    /// Ordered child node identifiers.
    pub child_ids: Vec<NodeId>,
    /// Mapped HTML tag and ARIA role.
    pub mapping: DomRoleMapping,
    /// Accessible label (`aria-label` or button text).
    pub label: String,
    /// Current text value (`value` or `aria-valuetext`).
    pub value: Option<String>,
    /// Numeric value for sliders/spinbuttons/progressbars.
    pub numeric_value: Option<f64>,
    /// Minimum numeric value.
    pub min_numeric_value: Option<f64>,
    /// Maximum numeric value.
    pub max_numeric_value: Option<f64>,
    /// Step size for numeric controls.
    pub numeric_value_step: Option<f64>,
    /// Toggle/checked state (`"true"`, `"false"`, `"mixed"`).
    pub checked: Option<&'static str>,
    /// Selected state for tabs/options (`aria-selected`).
    pub selected: Option<bool>,
    /// Orientation for splitters/tablists/sliders (`"horizontal"` or `"vertical"`).
    pub orientation: Option<&'static str>,
    /// Expanded state for disclosure/menu controls.
    pub expanded: Option<bool>,
    /// Whether the node is disabled.
    pub disabled: bool,
    /// Whether the node is hidden from assistive technology.
    pub hidden: bool,
    /// Whether the node accepts keyboard focus (`Action::Focus`).
    pub focusable: bool,
    /// Live-region politeness (`"polite"` or `"assertive"`).
    pub aria_live: Option<&'static str>,
    /// Whether the live region is atomic (`aria-atomic="true"`).
    pub aria_atomic: bool,
    /// Bounding rectangle in logical points, if present.
    pub bounds: Option<Rect>,
}

/// Incremental mutation to apply to the Shadow DOM mirror tree.
#[derive(Debug, Clone, PartialEq)]
pub enum DomPatch {
    /// Insert a newly created node into the Shadow DOM.
    Create(ProjectedNode),
    /// Update attributes/children of an existing Shadow DOM node.
    Update(ProjectedNode),
    /// Remove a deleted node from the Shadow DOM.
    Remove(NodeId),
    /// Synchronize active focus to the given `AccessKit` node (if any) and announce label.
    SetFocus {
        /// Newly focused node identifier.
        node_id: Option<NodeId>,
        /// Spoken description for opt-in voice readout.
        spoken_label: Option<String>,
    },
}

/// Assistive event raised by a Shadow DOM control.
#[derive(Debug, Clone, PartialEq)]
pub enum ShadowDomEvent {
    /// Control received assistive/keyboard focus.
    Focus(NodeId),
    /// Control was activated/clicked.
    Click(NodeId),
    /// Range/slider incremented by one step.
    Increment(NodeId),
    /// Range/slider decremented by one step.
    Decrement(NodeId),
    /// Numeric value changed directly on an `<input type="range">`.
    SetNumericValue(NodeId, f64),
    /// Text value changed directly on a text input.
    SetTextValue(NodeId, String),
}

/// Translates a [`ShadowDomEvent`] into an `egui::accesskit::ActionRequest`.
#[must_use]
pub fn translate_shadow_event(event: ShadowDomEvent) -> ActionRequest {
    let (action, target_node, data) = match event {
        ShadowDomEvent::Focus(target) => (Action::Focus, target, None),
        ShadowDomEvent::Click(target) => (Action::Click, target, None),
        ShadowDomEvent::Increment(target) => (Action::Increment, target, None),
        ShadowDomEvent::Decrement(target) => (Action::Decrement, target, None),
        ShadowDomEvent::SetNumericValue(target, val) => (
            Action::SetValue,
            target,
            Some(ActionData::NumericValue(val)),
        ),
        ShadowDomEvent::SetTextValue(target, val) => (
            Action::SetValue,
            target,
            Some(ActionData::Value(val.into_boxed_str())),
        ),
    };
    root_tree_request(action, target_node, data)
}

/// Builds an [`ActionRequest`] addressed to a node of `egui`'s root accessibility tree.
#[must_use]
pub(crate) const fn root_tree_request(
    action: Action,
    target_node: NodeId,
    data: Option<ActionData>,
) -> ActionRequest {
    ActionRequest {
        action,
        target_tree: TreeId::ROOT,
        target_node,
        data,
    }
}

/// Resolves a node's name from its own label, then its `labelled_by` targets, then its value.
///
/// `egui` names sliders and other controls beside a visible label through `labelled_by` only.
#[must_use]
pub fn accessible_name(node: &Node, update: &TreeUpdate) -> String {
    let non_empty = |text: Option<&str>| {
        text.map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let linked = || {
        node.labelled_by().iter().find_map(|target| {
            let (_, target) = update.nodes.iter().find(|(id, _)| id == target)?;
            non_empty(target.label()).or_else(|| non_empty(target.value()))
        })
    };
    non_empty(node.label())
        .or_else(linked)
        .or_else(|| non_empty(node.value()))
        .unwrap_or_default()
}

const fn dom_map(
    tag: &'static str,
    input_type: Option<&'static str>,
    aria_role: Option<&'static str>,
) -> DomRoleMapping {
    DomRoleMapping {
        tag,
        input_type,
        aria_role,
    }
}

/// Maps an `AccessKit` [`Role`] to its semantic HTML tag and WAI-ARIA role.
#[must_use]
pub const fn map_role_to_dom(role: Role) -> DomRoleMapping {
    match role {
        Role::Button | Role::DefaultButton | Role::DisclosureTriangle => {
            dom_map("button", None, None)
        }
        Role::CheckBox => dom_map("input", Some("checkbox"), None),
        Role::Switch => dom_map("input", Some("checkbox"), Some("switch")),
        Role::RadioButton => dom_map("input", Some("radio"), None),
        Role::Slider => dom_map("input", Some("range"), None),
        Role::SpinButton => dom_map("div", None, Some("spinbutton")),
        Role::TextInput | Role::SearchInput | Role::PasswordInput => {
            dom_map("input", Some("text"), None)
        }
        Role::MultilineTextInput => dom_map("textarea", None, None),
        Role::Link => dom_map("a", None, Some("link")),
        Role::Heading => dom_map("div", None, Some("heading")),
        Role::Status => dom_map("div", None, Some("status")),
        Role::Alert => dom_map("div", None, Some("alert")),
        Role::Dialog | Role::AlertDialog => dom_map("div", None, Some("dialog")),
        Role::GraphicsDocument => dom_map("div", None, Some("graphics-document")),
        Role::Application => dom_map("div", None, Some("application")),
        Role::Image => dom_map("div", None, Some("img")),
        Role::Region => dom_map("section", None, Some("region")),
        Role::Tab => dom_map("button", None, Some("tab")),
        Role::TabList => dom_map("div", None, Some("tablist")),
        Role::TabPanel => dom_map("div", None, Some("tabpanel")),
        Role::ListBox => dom_map("div", None, Some("listbox")),
        Role::ListBoxOption => dom_map("div", None, Some("option")),
        Role::ScrollBar => dom_map("div", None, Some("scrollbar")),
        Role::Table | Role::Grid => dom_map("div", None, Some("table")),
        Role::Row => dom_map("div", None, Some("row")),
        Role::Cell => dom_map("div", None, Some("cell")),
        Role::ColumnHeader => dom_map("div", None, Some("columnheader")),
        Role::RowHeader => dom_map("div", None, Some("rowheader")),
        Role::ComboBox => dom_map("div", None, Some("combobox")),
        Role::Menu => dom_map("div", None, Some("menu")),
        Role::MenuItem | Role::MenuItemCheckBox | Role::MenuItemRadio => {
            dom_map("button", None, Some("menuitem"))
        }
        Role::Meter => dom_map("div", None, Some("meter")),
        Role::ProgressIndicator => dom_map("div", None, Some("progressbar")),
        Role::Splitter => dom_map("div", None, Some("separator")),
        Role::Label | Role::Paragraph | Role::TextRun => dom_map("span", None, None),
        _ => dom_map("div", None, None),
    }
}

fn project_node(node: &NodeRef) -> ProjectedNode {
    let data = node.data();
    let label = data
        .label()
        .map(ToOwned::to_owned)
        .or_else(|| node.label())
        .unwrap_or_default();
    let checked = data.toggled().map(|t| match t {
        Toggled::False => "false",
        Toggled::True => "true",
        Toggled::Mixed => "mixed",
    });
    let aria_live = data.live().and_then(|live| match live {
        Live::Polite => Some("polite"),
        Live::Assertive => Some("assertive"),
        Live::Off => None,
    });
    let orientation = data.orientation().map(|o| match o {
        Orientation::Horizontal => "horizontal",
        Orientation::Vertical => "vertical",
    });
    ProjectedNode {
        id: node.locate().0,
        parent_id: node.parent().map(|parent| parent.locate().0),
        child_ids: data.children().to_vec(),
        mapping: map_role_to_dom(node.role()),
        label,
        value: data.value().map(ToOwned::to_owned),
        numeric_value: data.numeric_value(),
        min_numeric_value: data.min_numeric_value(),
        max_numeric_value: data.max_numeric_value(),
        numeric_value_step: data.numeric_value_step(),
        checked,
        selected: data.is_selected(),
        orientation,
        expanded: data.is_expanded(),
        disabled: node.is_disabled(),
        hidden: node.is_hidden(),
        focusable: data.supports_action(Action::Focus),
        aria_live,
        aria_atomic: data.is_live_atomic(),
        bounds: data.bounds(),
    }
}

fn spoken_summary(node: &NodeRef) -> Option<String> {
    let data = node.data();
    let label = data
        .label()
        .map(ToOwned::to_owned)
        .or_else(|| node.label())
        .unwrap_or_default();
    let val = data.value().unwrap_or_default();
    let combined = match (label.trim().is_empty(), val.trim().is_empty()) {
        (false, false) if label != val => format!("{label}, {val}"),
        (false, _) => label,
        (true, false) => val.to_owned(),
        (true, true) => return None,
    };
    Some(combined)
}

struct PatchCollector {
    patches: Vec<DomPatch>,
}

impl TreeChangeHandler for PatchCollector {
    fn node_added(&mut self, node: &NodeRef) {
        self.patches.push(DomPatch::Create(project_node(node)));
    }

    fn node_updated(&mut self, _old_node: &NodeRef, new_node: &NodeRef) {
        self.patches.push(DomPatch::Update(project_node(new_node)));
    }

    fn focus_moved(&mut self, _old_node: Option<&NodeRef>, new_node: Option<&NodeRef>) {
        self.patches.push(DomPatch::SetFocus {
            node_id: new_node.map(|node| node.locate().0),
            spoken_label: new_node.and_then(spoken_summary),
        });
    }

    fn node_removed(&mut self, node: &NodeRef) {
        self.patches.push(DomPatch::Remove(node.locate().0));
    }
}

/// Stateful incremental `accesskit_consumer::Tree` adapter emitting [`DomPatch`] diffs.
#[derive(Default)]
pub struct AccessKitTreeAdapter {
    tree: Option<Tree>,
    is_host_focused: bool,
}

impl AccessKitTreeAdapter {
    /// Creates an empty adapter awaiting its first `AccessKit` `TreeUpdate`.
    #[must_use]
    pub fn new(is_host_focused: bool) -> Self {
        Self {
            tree: None,
            is_host_focused,
        }
    }

    /// Updates host focus state and emits focus patches if a tree is active.
    pub fn set_host_focused(&mut self, focused: bool) -> Vec<DomPatch> {
        self.is_host_focused = focused;
        let Some(tree) = self.tree.as_mut() else {
            return Vec::new();
        };
        let mut collector = PatchCollector {
            patches: Vec::new(),
        };
        tree.update_host_focus_state_and_process_changes(focused, &mut collector);
        collector.patches
    }

    /// Consumes a post-pass `AccessKit` `TreeUpdate` and returns incremental [`DomPatch`] diffs.
    pub fn process_update(&mut self, update: TreeUpdate) -> Vec<DomPatch> {
        if let Some(tree) = self.tree.as_mut() {
            let mut collector = PatchCollector {
                patches: Vec::new(),
            };
            tree.update_and_process_changes(update, &mut collector);
            return collector.patches;
        }

        if update.tree.is_none() {
            return Vec::new();
        }
        let tree = Tree::new(update, self.is_host_focused);
        let mut patches = Vec::new();
        let state = tree.state();
        collect_subtree(&state.root(), &mut patches);
        if let Some(focused) = state.focus() {
            patches.push(DomPatch::SetFocus {
                node_id: Some(focused.locate().0),
                spoken_label: spoken_summary(&focused),
            });
        }
        self.tree = Some(tree);
        patches
    }

    /// Returns the number of tracked nodes currently in the consumer tree.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.tree
            .as_ref()
            .map_or(0, |t| count_subtree(&t.state().root()))
    }
}

fn collect_subtree(node: &NodeRef, patches: &mut Vec<DomPatch>) {
    patches.push(DomPatch::Create(project_node(node)));
    for child in node.children() {
        collect_subtree(&child, patches);
    }
}

fn count_subtree(node: &NodeRef) -> usize {
    1 + node.children().map(|c| count_subtree(&c)).sum::<usize>()
}
