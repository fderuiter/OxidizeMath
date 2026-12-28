//! AccessKit background-node isolation while a [`super::ModalLifecycle`] dialog is active.

use std::collections::{HashMap, HashSet, VecDeque};

use egui::{Context, FullOutput, Id, Plugin, Ui, accesskit::NodeId};

use super::active_top_modal_layer;

#[derive(Default)]
struct ModalAccessKitIsolationPlugin {
    active_modal_id: Option<Id>,
}

impl Plugin for ModalAccessKitIsolationPlugin {
    fn debug_name(&self) -> &'static str {
        "egui_plot_modal_accesskit_isolation"
    }

    fn on_end_pass(&mut self, ui: &mut Ui) {
        self.active_modal_id = active_top_modal_layer(ui.ctx()).map(|layer| layer.id);
    }

    fn output_hook(&mut self, _ctx: &Context, output: &mut FullOutput) {
        let Some(modal_id) = self.active_modal_id else {
            return;
        };
        if let Some(ref mut update) = output.platform_output.accesskit_update {
            hide_background_accesskit_nodes(update, modal_id);
        }
    }
}

/// Ensures the idempotent AccessKit modal isolation plugin is registered on `ctx`.
pub(crate) fn ensure_modal_isolation_plugin(ctx: &Context) {
    ctx.add_plugin(ModalAccessKitIsolationPlugin::default());
}

fn collect_visible_subtree(
    children_map: &HashMap<NodeId, &[NodeId]>,
    seeds: impl IntoIterator<Item = NodeId>,
) -> HashSet<NodeId> {
    let mut visible = HashSet::new();
    let mut queue = VecDeque::new();
    for seed in seeds {
        if visible.insert(seed) {
            queue.push_back(seed);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(children) = children_map.get(&cur) {
            for &child in *children {
                if visible.insert(child) {
                    queue.push_back(child);
                }
            }
        }
    }
    visible
}

fn hide_background_accesskit_nodes(update: &mut egui::accesskit::TreeUpdate, modal_id: Id) {
    let root_id = NodeId::from(egui::accesskit_root_id().value());
    let modal_root = NodeId::from(modal_id.value());
    if !update.nodes.iter().any(|(id, _)| *id == modal_root) {
        return;
    }

    let mut seeds = vec![modal_root];
    for (id, node) in &update.nodes {
        if matches!(
            node.role(),
            egui::accesskit::Role::Status
                | egui::accesskit::Role::Alert
                | egui::accesskit::Role::Tooltip
        ) {
            seeds.push(*id);
        }
    }

    let visible = {
        let children_map: HashMap<_, _> = update
            .nodes
            .iter()
            .map(|(id, node)| (*id, node.children()))
            .collect();
        collect_visible_subtree(&children_map, seeds)
    };

    for (node_id, node) in &mut update.nodes {
        if *node_id != root_id && !visible.contains(node_id) {
            node.set_hidden();
            node.remove_action(egui::accesskit::Action::Focus);
        }
    }
}
