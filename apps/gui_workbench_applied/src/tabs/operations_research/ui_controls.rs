#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::presets::{
    format_or_csv, PRESET_OR_INVENTORY, PRESET_OR_NETWORK, PRESET_OR_ROUTING, PRESET_OR_SCHEDULING,
};
use super::state::OrView;
use super::OrWorkbenchTool;
use crate::accessibility::{labeled_combo_box, AccessibleHoverText};
use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;
use eframe::egui;

impl OrWorkbenchTool {
    pub(super) fn show_controls_panel(&mut self, ui: &mut egui::Ui) {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Operations Research");
            ui.small("Parameters & Controls");
            ui.separator();

            let mut dirty = self.show_view_switcher(ui);
            ui.separator();
            dirty |= match self.state.view {
                OrView::Inventory => self.show_inventory_controls(ui),
                OrView::Network => self.show_network_controls(ui),
                OrView::Routing => self.show_routing_controls(ui),
                OrView::Scheduling => self.show_scheduling_controls(ui),
            };
            ui.separator();
            self.show_preset_and_actions(ui, &mut dirty);
            if dirty {
                self.recompute_active_view();
            }
            if self.state.view == OrView::Scheduling {
                ui.separator();
                self.show_active_task_inspector(ui);
            }
        });
        crate::accessibility::register_scroll_area_a11y(
            ui.ctx(),
            scroll.id,
            "Operations Research controls",
            true,
            false,
        );
    }

    fn show_view_switcher(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.strong("Model View");
        egui::Grid::new("or_view_switcher_grid")
            .num_columns(2)
            .spacing([6.0, 6.0])
            .show(ui, |ui| {
                for (idx, mode) in OrView::ALL.iter().copied().enumerate() {
                    let resp = ui
                        .selectable_value(&mut self.state.view, mode, mode.label())
                        .accessible_hover_text("Switch Operations Research model view");
                    changed |= resp.changed();
                    if idx % 2 == 1 {
                        ui.end_row();
                    }
                }
            });
        changed
    }

    fn show_inventory_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Inventory Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.demand_rate, 100.0..=10_000.0).text("Demand D"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.setup_cost, 5.0..=500.0).text("Setup K"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.holding_cost, 0.2..=25.0).text("Holding h"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.shortage_cost, 1.0..=100.0).text("Shortage p"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.lead_time, 1.0..=14.0).text("Lead Time L"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.service_level, 0.70..=0.995).text("Service α"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.ar1_rho, -0.5..=0.9).text("AR(1) ρ"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.mdp_max_inventory, 4..=16).text("MDP S_max"))
            .changed();
        c
    }

    fn show_network_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Network Parameters");
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.network_target_flow, 2.0..=26.0)
                    .text("Target Flow"),
            )
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.knapsack_capacity, 4..=30).text("Knapsack Cap"))
            .changed();
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.facility_opening_scale, 0.4..=3.0)
                    .text("Facility Open"),
            )
            .changed();
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.assignment_cost_scale, 0.4..=3.0)
                    .text("Assign Scale"),
            )
            .changed();
        c
    }

    fn show_routing_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Routing Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.routing_nodes, 4..=12).text("Nodes (≤20)"))
            .accessible_hover_text("Exact Held-Karp TSP supports up to HELD_KARP_MAX_NODES = 20")
            .changed();
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.vehicle_capacity, 12.0..=80.0)
                    .text("Vehicle Cap"),
            )
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.tw_slack, 10.0..=80.0).text("TW Slack"))
            .changed();
        c |= ui
            .add(egui::Slider::new(&mut self.state.routing_seed, 1..=200).text("Layout Seed"))
            .changed();
        c
    }

    fn show_scheduling_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let mut c = false;
        ui.strong("Scheduling Parameters");
        c |= ui
            .add(egui::Slider::new(&mut self.state.job_count, 3..=12).text("Job Count"))
            .changed();
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.resource_capacity, 1..=10)
                    .text("Resource Capacity"),
            )
            .changed();
        c |= ui
            .add(
                egui::Slider::new(&mut self.state.duration_scale, 0.5..=2.5).text("Duration Scale"),
            )
            .changed();
        c
    }

    fn show_preset_and_actions(&mut self, ui: &mut egui::Ui, dirty: &mut bool) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        let presets = [
            ("Critical Path Construction Schedule", PRESET_OR_SCHEDULING),
            ("Inventory EOQ & (s,S) MDP", PRESET_OR_INVENTORY),
            ("Network Flow & Facility Location", PRESET_OR_NETWORK),
            ("Vehicle Routing (TSP/CVRP/VRPTW)", PRESET_OR_ROUTING),
        ];
        let current_label = match self.state.view {
            OrView::Scheduling => presets[0].0,
            OrView::Inventory => presets[1].0,
            OrView::Network => presets[2].0,
            OrView::Routing => presets[3].0,
        };
        labeled_combo_box(
            ui,
            "Preset",
            egui::ComboBox::from_id_salt("or_preset_combo").selected_text(current_label),
            |ui| {
                for (name, json) in presets {
                    if ui.selectable_label(current_label == name, name).clicked() {
                        if let Err(err) = self.import_preset_json(json) {
                            self.status_msg = Some((String::from(err), true));
                        } else {
                            self.status_msg = Some((format!("Loaded preset: {name}"), false));
                        }
                    }
                }
            },
        );
        ui.add_space(4.0);
        if ui.button("Solve & Update").clicked() {
            *dirty = true;
            self.status_msg = Some(("Solved with reused OrScratch arena".into(), false));
        }
        if ui.button("Export CSV").clicked() {
            let csv = format_or_csv(
                &self.state,
                self.inventory_cache.as_ref(),
                self.network_cache.as_ref(),
                self.routing_cache.as_ref(),
                self.scheduling_cache.as_ref(),
            );
            ui.ctx().copy_text(csv);
            self.status_msg = Some(("Copied OR summary CSV to clipboard".into(), false));
        }
        if let Some((ref msg, is_err)) = self.status_msg {
            ui.colored_label(if is_err { palette.error } else { palette.info }, msg);
        }
    }

    fn show_active_task_inspector(&self, ui: &mut egui::Ui) {
        ui.strong("Active Selection");
        if let Some(sched) = self.scheduling_cache.as_ref() {
            if let Some(task) = sched
                .tasks
                .get(self.state.selected_task)
                .or_else(|| sched.tasks.first())
            {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.label(format!("Task: {}", task.name));
                    ui.label(format!("Window: {:.1} - {:.1} d", task.es, task.ef));
                    let tag = if task.is_critical { " (Critical)" } else { "" };
                    ui.label(format!("Slack: {:.1} d{tag}", task.slack));
                });
            }
        }
    }
}

// [cite:or]
