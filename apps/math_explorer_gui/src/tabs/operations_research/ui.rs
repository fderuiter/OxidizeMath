#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::OrView;
use super::OrWorkbenchTool;
use crate::app::SemanticPalette;
use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Line, LineStyle, Plot, PlotPoints, Points, Polygon};

impl OrWorkbenchTool {
    pub(super) fn show_main_workbench(&mut self, ui: &mut egui::Ui) {
        let scroll = egui::ScrollArea::vertical().show(ui, |ui| match self.state.view {
            OrView::Inventory => self.show_inventory_view(ui),
            OrView::Network => self.show_network_view(ui),
            OrView::Routing => self.show_routing_view(ui),
            OrView::Scheduling => self.show_scheduling_view(ui),
        });
        crate::accessibility::register_scroll_area_a11y(
            ui.ctx(),
            scroll.id,
            "Operations Research viewport",
            true,
            false,
        );
    }

    fn show_or_kpis(ui: &mut egui::Ui, items: &[(&str, String)]) {
        ui.horizontal_wrapped(|ui| {
            for (label, value) in items {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.vertical(|ui| {
                        ui.small(*label);
                        ui.strong(value);
                    });
                });
            }
        });
    }

    fn show_inventory_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Inventory Control: EOQ, (Q, R), Wagner-Whitin & (s, S) MDP");
        let Some(cache) = self.inventory_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let ss_lbl = match (cache.ss_reorder_s, cache.ss_order_up_to) {
            (Some(s), Some(big_s)) => format!("s={s}, S={big_s}"),
            _ => "No-Order".into(),
        };
        Self::show_or_kpis(
            ui,
            &[
                ("EOQ Q*", format!("{:.1} units", cache.eoq_q)),
                (
                    "Reorder Point R",
                    format!(
                        "{:.1} (SS {:.1})",
                        cache.qr_reorder_point, cache.qr_safety_stock
                    ),
                ),
                ("Wagner-Whitin Cost", format!("${:.1}", cache.ww_total_cost)),
                ("MDP (s, S)", ss_lbl),
                (
                    "Newsvendor Q*",
                    format!(
                        "{:.1} (α={:.2})",
                        cache.newsvendor_q, cache.newsvendor_fractile
                    ),
                ),
                ("Bullwhip Ratio", format!("{:.2}x", cache.bullwhip_ratio)),
            ],
        );
        ui.add_space(6.0);
        Plot::new("or_inventory_eoq_plot")
            .height(280.0)
            .legend(Legend::default())
            .x_axis_label("Order Quantity Q")
            .y_axis_label("Annual Cost ($)")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "EOQ Total Cost Curve",
                        PlotPoints::from(cache.eoq_curve.clone()),
                    )
                    .color(palette.series_color(0))
                    .width(2.2_f32),
                );
                plot_ui.points(
                    Points::new("EOQ Optimum (Q*, TC*)", vec![[cache.eoq_q, cache.eoq_cost]])
                        .color(palette.series_color(1))
                        .radius(5.0_f32),
                );
            });
    }

    fn show_network_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Network Optimization: Flow, Assignment, Knapsack & Facility Location");
        let Some(cache) = self.network_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let open_count = cache.facility_open.iter().filter(|&&o| o).count();
        Self::show_or_kpis(
            ui,
            &[
                (
                    "Min-Cost Flow",
                    format!(
                        "{:.1} units (${:.1})",
                        cache.mcf_total_flow, cache.mcf_total_cost
                    ),
                ),
                ("Hungarian Cost", format!("${:.1}", cache.hungarian_cost)),
                (
                    "Knapsack Value",
                    format!(
                        "${:.1} (wt {})",
                        cache.knapsack_value, cache.knapsack_weight
                    ),
                ),
                (
                    "Facility Cost",
                    format!("${:.1} ({open_count} open)", cache.facility_cost),
                ),
            ],
        );
        ui.add_space(6.0);
        let bars: Vec<Bar> = cache
            .flow_bars
            .iter()
            .map(|&[x, y]| Bar::new(x, y).width(0.55).fill(palette.series_color(0)))
            .collect();
        Plot::new("or_network_flow_plot")
            .height(240.0)
            .legend(Legend::default())
            .x_axis_label("Network Arc Index")
            .y_axis_label("Routed Flow")
            .show(ui, |plot_ui| {
                plot_ui.bar_chart(BarChart::new("Min-Cost Arc Flows", bars));
            });
        ui.add_space(6.0);
        Self::show_network_arc_table(ui, &cache.mcf_arc_flows);
    }

    fn show_network_arc_table(ui: &mut egui::Ui, arcs: &[(usize, usize, f64, f64, f64)]) {
        egui::Grid::new("or_network_arc_table")
            .striped(true)
            .show(ui, |ui| {
                ui.strong("Arc");
                ui.strong("Flow / Cap");
                ui.strong("Unit Cost");
                ui.end_row();
                for &(u, v, flow, cap, cost) in arcs {
                    ui.label(format!("{u} -> {v}"));
                    ui.label(format!("{flow:.1} / {cap:.1}"));
                    ui.label(format!("${cost:.2}"));
                    ui.end_row();
                }
            });
    }

    fn show_routing_view(&self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Vehicle Routing: Held-Karp TSP, 2-Opt, CVRP & Solomon VRPTW");
        let Some(cache) = self.routing_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_or_kpis(
            ui,
            &[
                ("Held-Karp TSP", format!("{:.2}", cache.tsp_cost)),
                ("2-Opt Heuristic", format!("{:.2}", cache.two_opt_cost)),
                (
                    "CVRP Savings",
                    format!(
                        "{:.2} ({} routes)",
                        cache.cvrp_cost,
                        cache.cvrp_routes.len()
                    ),
                ),
                (
                    "Solomon VRPTW",
                    format!(
                        "{:.2} ({} routes)",
                        cache.vrptw_cost,
                        cache.vrptw_routes.len()
                    ),
                ),
            ],
        );
        ui.add_space(6.0);
        Self::show_routing_map_plot(ui, &palette, cache);
    }

    fn show_routing_map_plot(
        ui: &mut egui::Ui,
        palette: &SemanticPalette,
        cache: &super::engine_route_sched::RoutingCache,
    ) {
        Plot::new("or_routing_map_plot")
            .height(300.0)
            .data_aspect(1.0)
            .legend(Legend::default())
            .x_axis_label("X Coordinate")
            .y_axis_label("Y Coordinate")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Exact Held-Karp TSP",
                        PlotPoints::from(cache.tsp_polyline.clone()),
                    )
                    .color(palette.series_color(0))
                    .style(LineStyle::Dashed { length: 6.0 })
                    .width(1.8_f32),
                );
                for (idx, poly) in cache.cvrp_polylines.iter().enumerate() {
                    plot_ui.line(
                        Line::new(
                            format!("CVRP Route {}", idx + 1),
                            PlotPoints::from(poly.clone()),
                        )
                        .color(palette.series_color((idx + 1) % 6))
                        .width(2.2_f32),
                    );
                }
                plot_ui.points(
                    Points::new("Customers", cache.coords.clone())
                        .color(palette.series_color(2))
                        .radius(4.5_f32),
                );
            });
    }

    fn show_scheduling_view(&mut self, ui: &mut egui::Ui) {
        let palette = SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Critical Path & Project Scheduling");
        let Some(cache) = self.scheduling_cache.as_ref() else {
            return;
        };
        if let Some(ref err) = cache.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let n_tasks = cache.tasks.len();
        Self::show_or_kpis(
            ui,
            &[
                ("Makespan", format!("{:.1} days", cache.cpm_makespan)),
                (
                    "Critical Tasks",
                    format!("{} of {n_tasks}", cache.critical_count),
                ),
                ("Max Slack", format!("{:.1} days", cache.max_slack)),
                (
                    "Johnson Flow-Shop",
                    format!("{:.1} d", cache.johnson_makespan),
                ),
                ("Job-Shop Cmax", format!("{:.1} d", cache.job_shop_makespan)),
                ("RCPSP Makespan", format!("{} d", cache.rcpsp_makespan)),
            ],
        );
        ui.add_space(6.0);
        self.render_gantt_plot(ui, &palette);
        ui.add_space(6.0);
        self.render_schedule_table(ui);
    }

    fn render_gantt_plot(&self, ui: &mut egui::Ui, palette: &SemanticPalette) {
        let Some(cache) = self.scheduling_cache.as_ref() else {
            return;
        };
        let n = cache.tasks.len();
        Plot::new("or_scheduling_gantt_plot")
            .height(270.0)
            .legend(Legend::default())
            .x_axis_label("Time (days)")
            .y_axis_label("Task Index")
            .show(ui, |plot_ui| {
                for (i, t) in cache.tasks.iter().enumerate() {
                    let y = (n - i) as f64;
                    let half = 0.28;
                    let rect = vec![
                        [t.es, y - half],
                        [t.ef, y - half],
                        [t.ef, y + half],
                        [t.es, y + half],
                    ];
                    let color = if t.is_critical {
                        palette.series_color(0)
                    } else {
                        palette.series_color(2)
                    };
                    let label = if t.is_critical {
                        "Critical Path"
                    } else {
                        "Non-Critical Task"
                    };
                    plot_ui.polygon(
                        Polygon::new(label, PlotPoints::from(rect))
                            .fill_color(color)
                            .width(1.5_f32),
                    );
                    if t.slack > 1e-6 {
                        let slack_rect = vec![
                            [t.ef, y - half],
                            [t.lf, y - half],
                            [t.lf, y + half],
                            [t.ef, y + half],
                        ];
                        plot_ui.polygon(
                            Polygon::new("Slack Interval", PlotPoints::from(slack_rect))
                                .fill_color(palette.muted_text)
                                .width(1.0_f32),
                        );
                    }
                }
            });
    }

    fn render_schedule_table(&mut self, ui: &mut egui::Ui) {
        let Some(cache) = self.scheduling_cache.as_ref() else {
            return;
        };
        egui::Grid::new("or_schedule_table")
            .striped(true)
            .show(ui, |ui| {
                ui.strong("Task");
                ui.strong("Dur");
                ui.strong("ES–EF");
                ui.strong("Slack");
                ui.strong("RCPSP Start");
                ui.end_row();
                for (i, t) in cache.tasks.iter().enumerate() {
                    if ui
                        .selectable_label(self.state.selected_task == i, &t.name)
                        .clicked()
                    {
                        self.state.selected_task = i;
                    }
                    ui.label(format!("{:.1}d", t.duration));
                    ui.label(format!("{:.1}–{:.1}", t.es, t.ef));
                    ui.label(if t.is_critical {
                        "0.0 (Crit)".into()
                    } else {
                        format!("+{:.1}d", t.slack)
                    });
                    ui.label(format!("{}d", t.rcpsp_start));
                    ui.end_row();
                }
            });
    }
}

// [cite:or]
