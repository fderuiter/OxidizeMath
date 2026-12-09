#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::state::ActuarialView;
use super::ActuarialWorkbenchTool;
use crate::accessibility::{
    paint_canvas_focus_ring, register_canvas_accessibility, CanvasSemanticRole,
};
use eframe::egui;
use egui_plot::{Legend, Line, LineStyle, Plot};

impl ActuarialWorkbenchTool {
    pub(super) fn show_main_workbench(&self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| match self.state.view {
            ActuarialView::LifeAndThiele => self.show_life_view(ui),
            ActuarialView::PanjerAndRuin => self.show_ruin_view(ui),
            ActuarialView::ChainLadderCredibility => self.show_reserving_view(ui),
            ActuarialView::GpdAndTailCopulas => self.show_evt_view(ui),
        });
    }

    fn show_kpi_strip(ui: &mut egui::Ui, items: &[(&str, String)]) {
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

    fn show_labeled_plot<'a>(
        ui: &mut egui::Ui,
        id: &str,
        height: f32,
        axes: (&str, &str),
        a11y: (&str, &str),
        add_series: impl FnOnce(&mut egui_plot::PlotUi<'a>),
    ) {
        let resp = Plot::new(id)
            .height(height)
            .legend(Legend::default())
            .x_axis_label(axes.0)
            .y_axis_label(axes.1)
            .show(ui, add_series);
        register_canvas_accessibility(
            ui,
            &resp.response,
            CanvasSemanticRole::GraphicsDocument,
            a11y.0,
            Some(a11y.1),
        );
        paint_canvas_focus_ring(ui, &resp.response);
    }

    fn show_life_view(&self, ui: &mut egui::Ui) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Life Contingencies & Continuous Thiele Reserve Trajectory");
        if let Some(ref err) = self.cache.life.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_kpi_strip(
            ui,
            &[
                ("Whole-Life NSP A_x", format!("${:.2}", self.cache.life.a_x)),
                (
                    &format!("Discrete {}V{}", self.state.duration, self.state.issue_age),
                    format!("${:.2}", self.cache.life.discrete_reserve_t),
                ),
                (
                    &format!("Thiele {}V̄{}", self.state.duration, self.state.issue_age),
                    format!("${:.2}", self.cache.life.thiele_reserve_t),
                ),
                (
                    "Annual Net Premium",
                    format!("${:.2}", self.cache.life.annual_premium),
                ),
            ],
        );
        ui.add_space(6.0);
        let summary = format!(
            "NSP ${:.2}, Discrete ${:.2}, Thiele ${:.2}",
            self.cache.life.a_x,
            self.cache.life.discrete_reserve_t,
            self.cache.life.thiele_reserve_t
        );
        Self::show_labeled_plot(
            ui,
            "act_life_plot",
            310.0,
            ("Policy Duration t (years)", "Prospective Reserve V(t) ($)"),
            (
                "Life Contingencies and Thiele Reserve Trajectory Plot",
                &summary,
            ),
            |plot_ui| {
                plot_ui.line(
                    Line::new(
                        "Thiele Continuous RK4 V(t)",
                        &self.cache.life.thiele_curve[..],
                    )
                    .color(palette.series_color(0))
                    .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new(
                        "Discrete Prospective tVx",
                        &self.cache.life.discrete_curve[..],
                    )
                    .color(palette.series_color(1))
                    .style(LineStyle::Dashed { length: 6.0 })
                    .width(2.0_f32),
                );
            },
        );
    }

    fn show_ruin_view(&self, ui: &mut egui::Ui) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Pollaczek-Khinchine Heavy-Tailed Ruin & Panjer Aggregate Loss");
        let r = &self.cache.ruin;
        if let Some(ref err) = r.error {
            ui.colored_label(palette.error, err);
            return;
        }
        Self::show_kpi_strip(
            ui,
            &[
                (
                    "Pareto Ruin ψ(u)",
                    format!("{:.4}%", r.pareto_ruin_at_u * 100.0),
                ),
                ("Exponential Ruin ψ(u)", format!("{:.4e}", r.exp_ruin_at_u)),
                ("XL Expected Loss", format!("{:.4}", r.xl_expected_loss)),
                ("Stop-Loss Premium", format!("{:.4}", r.stop_loss_premium)),
            ],
        );
        ui.add_space(6.0);
        let summary = format!(
            "Pareto ruin {:.4}%, Exponential ruin {:.4e}",
            r.pareto_ruin_at_u * 100.0,
            r.exp_ruin_at_u
        );
        Self::show_labeled_plot(
            ui,
            "act_ruin_plot",
            310.0,
            (
                "Initial Surplus u",
                "Infinite-Horizon Ruin Probability ψ(u)",
            ),
            (
                "Pollaczek-Khinchine Heavy-Tailed vs Exponential Ruin Probability Plot",
                &summary,
            ),
            |plot_ui| {
                plot_ui.line(
                    Line::new("Pareto Heavy-Tail ψ(u)", &r.pareto_ruin_curve[..])
                        .color(palette.series_color(1))
                        .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new("Exponential Light-Tail ψ(u)", &r.exp_ruin_curve[..])
                        .color(palette.series_color(0))
                        .style(LineStyle::Dashed { length: 6.0 })
                        .width(2.0_f32),
                );
            },
        );
    }

    fn show_reserving_view(&self, ui: &mut egui::Ui) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Mack (1993) Chain-Ladder IBNR & Bühlmann-Straub Credibility");
        if let Some(ref err) = self.cache.reserving.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let r = &self.cache.reserving;
        Self::show_kpi_strip(
            ui,
            &[
                ("Total Paid", format!("${:.2}", r.total_paid)),
                ("Chain-Ladder IBNR", format!("${:.2}", r.total_ibnr)),
                ("Projected Ultimate", format!("${:.2}", r.total_ultimate)),
                ("Mack Reserve SE", format!("${:.2}", r.total_se)),
                (
                    "Bühlmann-Straub Prem",
                    format!("${:.2} (Z={:.3})", r.credibility_premium, r.credibility_z),
                ),
            ],
        );
        ui.add_space(6.0);
        let summary = format!(
            "Paid ${:.2}, IBNR ${:.2}, Mack SE ${:.2}",
            r.total_paid, r.total_ibnr, r.total_se
        );
        Self::show_labeled_plot(
            ui,
            "act_reserving_plot",
            290.0,
            ("Accident Year", "Loss Reserve ($)"),
            (
                "Mack Chain-Ladder Paid Losses and Projected IBNR Plot",
                &summary,
            ),
            |plot_ui| {
                plot_ui.line(
                    Line::new("Latest Paid Diagonal", &r.paid_bars[..])
                        .color(palette.series_color(0))
                        .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new("Projected IBNR", &r.ibnr_bars[..])
                        .color(palette.series_color(2))
                        .width(2.2_f32),
                );
            },
        );
    }

    fn show_evt_view(&self, ui: &mut egui::Ui) {
        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
        ui.heading("Solvency II GPD Capital (SCR / PML) & Tail-Dependent Copulas");
        if let Some(ref err) = self.cache.evt.error {
            ui.colored_label(palette.error, err);
            return;
        }
        let e = &self.cache.evt;
        Self::show_kpi_strip(
            ui,
            &[
                ("99.5% SCR", format!("${:.2}M", e.scr_995)),
                ("99.6% PML", format!("${:.2}M", e.pml_996)),
                ("99.5% ES", format!("${:.2}M", e.es_995)),
                (
                    "Clayton Crash",
                    format!("{:.2e} ({:.2}x)", e.p_clayton, e.clayton_amp),
                ),
                (
                    "Student-t Crash",
                    format!("{:.2e} ({:.2}x)", e.p_student_t, e.student_t_amp),
                ),
            ],
        );
        ui.add_space(6.0);
        let summary = format!(
            "99.5% SCR ${:.2}M, 99.6% PML ${:.2}M, Clayton {:.2}x",
            e.scr_995, e.pml_996, e.clayton_amp
        );
        Self::show_labeled_plot(
            ui,
            "act_evt_plot",
            300.0,
            (
                "Linear Equicorrelation ρ",
                "Joint Tail Crash Probability P(U₁≤q,...,U_d≤q)",
            ),
            (
                "Solvency II Tail Copula Joint Crash Probability Plot",
                &summary,
            ),
            |plot_ui| {
                plot_ui.line(
                    Line::new("Clayton (Lower Tail λ_L)", &e.clayton_curve[..])
                        .color(palette.series_color(1))
                        .width(2.2_f32),
                );
                plot_ui.line(
                    Line::new("Student-t (Elliptical Tail)", &e.student_t_curve[..])
                        .color(palette.series_color(2))
                        .width(2.0_f32),
                );
                plot_ui.line(
                    Line::new("Gaussian (Zero Tail λ=0)", &e.gaussian_curve[..])
                        .color(palette.series_color(0))
                        .style(LineStyle::Dashed { length: 6.0 })
                        .width(2.0_f32),
                );
            },
        );
    }
}
