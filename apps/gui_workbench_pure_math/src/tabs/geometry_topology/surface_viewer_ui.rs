#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::{SurfaceType, SurfaceViewer};
use crate::framework::Plot3DViewport;
use crate::reflective_ui::AnimatedSlider;
use eframe::egui;

impl SurfaceViewer {
    pub(super) fn draw_side_panel(&mut self, parent_ui: &mut egui::Ui) {
        let panel_id = crate::framework::scoped_panel_id(parent_ui, "surface_viewer_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(parent_ui, |ui| {
            ui.heading("Surface Viewer");
            ui.separator();

            if let Some(summary) = self.live_stream_summary() {
                let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
                ui.colored_label(palette.series_color(2), summary);
                ui.add(
                    egui::Slider::new(&mut self.live_feed.z_amplitude, 0.2..=4.0)
                        .text("Field Z Amplitude"),
                );
                self.draw_wall_thickness_slider(ui);
                ui.separator();
            }

            ui.label("Select Surface:");
            ui.horizontal_wrapped(|ui| {
                ui.radio_value(&mut self.surface_type, SurfaceType::Sphere, "Sphere");
                ui.radio_value(&mut self.surface_type, SurfaceType::Torus, "Torus");
                ui.radio_value(
                    &mut self.surface_type,
                    SurfaceType::KleinBottle,
                    "Klein Bottle",
                );
                ui.radio_value(
                    &mut self.surface_type,
                    SurfaceType::CustomHeightfield,
                    "Custom z=f(x,y)",
                );
                ui.radio_value(
                    &mut self.surface_type,
                    SurfaceType::CustomParametric,
                    "Custom r(u,v)",
                );
            });

            ui.separator();
            self.draw_parameter_controls(ui);

            egui::CollapsingHeader::new("View")
                .default_open(true)
                .show(ui, |ui| self.camera.ui(ui));

            ui.collapsing("Resolution", |ui| {
                let max_res = crate::presets::MAX_INTERACTIVE_SURFACE_RESOLUTION;
                self.u_resolution = self.u_resolution.clamp(10, max_res);
                self.v_resolution = self.v_resolution.clamp(10, max_res);
                ui.add(egui::Slider::new(&mut self.u_resolution, 10..=max_res).text("Grid Size U"));
                ui.add(egui::Slider::new(&mut self.v_resolution, 10..=max_res).text("Grid Size V"));
            });
        });
    }

    fn draw_parameter_controls(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new("Parameters")
            .default_open(matches!(
                self.surface_type,
                SurfaceType::CustomHeightfield | SurfaceType::CustomParametric
            ))
            .show(ui, |ui| match self.surface_type {
                SurfaceType::Sphere => {
                    ui.add(
                        AnimatedSlider::new(&mut self.sphere_radius, 0.1..=5.0)
                            .hard_bounds(0.1..=5.0)
                            .text("Radius")
                            .widget_id("surface_viewer_sphere_radius"),
                    );
                }
                SurfaceType::Torus => {
                    ui.add(
                        AnimatedSlider::new(&mut self.torus_major_radius, 1.0..=5.0)
                            .hard_bounds(1.0..=5.0)
                            .text("Major Radius (R)")
                            .widget_id("surface_viewer_torus_major"),
                    );
                    ui.add(
                        AnimatedSlider::new(&mut self.torus_minor_radius, 0.1..=2.0)
                            .hard_bounds(0.1..=2.0)
                            .text("Minor Radius (r)")
                            .widget_id("surface_viewer_torus_minor"),
                    );
                }
                SurfaceType::KleinBottle => {
                    ui.add(
                        AnimatedSlider::new(&mut self.klein_radius, 0.5..=5.0)
                            .hard_bounds(0.5..=5.0)
                            .text("Radius")
                            .widget_id("surface_viewer_klein_radius"),
                    );
                    self.draw_wall_thickness_slider(ui);
                }
                SurfaceType::CustomHeightfield | SurfaceType::CustomParametric => {
                    self.custom_sandbox.ui_for_type(ui, self.surface_type);
                    self.draw_wall_thickness_slider(ui);
                }
            });
    }

    fn draw_wall_thickness_slider(&mut self, ui: &mut egui::Ui) {
        use crate::tabs::geometry_topology::export_utils::{
            MAX_WALL_THICKNESS, MIN_WALL_THICKNESS,
        };
        ui.add(
            AnimatedSlider::new(
                &mut self.wall_thickness,
                MIN_WALL_THICKNESS..=MAX_WALL_THICKNESS,
            )
            .hard_bounds(MIN_WALL_THICKNESS..=MAX_WALL_THICKNESS)
            .text("Shell Wall Thickness")
            .widget_id("surface_viewer_wall_thickness"),
        );
    }

    pub(super) fn draw_viewport(&mut self, parent_ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(parent_ui, |ui| {
            let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
            self.populate_scene(palette.series_color(0));
            let mut camera = self.camera;
            Plot3DViewport::new("surface_plot", 4.0).show(ui, &mut camera, |plot_ui| {
                self.scene_builder.finish(plot_ui);
            });
            self.camera = camera;
        });
    }
}
