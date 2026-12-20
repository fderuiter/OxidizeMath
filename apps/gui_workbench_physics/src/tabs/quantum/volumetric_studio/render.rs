#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
//! 3D viewport rendering (`MarchingCubes` facets, `Gaussian3D` radiance field, cutting plane, and click probe).
// [cite:isosurface_extraction]
// [cite:gaussian_splatting]

use super::engine::mesh_ops::sample_voxel_nearest;
use super::engine::ProbeReadout;
use super::hud::draw_viewport_hud_overlays;
use super::state::{
    FieldSourceMode, SliceAxis, VolumetricRenderMode, VolumetricStudioConfig,
    STUDIO_VIEWPORT_EXTENT,
};
use super::webgpu_runner::ComputeBackend;
use super::VolumetricFieldStudioTool;
use crate::accessibility::AccessibleTheoryHover;
use crate::camera::{Camera3D, Plot3DViewport};
use crate::volumetric_scene::SPLAT_GRID_SIZE;
use eframe::egui;
use egui_plot::{Line, PlotImage, PlotPoint, PlotPoints, Points, Polygon};
use oxidizemath::physics::quantum::OrbitalQuantumNumbers;
use oxidizemath::pure_math::special_functions::legendre::legendre_p_associated;

const VIEWPORT_HELPER: &str =
    "Drag or WASD to orbit, scroll or Q/E to zoom, click volume to probe/perturb, double-click or R to reset.";

impl VolumetricFieldStudioTool {
    pub(super) fn draw_viewport(&mut self, parent_ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            if self.config.render_mode.uses_splats()
                && (self.splat_dirty || self.splat_texture.is_none())
            {
                self.splat_image_pair.upload(
                    ui.ctx(),
                    "volumetric_field_studio_radiance",
                    SPLAT_GRID_SIZE,
                    &self.engine.splat_ws.pixel_buffer,
                    &mut self.splat_texture,
                );
                self.splat_dirty = false;
            }
            let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
            let tex_id = if self.config.render_mode.uses_splats() {
                self.splat_texture.as_ref().map(egui::TextureHandle::id)
            } else {
                None
            };
            let snap_camera = self.config.camera;
            let mut camera = self.config.camera;
            let mut hover_plot_coord: Option<PlotPoint> = None;

            let response =
                Plot3DViewport::new("volumetric_field_studio_plot", STUDIO_VIEWPORT_EXTENT)
                    .helper_text(VIEWPORT_HELPER)
                    .show(ui, &mut camera, |plot_ui| {
                        hover_plot_coord = plot_ui.pointer_coordinate();
                        self.draw_plot_contents(plot_ui, &snap_camera, tex_id, &palette);
                    })
                    .response;

            let mut cam_changed = camera != self.config.camera;
            self.config.camera = camera;
            cam_changed |= draw_viewport_hud_overlays(ui, response.rect, self, &palette);
            if cam_changed {
                self.engine.reproject_camera_zero_alloc(&self.config);
                if self.config.render_mode.uses_splats() {
                    self.splat_dirty = true;
                }
                ui.ctx().request_repaint();
            }
            if response.clicked() && !response.dragged() {
                if let Some(pt2d) = hover_plot_coord {
                    let world_pt = unproject_click_to_world([pt2d.x, pt2d.y], &self.config);
                    let _ = self.apply_viewport_probe_or_pulse(world_pt);
                    self.splat_dirty = true;
                    ui.ctx().request_repaint();
                }
            }
            response.accessible_theory_hover(self);
        });
    }

    fn draw_plot_contents<'p>(
        &'p self,
        plot_ui: &mut egui_plot::PlotUi<'p>,
        camera: &Camera3D,
        tex_id: Option<egui::TextureId>,
        palette: &crate::app::SemanticPalette,
    ) {
        let extent_span = (2.0 * STUDIO_VIEWPORT_EXTENT) as f32;
        if let Some(tid) = tex_id {
            plot_ui.image(PlotImage::new(
                "Gaussian3D Radiance Cloud",
                tid,
                PlotPoint::new(0.0, 0.0),
                egui::vec2(extent_span, extent_span),
            ));
        }
        if self.config.render_mode.uses_mesh() {
            for facet in &self.engine.projected_facets {
                plot_ui.polygon(
                    Polygon::new("Isosurface Facet", &facet.pts[..])
                        .fill_color(facet.fill)
                        .stroke(egui::Stroke::new(0.55_f32, facet.stroke)),
                );
            }
        }
        if self.config.render_mode == VolumetricRenderMode::GaussianRadianceCloud {
            for (idx, (ring, color)) in self.engine.splat_ws.ellipse_rings.iter().enumerate() {
                plot_ui.line(
                    Line::new(
                        format!("Splat {idx} (1.5σ)"),
                        PlotPoints::new(ring.to_vec()),
                    )
                    .color(*color)
                    .width(1.1_f32),
                );
            }
        }
        draw_axes_and_overlays(self, plot_ui, camera, palette);
    }

    /// Applies an interactive viewport probe or activator/phase pulse on the active compute backend.
    pub fn apply_viewport_probe_or_pulse(&mut self, world_pt: [f64; 3]) -> ProbeReadout {
        if self.config.compute_backend != ComputeBackend::WebGpuCompute {
            return self.engine.apply_probe_or_pulse(&mut self.config, world_pt);
        }
        let ext = self.config.viewport_half_extents();
        let clamped = [
            world_pt[0].clamp(-ext[0], ext[0]),
            world_pt[1].clamp(-ext[1], ext[1]),
            world_pt[2].clamp(-ext[2], ext[2]),
        ];
        if self.config.probe_brush_enabled {
            match self.config.source {
                FieldSourceMode::TuringMorphogenesis => {
                    self.webgpu_runner.apply_turing_pulse(
                        &self.config,
                        clamped,
                        &mut self.engine.voxel_grid,
                    );
                    self.engine.extract_current_grid_zero_alloc(&self.config);
                }
                FieldSourceMode::QuantumSuperposition => {
                    let pi = std::f64::consts::PI;
                    self.config.relative_phase = ((self.config.relative_phase + 0.45 + pi)
                        .rem_euclid(std::f64::consts::TAU))
                        - pi;
                    self.refresh_zero_alloc();
                }
                FieldSourceMode::CustomImplicit | FieldSourceMode::CustomImplicitAst => {}
            }
        }
        let scalar_value = sample_voxel_nearest(&self.engine.voxel_grid, clamped);
        let r =
            (clamped[0] * clamped[0] + clamped[1] * clamped[1] + clamped[2] * clamped[2]).sqrt();
        let cos_theta = if r > 1e-9 {
            (clamped[2] / r).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        let q1 = OrbitalQuantumNumbers::clamped(self.config.n1, self.config.l1, self.config.m1);
        let legendre_polar = legendre_p_associated(q1.l as u64, q1.m as i64, cos_theta);
        let readout = ProbeReadout {
            world_pos: clamped,
            scalar_value,
            legendre_polar,
        };
        self.engine.probe = Some(readout);
        readout
    }
}

fn draw_axes_and_overlays(
    tool: &VolumetricFieldStudioTool,
    plot_ui: &mut egui_plot::PlotUi<'_>,
    camera: &Camera3D,
    palette: &crate::app::SemanticPalette,
) {
    let origin = camera.project(&[0.0, 0.0, 0.0]);
    let axes = [
        (camera.project(&[2.1, 0.0, 0.0]), palette.axis_x, "X Axis"),
        (camera.project(&[0.0, 2.1, 0.0]), palette.axis_y, "Y Axis"),
        (camera.project(&[0.0, 0.0, 2.1]), palette.axis_z, "Z Axis"),
    ];
    for (end, color, label) in axes {
        plot_ui.line(
            Line::new(label, PlotPoints::new(vec![origin, end]))
                .color(color)
                .width(1.4_f32),
        );
    }
    if tool.config.cut_enabled {
        draw_cutting_plane_frame(plot_ui, camera, &tool.config, palette.accent);
        for seg in &tool.engine.slice_contours {
            let p0 = camera.project(&seg[0]);
            let p1 = camera.project(&seg[1]);
            plot_ui.line(
                Line::new("Slice Nodal Contour", PlotPoints::new(vec![p0, p1]))
                    .color(palette.warning)
                    .width(1.8_f32),
            );
        }
    }
    if let Some(probe) = tool.engine.probe {
        let p2 = camera.project(&probe.world_pos);
        plot_ui.points(
            Points::new("3D Probe", vec![p2])
                .radius(5.0_f32)
                .color(palette.accent),
        );
    }
}

fn draw_cutting_plane_frame(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    camera: &Camera3D,
    cfg: &VolumetricStudioConfig,
    color: egui::Color32,
) {
    let [ex, ey, ez] = cfg.viewport_half_extents();
    let t = cfg.cut_offset.clamp(-1.0, 1.0);
    let corners_3d = match cfg.cut_axis {
        SliceAxis::X => {
            let c = t * ex;
            [
                [c, -ey, -ez],
                [c, ey, -ez],
                [c, ey, ez],
                [c, -ey, ez],
                [c, -ey, -ez],
            ]
        }
        SliceAxis::Y => {
            let c = t * ey;
            [
                [-ex, c, -ez],
                [ex, c, -ez],
                [ex, c, ez],
                [-ex, c, ez],
                [-ex, c, -ez],
            ]
        }
        SliceAxis::Z => {
            let c = t * ez;
            [
                [-ex, -ey, c],
                [ex, -ey, c],
                [ex, ey, c],
                [-ex, ey, c],
                [-ex, -ey, c],
            ]
        }
    };
    let projected: Vec<[f64; 2]> = corners_3d.iter().map(|p| camera.project(p)).collect();
    plot_ui.line(
        Line::new("Cutting Plane", PlotPoints::new(projected))
            .color(color)
            .width(1.5_f32),
    );
}

/// Unprojects a 2D plot click onto the active 3D cutting plane (or viewer-perpendicular origin plane).
pub(super) fn unproject_click_to_world(
    plot_xy: [f64; 2],
    cfg: &VolumetricStudioConfig,
) -> [f64; 3] {
    let z = (cfg.camera.zoom as f64).max(0.01);
    let cam_x = plot_xy[0] / z;
    let cam_y = plot_xy[1] / z;
    let r0 = cfg.camera.rotate_to_camera_space(&[1.0, 0.0, 0.0]);
    let r1 = cfg.camera.rotate_to_camera_space(&[0.0, 1.0, 0.0]);
    let r2 = cfg.camera.rotate_to_camera_space(&[0.0, 0.0, 1.0]);
    // Inverse of orthogonal rotation matrix R is R^T: world = R^T * [cam_x, cam_y, cam_z].
    let world_at_depth = |cam_z: f64| -> [f64; 3] {
        [
            r0[0] * cam_x + r0[1] * cam_y + r0[2] * cam_z,
            r1[0] * cam_x + r1[1] * cam_y + r1[2] * cam_z,
            r2[0] * cam_x + r2[1] * cam_y + r2[2] * cam_z,
        ]
    };
    let mut cam_z = 0.0;
    if let Some(cut) = cfg.active_cut_filter() {
        let base = world_at_depth(0.0);
        let dir = [r0[2], r1[2], r2[2]];
        let denom = dir[cut.axis.min(2)];
        if denom.abs() > 0.15 {
            cam_z = ((cut.max_coord - base[cut.axis.min(2)]) / denom)
                .clamp(-STUDIO_VIEWPORT_EXTENT, STUDIO_VIEWPORT_EXTENT);
        }
    }
    let ext = cfg.viewport_half_extents();
    let w = world_at_depth(cam_z);
    [
        w[0].clamp(-ext[0], ext[0]),
        w[1].clamp(-ext[1], ext[1]),
        w[2].clamp(-ext[2], ext[2]),
    ]
}

pub(super) fn draw_orbital_triple(
    ui: &mut egui::Ui,
    label: &str,
    n: &mut u32,
    l: &mut u32,
    m: &mut i32,
) -> bool {
    let prev = (*n, *l, *m);
    ui.horizontal(|ui| {
        let lbl = crate::accessibility::attach_accessible_label;
        ui.label(label);
        lbl(
            ui.add(egui::DragValue::new(n).range(1..=6).prefix("n=")),
            format!("{label} n"),
        );
        let max_l = n.saturating_sub(1);
        *l = (*l).min(max_l);
        lbl(
            ui.add(egui::DragValue::new(l).range(0..=max_l).prefix("l=")),
            format!("{label} l"),
        );
        let ml = *l as i32;
        *m = (*m).clamp(-ml, ml);
        lbl(
            ui.add(egui::DragValue::new(m).range(-ml..=ml).prefix("m=")),
            format!("{label} m"),
        );
    });
    let c = oxidizemath::physics::quantum::OrbitalQuantumNumbers::clamped(*n, *l, *m);
    (*n, *l, *m) = (c.n, c.l, c.m);
    (*n, *l, *m) != prev
}
