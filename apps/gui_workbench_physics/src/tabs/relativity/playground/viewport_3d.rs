#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Central workspace layout combining 3D Flamm/wormhole `Plot3DViewport`, 2D gravitational
//! lensing camera, `PhotonFan` ray bundles, twin worldlines, and the 2D parameter regime atlas.

use crate::accessibility::AccessibleTheoryHover;
use crate::app::SemanticPalette;
use crate::camera::{Plot3DViewport, CAMERA_3D_HELPER_TEXT};
use crate::framework::scoped_panel_id;
use eframe::egui;
use egui_plot::{Line, LineStyle, PlotPoints, Points};

use super::{GeodesicInteractionMode, GeodesicPlaygroundTool, ViewportViewMode};

pub(super) fn draw_central_workspace(tool: &mut GeodesicPlaygroundTool, parent_ui: &mut egui::Ui) {
    egui::CentralPanel::default().show_inside(parent_ui, |ui| {
        if tool.atlas.is_visible() {
            ui.columns(2, |cols| {
                render_active_viewport(tool, &mut cols[0]);
                tool.render_relativity_atlas_panel(&mut cols[1]);
            });
        } else {
            render_active_viewport(tool, ui);
        }
    });
}

fn render_active_viewport(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) {
    match tool.state.view_mode {
        ViewportViewMode::Embedding3D => render_3d_viewport_inside(tool, ui),
        ViewportViewMode::LensingCamera2D => tool.draw_lensing_2d_viewport(ui),
    }
}

pub(super) fn render_3d_viewport_inside(tool: &mut GeodesicPlaygroundTool, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let palette = SemanticPalette::from_visuals(ui.visuals());
    let wireframe = super::embedding::build_embedding_wireframe(tool);
    let ref_rings = super::embedding::build_3d_reference_rings(tool, &palette);
    let twin_proj = (!tool.twin_samples.is_empty() && tool.active_ray_count <= 1).then(|| {
        super::embedding::projected_worldline(
            tool,
            &tool.twin_samples,
            super::ui::active_twin_sample(tool),
        )
    });

    let mut camera = tool.state.camera;
    let lock_orbit = tool.locks_camera_orbit();
    let helper = viewport_3d_helper_text(tool);
    let plot_id = scoped_panel_id(ui, "relativity_flamm_3d");
    let response = Plot3DViewport::new(plot_id, 16.0)
        .helper_text(helper)
        .show(ui, &mut camera, |plot_ui| {
            for (idx, ring) in wireframe.into_iter().enumerate() {
                plot_ui.line(
                    Line::new(format!("Embedding Mesh {idx}"), PlotPoints::new(ring))
                        .color(palette.graph_edge),
                );
            }
            for line in ref_rings {
                plot_ui.line(line);
            }
            draw_bundle_worldlines_3d(tool, plot_ui, &palette);
            if let Some((t_line, t_head)) = twin_proj {
                draw_twin_worldline_3d(plot_ui, &palette, t_line, t_head);
            }
            let _ = tool.interact_3d_slingshot(plot_ui, &palette);
        })
        .response;

    if response.clicked() || response.drag_started() {
        response.request_focus();
    }
    tool.focused_canvas = response.has_focus().then_some(response.id);
    if !lock_orbit && camera != tool.state.camera {
        tool.state.camera = camera;
        tool.revision = tool.revision.wrapping_add(1);
    }
    crate::accessibility::lock_canvas_arrow_keys(ui, &response);
    let can_key = response.has_focus() || (response.hovered() && !ctx.wants_keyboard_input());
    let _ = tool.handle_keyboard_slingshot(&ctx, can_key);
    response.accessible_theory_hover(tool);
}

fn draw_twin_worldline_3d(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    palette: &SemanticPalette,
    t_line: Vec<[f64; 2]>,
    t_head: Option<[f64; 2]>,
) {
    plot_ui.line(
        Line::new("Twin Worldline", PlotPoints::new(t_line))
            .color(palette.series_color(1))
            .width(2.0_f32)
            .style(LineStyle::Dashed { length: 7.0 }),
    );
    if let Some(tp) = t_head {
        plot_ui.points(
            Points::new("Twin Ray", vec![tp])
                .radius(4.5_f32)
                .color(palette.series_color(1)),
        );
    }
}

const fn viewport_3d_helper_text(tool: &GeodesicPlaygroundTool) -> &'static str {
    match tool.state.interaction_mode {
        GeodesicInteractionMode::Orbit => CAMERA_3D_HELPER_TEXT,
        GeodesicInteractionMode::Slingshot => {
            "Slingshot: drag aim vector or press Arrow keys + Space/Enter to launch probe (Camera3D orbit locked)."
        }
        GeodesicInteractionMode::PhotonFan => {
            "Photon Fan: drag aim vector or press Arrow keys + Space/Enter to fan up to 16 geodesics (Camera3D orbit locked)."
        }
    }
}

fn draw_bundle_worldlines_3d(
    tool: &GeodesicPlaygroundTool,
    plot_ui: &mut egui_plot::PlotUi<'_>,
    palette: &SemanticPalette,
) {
    let count = tool.active_ray_count.max(1);
    for (idx, ray) in tool.bundle_rays.iter().take(count).enumerate() {
        let limit = tool
            .state
            .scrub_index
            .saturating_add(1)
            .min(ray.samples.len());
        if limit == 0 {
            continue;
        }
        let pts: Vec<[f64; 2]> = ray.samples[..limit]
            .iter()
            .map(|s| tool.state.camera.project(&s.embed_xyz))
            .collect();
        let (name, width) = if count == 1 {
            ("Geodesic Worldline".to_string(), 2.4_f32)
        } else {
            (format!("Geodesic Ray {idx}"), 1.7_f32)
        };
        plot_ui.line(
            Line::new(name, PlotPoints::new(pts))
                .color(palette.series_color(idx % 6))
                .width(width),
        );
        if let Some(last) = ray.samples.get(limit - 1) {
            let head = tool.state.camera.project(&last.embed_xyz);
            let head_name = if count == 1 {
                "Particle / Photon".to_string()
            } else {
                format!("Head {idx}")
            };
            plot_ui.points(
                Points::new(head_name, vec![head])
                    .radius(if count == 1 { 5.0_f32 } else { 4.5_f32 })
                    .color(palette.accent),
            );
        }
    }
}
