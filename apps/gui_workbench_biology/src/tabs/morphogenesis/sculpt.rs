//! Microfluidic cell-role brush rasterization, RLE synchronization, and high-contrast
//! mask overlays for [`super::MorphogenesisTool`] and [`super::runner::MorphogenesisKineticsRunner`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::{
    decode_rle_mask, encode_rle_mask, rasterize_disk_stroke, BrushInteractionMode, BrushMode,
    BrushStroke, SpatialBrushKit,
};
use crate::math_commons::math_kernel::colormap::{heatmap_color, heatmap_color_high_contrast};
use crate::math_commons::math_kernel::types::flatten_2d_index;
use eframe::egui::{self, Color32, ColorImage};
use oxidizemath::biology::diffusion::{CellMask2D, MaskedFiniteDifference2D, ReactionCellRole};
use oxidizemath::biology::morphogenesis::{ReactionKinetics, TuringSystem};

#[oxidizemath::verified_engine::verified]
pub(crate) fn default_morpho_brush_kit() -> SpatialBrushKit {
    SpatialBrushKit::new(BrushMode::ZeroFluxWall, 2.0)
        .with_interaction_mode(BrushInteractionMode::Sculpt)
        .with_radius_bounds(1.0, 10.0, 1.0)
        .with_cursor_step(2.0, 2.0)
}

#[oxidizemath::verified_engine::verified]
pub(crate) fn mode_to_cell_role(mode: BrushMode) -> ReactionCellRole {
    match mode {
        BrushMode::ZeroFluxWall | BrushMode::Solid => ReactionCellRole::ZeroFluxWall,
        BrushMode::EmitterU => ReactionCellRole::EmitterU,
        BrushMode::EmitterV => ReactionCellRole::EmitterV,
        BrushMode::Sink => ReactionCellRole::Sink,
        _ => ReactionCellRole::Free,
    }
}

#[oxidizemath::verified_engine::verified]
pub(crate) fn apply_stroke_to_morpho_system<K: ReactionKinetics<2>>(
    system: &mut TuringSystem<2, K, MaskedFiniteDifference2D>,
    width: usize,
    height: usize,
    stroke: &BrushStroke,
) {
    let (x0, y0) = SpatialBrushKit::plot_to_grid_y_down(stroke.start, width, height);
    let (x1, y1) = SpatialBrushKit::plot_to_grid_y_down(stroke.end, width, height);
    let r = (stroke.radius.round() as i32).clamp(0, 20);
    let role = mode_to_cell_role(stroke.mode);
    let emit_u = system.diffusion.mask.emitter_u_level;
    let emit_v = system.diffusion.mask.emitter_v_level;

    rasterize_disk_stroke((x0, y0), (x1, y1), r, (width, height), |gx, gy| {
        system.diffusion.mask.set(gx, gy, role);
        let idx = flatten_2d_index(gx, gy, width);
        match role {
            ReactionCellRole::ZeroFluxWall | ReactionCellRole::Sink => {
                system.u_mut()[idx] = 0.0;
                system.v_mut()[idx] = 0.0;
            }
            ReactionCellRole::EmitterU => {
                system.u_mut()[idx] = emit_u;
            }
            ReactionCellRole::EmitterV => {
                system.v_mut()[idx] = emit_v;
            }
            ReactionCellRole::Free => {}
        }
    });
}

#[oxidizemath::verified_engine::verified]
pub(crate) fn enforce_system_mask<K: ReactionKinetics<2>>(
    system: &mut TuringSystem<2, K, MaskedFiniteDifference2D>,
    _width: usize,
    _height: usize,
) {
    system.state.pin_cell_mask(&system.diffusion.mask);
}

pub(crate) fn apply_sculpt_sim_command<K: ReactionKinetics<2>>(
    system: &mut TuringSystem<2, K, MaskedFiniteDifference2D>,
    width: usize,
    height: usize,
    cmd: &crate::async_sim::SimCommand,
) -> bool {
    match cmd {
        crate::async_sim::SimCommand::ApplyBrush {
            cx,
            cy,
            r,
            is_obstacle,
        } => {
            let role = if *is_obstacle {
                ReactionCellRole::ZeroFluxWall
            } else {
                ReactionCellRole::Free
            };
            system.diffusion.mask.paint_disk(*cx, *cy, *r, role);
            enforce_system_mask(system, width, height);
            true
        }
        crate::async_sim::SimCommand::ApplyBrushStroke(ref stroke) => {
            apply_stroke_to_morpho_system(system, width, height, stroke);
            true
        }
        crate::async_sim::SimCommand::SyncSculptState(ref payload) => {
            if payload.rle_mask.is_empty() {
                system.diffusion.mask.clear();
            } else if let Ok(bytes) = decode_rle_mask(&payload.rle_mask, width * height) {
                let _ = system.diffusion.mask.set_roles_slice(&bytes);
            }
            enforce_system_mask(system, width, height);
            true
        }
        crate::async_sim::SimCommand::ClearObstacles => {
            system.diffusion.mask.clear();
            true
        }
        _ => false,
    }
}

pub(crate) fn record_morpho_stroke_rle(
    rle: &mut Vec<[u32; 2]>,
    width: usize,
    height: usize,
    stroke: &BrushStroke,
) {
    let total = width * height;
    let mut bytes = decode_rle_mask(rle, total).unwrap_or_else(|_| vec![0_u8; total]);
    let (x0, y0) = SpatialBrushKit::plot_to_grid_y_down(stroke.start, width, height);
    let (x1, y1) = SpatialBrushKit::plot_to_grid_y_down(stroke.end, width, height);
    let r = (stroke.radius.round() as i32).clamp(0, 20);
    let code = mode_to_cell_role(stroke.mode) as u8;
    rasterize_disk_stroke((x0, y0), (x1, y1), r, (width, height), |gx, gy| {
        bytes[flatten_2d_index(gx, gy, width)] = code;
    });
    *rle = encode_rle_mask(&bytes);
}

#[doc(hidden)]
pub fn build_maze_rle(width: usize, height: usize) -> Vec<[u32; 2]> {
    let mut mask = CellMask2D::new(width, height);
    mask.stamp_microfluidic_maze();
    encode_rle_mask(mask.roles())
}

pub(crate) fn overlay_cell_mask_colors(
    image: &mut ColorImage,
    mask_bytes: &[u8],
    high_contrast: bool,
) {
    if mask_bytes.len() != image.pixels().len() {
        return;
    }
    let wall_color = if high_contrast {
        crate::app::palette::HIGH_CONTRAST_PALETTE.node_stroke
    } else {
        crate::app::palette::DARK_PALETTE.node_stroke
    };
    let sink_color = if high_contrast {
        crate::app::palette::HIGH_CONTRAST_PALETTE.graph_edge
    } else {
        crate::app::palette::DARK_PALETTE.graph_edge
    };
    let emit_u_rgb = if high_contrast {
        heatmap_color_high_contrast(0.95)
    } else {
        heatmap_color(0.95)
    };
    let emit_v_rgb = if high_contrast {
        heatmap_color_high_contrast(0.35)
    } else {
        heatmap_color(0.35)
    };

    for (px, &role_byte) in image.pixels_mut().iter_mut().zip(mask_bytes.iter()) {
        match ReactionCellRole::from_u8(role_byte) {
            ReactionCellRole::Free => {}
            ReactionCellRole::ZeroFluxWall => *px = wall_color,
            ReactionCellRole::Sink => *px = sink_color,
            ReactionCellRole::EmitterU => {
                *px = Color32::from_rgb(emit_u_rgb[0], emit_u_rgb[1], emit_u_rgb[2]);
            }
            ReactionCellRole::EmitterV => {
                *px = Color32::from_rgb(emit_v_rgb[0], emit_v_rgb[1], emit_v_rgb[2]);
            }
        }
    }
}

pub(crate) fn draw_morpho_sculpt_controls(
    ui: &mut egui::Ui,
    brush_kit: &mut SpatialBrushKit,
    sculpt_microfluidic_layer: &mut bool,
) -> Option<&'static str> {
    let mut custom_cmd = None;
    ui.separator();
    ui.label("Microfluidic Field Sculpting");
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut brush_kit.interaction_mode,
            BrushInteractionMode::Sculpt,
            "🖌 Sculpt",
        );
        ui.selectable_value(
            &mut brush_kit.interaction_mode,
            BrushInteractionMode::Pan,
            "✋ Pan",
        );
    });
    ui.horizontal(|ui| {
        ui.selectable_value(sculpt_microfluidic_layer, false, "🧪 Kinetics");
        ui.selectable_value(sculpt_microfluidic_layer, true, "🧱 Microfluidics");
    });

    let prev_mode = brush_kit.mode;
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut brush_kit.mode, BrushMode::ZeroFluxWall, "Wall");
        ui.selectable_value(&mut brush_kit.mode, BrushMode::EmitterU, "u Emitter");
        ui.selectable_value(&mut brush_kit.mode, BrushMode::EmitterV, "v Emitter");
        ui.selectable_value(&mut brush_kit.mode, BrushMode::Sink, "Sink");
        ui.selectable_value(&mut brush_kit.mode, BrushMode::Erase, "Erase");
    });
    if brush_kit.mode != prev_mode {
        *sculpt_microfluidic_layer = true;
    }

    ui.add(egui::Slider::new(&mut brush_kit.radius, 1.0..=10.0).text("Brush Radius"));

    ui.horizontal_wrapped(|ui| {
        if ui.button("🧩 Stamp Maze").clicked() {
            custom_cmd = Some("stamp_maze");
        }
        if ui.button("🧹 Clear Mask").clicked() {
            custom_cmd = Some("clear_mask");
        }
    });
    custom_cmd
}

pub(crate) fn draw_morpho_3d_bridges(tool: &super::MorphogenesisTool, ui: &mut egui::Ui) {
    #[cfg(all(
        feature = "ai",
        feature = "applied",
        feature = "biology",
        feature = "physics"
    ))]
    if let Some(snapshot) = tool.worker.latest_snapshot() {
        if let Some(u_data) = snapshot.structured_data.as_ref().and_then(|d| {
            d.downcast_ref::<super::counterfactual::MorphogenesisSnapshotData>()
                .map(|s| s.u_data.as_slice())
                .or_else(|| d.downcast_ref::<Vec<f64>>().map(Vec::as_slice))
        }) {
            let splat_count = count_extruded_3d_splats(u_data, snapshot.width, snapshot.height);
            ui.small(format!("Extruded 3D Gaussian splats: {splat_count}"));
        }
    }
    #[cfg(not(all(
        feature = "ai",
        feature = "applied",
        feature = "biology",
        feature = "physics"
    )))]
    let _ = tool;
    ui.separator();
    #[cfg(all(feature = "applied", feature = "pure_math"))]
    {
        use crate::accessibility::AccessibleHoverText;
        if ui
            .button("🌐 Open on 3D Manifold (Riemannian Studio)")
            .accessible_hover_text(
                "Launch Gray-Scott Turing mitosis on a welded 3D sphere in Riemannian PDE Studio",
            )
            .clicked()
        {
            crate::handoffs::request_open_riemannian_preset(
                ui.ctx(),
                crate::handoffs::RiemannianPresetTarget::SphericalTuringMitosis,
            );
        }
    }
}

pub(super) fn apply_microfluidic_raster_stroke(
    tool: &mut super::MorphogenesisTool,
    stroke: crate::framework::RasterBrushStroke,
    ctx: Option<&egui::Context>,
) {
    let mode = if stroke.secondary {
        BrushMode::Erase
    } else {
        tool.brush_kit.mode
    };
    let role = mode_to_cell_role(mode);
    let code = role as u8;
    let total = tool.width * tool.height;
    let rle_mask = {
        let mut rle = tool.mask_rle.write().unwrap_or_else(|e| e.into_inner());
        let mut bytes = decode_rle_mask(&rle, total).unwrap_or_else(|_| vec![0_u8; total]);
        for &(x, y) in &stroke.cells {
            if x < tool.width && y < tool.height {
                bytes[flatten_2d_index(x, y, tool.width)] = code;
                tool.local_runner.system.diffusion.mask.set(x, y, role);
            }
        }
        *rle = encode_rle_mask(&bytes);
        rle.clone()
    };
    tool.local_runner.enforce_mask_concentrations();
    tool.local_runner
        .wind_tunnel
        .sync_from_cell_mask(&tool.local_runner.system.diffusion.mask);
    if let Some(ref mut twin) = tool.local_runner.twin {
        let dt = tool.params.read().unwrap_or_else(|e| e.into_inner()).dt;
        let ub = super::counterfactual::active_morphogen_slice(&tool.local_runner.system);
        twin.observe_lockstep(tool.local_runner.step_count, dt, ub);
    }
    tool.sync_branch_engine_from_local();
    let _ = tool
        .worker
        .send_command(crate::async_sim::SimCommand::SyncSculptState(
            crate::async_sim::SculptStatePayload {
                rle_mask,
                sparse_potential: Vec::new(),
            },
        ));
    tool.stepped_pixels = None;
    tool.step_runner = None;
    tool.dirty = true;
    tool.invalidate_scalar_field_cache();
    if let Some(c) = ctx {
        c.request_repaint();
    }
}

pub(super) fn dispatch_brush_stroke(
    tool: &mut super::MorphogenesisTool,
    stroke: BrushStroke,
    ctx: Option<&egui::Context>,
) {
    {
        let mut rle = tool.mask_rle.write().unwrap_or_else(|e| e.into_inner());
        record_morpho_stroke_rle(&mut rle, tool.width, tool.height, &stroke);
    }
    apply_stroke_to_morpho_system(
        &mut tool.local_runner.system,
        tool.width,
        tool.height,
        &stroke,
    );
    tool.local_runner
        .wind_tunnel
        .sync_from_cell_mask(&tool.local_runner.system.diffusion.mask);
    if let Some(ref mut twin) = tool.local_runner.twin {
        let dt = tool.params.read().unwrap_or_else(|e| e.into_inner()).dt;
        let ub = super::counterfactual::active_morphogen_slice(&tool.local_runner.system);
        twin.observe_lockstep(tool.local_runner.step_count, dt, ub);
    }
    tool.sync_branch_engine_from_local();
    let _ = tool
        .worker
        .send_command(crate::async_sim::SimCommand::ApplyBrushStroke(stroke));
    tool.stepped_pixels = None;
    tool.step_runner = None;
    tool.dirty = true;
    tool.invalidate_scalar_field_cache();
    if let Some(c) = ctx {
        c.request_repaint();
    }
}

pub(super) fn apply_sculpt_quick_action(
    tool: &mut super::MorphogenesisTool,
    cmd: &str,
    ctx: &egui::Context,
) {
    match cmd {
        "stamp_maze" => {
            *tool.mask_rle.write().unwrap_or_else(|e| e.into_inner()) =
                build_maze_rle(tool.width, tool.height);
            tool.local_runner
                .system
                .diffusion
                .mask
                .stamp_microfluidic_maze();
            tool.local_runner.enforce_mask_concentrations();
            tool.local_runner
                .wind_tunnel
                .sync_from_cell_mask(&tool.local_runner.system.diffusion.mask);
            tool.sync_branch_engine_from_local();
            let _ = tool
                .worker
                .send_command(crate::async_sim::SimCommand::Custom("stamp_maze".into()));
            tool.stepped_pixels = None;
            tool.step_runner = None;
            tool.dirty = true;
            ctx.request_repaint();
        }
        "clear_mask" => {
            tool.mask_rle
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            tool.local_runner.system.diffusion.mask.clear();
            tool.local_runner
                .wind_tunnel
                .sync_from_cell_mask(&tool.local_runner.system.diffusion.mask);
            let _ = tool
                .worker
                .send_command(crate::async_sim::SimCommand::ClearObstacles);
            tool.stepped_pixels = None;
            tool.step_runner = None;
            tool.dirty = true;
            ctx.request_repaint();
        }
        _ => {}
    }
}

impl super::runner::MorphogenesisKineticsRunner {
    pub(crate) fn enforce_mask_concentrations(&mut self) {
        enforce_system_mask(&mut self.system, self.width, self.height);
    }
}

#[cfg(all(
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "physics"
))]
fn count_extruded_3d_splats(u_slice: &[f64], width: usize, height: usize) -> usize {
    if width < 2 || height < 2 || u_slice.len() < width * height {
        return 0;
    }
    let depth = 5usize;
    let data = gui_framework::volumetric_scene::extrude_2d_slice_to_3d_voxels(
        u_slice, width, height, depth,
    );
    let view = oxidizemath::ai::gaussian_splatting::volumetric::VoxelGridView {
        dims: [width, height, depth],
        origin: [-1.6, -1.6, -0.7],
        voxel_size: [
            3.2 / ((width - 1) as f32),
            3.2 / ((height - 1) as f32),
            0.35,
        ],
        data: &data,
    };
    let mut gaussians = Vec::with_capacity(192);
    let mut grads = Vec::with_capacity(192);
    oxidizemath::ai::gaussian_splatting::volumetric::extract_voxel_splats_into(
        &view,
        oxidizemath::ai::gaussian_splatting::volumetric::VolumetricExtractParams {
            min_abs_value: 0.02,
            signed_palette: false,
            cut: None,
        },
        &mut gaussians,
        &mut grads,
    );
    gaussians.len()
}
