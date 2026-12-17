#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, Stroke, TextureOptions, Vec2};
use egui_plot::{Line, Plot, PlotPoints, VLine};
use oxidizemath::pure_math::analysis::pde::wave_2d::young_double_slit_fringe_spacing;

use super::export::populate_field_pixels;
use super::*;
use crate::accessibility::AccessibleHoverText;
use crate::app::{palette::DARK_PALETTE, SemanticPalette};

pub(super) fn draw_central_workspace(tool: &mut ChladniWaveTankTool, parent_ui: &mut egui::Ui) {
    egui::CentralPanel::default().show_inside(parent_ui, |ui| {
        ui.heading("Wave Tank & 2D Chladni Plate");
        if tool.atlas.is_visible() {
            tool.render_chladni_atlas_panel(ui);
            ui.separator();
        }
        let avail = ui.available_size();
        if avail.x > 620.0 {
            ui.columns(2, |cols| {
                draw_interactive_tank_canvas(tool, &mut cols[0]);
                draw_secondary_analysis_plot(tool, &mut cols[1]);
            });
        } else {
            draw_interactive_tank_canvas(tool, ui);
            ui.add_space(6.0);
            draw_secondary_analysis_plot(tool, ui);
        }
    });
}

fn draw_interactive_tank_canvas(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    upload_wave_texture(tool, ui.ctx());
    let side = ui
        .available_width()
        .min(ui.available_height() - 28.0)
        .clamp(180.0, 560.0);
    let (response, painter) = ui.allocate_painter(Vec2::splat(side), Sense::click_and_drag());
    let rect = response.rect;

    let summary = format!(
        "Preset {}, medium {:?}, driver ({:.2}, {:.2}) at {:.2} Hz, dominant |k| {:.2}",
        tool.state.preset.label(),
        tool.state.medium,
        tool.state.driver_x,
        tool.state.driver_y,
        tool.state.driver_frequency,
        tool.spectral.dominant_peak.k_radial
    );
    crate::accessibility::register_canvas_accessibility(
        ui,
        &response,
        crate::accessibility::CanvasSemanticRole::GraphicsDocument,
        "2D Chladni Plate & Wave Tank Visualization",
        Some(&summary),
    );
    crate::accessibility::lock_canvas_arrow_keys(ui, &response);

    if tool.sculpt.brush_kit.is_sculpting() {
        tool.handle_sculpt_canvas_input(ui, &response, rect);
    } else {
        handle_canvas_input(tool, ui, &response, rect);
    }

    if let Some(tex) = &tool.render.texture {
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(tex.id(), rect, uv, Color32::WHITE);
    }
    let raster_palette = if ui.visuals().dark_mode {
        SemanticPalette::from_visuals(ui.visuals())
    } else {
        DARK_PALETTE
    };
    paint_canvas_overlays(tool, &painter, rect, raster_palette);
    tool.paint_sculpt_reticle(ui, &painter, &response, rect);
    crate::accessibility::paint_canvas_focus_ring(ui, &response);
    ui.small("Sculpt / Driver / Pickup modes • Arrows move • Space stamps • Enter pulses");
}

fn handle_canvas_input(
    tool: &mut ChladniWaveTankTool,
    ui: &mut egui::Ui,
    response: &egui::Response,
    rect: Rect,
) {
    let ctx = ui.ctx().clone();
    if response.has_focus() {
        let (left, right, down, up, pulse) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft),
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight),
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown),
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp),
                i.consume_key(egui::Modifiers::NONE, egui::Key::Enter),
            )
        });
        let dx = (if right { 0.02 } else { 0.0 }) - (if left { 0.02 } else { 0.0 });
        let dy = (if up { 0.02 } else { 0.0 }) - (if down { 0.02 } else { 0.0 });
        if left || right || down || up || pulse {
            ui.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
        }
        if dx != 0.0 || dy != 0.0 {
            tool.state.driver_x = (tool.state.driver_x + dx).clamp(0.02, 0.98);
            tool.state.driver_y = (tool.state.driver_y + dy).clamp(0.02, 0.98);
            tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
            crate::accessibility::announce_live_status(
                &ctx,
                format!(
                    "Driver moved to ({:.2}, {:.2})",
                    tool.state.driver_x, tool.state.driver_y
                ),
            );
        }
        if pulse {
            tool.trigger_mallet_pulse(tool.state.driver_x, tool.state.driver_y, 0.045, 1.0, 1.0);
            crate::accessibility::announce_live_status(&ctx, "Injected Gaussian wave pulse");
        }
    }
    handle_canvas_pointer_input(tool, &ctx, response, rect);
}

fn handle_canvas_pointer_input(
    tool: &mut ChladniWaveTankTool,
    ctx: &egui::Context,
    response: &egui::Response,
    rect: Rect,
) {
    if !(response.clicked() || response.dragged()) || rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }
    let Some(pos) = response.interact_pointer_pos() else {
        return;
    };
    let nx = (((pos.x - rect.left()) / rect.width()) as f64).clamp(0.02, 0.98);
    let ny = ((1.0 - (pos.y - rect.top()) / rect.height()) as f64).clamp(0.02, 0.98);
    let (shift, alt) = ctx.input(|i| (i.modifiers.shift, i.modifiers.alt));
    if tool.sculpt.pickup_drag_mode || alt {
        tool.state.pickup_x = nx;
        tool.state.pickup_y = ny;
        tool.playback.analysis_dirty = true;
    } else if shift
        && response.clicked()
        && tool.state.custom_clamps.len() < sonification::MAX_CUSTOM_CLAMPS
        && tool.playback.active_challenge.is_none()
    {
        tool.state.custom_clamps.push([nx, ny]);
        tool.rebuild_masks();
        tool.playback.analysis_dirty = true;
    } else {
        tool.state.driver_x = nx;
        tool.state.driver_y = ny;
        if response.clicked() {
            tool.trigger_mallet_pulse(nx, ny, 0.04, 0.65, 0.85);
        }
    }
    tool.playback.state_rev = tool.playback.state_rev.wrapping_add(1);
}

fn paint_canvas_overlays(
    tool: &ChladniWaveTankTool,
    painter: &egui::Painter,
    rect: Rect,
    palette: SemanticPalette,
) {
    let to_screen = |nx: f64, ny: f64| {
        Pos2::new(
            rect.left() + (nx as f32) * rect.width(),
            rect.bottom() - (ny as f32) * rect.height(),
        )
    };
    let inv_grid = 1.0 / (GRID_SIZE as f64);
    let cell_to_screen = |cx: f64, cy: f64| to_screen((cx + 0.5) * inv_grid, (cy + 0.5) * inv_grid);

    if tool.state.show_nodal_contours {
        let stroke = Stroke::new(1.35_f32, palette.node_stroke.gamma_multiply(0.88));
        for &[p0, p1] in tool.spectral.contours.segments() {
            painter.line_segment(
                [cell_to_screen(p0[0], p0[1]), cell_to_screen(p1[0], p1[1])],
                stroke,
            );
        }
    }

    if tool.state.show_sand_particles {
        let sand_color = palette.accent.gamma_multiply(0.9);
        for (&px, &py) in tool
            .sand
            .positions_x()
            .iter()
            .zip(tool.sand.positions_y().iter())
        {
            painter.circle_filled(cell_to_screen(px, py), 1.3_f32, sand_color);
        }
    }

    if tool.state.barrier_enabled || tool.state.lens_enabled {
        let det_nx = ((tool.state.detector_x as f64) + 0.5) * inv_grid;
        painter.line_segment(
            [to_screen(det_nx, 0.02), to_screen(det_nx, 0.98)],
            Stroke::new(1.3_f32, palette.success),
        );
    }

    for &[cx, cy] in &tool.state.custom_clamps {
        painter.circle_filled(to_screen(cx, cy), 3.4_f32, palette.warning);
    }

    let drv_pos = to_screen(tool.state.driver_x, tool.state.driver_y);
    painter.circle_stroke(drv_pos, 5.0_f32, Stroke::new(1.8_f32, palette.axis_x));
    let pkp_pos = to_screen(tool.state.pickup_x, tool.state.pickup_y);
    painter.circle_stroke(pkp_pos, 4.5_f32, Stroke::new(1.8_f32, palette.axis_y));
    painter.circle_filled(pkp_pos, 1.8_f32, palette.axis_y);
}

fn draw_secondary_analysis_plot(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    match tool.state.secondary_plot {
        SecondaryPlotMode::DetectorCrossSection => draw_detector_cross_section_plot(tool, ui),
        SecondaryPlotMode::RadialFftSpectrum => draw_radial_fft_plot(tool, ui),
        SecondaryPlotMode::PhononDispersion => {
            #[cfg(feature = "quantum")]
            super::metamaterial::draw_phonon_dispersion_plot(tool, ui);
            #[cfg(not(feature = "quantum"))]
            draw_radial_fft_plot(tool, ui);
        }
    }
}

fn draw_detector_cross_section_plot(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    ui.label(format!(
        "Detector Intensity Cross-Section I(y) at x = {}",
        tool.state.detector_x
    ));
    let peak_i = tool
        .spectral
        .detector_buf
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let pts: PlotPoints = tool
        .spectral
        .detector_buf
        .iter()
        .enumerate()
        .map(|(y, &val)| [y as f64, if val.is_finite() { val } else { 0.0 }])
        .collect();
    Plot::new("chladni_detector_plot")
        .allow_boxed_zoom(false)
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new("Detector I(y)", pts)
                    .color(palette.series_color(2))
                    .width(2.0_f32),
            );
            overlay_young_reference(tool, plot_ui, palette, peak_i);
            tool.render.callout_manager.render_on_plot(plot_ui);
        });
}

fn overlay_young_reference(
    tool: &ChladniWaveTankTool,
    plot_ui: &mut egui_plot::PlotUi<'_>,
    palette: SemanticPalette,
    peak_i: f64,
) {
    if !tool.state.barrier_enabled || tool.state.wave_speed <= 0.0 {
        return;
    }
    let lam = tool.state.wave_speed / tool.state.driver_frequency.max(1.0e-3);
    let d_scr = (tool.state.detector_x.saturating_sub(tool.state.barrier_x)).max(1) as f64;
    let dy = young_double_slit_fringe_spacing(lam, tool.state.slit_separation, d_scr);
    let cy = ((GRID_SIZE - 1) as f64) * 0.5;
    let marker_c = palette.warning;
    plot_ui.vline(VLine::new("Young +1", cy + dy).color(marker_c));
    plot_ui.vline(VLine::new("Young -1", cy - dy).color(marker_c));
    if tool.state.slit_count == 2 && peak_i > 1.0e-12 {
        let half_d = 0.5 * tool.state.slit_separation;
        let young_pts: PlotPoints = (0..GRID_SIZE)
            .map(|y| {
                let yrel = (y as f64) - cy;
                let r1 = (d_scr * d_scr + (yrel - half_d) * (yrel - half_d)).sqrt();
                let r2 = (d_scr * d_scr + (yrel + half_d) * (yrel + half_d)).sqrt();
                let delta = std::f64::consts::PI * (r2 - r1) / lam;
                let env = (-0.5 * (yrel / (0.38 * GRID_SIZE as f64)).powi(2)).exp();
                [y as f64, peak_i * env * delta.cos().powi(2)]
            })
            .collect();
        plot_ui.line(
            Line::new("Young Analytic I(y)", young_pts)
                .color(marker_c)
                .width(1.4_f32),
        );
    }
}

fn draw_radial_fft_plot(tool: &mut ChladniWaveTankTool, ui: &mut egui::Ui) {
    let palette = SemanticPalette::from_visuals(ui.visuals());
    ui.label("2D FFT Azimuthal Radial Spectrum S(|k|) — Click eigenmode line to lock");
    let (modes, count) = tool.active_eigenmodes();
    let dom_len = tool.domain_physical_length();
    let max_k = (GRID_SIZE / 2) as f64;
    let pts: PlotPoints = tool
        .spectral
        .radial_spectrum
        .iter()
        .enumerate()
        .skip(1)
        .map(|(k, &val)| [k as f64, if val.is_finite() { val } else { 0.0 }])
        .collect();
    let mut ptr_k = None;
    let plot_resp = Plot::new("chladni_fft_plot")
        .allow_boxed_zoom(false)
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new("Radial |F(k)|", pts)
                    .color(palette.series_color(0))
                    .width(2.0_f32),
            );
            if tool.spectral.dominant_peak.k_radial > 0.0 {
                plot_ui.vline(
                    VLine::new("Dominant |k|", tool.spectral.dominant_peak.k_radial)
                        .color(palette.series_color(1)),
                );
            }
            for m in modes[..count].iter().take(10) {
                let k_bin = m.fft_radial_bin(GRID_SIZE, dom_len);
                if (0.2..=max_k).contains(&k_bin) {
                    plot_ui.vline(
                        VLine::new(format!("f({},{})", m.m, m.n), k_bin)
                            .color(palette.accent.gamma_multiply(0.55))
                            .style(egui_plot::LineStyle::Dashed { length: 4.0 }),
                    );
                }
            }
            tool.render.callout_manager.render_on_plot(plot_ui);
            ptr_k = plot_ui.pointer_coordinate().map(|c| c.x);
        });
    let hovered_mode = ptr_k.and_then(|kx| {
        modes[..count]
            .iter()
            .find(|m| (m.fft_radial_bin(GRID_SIZE, dom_len) - kx).abs() <= 1.5)
            .map(|m| (m.m, m.n, m.frequency_hz))
    });
    handle_radial_fft_hover_and_click(tool, ui, plot_resp.response, ptr_k, hovered_mode);
}

fn handle_radial_fft_hover_and_click(
    tool: &mut ChladniWaveTankTool,
    ui: &egui::Ui,
    response: egui::Response,
    ptr_k: Option<f64>,
    hovered_mode: Option<(usize, usize, f64)>,
) {
    if let Some(kx) = ptr_k {
        if response.clicked() {
            let ctx = ui.ctx().clone();
            let _ = tool.lock_nearest_fft_eigenmode(kx, Some(&ctx));
            crate::accessibility::mark_tooltip_announced(&ctx, response.id);
            return;
        }
    }
    if let Some((mm, nn, freq_hz)) = hovered_mode {
        response.accessible_hover_text_with(|| {
            format!(
                "Eigenmode ({mm}, {nn}): {freq_hz:.3} Hz — Click to lock resonance & snap antinode"
            )
        });
    } else {
        let id = response.id;
        ui.ctx().data_mut(|d| {
            d.insert_temp(id.with(crate::accessibility::TOOLTIP_DISMISSED_KEY), false);
            d.insert_temp(id.with(crate::accessibility::TOOLTIP_ANNOUNCED_KEY), false);
        });
    }
}

fn upload_wave_texture(tool: &mut ChladniWaveTankTool, ctx: &egui::Context) {
    populate_field_pixels(
        &tool.solver,
        tool.state.colormap,
        &mut tool.render.rgba_pixels,
    );
    let image = ColorImage {
        size: [GRID_SIZE, GRID_SIZE],
        pixels: tool.render.rgba_pixels.clone(),
        ..Default::default()
    };
    if let Some(tex) = &mut tool.render.texture {
        tex.set(image, TextureOptions::LINEAR);
    } else {
        tool.render.texture =
            Some(ctx.load_texture("chladni_wave_tank_tex", image, TextureOptions::LINEAR));
    }
}
