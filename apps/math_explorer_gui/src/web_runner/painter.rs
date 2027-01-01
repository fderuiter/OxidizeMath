//! `egui_glow` WebGL2/WebGL1 painter and DPR-aware canvas sizing for the custom WASM runner.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use eframe::egui;
use egui_glow::glow;
use std::sync::Arc;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::HtmlCanvasElement;

/// WebGL2/WebGL1 painter wrapping [`egui_glow::Painter`].
pub(crate) struct WebGlPainter {
    canvas: HtmlCanvasElement,
    painter: egui_glow::Painter,
    destroyed: bool,
}

impl WebGlPainter {
    /// Initializes a WebGL2 (falling back to WebGL1) `egui_glow::Painter` on `canvas`.
    pub(crate) fn new(canvas: HtmlCanvasElement) -> Result<Self, JsValue> {
        let (gl, shader_prefix) = init_glow_context(&canvas)
            .ok_or_else(|| JsValue::from_str("WebGL2/WebGL1 rendering context unavailable"))?;
        #[allow(clippy::arc_with_non_send_sync)]
        let gl = Arc::new(gl);
        let painter = egui_glow::Painter::new(gl, shader_prefix, None, true)
            .map_err(|err| JsValue::from_str(&format!("Error starting glow painter: {err}")))?;
        Ok(Self {
            canvas,
            painter,
            destroyed: false,
        })
    }

    /// Returns the maximum texture side supported by the active WebGL context.
    pub(crate) fn max_texture_side(&self) -> usize {
        self.painter.max_texture_side()
    }

    /// Synchronizes canvas backing-store dimensions with CSS layout size and device pixel ratio.
    pub(crate) fn sync_canvas_size(&self) -> (egui::Vec2, f32) {
        let dpr = native_pixels_per_point();
        let rect = self.canvas.get_bounding_client_rect();
        let css_w = rect.width().max(1.0) as f32;
        let css_h = rect.height().max(1.0) as f32;
        let max_side = self.max_texture_side().max(1) as f32;
        let target_w = (css_w * dpr).round().clamp(1.0, max_side) as u32;
        let target_h = (css_h * dpr).round().clamp(1.0, max_side) as u32;
        if self.canvas.width() != target_w {
            self.canvas.set_width(target_w);
        }
        if self.canvas.height() != target_h {
            self.canvas.set_height(target_h);
        }
        (egui::vec2(css_w, css_h), dpr)
    }

    /// Uploads textures, clears the framebuffer, paints primitives, and frees retired textures.
    pub(crate) fn paint_and_update_textures(
        &mut self,
        clear_color: [f32; 4],
        clipped_primitives: &[egui::ClippedPrimitive],
        pixels_per_point: f32,
        textures_delta: &mut egui::TexturesDelta,
    ) {
        for (id, image_deltas) in textures_delta.set.drain() {
            for image_delta in image_deltas {
                self.painter.set_texture(id, &image_delta);
            }
        }
        let dims = [self.canvas.width(), self.canvas.height()];
        if dims[0] > 0 && dims[1] > 0 {
            egui_glow::painter::clear(self.painter.gl(), dims, clear_color);
            self.painter
                .paint_primitives(dims, pixels_per_point, clipped_primitives);
        }
        for id in textures_delta.free.drain() {
            self.painter.free_texture(id);
        }
    }

    /// Releases GPU shaders, buffers, and textures (idempotent).
    pub(crate) fn destroy(&mut self) {
        if !self.destroyed {
            self.destroyed = true;
            self.painter.destroy();
        }
    }
}

impl Drop for WebGlPainter {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// Returns the browser `devicePixelRatio` clamped to a positive finite value.
pub(crate) fn native_pixels_per_point() -> f32 {
    let dpr = web_sys::window().map_or(1.0, |w| w.device_pixel_ratio());
    if dpr.is_finite() && dpr > 0.0 {
        dpr as f32
    } else {
        1.0
    }
}

fn init_glow_context(canvas: &HtmlCanvasElement) -> Option<(glow::Context, &'static str)> {
    init_webgl2(canvas).or_else(|| init_webgl1(canvas))
}

fn init_webgl2(canvas: &HtmlCanvasElement) -> Option<(glow::Context, &'static str)> {
    let ctx = canvas.get_context("webgl2").ok().flatten()?;
    let gl2 = ctx.dyn_into::<web_sys::WebGl2RenderingContext>().ok()?;
    Some((glow::Context::from_webgl2_context(gl2), ""))
}

fn init_webgl1(canvas: &HtmlCanvasElement) -> Option<(glow::Context, &'static str)> {
    let ctx = canvas.get_context("webgl").ok().flatten()?;
    let gl1 = ctx.dyn_into::<web_sys::WebGlRenderingContext>().ok()?;
    Some((glow::Context::from_webgl1_context(gl1), ""))
}
