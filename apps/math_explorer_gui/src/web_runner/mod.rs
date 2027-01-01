//! Custom WebAssembly runner replacing `eframe::WebRunner` with `egui_glow` + `accesskit_consumer`.
//!
//! Preserves `#the_canvas_id` `:focus-visible` styling (never sets `outline: none`), keeps
//! `egui::Options::screen_reader = false` on cold boot, projects post-pass `AccessKit` diffs
//! into open Shadow DOM via [`a11y_dom::ShadowDomA11yAdapter`], and maintains full parity with
//! IME, clipboard, touch, pointer, wheel, `localStorage`, and WebGL context recovery flows.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
mod a11y_dom;
mod a11y_dom_attrs;
mod a11y_dom_events;
#[cfg(all(test, target_arch = "wasm32"))]
mod a11y_dom_ime_aria_wasm_tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod a11y_dom_wasm_tests;
mod events;
mod input;
mod painter;
#[cfg(all(test, target_arch = "wasm32"))]
mod pointer_clipboard_wasm_tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod rollback_ime_zoom_wasm_tests;
mod storage;
#[cfg(test)]
mod tests;
mod text_agent;

use crate::app::MathExplorerApp;
use eframe::{egui, App, Storage};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::time::Duration;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::HtmlCanvasElement;

/// Summary of a captured WebAssembly panic for `reload.js` error reporting.
#[derive(Clone, Debug)]
pub(crate) struct PanicSummary {
    message: String,
    callstack: String,
}

impl PanicSummary {
    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }

    pub(crate) fn callstack(&self) -> String {
        self.callstack.clone()
    }
}

type RepaintHook = Rc<dyn Fn(Duration)>;

thread_local! {
    static LAST_PANIC: RefCell<Option<PanicSummary>> = const { RefCell::new(None) };
    static PANIC_HOOK_INSTALLED: Cell<bool> = const { Cell::new(false) };
    static REPAINT_HOOK: RefCell<Option<RepaintHook>> = const { RefCell::new(None) };
}

fn install_panic_capture() {
    PANIC_HOOK_INSTALLED.with(|installed| {
        if installed.replace(true) {
            return;
        }
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = info.to_string();
            LAST_PANIC.with(|slot| {
                *slot.borrow_mut() = Some(PanicSummary {
                    message: msg,
                    callstack: String::new(),
                });
            });
            prev(info);
        }));
    });
}

pub(crate) struct RunnerCore {
    pub(crate) egui_ctx: egui::Context,
    pub(crate) app: MathExplorerApp,
    pub(crate) frame: eframe::Frame,
    pub(crate) storage: storage::WebLocalStorage,
    pub(crate) painter: painter::WebGlPainter,
    pub(crate) input: input::WebInputState,
    pub(crate) text_agent: text_agent::TextAgent,
    pub(crate) a11y_dom: a11y_dom::ShadowDomA11yAdapter,
    pub(crate) canvas: HtmlCanvasElement,
    last_save_sec: f64,
    raf_id: Option<i32>,
    raf_pending: bool,
    timeout_id: Option<i32>,
    timeout_deadline_sec: Option<f64>,
    raf_closure: Closure<dyn FnMut()>,
    timeout_closure: Closure<dyn FnMut()>,
}

impl RunnerCore {
    pub(crate) fn cancel_timeout(&mut self) {
        self.timeout_deadline_sec = None;
        if let (Some(win), Some(id)) = (web_sys::window(), self.timeout_id.take()) {
            win.clear_timeout_with_handle(id);
        }
    }

    pub(crate) fn request_repaint(&mut self) {
        self.cancel_timeout();
        if !self.raf_pending {
            if let Some(id) = schedule_raf(&self.raf_closure) {
                self.raf_pending = true;
                self.raf_id = Some(id);
            }
        }
    }

    pub(crate) fn request_repaint_after(&mut self, delay: Duration) {
        if delay == Duration::MAX {
            return;
        }
        if delay.is_zero() {
            self.request_repaint();
            return;
        }
        if self.raf_pending {
            return;
        }
        let delay_ms = delay.as_millis().clamp(1, i32::MAX as u128) as i32;
        let deadline = now_sec() + f64::from(delay_ms) * 1e-3;
        if self
            .timeout_deadline_sec
            .is_some_and(|existing| existing <= deadline)
        {
            return;
        }
        self.cancel_timeout();
        if let Some(id) = schedule_timeout(&self.timeout_closure, delay_ms) {
            self.timeout_id = Some(id);
            self.timeout_deadline_sec = Some(deadline);
        }
    }

    pub(crate) fn save_now(&mut self) {
        self.app.save(&mut self.storage);
        self.storage.flush();
        self.last_save_sec = now_sec();
    }

    fn run_frame(&mut self) {
        self.raf_pending = false;
        self.raf_id = None;
        self.cancel_timeout();
        let (canvas_pts, dpr) = self.painter.sync_canvas_size();
        let now = now_sec();
        let raw_input =
            self.input
                .take_frame_input(canvas_pts, dpr, now, self.painter.max_texture_side());
        let mut full_output = self
            .egui_ctx
            .run_ui(raw_input, |ui| self.app.ui(ui, &mut self.frame));
        crate::app::theme::sync_theme_with_storage(
            &mut self.app,
            &self.egui_ctx,
            Some(&mut self.storage),
        );
        self.handle_platform_output(full_output.platform_output);
        let primitives = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let clear_color = self.app.clear_color(&self.egui_ctx.global_style().visuals);
        self.painter.paint_and_update_textures(
            clear_color,
            &primitives,
            full_output.pixels_per_point,
            &mut full_output.textures_delta,
        );
        if now - self.last_save_sec >= self.app.auto_save_interval().as_secs_f64() {
            self.save_now();
        }
        if let Some(min_delay) = full_output
            .viewport_output
            .values()
            .map(|v| v.repaint_delay)
            .min()
        {
            self.request_repaint_after(min_delay);
        }
    }

    fn handle_platform_output(&mut self, output: egui::PlatformOutput) {
        let zoom_factor = self.egui_ctx.zoom_factor();
        if let Some(update) = output.accesskit_update {
            self.a11y_dom.apply_update(update, zoom_factor);
        }
        self.text_agent
            .update_ime(output.ime, &self.canvas, zoom_factor);
        apply_cursor_icon(&self.canvas, output.cursor_icon);
        for cmd in output.commands {
            match cmd {
                egui::OutputCommand::CopyText(text) => copy_text_to_clipboard(&text),
                egui::OutputCommand::OpenUrl(open) => open_browser_url(&open.url, open.new_tab),
                // Browsers expose neither image copy here nor an X11-style PRIMARY selection.
                egui::OutputCommand::CopyImage(_)
                | egui::OutputCommand::TextSelectionSettled(_) => {}
            }
        }
    }
}

impl Drop for RunnerCore {
    fn drop(&mut self) {
        self.cancel_timeout();
        self.raf_pending = false;
        if let (Some(win), Some(id)) = (web_sys::window(), self.raf_id.take()) {
            let _ = win.cancel_animation_frame(id);
        }
    }
}

/// Custom WebAssembly session runner owning `egui_glow`, DOM listeners, IME, and Shadow DOM A11y.
#[derive(Clone)]
pub(crate) struct WebRunner {
    core: Rc<RefCell<Option<RunnerCore>>>,
    listeners: Rc<RefCell<Vec<events::ListenerHandle>>>,
    resize: Rc<RefCell<Option<events::ResizeHandle>>>,
}

impl WebRunner {
    /// Creates an idle [`WebRunner`] and installs panic capture for `reload.js`.
    pub(crate) fn new() -> Self {
        install_panic_capture();
        Self {
            core: Rc::new(RefCell::new(None)),
            listeners: Rc::new(RefCell::new(Vec::new())),
            resize: Rc::new(RefCell::new(None)),
        }
    }

    /// Initializes WebGL, `egui::Context` with `AccessKit` enabled and `screen_reader = false`,
    /// Shadow DOM mirror, IME agent, and DOM listeners without forcing `outline: none`.
    pub(crate) async fn start<F>(
        &self,
        canvas: HtmlCanvasElement,
        app_creator: F,
    ) -> Result<(), JsValue>
    where
        F: FnOnce(&eframe::CreationContext<'_>) -> MathExplorerApp,
    {
        self.destroy();
        canvas.set_tab_index(0);

        let window = web_sys::window().ok_or_else(|| JsValue::from_str("Missing window"))?;
        let painter = painter::WebGlPainter::new(canvas.clone())?;
        let egui_ctx = egui::Context::default();
        egui_ctx.enable_accesskit();
        egui_ctx.options_mut(|o| o.screen_reader = false);

        let storage = storage::WebLocalStorage;
        let mut cc = eframe::CreationContext::_new_kittest(egui_ctx.clone());
        cc.storage = Some(&storage);
        let app = app_creator(&cc);

        let text_agent = text_agent::TextAgent::attach(&self.core, canvas.get_root_node())?;
        let a11y_dom = a11y_dom::ShadowDomA11yAdapter::attach(
            &canvas,
            Some(text_agent.input_element().clone()),
            &self.core,
        )?;
        a11y_dom.set_shadow_focus_engaged(false);

        let core_weak = Rc::downgrade(&self.core);
        let core_instance = RunnerCore {
            egui_ctx,
            app,
            frame: eframe::Frame::_new_kittest(),
            storage,
            painter,
            input: input::WebInputState::default(),
            text_agent,
            a11y_dom,
            canvas: canvas.clone(),
            last_save_sec: now_sec(),
            raf_id: None,
            raf_pending: false,
            timeout_id: None,
            timeout_deadline_sec: None,
            raf_closure: make_raf_closure(core_weak.clone()),
            timeout_closure: make_timeout_closure(core_weak),
        };
        let resize_handle = events::install_resize_observer(&canvas, &self.core)?;
        let dom_handles = events::install_dom_listeners(&window, &canvas, &self.core)?;

        install_repaint_hook(&self.core, &core_instance.egui_ctx);
        *self.core.borrow_mut() = Some(core_instance);
        *self.resize.borrow_mut() = Some(resize_handle);
        *self.listeners.borrow_mut() = dom_handles;

        if let Some(runner) = self.core.borrow_mut().as_mut() {
            runner.request_repaint();
        }
        Ok(())
    }

    /// Borrows the running [`MathExplorerApp`] and its [`egui::Context`] mutably (used by WebGL recovery).
    pub(crate) fn with_app_and_ctx_mut<R>(
        &self,
        f: impl FnOnce(&mut MathExplorerApp, &egui::Context) -> R,
    ) -> Option<R> {
        let mut guard = self.core.try_borrow_mut().ok()?;
        guard.as_mut().map(|c| f(&mut c.app, &c.egui_ctx))
    }

    /// Returns `true` if a panic was captured during the session.
    pub(crate) fn has_panicked(&self) -> bool {
        LAST_PANIC.with(|slot| slot.borrow().is_some())
    }

    /// Returns the captured panic summary, if any.
    pub(crate) fn panic_summary(&self) -> Option<PanicSummary> {
        LAST_PANIC.with(|slot| slot.borrow().clone())
    }

    /// Cancels animation frames, unsubscribes all DOM listeners, removes IME/Shadow DOM nodes,
    /// and destroys the `egui_glow::Painter`.
    pub(crate) fn destroy(&self) {
        REPAINT_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
        if let Some(resize) = self.resize.borrow_mut().take() {
            resize.disconnect();
        }
        for handle in self.listeners.borrow_mut().drain(..) {
            handle.unsubscribe();
        }
        if let Some(mut core) = self.core.borrow_mut().take() {
            core.cancel_timeout();
            if let (Some(win), Some(id)) = (web_sys::window(), core.raf_id.take()) {
                let _ = win.cancel_animation_frame(id);
            }
            core.text_agent.destroy();
            core.a11y_dom.destroy();
            core.painter.destroy();
        }
    }
}

fn install_repaint_hook(core: &Rc<RefCell<Option<RunnerCore>>>, egui_ctx: &egui::Context) {
    let core_weak = Rc::downgrade(core);
    let repaint_hook: RepaintHook = Rc::new(move |delay: Duration| {
        if let Some(core_rc) = core_weak.upgrade() {
            if let Ok(mut guard) = core_rc.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.request_repaint_after(delay);
                }
            }
        }
    });
    REPAINT_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(repaint_hook);
    });
    egui_ctx.set_request_repaint_callback(|info| {
        REPAINT_HOOK.with(|slot| {
            if let Some(cb) = slot.borrow().as_ref() {
                cb(info.delay);
            }
        });
    });
}

pub(crate) fn push_event_and_repaint(core: &Rc<RefCell<Option<RunnerCore>>>, event: egui::Event) {
    if let Ok(mut guard) = core.try_borrow_mut() {
        if let Some(runner) = guard.as_mut() {
            runner.input.raw.events.push(event);
            runner.request_repaint();
        }
    }
}

fn make_raf_closure(core: Weak<RefCell<Option<RunnerCore>>>) -> Closure<dyn FnMut()> {
    Closure::wrap(Box::new(move || {
        if let Some(core_rc) = core.upgrade() {
            if let Ok(mut guard) = core_rc.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.run_frame();
                }
            }
        }
    }) as Box<dyn FnMut()>)
}

fn make_timeout_closure(core: Weak<RefCell<Option<RunnerCore>>>) -> Closure<dyn FnMut()> {
    Closure::wrap(Box::new(move || {
        if let Some(core_rc) = core.upgrade() {
            if let Ok(mut guard) = core_rc.try_borrow_mut() {
                if let Some(runner) = guard.as_mut() {
                    runner.timeout_id = None;
                    runner.timeout_deadline_sec = None;
                    runner.request_repaint();
                }
            }
        }
    }) as Box<dyn FnMut()>)
}

fn schedule_raf(cb: &Closure<dyn FnMut()>) -> Option<i32> {
    let win = web_sys::window()?;
    win.request_animation_frame(cb.as_ref().unchecked_ref())
        .ok()
}

fn schedule_timeout(cb: &Closure<dyn FnMut()>, delay_ms: i32) -> Option<i32> {
    let win = web_sys::window()?;
    win.set_timeout_with_callback_and_timeout_and_arguments_0(cb.as_ref().unchecked_ref(), delay_ms)
        .ok()
}

fn now_sec() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map_or(0.0, |p| p.now() * 1e-3)
}

fn apply_cursor_icon(canvas: &HtmlCanvasElement, icon: egui::CursorIcon) {
    let css = match icon {
        egui::CursorIcon::Default => "default",
        egui::CursorIcon::None => "none",
        egui::CursorIcon::PointingHand => "pointer",
        egui::CursorIcon::Text => "text",
        egui::CursorIcon::Grab => "grab",
        egui::CursorIcon::Grabbing => "grabbing",
        egui::CursorIcon::ResizeHorizontal => "ew-resize",
        egui::CursorIcon::ResizeVertical => "ns-resize",
        egui::CursorIcon::Crosshair => "crosshair",
        egui::CursorIcon::NotAllowed => "not-allowed",
        egui::CursorIcon::Wait | egui::CursorIcon::Progress => "wait",
        _ => "default",
    };
    let _ = canvas.style().set_property("cursor", css);
}

fn copy_text_to_clipboard(text: &str) {
    let _ = plot_workbench::export::copy_text_to_clipboard(text);
}

fn open_browser_url(url: &str, new_tab: bool) {
    if let Some(win) = web_sys::window() {
        let target = if new_tab { "_blank" } else { "_self" };
        let _ = win.open_with_url_and_target(url, target);
    }
}
