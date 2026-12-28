//! Browser input state accumulation and key/pointer/touch/wheel translation to `egui::RawInput`.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use eframe::egui;

/// Accumulates DOM input events between animation frames.
pub(crate) struct WebInputState {
    pub(crate) raw: egui::RawInput,
    pub(crate) modifiers: egui::Modifiers,
    pub(crate) primary_touch_id: Option<i32>,
    pub(crate) last_touch_pos: Option<egui::Pos2>,
}

impl Default for WebInputState {
    fn default() -> Self {
        Self {
            raw: egui::RawInput {
                focused: true,
                ..Default::default()
            },
            modifiers: egui::Modifiers::NONE,
            primary_touch_id: None,
            last_touch_pos: None,
        }
    }
}

impl WebInputState {
    /// Builds the `egui::RawInput` for the upcoming frame and drains queued events.
    pub(crate) fn take_frame_input(
        &mut self,
        canvas_size_points: egui::Vec2,
        native_ppp: f32,
        now_sec: f64,
        max_texture_side: usize,
    ) -> egui::RawInput {
        self.raw.time = Some(now_sec);
        self.raw.max_texture_side = Some(max_texture_side);
        self.raw.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            canvas_size_points,
        ));
        self.raw
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(native_ppp);
        self.raw.take()
    }

    /// Updates tracked focus state and emits `egui::Event::WindowFocused`.
    pub(crate) fn set_focus(&mut self, focused: bool) {
        if self.raw.focused != focused {
            self.raw.focused = focused;
            // `egui` drops held modifiers on focus loss, so mirror that here.
            self.modifiers = egui::Modifiers::NONE;
            self.raw.events.push(egui::Event::WindowFocused(focused));
        }
    }

    /// Updates tracked modifier state and emits `egui::Event::ModifiersChanged` when it changes.
    pub(crate) fn set_modifiers(&mut self, modifiers: egui::Modifiers) {
        if self.modifiers != modifiers {
            self.modifiers = modifiers;
            self.raw
                .events
                .push(egui::Event::ModifiersChanged(modifiers));
        }
    }
}

/// Converts a browser `MouseEvent` client coordinate into canvas-local logical points.
pub(crate) fn pos_from_client(
    canvas: &web_sys::HtmlCanvasElement,
    client_x: f64,
    client_y: f64,
    zoom_factor: f32,
) -> egui::Pos2 {
    let rect = canvas.get_bounding_client_rect();
    let zoom = if zoom_factor.is_finite() && zoom_factor > 0.0 {
        zoom_factor
    } else {
        1.0
    };
    egui::pos2(
        ((client_x - rect.left()) as f32) / zoom,
        ((client_y - rect.top()) as f32) / zoom,
    )
}

/// Maps a DOM mouse button index (`0..=4`) to [`egui::PointerButton`].
pub(crate) fn pointer_button_from_dom(button: i16) -> Option<egui::PointerButton> {
    match button {
        0 => Some(egui::PointerButton::Primary),
        1 => Some(egui::PointerButton::Middle),
        2 => Some(egui::PointerButton::Secondary),
        3 => Some(egui::PointerButton::Extra1),
        4 => Some(egui::PointerButton::Extra2),
        _ => None,
    }
}

/// Extracts [`egui::Modifiers`] from a `KeyboardEvent`.
pub(crate) fn modifiers_from_kb(event: &web_sys::KeyboardEvent) -> egui::Modifiers {
    let ctrl = event.ctrl_key();
    let meta = event.meta_key();
    egui::Modifiers {
        alt: event.alt_key(),
        ctrl,
        shift: event.shift_key(),
        mac_cmd: meta,
        command: ctrl || meta,
    }
}

/// Extracts [`egui::Modifiers`] from a `MouseEvent`.
pub(crate) fn modifiers_from_mouse(event: &web_sys::MouseEvent) -> egui::Modifiers {
    let ctrl = event.ctrl_key();
    let meta = event.meta_key();
    egui::Modifiers {
        alt: event.alt_key(),
        ctrl,
        shift: event.shift_key(),
        mac_cmd: meta,
        command: ctrl || meta,
    }
}

/// Translates a DOM `KeyboardEvent.key` string to an [`egui::Key`].
pub(crate) fn translate_key(key: &str) -> Option<egui::Key> {
    match key {
        "ArrowDown" => Some(egui::Key::ArrowDown),
        "ArrowLeft" => Some(egui::Key::ArrowLeft),
        "ArrowRight" => Some(egui::Key::ArrowRight),
        "ArrowUp" => Some(egui::Key::ArrowUp),
        "Escape" => Some(egui::Key::Escape),
        "Tab" => Some(egui::Key::Tab),
        "Backspace" => Some(egui::Key::Backspace),
        "Enter" => Some(egui::Key::Enter),
        " " => Some(egui::Key::Space),
        "Insert" => Some(egui::Key::Insert),
        "Delete" => Some(egui::Key::Delete),
        "Home" => Some(egui::Key::Home),
        "End" => Some(egui::Key::End),
        "PageUp" => Some(egui::Key::PageUp),
        "PageDown" => Some(egui::Key::PageDown),
        "-" => Some(egui::Key::Minus),
        "+" | "=" => Some(egui::Key::Equals),
        "/" => Some(egui::Key::Slash),
        "?" => Some(egui::Key::Questionmark),
        "[" => Some(egui::Key::OpenBracket),
        "]" => Some(egui::Key::CloseBracket),
        _ => translate_alnum_or_fn_key(key),
    }
}

fn translate_alnum_or_fn_key(key: &str) -> Option<egui::Key> {
    if let Some(rest) = key.strip_prefix('F') {
        return match rest {
            "1" => Some(egui::Key::F1),
            "2" => Some(egui::Key::F2),
            "3" => Some(egui::Key::F3),
            "4" => Some(egui::Key::F4),
            "5" => Some(egui::Key::F5),
            "6" => Some(egui::Key::F6),
            "7" => Some(egui::Key::F7),
            "8" => Some(egui::Key::F8),
            "9" => Some(egui::Key::F9),
            "10" => Some(egui::Key::F10),
            "11" => Some(egui::Key::F11),
            "12" => Some(egui::Key::F12),
            _ => None,
        };
    }
    if key.len() == 1 {
        let ch = key.as_bytes()[0].to_ascii_uppercase();
        return egui::Key::from_name(std::str::from_utf8(&[ch]).ok()?);
    }
    None
}

/// Returns `true` when `key` represents printable character text (not a control name).
pub(crate) fn is_printable_key(key: &str, mods: &egui::Modifiers) -> bool {
    !mods.ctrl && !mods.mac_cmd && !mods.alt && key.chars().count() == 1
}

/// Converts a `WheelEvent` into an `egui::Event::MouseWheel`.
pub(crate) fn translate_wheel(event: &web_sys::WheelEvent) -> egui::Event {
    let unit = match event.delta_mode() {
        web_sys::WheelEvent::DOM_DELTA_PIXEL => egui::MouseWheelUnit::Point,
        web_sys::WheelEvent::DOM_DELTA_LINE => egui::MouseWheelUnit::Line,
        web_sys::WheelEvent::DOM_DELTA_PAGE => egui::MouseWheelUnit::Page,
        _ => egui::MouseWheelUnit::Point,
    };
    let delta = egui::vec2(-event.delta_x() as f32, -event.delta_y() as f32);
    let modifiers = modifiers_from_mouse(event);
    egui::Event::MouseWheel {
        unit,
        delta,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers,
    }
}
