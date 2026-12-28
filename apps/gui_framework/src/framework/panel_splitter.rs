//! Shared focusable WAI-ARIA `Role::Splitter` widget for resizable side and bottom panels.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use eframe::egui;

/// Coarse keyboard, AccessKit, and single-pointer nudge step in logical pixels.
pub const PANEL_SPLITTER_COARSE_STEP: f32 = 24.0;
/// Fine Shift+Arrow keyboard resize step in logical pixels.
pub const PANEL_SPLITTER_FINE_STEP: f32 = 4.0;

/// Which edge of a panel carries the interactive splitter handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelSplitterEdge {
    /// Right edge of a left-docked side panel (dragging right widens the panel).
    LeftPanelRightEdge,
    /// Left edge of a right-docked side panel (dragging left widens the panel).
    RightPanelLeftEdge,
    /// Top edge of a bottom-docked panel (dragging up increases panel height).
    BottomPanelTopEdge,
}

impl PanelSplitterEdge {
    pub(super) fn is_vertical_bar(self) -> bool {
        matches!(self, Self::LeftPanelRightEdge | Self::RightPanelLeftEdge)
    }

    fn orientation(self) -> egui::accesskit::Orientation {
        if self.is_vertical_bar() {
            egui::accesskit::Orientation::Vertical
        } else {
            egui::accesskit::Orientation::Horizontal
        }
    }

    fn current_size(self, panel_rect: egui::Rect) -> f32 {
        if self.is_vertical_bar() {
            panel_rect.width()
        } else {
            panel_rect.height()
        }
    }

    fn cursor_icon(self) -> egui::CursorIcon {
        if self.is_vertical_bar() {
            egui::CursorIcon::ResizeHorizontal
        } else {
            egui::CursorIcon::ResizeVertical
        }
    }

    fn track_rect(self, r: egui::Rect, grab: f32) -> egui::Rect {
        match self {
            Self::LeftPanelRightEdge => {
                egui::Rect::from_x_y_ranges((r.right() - grab)..=(r.right() + grab), r.y_range())
            }
            Self::RightPanelLeftEdge => {
                egui::Rect::from_x_y_ranges((r.left() - grab)..=(r.left() + grab), r.y_range())
            }
            Self::BottomPanelTopEdge => {
                egui::Rect::from_x_y_ranges(r.x_range(), (r.top() - grab)..=(r.top() + grab))
            }
        }
    }

    fn drag_size_from_pointer(self, r: egui::Rect, p: egui::Pos2) -> f32 {
        match self {
            Self::LeftPanelRightEdge => (p.x - r.left()).max(0.0),
            Self::RightPanelLeftEdge => (r.right() - p.x).max(0.0),
            Self::BottomPanelTopEdge => (r.bottom() - p.y).max(0.0),
        }
    }

    fn apply_size_to_rect(self, mut rect: egui::Rect, size: f32) -> egui::Rect {
        match self {
            Self::LeftPanelRightEdge => rect.max.x = rect.min.x + size,
            Self::RightPanelLeftEdge => rect.min.x = rect.max.x - size,
            Self::BottomPanelTopEdge => rect.min.y = rect.max.y - size,
        }
        rect
    }
}

/// Configuration for rendering a focusable panel resize splitter.
#[derive(Clone, Copy, Debug)]
pub struct PanelSplitterConfig<'a> {
    /// Persistent `egui::Id` of the panel whose `PanelState` is updated.
    pub panel_id: egui::Id,
    /// Rendered outer rectangle of the panel on the current frame.
    pub panel_rect: egui::Rect,
    /// Resizable edge of the panel.
    pub edge: PanelSplitterEdge,
    /// Accessible name exposed to AccessKit and live-region announcements.
    pub label: &'a str,
    /// Minimum allowed width or height in logical pixels.
    pub min_size: f32,
    /// Maximum allowed width or height in logical pixels.
    pub max_size: f32,
    /// Default width or height restored on `Home` or `Enter`.
    pub default_size: f32,
}

/// Returns the deterministic widget [`egui::Id`] for a panel's focusable splitter handle.
#[must_use]
pub fn panel_splitter_id(panel_id: egui::Id) -> egui::Id {
    panel_id.with("__resize")
}

/// Returns the [`egui::Id`] under which `egui` persists the state of a panel shown in `parent_ui`.
#[must_use]
pub fn panel_state_id(parent_ui: &egui::Ui, panel_id: egui::Id) -> egui::Id {
    parent_ui.scope_id().with(panel_id)
}

/// Loads the outer rectangle that `egui` persisted for the panel `panel_id` shown in `parent_ui`.
#[must_use]
pub fn load_panel_rect(parent_ui: &egui::Ui, panel_id: egui::Id) -> Option<egui::Rect> {
    let state_id = panel_state_id(parent_ui, panel_id);
    egui::containers::panel::PanelState::load(parent_ui.ctx(), state_id).map(|s| s.outer_rect)
}

/// Persists `new_size` into `egui`'s [`egui::containers::panel::PanelState`] for `panel_id`
/// shown in `parent_ui`.
pub fn persist_panel_size(
    parent_ui: &egui::Ui,
    panel_id: egui::Id,
    panel_rect: egui::Rect,
    edge: PanelSplitterEdge,
    new_size: f32,
) {
    let outer_rect = edge.apply_size_to_rect(panel_rect, new_size);
    let state_id = panel_state_id(parent_ui, panel_id);
    parent_ui.ctx().data_mut(|d| {
        d.insert_persisted(state_id, egui::containers::panel::PanelState { outer_rect });
    });
}

fn is_panel_splitter_modal_open(ctx: &egui::Context) -> bool {
    egui::Popup::is_any_open(ctx)
        || ctx.memory(|m| m.top_modal_layer().is_some())
        || plot_workbench::active_top_modal_layer(ctx).is_some()
        || ctx.data(|d| {
            d.get_temp::<bool>(egui::Id::unique("SHELL_MODAL_OR_SASH_FOCUSED"))
                .unwrap_or(false)
        })
}

fn clamp_bounds(cfg: &PanelSplitterConfig<'_>) -> (f32, f32, f32) {
    let min_s = cfg.min_size.max(16.0);
    let max_s = cfg.max_size.max(min_s);
    (min_s, max_s, cfg.default_size.clamp(min_s, max_s))
}

fn announce_panel_size(ctx: &egui::Context, label: &str, size: f32) {
    crate::accessibility::announce_live_status(ctx, format!("{label}: {} px", size.round() as i32));
}

enum SplitterKeyAction {
    Delta(f32),
    Reset,
}

fn classify_splitter_key(
    edge: PanelSplitterEdge,
    key: egui::Key,
    modifiers: egui::Modifiers,
) -> Option<SplitterKeyAction> {
    if modifiers.ctrl || modifiers.mac_cmd || modifiers.command || modifiers.alt {
        return None;
    }
    let step = if modifiers.shift {
        PANEL_SPLITTER_FINE_STEP
    } else {
        PANEL_SPLITTER_COARSE_STEP
    };
    let (grow, shrink) = match edge {
        PanelSplitterEdge::LeftPanelRightEdge => (
            matches!(key, egui::Key::ArrowRight | egui::Key::ArrowDown),
            matches!(key, egui::Key::ArrowLeft | egui::Key::ArrowUp),
        ),
        PanelSplitterEdge::RightPanelLeftEdge => (
            matches!(key, egui::Key::ArrowLeft | egui::Key::ArrowUp),
            matches!(key, egui::Key::ArrowRight | egui::Key::ArrowDown),
        ),
        PanelSplitterEdge::BottomPanelTopEdge => (
            matches!(key, egui::Key::ArrowUp | egui::Key::ArrowRight),
            matches!(key, egui::Key::ArrowDown | egui::Key::ArrowLeft),
        ),
    };
    if grow {
        Some(SplitterKeyAction::Delta(step))
    } else if shrink {
        Some(SplitterKeyAction::Delta(-step))
    } else if matches!(key, egui::Key::Home | egui::Key::Enter) && !modifiers.shift {
        Some(SplitterKeyAction::Reset)
    } else {
        None
    }
}

fn apply_keyboard_resize(
    ctx: &egui::Context,
    edge: PanelSplitterEdge,
    current: f32,
    bounds: (f32, f32, f32),
) -> (f32, bool, bool) {
    let (min_s, max_s, def_s) = bounds;
    let (mut next, mut consumed, mut arrow_pressed) = (current, false, false);
    ctx.input_mut(|input| {
        input.events.retain(|event| {
            let egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } = *event
            else {
                return true;
            };
            match classify_splitter_key(edge, key, modifiers) {
                Some(SplitterKeyAction::Delta(d)) => {
                    arrow_pressed = true;
                    next = (next + d).clamp(min_s, max_s);
                    consumed = true;
                    false
                }
                Some(SplitterKeyAction::Reset) => {
                    next = def_s;
                    consumed = true;
                    false
                }
                None => true,
            }
        });
    });
    (
        next,
        consumed && (next - current).abs() > 0.5,
        arrow_pressed,
    )
}

fn apply_accesskit_resize(
    ctx: &egui::Context,
    splitter_id: egui::Id,
    current: f32,
    min_s: f32,
    max_s: f32,
) -> (f32, bool) {
    use egui::accesskit::{Action, ActionData};
    let (mut next, mut requested) = (current, false);
    ctx.input(|input| {
        let inc = input.num_accesskit_action_requests(splitter_id, Action::Increment);
        let dec = input.num_accesskit_action_requests(splitter_id, Action::Decrement);
        if inc > 0 || dec > 0 {
            next =
                (next + (inc as f32 - dec as f32) * PANEL_SPLITTER_COARSE_STEP).clamp(min_s, max_s);
            requested = true;
        }
        for req in input.accesskit_action_requests(splitter_id, Action::SetValue) {
            if let Some(ActionData::NumericValue(val)) = &req.data {
                if val.is_finite() {
                    next = (*val as f32).clamp(min_s, max_s);
                    requested = true;
                }
            }
        }
    });
    (next, requested && (next - current).abs() > 0.5)
}

fn handle_pointer_drag(
    ctx: &egui::Context,
    resp: &egui::Response,
    cfg: &PanelSplitterConfig<'_>,
    current: f32,
    min_s: f32,
    max_s: f32,
) -> (f32, bool, bool) {
    let start_key = resp.id.with("panel_drag_start");
    if resp.drag_started_by(egui::PointerButton::Primary) {
        ctx.data_mut(|d| d.insert_temp(start_key, current));
        resp.request_focus();
    }
    if resp.dragged_by(egui::PointerButton::Primary) {
        if let Some(pointer) = resp.interact_pointer_pos() {
            let next = cfg
                .edge
                .drag_size_from_pointer(cfg.panel_rect, pointer)
                .clamp(min_s, max_s);
            return (next, (next - current).abs() > 0.5, false);
        }
    }
    if resp.drag_stopped() {
        let start = ctx.data_mut(|d| {
            let prev = d.get_temp::<f32>(start_key);
            d.remove::<f32>(start_key);
            prev
        });
        return (
            current,
            false,
            start.is_some_and(|s| (current - s).abs() > 0.5),
        );
    }
    (current, false, false)
}

fn register_splitter_a11y(
    ui: &egui::Ui,
    resp: &egui::Response,
    cfg: &PanelSplitterConfig<'_>,
    size: f32,
    min_s: f32,
    max_s: f32,
) {
    use egui::accesskit::{Action, Role};
    let rounded = f64::from(size.round());
    let value_text = format!("{} px", size.round() as i32);
    let owned_label = cfg.label.to_owned();
    let enabled = ui.is_enabled();
    resp.widget_info({
        let (lbl, val) = (owned_label.clone(), value_text.clone());
        move || {
            let mut info = egui::WidgetInfo::labeled(egui::Role::Unknown, enabled, lbl.clone());
            info.value = Some(rounded);
            info.current_text_value = Some(val.clone());
            info
        }
    });
    ui.ctx().accesskit_node_builder(resp.id, |b| {
        b.set_role(Role::Splitter);
        b.set_label(owned_label);
        b.set_orientation(cfg.edge.orientation());
        b.set_numeric_value(rounded);
        b.set_min_numeric_value(f64::from(min_s.round()));
        b.set_max_numeric_value(f64::from(max_s.round()));
        b.set_numeric_value_step(f64::from(PANEL_SPLITTER_COARSE_STEP));
        b.set_value(value_text);
        b.add_action(Action::Increment);
        b.add_action(Action::Decrement);
        b.add_action(Action::SetValue);
    });
}

fn paint_splitter_visuals(
    ui: &egui::Ui,
    resp: &egui::Response,
    cfg: &PanelSplitterConfig<'_>,
    track_rect: egui::Rect,
) {
    let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
    let stroke = if resp.dragged() {
        egui::Stroke::new(2.0_f32, palette.accent)
    } else if resp.hovered() || resp.has_focus() {
        egui::Stroke::new(2.0_f32, palette.graph_edge)
    } else {
        ui.visuals().widgets.noninteractive.bg_stroke
    };
    let painter = ui.painter();
    match cfg.edge {
        PanelSplitterEdge::LeftPanelRightEdge => {
            painter.vline(cfg.panel_rect.right(), cfg.panel_rect.y_range(), stroke);
        }
        PanelSplitterEdge::RightPanelLeftEdge => {
            painter.vline(cfg.panel_rect.left(), cfg.panel_rect.y_range(), stroke);
        }
        PanelSplitterEdge::BottomPanelTopEdge => {
            painter.hline(cfg.panel_rect.x_range(), cfg.panel_rect.top(), stroke);
        }
    }
    if resp.has_focus() {
        let fg_painter = ui.ctx().layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            cfg.panel_id.with("__splitter_focus"),
        ));
        crate::app::paint_focus_outline(&fg_painter, ui.visuals(), track_rect.expand(1.0));
    }
}

fn apply_focused_and_non_drag_resize(
    ctx: &egui::Context,
    resp: &egui::Response,
    cfg: &PanelSplitterConfig<'_>,
    size: f32,
    bounds: (f32, f32, f32),
    modal_open: bool,
) -> (f32, bool) {
    let (min_s, max_s, _) = bounds;
    let (mut next, mut changed) = (size, false);
    if resp.has_focus() {
        ctx.memory_mut(|m| {
            m.set_focus_lock_filter(
                resp.id,
                egui::EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: false,
                },
            );
        });
        if !modal_open {
            let (kb_size, kb_changed, arrow_pressed) =
                apply_keyboard_resize(ctx, cfg.edge, next, bounds);
            if arrow_pressed {
                ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
            }
            if kb_changed {
                next = kb_size;
                changed = true;
            }
        }
    }
    let (ak_size, ak_changed) = apply_accesskit_resize(ctx, resp.id, next, min_s, max_s);
    if ak_changed {
        next = ak_size;
        changed = true;
    }
    let nudge_delta = super::panel_splitter_nudge::render_nudge_overlay(ctx, resp, cfg, modal_open);
    if nudge_delta.abs() > 0.0 {
        let nudged = (next + nudge_delta).clamp(min_s, max_s);
        if (nudged - next).abs() > 0.5 {
            next = nudged;
            changed = true;
        }
    }
    (next, changed)
}

/// Renders a focusable, keyboard-, AccessKit-, pointer-drag-, and single-pointer-operable
/// panel splitter inside `ui`.
pub fn show_panel_splitter(ui: &mut egui::Ui, cfg: PanelSplitterConfig<'_>) -> egui::Response {
    let ctx = ui.ctx().clone();
    let bounds = clamp_bounds(&cfg);
    let (min_s, max_s, _) = bounds;
    let grab = ui.style().interaction.resize_grab_radius_side.max(4.0);
    let track_rect = cfg.edge.track_rect(cfg.panel_rect, grab);
    let mut resp = ui.interact(
        track_rect,
        panel_splitter_id(cfg.panel_id),
        egui::Sense::click_and_drag(),
    );
    if resp.clicked() {
        resp.request_focus();
    }
    if resp.hovered() || resp.dragged() {
        ctx.set_cursor_icon(cfg.edge.cursor_icon());
    }

    let cur = cfg.edge.current_size(cfg.panel_rect).clamp(min_s, max_s);
    let (drag_size, drag_changed, drag_announce) =
        handle_pointer_drag(&ctx, &resp, &cfg, cur, min_s, max_s);
    let (size, other_changed) = apply_focused_and_non_drag_resize(
        &ctx,
        &resp,
        &cfg,
        drag_size,
        bounds,
        is_panel_splitter_modal_open(&ctx),
    );
    if drag_changed || other_changed {
        persist_panel_size(ui, cfg.panel_id, cfg.panel_rect, cfg.edge, size);
        resp.mark_changed();
        ctx.request_repaint();
    }
    if drag_announce || other_changed {
        announce_panel_size(&ctx, cfg.label, size);
    }

    paint_splitter_visuals(ui, &resp, &cfg, track_rect);
    register_splitter_a11y(ui, &resp, &cfg, size, min_s, max_s);
    resp
}
