#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
// [cite:modular_polynomials_review]
// [cite:hurwitz_kronecker]
//! Bidirectional cross-tab state handoff transferring `(p, a, b, P, Q, k)` across
//! `WeierstrassPlaygroundTool`, `ModularInvariantsTool`, and `EllipticCurvePlayground`.

use super::chord_tangent_tool::{snap_prime_i64, CurveFieldMode, WeierstrassPlaygroundTool};
use super::modular_invariants_tool::{snap_prime_u64, ModularInvariantsTool};
use crate::accessibility::AccessibleHoverText;
use crate::framework::InteractiveToolExt;
use crate::tabs::number_theory::elliptic_curve_playground::EllipticCurvePlayground;
use crate::tabs::ExplorerTab;
use eframe::egui;
use oxidizemath::pure_math::elliptic_curves::AffinePointFp;

pub use crate::handoffs::{
    curve_point_to_affine_fp, request_elliptic_torus_handoff, take_elliptic_torus_handoff,
    EllipticHandoffTarget, EllipticTorusHandoff,
};

fn apply_elliptic_torus_handoff_to_tab(tab: &mut dyn ExplorerTab, payload: EllipticTorusHandoff) {
    if let Some(fw) = tab.framework_mut() {
        if let Some(any_tool) = fw.active_tool.as_mut().and_then(|t| t.as_any_mut()) {
            match payload.target {
                EllipticHandoffTarget::WeierstrassPlayground => {
                    if let Some(t) = any_tool.downcast_mut::<WeierstrassPlaygroundTool>() {
                        apply_to_weierstrass_playground(t, payload);
                    }
                }
                EllipticHandoffTarget::ModularInvariants => {
                    if let Some(t) = any_tool.downcast_mut::<ModularInvariantsTool>() {
                        apply_to_modular_invariants(t, payload);
                    }
                }
                EllipticHandoffTarget::NumberTheoryTorus => {
                    if let Some(t) = any_tool.downcast_mut::<EllipticCurvePlayground>() {
                        apply_to_number_theory_torus(t, payload);
                    }
                }
            }
        }
        fw.sync_active_tool_saved_state();
    }
}

inventory::submit! {
    crate::handoffs::TabHandoffDispatcher {
        riemannian_preset_json: None,
        apply_elliptic_handoff: Some(apply_elliptic_torus_handoff_to_tab),
    }
}

/// Applies `payload` to [`WeierstrassPlaygroundTool`], aligning `P` and `Q` lattice indices.
pub fn apply_to_weierstrass_playground(
    tool: &mut WeierstrassPlaygroundTool,
    payload: EllipticTorusHandoff,
) {
    tool.state.field_mode = CurveFieldMode::FiniteField;
    tool.state.prime_p = snap_prime_i64(payload.p);
    tool.state.mod_a = payload.a.clamp(-997, 997);
    tool.state.mod_b = payload.b.clamp(-997, 997);
    tool.state.real_a = (payload.a as f64).clamp(-20.0, 20.0);
    tool.state.real_b = (payload.b as f64).clamp(-20.0, 20.0);
    tool.state.scalar_k = payload.scalar_k.clamp(1, 1024);
    tool.rebuild_lattice();
    if let AffinePointFp::Finite { x, y } = payload.point_p {
        if let Some(idx) = tool.lattice_points.iter().position(|pt| {
            pt.coords()
                == Some((
                    x.rem_euclid(tool.state.prime_p),
                    y.rem_euclid(tool.state.prime_p),
                ))
        }) {
            tool.state.selected_p_idx = idx;
        }
    }
    if let AffinePointFp::Finite { x, y } = payload.point_q {
        if let Some(idx) = tool.lattice_points.iter().position(|pt| {
            pt.coords()
                == Some((
                    x.rem_euclid(tool.state.prime_p),
                    y.rem_euclid(tool.state.prime_p),
                ))
        }) {
            tool.state.selected_q_idx = idx;
        }
    }
    tool.bump_revision();
}

/// Applies `payload` to [`ModularInvariantsTool`], focusing `inspect_prime = p`.
pub fn apply_to_modular_invariants(
    tool: &mut ModularInvariantsTool,
    payload: EllipticTorusHandoff,
) {
    tool.state.coeff_a = payload.a.clamp(-50, 50);
    tool.state.coeff_b = payload.b.clamp(-50, 50);
    let snapped = snap_prime_u64(payload.p.max(5) as u64);
    tool.state.inspect_prime = snapped;
    tool.state.max_prime = tool.state.max_prime.max(snapped).clamp(11, 997);
    tool.recompute();
}

/// Applies `payload` to [`EllipticCurvePlayground`], preserving `(p, a, b, P, Q, k)`.
pub fn apply_to_number_theory_torus(
    tool: &mut EllipticCurvePlayground,
    payload: EllipticTorusHandoff,
) {
    tool.p = payload.p.clamp(5, 997);
    tool.a = payload.a.clamp(-997, 997);
    tool.b = payload.b.clamp(-997, 997);
    tool.point_p = payload.point_p;
    tool.point_q = payload.point_q;
    tool.scalar_k = payload.scalar_k.clamp(1, 2048);
    tool.hasse_p_max = tool.hasse_p_max.max(tool.p);
    tool.recompute_all();
}

/// Renders compact one-click cross-tab handoff buttons excluding `current`.
pub fn render_handoff_buttons(
    ui: &mut egui::Ui,
    current: EllipticHandoffTarget,
    base: EllipticTorusHandoff,
) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Handoff:");
        for (target, label, tip) in [
            (
                EllipticHandoffTarget::WeierstrassPlayground,
                "↗ Weierstrass",
                "Transfer (p, a, b, P, Q, k) to Elliptic Curves -> Weierstrass Curve Playground",
            ),
            (
                EllipticHandoffTarget::ModularInvariants,
                "↗ Modular",
                "Transfer (p, a, b) to Elliptic Curves -> Modular Forms & Class Invariants",
            ),
            (
                EllipticHandoffTarget::NumberTheoryTorus,
                "↗ NT Torus",
                "Transfer (p, a, b, P, Q, k) to Number Theory -> Elliptic Curve Playground",
            ),
        ] {
            if target == current {
                continue;
            }
            if ui
                .add(egui::Button::new(label).min_size(egui::vec2(24.0, 24.0)))
                .accessible_hover_text(tip)
                .clicked()
            {
                let mut req = base;
                req.target = target;
                request_elliptic_torus_handoff(ui.ctx(), req);
            }
        }
    });
}
