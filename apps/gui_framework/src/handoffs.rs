//! Cross-tab deep-link handoff payloads and `inventory`-registered dispatchers backed by
//! [`crate::app::SharedSimulationBus`] so workbench crates exchange typed requests without
//! cross-workbench crate dependencies.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::app::dataflow_bus::{LandmarkCloud3DPayload, ScalarField2DPayload};
use crate::app::{SharedPointCloud3D, SharedSimulationBus};
use crate::tabs::ExplorerTab;
use eframe::egui;
use oxidizemath::pure_math::elliptic_curves::{AffinePointFp, CurvePoint};
use oxidizemath::pure_math::statistics::tda::{farthest_point_landmarks, Point3D};

/// Maximum number of 3D chaotic landmarks transferred in a single handoff.
pub const MAX_CHAOS_LANDMARKS: usize = 64;

const OPEN_RIEMANNIAN_STUDIO_ID: &str = "OPEN_RIEMANNIAN_STUDIO_PRESET";
const HANDOFF_ELLIPTIC_KEY: &str = "HANDOFF_ELLIPTIC_TORUS_PAYLOAD";

/// Payload transferring up to [`MAX_CHAOS_LANDMARKS`] 3D chaotic landmarks and
/// Lorenz system parameters from `AttractorPlotter` to `VietorisRipsTool`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChaosLandmarkHandoff {
    /// Subsampled 3D landmark coordinates in state space.
    pub points: Vec<Point3D>,
    /// Prandtl parameter `σ`.
    pub sigma: f64,
    /// Rayleigh parameter `ρ`.
    pub rho: f64,
    /// Geometric parameter `β`.
    pub beta: f64,
    /// Integration time step `dt`.
    pub dt: f64,
}

impl ChaosLandmarkHandoff {
    /// Converts an immutable [`SharedPointCloud3D`] frame from [`SharedSimulationBus`] into [`Self`].
    #[must_use]
    pub fn from_shared_cloud(cloud: &SharedPointCloud3D) -> Self {
        Self {
            points: cloud
                .points
                .iter()
                .map(|&[x, y, z]| Point3D::new(x, y, z))
                .collect(),
            sigma: cloud.sigma,
            rho: cloud.rho,
            beta: cloud.beta,
            dt: cloud.dt,
        }
    }

    /// Converts [`Self`] landmark coordinates into `[x, y, z]` triples for [`SharedSimulationBus`].
    #[must_use]
    pub fn raw_points(&self) -> Vec<[f64; 3]> {
        self.points.iter().map(|p| [p.x, p.y, p.z]).collect()
    }

    /// Converts this handoff into a sanitized [`LandmarkCloud3DPayload`] for `PaneDataflowBus`.
    #[must_use]
    pub fn to_bus_payload(&self, revision: u64) -> LandmarkCloud3DPayload {
        LandmarkCloud3DPayload::sanitized(
            revision,
            self.raw_points(),
            self.sigma,
            self.rho,
            self.beta,
            self.dt,
        )
    }

    /// Reconstructs a [`ChaosLandmarkHandoff`] from an upstream [`LandmarkCloud3DPayload`].
    #[must_use]
    pub fn from_bus_payload(payload: &LandmarkCloud3DPayload) -> Self {
        let points = payload
            .points
            .iter()
            .map(|&[x, y, z]| Point3D::new(x, y, z))
            .collect();
        Self {
            points,
            sigma: payload.sigma,
            rho: payload.rho,
            beta: payload.beta,
            dt: payload.dt,
        }
    }
}

/// Queues a one-click 3D landmark handoff on the workspace [`SharedSimulationBus`] attached to `ctx`.
pub fn submit_chaos_landmark_handoff(ctx: &egui::Context, handoff: ChaosLandmarkHandoff) {
    let bus = SharedSimulationBus::from_context_or_insert(ctx);
    let _ = bus.submit_vr_handoff(
        handoff.raw_points(),
        handoff.sigma,
        handoff.rho,
        handoff.beta,
        handoff.dt,
        false,
    );
}

/// Drains any pending one-click 3D landmark handoff queued on `ctx`'s [`SharedSimulationBus`].
pub fn take_chaos_landmark_handoff(ctx: &egui::Context) -> Option<ChaosLandmarkHandoff> {
    let bus = SharedSimulationBus::from_context(ctx)?;
    let cloud = bus.take_vr_handoff()?;
    Some(ChaosLandmarkHandoff::from_shared_cloud(&cloud))
}

/// Publishes the latest live 3D landmarks onto `ctx`'s [`SharedSimulationBus`].
pub fn publish_live_attractor_landmarks(ctx: &egui::Context, handoff: ChaosLandmarkHandoff) {
    let bus = SharedSimulationBus::from_context_or_insert(ctx);
    let _ = bus.publish_point_cloud_3d(
        handoff.raw_points(),
        handoff.sigma,
        handoff.rho,
        handoff.beta,
        handoff.dt,
    );
}

/// Reads a newer live landmark frame from `ctx`'s [`SharedSimulationBus`] if `revision > last_seen_seq`.
pub fn poll_live_attractor_landmarks(
    ctx: &egui::Context,
    last_seen_seq: u64,
) -> Option<(u64, ChaosLandmarkHandoff)> {
    let bus = SharedSimulationBus::from_context(ctx)?;
    let cloud = bus.latest_point_cloud_3d_since(last_seen_seq)?;
    Some((
        cloud.revision,
        ChaosLandmarkHandoff::from_shared_cloud(&cloud),
    ))
}

/// Signals the shell on `ctx` to focus `Geometry & Topology` and select `VietorisRipsTool`.
pub fn request_open_vietoris_rips(ctx: &egui::Context) {
    let bus = SharedSimulationBus::from_context_or_insert(ctx);
    bus.request_open_vietoris_rips();
    ctx.request_repaint();
}

/// Consumes any pending `VietorisRipsTool` cross-tab navigation request on `ctx`.
pub fn take_open_vietoris_rips_request(ctx: &egui::Context) -> bool {
    SharedSimulationBus::from_context(ctx).is_some_and(|bus| bus.take_open_vietoris_rips_request())
}

/// Extracts up to `max_landmarks` 3D heightfield landmarks from an upstream 2D scalar field.
pub fn landmarks_from_scalar_field(
    field: &ScalarField2DPayload,
    max_landmarks: usize,
) -> Result<Vec<Point3D>, String> {
    if field.width == 0 || field.height == 0 || field.values.len() < field.width * field.height {
        return Err("Empty scalar field payload".to_string());
    }
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for &val in &field.values[..(field.width * field.height)] {
        if val.is_finite() {
            v_min = v_min.min(val);
            v_max = v_max.max(val);
        }
    }
    let span = (v_max - v_min).max(1e-9);
    let mean = 0.5 * (v_min + v_max);
    let mut candidates = Vec::with_capacity(field.width * field.height);
    for row in 0..field.height {
        let ny = (row as f64 / (field.height.saturating_sub(1).max(1)) as f64) * 16.0 - 8.0;
        for col in 0..field.width {
            let idx = crate::math_commons::math_kernel::types::flatten_2d_index(col, row, field.width);
            let val = field.values[idx];
            if !val.is_finite() {
                continue;
            }
            let nx = (col as f64 / (field.width.saturating_sub(1).max(1)) as f64) * 16.0 - 8.0;
            let nz = ((val - mean) / span) * 10.0;
            candidates.push(Point3D::new(nx, ny, nz));
        }
    }
    let target = max_landmarks.clamp(4, MAX_CHAOS_LANDMARKS);
    farthest_point_landmarks(&candidates, target).map_err(|e| format!("{e:?}"))
}

/// Target preset launched when navigating across tabs into `RiemannianPdeStudio`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RiemannianPresetTarget {
    /// Spherical Gray-Scott mitosis spots over CSR `CotangentMeshDiffusion`.
    #[default]
    SphericalTuringMitosis,
    /// Gyral-sulcal `CorticalSheetRunner` Hodgkin-Huxley wave propagation.
    CorticalSpreadingDepression,
    /// Folded cortical FreeSurfer thickness & 12-subject group GLM `t_statistic` contrast.
    FreeSurferGlmContrast,
    /// Intrinsic `MeanCurvatureFlow` smoothing of a folded cortical shell.
    MeanCurvatureFlow,
}

impl RiemannianPresetTarget {
    /// All curated 3D manifold presets selectable from the studio or cross-tab deep links.
    pub const ALL: [Self; 4] = [
        Self::SphericalTuringMitosis,
        Self::CorticalSpreadingDepression,
        Self::FreeSurferGlmContrast,
        Self::MeanCurvatureFlow,
    ];

    /// Human-readable label for preset launcher menus.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SphericalTuringMitosis => "🌐 Spherical Gray-Scott Mitosis",
            Self::CorticalSpreadingDepression => "🧠 Cortical Hodgkin-Huxley Wave",
            Self::FreeSurferGlmContrast => "🧬 FreeSurfer Cortical GLM Contrast",
            Self::MeanCurvatureFlow => "✨ Cortical Mean Curvature Flow",
        }
    }
}

/// Queues a cross-tab navigation request to open `Geometry & Topology -> Riemannian PDE Studio`.
pub fn request_open_riemannian_preset(ctx: &egui::Context, target: RiemannianPresetTarget) {
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::new(OPEN_RIEMANNIAN_STUDIO_ID), target);
    });
    ctx.request_repaint();
}

/// Drains any pending cross-tab navigation request for `RiemannianPdeStudio`.
#[must_use]
pub fn take_open_riemannian_preset(ctx: &egui::Context) -> Option<RiemannianPresetTarget> {
    ctx.data_mut(|d| {
        d.remove_temp::<RiemannianPresetTarget>(egui::Id::new(OPEN_RIEMANNIAN_STUDIO_ID))
    })
}

/// Destination elliptic curve tool for a one-click cross-tab handoff.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EllipticHandoffTarget {
    /// `EllipticCurvesTab` -> `WeierstrassPlaygroundTool` (Finite Torus $\mathbb{F}_p$).
    #[default]
    WeierstrassPlayground,
    /// `EllipticCurvesTab` -> `ModularInvariantsTool` (Hasse-Weil / Hurwitz / Breuer).
    ModularInvariants,
    /// `NumberTheoryTab` -> `EllipticCurvePlayground` (Torus & Hasse Arch).
    NumberTheoryTorus,
}

impl EllipticHandoffTarget {
    /// Canonical `TabDescriptor::id` / `ExplorerTab::url_slug()` hosting this tool.
    #[must_use]
    pub const fn tab_slug(self) -> &'static str {
        match self {
            Self::WeierstrassPlayground | Self::ModularInvariants => "elliptic_curves",
            Self::NumberTheoryTorus => "number_theory",
        }
    }

    /// Canonical `ToolMetadata::id` to activate on the target tab.
    #[must_use]
    pub const fn tool_id(self) -> &'static str {
        match self {
            Self::WeierstrassPlayground => "WeierstrassPlaygroundTool",
            Self::ModularInvariants => "ModularInvariantsTool",
            Self::NumberTheoryTorus => "EllipticCurvePlayground",
        }
    }
}

/// Complete `(p, a, b, P, Q, k)` algebraic state transferred across elliptic curve tools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EllipticTorusHandoff {
    /// Destination tool to focus and hydrate.
    pub target: EllipticHandoffTarget,
    /// Prime field modulus $p \in [5, 997]$.
    pub p: i64,
    /// Short-Weierstrass linear coefficient $a$.
    pub a: i64,
    /// Short-Weierstrass constant coefficient $b$.
    pub b: i64,
    /// Primary curve point $P$.
    pub point_p: AffinePointFp,
    /// Secondary curve point $Q$.
    pub point_q: AffinePointFp,
    /// Scalar multiplier $k \ge 1$.
    pub scalar_k: i64,
}

/// Converts a `CurvePoint<i64>` into `AffinePointFp`.
#[must_use]
pub const fn curve_point_to_affine_fp(pt: CurvePoint<i64>) -> AffinePointFp {
    match pt {
        CurvePoint::Infinity => AffinePointFp::Infinity,
        CurvePoint::Affine { x, y } => AffinePointFp::Finite { x, y },
    }
}

/// Queues a pending cross-tab elliptic torus handoff on `ctx`.
pub fn request_elliptic_torus_handoff(ctx: &egui::Context, payload: EllipticTorusHandoff) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(HANDOFF_ELLIPTIC_KEY), payload));
    ctx.request_repaint();
}

/// Drains a pending cross-tab elliptic torus handoff from `ctx`.
#[must_use]
pub fn take_elliptic_torus_handoff(ctx: &egui::Context) -> Option<EllipticTorusHandoff> {
    ctx.data_mut(|d| d.remove_temp::<EllipticTorusHandoff>(egui::Id::new(HANDOFF_ELLIPTIC_KEY)))
}

/// Inventory-registered callback allowing workbench crates to handle cross-tab handoffs
/// without `math_explorer_gui` importing concrete workbench tool types.
#[derive(Clone, Copy)]
pub struct TabHandoffDispatcher {
    /// Resolves a [`RiemannianPresetTarget`] into its serialized starter preset JSON.
    pub riemannian_preset_json: Option<fn(RiemannianPresetTarget) -> &'static str>,
    /// Hydrates the active tool on `tab` with an [`EllipticTorusHandoff`] payload.
    pub apply_elliptic_handoff: Option<fn(&mut dyn ExplorerTab, EllipticTorusHandoff)>,
}

inventory::collect!(TabHandoffDispatcher);

/// Resolves a [`RiemannianPresetTarget`] preset JSON via registered [`TabHandoffDispatcher`]s.
#[must_use]
pub fn resolve_riemannian_preset_json(target: RiemannianPresetTarget) -> Option<&'static str> {
    for dispatcher in inventory::iter::<TabHandoffDispatcher> {
        if let Some(f) = dispatcher.riemannian_preset_json {
            return Some(f(target));
        }
    }
    None
}

/// Dispatches an [`EllipticTorusHandoff`] to the selected `tab` via registered [`TabHandoffDispatcher`]s.
pub fn dispatch_elliptic_torus_handoff(tab: &mut dyn ExplorerTab, payload: EllipticTorusHandoff) {
    for dispatcher in inventory::iter::<TabHandoffDispatcher> {
        if let Some(f) = dispatcher.apply_elliptic_handoff {
            f(tab, payload);
            return;
        }
    }
}
