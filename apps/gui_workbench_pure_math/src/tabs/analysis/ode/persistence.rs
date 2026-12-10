use super::custom_spec::default_ode_custom_params;
use super::phase_plane::{DEFAULT_PLANAR_X_EXPR, DEFAULT_PLANAR_Y_EXPR, DEFAULT_QUIVER_GRID};
use super::poincare_map::DEFAULT_MATRIX_A;
use super::OdeSolverTool;
use crate::framework::{CalloutManager, TraceSnapshotManager};
use crate::presets::OdePreset;
use oxidizemath::pure_math::analysis::ode::IntegrationMethod;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

#[oxidizemath::verified_engine::verified(alloc_ok = "GUI state and presentation plumbing")]
fn default_true() -> bool {
    true
}

fn is_false(val: &bool) -> bool {
    !*val
}

fn is_true(val: &bool) -> bool {
    *val
}

fn skip_empty_snapshots(mgr: &Option<&TraceSnapshotManager>) -> bool {
    mgr.is_none_or(TraceSnapshotManager::is_empty)
}

fn default_planar_x_expr() -> String {
    DEFAULT_PLANAR_X_EXPR.to_string()
}

fn is_default_planar_x(val: &&str) -> bool {
    *val == DEFAULT_PLANAR_X_EXPR
}

fn default_planar_y_expr() -> String {
    DEFAULT_PLANAR_Y_EXPR.to_string()
}

fn is_default_planar_y(val: &&str) -> bool {
    *val == DEFAULT_PLANAR_Y_EXPR
}

fn default_matrix_a() -> [[f64; 2]; 2] {
    DEFAULT_MATRIX_A
}

fn is_default_matrix_a(val: &[[f64; 2]; 2]) -> bool {
    *val == DEFAULT_MATRIX_A
}

fn default_quiver_density() -> usize {
    DEFAULT_QUIVER_GRID
}

fn is_default_quiver_density(val: &usize) -> bool {
    *val == DEFAULT_QUIVER_GRID
}

fn slice_is_empty(s: &&[[f64; 2]]) -> bool {
    s.is_empty()
}

#[derive(serde::Serialize)]
struct OdeStateRef<'a> {
    preset: Option<OdePreset>,
    dt: f64,
    total_time: f64,
    param_k: f64,
    param_r: f64,
    param_cap_k: f64,
    ic_y0: f64,
    ic_v0: f64,
    custom_expr: &'a str,
    #[serde(skip_serializing_if = "is_default_planar_x")]
    planar_x_expr: &'a str,
    #[serde(skip_serializing_if = "is_default_planar_y")]
    planar_y_expr: &'a str,
    #[serde(skip_serializing_if = "is_default_matrix_a")]
    matrix_a: [[f64; 2]; 2],
    #[serde(skip_serializing_if = "is_false")]
    phase_plane_mode: bool,
    #[serde(skip_serializing_if = "is_true")]
    show_quiver: bool,
    #[serde(skip_serializing_if = "is_default_quiver_density")]
    quiver_density: usize,
    #[serde(skip_serializing_if = "is_false")]
    show_nullclines: bool,
    #[serde(skip_serializing_if = "slice_is_empty")]
    seeded_ic: &'a [[f64; 2]],
    #[serde(skip_serializing_if = "is_false")]
    custom_coupled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    coupled_exprs: Option<[&'a str; 2]>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    custom_params: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    coupled_params: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    planar_params: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "skip_empty_snapshots")]
    snapshot_manager: Option<&'a TraceSnapshotManager>,
    callout_manager: &'a CalloutManager,
    method: IntegrationMethod,
    comparison_mode: bool,
    show_annotations: bool,
    #[serde(skip_serializing_if = "super::phase::is_default_view_mode")]
    view_mode: super::phase::PlotViewMode,
    #[serde(skip_serializing_if = "super::phase::is_zero_t_slice")]
    t_slice: f64,
    #[serde(skip_serializing_if = "is_false")]
    atlas_visible: bool,
    #[serde(skip_serializing_if = "super::atlas::is_default_ode_atlas_axes")]
    atlas_axes: [String; 2],
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OdeState {
    #[serde(default)]
    pub(super) preset: Option<OdePreset>,
    pub(super) dt: f64,
    pub(super) total_time: f64,
    pub(super) param_k: f64,
    pub(super) param_r: f64,
    pub(super) param_cap_k: f64,
    pub(super) ic_y0: f64,
    pub(super) ic_v0: f64,
    #[serde(default)]
    pub(super) custom_expr: String,
    #[serde(default = "default_planar_x_expr")]
    pub(super) planar_x_expr: String,
    #[serde(default = "default_planar_y_expr")]
    pub(super) planar_y_expr: String,
    #[serde(default = "default_matrix_a")]
    pub(super) matrix_a: [[f64; 2]; 2],
    #[serde(default)]
    phase_plane_mode: bool,
    #[serde(default = "default_true")]
    show_quiver: bool,
    #[serde(default = "default_quiver_density")]
    pub(super) quiver_density: usize,
    #[serde(default)]
    show_nullclines: bool,
    #[serde(default)]
    pub(super) seeded_ic: Vec<[f64; 2]>,
    #[serde(default)]
    pub(super) custom_coupled: bool,
    #[serde(default)]
    pub(super) coupled_exprs: Option<[String; 2]>,
    #[serde(default)]
    pub(super) custom_params: BTreeMap<String, f64>,
    #[serde(default)]
    pub(super) coupled_params: BTreeMap<String, f64>,
    #[serde(default)]
    pub(super) planar_params: BTreeMap<String, f64>,
    #[serde(default)]
    snapshot_manager: TraceSnapshotManager,
    #[serde(default)]
    callout_manager: CalloutManager,
    #[serde(default)]
    method: IntegrationMethod,
    #[serde(default)]
    comparison_mode: bool,
    #[serde(default = "default_true")]
    show_annotations: bool,
    #[serde(default)]
    view_mode: super::phase::PlotViewMode,
    #[serde(default)]
    pub(super) t_slice: f64,
    #[serde(default)]
    atlas_visible: bool,
    #[serde(default = "super::atlas::default_ode_atlas_axes")]
    pub(super) atlas_axes: [String; 2],
}

struct CustomSerializationMaps<'a> {
    coupled_exprs: Option<[&'a str; 2]>,
    custom_params: BTreeMap<String, f64>,
    coupled_params: BTreeMap<String, f64>,
    planar_params: BTreeMap<String, f64>,
}

fn hash_callout_entry(c: &crate::framework::CalloutData, hasher: &mut impl Hasher) {
    c.id.hash(hasher);
    c.target_point[0].to_bits().hash(hasher);
    c.target_point[1].to_bits().hash(hasher);
    c.label_offset[0].to_bits().hash(hasher);
    c.label_offset[1].to_bits().hash(hasher);
    c.text.hash(hasher);
    c.tag.hash(hasher);
    c.visible.hash(hasher);
    c.color_rgb.hash(hasher);
}

fn hash_planar_ode_parameters(tool: &OdeSolverTool, hasher: &mut impl Hasher) {
    tool.custom.planar_x_input.raw_text.hash(hasher);
    tool.custom.planar_y_input.raw_text.hash(hasher);
    if tool.params.preset == OdePreset::PlanarCustom {
        tool.custom.planar_bank.param_names().hash(hasher);
        let planar_slice = tool.custom.planar_bank.param_slice();
        planar_slice.len().hash(hasher);
        for &v in planar_slice {
            v.to_bits().hash(hasher);
        }
    }
    for val in tool.params.matrix_a.iter().flatten() {
        val.to_bits().hash(hasher);
    }
    tool.phase.phase_plane_mode.hash(hasher);
    tool.phase.show_quiver.hash(hasher);
    tool.phase.quiver_density.hash(hasher);
    tool.phase.show_nullclines.hash(hasher);
    tool.phase.seeded_ic.len().hash(hasher);
    for &[sx, sy] in &tool.phase.seeded_ic {
        sx.to_bits().hash(hasher);
        sy.to_bits().hash(hasher);
    }
}

fn hash_shared_ode_parameters(tool: &OdeSolverTool, hasher: &mut impl Hasher) {
    (tool.params.preset as u8).hash(hasher);
    (tool.params.method as u8).hash(hasher);
    for val in [
        tool.params.dt,
        tool.params.total_time,
        tool.params.param_k,
        tool.params.param_r,
        tool.params.param_cap_k,
        tool.params.ic_y0,
        tool.params.ic_v0,
    ] {
        val.to_bits().hash(hasher);
    }
    tool.custom.math_input.raw_text.hash(hasher);
    if tool.params.preset == OdePreset::Custom {
        tool.custom.custom_coupled.hash(hasher);
        if tool.custom.custom_coupled {
            tool.custom.coupled_bank.raw_text(0).hash(hasher);
            tool.custom.coupled_bank.raw_text(1).hash(hasher);
            tool.custom.coupled_bank.param_names().hash(hasher);
            let coupled_slice = tool.custom.coupled_bank.param_slice();
            coupled_slice.len().hash(hasher);
            for &v in coupled_slice {
                v.to_bits().hash(hasher);
            }
        } else {
            tool.custom.math_input.active_param_names().hash(hasher);
            let param_slice = tool.custom.math_input.param_slice();
            param_slice.len().hash(hasher);
            for &val in param_slice {
                val.to_bits().hash(hasher);
            }
        }
    }
    hash_planar_ode_parameters(tool, hasher);
    tool.analysis.comparison_mode.hash(hasher);
    tool.show_annotations.hash(hasher);
    (tool.phase.view_mode as u8).hash(hasher);
    tool.phase.t_slice.to_bits().hash(hasher);
    tool.atlas.is_visible().hash(hasher);
    tool.atlas.axis_keys().hash(hasher);
    let callouts = tool.callout_manager.callouts();
    callouts.len().hash(hasher);
    for c in callouts {
        hash_callout_entry(c, hasher);
    }
}

pub(crate) fn compute_state_revision(tool: &OdeSolverTool) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tool.display.revision.hash(&mut hasher);
    hash_shared_ode_parameters(tool, &mut hasher);
    tool.snapshot_manager.len().hash(&mut hasher);
    tool.snapshot_manager.history_len().hash(&mut hasher);
    hasher.finish().max(1)
}

pub(crate) fn compute_url_state_revision(tool: &OdeSolverTool) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hash_shared_ode_parameters(tool, &mut hasher);
    hasher.finish().max(1)
}

fn custom_serialization_maps(tool: &OdeSolverTool) -> CustomSerializationMaps<'_> {
    if tool.params.preset == OdePreset::PlanarCustom {
        let (dx, _, vals, len) = tool.custom.planar_bank.snapshot_compiled_and_params(
            &tool.custom.planar_x_input,
            &tool.custom.planar_y_input,
            [
                tool.params.param_k,
                tool.params.param_r,
                tool.params.param_cap_k,
            ],
            tool.params.synced_legacy_params,
        );
        let mut planar_params = BTreeMap::new();
        for (name, &val) in dx.param_names().iter().take(len).zip(&vals[..len]) {
            if val.is_finite() {
                planar_params.insert(name.clone(), val.clamp(-1e4, 1e4));
            }
        }
        return CustomSerializationMaps {
            coupled_exprs: None,
            custom_params: BTreeMap::new(),
            coupled_params: BTreeMap::new(),
            planar_params,
        };
    }
    if tool.params.preset != OdePreset::Custom {
        return CustomSerializationMaps {
            coupled_exprs: None,
            custom_params: BTreeMap::new(),
            coupled_params: BTreeMap::new(),
            planar_params: BTreeMap::new(),
        };
    }
    if tool.custom.custom_coupled {
        CustomSerializationMaps {
            coupled_exprs: Some([
                tool.custom.coupled_bank.raw_text(0),
                tool.custom.coupled_bank.raw_text(1),
            ]),
            custom_params: BTreeMap::new(),
            coupled_params: tool.custom.coupled_bank.params_map(),
            planar_params: BTreeMap::new(),
        }
    } else {
        CustomSerializationMaps {
            coupled_exprs: None,
            custom_params: tool.custom.math_input.params_map(),
            coupled_params: BTreeMap::new(),
            planar_params: BTreeMap::new(),
        }
    }
}

fn serialize_ode_state(tool: &OdeSolverTool, include_snapshots: bool) -> Option<String> {
    let CustomSerializationMaps {
        coupled_exprs,
        custom_params,
        coupled_params,
        planar_params,
    } = custom_serialization_maps(tool);
    let (ax, ay) = tool.atlas.axis_keys();
    serde_json::to_string(&OdeStateRef {
        preset: Some(tool.params.preset),
        dt: tool.params.dt,
        total_time: tool.params.total_time,
        param_k: tool.params.param_k,
        param_r: tool.params.param_r,
        param_cap_k: tool.params.param_cap_k,
        ic_y0: tool.params.ic_y0,
        ic_v0: tool.params.ic_v0,
        custom_expr: &tool.custom.math_input.raw_text,
        planar_x_expr: &tool.custom.planar_x_input.raw_text,
        planar_y_expr: &tool.custom.planar_y_input.raw_text,
        matrix_a: tool.params.matrix_a,
        phase_plane_mode: tool.phase.phase_plane_mode,
        show_quiver: tool.phase.show_quiver,
        quiver_density: tool.phase.quiver_density,
        show_nullclines: tool.phase.show_nullclines,
        seeded_ic: &tool.phase.seeded_ic,
        custom_coupled: tool.custom.custom_coupled,
        coupled_exprs,
        custom_params,
        coupled_params,
        planar_params,
        snapshot_manager: include_snapshots.then_some(&tool.snapshot_manager),
        callout_manager: &tool.callout_manager,
        method: tool.params.method,
        comparison_mode: tool.analysis.comparison_mode,
        show_annotations: tool.show_annotations,
        view_mode: tool.phase.view_mode,
        t_slice: tool.phase.t_slice,
        atlas_visible: tool.atlas.is_visible(),
        atlas_axes: [ax.to_string(), ay.to_string()],
    })
    .ok()
}

pub(crate) fn serialize_full_state(tool: &OdeSolverTool) -> Option<String> {
    serialize_ode_state(tool, true)
}

pub(crate) fn serialize_recovery_state(tool: &OdeSolverTool) -> Option<String> {
    serialize_ode_state(tool, false)
}

fn apply_loaded_expressions(tool: &mut OdeSolverTool, s: &OdeState) {
    tool.custom.custom_coupled = s.custom_coupled;
    let mut merged_params = default_ode_custom_params(
        tool.params.param_k,
        tool.params.param_r,
        tool.params.param_cap_k,
    );
    for (k, &v) in &s.custom_params {
        merged_params.insert(k.clone(), v);
    }
    if !s.custom_expr.is_empty() {
        tool.custom.math_input.set_expression(&s.custom_expr);
    }
    tool.custom.math_input.set_params_map(&merged_params);
    tool.params.synced_legacy_params = [
        tool.params.param_k,
        tool.params.param_r,
        tool.params.param_cap_k,
    ];
    if let Some(ref exprs) = s.coupled_exprs {
        tool.custom.coupled_bank.set_expressions(exprs);
    }
    if !s.coupled_params.is_empty() {
        tool.custom.coupled_bank.set_params_map(&s.coupled_params);
    }
    tool.custom.planar_x_input.set_expression(&s.planar_x_expr);
    tool.custom.planar_y_input.set_expression(&s.planar_y_expr);
    let mut merged_planar = default_ode_custom_params(
        tool.params.param_k,
        tool.params.param_r,
        tool.params.param_cap_k,
    );
    for (k, &v) in &s.planar_params {
        merged_planar.insert(k.clone(), v);
    }
    tool.custom.planar_bank.load_state(
        &tool.custom.planar_x_input,
        &tool.custom.planar_y_input,
        &merged_planar,
    );
}

pub(crate) fn deserialize_state(
    tool: &mut OdeSolverTool,
    state: &str,
    preserve_snapshots: bool,
) -> Result<(), String> {
    let s: OdeState =
        serde_json::from_str(state).map_err(|e| format!("Invalid OdeSolverTool state: {e}"))?;
    crate::tabs::analysis::ode::budget::validate_deserialized_ode_state(tool, &s)?;
    apply_deserialized_ode_state(tool, s, preserve_snapshots);
    tool.recalculate();
    Ok(())
}

fn apply_deserialized_ode_state(tool: &mut OdeSolverTool, s: OdeState, preserve_snapshots: bool) {
    if let Some(p) = s.preset {
        tool.params.preset = p;
    }
    tool.params.dt = s.dt;
    tool.params.total_time = s.total_time;
    let legacy_map = if tool.params.preset == OdePreset::PlanarCustom {
        &s.planar_params
    } else {
        &s.custom_params
    };
    tool.params.param_k = legacy_map.get("k").copied().unwrap_or(s.param_k);
    tool.params.param_r = legacy_map.get("r").copied().unwrap_or(s.param_r);
    tool.params.param_cap_k = legacy_map
        .get("cap_k")
        .or_else(|| legacy_map.get("K"))
        .copied()
        .unwrap_or(s.param_cap_k);
    tool.params.ic_y0 = s.ic_y0;
    tool.params.ic_v0 = s.ic_v0;
    apply_loaded_expressions(tool, &s);
    tool.params.matrix_a = s.matrix_a;
    tool.phase.phase_plane_mode = s.phase_plane_mode;
    tool.phase.show_quiver = s.show_quiver;
    tool.phase.quiver_density = s.quiver_density;
    tool.phase.show_nullclines = s.show_nullclines;
    tool.phase.seeded_ic = s.seeded_ic;
    if !preserve_snapshots {
        tool.snapshot_manager = s.snapshot_manager;
    }
    tool.callout_manager = s.callout_manager;
    tool.params.method = s.method;
    tool.analysis.comparison_mode = s.comparison_mode;
    tool.show_annotations = s.show_annotations;
    tool.phase.view_mode = s.view_mode;
    tool.phase.t_slice = s.t_slice.clamp(0.0, tool.params.total_time);
    let _ = tool.atlas.set_axis_keys(&s.atlas_axes[0], &s.atlas_axes[1]);
    tool.atlas.set_visible(s.atlas_visible);
    tool.phase.phase_cursor = None;
    tool.analysis.pending_sweep_run = None;
}
