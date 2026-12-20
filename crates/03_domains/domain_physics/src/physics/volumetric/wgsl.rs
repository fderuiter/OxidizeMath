//! Standalone WebGPU `@compute @workgroup_size(4, 4, 4)` and `@fragment` WGSL builders
//! for 3D Turing morphogenesis, hydrogenic quantum superpositions, implicit CAD solids,
//! and custom 3D AST fields.
// [cite:isosurface_extraction]

use engine_symbolic::simplify_expr;
use math_commons::ast::{
    BinaryOp, CompiledExpr, ComputeKernelConfig, Expr, Func, UnaryOp, emit_wgsl_3d_compute_kernel,
    parse as parse_expr, parse_equation,
};
use thiserror::Error;

/// Default half-extent of the volumetric studio cube (`[-2.5, 2.5]^3`).
pub const VOLUMETRIC_STUDIO_VIEWPORT_EXTENT: f64 = 2.5;

/// Closure mode applied to an implicit scalar surface `F(x, y, z) = level`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VolumetricClosureMode {
    /// Solid half-space `level - F(x, y, z) >= 0`.
    HalfSpaceSolid,
    /// Thickened shell `0.5 * wall_thickness - |F(x, y, z) - level| >= 0`.
    ThickenedWall,
}

/// Parameters for emitting a `@fragment` volumetric slice/raymarch preview WGSL shader.
#[derive(Debug, Clone)]
pub struct VolumetricFragmentSpec<'a> {
    /// Cubic voxel grid dimension (`>= 16`).
    pub grid_resolution: usize,
    /// Isosurface threshold clamped into `[0.002, 0.8]`.
    pub iso_threshold: f64,
    /// Half-extent of the volumetric cube.
    pub viewport_extent: f64,
    /// Human-readable source mode label embedded in the WGSL header comment.
    pub source_label: &'a str,
}

/// Parameters for emitting a 3D Schnakenberg reaction-diffusion `@compute` WGSL kernel.
#[derive(Debug, Clone, Copy)]
pub struct Turing3DComputeSpec {
    /// Cubic voxel grid dimension (`>= 16`).
    pub grid_resolution: usize,
    /// Explicit time step `dt`.
    pub dt: f64,
    /// Diffusion coefficient `D_u`.
    pub du: f64,
    /// Diffusion coefficient `D_v`.
    pub dv: f64,
    /// Schnakenberg feed rate `a`.
    pub rate_a: f64,
    /// Schnakenberg feed rate `b`.
    pub rate_b: f64,
}

/// Parameters for emitting a 3D hydrogenic superposition `@compute` WGSL kernel.
#[derive(Debug, Clone, Copy)]
pub struct Quantum3DComputeSpec {
    /// Cubic voxel grid dimension (`>= 16`).
    pub grid_resolution: usize,
    /// Physical box half-extent in Bohr radii.
    pub extent: f64,
    /// If `true`, outputs Born density `|Psi|^2`; otherwise outputs `Re(Psi)`.
    pub probability_density: bool,
    /// First eigenstate quantum numbers `(n1, l1, m1)`.
    pub state_1: [i32; 3],
    /// Second eigenstate quantum numbers `(n2, l2, m2)`.
    pub state_2: [i32; 3],
}

/// Parameters for emitting an implicit CAD solid/shell `@compute` WGSL kernel.
#[derive(Debug, Clone)]
pub struct ImplicitCadComputeSpec<'a> {
    /// Implicit equation or expression string (e.g. `x^2 + y^2 + z^2 - 1`).
    pub expr: &'a str,
    /// Target isosurface level.
    pub level: f64,
    /// Closure mode (half-space solid vs thickened wall).
    pub closure: VolumetricClosureMode,
    /// Wall thickness used when `closure == VolumetricClosureMode::ThickenedWall`.
    pub wall_thickness: f64,
    /// Cubic voxel grid dimension (`>= 2`).
    pub grid_resolution: usize,
    /// World-space X domain `[min, max]`.
    pub x_bounds: [f64; 2],
    /// World-space Y domain `[min, max]`.
    pub y_bounds: [f64; 2],
    /// World-space Z domain `[min, max]`.
    pub z_bounds: [f64; 2],
    /// Ordered `(name, value)` scalar parameter bindings.
    pub params: Vec<(String, f64)>,
}

/// Parameters for emitting a custom 3D AST `@compute` WGSL kernel.
#[derive(Debug, Clone)]
pub struct CustomAst3DComputeSpec<'a> {
    /// Symbolic 3D expression or equation string over `(x, y, z, t)`.
    pub expr: &'a str,
    /// Cubic voxel grid dimension (`>= 2`).
    pub grid_resolution: usize,
    /// Half-extent of the cubic evaluation domain.
    pub viewport_extent: f64,
    /// Ordered `(name, value)` scalar parameter bindings.
    pub params: Vec<(String, f64)>,
}

/// Unified compute specification dispatched by [`build_volumetric_compute_wgsl`].
#[derive(Debug, Clone)]
pub enum VolumetricComputeSpec<'a> {
    /// 3D Schnakenberg Turing reaction-diffusion compute kernel.
    Turing3D(Turing3DComputeSpec),
    /// 3D hydrogenic superposition compute kernel.
    Quantum3D(Quantum3DComputeSpec),
    /// Implicit CAD solid/shell compute kernel.
    ImplicitCad(ImplicitCadComputeSpec<'a>),
    /// Custom 3D symbolic AST compute kernel.
    CustomAst3D(CustomAst3DComputeSpec<'a>),
}

/// Typed errors returned when emitting volumetric WGSL kernels from symbolic expressions.
#[derive(Debug, Clone, PartialEq, Eq, Error, math_diagnostics::Diagnostic)]
pub enum VolumetricWgslError {
    /// Expression parsing failed.
    #[error("{0}")]
    ParseError(String),
    /// Symbolic simplification failed.
    #[error("{0}")]
    SimplifyError(String),
    /// AST compilation or WGSL emission failed.
    #[error("{0}")]
    EmitError(String),
}

/// Emits a standalone WebGPU `@compute @workgroup_size(4, 4, 4)` WGSL kernel for `spec`.
pub fn build_volumetric_compute_wgsl(
    spec: &VolumetricComputeSpec<'_>,
) -> Result<String, VolumetricWgslError> {
    match spec {
        VolumetricComputeSpec::Turing3D(s) => Ok(emit_turing_3d_compute_wgsl(s)),
        VolumetricComputeSpec::Quantum3D(s) => Ok(emit_quantum_3d_compute_wgsl(s)),
        VolumetricComputeSpec::ImplicitCad(s) => emit_implicit_cad_compute_wgsl(s),
        VolumetricComputeSpec::CustomAst3D(s) => emit_custom_ast_compute_wgsl(s),
    }
}

/// Emits a standalone WebGPU `@fragment` volumetric preview WGSL shader calibrated to `spec`.
#[must_use]
pub fn build_volumetric_fragment_wgsl(spec: &VolumetricFragmentSpec<'_>) -> String {
    let dim = spec.grid_resolution.max(16);
    let iso = spec.iso_threshold.clamp(0.002, 0.8);
    let ext = spec.viewport_extent;
    let label = spec.source_label;
    format!(
        "// OxidizeMath Volumetric Field Studio — Fragment Raymarch Preview ({label})\n\
struct ViewUniforms {{ resolution: vec2<f32>, iso_level: f32, grid_dim: u32 }};\n\
@group(0) @binding(0) var<uniform> u_view: ViewUniforms;\n\
@group(0) @binding(1) var<storage, read> u_voxels: array<f32>;\n\
const STUDIO_EXTENT: f32 = {ext:.4};\n\
const DEFAULT_DIM: u32 = {dim}u;\n\
const DEFAULT_ISO: f32 = {iso:.5};\n\
@fragment\n\
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {{\n\
    let res = max(u_view.resolution, vec2<f32>(1.0, 1.0));\n\
    let uv = (frag_coord.xy / res) * 2.0 - vec2<f32>(1.0, 1.0);\n\
    let d = select(DEFAULT_DIM, u_view.grid_dim, u_view.grid_dim > 1u);\n\
    let gx = u32(clamp((uv.x * 0.5 + 0.5) * f32(d - 1u), 0.0, f32(d - 1u)));\n\
    let gy = u32(clamp((uv.y * 0.5 + 0.5) * f32(d - 1u), 0.0, f32(d - 1u)));\n\
    let idx = ((d / 2u) * d + gy) * d + gx;\n\
    let val = u_voxels[idx];\n\
    let tau = select(DEFAULT_ISO, u_view.iso_level, u_view.iso_level > 0.0);\n\
    let mag = clamp(abs(val) / tau, 0.0, 1.0);\n\
    let col = select(vec3<f32>(0.97, 0.46, 0.24), vec3<f32>(0.23, 0.67, 0.98), val >= 0.0);\n\
    return vec4<f32>(col * mag, 1.0);\n\
}}\n"
    )
}

/// Emits a 3D Schnakenberg reaction-diffusion `@compute @workgroup_size(4, 4, 4)` WGSL kernel.
#[must_use]
pub fn emit_turing_3d_compute_wgsl(spec: &Turing3DComputeSpec) -> String {
    let dim = spec.grid_resolution.max(16);
    format!(
        "// OxidizeMath WebGPU 3D Schnakenberg Reaction-Diffusion Compute Kernel ({dim}^3)\n\
struct TuringParams {{ dims: vec3<u32>, dt: f32, du: f32, dv: f32, rate_a: f32, rate_b: f32 }};\n\
@group(0) @binding(0) var<uniform> params: TuringParams;\n\
@group(0) @binding(1) var<storage, read> state_in: array<vec2<f32>>;\n\
@group(0) @binding(2) var<storage, read_write> state_out: array<vec2<f32>>;\n\
const DEFAULT_DIM: u32 = {dim}u;\n\
const DEFAULT_DT: f32 = {:.6};\n\
const DEFAULT_DU: f32 = {:.6};\n\
const DEFAULT_DV: f32 = {:.6};\n\
const DEFAULT_A: f32 = {:.6};\n\
const DEFAULT_B: f32 = {:.6};\n\
fn flat_idx(x: u32, y: u32, z: u32, d: vec3<u32>) -> u32 {{ return (z * d.y + y) * d.x + x; }}\n\
@compute @workgroup_size(4, 4, 4)\n\
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z) {{ return; }}\n\
    let d = params.dims;\n\
    let idx = flat_idx(gid.x, gid.y, gid.z, d);\n\
    let xm = select(gid.x - 1u, d.x - 1u, gid.x == 0u);\n\
    let xp = select(gid.x + 1u, 0u, gid.x + 1u == d.x);\n\
    let ym = select(gid.y - 1u, d.y - 1u, gid.y == 0u);\n\
    let yp = select(gid.y + 1u, 0u, gid.y + 1u == d.y);\n\
    let zm = select(gid.z - 1u, d.z - 1u, gid.z == 0u);\n\
    let zp = select(gid.z + 1u, 0u, gid.z + 1u == d.z);\n\
    let c = state_in[idx];\n\
    let lap = state_in[flat_idx(xm, gid.y, gid.z, d)] + state_in[flat_idx(xp, gid.y, gid.z, d)]\n\
            + state_in[flat_idx(gid.x, ym, gid.z, d)] + state_in[flat_idx(gid.x, yp, gid.z, d)]\n\
            + state_in[flat_idx(gid.x, gid.y, zm, d)] + state_in[flat_idx(gid.x, gid.y, zp, d)] - 6.0 * c;\n\
    // 7-point 3D Laplacian + Schnakenberg kinetics: du/dt = D_u * lap_u + a - u + u^2 * v\n\
    let u2v = c.x * c.x * c.y;\n\
    let du = params.du * lap.x + (params.rate_a - c.x + u2v);\n\
    let dv = params.dv * lap.y + (params.rate_b - u2v);\n\
    state_out[idx] = clamp(c + params.dt * vec2<f32>(du, dv), vec2<f32>(0.0), vec2<f32>(12.0));\n\
}}\n",
        spec.dt, spec.du, spec.dv, spec.rate_a, spec.rate_b
    )
}

/// Emits a 3D hydrogenic superposition `@compute @workgroup_size(4, 4, 4)` WGSL kernel.
#[must_use]
pub fn emit_quantum_3d_compute_wgsl(spec: &Quantum3DComputeSpec) -> String {
    let dim = spec.grid_resolution.max(16);
    let ext = spec.extent;
    let prob_mode = u32::from(spec.probability_density);
    format!(
        "// OxidizeMath WebGPU 3D Hydrogenic Superposition Compute Kernel ({dim}^3)\n\
struct OrbitalParams {{ dims: vec3<u32>, time: f32, box_half_extent: f32, mix_c2: f32, rel_phase: f32, prob_density: u32 }};\n\
@group(0) @binding(0) var<uniform> params: OrbitalParams;\n\
@group(0) @binding(1) var<storage, read> psi_basis: array<vec2<f32>>;\n\
@group(0) @binding(2) var<storage, read_write> field_out: array<f32>;\n\
const STATE_1: vec3<i32> = vec3<i32>({}, {}, {});\n\
const STATE_2: vec3<i32> = vec3<i32>({}, {}, {});\n\
const DEFAULT_EXTENT: f32 = {ext:.4};\n\
const DEFAULT_PROB_MODE: u32 = {prob_mode}u;\n\
@compute @workgroup_size(4, 4, 4)\n\
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z) {{ return; }}\n\
    let idx = (gid.z * params.dims.y + gid.y) * params.dims.x + gid.x;\n\
    let basis = psi_basis[idx];\n\
    let w2 = clamp(params.mix_c2, 0.0, 1.0);\n\
    let c1 = sqrt(1.0 - w2);\n\
    let c2 = sqrt(w2);\n\
    let e1 = -0.5 / f32(max(STATE_1.x * STATE_1.x, 1));\n\
    let e2 = -0.5 / f32(max(STATE_2.x * STATE_2.x, 1));\n\
    let p1 = -e1 * params.time;\n\
    let p2 = -e2 * params.time + params.rel_phase;\n\
    let re = c1 * basis.x * cos(p1) + c2 * basis.y * cos(p2);\n\
    let im = c1 * basis.x * sin(p1) + c2 * basis.y * sin(p2);\n\
    // Hydrogenic superposition Re(Psi) or Born density |Psi|^2\n\
    field_out[idx] = select(re, re * re + im * im, params.prob_density != 0u);\n\
}}\n",
        spec.state_1[0],
        spec.state_1[1],
        spec.state_1[2],
        spec.state_2[0],
        spec.state_2[1],
        spec.state_2[2]
    )
}

/// Emits a 3D implicit CAD solid/shell `@compute` WGSL kernel from `spec`.
pub fn emit_implicit_cad_compute_wgsl(
    spec: &ImplicitCadComputeSpec<'_>,
) -> Result<String, VolumetricWgslError> {
    let base_expr = parse_implicit_or_lhs(spec.expr)?;
    let level = Expr::Number(spec.level);
    let shifted = Expr::binary(BinaryOp::Sub, base_expr, level);
    let final_expr = match spec.closure {
        VolumetricClosureMode::HalfSpaceSolid => Expr::unary(UnaryOp::Neg, shifted),
        VolumetricClosureMode::ThickenedWall => Expr::binary(
            BinaryOp::Sub,
            Expr::Number(0.5 * spec.wall_thickness),
            Expr::Function {
                func: Func::Abs,
                args: vec![shifted],
            },
        ),
    };
    let final_expr = simplify_expr(&final_expr)
        .map_err(|e| VolumetricWgslError::SimplifyError(e.to_string()))?;
    let compiled = CompiledExpr::compile_with_vars(&final_expr, &["x", "y", "z", "t"])
        .map_err(|e| VolumetricWgslError::EmitError(e.to_string()))?;
    let dim = spec.grid_resolution.max(2) as u32;
    let mut kernel_cfg = ComputeKernelConfig {
        grid_dims: [dim, dim, dim],
        workgroup_size: [4, 4, 4],
        x_bounds: spec.x_bounds,
        y_bounds: spec.y_bounds,
        z_bounds: spec.z_bounds,
        params: Vec::with_capacity(compiled.param_names().len()),
    };
    for name in compiled.param_names() {
        let val = spec
            .params
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
            .unwrap_or(1.0);
        kernel_cfg.params.push((name.clone(), val));
    }
    emit_wgsl_3d_compute_kernel(&final_expr, &kernel_cfg)
        .map_err(|e| VolumetricWgslError::EmitError(e.to_string()))
}

/// Emits a custom 3D symbolic AST `@compute` WGSL kernel from `spec`.
pub fn emit_custom_ast_compute_wgsl(
    spec: &CustomAst3DComputeSpec<'_>,
) -> Result<String, VolumetricWgslError> {
    let (_, raw_expr) = parse_equation(spec.expr.trim())
        .map_err(|e| VolumetricWgslError::ParseError(format!("Custom 3D AST error: {e:?}")))?;
    let expr =
        simplify_expr(&raw_expr).map_err(|e| VolumetricWgslError::SimplifyError(e.to_string()))?;
    let compiled = CompiledExpr::compile_with_vars(&expr, &["x", "y", "z", "t"])
        .map_err(|e| VolumetricWgslError::EmitError(e.to_string()))?;
    let dim = spec.grid_resolution.max(2) as u32;
    let mut kernel_cfg = ComputeKernelConfig::new_3d(dim, spec.viewport_extent);
    for name in compiled.param_names() {
        let val = spec
            .params
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| *v)
            .unwrap_or(1.0);
        kernel_cfg.params.push((name.clone(), val));
    }
    emit_wgsl_3d_compute_kernel(&expr, &kernel_cfg)
        .map_err(|e| VolumetricWgslError::EmitError(e.to_string()))
}

fn parse_implicit_or_lhs(raw: &str) -> Result<Expr, VolumetricWgslError> {
    let trimmed = raw.trim();
    if let Ok((_, ast)) = parse_equation(trimmed) {
        return Ok(ast);
    }
    let lhs = match trimmed.split_once('=') {
        Some((l, _)) => l.trim(),
        None => trimmed,
    };
    parse_expr(lhs).map_err(|e| VolumetricWgslError::ParseError(format!("Implicit AST error: {e}")))
}
