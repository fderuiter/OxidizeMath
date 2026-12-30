#![doc = include_str!("../README.md")]
// [cite:engine_linalg]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_opt]
// [cite:engine_pde]
// [cite:engine_spectral]
// [cite:math_commons]

/// Symbolic expression bytecode evaluation and WebGPU `@compute` WGSL emission.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmAstKernel;
///
/// let mut ast = WasmAstKernel::try_compile_3d("sin(k * x) + y + z").expect("valid AST");
/// ast.set_param("k", 2.0).expect("parameter k");
/// let wgsl = ast.to_compute_wgsl(16, 1.0).expect("WGSL");
/// assert!(wgsl.contains("@compute"));
/// ```
pub mod ast_eval;
/// Multivariate SDE and BAOAB Langevin pre-allocated workspace handles.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmSdeWorkspace;
///
/// let mut sde = WasmSdeWorkspace::try_new(2, 2, 42).expect("SDE workspace");
/// let mut state = [1.0, -0.5];
/// sde.step_ou(0.0, 0.01, 1.5, 0.0, 0.2, &mut state).expect("OU step");
/// assert!(state[0].is_finite() && state[1].is_finite());
/// ```
pub mod diffeq;
/// Optional feature-gated (`stiff-ode`) stiff BDF and Hermite/Brent event detection workspace.
#[cfg(feature = "stiff-ode")]
pub mod diffeq_stiff;
/// Typed [`Diagnostic`](math_diagnostics::Diagnostic) to JavaScript `Error` conversion.
pub mod error;
/// Headless CSV/JSON table export, bounded CSV parsing, WGSL compute shader emission, and WAV synthesis.
pub mod export;
/// Pre-allocated zero-allocation CSR graph solver workspace handles.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmGraphWorkspace;
///
/// let mut ws = WasmGraphWorkspace::try_new(8, 32).expect("graph workspace");
/// let row_ptr = [0, 1, 3, 4];
/// let col_ind = [1, 0, 2, 1];
/// assert_eq!(ws.graph_diameter(3, &row_ptr, &col_ind).expect("diameter"), Some(2));
/// ```
pub mod graph;
/// Zero-allocation Constant-Velocity and Extended Kalman Filter workspace handles.
pub mod kalman;
/// Pre-allocated dense and sparse numerical linear algebra workspace handles.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmLinalgWorkspace;
///
/// let mut ws = WasmLinalgWorkspace::try_new(2).expect("linalg workspace");
/// let a = [4.0, 1.0, 1.0, 3.0];
/// let b = [1.0, 2.0];
/// let mut x = [0.0; 2];
/// ws.solve_cholesky(&a, &b, &mut x, 2).expect("Cholesky solve");
/// assert!((4.0 * x[0] + x[1] - 1.0).abs() < 1e-12);
/// ```
pub mod linalg;
/// Zero-copy linear-memory `Float64Array` buffer descriptors.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmF32Buffer;
///
/// let buf = WasmF32Buffer::try_new(8).expect("f32 buffer");
/// assert_eq!(buf.len(), 8);
/// ```
pub mod memory;
/// Constrained LP, active-set QP, FISTA LASSO, and box-projection workspace handles.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmOptWorkspace;
///
/// let opt = WasmOptWorkspace::try_new(4).expect("opt workspace");
/// let mut x = [-1.0, 2.5];
/// opt.project_box(&mut x, &[0.0, 0.0], &[1.0, 2.0]).expect("box projection");
/// assert_eq!(x, [0.0, 2.0]);
/// ```
pub mod opt;
/// Continuum 1D/2D/3D finite-difference stencil and radix-2 FFT workspace handles.
///
/// # Example
///
/// ```rust
/// use oxidize_wasm::WasmPdeWorkspace;
///
/// let pde = WasmPdeWorkspace::try_new_2d(8, 8, 1.0, 1.0).expect("2D PDE workspace");
/// assert_eq!(pde.grid_len(), 64);
/// ```
pub mod pde;
/// Optional feature-gated (`multigrid`) geometric V-cycle 2D Poisson multigrid workspace.
#[cfg(feature = "multigrid")]
pub mod pde_multigrid;
/// Arbitrary-length 1D/2D Bluestein FFT, RFFT, CZT, STFT, and wavelet workspace handles.
pub mod spectral;

pub use ast_eval::{WasmAstKernel, wgsl_real_prelude};
pub use diffeq::{MAX_SDE_DIM, WasmOdeWorkspace, WasmSdeWorkspace};
#[cfg(feature = "stiff-ode")]
pub use diffeq_stiff::WasmStiffOdeWorkspace;
pub use error::{DiagnosticField, WasmSdkError, WasmSdkResult};
pub use export::{
    MAX_EXPORT_CELLS, wasm_emit_pde_compute_wgsl, wasm_escape_csv_field, wasm_export_table_csv,
    wasm_export_table_json, wasm_parse_bounded_csv_row_count, wasm_synthesize_sine_wav_pcm16,
};
pub use graph::{MAX_GRAPH_EDGES, MAX_GRAPH_NODES, WasmGraphWorkspace};
pub use kalman::WasmKalmanWorkspace;
pub use linalg::{MAX_LINALG_DIM, WasmLinalgWorkspace};
pub use memory::{MAX_WASM_F32_BUFFER_LEN, MAX_WASM_F64_BUFFER_LEN, WasmF32Buffer, WasmF64Buffer};
pub use opt::{MAX_OPT_DIM, WasmOptWorkspace};
pub use pde::{MAX_PDE_CELLS, WasmPdeWorkspace};
#[cfg(feature = "multigrid")]
pub use pde_multigrid::WasmMultigridWorkspace;
pub use spectral::{MAX_SPECTRAL_SAMPLES, WasmSpectralWorkspace};

use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TS_CUSTOM_TYPES: &'static str = r#"
/** Structured diagnostic error thrown by `@oxidizemath/wasm` methods on domain or capacity violations. */
export interface OxidizeDiagnosticError extends Error {
    readonly code: string;
    readonly errorType: string;
    readonly severity: "Info" | "Warning" | "Error" | "Fatal";
    readonly fields: Readonly<Record<string, string>>;
}

/** Zero-copy Float32Array descriptor into `wasmLinearMemory().buffer` for WebGPU staging. */
export interface LinearMemoryF32View {
    readonly byteOffset: number;
    readonly length: number;
}

/** Zero-copy Float64Array descriptor into `wasmLinearMemory().buffer`. */
export interface LinearMemoryF64View {
    readonly byteOffset: number;
    readonly length: number;
}
"#;

/// Returns the active `WebAssembly.Memory` handle so JS/TS callers can construct zero-copy
/// `new Float64Array(wasmLinearMemory().buffer, byteOffset, length)` views.
#[wasm_bindgen(js_name = wasmLinearMemory, unchecked_return_type = "WebAssembly.Memory")]
#[must_use]
pub fn wasm_linear_memory() -> JsValue {
    wasm_bindgen::memory()
}

/// Returns the semantic version of the `@oxidizemath/wasm` SDK.
#[wasm_bindgen(js_name = sdkVersion)]
#[must_use]
pub fn sdk_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Runtime TypeScript type guard checking whether `value` is a structured `OxidizeDiagnosticError`.
#[wasm_bindgen(
    js_name = isOxidizeDiagnosticError,
    unchecked_return_type = "value is OxidizeDiagnosticError"
)]
#[must_use]
pub fn is_oxidize_diagnostic_error(
    #[wasm_bindgen(unchecked_param_type = "unknown")] value: &JsValue,
) -> bool {
    is_diagnostic_error_js(value)
}

/// Runtime TypeScript type guard checking whether `value` is a `LinearMemoryF32View` descriptor.
#[wasm_bindgen(
    js_name = isLinearMemoryF32View,
    unchecked_return_type = "value is LinearMemoryF32View"
)]
#[must_use]
pub fn is_linear_memory_f32_view(
    #[wasm_bindgen(unchecked_param_type = "unknown")] value: &JsValue,
) -> bool {
    is_memory_view_js(value)
}

/// Runtime TypeScript type guard checking whether `value` is a `LinearMemoryF64View` descriptor.
#[wasm_bindgen(
    js_name = isLinearMemoryF64View,
    unchecked_return_type = "value is LinearMemoryF64View"
)]
#[must_use]
pub fn is_linear_memory_f64_view(
    #[wasm_bindgen(unchecked_param_type = "unknown")] value: &JsValue,
) -> bool {
    is_memory_view_js(value)
}

#[cfg(target_arch = "wasm32")]
mod js_bridge {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_name = Error)]
        pub(super) type JsError;

        #[wasm_bindgen(constructor, js_class = "Error")]
        pub(super) fn new(message: &str) -> JsError;

        #[wasm_bindgen(method, setter, js_class = "Error", js_name = name)]
        pub(super) fn set_name(this: &JsError, name: &str);

        #[wasm_bindgen(js_name = Object)]
        pub(super) type JsObject;

        #[wasm_bindgen(constructor, js_class = "Object")]
        pub(super) fn new() -> JsObject;

        #[wasm_bindgen(catch, js_namespace = Reflect, js_name = get)]
        pub(super) fn reflect_get(target: &JsValue, key: &JsValue) -> Result<JsValue, JsValue>;

        #[wasm_bindgen(catch, js_namespace = Reflect, js_name = set)]
        pub(super) fn reflect_set(
            target: &JsValue,
            key: &JsValue,
            val: &JsValue,
        ) -> Result<bool, JsValue>;
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn make_memory_view_js(byte_offset: usize, length: usize) -> JsValue {
    let obj: JsValue = js_bridge::JsObject::new().into();
    let _ = js_bridge::reflect_set(
        &obj,
        &JsValue::from_str("byteOffset"),
        &JsValue::from_f64(byte_offset as f64),
    );
    let _ = js_bridge::reflect_set(
        &obj,
        &JsValue::from_str("length"),
        &JsValue::from_f64(length as f64),
    );
    obj
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn make_memory_view_js(_byte_offset: usize, _length: usize) -> JsValue {
    JsValue::UNDEFINED
}

#[cfg(target_arch = "wasm32")]
fn is_memory_view_js(value: &JsValue) -> bool {
    if !value.is_object() || value.is_null() {
        return false;
    }
    let has_offset = js_bridge::reflect_get(value, &JsValue::from_str("byteOffset"))
        .ok()
        .and_then(|v| v.as_f64())
        .is_some_and(|n| n.is_finite() && n >= 0.0);
    let has_length = js_bridge::reflect_get(value, &JsValue::from_str("length"))
        .ok()
        .and_then(|v| v.as_f64())
        .is_some_and(|n| n.is_finite() && n >= 0.0);
    has_offset && has_length
}

#[cfg(not(target_arch = "wasm32"))]
fn is_memory_view_js(_value: &JsValue) -> bool {
    false
}

#[cfg(target_arch = "wasm32")]
fn is_diagnostic_error_js(value: &JsValue) -> bool {
    if !value.is_object() || value.is_null() {
        return false;
    }
    let has_code = js_bridge::reflect_get(value, &JsValue::from_str("code"))
        .ok()
        .is_some_and(|v| v.is_string());
    let has_type = js_bridge::reflect_get(value, &JsValue::from_str("errorType"))
        .ok()
        .is_some_and(|v| v.is_string());
    let has_sev = js_bridge::reflect_get(value, &JsValue::from_str("severity"))
        .ok()
        .and_then(|v| v.as_string())
        .is_some_and(|s| matches!(s.as_str(), "Info" | "Warning" | "Error" | "Fatal"));
    let has_fields = js_bridge::reflect_get(value, &JsValue::from_str("fields"))
        .ok()
        .is_some_and(|v| v.is_object() && !v.is_null());
    has_code && has_type && has_sev && has_fields
}

#[cfg(not(target_arch = "wasm32"))]
fn is_diagnostic_error_js(_value: &JsValue) -> bool {
    false
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn error_to_js_value(err: &WasmSdkError) -> JsValue {
    let js_err = js_bridge::JsError::new(&err.to_string());
    js_err.set_name(&err.error_type);
    let sev = match err.severity {
        math_diagnostics::Severity::Info => "Info",
        math_diagnostics::Severity::Warning => "Warning",
        math_diagnostics::Severity::Error => "Error",
        math_diagnostics::Severity::Fatal => "Fatal",
    };
    let fields_obj: JsValue = js_bridge::JsObject::new().into();
    for field in &err.fields {
        let _ = js_bridge::reflect_set(
            &fields_obj,
            &JsValue::from_str(&field.key),
            &JsValue::from_str(&field.value),
        );
    }
    let obj: JsValue = js_err.into();
    let _ = js_bridge::reflect_set(
        &obj,
        &JsValue::from_str("code"),
        &JsValue::from_str(err.code),
    );
    let _ = js_bridge::reflect_set(
        &obj,
        &JsValue::from_str("errorType"),
        &JsValue::from_str(&err.error_type),
    );
    let _ = js_bridge::reflect_set(
        &obj,
        &JsValue::from_str("severity"),
        &JsValue::from_str(sev),
    );
    let _ = js_bridge::reflect_set(&obj, &JsValue::from_str("fields"), &fields_obj);
    obj
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn error_to_js_value(err: &WasmSdkError) -> JsValue {
    panic!(
        "Cannot convert WasmSdkError to JsValue on non-wasm32 host: {}",
        err.to_diagnostic_summary()
    );
}

#[cfg(test)]
mod tests;

#[cfg(all(test, target_arch = "wasm32"))]
mod wasm_tests;
