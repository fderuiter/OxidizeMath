//! Headless WebAssembly (`wasm32-unknown-unknown`) tests for `oxidize_wasm`.
// [cite:engine_linalg]
// [cite:engine_diffeq]
// [cite:engine_pde]
// [cite:math_commons]

use super::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

#[wasm_bindgen_test]
fn wasm_zero_copy_float64array_linear_memory_views_and_typed_js_errors() {
    let mut buf = WasmF64Buffer::try_new(4).expect("buffer");
    buf.copy_from_slice(&[1.25, 2.5, 3.75, 5.0])
        .expect("copy into buffer");

    let mem: js_sys::WebAssembly::Memory = wasm_linear_memory()
        .dyn_into()
        .expect("WebAssembly.Memory instance");
    let array_buf = mem.buffer();
    let view = js_sys::Float64Array::new_with_byte_offset_and_length(
        &array_buf,
        buf.byte_offset() as u32,
        buf.len() as u32,
    );
    assert_eq!(view.get_index(0), 1.25);
    assert_eq!(view.get_index(3), 5.0);

    // Mutate directly through the JS Float64Array view and verify Rust sees it with zero copies!
    view.set_index(1, 42.0);
    assert_eq!(buf.as_slice()[1], 42.0);

    let mut buf_f32 = WasmF32Buffer::try_new(4).expect("f32 buffer");
    buf_f32
        .copy_from_slice(&[0.5_f32, 1.5, 2.5, 3.5])
        .expect("copy f32");
    let view_f32 = js_sys::Float32Array::new_with_byte_offset_and_length(
        &array_buf,
        buf_f32.byte_offset() as u32,
        buf_f32.len() as u32,
    );
    assert_eq!(view_f32.get_index(0), 0.5_f32);
    view_f32.set_index(2, 9.25_f32);
    assert_eq!(buf_f32.as_slice()[2], 9.25_f32);

    let f64_view_desc = buf.memory_view();
    assert!(is_linear_memory_f64_view(&f64_view_desc));
    let f32_view_desc = buf_f32.memory_view();
    assert!(is_linear_memory_f32_view(&f32_view_desc));

    // Verify structured JS Error object emitted by WasmSdkError::into(JsValue).
    let mut linalg = WasmLinalgWorkspace::try_new(4).expect("linalg");
    let singular = [1.0, 0.0, 0.0, 0.0];
    let rhs = [1.0, 1.0];
    let mut sol = [0.0; 2];
    let err = linalg
        .solve_lu(&singular, &rhs, &mut sol, 2)
        .expect_err("singular");
    let js_val: JsValue = err.into();
    assert!(js_val.is_instance_of::<js_sys::Error>());
    assert!(is_oxidize_diagnostic_error(&js_val));
    assert!(!is_oxidize_diagnostic_error(&JsValue::NULL));
    let code = js_sys::Reflect::get(&js_val, &JsValue::from_str("code"))
        .expect("code prop")
        .as_string();
    assert_eq!(code.as_deref(), Some("E_LINALG_SINGULAR"));
}

#[wasm_bindgen_test]
fn wasm_sdk_sde_pde_and_compute_wgsl_roundtrip() {
    assert!(!sdk_version().is_empty());
    let mut sde = WasmSdeWorkspace::try_new(2, 2, 77).expect("sde");
    let mut x = [1.0, 2.0];
    sde.step_geometric_brownian(0.0, 0.01, 0.05, 0.2, false, &mut x)
        .expect("gbm step");
    assert!(x[0].is_finite() && x[1].is_finite());

    let mut pde = WasmPdeWorkspace::try_new_2d(8, 8, 1.0, 1.0).expect("pde");
    pde.seed_schnakenberg_steady_state(0.1, 0.9, 0.03);
    pde.step_schnakenberg_2d_in_place(0.005, 1.0, 18.0, 0.1, 0.9, 2)
        .expect("step 2d");
    assert_eq!(pde.grid_len(), 64);

    let ast = WasmAstKernel::try_compile_3d("sin(x) * cos(y) + sin(z)").expect("ast");
    let wgsl = ast.to_compute_wgsl(64, 2.5).expect("wgsl");
    assert!(wgsl.contains("@compute @workgroup_size(4, 4, 4)"));

    let mut ode = WasmOdeWorkspace::try_new(2).expect("ode");
    assert_eq!(ode.dim(), 2);
    assert!(ode.state_ptr() != 0);
    let mut y = [1.0, 0.0];
    let dt_next = ode
        .step_dopri5_harmonic(1.0, 0.0, 0.05, 1e-8, 1e-10, &mut y)
        .expect("dopri5");
    assert!(dt_next > 0.0 && y[0].is_finite() && y[1].is_finite());
    let mut y_stiff = [1.0];
    ode.step_sdirk2_decay(1000.0, 0.0, 0.05, &mut y_stiff)
        .expect("sdirk2");
    assert!(y_stiff[0].is_finite() && y_stiff[0].abs() < 0.2);

    let mut rhs = vec![0.0_f64; 64];
    rhs[3 * 8 + 3] = -1.0;
    let iters = pde
        .solve_poisson_2d(&rhs, false, 1e-8, 200)
        .expect("poisson");
    assert!(iters > 0);
    pde.step_wave_2d_in_place(1.0, 0.0, 0.05, 0.05, 2)
        .expect("wave");
}
