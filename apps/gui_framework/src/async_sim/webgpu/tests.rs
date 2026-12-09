//! Host and headless Chromium (`wasm32`) tests for [`super::WebGpuComputeDispatcher`].

use super::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

const MINIMAL_COMPUTE_WGSL: &str = "\
struct Params { scale: f32, _p0: f32, _p1: f32, _p2: f32 };
@group(0) @binding(0) var<uniform> u_p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(4, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < 4u) { dst[gid.x] = src[gid.x] * u_p.scale; }
}
";

#[test]
fn test_workgroup_counts_and_double_buffered_staging_slot_rotation() {
    assert_eq!(
        compute_workgroup_counts([128, 128, 128], [4, 4, 4]),
        [32, 32, 32]
    );
    assert_eq!(compute_workgroup_counts([50, 50, 1], [8, 8, 1]), [7, 7, 1]);
    assert_eq!(compute_workgroup_counts([0, 0, 0], [0, 4, 4]), [1, 1, 1]);
    assert_eq!(GPU_BUFFER_USAGE_MAP_READ, 0x0001);
    assert_eq!(GPU_BUFFER_USAGE_STORAGE, 0x0080);

    let mut dispatcher = WebGpuComputeDispatcher::new();
    assert_eq!(dispatcher.active_staging_slot(), 0);
    let uniform = [0u8; 16];
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    let dispatched = dispatcher.submit_compute(WebGpuDispatchSpec {
        shader_label: "unit_test_compute",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        entry_point: "cs_main",
        workgroups: [1, 1, 1],
        uniform_bytes: &uniform,
        input_f32: &input,
        output_len: 4,
    });
    assert!(!dispatched);
    assert_eq!(dispatcher.active_staging_slot(), 1);
    assert_eq!(dispatcher.state(), WebGpuDispatcherState::Unavailable);
    let mut out = [0.0_f32; 4];
    assert!(dispatcher.poll_readback(&mut out).is_none());
}

#[test]
fn test_staging_readback_cap_442kb_and_resident_ping_pong_specs() {
    assert_eq!(MAX_EXTRACTED_VOLUMETRIC_DIM, 48);
    assert_eq!(MAX_STAGING_READBACK_SCALARS, 110_592);
    assert_eq!(MAX_STAGING_READBACK_BYTES, 442_368);
    assert!(PULSE_COMPUTE_WGSL.contains("@compute @workgroup_size(4, 4, 4)"));
    assert!(PULSE_COMPUTE_WGSL.contains("fn cs_pulse("));
    assert!(EXTRACT_DOWNSAMPLE_WGSL.contains("@compute @workgroup_size(4, 4, 4)"));
    assert!(EXTRACT_DOWNSAMPLE_WGSL.contains("fn cs_extract("));

    let pulse = GpuPulseSpec {
        dim: 128,
        rad: 18,
        center: [64, 64, 64],
        inv_sigma_sq: 0.0073,
        du_amp: 0.85,
        dv_amp: -0.25,
    };
    assert_eq!(pulse.to_uniform_bytes().len(), 32);
    assert_eq!(pulse.workgroups(), [10, 10, 10]);

    let extract = GpuExtractSpec {
        src_dim: 128,
        dst_dim: 48,
        src_stride: 2,
        offset_bias: 1.0,
        clamp_min: -3.4e38,
        clamp_max: 3.4e38,
    };
    assert_eq!(extract.to_uniform_bytes().len(), 32);
    assert_eq!(extract.output_scalars(), 110_592);
    assert_eq!(extract.output_bytes(), 442_368);
    assert_eq!(extract.workgroups(), [12, 12, 12]);
    assert_resident_dispatcher_contracts(pulse, extract);
}

fn assert_resident_dispatcher_contracts(pulse: GpuPulseSpec, extract: GpuExtractSpec) {
    let mut dispatcher = WebGpuComputeDispatcher::new();
    assert!(!dispatcher.has_pending_readback());
    assert!(!dispatcher.needs_turing_seed(1, 128));
    assert!(!dispatcher.needs_quantum_basis(1, 128));
    let oversized = WebGpuDispatchSpec {
        shader_label: "oversized_16mb_rejected",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        entry_point: "cs_main",
        workgroups: [1, 1, 1],
        uniform_bytes: &[0u8; 16],
        input_f32: &[1.0_f32; 4],
        output_len: 128 * 128 * 128 * 2,
    };
    assert!(!dispatcher.submit_compute(oversized));

    let u32_bytes = [0u8; 32];
    let u48_bytes = [0u8; 48];
    let pulses = [pulse];
    assert_eq!(dispatcher.turing_ping_pong_parity(), 0);
    let _ = dispatcher.submit_turing_resident(WebGpuTuringStepSpec {
        shader_label: "turing_step",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        dim: 128,
        advance_time: true,
        uniform_bytes: &u32_bytes,
        seed_revision: 1,
        seed_uv: None,
        pulses: &pulses,
        extract,
    });
    assert_eq!(dispatcher.turing_ping_pong_parity(), 1);
    assert_eq!(dispatcher.last_staging_copy_bytes(), 442_368);

    let _ = dispatcher.submit_quantum_resident(WebGpuQuantumStepSpec {
        shader_label: "quantum_step",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        dim: 128,
        uniform_bytes: &u32_bytes,
        basis_key: 7,
        basis_uv: None,
        extract,
    });
    let _ = dispatcher.submit_formula_resident(WebGpuFormulaStepSpec {
        shader_label: "formula_step",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        dim: 128,
        uniform_bytes: &u48_bytes,
        extract,
    });
    assert_eq!(dispatcher.last_staging_copy_bytes(), 442_368);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_ready_to_unavailable_retirement_records_fault_and_emits_single_warning() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let mut dispatcher = WebGpuComputeDispatcher::new();
    dispatcher.force_ready_for_test();
    assert_eq!(dispatcher.state(), WebGpuDispatcherState::Ready);
    assert!(!dispatcher.is_retired());
    assert!(dispatcher.fault_reason().is_none());

    let warnings = Arc::new(AtomicUsize::new(0));
    let warnings_clone = Arc::clone(&warnings);
    oxidizemath::diagnostics::global_bus().register_listener(move |ev| {
        if ev.severity == oxidizemath::diagnostics::Severity::Warning
            && ev.metadata.get("source").map(String::as_str) == Some("WasmWebGpuDispatcher")
        {
            warnings_clone.fetch_add(1, Ordering::SeqCst);
        }
    });

    dispatcher.retire_with_fault_for_test("WebGPU device lost");
    assert_eq!(dispatcher.state(), WebGpuDispatcherState::Unavailable);
    assert!(dispatcher.is_retired());
    assert_eq!(
        dispatcher.fault_reason().as_deref(),
        Some("WebGPU device lost")
    );
    let announcement = dispatcher
        .take_retirement_announcement()
        .expect("one-shot retirement announcement");
    assert!(announcement.contains("WebGPU device lost"));
    assert!(dispatcher.take_retirement_announcement().is_none());

    // Subsequent faults after retirement must not overwrite the original fault or re-emit warnings.
    dispatcher.retire_with_fault_for_test("WebGPU staging mapAsync rejected");
    assert_eq!(
        dispatcher.fault_reason().as_deref(),
        Some("WebGPU device lost")
    );
    assert!(dispatcher.take_retirement_announcement().is_none());
    assert_eq!(warnings.load(Ordering::SeqCst), 1);
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test]
fn wasm_webgpu_dispatcher_probes_navigator_gpu_and_handles_missing_adapter_cleanly() {
    let has_gpu = WebGpuComputeDispatcher::has_navigator_gpu();
    let mut dispatcher = WebGpuComputeDispatcher::new();
    if has_gpu {
        assert_eq!(dispatcher.state(), WebGpuDispatcherState::Uninitialized);
    } else {
        assert_eq!(dispatcher.state(), WebGpuDispatcherState::Unavailable);
    }
    let uniform = [0u8; 16];
    let input = [1.0_f32, 2.0, 3.0, 4.0];
    let _ = dispatcher.submit_compute(WebGpuDispatchSpec {
        shader_label: "wasm_smoke_compute",
        wgsl_source: MINIMAL_COMPUTE_WGSL,
        entry_point: "cs_main",
        workgroups: [1, 1, 1],
        uniform_bytes: &uniform,
        input_f32: &input,
        output_len: 4,
    });
    assert!(matches!(
        dispatcher.state(),
        WebGpuDispatcherState::Initializing
            | WebGpuDispatcherState::Ready
            | WebGpuDispatcherState::Unavailable
    ));
    let mut out = [0.0_f32; 4];
    let _ = dispatcher.poll_readback(&mut out);
}
