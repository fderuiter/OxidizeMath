//! Thin GUI compatibility shim re-exporting headless WebGPU compute WGSL kernels and specs
//! from `oxidize_core::webgpu`.

pub use oxidizemath::webgpu::{
    compute_workgroup_counts, GpuExtractSpec, GpuPulseSpec, WebGpuDispatchSpec,
    WebGpuDispatcherState, WebGpuFormulaStepSpec, WebGpuQuantumStepSpec, WebGpuTuringStepSpec,
    EXTRACT_DOWNSAMPLE_WGSL, PULSE_COMPUTE_WGSL,
};
