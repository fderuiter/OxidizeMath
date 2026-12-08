//! Multi-pass `@compute` command encoders (`cs_pulse`, `cs_main`, `cs_extract`) and
//! `442,368`-byte `MAP_READ` staging copy helpers for [`super::ResidentGpuWorkspace`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::super::super::{
    compute_workgroup_counts, GpuExtractSpec, GpuPulseSpec, WebGpuDispatchSpec,
    WebGpuFormulaStepSpec, WebGpuQuantumStepSpec, WebGpuTuringStepSpec, MAX_PULSES_PER_SUBMIT,
    MAX_STAGING_READBACK_BYTES,
};
use super::super::{
    GpuBindGroup, GpuBuffer, GpuCommandEncoder, GpuComputePipeline, GpuDevice, GpuQueue,
};
use super::{
    build_bind_group, ensure_generic_buffers, ensure_quantum_basis, ensure_scalar_field,
    ensure_turing_buffers, ResidentGpuWorkspace, SharedGpuCore,
};

impl ResidentGpuWorkspace {
    pub(in super::super) fn encode_turing_resident(
        &mut self,
        device: &GpuDevice,
        spec: WebGpuTuringStepSpec<'_>,
        slot_idx: usize,
    ) -> Option<(GpuBuffer, usize, usize)> {
        let (pipe_key, step_pipe) =
            self.ensure_core_and_pipeline(device, spec.shader_label, spec.wgsl_source, "cs_main")?;
        let core = self.core.as_ref()?;
        ensure_turing_buffers(
            &mut self.turing,
            device,
            core,
            &step_pipe,
            pipe_key,
            spec.dim,
        )?;
        let turing = self.turing.as_mut()?;
        let queue = device.queue();
        let (mut next_parity, mut next_dim, mut next_seed_rev) =
            (turing.parity, turing.dim, turing.seed_revision);
        if next_seed_rev != spec.seed_revision || next_dim != spec.dim {
            let in_arr = js_sys::Float32Array::from(spec.seed_uv?);
            queue.write_buffer(&turing.uv_pair[0], 0.0, &in_arr).ok()?;
            next_parity = 0;
            next_dim = spec.dim;
            next_seed_rev = spec.seed_revision;
        }
        let enc = device.create_command_encoder().ok()?;
        encode_turing_pulses(
            &queue,
            &enc,
            core,
            &turing.pulse_bind_groups,
            next_parity,
            spec.pulses,
        )?;
        if spec.advance_time {
            core.write_u8_32(&queue, &core.step_uniform_buf, spec.uniform_bytes)?;
            let d32 = spec.dim as u32;
            let wgs = compute_workgroup_counts([d32, d32, d32], [4, 4, 4]);
            encode_dispatch(
                &enc,
                &step_pipe,
                &turing.step_bind_groups.as_ref()?[next_parity],
                wgs,
            )?;
            next_parity ^= 1;
        }
        let res = finish_extract_and_submit(
            &queue,
            enc,
            core,
            &turing.extract_bind_groups[next_parity],
            spec.extract,
            slot_idx,
        )?;
        turing.parity = next_parity;
        turing.dim = next_dim;
        turing.seed_revision = next_seed_rev;
        Some(res)
    }

    pub(in super::super) fn encode_quantum_resident(
        &mut self,
        device: &GpuDevice,
        spec: WebGpuQuantumStepSpec<'_>,
        slot_idx: usize,
    ) -> Option<(GpuBuffer, usize, usize)> {
        let (pipe_key, step_pipe) =
            self.ensure_core_and_pipeline(device, spec.shader_label, spec.wgsl_source, "cs_main")?;
        let core = self.core.as_ref()?;
        ensure_scalar_field(&mut self.scalar, &mut self.next_gen, device, core, spec.dim)?;
        ensure_quantum_basis(&mut self.quantum, device, spec.dim)?;
        let quantum = self.quantum.as_mut()?;
        let scalar = self.scalar.as_ref()?;
        let queue = device.queue();
        let mut next_basis_key = quantum.basis_key;
        let mut next_dim = quantum.dim;
        if next_basis_key != spec.basis_key || next_dim != spec.dim {
            let in_arr = js_sys::Float32Array::from(spec.basis_uv?);
            queue.write_buffer(&quantum.basis_buf, 0.0, &in_arr).ok()?;
            next_basis_key = spec.basis_key;
            next_dim = spec.dim;
        }
        let sk = (pipe_key, scalar.generation);
        if quantum.step_bind_group.is_none() || quantum.step_key != sk {
            quantum.step_bind_group = Some(build_bind_group(
                device,
                &step_pipe,
                &[
                    &core.step_uniform_buf,
                    &quantum.basis_buf,
                    &scalar.field_buf,
                ],
            )?);
            quantum.step_key = sk;
        }
        core.write_u8_32(&queue, &core.step_uniform_buf, spec.uniform_bytes)?;
        let enc = device.create_command_encoder().ok()?;
        let d32 = spec.dim as u32;
        encode_dispatch(
            &enc,
            &step_pipe,
            quantum.step_bind_group.as_ref()?,
            compute_workgroup_counts([d32, d32, d32], [4, 4, 4]),
        )?;
        let res = finish_extract_and_submit(
            &queue,
            enc,
            core,
            &scalar.extract_bind_group,
            spec.extract,
            slot_idx,
        )?;
        quantum.basis_key = next_basis_key;
        quantum.dim = next_dim;
        Some(res)
    }

    pub(in super::super) fn encode_formula_resident(
        &mut self,
        device: &GpuDevice,
        spec: WebGpuFormulaStepSpec<'_>,
        slot_idx: usize,
    ) -> Option<(GpuBuffer, usize, usize)> {
        let (pipe_key, step_pipe) =
            self.ensure_core_and_pipeline(device, spec.shader_label, spec.wgsl_source, "cs_main")?;
        let core = self.core.as_ref()?;
        ensure_scalar_field(&mut self.scalar, &mut self.next_gen, device, core, spec.dim)?;
        let scalar = self.scalar.as_mut()?;
        if scalar.formula_bind_group.is_none() || scalar.formula_pipeline_key != pipe_key {
            scalar.formula_bind_group = Some(build_bind_group(
                device,
                &step_pipe,
                &[
                    &core.step_uniform_buf,
                    &core.dummy_input_buf,
                    &scalar.field_buf,
                ],
            )?);
            scalar.formula_pipeline_key = pipe_key;
        }
        let queue = device.queue();
        core.write_u8_48(&queue, &core.step_uniform_buf, spec.uniform_bytes)?;
        let enc = device.create_command_encoder().ok()?;
        let d32 = spec.dim as u32;
        encode_dispatch(
            &enc,
            &step_pipe,
            scalar.formula_bind_group.as_ref()?,
            compute_workgroup_counts([d32, d32, d32], [4, 4, 4]),
        )?;
        finish_extract_and_submit(
            &queue,
            enc,
            core,
            &scalar.extract_bind_group,
            spec.extract,
            slot_idx,
        )
    }

    pub(in super::super) fn encode_generic(
        &mut self,
        device: &GpuDevice,
        spec: WebGpuDispatchSpec<'_>,
        slot_idx: usize,
    ) -> Option<(GpuBuffer, usize, usize)> {
        let out_bytes = spec.output_len.checked_mul(4)?;
        if out_bytes > MAX_STAGING_READBACK_BYTES {
            return None;
        }
        let (_, pipe) = self.ensure_core_and_pipeline(
            device,
            spec.shader_label,
            spec.wgsl_source,
            spec.entry_point,
        )?;
        let core = self.core.as_ref()?;
        ensure_generic_buffers(
            &mut self.generic,
            device,
            spec.uniform_bytes.len(),
            spec.input_f32.len().checked_mul(4)?,
            out_bytes,
        )?;
        let gen_bufs = self.generic.as_ref()?;
        let queue = device.queue();
        if !spec.uniform_bytes.is_empty() {
            queue
                .write_buffer(
                    &gen_bufs.uniform_buf,
                    0.0,
                    &js_sys::Uint8Array::from(spec.uniform_bytes),
                )
                .ok()?;
        }
        if !spec.input_f32.is_empty() {
            queue
                .write_buffer(
                    &gen_bufs.input_buf,
                    0.0,
                    &js_sys::Float32Array::from(spec.input_f32),
                )
                .ok()?;
        }
        let bg = build_bind_group(
            device,
            &pipe,
            &[
                &gen_bufs.uniform_buf,
                &gen_bufs.input_buf,
                &gen_bufs.output_buf,
            ],
        )?;
        let enc = device.create_command_encoder().ok()?;
        encode_dispatch(&enc, &pipe, &bg, spec.workgroups)?;
        let staging = core.staging_pair[slot_idx].clone();
        enc.copy_buffer_to_buffer(&gen_bufs.output_buf, 0.0, &staging, 0.0, out_bytes as f64)
            .ok()?;
        queue
            .submit(&js_sys::Array::of1(&enc.finish().ok()?))
            .ok()?;
        Some((staging, spec.output_len, out_bytes))
    }
}

fn encode_turing_pulses(
    queue: &GpuQueue,
    enc: &GpuCommandEncoder,
    core: &SharedGpuCore,
    pulse_bgs: &[[GpuBindGroup; 2]],
    parity: usize,
    pulses: &[GpuPulseSpec],
) -> Option<()> {
    for (i, pulse) in pulses.iter().take(MAX_PULSES_PER_SUBMIT).enumerate() {
        core.write_u8_32(
            queue,
            &core.pulse_uniform_bufs[i],
            &pulse.to_uniform_bytes(),
        )?;
        encode_dispatch(
            enc,
            &core.pulse_pipeline,
            &pulse_bgs[i][parity],
            pulse.workgroups(),
        )?;
    }
    Some(())
}

fn encode_dispatch(
    enc: &GpuCommandEncoder,
    pipeline: &GpuComputePipeline,
    bg: &GpuBindGroup,
    workgroups: [u32; 3],
) -> Option<()> {
    let pass = enc.begin_compute_pass().ok()?;
    pass.set_pipeline(pipeline).ok()?;
    pass.set_bind_group(0, bg).ok()?;
    let [wx, wy, wz] = workgroups;
    pass.dispatch_workgroups(wx.max(1), wy.max(1), wz.max(1))
        .ok()?;
    pass.end().ok()
}

fn finish_extract_and_submit(
    queue: &GpuQueue,
    enc: GpuCommandEncoder,
    core: &SharedGpuCore,
    extract_bg: &GpuBindGroup,
    extract: GpuExtractSpec,
    slot_idx: usize,
) -> Option<(GpuBuffer, usize, usize)> {
    let out_scalars = extract.output_scalars();
    let out_bytes = extract.output_bytes();
    if out_bytes == 0 || out_bytes > MAX_STAGING_READBACK_BYTES {
        return None;
    }
    core.write_u8_32(
        queue,
        &core.extract_uniform_buf,
        &extract.to_uniform_bytes(),
    )?;
    encode_dispatch(
        &enc,
        &core.extract_pipeline,
        extract_bg,
        extract.workgroups(),
    )?;
    let staging = core.staging_pair[slot_idx].clone();
    enc.copy_buffer_to_buffer(&core.extract_buf, 0.0, &staging, 0.0, out_bytes as f64)
        .ok()?;
    let cmd_buf = enc.finish().ok()?;
    queue.submit(&js_sys::Array::of1(&cmd_buf)).ok()?;
    Some((staging, out_scalars, out_bytes))
}
