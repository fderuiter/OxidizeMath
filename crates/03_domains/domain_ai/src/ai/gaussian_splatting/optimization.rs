// [cite:gaussian_splatting]
// [cite:engine_symbolic]

use super::structs::Gaussian2D;
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity};
use math_memory::SolverWorkspace;
use math_scalars::{ComplexField, RealField};

/// Adaptive density-control operation selected for a 3D Gaussian primitive during optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityAction {
    /// Duplicate an under-reconstructed small-scale Gaussian along its positional gradient.
    Clone,
    /// Subdivide an over-reconstructed large-scale Gaussian into two smaller Gaussians.
    Split,
    /// Remove a nearly transparent Gaussian whose opacity fell below the pruning threshold.
    Prune,
    /// Retain the Gaussian unchanged for the current optimization step.
    Keep,
}

/// Determines whether a Gaussian should be cloned, split, or pruned.
///
/// Based on gradient magnitude, scale, and opacity thresholds.
///
/// * `grad_magnitude`: The magnitude of the positional gradient for the Gaussian.
/// * `scale_max`: The maximum scale component of the Gaussian.
/// * `opacity`: The opacity of the Gaussian.
/// * `grad_threshold`: Threshold for positional gradient (tau_pos).
/// * `scale_threshold`: Threshold for scale to decide between split vs clone (phi).
/// * `opacity_threshold`: Minimum opacity threshold for pruning.
#[verified_engine::verified]
pub fn determine_density_action(
    grad_magnitude: f64,
    scale_max: f64,
    opacity: f64,
    grad_threshold: f64,
    scale_threshold: f64,
    opacity_threshold: f64,
) -> DensityAction {
    if opacity < opacity_threshold {
        return DensityAction::Prune;
    }
    if grad_magnitude > grad_threshold {
        if scale_max > scale_threshold {
            return DensityAction::Split;
        }
        return DensityAction::Clone;
    }
    DensityAction::Keep
}

/// Returns a conservative [`TapeCapacity`] for differentiating `num_splats` 2D Gaussians at a pixel.
#[must_use]
#[verified_engine::verified]
pub const fn splat_tape_capacity(num_splats: usize) -> TapeCapacity {
    let m = if num_splats < 1 { 1 } else { num_splats };
    TapeCapacity::new(m * 9 + 16, 32)
}

/// Evaluates exact reverse-mode 2D positional gradients $\nabla_{\boldsymbol{\mu}_i} \mathcal{L}$
/// and opacity gradients $\partial \mathcal{L} / \partial o_i$ for pixel MSE loss via
/// [`ReverseTape::gaussian_splat_alpha_blend`] inside `workspace` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn evaluate_splat_pixel_gradients_into<T: RealField, W: SolverWorkspace + ?Sized>(
    means: &[T],
    conics: &[T],
    opacities: &[T],
    colors: &[T],
    pixel: [T; 2],
    target_rgb: [T; 3],
    workspace: &mut W,
    d_means_out: &mut [T],
    d_opacities_out: &mut [T],
) -> Result<T, SymbolicError> {
    let m = opacities.len();
    let mut tape = ReverseTape::<T>::new(workspace, splat_tape_capacity(m))?;
    let m_s = tape.push_inputs(means)?;
    let c_s = tape.push_inputs(conics)?;
    let o_s = tape.push_inputs(opacities)?;
    let rgb_s = tape.push_inputs(colors)?;
    let cutoff = <T as ComplexField>::from_f64(1e-4);
    let rendered = tape.gaussian_splat_alpha_blend(m_s, c_s, o_s, rgb_s, pixel, cutoff)?;
    let loss = tape.mse_loss(rendered, &target_rgb)?;
    tape.backward(loss)?;
    d_means_out.copy_from_slice(tape.grad_slice(m_s)?);
    d_opacities_out.copy_from_slice(tape.grad_slice(o_s)?);
    tape.value(loss)
}

/// Differentiates `sorted_gaussians` at `pixel` against `target_rgb` on a [`SolverWorkspace`]
/// [`ReverseTape`] and writes adaptive [`DensityAction`] decisions into `actions_out`.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn plan_splat_density_actions_into<W: SolverWorkspace + ?Sized>(
    sorted_gaussians: &[Gaussian2D],
    scales_max: &[f64],
    pixel: [f64; 2],
    target_rgb: [f64; 3],
    grad_threshold: f64,
    scale_threshold: f64,
    opacity_threshold: f64,
    workspace: &mut W,
    actions_out: &mut [DensityAction],
) -> Result<f64, SymbolicError> {
    let m = sorted_gaussians.len();
    if scales_max.len() != m || actions_out.len() != m {
        return Err(SymbolicError::DimensionMismatch {
            expected: m,
            actual: actions_out.len().min(scales_max.len()),
        });
    }
    let mut means = [0.0_f64; 128];
    let mut conics = [0.0_f64; 192];
    let mut opacities = [0.0_f64; 64];
    let mut colors = [0.0_f64; 192];
    let mut d_means = [0.0_f64; 128];
    let mut d_opac = [0.0_f64; 64];
    if m > opacities.len() {
        return Err(SymbolicError::CapacityExceeded {
            required: m,
            capacity: opacities.len(),
        });
    }
    for (i, g) in sorted_gaussians.iter().enumerate() {
        means[i * 2] = g.mean.x;
        means[i * 2 + 1] = g.mean.y;
        conics[i * 3] = g.conic[(0, 0)];
        conics[i * 3 + 1] = g.conic[(0, 1)];
        conics[i * 3 + 2] = g.conic[(1, 1)];
        opacities[i] = g.opacity;
        colors[i * 3] = g.color.x;
        colors[i * 3 + 1] = g.color.y;
        colors[i * 3 + 2] = g.color.z;
    }
    let loss = evaluate_splat_pixel_gradients_into(
        &means[..m * 2],
        &conics[..m * 3],
        &opacities[..m],
        &colors[..m * 3],
        pixel,
        target_rgb,
        workspace,
        &mut d_means[..m * 2],
        &mut d_opac[..m],
    )?;
    for i in 0..m {
        let gx = d_means[i * 2];
        let gy = d_means[i * 2 + 1];
        let grad_norm = gx.hypot(gy);
        actions_out[i] = determine_density_action(
            grad_norm,
            scales_max[i],
            sorted_gaussians[i].opacity,
            grad_threshold,
            scale_threshold,
            opacity_threshold,
        );
    }
    Ok(loss)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::gaussian_splatting::rendering::blend_gaussians;
    use engine_symbolic::tape_workspace_bytes;
    use math_memory::OwnedByteArena;
    use nalgebra::{Matrix2, Point2, Vector3};
    use verified_engine::engine::VerifiedEngine;

    #[test]
    #[verified_engine::verified]
    fn test_density_actions() {
        assert_eq!(
            determine_density_action(0.0, 1.0, 0.001, 0.1, 1.0, 0.01),
            DensityAction::Prune
        );
        assert_eq!(
            determine_density_action(0.2, 0.5, 0.5, 0.1, 1.0, 0.01),
            DensityAction::Clone
        );
        assert_eq!(
            determine_density_action(0.2, 1.5, 0.5, 0.1, 1.0, 0.01),
            DensityAction::Split
        );
        assert_eq!(
            determine_density_action(0.05, 0.5, 0.5, 0.1, 1.0, 0.01),
            DensityAction::Keep
        );
    }

    fn sample_splats() -> Vec<Gaussian2D> {
        vec![
            Gaussian2D {
                mean: Point2::new(0.2, -0.15),
                conic: Matrix2::new(-0.6, -0.1, -0.1, -0.8),
                opacity: 0.7,
                color: Vector3::new(0.9, 0.2, 0.1),
                depth: 1.0,
            },
            Gaussian2D {
                mean: Point2::new(-0.25, 0.3),
                conic: Matrix2::new(-0.5, 0.05, 0.05, -0.7),
                opacity: 0.6,
                color: Vector3::new(0.1, 0.8, 0.4),
                depth: 2.0,
            },
        ]
    }

    #[test]
    fn gaussian_splat_reverse_tape_gradient_parity_and_zero_alloc() {
        let mut splats = sample_splats();
        let (pixel, target) = ([0.05_f64, 0.1], [0.2_f64, 0.6, 0.3]);
        let cap = splat_tape_capacity(2);
        let mut arena =
            OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
        let mut d_means = [0.0_f64; 4];
        let mut d_opac = [0.0_f64; 2];
        let mut actions = [DensityAction::Keep; 2];

        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, metrics) = VerifiedEngine::run_verified(|| {
            let means = [0.2, -0.15, -0.25, 0.3];
            let conics = [-0.6, -0.1, -0.8, -0.5, 0.05, -0.7];
            evaluate_splat_pixel_gradients_into(
                &means,
                &conics,
                &[0.7, 0.6],
                &[0.9, 0.2, 0.1, 0.1, 0.8, 0.4],
                pixel,
                target,
                &mut arena,
                &mut d_means,
                &mut d_opac,
            )
            .expect("splat grads");
            plan_splat_density_actions_into(
                &splats,
                &[0.4, 1.4],
                pixel,
                target,
                0.02,
                1.0,
                0.01,
                &mut arena,
                &mut actions,
            )
            .expect("splat density actions");
        });
        assert_eq!(metrics.heap_allocations, 0);

        let eps = 1e-6_f64;
        let eval_mse = |gs: &[Gaussian2D]| -> f64 {
            let c = blend_gaussians(gs, &Point2::new(pixel[0], pixel[1]));
            ((c.x - target[0]).powi(2) + (c.y - target[1]).powi(2) + (c.z - target[2]).powi(2))
                / 3.0
        };
        for i in 0..2 {
            let ox = splats[i].mean.x;
            splats[i].mean.x = ox + eps;
            let lp = eval_mse(&splats);
            splats[i].mean.x = ox - eps;
            let lm = eval_mse(&splats);
            splats[i].mean.x = ox;
            let fd = (lp - lm) / (2.0 * eps);
            let rel = (d_means[i * 2] - fd).abs() / fd.abs().max(1e-12);
            assert!(rel < 1e-6, "splat[{i}] mean.x rel_err = {rel:e}");
        }
    }
}
