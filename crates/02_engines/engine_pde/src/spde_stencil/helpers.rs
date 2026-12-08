// [cite:engine_pde]
use crate::boundary::BoundaryCondition;
use crate::error::PdeError;
use crate::fourier_stepper::check_non_neg;
use crate::spde_noise::SpdeNoiseKind;
use crate::stencil::StencilOperators;
use math_commons::math_kernel::types::flatten_2d_index;

#[inline]
pub(crate) fn validate_boundary(bc: BoundaryCondition) -> Result<(), PdeError> {
    if let BoundaryCondition::Dirichlet(val) = bc
        && !val.is_finite()
    {
        return Err(PdeError::InvalidParameter {
            parameter: "boundary",
        });
    }
    Ok(())
}

#[inline]
pub(super) fn validate_noise_kind(noise: SpdeNoiseKind) -> Result<(), PdeError> {
    match noise {
        SpdeNoiseKind::None => Ok(()),
        SpdeNoiseKind::Additive { intensity } => check_non_neg("intensity", intensity),
        SpdeNoiseKind::ConservedFlux { mobility_temp } => {
            check_non_neg("mobility_temp", mobility_temp)
        }
    }
}

#[inline]
pub(super) const fn effective_cahn_hilliard_bc(bc: BoundaryCondition) -> BoundaryCondition {
    match bc {
        BoundaryCondition::SymmetricNeumann => BoundaryCondition::Neumann,
        other => other,
    }
}

#[inline]
pub(super) fn pin_dirichlet_2d(
    field: &mut [f64],
    width: usize,
    height: usize,
    bc: BoundaryCondition,
) {
    let BoundaryCondition::Dirichlet(val) = bc else {
        return;
    };
    if width == 0 || height == 0 {
        return;
    }
    for x in 0..width {
        field[flatten_2d_index(x, 0, width)] = val;
        field[flatten_2d_index(x, height - 1, width)] = val;
    }
    for y in 0..height {
        field[flatten_2d_index(0, y, width)] = val;
        field[flatten_2d_index(width - 1, y, width)] = val;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance_cahn_hilliard_stencil_2d(
    ops: &StencilOperators,
    boundary: BoundaryCondition,
    src: &[f64],
    bulk_mu: &[f64],
    lap_phi: &[f64],
    phi: &mut [f64],
    width: usize,
    height: usize,
    mobility: f64,
    kappa: f64,
    dt: f64,
) -> Result<(), PdeError> {
    let eff_bc = effective_cahn_hilliard_bc(boundary);
    let bulk_bc = match eff_bc {
        BoundaryCondition::Dirichlet(val) => BoundaryCondition::Dirichlet(val * val * val - val),
        other => other,
    };
    for y in 0..height {
        for x in 0..width {
            let idx = flatten_2d_index(x, y, width);
            if let BoundaryCondition::Dirichlet(val) = eff_bc
                && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
            {
                phi[idx] = val;
                continue;
            }
            let lap_bulk = ops.try_laplacian_2d_at(bulk_mu, width, height, x, y, bulk_bc)?;
            let biharm =
                ops.try_eval_biharmonic_2d_from_laplacian(lap_phi, width, height, x, y, eff_bc)?;
            phi[idx] = src[idx] + dt * mobility * (lap_bulk - kappa * biharm);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn advance_diffusion_substeps_2d(
    ops: &StencilOperators,
    boundary: BoundaryCondition,
    substeps: usize,
    src: &mut [f64],
    stage: &mut [f64],
    u: &mut [f64],
    width: usize,
    height: usize,
    diffusivity: f64,
    sub_dt: f64,
) -> Result<(), PdeError> {
    for _ in 0..substeps {
        src.copy_from_slice(u);
        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                if let BoundaryCondition::Dirichlet(val) = boundary
                    && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
                {
                    stage[idx] = val;
                    u[idx] = val;
                    continue;
                }
                let k1 =
                    diffusivity * ops.try_laplacian_2d_at(src, width, height, x, y, boundary)?;
                stage[idx] = src[idx] + sub_dt * k1;
                u[idx] = src[idx] + 0.5 * sub_dt * k1;
            }
        }
        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                if let BoundaryCondition::Dirichlet(val) = boundary
                    && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
                {
                    u[idx] = val;
                    continue;
                }
                let k2 =
                    diffusivity * ops.try_laplacian_2d_at(stage, width, height, x, y, boundary)?;
                u[idx] += 0.5 * sub_dt * k2;
            }
        }
    }
    Ok(())
}

pub(super) fn apply_local_reaction_2d<F: FnMut(f64) -> f64>(
    u: &mut [f64],
    width: usize,
    height: usize,
    dt_react: f64,
    bc: BoundaryCondition,
    reaction: &mut F,
) {
    for y in 0..height {
        for x in 0..width {
            let idx = flatten_2d_index(x, y, width);
            if let BoundaryCondition::Dirichlet(val) = bc
                && (x == 0 || x + 1 == width || y == 0 || y + 1 == height)
            {
                u[idx] = val;
                continue;
            }
            let u0 = u[idx];
            let k1 = reaction(u0);
            let k2 = reaction(u0 + dt_react * k1);
            u[idx] = u0 + 0.5 * dt_react * (k1 + k2);
        }
    }
}
