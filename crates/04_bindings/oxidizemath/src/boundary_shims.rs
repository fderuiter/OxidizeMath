//! Zero-cost boundary condition conversion shims bridging Tier 1 (`oxidize_core`, `pure_math`)
//! boundary representations into Tier 2 `engine_pde::BoundaryCondition`.

use ::pure_math::pure_math::analysis::pde::DirichletBoundary;
use ::pure_math::pure_math::analysis::pde::wave_2d::BoundaryMode2D;
use engine_pde::BoundaryCondition;

/// Maps a Tier 1 [`BoundaryMode2D`] wave-tank / plate boundary into a Tier 2 [`BoundaryCondition`].
///
/// Reference: Strikwerda (2004), *Finite Difference Schemes and Partial Differential Equations*,
/// DOI: 10.1137/1.9780898717938.
///
/// # Stability
/// Pure tag conversion with zero allocation and constant-time execution; boundary stability is
/// governed by the receiving `engine_pde` operator.
///
/// # Domain of Validity
/// `Dirichlet`, `Clamped`, and `Sponge` (fixed outer rim) map to `BoundaryCondition::Dirichlet`,
/// while free-edge `Neumann` maps to `BoundaryCondition::Neumann`.
///
/// # Example
///
/// ```
/// use oxidizemath::boundary_shims::wave_boundary_to_engine_pde;
/// use oxidizemath::engine_pde::BoundaryCondition;
/// use oxidizemath::pure_math::analysis::pde::wave_2d::BoundaryMode2D;
///
/// assert_eq!(
///     wave_boundary_to_engine_pde(BoundaryMode2D::Dirichlet),
///     BoundaryCondition::Dirichlet(0.0)
/// );
/// assert_eq!(
///     wave_boundary_to_engine_pde(BoundaryMode2D::Neumann),
///     BoundaryCondition::Neumann
/// );
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn wave_boundary_to_engine_pde(mode: BoundaryMode2D) -> BoundaryCondition {
    match mode {
        BoundaryMode2D::Dirichlet | BoundaryMode2D::Clamped | BoundaryMode2D::Sponge => {
            BoundaryCondition::Dirichlet(0.0)
        }
        BoundaryMode2D::Neumann => BoundaryCondition::Neumann,
    }
}

/// Maps an `oxidize_core::boundary::NeumannBoundary` marker into [`BoundaryCondition::Neumann`].
///
/// Reference: Strikwerda (2004), DOI: 10.1137/1.9780898717938.
///
/// # Stability
/// Zero-cost constant-time conversion with no floating-point operations.
///
/// # Domain of Validity
/// Always valid for discrete zero-flux Neumann lattice boundaries.
///
/// # Example
///
/// ```
/// use oxidizemath::boundary_shims::core_neumann_to_engine_pde;
/// use oxidizemath::engine_pde::BoundaryCondition;
///
/// let bc = oxidize_core::boundary::NeumannBoundary;
/// assert_eq!(core_neumann_to_engine_pde(&bc), BoundaryCondition::Neumann);
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn core_neumann_to_engine_pde(
    _bc: &oxidize_core::boundary::NeumannBoundary,
) -> BoundaryCondition {
    BoundaryCondition::Neumann
}

/// Maps a Tier 1 `pure_math` [`DirichletBoundary`] into [`BoundaryCondition::Dirichlet`] by sampling
/// its boundary function at `(sample_x, sample_y)`.
///
/// Reference: Strikwerda (2004), DOI: 10.1137/1.9780898717938.
///
/// # Stability
/// Zero-allocation conversion; constant boundary profiles map exactly to `BoundaryCondition::Dirichlet(v)`.
///
/// # Domain of Validity
/// Valid for finite `(sample_x, sample_y)` where `bc.function` returns a finite scalar.
///
/// # Example
///
/// ```
/// use oxidizemath::boundary_shims::pure_dirichlet_to_engine_pde;
/// use oxidizemath::engine_pde::BoundaryCondition;
/// use oxidizemath::pure_math::analysis::pde::DirichletBoundary;
///
/// let bc = DirichletBoundary { function: Box::new(|_, _| 1.5) };
/// assert_eq!(
///     pure_dirichlet_to_engine_pde(&bc, 0.0, 0.0),
///     BoundaryCondition::Dirichlet(1.5)
/// );
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn pure_dirichlet_to_engine_pde(
    bc: &DirichletBoundary,
    sample_x: f64,
    sample_y: f64,
) -> BoundaryCondition {
    BoundaryCondition::Dirichlet((bc.function)(sample_x, sample_y))
}

/// Maps a Tier 1 `pure_math` `NeumannBoundary` marker into [`BoundaryCondition::Neumann`].
///
/// Reference: Strikwerda (2004), DOI: 10.1137/1.9780898717938.
///
/// # Stability
/// Zero-cost constant-time conversion.
///
/// # Domain of Validity
/// Always valid for zero-flux Neumann boundary tags.
///
/// # Example
///
/// ```
/// use oxidizemath::boundary_shims::pure_neumann_to_engine_pde;
/// use oxidizemath::engine_pde::BoundaryCondition;
/// use oxidizemath::pure_math::analysis::pde::NeumannBoundary;
///
/// let bc = NeumannBoundary { function: Box::new(|_, _| 0.0) };
/// assert_eq!(pure_neumann_to_engine_pde(&bc), BoundaryCondition::Neumann);
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn pure_neumann_to_engine_pde(
    _bc: &::pure_math::pure_math::analysis::pde::NeumannBoundary,
) -> BoundaryCondition {
    BoundaryCondition::Neumann
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boundary_shims_map_all_modes_zero_cost() {
        assert_eq!(
            wave_boundary_to_engine_pde(BoundaryMode2D::Dirichlet),
            BoundaryCondition::Dirichlet(0.0)
        );
        assert_eq!(
            wave_boundary_to_engine_pde(BoundaryMode2D::Clamped),
            BoundaryCondition::Dirichlet(0.0)
        );
        assert_eq!(
            wave_boundary_to_engine_pde(BoundaryMode2D::Sponge),
            BoundaryCondition::Dirichlet(0.0)
        );
        assert_eq!(
            wave_boundary_to_engine_pde(BoundaryMode2D::Neumann),
            BoundaryCondition::Neumann
        );
        assert_eq!(
            core_neumann_to_engine_pde(&oxidize_core::boundary::NeumannBoundary),
            BoundaryCondition::Neumann
        );
        let dir = DirichletBoundary {
            function: Box::new(|_, _| 2.25),
        };
        assert_eq!(
            pure_dirichlet_to_engine_pde(&dir, 0.0, 0.0),
            BoundaryCondition::Dirichlet(2.25)
        );
        let neu = ::pure_math::pure_math::analysis::pde::NeumannBoundary {
            function: Box::new(|_, _| 0.0),
        };
        assert_eq!(pure_neumann_to_engine_pde(&neu), BoundaryCondition::Neumann);
    }
}
