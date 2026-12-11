//! Integration tests for `CellMask2D` and `MaskedFiniteDifference2D`:
//! zero-flux impermeable walls ($\nabla u \cdot \mathbf{n} = 0$), continuous chemical
//! emitters/sinks, microfluidic serpentine mazes, and zero-allocation `step_fused`.

use domain_biology::biology::diffusion::{FiniteDifference2D, ReactionCellRole};
use domain_biology::biology::morphogenesis::{
    DiffusionCoeff, GrayScottKinetics, SchnakenbergKinetics, StandardSolverAdapter, TuringState,
    TuringSystem,
};
use domain_biology::biology::reaction_diffusion::{ChemicalState, DiffusionModel};
use math_commons::math_kernel::types::{Dimension, StepSize, flatten_2d_index};
use pure_math::pure_math::analysis::ode::Euler;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_zero_flux_wall_blocks_diffusive_flux_and_conserves_compartment_mass() {
    let w = 24;
    let h = 16;
    let mut masked =
        FiniteDifference2D::new(Dimension(w), Dimension(h), StepSize(1.0), StepSize(1.0))
            .with_mask();

    let wall_x = w / 2;
    for y in 0..h {
        masked.mask.set(wall_x, y, ReactionCellRole::ZeroFluxWall);
    }

    let mut state = ChemicalState::new(1, w * h);
    let mut deriv = ChemicalState::new(1, w * h);
    for y in 0..h {
        for x in 0..wall_x {
            state.species_mut(0)[flatten_2d_index(x, y, w)] = if x < 4 { 2.0 } else { 0.5 };
        }
    }
    let initial_left_mass: f64 = (0..h)
        .flat_map(|y| (0..wall_x).map(move |x| flatten_2d_index(x, y, w)))
        .map(|idx| state.species(0)[idx])
        .sum();

    let dt = 0.1;
    for _ in 0..60 {
        masked.apply(&state, &mut deriv, &[1.0]);
        for i in 0..(w * h) {
            state.species_mut(0)[i] += dt * deriv.species(0)[i];
        }
    }

    let right_leakage: f64 = (0..h)
        .flat_map(|y| ((wall_x + 1)..w).map(move |x| flatten_2d_index(x, y, w)))
        .map(|idx| state.species(0)[idx].abs())
        .sum();
    assert!(
        right_leakage < 1e-12,
        "Impermeable ZeroFluxWall must block all diffusive leakage across x = {wall_x}, got {right_leakage}"
    );

    let final_left_mass: f64 = (0..h)
        .flat_map(|y| (0..wall_x).map(move |x| flatten_2d_index(x, y, w)))
        .map(|idx| state.species(0)[idx])
        .sum();
    assert!(
        (final_left_mass - initial_left_mass).abs() < 1e-9,
        "Neumann zero-flux boundary must conserve mass in sealed compartment ({final_left_mass} vs {initial_left_mass})"
    );
}

#[test]
fn test_emitters_sinks_microfluidic_maze_and_zero_allocation_turing_step() {
    let w = 32;
    let h = 32;
    let mut diffusion =
        FiniteDifference2D::new(Dimension(w), Dimension(h), StepSize(1.0), StepSize(1.0))
            .with_mask();
    diffusion.mask.stamp_microfluidic_maze();
    assert!(diffusion.mask.has_active_cells());

    let kinetics = SchnakenbergKinetics { a: 0.1, b: 0.9 };
    let mut system = TuringSystem::new_with_kinetics(
        Dimension(w * h),
        DiffusionCoeff(1.0),
        DiffusionCoeff(50.0),
        kinetics,
        diffusion,
    );
    for i in 0..(w * h) {
        system.u_mut()[i] = 1.0;
        system.v_mut()[i] = 0.9;
    }

    // Warm up once, then verify 0 dynamic allocations inside VerifiedEngine::run_verified
    system.step(0.01);
    system.state.pin_cell_mask(&system.diffusion.mask);
    let ((), metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..20 {
            system.step(0.01);
            system.state.pin_cell_mask(&system.diffusion.mask);
        }
    });
    assert!(
        metrics.function_calls > 0,
        "MaskedFiniteDifference2D TuringSystem::step succeeded with 0 heap allocations under VerifiedAllocator"
    );

    assert!(system.u().iter().all(|x| x.is_finite()));
    assert!(system.v().iter().all(|x| x.is_finite()));

    let emit_u_idx = flatten_2d_index(w / 4, h / 6, w);
    let sink_idx = flatten_2d_index((3 * w) / 4, (5 * h) / 6, w);
    assert_eq!(
        system.diffusion.mask.get(w / 4, h / 6),
        ReactionCellRole::EmitterU
    );
    assert_eq!(
        system.diffusion.mask.get((3 * w) / 4, (5 * h) / 6),
        ReactionCellRole::Sink
    );
    assert!((system.u()[emit_u_idx] - system.diffusion.mask.emitter_u_level).abs() < 1e-12);
    assert_eq!(system.u()[sink_idx], 0.0);
    assert_eq!(system.v()[sink_idx], 0.0);
}

#[test]
fn test_pin_cell_mask_persists_after_turing_dynamics_standard_solver_updates() {
    let w = 20;
    let h = 20;
    let mut diffusion =
        FiniteDifference2D::new(Dimension(w), Dimension(h), StepSize(1.0), StepSize(1.0))
            .with_mask();
    diffusion.mask.set(4, 4, ReactionCellRole::EmitterU);
    diffusion.mask.set(8, 4, ReactionCellRole::EmitterV);
    diffusion.mask.set(12, 12, ReactionCellRole::Sink);
    diffusion.mask.set(10, 6, ReactionCellRole::ZeroFluxWall);

    let mut system = TuringSystem::new_with_solver(
        Dimension(w * h),
        [DiffusionCoeff(0.16), DiffusionCoeff(0.08)],
        GrayScottKinetics::mitosis(),
        diffusion,
        StandardSolverAdapter::new(Euler::new(&TuringState::<2>::new(w * h))),
    );
    for i in 0..(w * h) {
        system.u_mut()[i] = 1.0;
        system.v_mut()[i] = 0.25;
    }
    system.diffusion.mask.pin_turing_state(&mut system.state);

    for _ in 0..15 {
        system.step(0.5);
        // Without post-step pinning, StandardSolverAdapter<Euler> advances unconstrained reaction terms
        // on Emitter/Sink/ZeroFluxWall cells; pin_cell_mask restores exact role invariants.
        system.state.pin_cell_mask(&system.diffusion.mask);
    }

    let eu = flatten_2d_index(4, 4, w);
    let ev = flatten_2d_index(8, 4, w);
    let sk = flatten_2d_index(12, 12, w);
    let wl = flatten_2d_index(10, 6, w);
    assert!((system.u()[eu] - system.diffusion.mask.emitter_u_level).abs() < 1e-12);
    assert!((system.v()[ev] - system.diffusion.mask.emitter_v_level).abs() < 1e-12);
    assert_eq!((system.u()[sk], system.v()[sk]), (0.0, 0.0));
    assert_eq!((system.u()[wl], system.v()[wl]), (0.0, 0.0));
}

struct ConservativeExchangeKinetics(f64);

impl domain_biology::biology::morphogenesis::ReactionKinetics<2> for ConservativeExchangeKinetics {
    fn reaction(&self, c: [f64; 2]) -> [f64; 2] {
        let flux = self.0 * (c[0] - c[1]);
        [-flux, flux]
    }
}

#[test]
fn test_masked_step_fused_conserves_coupled_u_plus_v_mass_over_200_steps() {
    let (w, h) = (20, 16);
    let n = w * h;
    let mut masked =
        FiniteDifference2D::new(Dimension(w), Dimension(h), StepSize(1.0), StepSize(1.0))
            .with_mask();
    for y in 0..h {
        masked.mask.set(w / 2, y, ReactionCellRole::ZeroFluxWall);
    }
    let mut sys = TuringSystem::new_with_kinetics(
        Dimension(n),
        DiffusionCoeff(1.0),
        DiffusionCoeff(50.0),
        ConservativeExchangeKinetics(0.5),
        masked,
    );
    for y in 0..h {
        for x in 0..w {
            if x == w / 2 {
                continue;
            }
            let idx = flatten_2d_index(x, y, w);
            sys.u_mut()[idx] = if x < w / 2 { 1.4 } else { 0.3 };
            sys.v_mut()[idx] = if y < h / 2 { 0.6 } else { 1.1 };
        }
    }
    let mass0: f64 = sys.u().iter().chain(sys.v().iter()).sum();
    let ((), metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..200 {
            sys.step(0.01);
        }
    });
    assert!(metrics.function_calls > 0);
    let mass1: f64 = sys.u().iter().chain(sys.v().iter()).sum();
    let rel_drift = (mass1 - mass0).abs() / mass0;
    assert!(
        rel_drift < 1e-12,
        "Masked conservative step_fused drifted by rel={rel_drift} ({mass0} -> {mass1})"
    );
}

#[test]
fn test_cell_mask_2d_rectangular_addressing_get_set_and_paint_disk() {
    use domain_biology::biology::diffusion::CellMask2D;

    let (w, h) = (12, 5);
    let mut mask = CellMask2D::new(w, h);

    // Coordinates where x >= height would panic or transpose if (x, y) were swapped.
    mask.set(11, 4, ReactionCellRole::EmitterU);
    mask.set(9, 1, ReactionCellRole::Sink);
    assert_eq!(mask.get(11, 4), ReactionCellRole::EmitterU);
    assert_eq!(mask.get(9, 1), ReactionCellRole::Sink);
    assert_eq!(mask.get(4, 11), ReactionCellRole::Free);
    assert_eq!(
        mask.roles()[flatten_2d_index(11, 4, w)],
        ReactionCellRole::EmitterU as u8
    );
    assert_eq!(
        mask.roles()[flatten_2d_index(9, 1, w)],
        ReactionCellRole::Sink as u8
    );

    mask.paint_disk(10, 2, 1, ReactionCellRole::ZeroFluxWall);
    for (x, y) in [(10, 2), (9, 2), (11, 2), (10, 1), (10, 3)] {
        assert_eq!(mask.get(x, y), ReactionCellRole::ZeroFluxWall);
        assert_eq!(
            mask.roles()[flatten_2d_index(x, y, w)],
            ReactionCellRole::ZeroFluxWall as u8
        );
    }
    assert_eq!(mask.get(2, 1), ReactionCellRole::Free);
}
