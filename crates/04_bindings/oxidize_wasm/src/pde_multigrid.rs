//! Feature-gated (`multigrid`) `#[wasm_bindgen]` geometric V-cycle multigrid 2D Poisson entry point
//! wrapping `engine_pde::MultigridPoissonSolver`.
// [cite:engine_pde]

use crate::error::WasmSdkError;
use crate::memory::try_alloc_vec;
use crate::pde::MAX_PDE_CELLS;
use engine_pde::{GridBoundary, MultigridPoissonSolver, OwnedByteArena, PdeError};
use math_scalars::ArenaLayout;
use wasm_bindgen::prelude::*;

/// Optional feature-gated (`multigrid`) WebAssembly workspace exposing geometric V-cycle 2D
/// Poisson solving from `engine_pde`.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmMultigridWorkspace {
    width: usize,
    height: usize,
    dx: f64,
    dy: f64,
    u: Vec<f64>,
    scratch: OwnedByteArena,
    last_residual: f64,
}

#[wasm_bindgen]
impl WasmMultigridWorkspace {
    /// Pre-allocates a 2D geometric V-cycle multigrid workspace of shape `width x height`.
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(width: usize, height: usize, dx: f64, dy: f64) -> Result<Self, WasmSdkError> {
        let cells = width.saturating_mul(height);
        if width < 2 || height < 2 || cells > MAX_PDE_CELLS {
            return Err(WasmSdkError::invalid_argument(
                "E_MG_GRID_SIZE",
                format!("Multigrid grid ({width}x{height}) must be >= 2x2 and <= {MAX_PDE_CELLS}"),
                MAX_PDE_CELLS,
                cells,
            ));
        }
        if !(dx > 0.0 && dx.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "dx" }.into());
        }
        if !(dy > 0.0 && dy.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "dy" }.into());
        }
        let cap = MultigridPoissonSolver::scratch_len_2d(width, height);
        let mut layout = ArenaLayout::new();
        layout.reserve::<f64>(cap + 16)?;
        let scratch = OwnedByteArena::try_with_capacity(layout.total_bytes())?;
        let u = try_alloc_vec(
            cells,
            0.0_f64,
            "E_MG_ALLOC",
            "Failed to reserve multigrid solution buffer",
        )?;
        Ok(Self {
            width,
            height,
            dx,
            dy,
            u,
            scratch,
            last_residual: 0.0,
        })
    }

    /// Grid width $N_x$.
    #[wasm_bindgen(js_name = width)]
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Grid height $N_y$.
    #[wasm_bindgen(js_name = height)]
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Total cell count (`width * height`).
    #[wasm_bindgen(js_name = gridLen)]
    #[must_use]
    pub fn grid_len(&self) -> usize {
        self.u.len()
    }

    /// Byte offset of the solution buffer `u` in WASM linear memory (`Float64Array` view).
    #[wasm_bindgen(js_name = uPtr)]
    #[must_use]
    pub fn u_ptr(&self) -> usize {
        self.u.as_ptr() as usize
    }

    /// Euclidean residual norm $\|-\nabla^2 u + f\|_2$ reported by the most recent solve.
    #[wasm_bindgen(js_name = lastResidual)]
    #[must_use]
    pub fn last_residual(&self) -> f64 {
        self.last_residual
    }

    /// Resets the solution buffer `u` to zero.
    #[wasm_bindgen(js_name = clearSolution)]
    pub fn clear_solution(&mut self) {
        self.u.fill(0.0);
        self.last_residual = 0.0;
    }

    /// Solves the 2D Poisson equation $\nabla^2 u = \text{rhs}$ in place using geometric V-cycles,
    /// returning the V-cycle count.
    #[wasm_bindgen(js_name = solvePoisson2d)]
    pub fn solve_poisson_2d(
        &mut self,
        rhs: &[f64],
        periodic: bool,
        tol: f64,
        max_cycles: usize,
    ) -> Result<usize, WasmSdkError> {
        let solver = MultigridPoissonSolver::try_new(tol, max_cycles, 2, 2)?;
        let bc = if periodic {
            GridBoundary::Periodic
        } else {
            GridBoundary::Dirichlet(0.0)
        };
        let mut ws = self.scratch.as_arena();
        let report = solver.solve_2d(
            rhs,
            &mut self.u,
            self.width,
            self.height,
            self.dx,
            self.dy,
            bc,
            &mut ws,
        )?;
        self.last_residual = report.residual_norm;
        Ok(report.iterations)
    }
}

impl WasmMultigridWorkspace {
    /// Immutable Rust slice view of the solved potential field `u`.
    #[must_use]
    pub fn u_slice(&self) -> &[f64] {
        &self.u
    }
}
