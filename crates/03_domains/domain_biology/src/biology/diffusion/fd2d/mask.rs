//! Spatial cell-role masks for 2D reaction-diffusion microfluidics:
//! internal zero-flux walls, persistent `u`/`v` chemical emitters, and sinks.

use super::{FiniteDifference2D, SpatialDiffusion};
use crate::biology::diffusion::fd2d::geometry::GeometryStrategy;
use crate::biology::morphogenesis::reaction::ReactionKinetics;
use crate::biology::reaction_diffusion::{ChemicalState, DiffusionModel, ReactionDiffusionError};
use engine_pde::FusedStencilStepper;

/// Discrete boundary/source role assigned to a 2D reaction-diffusion lattice cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReactionCellRole {
    /// Standard interior fluid cell evolving under coupled reaction-diffusion PDEs.
    #[default]
    Free = 0,
    /// Impermeable wall enforcing internal zero-flux ($\nabla u \cdot \mathbf{n} = 0$) reflection.
    ZeroFluxWall = 1,
    /// Persistent chemical source injecting activator species `u` (species index `0`).
    EmitterU = 2,
    /// Persistent chemical source injecting inhibitor species `v` (species index `1`).
    EmitterV = 3,
    /// Chemical absorber clamping local species concentrations to zero.
    Sink = 4,
}

impl ReactionCellRole {
    /// Converts a compact byte code into a [`ReactionCellRole`].
    #[verified_engine::verified]
    pub fn from_u8(code: u8) -> Self {
        match code {
            1 => Self::ZeroFluxWall,
            2 => Self::EmitterU,
            3 => Self::EmitterV,
            4 => Self::Sink,
            _ => Self::Free,
        }
    }
}

/// Pre-allocated 2D spatial mask storing per-cell [`ReactionCellRole`] values.
#[derive(Debug, Clone)]
pub struct CellMask2D {
    width: usize,
    height: usize,
    roles: Vec<u8>,
    has_active: bool,
    /// Pinned activator concentration at [`ReactionCellRole::EmitterU`] cells.
    pub emitter_u_level: f64,
    /// Pinned inhibitor concentration at [`ReactionCellRole::EmitterV`] cells.
    pub emitter_v_level: f64,
}

impl CellMask2D {
    /// Fallibly allocates an all-`Free` 2D cell mask for a `width x height` grid.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(
        width: usize,
        height: usize,
    ) -> Result<Self, crate::biology::reaction_diffusion::ReactionDiffusionError> {
        if width == 0 || height == 0 {
            return Err(ReactionDiffusionError::ZeroGridSize);
        }
        let len = width
            .checked_mul(height)
            .ok_or(ReactionDiffusionError::GridDimensionsOverflow { width, height })?;
        Ok(Self {
            width,
            height,
            roles: vec![ReactionCellRole::Free as u8; len],
            has_active: false,
            emitter_u_level: 1.8,
            emitter_v_level: 1.8,
        })
    }

    /// Allocates an all-`Free` 2D cell mask for a `width x height` grid; prefer [`Self::try_new`].
    #[verified_engine::verified]
    pub fn new(width: usize, height: usize) -> Self {
        Self::try_new(width, height).expect("Mask grid size overflow")
    }

    /// Returns the grid width.
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns the grid height.
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns the raw row-major `u8` role buffer.
    #[verified_engine::verified]
    pub fn roles(&self) -> &[u8] {
        &self.roles
    }

    /// Returns `true` when at least one cell is non-`Free`.
    #[verified_engine::verified]
    pub fn has_active_cells(&self) -> bool {
        self.has_active
    }

    /// Reads the [`ReactionCellRole`] at `(x, y)`.
    #[verified_engine::verified]
    pub fn get(&self, x: usize, y: usize) -> ReactionCellRole {
        if x < self.width && y < self.height {
            ReactionCellRole::from_u8(self.roles[math_scalars::flatten_2d_index(y, x, self.width)])
        } else {
            ReactionCellRole::Free
        }
    }

    /// Sets the [`ReactionCellRole`] at `(x, y)`.
    #[verified_engine::verified]
    pub fn set(&mut self, x: usize, y: usize, role: ReactionCellRole) {
        if x < self.width && y < self.height {
            self.roles[math_scalars::flatten_2d_index(y, x, self.width)] = role as u8;
            if role != ReactionCellRole::Free {
                self.has_active = true;
            } else {
                self.recompute_active_flag();
            }
        }
    }

    /// Paints a filled circular disk of `role` centered at `(cx, cy)`.
    #[verified_engine::verified]
    pub fn paint_disk(&mut self, cx: i32, cy: i32, radius: i32, role: ReactionCellRole) {
        let r = radius.max(0);
        let r_sq = r * r;
        let w = self.width as i32;
        let h = self.height as i32;
        for y in (cy - r)..=(cy + r) {
            for x in (cx - r)..=(cx + r) {
                if x >= 0 && x < w && y >= 0 && y < h && (x - cx).pow(2) + (y - cy).pow(2) <= r_sq {
                    self.roles
                        [math_scalars::flatten_2d_index(y as usize, x as usize, self.width)] =
                        role as u8;
                }
            }
        }
        self.recompute_active_flag();
    }

    /// Resets every cell in the mask to [`ReactionCellRole::Free`].
    #[verified_engine::verified]
    pub fn clear(&mut self) {
        self.roles.fill(ReactionCellRole::Free as u8);
        self.has_active = false;
    }

    /// Replaces the mask buffer from a validated byte slice without reallocating.
    #[verified_engine::verified]
    pub fn set_roles_slice(
        &mut self,
        bytes: &[u8],
    ) -> Result<(), crate::biology::reaction_diffusion::ReactionDiffusionError> {
        let expected = self.roles.len();
        if bytes.len() != expected {
            return Err(ReactionDiffusionError::CellMaskLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }
        for (dst, &code) in self.roles.iter_mut().zip(bytes.iter()) {
            *dst = ReactionCellRole::from_u8(code) as u8;
        }
        debug_assert_eq!(self.roles.len(), bytes.len());
        self.recompute_active_flag();
        Ok(())
    }

    /// Stamps a microfluidic chicane maze with zero-flux baffles, upstream `u`/`v`
    /// emitters, and a downstream chemical sink.
    #[verified_engine::verified]
    pub fn stamp_microfluidic_maze(&mut self) {
        self.clear();
        let w = self.width;
        let h = self.height;
        if w < 12 || h < 12 {
            return;
        }
        let wall = ReactionCellRole::ZeroFluxWall;
        let y1 = h / 3;
        let y2 = (2 * h) / 3;
        for dy in 0..2 {
            let r1 = (y1 + dy).min(h - 1);
            for x in 0..((3 * w) / 4) {
                self.set(x, r1, wall);
            }
            let r2 = (y2 + dy).min(h - 1);
            for x in (w / 4)..w {
                self.set(x, r2, wall);
            }
        }
        self.paint_disk(
            (w / 4) as i32,
            (h / 6) as i32,
            3,
            ReactionCellRole::EmitterU,
        );
        self.paint_disk(
            (w / 2) as i32,
            (h / 6) as i32,
            3,
            ReactionCellRole::EmitterV,
        );
        self.paint_disk(
            ((3 * w) / 4) as i32,
            ((5 * h) / 6) as i32,
            4,
            ReactionCellRole::Sink,
        );
    }

    #[verified_engine::verified]
    fn recompute_active_flag(&mut self) {
        self.has_active = self
            .roles
            .iter()
            .any(|&b| b != ReactionCellRole::Free as u8);
    }

    /// Pins persistent emitter, sink, and zero-flux wall concentrations onto `state` in place
    /// with zero heap allocations.
    #[verified_engine::verified]
    pub fn pin_turing_state(&self, state: &mut crate::biology::morphogenesis::TuringState<2>) {
        if !self.has_active {
            return;
        }
        let len = self.roles.len().min(state.len());
        let emit_u = self.emitter_u_level;
        let emit_v = self.emitter_v_level;
        let [ref mut u, ref mut v] = state.concentrations;
        for idx in 0..len {
            match ReactionCellRole::from_u8(self.roles[idx]) {
                ReactionCellRole::ZeroFluxWall | ReactionCellRole::Sink => {
                    u[idx] = 0.0;
                    v[idx] = 0.0;
                }
                ReactionCellRole::EmitterU => u[idx] = emit_u,
                ReactionCellRole::EmitterV => v[idx] = emit_v,
                ReactionCellRole::Free => {}
            }
        }
    }
}

/// Masked 2D finite-difference operator enforcing internal zero-flux walls,
/// persistent `u`/`v` emitters, and sinks with zero heap allocations during stepping.
#[derive(Debug, Clone)]
pub struct MaskedFiniteDifference2D {
    /// Underlying Cartesian 5-point stencil operator.
    pub base: FiniteDifference2D,
    /// Spatial cell-role mask.
    pub mask: CellMask2D,
}

pub(super) use super::{bounded_cfl_substeps, is_reflective_for_species};

const MAX_MASKED_SUBSTEPS: usize = 128;

#[derive(Clone, Copy)]
struct FreeCellCtx {
    idx: usize,
    nb: [usize; 4],
    inv_dx_sq: f64,
    inv_dy_sq: f64,
    dt: f64,
}

impl MaskedFiniteDifference2D {
    /// Creates a masked 2D finite-difference operator matching `base`'s grid dimensions.
    #[verified_engine::verified]
    pub fn new(base: FiniteDifference2D) -> Self {
        let w = *base.geometry.width;
        let h = *base.geometry.height;
        Self {
            base,
            mask: CellMask2D::new(w, h),
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn neighbor_val(&self, slice: &[f64], u_c: f64, nb_idx: usize, s: usize, n: usize) -> f64 {
        if is_reflective_for_species(self.mask.roles[nb_idx], s, n) {
            u_c
        } else {
            slice[nb_idx]
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn cell_laplacian(
        &self,
        slice: &[f64],
        u_c: f64,
        nb: [usize; 4],
        inv_sq: (f64, f64),
        species_info: (usize, usize),
    ) -> f64 {
        let (s, n) = species_info;
        let u_l = self.neighbor_val(slice, u_c, nb[0], s, n);
        let u_r = self.neighbor_val(slice, u_c, nb[1], s, n);
        let u_u = self.neighbor_val(slice, u_c, nb[2], s, n);
        let u_d = self.neighbor_val(slice, u_c, nb[3], s, n);
        ((u_l - u_c) + (u_r - u_c)) * inv_sq.0 + ((u_u - u_c) + (u_d - u_c)) * inv_sq.1
    }

    #[inline]
    #[verified_engine::verified]
    fn step_free_cell<const N: usize, K: ReactionKinetics<N>>(
        &self,
        state: &[&[f64]; N],
        next_state: &mut [&mut [f64]; N],
        ctx: FreeCellCtx,
        coeffs: [f64; N],
        kinetics: &K,
    ) {
        let mut curr = [0.0; N];
        for s in 0..N {
            curr[s] = state[s][ctx.idx];
        }
        let rates = kinetics.reaction_at(ctx.idx, curr);
        let inv_sq = (ctx.inv_dx_sq, ctx.inv_dy_sq);
        for s in 0..N {
            let u_c = curr[s];
            let lap = self.cell_laplacian(state[s], u_c, ctx.nb, inv_sq, (s, N));
            let diff = coeffs[s].max(0.0) * lap;
            next_state[s][ctx.idx] = u_c + ctx.dt * (diff + rates[s]);
        }
    }
}

impl DiffusionModel for MaskedFiniteDifference2D {
    #[verified_engine::verified]
    fn apply(&self, state: &ChemicalState, out: &mut ChemicalState, coeffs: &[f64]) {
        if !self.mask.has_active {
            DiffusionModel::apply(&self.base, state, out, coeffs);
            return;
        }
        let w = *self.base.geometry.width;
        let h = *self.base.geometry.height;
        let inv_sq = (
            1.0 / (*self.base.geometry.dx() * *self.base.geometry.dx()),
            1.0 / (*self.base.geometry.dy() * *self.base.geometry.dy()),
        );
        let num_species = state.num_species();
        for (s, &coeff) in coeffs.iter().enumerate().take(num_species) {
            let src = state.species(s);
            let dst = out.species_mut(s);
            for y in 0..h {
                let (y_u, y_d) = (y.saturating_sub(1), (y + 1).min(h - 1));
                for x in 0..w {
                    let idx = y * w + x;
                    if is_reflective_for_species(self.mask.roles[idx], s, num_species) {
                        dst[idx] = 0.0;
                        continue;
                    }
                    let nb = [
                        y * w + x.saturating_sub(1),
                        y * w + (x + 1).min(w - 1),
                        y_u * w + x,
                        y_d * w + x,
                    ];
                    dst[idx] =
                        coeff * self.cell_laplacian(src, src[idx], nb, inv_sq, (s, num_species));
                }
            }
        }
    }
}

impl<const N: usize> SpatialDiffusion<N> for MaskedFiniteDifference2D {
    fn stepper(&self) -> FusedStencilStepper {
        <FiniteDifference2D as SpatialDiffusion<N>>::stepper(&self.base)
    }

    #[verified_engine::verified]
    fn explicit_substep_plan(&self, dt: f64, coeffs: [f64; N]) -> (usize, f64) {
        if !self.mask.has_active {
            return (1, dt);
        }
        let max_d = coeffs.iter().fold(0.0_f64, |acc, &c| acc.max(c.max(0.0)));
        let dx = *self.base.geometry.dx();
        let dy = *self.base.geometry.dy();
        let max_rate = 2.0 * max_d * (1.0 / (dx * dx) + 1.0 / (dy * dy));
        bounded_cfl_substeps(dt, max_rate, MAX_MASKED_SUBSTEPS)
    }

    #[verified_engine::verified]
    fn step_fused<K: ReactionKinetics<N>>(
        &self,
        state: [&[f64]; N],
        mut next_state: [&mut [f64]; N],
        dt: f64,
        coeffs: [f64; N],
        kinetics: &K,
    ) {
        if !self.mask.has_active {
            self.base
                .step_fused(state, next_state, dt, coeffs, kinetics);
            return;
        }
        let (w, h) = (*self.base.geometry.width, *self.base.geometry.height);
        if N == 0 || w == 0 || h == 0 {
            return;
        }
        let inv_dx_sq = 1.0 / (*self.base.geometry.dx() * *self.base.geometry.dx());
        let inv_dy_sq = 1.0 / (*self.base.geometry.dy() * *self.base.geometry.dy());
        for y in 0..h {
            let (y_u, y_d) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let idx = y * w + x;
                match ReactionCellRole::from_u8(self.mask.roles[idx]) {
                    ReactionCellRole::ZeroFluxWall | ReactionCellRole::Sink => {
                        for next_s in next_state.iter_mut().take(N) {
                            next_s[idx] = 0.0;
                        }
                    }
                    ReactionCellRole::EmitterU => {
                        next_state[0][idx] = self.mask.emitter_u_level;
                        for s in 1..N {
                            next_state[s][idx] = state[s][idx];
                        }
                    }
                    ReactionCellRole::EmitterV => {
                        if N > 1 {
                            next_state[0][idx] = state[0][idx];
                            next_state[1][idx] = self.mask.emitter_v_level;
                            for s in 2..N {
                                next_state[s][idx] = state[s][idx];
                            }
                        } else {
                            next_state[0][idx] = self.mask.emitter_v_level;
                        }
                    }
                    ReactionCellRole::Free => {
                        let nb = [
                            y * w + x.saturating_sub(1),
                            y * w + (x + 1).min(w - 1),
                            y_u * w + x,
                            y_d * w + x,
                        ];
                        let ctx = FreeCellCtx {
                            idx,
                            nb,
                            inv_dx_sq,
                            inv_dy_sq,
                            dt,
                        };
                        self.step_free_cell(&state, &mut next_state, ctx, coeffs, kinetics);
                    }
                }
            }
        }
    }

    #[verified_engine::verified]
    fn map_diffusion<F>(&self, state: [&[f64]; N], coeffs: [f64; N], mut op: F)
    where
        F: FnMut(usize, [f64; N], [f64; N]),
    {
        if !self.mask.has_active {
            self.base.map_diffusion(state, coeffs, op);
            return;
        }
        let (w, h) = (*self.base.geometry.width, *self.base.geometry.height);
        let (dx, dy) = (*self.base.geometry.dx(), *self.base.geometry.dy());
        let inv_sq = (1.0 / (dx * dx), 1.0 / (dy * dy));
        for y in 0..h {
            let (y_u, y_d) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let idx = y * w + x;
                let nb = [
                    y * w + x.saturating_sub(1),
                    y * w + (x + 1).min(w - 1),
                    y_u * w + x,
                    y_d * w + x,
                ];
                let mut curr = [0.0; N];
                let mut diffs = [0.0; N];
                for s in 0..N {
                    curr[s] = state[s][idx];
                    if !is_reflective_for_species(self.mask.roles[idx], s, N) {
                        diffs[s] =
                            coeffs[s] * self.cell_laplacian(state[s], curr[s], nb, inv_sq, (s, N));
                    }
                }
                op(idx, curr, diffs);
            }
        }
    }
}
