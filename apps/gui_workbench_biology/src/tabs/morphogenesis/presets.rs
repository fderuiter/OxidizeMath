use super::advection::{
    default_morpho_inlet_u, default_morpho_viscosity, is_default_morpho_inlet_u,
    is_default_morpho_viscosity, MorphogenesisAdvectionState, MAX_LATTICE_JET_SPEED,
    MAX_MORPHO_VISCOSITY, MIN_MORPHO_VISCOSITY,
};
use super::tool::MorphogenesisTool;
use crate::async_sim::SimWorkerState;
use crate::framework::decode_rle_mask;
use crate::framework::recovery::{DiagnosticReport, FiniteStateGuard};
use crate::presets::MorphogenesisKineticsMode;
use oxidizemath::biology::morphogenesis::{GrayScottKinetics, SchnakenbergKinetics};
use oxidizemath::scientific_metadata::theory::TheoryDescribable;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

impl FiniteStateGuard for MorphogenesisTool {
    #[oxidizemath::verified_engine::verified]
    fn is_finite_state(&self) -> bool {
        self.worker.state() != SimWorkerState::Faulted
            && self.worker.diagnostic_report().is_none()
            && FiniteStateGuard::is_finite_state(&self.local_runner)
    }

    fn diagnostic_report(&self) -> Option<&DiagnosticReport> {
        self.worker.diagnostic_report()
    }

    fn diverged(&self) -> bool {
        !FiniteStateGuard::is_finite_state(self)
    }

    fn auto_scale_step_size(&mut self) {
        let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
        p.dt = (p.dt * 0.5).max(1e-4);
        drop(p);
        self.reset_system();
    }

    fn clamp_parameters(&mut self) {
        let mode = {
            let mut ks = self
                .kinetics_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            ks.f = ks.f.clamp(0.0, 0.12);
            ks.k = ks.k.clamp(0.0, 0.12);
            ks.mode
        };
        let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
        p.a = p.a.clamp(0.0, 1.0);
        p.b = p.b.clamp(0.0, 2.0);
        match mode {
            MorphogenesisKineticsMode::Schnakenberg => {
                p.d_u = p.d_u.clamp(0.1, 5.0);
                p.d_v = p.d_v.clamp(10.0, 200.0);
                p.dt = p.dt.clamp(0.001, 0.1);
            }
            MorphogenesisKineticsMode::GrayScott => {
                p.d_u = p.d_u.clamp(0.01, 1.0);
                p.d_v = p.d_v.clamp(0.005, 1.0);
                p.dt = p.dt.clamp(0.001, 2.0);
            }
        }
        let d_u = p.d_u;
        let d_v = p.d_v;
        self.clamp_advection_and_cfl(d_u, d_v, &mut p.dt);
        drop(p);
        self.reset_system();
    }

    fn reset_parameters(&mut self) {
        let gs = GrayScottKinetics::mitosis();
        {
            let mut ks = self
                .kinetics_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            ks.mode = MorphogenesisKineticsMode::Schnakenberg;
            ks.f = gs.f;
            ks.k = gs.k;
        }
        *self
            .advection_state
            .write()
            .unwrap_or_else(|e| e.into_inner()) = MorphogenesisAdvectionState::default();
        self.live_velocity_peaks = [0.0, 0.0];
        {
            let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
            p.a = 0.1;
            p.b = 0.9;
            p.d_u = 1.0;
            p.d_v = 100.0;
            p.dt = 0.05;
            p.mask_rle = None;
        }
        self.mask_cells.fill(0);
        self.mask_rle
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.theory.mode = MorphogenesisKineticsMode::Schnakenberg;
        self.auto_dt
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.reset_system();
    }
}

#[cfg(test)]
pub use super::starter_presets::{
    PRESET_GRAY_SCOTT_CORAL, PRESET_GRAY_SCOTT_MITOSIS, PRESET_GRAY_SCOTT_SOLITONS,
};

fn default_true() -> bool {
    true
}

fn is_true(val: &bool) -> bool {
    *val
}

fn default_grid_dim() -> usize {
    100
}

fn default_morpho_a() -> f64 {
    0.1
}

fn default_morpho_b() -> f64 {
    0.9
}

fn default_gray_scott_f() -> f64 {
    GrayScottKinetics::mitosis().f
}

fn default_gray_scott_k() -> f64 {
    GrayScottKinetics::mitosis().k
}

/// Complete validated state schema for [`super::MorphogenesisTool`], compatible with `PRESET_TURING_*`
/// and `GrayScott` (`Mitosis`, `Coral`) modes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphogenesisToolState {
    /// Schnakenberg activator production rate `a` (`0.0..=1.0`).
    #[serde(default = "default_morpho_a")]
    pub a: f64,
    /// Schnakenberg inhibitor production rate `b` (`0.0..=2.0`).
    #[serde(default = "default_morpho_b")]
    pub b: f64,
    /// Species `u` diffusion coefficient `D_u`.
    pub d_u: f64,
    /// Species `v` diffusion coefficient `D_v`.
    pub d_v: f64,
    /// Integration time step `dt`.
    pub dt: f64,
    /// Whether 2D Forward Euler CFL substepping automatically splits `dt` when advection is disabled.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub auto_dt: bool,
    /// Spatial grid width (`1..=512`).
    #[serde(default = "default_grid_dim")]
    pub width: usize,
    /// Spatial grid height (`1..=512`).
    #[serde(default = "default_grid_dim")]
    pub height: usize,
    /// Reaction kinetics family (`Schnakenberg` or `GrayScott`).
    #[serde(default)]
    pub kinetics_mode: MorphogenesisKineticsMode,
    /// Gray-Scott substrate feed rate `f` (`0.0..=0.12`).
    #[serde(default = "default_gray_scott_f")]
    pub f: f64,
    /// Gray-Scott autocatalyst kill rate `k` (`0.0..=0.12`).
    #[serde(default = "default_gray_scott_k")]
    pub k: f64,
    /// Optional worker execution state (`Running` when omitted unless `paused == Some(true)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<SimWorkerState>,
    /// Legacy boolean pause flag accepted on deserialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    /// Deferred start flag keeping hidden tabs idle until first rendered frame.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pending_initial_start: bool,
    /// Optional counterfactual shadow twin fork descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork: Option<super::counterfactual::MorphogenesisForkDescriptor>,
    /// Optional RLE-encoded `ReactionCellRole` mask (`[role, run_len]` pairs).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mask_rle: Vec<[u32; 2]>,
    /// Optional RLE-encoded spatial `(a, b)` reaction mask (`0`=base, `1`=stripe, `2`=spot).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinetics_mask_rle: Option<String>,
    /// Persisted visibility of the progressive 2D parameter atlas (never raster pixels).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub atlas_visible: bool,
    /// Persisted `(x, y)` axis parameter keys for the 2D parameter atlas.
    #[serde(
        default = "super::atlas::default_morpho_atlas_axes",
        skip_serializing_if = "super::atlas::is_default_morpho_atlas_axes"
    )]
    pub atlas_axes: [String; 2],
    /// Whether coupled Lattice Boltzmann wind-tunnel advection is active.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub advection_enabled: bool,
    /// Freestream horizontal inflow speed `u_in` (`0.0..=MAX_LATTICE_JET_SPEED`).
    #[serde(
        default = "default_morpho_inlet_u",
        skip_serializing_if = "is_default_morpho_inlet_u"
    )]
    pub inlet_u: f64,
    /// Lattice kinematic viscosity $\nu$ (`MIN_MORPHO_VISCOSITY..=MAX_MORPHO_VISCOSITY`).
    #[serde(
        default = "default_morpho_viscosity",
        skip_serializing_if = "is_default_morpho_viscosity"
    )]
    pub viscosity: f64,
}

impl MorphogenesisToolState {
    /// Validates finiteness and mode-specific domain bounds for reaction-diffusion parameters.
    pub fn validate(&self) -> Result<(), crate::GuiError> {
        let base_checks = [
            ("a", self.a, 0.0, 1.0),
            ("b", self.b, 0.0, 2.0),
            ("f", self.f, 0.0, 0.12),
            ("k", self.k, 0.0, 0.12),
            ("inlet_u", self.inlet_u, 0.0, MAX_LATTICE_JET_SPEED),
            (
                "viscosity",
                self.viscosity,
                MIN_MORPHO_VISCOSITY,
                MAX_MORPHO_VISCOSITY,
            ),
        ];
        for (name, val, min, max) in base_checks.into_iter().chain(match self.kinetics_mode {
            MorphogenesisKineticsMode::Schnakenberg => [
                ("d_u", self.d_u, 0.1, 5.0),
                ("d_v", self.d_v, 10.0, 200.0),
                ("dt", self.dt, 1e-4, 0.1),
            ],
            MorphogenesisKineticsMode::GrayScott => [
                ("d_u", self.d_u, 0.01, 1.0),
                ("d_v", self.d_v, 0.005, 1.0),
                ("dt", self.dt, 1e-4, 2.0),
            ],
        }) {
            if !val.is_finite() || val < min || val > max {
                return Err(crate::GuiError::from(format!(
                    "Morphogenesis parameter '{name}' = {val} must be finite within [{min}, {max}]"
                )));
            }
        }
        if self.width == 0 || self.width > 512 || self.height == 0 || self.height > 512 {
            return Err(crate::GuiError::from(format!(
                "Morphogenesis dimensions {}x{} must be within 1..=512",
                self.width, self.height
            )));
        }
        if let Some(ref fork) = self.fork {
            fork.validate()?;
        }
        if !self.mask_rle.is_empty() {
            decode_rle_mask(&self.mask_rle, self.width * self.height)?;
        }
        if let Some(ref rle) = self.kinetics_mask_rle {
            let _ = crate::framework::decode_u8_grid(rle, self.width, self.height, 2)?;
        }
        let valid_axes = super::atlas::MORPHO_ATLAS_AXIS_PAIRS
            .iter()
            .chain(super::gray_scott_atlas::GRAY_SCOTT_ATLAS_AXIS_PAIRS.iter())
            .any(|&(xk, yk)| xk == self.atlas_axes[0] && yk == self.atlas_axes[1]);
        if !valid_axes {
            return Err(crate::GuiError::from(format!(
                "Invalid Morphogenesis atlas axes ('{}', '{}')",
                self.atlas_axes[0], self.atlas_axes[1]
            )));
        }
        Ok(())
    }

    pub(crate) fn resolve_target_state(&self) -> SimWorkerState {
        self.state.unwrap_or_else(|| {
            if self.paused.unwrap_or(false) {
                SimWorkerState::Ready
            } else {
                SimWorkerState::Running
            }
        })
    }
}

/// Deterministic PCG-style PRNG used to seed reproducible initial perturbations across 2D/3D grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    /// Creates a new deterministic PRNG seeded with `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Samples a uniform `f64` in `[0.0, 1.0]`.
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let x = self.state;
        let x = x ^ (x >> 18);
        let rot = (x >> 27) as u32;
        let val = (x as u32).rotate_right(rot);
        (val as f64) / (u32::MAX as f64)
    }

    /// Samples a uniform `f64` in `[min, max]`.
    pub fn range(&mut self, min: f64, max: f64) -> f64 {
        min + self.next_f64() * (max - min)
    }
}

/// GUI [`TheoryDescribable`] wrapper around [`SchnakenbergKinetics`] and [`GrayScottKinetics`].
#[derive(Clone, Debug)]
pub struct MorphogenesisTheory {
    #[doc(hidden)]
    pub mode: MorphogenesisKineticsMode,
    schnakenberg: SchnakenbergKinetics,
    gray_scott: GrayScottKinetics,
}

impl Default for MorphogenesisTheory {
    fn default() -> Self {
        Self {
            mode: MorphogenesisKineticsMode::Schnakenberg,
            schnakenberg: SchnakenbergKinetics { a: 0.1, b: 0.9 },
            gray_scott: GrayScottKinetics::mitosis(),
        }
    }
}

impl TheoryDescribable for MorphogenesisTheory {
    fn theory_description(&self) -> String {
        match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => self.schnakenberg.theory_description(),
            MorphogenesisKineticsMode::GrayScott => self.gray_scott.theory_description(),
        }
    }

    fn phonetic_description(&self) -> String {
        match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => self.schnakenberg.phonetic_description(),
            MorphogenesisKineticsMode::GrayScott => self.gray_scott.phonetic_description(),
        }
    }

    fn theory_citation(&self) -> String {
        match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => self.schnakenberg.theory_citation(),
            MorphogenesisKineticsMode::GrayScott => self.gray_scott.theory_citation(),
        }
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        let mut descs = match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => self.schnakenberg.available_descriptions(),
            MorphogenesisKineticsMode::GrayScott => self.gray_scott.available_descriptions(),
        };
        descs.insert(
            "activator_diffusion".to_string(),
            "Spatial diffusion coefficient D_u of morphogen species u.".to_string(),
        );
        descs.insert(
            "inhibitor_diffusion".to_string(),
            "Spatial diffusion coefficient D_v of morphogen species v.".to_string(),
        );
        descs.insert(
            "dt".to_string(),
            "Explicit Forward Euler integration time step bounded by the 2D diffusion CFL limit."
                .to_string(),
        );
        descs
    }

    fn theory_parameters(
        &self,
    ) -> HashMap<String, oxidizemath::scientific_metadata::theory::ParameterConstraint> {
        use oxidizemath::scientific_metadata::theory::ParameterConstraint;
        match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => {
                let mut map = self.schnakenberg.theory_parameters();
                map.insert(
                    "d_u".to_string(),
                    ParameterConstraint {
                        min: 0.1,
                        max: 5.0,
                        step: 0.05,
                    },
                );
                map.insert(
                    "d_v".to_string(),
                    ParameterConstraint {
                        min: 10.0,
                        max: 200.0,
                        step: 1.0,
                    },
                );
                map.insert(
                    "dt".to_string(),
                    ParameterConstraint {
                        min: 1e-4,
                        max: 0.1,
                        step: 5e-4,
                    },
                );
                map
            }
            MorphogenesisKineticsMode::GrayScott => {
                let mut map = self.gray_scott.theory_parameters();
                map.insert(
                    "d_u".to_string(),
                    ParameterConstraint {
                        min: 0.02,
                        max: 0.50,
                        step: 0.005,
                    },
                );
                map.insert(
                    "d_v".to_string(),
                    ParameterConstraint {
                        min: 0.01,
                        max: 0.25,
                        step: 0.005,
                    },
                );
                map.insert(
                    "dt".to_string(),
                    ParameterConstraint {
                        min: 0.05,
                        max: 1.60,
                        step: 0.01,
                    },
                );
                map
            }
        }
    }

    fn theory_latex_equation(&self) -> Option<String> {
        match self.mode {
            MorphogenesisKineticsMode::Schnakenberg => {
                self.schnakenberg.theory_latex_equation().or_else(|| {
                    Some(
                        r"\frac{\partial u}{\partial t} = D_u \nabla^2 u + a - u + u^2 v,\quad \frac{\partial v}{\partial t} = D_v \nabla^2 v + b - u^2 v"
                            .to_string(),
                    )
                })
            }
            MorphogenesisKineticsMode::GrayScott => {
                self.gray_scott.theory_latex_equation().or_else(|| {
                    Some(
                        r"\frac{\partial u}{\partial t} = D_u \nabla^2 u - u v^2 + f(1 - u),\quad \frac{\partial v}{\partial t} = D_v \nabla^2 v + u v^2 - (f + k)v"
                            .to_string(),
                    )
                })
            }
        }
    }
}
