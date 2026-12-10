//! Unified surface evaluator combining analytical potentials, empirical regression objectives
//! (`MSE`, `MAE`, `Huber`) over preset/formula/table targets, custom compiled `CompiledExpr`
//! predictors, central finite-difference gradients, and sculpted Gaussian barriers/wells.

use super::data::LossMetric;
use super::surfaces::{LandscapeSurface, SculptBump};
use crate::math_commons::ast::CompiledExpr;
use oxidizemath::engine_linalg::Vec2 as Vector2;

const CUSTOM_FD_STEP: f64 = 1e-5;

/// Zero-allocation empirical dataset and loss configuration for [`LandscapeSurface::LinearMse`].
#[derive(Clone, Copy)]
pub struct EmpiricalConfig<'a> {
    /// `targets` (a struct field).
    pub targets: &'a [[f64; 2]],
    /// `metric` (a struct field).
    pub metric: LossMetric,
    /// `huber_delta` (a struct field).
    pub huber_delta: f64,
    /// `is_preset_linear_target` (a struct field).
    pub is_preset_linear_target: bool,
    /// `custom_predictor` (a struct field).
    pub custom_predictor: Option<(&'a CompiledExpr, &'a [f64])>,
}

impl<'a> EmpiricalConfig<'a> {
    /// Evaluates the unregularized empirical risk at `(w, b)`.
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn evaluate_base(self, w: f64, b: f64) -> Option<f64> {
        let n = self.targets.len();
        if n == 0 {
            return None;
        }
        let mut total_loss = 0.0;
        match self.custom_predictor {
            None => {
                for &[x, y] in self.targets {
                    let err = (w * x + b - y).clamp(-1e6, 1e6);
                    total_loss += self.metric.point_loss(err, self.huber_delta);
                }
            }
            Some((compiled, params)) => {
                for &[x, y] in self.targets {
                    let pred = compiled.eval_3d(x, w, b, params);
                    if !pred.is_finite() {
                        return None;
                    }
                    let err = (pred - y).clamp(-1e6, 1e6);
                    total_loss += self.metric.point_loss(err, self.huber_delta);
                }
            }
        }
        let loss = total_loss / (n as f64);
        loss.is_finite().then_some(loss)
    }

    #[must_use]
    /// `gradient_base` (a method).
    pub fn gradient_base(self, w: f64, b: f64) -> Vector2<f64> {
        let n = self.targets.len();
        if n == 0 {
            return Vector2::zeros();
        }
        if self.custom_predictor.is_none() {
            let (mut dw_sum, mut db_sum) = (0.0, 0.0);
            for &[x, y] in self.targets {
                let raw = w * x + b - y;
                if (-1e6..=1e6).contains(&raw) {
                    let dl = self.metric.point_loss_derivative(raw, self.huber_delta);
                    dw_sum += dl * x;
                    db_sum += dl;
                }
            }
            let inv_n = 1.0 / (n as f64);
            return Vector2::new(
                (dw_sum * inv_n).clamp(-1e6, 1e6),
                (db_sum * inv_n).clamp(-1e6, 1e6),
            );
        }
        let h = CUSTOM_FD_STEP;
        let dw = match (self.evaluate_base(w + h, b), self.evaluate_base(w - h, b)) {
            (Some(hi), Some(lo)) => ((hi - lo) / (2.0 * h)).clamp(-1e6, 1e6),
            _ => 0.0,
        };
        let db = match (self.evaluate_base(w, b + h), self.evaluate_base(w, b - h)) {
            (Some(hi), Some(lo)) => ((hi - lo) / (2.0 * h)).clamp(-1e6, 1e6),
            _ => 0.0,
        };
        Vector2::new(dw, db)
    }
}

/// Zero-allocation potential and gradient evaluator over benchmark or empirical surfaces.
#[derive(Clone, Copy)]
pub struct SurfaceEvaluator<'a> {
    /// `surface` (a struct field).
    pub surface: LandscapeSurface,
    /// `bumps` (a struct field).
    pub bumps: &'a [SculptBump],
    /// `empirical` (a struct field).
    pub empirical: Option<EmpiricalConfig<'a>>,
}

impl<'a> SurfaceEvaluator<'a> {
    #[inline]
    #[must_use]
    /// `fn` (an associated function).
    pub const fn new(
        surface: LandscapeSurface,
        bumps: &'a [SculptBump],
        empirical: Option<EmpiricalConfig<'a>>,
    ) -> Self {
        Self {
            surface,
            bumps,
            empirical,
        }
    }

    #[inline]
    #[must_use]
    /// `fn` (a method).
    pub const fn global_minima(self) -> &'static [[f64; 2]] {
        if matches!(self.surface, LandscapeSurface::LinearMse) {
            if let Some(emp) = self.empirical {
                if emp.custom_predictor.is_some() || !emp.is_preset_linear_target {
                    return &[];
                }
            }
        }
        self.surface.global_minima()
    }

    #[inline]
    #[must_use]
    /// `evaluate` (a method).
    pub fn evaluate(self, w: f64, b: f64) -> f64 {
        let base = match (self.surface, self.empirical) {
            (LandscapeSurface::LinearMse, Some(emp)) => emp.evaluate_base(w, b).unwrap_or(f64::NAN),
            _ => self.surface.base_loss(w, b),
        };
        if !base.is_finite() {
            return f64::NAN;
        }
        let mut total = base;
        for bump in self.bumps {
            total += bump.evaluate(w, b);
        }
        total
    }

    #[inline]
    #[must_use]
    /// `gradient` (a method).
    pub fn gradient(self, w: f64, b: f64) -> Vector2<f64> {
        let mut grad = match (self.surface, self.empirical) {
            (LandscapeSurface::LinearMse, Some(emp)) => emp.gradient_base(w, b),
            _ => self.surface.base_gradient(w, b),
        };
        for bump in self.bumps {
            grad += bump.gradient(w, b);
        }
        grad
    }
}

// [cite:modular_polynomials_review]
