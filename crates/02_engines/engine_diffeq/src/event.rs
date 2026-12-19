// [cite:engine_diffeq]
//! `#![no_std]` zero-allocation Brent root-finding event detector over cubic Hermite dense output
//! ([`try_hermite_interpolate`]).

use crate::error::{DiffeqError, carve_real as carve_scalars};
use crate::ode_explicit::try_hermite_interpolate;
use math_memory::SolverWorkspace;
use math_scalars::RealField as Scalar;

/// Scalar event function $g(t, y) = 0$ monitored during ODE/DAE integration.
///
/// Reference: Shampine, Gladwell & Thompson (2003), *Solving ODEs with MATLAB*, Ch. 2;
/// Brent (1973), *Algorithms for Minimization without Derivatives*;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
pub trait EventFunction<T: Scalar> {
    /// Evaluates the event indicator $g(t, y)$ at time `t` and state `y`.
    fn eval(&self, t: T, y: &[T]) -> T;
}

/// Zero-crossing direction filter for [`EventDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EventDirection {
    /// Detect both rising ($-$ to $+$) and falling ($+$ to $-$) zero crossings.
    #[default]
    Both,
    /// Detect only rising crossings ($g(t_0) \le 0$ and $g(t_1) > 0$, or $g(t_0) < 0$ and $g(t_1) \ge 0$).
    Rising,
    /// Detect only falling crossings ($g(t_0) \ge 0$ and $g(t_1) < 0$, or $g(t_0) > 0$ and $g(t_1) \le 0$).
    Falling,
}

/// Converged zero-crossing location returned by [`EventDetector::try_detect_event`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EventLocation<T> {
    /// Event timestamp $t^* = t_0 + \theta^* \Delta t$.
    pub t: T,
    /// Normalized step coordinate $\theta^* \in [0, 1]$.
    pub theta: T,
    /// Residual event value $g(t^*, y(t^*))$.
    pub value: T,
    /// Number of Brent iterations executed.
    pub iterations: usize,
}

#[inline]
fn matches_direction<T: Scalar>(g0: T, g1: T, direction: EventDirection) -> bool {
    if !g0.is_finite() || !g1.is_finite() {
        return false;
    }
    match direction {
        EventDirection::Both => {
            (g0 <= T::ZERO && g1 >= T::ZERO) || (g0 >= T::ZERO && g1 <= T::ZERO)
        }
        EventDirection::Rising => {
            (g0 <= T::ZERO && g1 > T::ZERO) || (g0 < T::ZERO && g1 >= T::ZERO)
        }
        EventDirection::Falling => {
            (g0 >= T::ZERO && g1 < T::ZERO) || (g0 > T::ZERO && g1 <= T::ZERO)
        }
    }
}

#[inline]
fn brent_proposal<T: Scalar>(a: T, b: T, c: T, fa: T, fb: T, fc: T) -> T {
    let two = T::from_f64(2.0);
    if (fa - fc).abs() > T::EPSILON && (fb - fc).abs() > T::EPSILON {
        let s1 = a * fb * fc / ((fa - fb) * (fa - fc));
        let s2 = b * fa * fc / ((fb - fa) * (fb - fc));
        let s3 = c * fa * fb / ((fc - fa) * (fc - fb));
        s1 + s2 + s3
    } else if (fb - fa).abs() > T::EPSILON {
        b - fb * (b - a) / (fb - fa)
    } else {
        (a + b) / two
    }
}

/// Zero-allocation Brent root-finding event detector operating on cubic Hermite dense output.
///
/// Reference: Brent (1973), *Algorithms for Minimization without Derivatives*;
/// Hairer, Nørsett & Wanner (1993), Ch. II.6, DOI: 10.1007/978-3-540-78862-1;
/// [`docs/math_specs/engine_diffeq.md`](../../../../docs/math_specs/engine_diffeq.md).
///
/// # Stability
/// Guarantees superlinear convergence inside every bracketed sign change without leaving $[0, 1]$,
/// falling back to bisection whenever inverse quadratic or secant proposals leave the bracket.
///
/// # Domain of Validity
/// Requires `tol > 0`, `max_iters >= 1`, finite `t0` and `dt > 0`, equal-length state/derivative
/// slices, and workspace capacity `>= Self::scratch_len(state_dim)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EventDetector<T> {
    tol: T,
    max_iters: usize,
    direction: EventDirection,
}

impl<T: Scalar> EventDetector<T> {
    /// Fallibly constructs an [`EventDetector`] with root tolerance `tol`, iteration cap `max_iters`,
    /// and crossing direction filter `direction`.
    pub fn try_new(
        tol: T,
        max_iters: usize,
        direction: EventDirection,
    ) -> Result<Self, DiffeqError> {
        if !(tol > T::ZERO && tol.is_finite()) {
            return Err(DiffeqError::InvalidParameter { parameter: "tol" });
        }
        Ok(Self {
            tol,
            max_iters: max_iters.max(1),
            direction,
        })
    }

    /// Minimum [`SolverWorkspace`] scalar capacity (`state_dim`).
    #[inline]
    pub const fn scratch_len(state_dim: usize) -> usize {
        state_dim
    }

    /// Configured crossing direction filter.
    #[inline]
    pub const fn direction(&self) -> EventDirection {
        self.direction
    }

    /// Locates a zero crossing of `event` over `[t0, t0 + dt]` using Brent's method on
    /// [`try_hermite_interpolate`]. Writes the interpolated state at $t^*$ into `out_y`.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn try_detect_event<E: EventFunction<T> + ?Sized>(
        &self,
        event: &E,
        t0: T,
        dt: T,
        y0: &[T],
        f0: &[T],
        y1: &[T],
        f1: &[T],
        out_y: &mut [T],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<Option<EventLocation<T>>, DiffeqError> {
        let d = y0.len();
        if !(dt > T::ZERO && dt.is_finite() && t0.is_finite()) {
            return Err(DiffeqError::InvalidStepSize);
        }
        if out_y.len() < d {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "out_y",
                required: d,
                actual: out_y.len(),
            });
        }
        let g0 = event.eval(t0, &y0[..d]);
        let g1 = event.eval(t0 + dt, &y1[..d]);
        if !matches_direction(g0, g1, self.direction) {
            return Ok(None);
        }
        if g0 == T::ZERO {
            out_y[..d].copy_from_slice(&y0[..d]);
            return Ok(Some(EventLocation {
                t: t0,
                theta: T::ZERO,
                value: g0,
                iterations: 0,
            }));
        }
        if g1 == T::ZERO {
            out_y[..d].copy_from_slice(&y1[..d]);
            return Ok(Some(EventLocation {
                t: t0 + dt,
                theta: T::ONE,
                value: g1,
                iterations: 0,
            }));
        }

        let mut ws = workspace.reborrow();
        let mut cur = ws.cursor();
        let y_tmp = carve_scalars::<T>(&mut cur, d)?;
        let loc = self.run_brent(event, t0, dt, y0, f0, y1, f1, g0, g1, y_tmp)?;
        try_hermite_interpolate(y0, f0, y1, f1, dt, loc.theta, &mut out_y[..d])?;
        Ok(Some(loc))
    }

    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    fn run_brent<E: EventFunction<T> + ?Sized>(
        &self,
        event: &E,
        t0: T,
        dt: T,
        y0: &[T],
        f0: &[T],
        y1: &[T],
        f1: &[T],
        g0: T,
        g1: T,
        y_tmp: &mut [T],
    ) -> Result<EventLocation<T>, DiffeqError> {
        let (mut a, mut b) = (T::ZERO, T::ONE);
        let (mut fa, mut fb) = (g0, g1);
        if fa.abs() < fb.abs() {
            core::mem::swap(&mut a, &mut b);
            core::mem::swap(&mut fa, &mut fb);
        }
        let (mut c, mut fc) = (a, fa);
        let mut prev_step = b - a;
        let mut used_bisect = true;
        let two = T::from_f64(2.0);
        let three = T::from_f64(3.0);
        let four = T::from_f64(4.0);

        for iter in 1..=self.max_iters {
            if fb.abs() <= self.tol || (b - a).abs() <= self.tol {
                return Ok(EventLocation {
                    t: t0 + b * dt,
                    theta: b,
                    value: fb,
                    iterations: iter,
                });
            }
            let mut s = brent_proposal(a, b, c, fa, fb, fc);
            let lo = ((three * a + b) / four).min(b);
            let hi = ((three * a + b) / four).max(b);
            let out_of_bracket = !(s > lo && s < hi);
            let bad_step = if used_bisect {
                (s - b).abs() >= (b - c).abs() / two || (b - c).abs() < self.tol
            } else {
                (s - b).abs() >= prev_step.abs() / two || prev_step.abs() < self.tol
            };
            if out_of_bracket || bad_step || !s.is_finite() {
                s = (a + b) / two;
                used_bisect = true;
            } else {
                used_bisect = false;
            }
            let s_clamped = s.clamp(T::ZERO, T::ONE);
            try_hermite_interpolate(y0, f0, y1, f1, dt, s_clamped, y_tmp)?;
            let fs = event.eval(t0 + s_clamped * dt, y_tmp);
            prev_step = c - b;
            c = b;
            fc = fb;
            if (fa > T::ZERO && fs < T::ZERO) || (fa < T::ZERO && fs > T::ZERO) {
                b = s_clamped;
                fb = fs;
            } else {
                a = s_clamped;
                fa = fs;
            }
            if fa.abs() < fb.abs() {
                core::mem::swap(&mut a, &mut b);
                core::mem::swap(&mut fa, &mut fb);
            }
        }
        Err(DiffeqError::ConvergenceFailed {
            iterations: self.max_iters,
        })
    }
}
