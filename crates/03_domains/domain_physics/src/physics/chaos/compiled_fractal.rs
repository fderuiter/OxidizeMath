//! Compiled complex escape-time fractal kernel ($z_{n+1} = f(z_n, c)$) with stack-only evaluation.
// [cite:chaos]

use super::fractals::{SMOOTH_ESCAPE_RADIUS_SQR, renormalize_escape_step};
use math_commons::ast::{CompiledExpr, parse};
use math_scalars::Complex;

/// Maximum number of synthesized scalar parameters bound to a [`CompiledFractalKernel`].
pub const MAX_FRACTAL_PARAMS: usize = 8;

/// Immutable compiled complex escape-time iterator $z_{n+1} = f(z_n, c)$ backed by stack buffers.
///
/// ## Mathematical Formulation
/// Iterates $z_{k+1} = f(z_k, c; \theta)$ starting from $z_0$ until $|z_k|^2 > R^2$ or $k = K_{\max}$,
/// supporting Douady-Hubbard smooth escape renormalization and shadow-orbit Lyapunov/period
/// classification on the $c$-plane.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(K_{\max} \cdot L)$ where $L$ is the compiled bytecode length.
/// - **Space**: $\mathcal{O}(1)$ stack register file (`[Complex<f64>; 2 + MAX_FRACTAL_PARAMS]`).
///
/// ## Error Bounds & Conditioning
/// Non-finite iterates terminate immediately; smooth escape times are clamped strictly below
/// `max_iter` to avoid logarithmic overflow near the escape boundary.
///
/// # Examples
/// ```rust
/// # use domain_physics::__doctest_facade as math_explorer;
/// use math_explorer::physics::chaos::CompiledFractalKernel;
/// use math_scalars::Complex;
///
/// let kernel = CompiledFractalKernel::quadratic();
/// assert_eq!(kernel.escape_time(Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), 32), 32);
/// assert!(kernel.escape_time(Complex::new(0.0, 0.0), Complex::new(2.0, 0.0), 32) < 5);
/// ```
#[derive(Clone, Debug)]
pub struct CompiledFractalKernel {
    compiled: CompiledExpr,
    params: [f64; MAX_FRACTAL_PARAMS],
    param_len: usize,
}

impl CompiledFractalKernel {
    /// Builds the canonical quadratic polynomial $z_{n+1} = z_n^2 + c$ without extra parameters,
    /// returning a typed [`crate::error::ChaosError`].
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_quadratic() -> Result<Self, crate::error::ChaosError> {
        let ast = parse("z^2 + c")
            .map_err(|e| crate::error::ChaosError::InvalidParameter(format!("{e:?}")))?;
        let compiled = CompiledExpr::compile_complex(&ast, &["z", "c"])
            .map_err(|e| crate::error::ChaosError::InvalidParameter(format!("{e:?}")))?;
        Ok(Self {
            compiled,
            params: [0.0; MAX_FRACTAL_PARAMS],
            param_len: 0,
        })
    }

    /// Builds the canonical quadratic polynomial $z_{n+1} = z_n^2 + c$ without extra parameters.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn quadratic() -> Self {
        let ast = parse("z^2 + c").expect("quadratic parses");
        let compiled =
            CompiledExpr::compile_complex(&ast, &["z", "c"]).expect("quadratic compiles");
        Self {
            compiled,
            params: [0.0; MAX_FRACTAL_PARAMS],
            param_len: 0,
        }
    }

    /// Constructs a [`CompiledFractalKernel`] from a precompiled complex expression and parameter slice.
    #[must_use]
    #[verified_engine::verified]
    pub fn from_compiled(compiled: CompiledExpr, param_slice: &[f64]) -> Self {
        let param_len = param_slice.len().min(MAX_FRACTAL_PARAMS);
        let mut params = [0.0; MAX_FRACTAL_PARAMS];
        params[..param_len].copy_from_slice(&param_slice[..param_len]);
        Self {
            compiled,
            params,
            param_len,
        }
    }

    /// Evaluates escape-time iterations up to `max_iter` with escape radius $|z|^2 > 4$ on stack buffers.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn escape_time(&self, z0: Complex<f64>, c: Complex<f64>, max_iter: u32) -> u32 {
        let mut vars = [Complex::new(0.0, 0.0); 2 + MAX_FRACTAL_PARAMS];
        vars[0] = z0;
        vars[1] = c;
        for i in 0..self.param_len {
            vars[2 + i] = Complex::new(self.params[i], 0.0);
        }
        let total_vars = 2 + self.param_len;
        let mut iter = 0;
        while iter < max_iter {
            let z = vars[0];
            if !z.re.is_finite() || !z.im.is_finite() || z.norm_sqr() > 4.0 {
                break;
            }
            vars[0] = self.compiled.eval_complex_slice(&vars[..total_vars]);
            iter += 1;
        }
        debug_assert!(iter <= max_iter);
        iter
    }

    /// Evaluates continuous Douady-Hubbard renormalized escape time up to `max_iter` without heap allocation.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn smooth_escape_time(&self, z0: Complex<f64>, c: Complex<f64>, max_iter: u32) -> f64 {
        let mut vars = [Complex::new(0.0, 0.0); 2 + MAX_FRACTAL_PARAMS];
        vars[0] = z0;
        vars[1] = c;
        for i in 0..self.param_len {
            vars[2 + i] = Complex::new(self.params[i], 0.0);
        }
        let total_vars = 2 + self.param_len;
        let mut prev_r2 = z0.norm_sqr();
        for iter in 0..max_iter {
            let z = vars[0];
            let r2 = z.norm_sqr();
            if !z.re.is_finite() || !z.im.is_finite() || !r2.is_finite() {
                return f64::from(iter);
            }
            if r2 > SMOOTH_ESCAPE_RADIUS_SQR {
                return renormalize_escape_step(iter, prev_r2, r2)
                    .min(f64::from(max_iter) - 1.0e-6);
            }
            prev_r2 = r2;
            vars[0] = self.compiled.eval_complex_slice(&vars[..total_vars]);
        }
        f64::from(max_iter)
    }

    /// Traces the critical orbit starting at $z_0 = 0$ for parameter `c` into `out` without heap allocation.
    #[inline]
    #[verified_engine::verified]
    pub fn trace_critical_orbit(&self, c: Complex<f64>, out: &mut [Complex<f64>]) -> usize {
        if out.is_empty() || !c.re.is_finite() || !c.im.is_finite() {
            return 0;
        }
        let mut vars = [Complex::new(0.0, 0.0); 2 + MAX_FRACTAL_PARAMS];
        vars[1] = c;
        for i in 0..self.param_len {
            vars[2 + i] = Complex::new(self.params[i], 0.0);
        }
        let total_vars = 2 + self.param_len;
        let mut written = 0;
        while written < out.len() {
            let z = vars[0];
            if !z.re.is_finite() || !z.im.is_finite() {
                break;
            }
            out[written] = z;
            written += 1;
            if z.norm_sqr() > 16.0 {
                break;
            }
            vars[0] = self.compiled.eval_complex_slice(&vars[..total_vars]);
        }
        debug_assert!(written <= out.len());
        written
    }

    #[inline]
    #[verified_engine::verified]
    fn init_shadow_vars(
        &self,
        c: Complex<f64>,
        param0_override: Option<f64>,
    ) -> (
        [Complex<f64>; 2 + MAX_FRACTAL_PARAMS],
        [Complex<f64>; 2 + MAX_FRACTAL_PARAMS],
        usize,
    ) {
        let mut vars = [Complex::new(0.0, 0.0); 2 + MAX_FRACTAL_PARAMS];
        let mut w_vars = [Complex::new(0.0, 0.0); 2 + MAX_FRACTAL_PARAMS];
        vars[1] = c;
        w_vars[0] = Complex::new(1e-5, 0.0);
        w_vars[1] = c;
        for i in 0..self.param_len {
            let val = if i == 0 {
                param0_override.unwrap_or(self.params[i])
            } else {
                self.params[i]
            };
            vars[2 + i] = Complex::new(val, 0.0);
            w_vars[2 + i] = Complex::new(val, 0.0);
        }
        (vars, w_vars, 2 + self.param_len)
    }

    /// Classifies complex parameter `c` into `(regime_u8, primary_metric, secondary_metric)` on stack buffers.
    #[must_use]
    #[verified_engine::verified]
    pub fn classify_c_plane_point(
        &self,
        c: Complex<f64>,
        param0_override: Option<f64>,
        max_iter: u32,
    ) -> (u8, f64, f64) {
        if !c.re.is_finite() || !c.im.is_finite() || max_iter == 0 {
            return (2, 0.0, 0.0);
        }
        let (mut vars, mut w_vars, total_vars) = self.init_shadow_vars(c, param0_override);
        let mut shadow_escaped = false;
        let mut tortoise = Complex::new(0.0, 0.0);
        let mut power = 1u32;
        let mut period = 1u32;
        let mut detected_period: Option<u32> = None;

        for iter in 0..max_iter {
            let z = vars[0];
            if !z.re.is_finite() || !z.im.is_finite() || z.norm_sqr() > 4.0 {
                let ratio = f64::from(iter) / f64::from(max_iter);
                let regime = if iter >= max_iter / 3 { 1 } else { 2 };
                return (regime, ratio, f64::from(iter));
            }
            let z_next = self.compiled.eval_complex_slice(&vars[..total_vars]);
            if iter >= max_iter / 2 && (z_next - tortoise).norm_sqr() < 1e-8 {
                detected_period = Some(detected_period.map_or(period, |p| p.min(period)));
            }
            if period == power {
                tortoise = z_next;
                power = power.saturating_mul(2);
                period = 0;
            }
            period += 1;
            vars[0] = z_next;

            if !shadow_escaped {
                let w_next = self.compiled.eval_complex_slice(&w_vars[..total_vars]);
                if !w_next.re.is_finite() || !w_next.im.is_finite() || w_next.norm_sqr() > 4.0 {
                    shadow_escaped = true;
                } else {
                    w_vars[0] = w_next;
                }
            }
        }

        let sep = (w_vars[0] - vars[0]).norm();
        if shadow_escaped || !sep.is_finite() || sep > 5e-3 {
            (1, 1.0, f64::from(max_iter))
        } else {
            let rate = (sep / 1e-5).max(1e-12).ln() / f64::from(max_iter);
            (0, rate, f64::from(detected_period.unwrap_or(1)))
        }
    }
}
