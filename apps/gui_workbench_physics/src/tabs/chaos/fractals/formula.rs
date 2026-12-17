use crate::framework::MathExpressionInputBar;
use crate::math_commons::ast::{parse, CompiledExpr};
use oxidizemath::math_scalars::Complex;
use oxidizemath::physics::chaos::CompiledFractalKernel;

/// `DEFAULT_FRACTAL_EXPR` (a constant).
pub const DEFAULT_FRACTAL_EXPR: &str = "z^3 + c";

/// Immutable, `Arc`-shareable compiled complex escape formula $z_{n+1} = f(z_n, c)$
/// backed by [`CompiledFractalKernel`] in `domain_physics::physics::chaos`.
#[derive(Clone, Debug)]
pub struct CompiledFractalJob {
    kernel: CompiledFractalKernel,
}

impl CompiledFractalJob {
    /// Builds the canonical quadratic polynomial $z_{n+1} = z_n^2 + c$ without parameters.
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn quadratic() -> Self {
        Self {
            kernel: CompiledFractalKernel::quadratic(),
        }
    }

    /// Snapshots the active complex [`CompiledExpr`] and parameter slice from `bar`.
    #[must_use]
    pub fn from_bar(bar: &MathExpressionInputBar) -> Self {
        let compiled = bar.active_compiled().cloned().unwrap_or_else(|| {
            let fallback = parse("z^2 + c").expect("fallback parses");
            CompiledExpr::compile_complex(&fallback, &["z", "c"]).expect("fallback compiles")
        });
        Self {
            kernel: CompiledFractalKernel::from_compiled(compiled, bar.param_slice()),
        }
    }

    /// Evaluates escape-time iterations up to `max_iter` with escape radius $|z|^2 > 4$ on stack buffers.
    #[inline]
    #[must_use]
    pub fn escape_time(&self, z0: Complex<f64>, c: Complex<f64>, max_iter: u32) -> u32 {
        self.kernel.escape_time(z0, c, max_iter)
    }

    /// Evaluates continuous Douady-Hubbard renormalized escape time up to `max_iter` without heap allocation.
    #[inline]
    #[must_use]
    pub fn smooth_escape_time(&self, z0: Complex<f64>, c: Complex<f64>, max_iter: u32) -> f64 {
        self.kernel.smooth_escape_time(z0, c, max_iter)
    }

    /// Traces the critical orbit starting at $z_0 = 0$ for parameter `c` into `out` without heap allocation.
    #[inline]
    pub fn trace_critical_orbit(&self, c: Complex<f64>, out: &mut [Complex<f64>]) -> usize {
        self.kernel.trace_critical_orbit(c, out)
    }

    /// Classifies complex parameter `c` into `(regime_u8, primary_metric, secondary_metric)` on stack buffers.
    #[must_use]
    pub fn classify_c_plane_point(
        &self,
        c: Complex<f64>,
        param0_override: Option<f64>,
        max_iter: u32,
    ) -> (u8, f64, f64) {
        self.kernel
            .classify_c_plane_point(c, param0_override, max_iter)
    }
}

/// Builds the default complex [`MathExpressionInputBar`] for custom escape-time fractals.
#[must_use]
pub fn default_fractal_input_bar() -> MathExpressionInputBar {
    MathExpressionInputBar::new(
        "z_{n+1}",
        DEFAULT_FRACTAL_EXPR,
        vec![
            ("Multibrot Cubic", "z^3 + c"),
            ("Multibrot Quartic", "z^4 + c"),
            ("Scaled Quadratic", "a * z^2 + c"),
            ("Complex Sine", "sin(z) + c"),
            ("Complex Cosine", "c * cos(z)"),
        ],
    )
    .with_axes(&["z", "c"])
    .with_complex_mode(true)
    .with_param_range(-3.0..=3.0, 1.0)
}
