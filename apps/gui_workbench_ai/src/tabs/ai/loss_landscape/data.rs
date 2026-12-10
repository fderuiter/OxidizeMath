use crate::framework::MathExpressionInputBar;

/// `DEFAULT_TARGET_EXPR` (a constant).
pub const DEFAULT_TARGET_EXPR: &str = "2 * x + 1";
/// `DEFAULT_TARGET_X_BOUNDS` (a constant).
pub const DEFAULT_TARGET_X_BOUNDS: [f64; 2] = [0.0, 4.0];
/// `DEFAULT_TARGET_SAMPLES` (a constant).
pub const DEFAULT_TARGET_SAMPLES: usize = 9;
/// `DEFAULT_HUBER_DELTA` (a constant).
pub const DEFAULT_HUBER_DELTA: f64 = 1.0;
/// `MAX_TABLE_ROWS` (a constant).
pub const MAX_TABLE_ROWS: usize = 128;
/// `DEFAULT_TABLE_TEXT` (a constant).
pub const DEFAULT_TABLE_TEXT: &str = "0.0, 1.0\n1.0, 3.0\n2.0, 5.0\n3.0, 7.0\n4.0, 9.0";

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// `LossMetric` (an enum).
pub enum LossMetric {
    #[default]
    /// `Mse` (a variant).
    Mse,
    /// `Mae` (a variant).
    Mae,
    /// `Huber` (a variant).
    Huber,
}

impl LossMetric {
    #[must_use]
    /// `fn` (a method).
    pub const fn is_mse(&self) -> bool {
        matches!(self, Self::Mse)
    }

    #[must_use]
    /// `fn` (a method).
    pub const fn label(self) -> &'static str {
        match self {
            Self::Mse => "MSE (Mean Squared)",
            Self::Mae => "MAE (Mean Absolute)",
            Self::Huber => "Huber (Smooth L1)",
        }
    }

    /// Computes the per-point loss for a residual under the selected metric.
    #[inline]
    #[must_use]
    #[oxidizemath::verified_engine::verified]
    pub fn point_loss(self, residual: f64, huber_delta: f64) -> f64 {
        match self {
            Self::Mse => residual * residual,
            Self::Mae => residual.abs(),
            Self::Huber => {
                let delta = huber_delta.max(1e-6);
                let abs_r = residual.abs();
                if abs_r <= delta {
                    0.5 * residual * residual
                } else {
                    delta * (abs_r - 0.5 * delta)
                }
            }
        }
    }

    #[inline]
    #[must_use]
    /// `point_loss_derivative` (a method).
    pub fn point_loss_derivative(self, residual: f64, huber_delta: f64) -> f64 {
        match self {
            Self::Mse => 2.0 * residual,
            Self::Mae => {
                if residual > 0.0 {
                    1.0
                } else if residual < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Self::Huber => {
                let delta = huber_delta.max(1e-6);
                if residual.abs() <= delta {
                    residual
                } else {
                    delta.copysign(residual)
                }
            }
        }
    }
}

#[must_use]
/// `fn` (a function).
pub const fn default_huber_delta() -> f64 {
    DEFAULT_HUBER_DELTA
}

#[must_use]
/// `is_default_huber_delta` (a function).
pub fn is_default_huber_delta(v: &f64) -> bool {
    (*v - DEFAULT_HUBER_DELTA).abs() < 1e-12
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// `TargetDataMode` (an enum).
pub enum TargetDataMode {
    #[default]
    /// `PresetLinear` (a variant).
    PresetLinear,
    /// `Formula` (a variant).
    Formula,
    /// `Table` (a variant).
    Table,
}

impl TargetDataMode {
    #[must_use]
    /// `fn` (a method).
    pub const fn is_preset_linear(&self) -> bool {
        matches!(self, Self::PresetLinear)
    }

    #[must_use]
    /// `fn` (a method).
    pub const fn label(self) -> &'static str {
        match self {
            Self::PresetLinear => "Preset (y = 2x + 1)",
            Self::Formula => "Formula y(x)",
            Self::Table => "Table (x, y)",
        }
    }
}

#[must_use]
/// `default_preset_targets` (a function).
pub fn default_preset_targets() -> Vec<[f64; 2]> {
    vec![[0.0, 1.0], [1.0, 3.0], [2.0, 5.0], [3.0, 7.0], [4.0, 9.0]]
}

#[must_use]
/// `default_target_formula_bar` (a function).
pub fn default_target_formula_bar() -> MathExpressionInputBar {
    MathExpressionInputBar::new(
        "y(x)",
        DEFAULT_TARGET_EXPR,
        vec![
            ("Linear y = 2*x + 1", "2 * x + 1"),
            ("Harmonic Target", "a * sin(k * x) + c"),
            ("Quadratic Target", "a * x^2 + b0"),
            ("Outlier Spike", "2 * x + 1 + 8 * rect((x - 2) * 2)"),
        ],
    )
    .with_axes(&["x"])
}

/// `sample_formula_targets` (a function).
pub fn sample_formula_targets(
    bar: &MathExpressionInputBar,
    x_bounds: [f64; 2],
    sample_count: usize,
) -> Option<Vec<[f64; 2]>> {
    let compiled = bar.active_compiled()?;
    let [x0, x1] = x_bounds;
    if !x0.is_finite()
        || !x1.is_finite()
        || x0 >= x1
        || !(2..=MAX_TABLE_ROWS).contains(&sample_count)
    {
        return None;
    }
    let params = bar.param_slice();
    let denom = (sample_count - 1) as f64;
    let mut pts = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        let x = x0 + (x1 - x0) * (i as f64 / denom);
        let y = compiled.eval_1d(x, params);
        if !y.is_finite() {
            return None;
        }
        pts.push([x, y.clamp(-1e6, 1e6)]);
    }
    Some(pts)
}

/// `parse_target_table` (a function).
pub fn parse_target_table(text: &str) -> Result<Vec<[f64; 2]>, crate::GuiError> {
    let mut rows = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line
            .split([',', ';', '\t', ' '])
            .filter(|tok| !tok.is_empty());
        let Some(xs) = parts.next() else {
            continue;
        };
        let Some(ys) = parts.next() else {
            return Err(crate::GuiError::from(format!(
                "Row {} missing y value",
                idx + 1
            )));
        };
        if parts.next().is_some() {
            return Err(crate::GuiError::from(format!(
                "Row {} has more than 2 columns",
                idx + 1
            )));
        }
        let x: f64 = xs
            .parse()
            .map_err(|_| format!("Row {} invalid x '{xs}'", idx + 1))?;
        let y: f64 = ys
            .parse()
            .map_err(|_| format!("Row {} invalid y '{ys}'", idx + 1))?;
        if !x.is_finite() || !y.is_finite() || x.abs() > 1e6 || y.abs() > 1e6 {
            return Err(crate::GuiError::from(format!(
                "Row {} values out of finite range",
                idx + 1
            )));
        }
        rows.push([x, y]);
        if rows.len() > MAX_TABLE_ROWS {
            return Err(crate::GuiError::from(format!(
                "Target table exceeds maximum {MAX_TABLE_ROWS} rows"
            )));
        }
    }
    if rows.is_empty() {
        return Err("Target table requires at least one (x, y) row".into());
    }
    Ok(rows)
}

#[must_use]
/// `format_target_table` (a function).
pub fn format_target_table(rows: &[[f64; 2]]) -> String {
    rows.iter()
        .map(|[x, y]| format!("{x}, {y}"))
        .collect::<Vec<_>>()
        .join("\n")
}
