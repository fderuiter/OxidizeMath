//! LaTeX, Rust, and Python code exporters and overlay actions for [`crate::fit::FitResult`].

mod actions;
mod codegen;

pub(crate) use actions::render_fit_overlay_actions;

use crate::fit::{FitResult, FitType};

use self::codegen::{
    format_latex_polynomial, format_nonlinear_latex, format_nonlinear_python_body,
    format_nonlinear_rust_body, format_poly_python_body, format_poly_rust_body, format_py_f64,
    format_rs_f64,
};

fn required_coeff_count(fit_type: FitType) -> usize {
    match fit_type {
        FitType::Custom => 0,
        FitType::Linear | FitType::Quadratic | FitType::Cubic | FitType::Quartic => 1,
        FitType::Exponential | FitType::PowerLaw | FitType::Logarithmic => 2,
        FitType::Logistic => 3,
        FitType::Sinusoidal => 4,
    }
}

fn is_polynomial_fit(fit_type: FitType) -> bool {
    matches!(
        fit_type,
        FitType::Linear | FitType::Quadratic | FitType::Cubic | FitType::Quartic
    )
}

impl FitResult {
    /// Returns `true` when the regression contains non-empty finite coefficients and finite $R^2$.
    #[must_use]
    pub fn has_finite_coefficients(&self) -> bool {
        let centered_ok = self
            .curve_fit
            .as_ref()
            .and_then(|cf| cf.centered_polynomial())
            .is_none_or(|(m, s, c)| {
                m.is_finite()
                    && s.is_finite()
                    && s > 0.0
                    && !c.is_empty()
                    && c.iter().all(|v| v.is_finite())
            });
        let custom_ok = self.fit_type != FitType::Custom
            || self.custom_evaluator.as_ref().is_some_and(|h| {
                self.coefficients.len() >= h.0.param_names().len()
                    && h.0.export_latex(&self.coefficients).is_some()
                    && h.0.export_rust_body(&self.coefficients).is_some()
                    && h.0.export_python_body(&self.coefficients).is_some()
            });
        self.coefficients.len() >= required_coeff_count(self.fit_type)
            && self.coefficients.iter().all(|c| c.is_finite())
            && self.r_squared.is_finite()
            && centered_ok
            && custom_ok
    }

    fn validate_exportable(&self) -> Result<(), crate::PlotWorkbenchError> {
        if self.coefficients.len() < required_coeff_count(self.fit_type) {
            return Err(crate::PlotWorkbenchError::CurveFit(
                "FitResult contains insufficient model coefficients.".to_string(),
            ));
        }
        if !self.has_finite_coefficients() {
            return Err(crate::PlotWorkbenchError::CurveFit(
                "FitResult contains non-finite coefficients or R².".to_string(),
            ));
        }
        Ok(())
    }

    /// Formats the fitted model as a calibrated `\begin{aligned}` LaTeX block.
    ///
    /// # Errors
    /// Returns an error if the fit has non-finite or missing coefficients.
    pub fn to_latex(&self) -> Result<String, crate::PlotWorkbenchError> {
        self.validate_exportable()?;
        let eq_line = match self.fit_type {
            ft if is_polynomial_fit(ft) => {
                let u_sym = if self.log_x {
                    r"\log_{10}\left(x\right)"
                } else {
                    "x"
                };
                let poly_latex = format_latex_polynomial(&self.coefficients, u_sym, self.log_x);
                if self.log_y {
                    format!(r"y(x) &= 10^{{{poly_latex}}}")
                } else {
                    format!("y(x) &= {poly_latex}")
                }
            }
            FitType::Custom => format!(
                "y(x) &= {}",
                self.custom_evaluator
                    .as_ref()
                    .and_then(|h| h.0.export_latex(&self.coefficients))
                    .ok_or_else(|| {
                        crate::PlotWorkbenchError::CurveFit(
                            "Custom FitResult evaluator does not provide LaTeX export.".to_string(),
                        )
                    })?
            ),
            _ => format!(
                "y(x) &= {}",
                format_nonlinear_latex(self.fit_type, &self.coefficients)
            ),
        };
        Ok(format!(
            "\\begin{{aligned}}\n{eq_line} \\\\\nR^2 &= {:.6}\n\\end{{aligned}}",
            self.r_squared
        ))
    }

    /// Formats the fitted model as a standalone zero-dependency Rust 2024 source file.
    ///
    /// # Errors
    /// Returns an error if the fit has non-finite or missing coefficients.
    pub fn to_rust_fn(&self) -> Result<String, crate::PlotWorkbenchError> {
        self.validate_exportable()?;
        let exp_shift = (self.fit_type == FitType::Exponential)
            .then(|| self.coefficients.get(2).copied().unwrap_or(0.0))
            .filter(|&x0| x0 != 0.0);
        let sample_x = if let Some(x0) = exp_shift {
            format_rs_f64(x0)
        } else if self.log_x || matches!(self.fit_type, FitType::PowerLaw | FitType::Logarithmic) {
            "2.0_f64".to_string()
        } else {
            "1.0_f64".to_string()
        };
        let body = match self.fit_type {
            ft if is_polynomial_fit(ft) => format_poly_rust_body(self),
            FitType::Custom => self
                .custom_evaluator
                .as_ref()
                .and_then(|h| h.0.export_rust_body(&self.coefficients))
                .ok_or_else(|| {
                    crate::PlotWorkbenchError::CurveFit(
                        "Custom FitResult evaluator does not provide Rust export.".to_string(),
                    )
                })?,
            _ => format_nonlinear_rust_body(self.fit_type, &self.coefficients),
        };
        Ok(format!(
            "pub fn fit_eval(x: f64) -> f64 {{\n\
             {body}\n\
             }}\n\n\
             fn main() {{\n\
             \x20   let y = fit_eval({sample_x});\n\
             \x20   println!(\"y({sample_x}) = {{y:.9}}\");\n\
             }}\n"
        ))
    }

    /// Formats the fitted model as a runnable `numpy` Python evaluator script.
    ///
    /// # Errors
    /// Returns an error if the fit has non-finite or missing coefficients.
    pub fn to_python_fn(&self) -> Result<String, crate::PlotWorkbenchError> {
        self.validate_exportable()?;
        let exp_shift = (self.fit_type == FitType::Exponential)
            .then(|| self.coefficients.get(2).copied().unwrap_or(0.0))
            .filter(|&x0| x0 != 0.0);
        let sample_x = if let Some(x0) = exp_shift {
            format_py_f64(x0)
        } else if self.log_x || matches!(self.fit_type, FitType::PowerLaw | FitType::Logarithmic) {
            "2.0".to_string()
        } else {
            "1.0".to_string()
        };
        let body = match self.fit_type {
            ft if is_polynomial_fit(ft) => format_poly_python_body(self),
            FitType::Custom => self
                .custom_evaluator
                .as_ref()
                .and_then(|h| h.0.export_python_body(&self.coefficients))
                .ok_or_else(|| {
                    crate::PlotWorkbenchError::CurveFit(
                        "Custom FitResult evaluator does not provide Python export.".to_string(),
                    )
                })?,
            _ => format_nonlinear_python_body(self.fit_type, &self.coefficients),
        };
        Ok(format!(
            "import numpy as np\n\n\n\
             def fit_eval(x: float) -> float:\n\
             {body}\n\n\n\
             if __name__ == \"__main__\":\n\
             \x20   print(f\"y({sample_x}) = {{fit_eval({sample_x}):.9f}}\")\n"
        ))
    }
}
