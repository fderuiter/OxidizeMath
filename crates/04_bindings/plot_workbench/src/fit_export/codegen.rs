//! LaTeX, Rust, and Python code-generation helpers for fitted models.

use crate::fit::{FitResult, FitType};

pub(super) fn format_py_f64(val: f64) -> String {
    let raw = format!("{val}");
    if !raw.contains('.') && !raw.contains('e') && !raw.contains('E') {
        format!("{raw}.0")
    } else {
        raw
    }
}

pub(super) fn format_rs_f64(val: f64) -> String {
    format!("{}_f64", format_py_f64(val))
}

fn format_tex_num(val: f64) -> String {
    let raw = format_py_f64(val);
    raw.strip_suffix(".0").unwrap_or(&raw).to_string()
}

pub(super) fn format_poly_rust_body(fit: &FitResult) -> String {
    let centered_opt = fit
        .curve_fit
        .as_ref()
        .and_then(|cf| cf.centered_polynomial());
    let (z_binding, active_coeffs): (String, &[f64]) =
        if let Some((u_mean, u_scale, centered)) = centered_opt {
            (
                format!(
                    "    let z = (u - {}) / {};",
                    format_rs_f64(u_mean),
                    format_rs_f64(u_scale)
                ),
                centered,
            )
        } else {
            ("    let z = u;".to_string(), fit.coefficients.as_slice())
        };
    let coeffs_literal = active_coeffs
        .iter()
        .map(|&c| format_rs_f64(c))
        .collect::<Vec<_>>()
        .join(", ");
    let u_binding = if fit.log_x {
        "    if !x.is_finite() || x <= 0.0 {\n        return f64::NAN;\n    }\n    let u = x.log10();"
    } else {
        "    let u = x;"
    };
    let ret_expr = if fit.log_y {
        "    10.0_f64.powf(poly.clamp(-300.0, 300.0)).clamp(1e-300, 1e300)"
    } else {
        "    poly"
    };
    format!(
        "{u_binding}\n\
         {z_binding}\n\
         \x20   let coeffs: [f64; {}] = [{coeffs_literal}];\n\
         \x20   let mut poly = 0.0_f64;\n\
         \x20   for coeff in coeffs.into_iter().rev() {{\n\
         \x20       poly = poly * z + coeff;\n\
         \x20   }}\n\
         {ret_expr}",
        active_coeffs.len()
    )
}

pub(super) fn format_poly_python_body(fit: &FitResult) -> String {
    let centered_opt = fit
        .curve_fit
        .as_ref()
        .and_then(|cf| cf.centered_polynomial());
    let (z_line, active_coeffs): (String, &[f64]) =
        if let Some((u_mean, u_scale, centered)) = centered_opt {
            (
                format!(
                    "    z = (u - {}) / {}",
                    format_py_f64(u_mean),
                    format_py_f64(u_scale)
                ),
                centered,
            )
        } else {
            ("    z = u".to_string(), fit.coefficients.as_slice())
        };
    let coeffs_literal = active_coeffs
        .iter()
        .map(|&c| format_py_f64(c))
        .collect::<Vec<_>>()
        .join(", ");
    let u_lines = if fit.log_x {
        "    if not np.isfinite(x) or x <= 0.0:\n        return float(\"nan\")\n    u = float(np.log10(x))"
    } else {
        "    u = float(x)"
    };
    let ret_line = if fit.log_y {
        "    return float(np.clip(10.0 ** np.clip(poly, -300.0, 300.0), 1e-300, 1e300))"
    } else {
        "    return float(poly)"
    };
    format!(
        "{u_lines}\n\
         {z_line}\n\
         \x20   coeffs = [{coeffs_literal}]\n\
         \x20   poly = 0.0\n\
         \x20   for coeff in reversed(coeffs):\n\
         \x20       poly = poly * z + coeff\n\
         {ret_line}"
    )
}

pub(super) fn format_nonlinear_latex(fit_type: FitType, c: &[f64]) -> String {
    match fit_type {
        FitType::Exponential => {
            let x0 = c.get(2).copied().unwrap_or(0.0);
            let x_term = if x0 == 0.0 {
                "x".to_string()
            } else if x0 > 0.0 {
                format!(r"\left(x - {}\right)", format_tex_num(x0))
            } else {
                format!(r"\left(x + {}\right)", format_tex_num(-x0))
            };
            format!(
                r"{} \cdot \exp\left({} \cdot {x_term}\right)",
                format_tex_num(c[0]),
                format_tex_num(c[1])
            )
        }
        FitType::PowerLaw => {
            format!(
                r"{} \cdot x^{{{}}}",
                format_tex_num(c[0]),
                format_tex_num(c[1])
            )
        }
        FitType::Logarithmic => {
            format!(
                r"{} + {} \cdot \ln\left(x\right)",
                format_tex_num(c[0]),
                format_tex_num(c[1])
            )
        }
        FitType::Logistic => format!(
            r"\frac{{{}}}{{1 + \exp\left(-{} \cdot \left(x - {}\right)\right)}}",
            format_tex_num(c[0]),
            format_tex_num(c[1]),
            format_tex_num(c[2])
        ),
        FitType::Sinusoidal => format!(
            r"{} \cdot \sin\left({} \cdot x + {}\right) + {}",
            format_tex_num(c[0]),
            format_tex_num(c[1]),
            format_tex_num(c[2]),
            format_tex_num(c[3])
        ),
        FitType::Linear
        | FitType::Quadratic
        | FitType::Cubic
        | FitType::Quartic
        | FitType::Custom => String::new(),
    }
}

pub(super) fn format_nonlinear_rust_body(fit_type: FitType, c: &[f64]) -> String {
    match fit_type {
        FitType::Exponential => {
            let x0 = c.get(2).copied().unwrap_or(0.0);
            let arg_expr = if x0 == 0.0 {
                format!("({}) * x", format_rs_f64(c[1]))
            } else {
                format!("({}) * (x - ({}))", format_rs_f64(c[1]), format_rs_f64(x0))
            };
            format!(
                "    if !x.is_finite() {{\n        return f64::NAN;\n    }}\n    let arg = {arg_expr};\n    if arg < -745.0_f64 {{\n        0.0_f64\n    }} else if arg > 709.0_f64 {{\n        f64::NAN\n    }} else {{\n        ({}) * arg.exp()\n    }}",
                format_rs_f64(c[0])
            )
        }
        FitType::PowerLaw => format!(
            "    if !x.is_finite() || x <= 0.0_f64 {{\n        return f64::NAN;\n    }}\n    ({}) * x.powf({})",
            format_rs_f64(c[0]),
            format_rs_f64(c[1])
        ),
        FitType::Logarithmic => format!(
            "    if !x.is_finite() || x <= 0.0_f64 {{\n        return f64::NAN;\n    }}\n    ({}) + ({}) * x.ln()",
            format_rs_f64(c[0]),
            format_rs_f64(c[1])
        ),
        FitType::Logistic => format!(
            "    if !x.is_finite() {{\n        return f64::NAN;\n    }}\n    let z = (-({}) * (x - ({}))).clamp(-500.0_f64, 500.0_f64);\n    ({}) / (1.0_f64 + z.exp())",
            format_rs_f64(c[1]),
            format_rs_f64(c[2]),
            format_rs_f64(c[0])
        ),
        FitType::Sinusoidal => format!(
            "    let phase = ({}) * x + ({});\n    if !x.is_finite() || !phase.is_finite() {{\n        return f64::NAN;\n    }}\n    ({}) * phase.sin() + ({})",
            format_rs_f64(c[1]),
            format_rs_f64(c[2]),
            format_rs_f64(c[0]),
            format_rs_f64(c[3])
        ),
        FitType::Linear
        | FitType::Quadratic
        | FitType::Cubic
        | FitType::Quartic
        | FitType::Custom => "    f64::NAN".to_string(),
    }
}

pub(super) fn format_nonlinear_python_body(fit_type: FitType, c: &[f64]) -> String {
    match fit_type {
        FitType::Exponential => {
            let x0 = c.get(2).copied().unwrap_or(0.0);
            let arg_expr = if x0 == 0.0 {
                format!("({}) * float(x)", format_py_f64(c[1]))
            } else {
                format!(
                    "({}) * (float(x) - ({}))",
                    format_py_f64(c[1]),
                    format_py_f64(x0)
                )
            };
            format!(
                "    if not np.isfinite(x):\n        return float(\"nan\")\n    arg = {arg_expr}\n    if arg < -745.0:\n        return 0.0\n    if arg > 709.0:\n        return float(\"nan\")\n    return float(({}) * np.exp(arg))",
                format_py_f64(c[0])
            )
        }
        FitType::PowerLaw => format!(
            "    if not np.isfinite(x) or x <= 0.0:\n        return float(\"nan\")\n    return float(({}) * (float(x) ** ({})))",
            format_py_f64(c[0]),
            format_py_f64(c[1])
        ),
        FitType::Logarithmic => format!(
            "    if not np.isfinite(x) or x <= 0.0:\n        return float(\"nan\")\n    return float(({}) + ({}) * np.log(float(x)))",
            format_py_f64(c[0]),
            format_py_f64(c[1])
        ),
        FitType::Logistic => format!(
            "    if not np.isfinite(x):\n        return float(\"nan\")\n    z = float(np.clip(-({}) * (float(x) - ({})), -500.0, 500.0))\n    return float(({}) / (1.0 + np.exp(z)))",
            format_py_f64(c[1]),
            format_py_f64(c[2]),
            format_py_f64(c[0])
        ),
        FitType::Sinusoidal => format!(
            "    phase = ({}) * float(x) + ({})\n    if not np.isfinite(x) or not np.isfinite(phase):\n        return float(\"nan\")\n    return float(({}) * np.sin(phase) + ({}))",
            format_py_f64(c[1]),
            format_py_f64(c[2]),
            format_py_f64(c[0]),
            format_py_f64(c[3])
        ),
        FitType::Linear
        | FitType::Quadratic
        | FitType::Cubic
        | FitType::Quartic
        | FitType::Custom => "    return float(\"nan\")".to_string(),
    }
}

pub(super) fn format_latex_polynomial(coeffs: &[f64], u_sym: &str, wrap_u: bool) -> String {
    let mut terms = Vec::new();
    for (power, &coeff) in coeffs.iter().enumerate().rev() {
        if coeff == 0.0 && coeffs.len() > 1 && !terms.is_empty() {
            continue;
        }
        let is_first = terms.is_empty();
        let sign = if is_first {
            if coeff < 0.0 { "-" } else { "" }
        } else if coeff < 0.0 {
            " - "
        } else {
            " + "
        };
        let mag = format_py_f64(coeff.abs());
        let mag_clean = mag.strip_suffix(".0").unwrap_or(&mag);
        let term = match power {
            0 => format!("{sign}{mag_clean}"),
            1 => format!(r"{sign}{mag_clean} \cdot {u_sym}"),
            p => {
                let base = if wrap_u {
                    format!(r"\left({u_sym}\right)")
                } else {
                    u_sym.to_string()
                };
                format!(r"{sign}{mag_clean} \cdot {{{base}}}^{{{p}}}")
            }
        };
        terms.push(term);
    }
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join("")
    }
}
