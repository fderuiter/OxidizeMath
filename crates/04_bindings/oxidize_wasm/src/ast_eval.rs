//! Zero-allocation `#[wasm_bindgen]` AST bytecode evaluator and WGSL shader compiler.
// [cite:engine_symbolic]
// [cite:math_commons]

use crate::error::WasmSdkError;
use crate::memory::try_alloc_vec;
use engine_symbolic::simplify_expr;
use math_commons::ast::{
    BinaryOp, CompiledExpr, ComputeKernelConfig, Expr, Func, MAX_EVAL_DEPTH, ShaderEmitError,
    UnaryOp, emit_wgsl_3d_compute_kernel, parse,
};
use wasm_bindgen::prelude::*;

/// Returns the standalone WGSL helper prelude (`om_safe_div`, `om_safe_pow`, `om_ln`, `om_log10`,
/// etc.) required when embedding [`WasmAstKernel::to_wgsl_expr`] expressions in WebGPU shaders.
#[wasm_bindgen(js_name = wgslRealPrelude)]
#[must_use]
pub fn wgsl_real_prelude() -> String {
    math_commons::ast::shader_preludes::wgsl_real_prelude().to_string()
}

enum BindParamFrame<'a> {
    Visit { expr: &'a Expr, depth: usize },
    Unary(UnaryOp),
    Binary(BinaryOp),
    Func { func: Func, arity: usize },
}

fn literal_expr_for_f32(val: f64) -> Result<Expr, ShaderEmitError> {
    if !val.is_finite() || !(val as f32).is_finite() {
        return Err(ShaderEmitError::NonFiniteLiteral);
    }
    if val < 0.0 {
        Ok(Expr::unary(UnaryOp::Neg, Expr::Number(val.abs())))
    } else {
        Ok(Expr::Number(val))
    }
}

fn visit_bind_param<'a>(
    expr: &'a Expr,
    depth: usize,
    param_names: &[String],
    param_values: &[f64],
    work: &mut Vec<BindParamFrame<'a>>,
    out: &mut Vec<Expr>,
) -> Result<(), ShaderEmitError> {
    if depth > MAX_EVAL_DEPTH {
        return Err(ShaderEmitError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
    }
    match expr {
        Expr::Number(v) => out.push(Expr::Number(*v)),
        Expr::Variable(name) => {
            if let Some(pos) = param_names.iter().position(|p| p == name) {
                out.push(literal_expr_for_f32(param_values[pos])?);
            } else {
                out.push(Expr::Variable(name.clone()));
            }
        }
        Expr::Unary { op, expr: inner } => {
            work.push(BindParamFrame::Unary(*op));
            work.push(BindParamFrame::Visit {
                expr: inner,
                depth: depth + 1,
            });
        }
        Expr::Binary { op, left, right } => {
            work.push(BindParamFrame::Binary(*op));
            work.push(BindParamFrame::Visit {
                expr: right,
                depth: depth + 1,
            });
            work.push(BindParamFrame::Visit {
                expr: left,
                depth: depth + 1,
            });
        }
        Expr::Function { func, args } => {
            work.push(BindParamFrame::Func {
                func: *func,
                arity: args.len(),
            });
            for arg in args.iter().rev() {
                work.push(BindParamFrame::Visit {
                    expr: arg,
                    depth: depth + 1,
                });
            }
        }
    }
    Ok(())
}

fn bind_params_in_expr(
    root: &Expr,
    param_names: &[String],
    param_values: &[f64],
) -> Result<Expr, ShaderEmitError> {
    let mut work = vec![BindParamFrame::Visit {
        expr: root,
        depth: 0,
    }];
    let mut out = Vec::new();
    while let Some(frame) = work.pop() {
        match frame {
            BindParamFrame::Visit { expr, depth } => {
                visit_bind_param(expr, depth, param_names, param_values, &mut work, &mut out)?;
            }
            BindParamFrame::Unary(op) => {
                let inner = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                out.push(Expr::unary(op, inner));
            }
            BindParamFrame::Binary(op) => {
                let rhs = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                let lhs = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                out.push(Expr::binary(op, lhs, rhs));
            }
            BindParamFrame::Func { func, arity } => {
                let split = out.len().checked_sub(arity).ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                let args = out.split_off(split);
                out.push(Expr::function(func, args));
            }
        }
    }
    out.pop()
        .ok_or_else(|| ShaderEmitError::InvalidIdentifier("empty_ast".to_string()))
}

/// Compiled symbolic expression handle supporting zero-allocation 1D/3D batch evaluation and WGSL codegen.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct WasmAstKernel {
    expr: Expr,
    compiled: CompiledExpr,
    param_values: Vec<f64>,
}

#[wasm_bindgen]
impl WasmAstKernel {
    /// Parses, canonicalizes, and compiles a 1D formula `f(x; params)` into flat postfix stack bytecode.
    #[wasm_bindgen(js_name = tryCompile1d)]
    pub fn try_compile_1d(source: &str) -> Result<Self, WasmSdkError> {
        let raw_expr = parse(source)?;
        let expr = simplify_expr(&raw_expr)?;
        let compiled = CompiledExpr::compile_with_vars(&expr, &["x"])?;
        let param_values = try_alloc_vec(
            compiled.param_names().len(),
            1.0,
            "E_AST_ALLOC",
            "Failed to reserve AST parameter buffer",
        )?;
        Ok(Self {
            expr,
            compiled,
            param_values,
        })
    }

    /// Parses, canonicalizes, and compiles a 3D spatial formula `f(x, y, z; params)` into flat postfix stack bytecode.
    #[wasm_bindgen(js_name = tryCompile3d)]
    pub fn try_compile_3d(source: &str) -> Result<Self, WasmSdkError> {
        let raw_expr = parse(source)?;
        let expr = simplify_expr(&raw_expr)?;
        let compiled = CompiledExpr::compile_with_vars(&expr, &["x", "y", "z"])?;
        let param_values = try_alloc_vec(
            compiled.param_names().len(),
            1.0,
            "E_AST_ALLOC",
            "Failed to reserve AST parameter buffer",
        )?;
        Ok(Self {
            expr,
            compiled,
            param_values,
        })
    }

    /// Number of coordinate axes bound during compilation (`1` for 1D, `3` for 3D).
    #[wasm_bindgen(js_name = axisCount)]
    #[must_use]
    pub fn axis_count(&self) -> usize {
        self.compiled.axis_count()
    }

    /// Number of discovered free scalar parameters after the coordinate axes.
    #[wasm_bindgen(js_name = paramCount)]
    #[must_use]
    pub fn param_count(&self) -> usize {
        self.param_values.len()
    }

    fn require_axes(&self, expected: usize) -> Result<(), WasmSdkError> {
        let actual = self.compiled.axis_count();
        if actual != expected {
            return Err(WasmSdkError::invalid_argument(
                "E_AST_AXIS_MISMATCH",
                format!("WasmAstKernel was compiled for {actual}D axes, expected {expected}D"),
                expected,
                actual,
            ));
        }
        Ok(())
    }

    /// Updates a named free parameter in place without recompiling bytecode.
    #[wasm_bindgen(js_name = setParam)]
    pub fn set_param(&mut self, name: &str, value: f64) -> Result<(), WasmSdkError> {
        let names = self.compiled.param_names();
        let Some(pos) = names.iter().position(|n| n == name) else {
            return Err(WasmSdkError::invalid_argument(
                "E_AST_UNKNOWN_PARAM",
                format!("Unknown free parameter '{name}'"),
                names.len(),
                0,
            ));
        };
        self.param_values[pos] = value;
        Ok(())
    }

    /// Evaluates a 1D formula over `xs` into `ys_out` (`Float64Array`) with zero heap allocations.
    #[wasm_bindgen(js_name = eval1dBatch)]
    pub fn eval_1d_batch(&self, xs: &[f64], ys_out: &mut [f64]) -> Result<(), WasmSdkError> {
        self.require_axes(1)?;
        if xs.len() != ys_out.len() {
            return Err(WasmSdkError::invalid_argument(
                "E_AST_BATCH_LEN",
                "xs and ys_out slices must have identical lengths",
                xs.len(),
                ys_out.len(),
            ));
        }
        for (&x, y) in xs.iter().zip(ys_out.iter_mut()) {
            *y = self.compiled.eval_1d(x, &self.param_values);
        }
        Ok(())
    }

    /// Evaluates a 3D formula at `(x, y, z)` using currently bound parameter values.
    #[wasm_bindgen(js_name = eval3dPoint)]
    pub fn eval_3d_point(&self, x: f64, y: f64, z: f64) -> Result<f64, WasmSdkError> {
        self.require_axes(3)?;
        Ok(self.compiled.eval_3d(x, y, z, &self.param_values))
    }

    /// Evaluates a 3D formula across an isotropic `dim^3` grid over `[-half_extent, +half_extent]^3` into `out`.
    #[wasm_bindgen(js_name = eval3dGrid)]
    pub fn eval_3d_grid(
        &self,
        dim: usize,
        half_extent: f64,
        out: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        self.require_axes(3)?;
        let total = dim
            .checked_mul(dim)
            .and_then(|d2| d2.checked_mul(dim))
            .unwrap_or(usize::MAX);
        if dim < 2 || out.len() != total {
            return Err(WasmSdkError::invalid_argument(
                "E_AST_GRID_LEN",
                "Output buffer length must equal dim^3 with dim >= 2",
                total,
                out.len(),
            ));
        }
        let step = (2.0 * half_extent) / ((dim - 1) as f64);
        for z_i in 0..dim {
            let wz = -half_extent + (z_i as f64) * step;
            for y_i in 0..dim {
                let wy = -half_extent + (y_i as f64) * step;
                for x_i in 0..dim {
                    let wx = -half_extent + (x_i as f64) * step;
                    let idx = (z_i * dim + y_i) * dim + x_i;
                    out[idx] = self.compiled.eval_3d(wx, wy, wz, &self.param_values);
                }
            }
        }
        Ok(())
    }

    /// Lowers this expression into a scalar (`f32`) WGSL expression string with bound parameter literals.
    ///
    /// Pair the returned expression with [`wgsl_real_prelude`] when using division, exponentiation,
    /// or logarithm helpers (`om_safe_div`, `om_safe_pow`, `om_ln`, `om_log10`).
    #[wasm_bindgen(js_name = toWgslExpr)]
    pub fn to_wgsl_expr(&self) -> Result<String, WasmSdkError> {
        if self.param_values.is_empty() {
            return Ok(self.expr.to_wgsl()?);
        }
        let bound =
            bind_params_in_expr(&self.expr, self.compiled.param_names(), &self.param_values)?;
        Ok(bound.to_wgsl()?)
    }

    /// Emits a standalone WebGPU `@compute @workgroup_size(4, 4, 4)` WGSL shader for this 3D expression.
    #[wasm_bindgen(js_name = toComputeWgsl)]
    pub fn to_compute_wgsl(&self, dim: u32, half_extent: f64) -> Result<String, WasmSdkError> {
        self.require_axes(3)?;
        let mut cfg = ComputeKernelConfig::new_3d(dim, half_extent);
        for (name, &val) in self.compiled.param_names().iter().zip(&self.param_values) {
            cfg.params.push((name.clone(), val));
        }
        Ok(emit_wgsl_3d_compute_kernel(&self.expr, &cfg)?)
    }
}

#[cfg(test)]
mod tests {
    use super::{WasmAstKernel, wgsl_real_prelude};

    #[test]
    fn wasm_ast_kernel_simplifies_identities_before_bytecode_and_wgsl() {
        let kernel = WasmAstKernel::try_compile_1d("0 * x + 1 * x").expect("valid 1D formula");
        assert_eq!(kernel.axis_count(), 1);
        assert_eq!(kernel.compiled.instruction_count(), 1);
        assert_eq!(kernel.to_wgsl_expr().expect("valid WGSL"), "x");
        let mut ys = [0.0; 3];
        kernel
            .eval_1d_batch(&[-2.5, 0.0, 4.25], &mut ys)
            .expect("batch eval");
        assert_eq!(ys, [-2.5, 0.0, 4.25]);
    }

    #[test]
    fn wasm_ast_kernel_rejects_1d_and_3d_axis_mismatches() {
        let k1 = WasmAstKernel::try_compile_1d("k * x + 1").expect("1D kernel");
        assert_eq!(k1.axis_count(), 1);
        let e_pt = k1
            .eval_3d_point(1.0, 2.0, 3.0)
            .expect_err("1D kernel must reject eval3dPoint");
        assert_eq!(e_pt.code, "E_AST_AXIS_MISMATCH");
        let mut grid = [0.0; 8];
        let e_grid = k1
            .eval_3d_grid(2, 1.0, &mut grid)
            .expect_err("1D kernel must reject eval3dGrid");
        assert_eq!(e_grid.code, "E_AST_AXIS_MISMATCH");
        let e_wgsl = k1
            .to_compute_wgsl(8, 1.0)
            .expect_err("1D kernel must reject toComputeWgsl");
        assert_eq!(e_wgsl.code, "E_AST_AXIS_MISMATCH");

        let mut k3 = WasmAstKernel::try_compile_3d("k * x + y + z").expect("3D kernel");
        k3.set_param("k", 2.0).expect("set k");
        assert_eq!(k3.axis_count(), 3);
        let mut ys = [0.0; 2];
        let e_1d = k3
            .eval_1d_batch(&[1.0, 2.0], &mut ys)
            .expect_err("3D kernel must reject eval1dBatch");
        assert_eq!(e_1d.code, "E_AST_AXIS_MISMATCH");
        let pt = k3.eval_3d_point(1.5, 2.0, 3.0).expect("valid 3D point");
        assert_eq!(pt, 8.0);
    }

    #[test]
    fn wasm_ast_kernel_binds_wgsl_params_and_exports_prelude() {
        let mut kernel =
            WasmAstKernel::try_compile_1d("ln(abs(x) + 1) + p_gain / (x ^ 2 + p_bias)")
                .expect("1D formula");
        kernel.set_param("p_gain", -2.5).expect("set p_gain");
        kernel.set_param("p_bias", 4.0).expect("set p_bias");
        let wgsl = kernel.to_wgsl_expr().expect("WGSL expr with bound params");
        assert!(!wgsl.contains("p_gain") && !wgsl.contains("p_bias"));
        assert!(wgsl.contains("2.5") && wgsl.contains("4.0"));
        assert!(
            wgsl.contains("om_ln") && wgsl.contains("om_safe_div") && wgsl.contains("om_safe_pow")
        );

        let prelude = wgsl_real_prelude();
        assert!(prelude.contains("fn om_safe_div("));
        assert!(prelude.contains("fn om_safe_pow("));
        assert!(prelude.contains("fn om_ln("));
        assert!(prelude.contains("fn om_log10("));

        kernel.set_param("p_gain", f64::NAN).expect("set NaN param");
        let err = kernel
            .to_wgsl_expr()
            .expect_err("non-finite param must fail WGSL lowering");
        assert_eq!(err.code, "E_SHADER_EMIT");

        kernel
            .set_param("p_gain", 1e300)
            .expect("set f32-overflow param");
        let err_ovf = kernel
            .to_wgsl_expr()
            .expect_err("f32-overflow param must fail WGSL lowering");
        assert_eq!(err_ovf.code, "E_SHADER_EMIT");
    }
}
